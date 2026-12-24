"""Pluggable Vector Store abstraction: zero-dependency local FAISS + distributed Rust Qdrant.

Architecture
------------
- ``VECTOR_BACKEND=faiss`` (default, single-node zero-dependency):
  Per-tenant FAISS indexes (``IndexFlatL2`` / ``IndexHNSWFlat``) persisted under
  ``tenant_data/<tenant_id>/``.
- ``VECTOR_BACKEND=qdrant`` (or auto-selected when ``QDRANT_URL`` is set):
  Connects to a Rust-powered Qdrant server (single-node or multi-node cluster)
  using pure HTTP/JSON via ``httpx`` (zero heavy client dependency).
  * Two collections: ``byrag_questions`` and ``byrag_documents`` (auto-created with
    Cosine distance + HNSW on first write, matching actual embedding dimension).
  * Strict multi-tenancy via ``tenant_id`` payload filter + keyword payload index.
  * Supports real-time multi-node concurrent writes without shared disk locks,
    plus single-document deletion by ``source`` payload filter!
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

logger = logging.getLogger(__name__)


def resolve_vector_backend() -> str:
    explicit = (os.getenv("VECTOR_BACKEND") or "").strip().lower()
    if explicit in ("qdrant", "faiss"):
        return explicit
    return "qdrant" if (os.getenv("QDRANT_URL") or "").strip() else "faiss"


def get_vector_store_info() -> dict:
    backend = resolve_vector_backend()
    return {
        "backend": backend,
        "qdrant_url": os.getenv("QDRANT_URL") if backend == "qdrant" else None,
        "engine": "Qdrant (Rust HNSW)" if backend == "qdrant" else "FAISS (C++ FlatL2/HNSW)",
    }


def _stable_point_id(tenant_id: str, kind: str, key: str) -> str:
    """Deterministic UUID-formatted point ID for idempotent Qdrant upserts."""
    digest = hashlib.sha256(f"{tenant_id}\x00{kind}\x00{key}".encode("utf-8")).hexdigest()[:32]
    return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


class QdrantVectorStore:
    """Lightweight HTTP client for Rust-powered Qdrant multi-tenant vector search."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_prefix: Optional[str] = None,
        timeout: float = 20.0,
    ):
        self.url = (url or os.getenv("QDRANT_URL") or "http://127.0.0.1:6333").rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "")
        self.prefix = (collection_prefix or os.getenv("QDRANT_COLLECTION_PREFIX") or "byrag").strip()
        self.docs_collection = f"{self.prefix}_documents"
        self.questions_collection = f"{self.prefix}_questions"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"
        self._client = httpx.Client(base_url=self.url, headers=headers, timeout=timeout, trust_env=False)
        self._ensured: Dict[str, int] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        self._client.close()

    def health(self) -> Tuple[bool, Optional[str]]:
        try:
            r = self._client.get("/collections", timeout=2.5)
            r.raise_for_status()
            return True, None
        except Exception as e:
            return False, str(e)

    def ensure_collection(self, name: str, vector_dim: int) -> None:
        with self._lock:
            if self._ensured.get(name) == vector_dim:
                return
            r = self._client.get(f"/collections/{name}")
            if r.status_code == 404:
                create_resp = self._client.put(
                    f"/collections/{name}",
                    json={
                        "vectors": {
                            "size": int(vector_dim),
                            "distance": "Cosine",
                            "on_disk": False,
                        },
                        "hnsw_config": {"m": 16, "ef_construct": 128, "on_disk": False},
                    },
                )
                create_resp.raise_for_status()
                # Create keyword payload indexes for fast tenant & source filtering
                for field_name in ("tenant_id", "source", "doc_id"):
                    self._client.put(
                        f"/collections/{name}/index?wait=true",
                        json={"field_name": field_name, "field_schema": "keyword"},
                    )
                logger.info("Created Qdrant collection '%s' (dim=%d, Cosine HNSW)", name, vector_dim)
            else:
                r.raise_for_status()
                existing_size = (
                    (r.json().get("result") or {})
                    .get("config", {})
                    .get("params", {})
                    .get("vectors", {})
                    .get("size")
                )
                if existing_size and int(existing_size) != int(vector_dim):
                    raise ValueError(
                        f"Qdrant collection '{name}' dimension ({existing_size}) != vector dimension ({vector_dim})."
                    )
            self._ensured[name] = int(vector_dim)

    def upsert_documents(self, tenant_id: str, documents: List[dict], vectors: np.ndarray) -> int:
        if not documents or vectors.size == 0:
            return 0
        dim = int(vectors.shape[1])
        self.ensure_collection(self.docs_collection, dim)

        points = []
        for doc, vec in zip(documents, vectors):
            doc_id = str(doc["id"])
            points.append({
                "id": _stable_point_id(tenant_id, "doc", doc_id),
                "vector": vec.astype("float32").tolist(),
                "payload": {
                    "tenant_id": tenant_id,
                    "doc_id": doc_id,
                    "text": doc.get("text", ""),
                    "source": doc.get("source") or "",
                    "chunk_size": int(doc.get("chunk_size") or 0),
                },
            })

        for start in range(0, len(points), 128):
            batch = points[start:start + 128]
            resp = self._client.put(
                f"/collections/{self.docs_collection}/points?wait=true",
                json={"points": batch},
            )
            resp.raise_for_status()
        return len(points)

    def upsert_questions(
        self,
        tenant_id: str,
        questions: List[str],
        question_to_doc_mapping: Dict[str, Any],
        vectors: np.ndarray,
    ) -> int:
        if not questions or vectors.size == 0:
            return 0
        dim = int(vectors.shape[1])
        self.ensure_collection(self.questions_collection, dim)

        points = []
        for idx, (q, vec) in enumerate(zip(questions, vectors)):
            mapped = question_to_doc_mapping.get(q)
            doc_ids = [mapped] if isinstance(mapped, str) else list(mapped or [])
            points.append({
                "id": _stable_point_id(tenant_id, "q", f"{idx}:{q}"),
                "vector": vec.astype("float32").tolist(),
                "payload": {
                    "tenant_id": tenant_id,
                    "question": q,
                    "doc_ids": doc_ids,
                },
            })

        for start in range(0, len(points), 128):
            batch = points[start:start + 128]
            resp = self._client.put(
                f"/collections/{self.questions_collection}/points?wait=true",
                json={"points": batch},
            )
            resp.raise_for_status()
        return len(points)

    def search_documents(
        self,
        tenant_id: str,
        query_vector: np.ndarray,
        limit: int = 10,
        source_filter: Optional[str] = None,
    ) -> List[dict]:
        vec = np.asarray(query_vector, dtype="float32").flatten().tolist()
        must = [{"key": "tenant_id", "match": {"value": tenant_id}}]
        if source_filter:
            must.append({"key": "source", "match": {"value": source_filter}})

        resp = self._client.post(
            f"/collections/{self.docs_collection}/points/query",
            json={
                "query": vec,
                "limit": int(limit),
                "filter": {"must": must},
                "with_payload": True,
                "with_vector": False,
            },
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        points = (resp.json().get("result") or {}).get("points") or []
        results = []
        for pt in points:
            pl = pt.get("payload") or {}
            score = float(pt.get("score", 0.0))
            # Convert cosine similarity to distance-like metric for uniform downstream display
            results.append({
                "doc_id": pl.get("doc_id"),
                "text": pl.get("text", ""),
                "source": pl.get("source"),
                "cosine_score": round(score, 6),
                "distance": round(max(0.0, 1.0 - score), 6),
            })
        return results

    def search_questions(
        self,
        tenant_id: str,
        query_vector: np.ndarray,
        limit: int = 10,
    ) -> List[dict]:
        vec = np.asarray(query_vector, dtype="float32").flatten().tolist()
        resp = self._client.post(
            f"/collections/{self.questions_collection}/points/query",
            json={
                "query": vec,
                "limit": int(limit),
                "filter": {"must": [{"key": "tenant_id", "match": {"value": tenant_id}}]},
                "with_payload": True,
                "with_vector": False,
            },
        )
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        points = (resp.json().get("result") or {}).get("points") or []
        results = []
        for pt in points:
            pl = pt.get("payload") or {}
            score = float(pt.get("score", 0.0))
            results.append({
                "question": pl.get("question", ""),
                "doc_ids": pl.get("doc_ids") or [],
                "cosine_score": round(score, 6),
                "distance": round(max(0.0, 1.0 - score), 6),
            })
        return results

    def delete_tenant(self, tenant_id: str) -> None:
        filt = {"filter": {"must": [{"key": "tenant_id", "match": {"value": tenant_id}}]}}
        for col in (self.docs_collection, self.questions_collection):
            try:
                self._client.post(f"/collections/{col}/points/delete?wait=true", json=filt)
            except Exception as e:
                logger.debug("Qdrant delete_tenant skipped on %s: %s", col, e)

    def delete_source(self, tenant_id: str, source: str) -> None:
        filt = {
            "filter": {
                "must": [
                    {"key": "tenant_id", "match": {"value": tenant_id}},
                    {"key": "source", "match": {"value": source}},
                ]
            }
        }
        try:
            self._client.post(f"/collections/{self.docs_collection}/points/delete?wait=true", json=filt)
        except Exception as e:
            logger.debug("Qdrant delete_source skipped: %s", e)


@lru_cache(maxsize=4)
def get_qdrant_store(url: Optional[str] = None, api_key: Optional[str] = None, prefix: Optional[str] = None) -> QdrantVectorStore:
    return QdrantVectorStore(url=url, api_key=api_key, collection_prefix=prefix)
