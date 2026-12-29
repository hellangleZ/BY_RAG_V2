"""Qdrant storage for tenant-scoped document and generated-question vectors.

Published batches are selected by the signed corpus snapshot. A partial upload
is never visible to readers. Points written before batch IDs were introduced
remain addressable through the legacy scope.
"""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
from functools import lru_cache

import httpx
from service_http import ServiceTransport
import numpy as np

LEGACY_BATCH = "legacy"
_DEFAULT_URL = "http://127.0.0.1:6333"


class VectorSchemaError(ValueError):
    """The configured collections cannot hold this embedding space."""


def get_vector_store_info() -> dict:
    ok, _ = get_qdrant_store().health()
    return {"backend": "qdrant", "engine": "Qdrant", "reachable": ok}


def _stable_point_id(tenant_id: str, kind: str, key: str) -> str:
    digest = hashlib.sha256(f"{tenant_id}\x00{kind}\x00{key}".encode()).digest()
    return str(uuid.UUID(bytes=digest[:16]))


def _tenant_filter(tenant_id: str, batches=None) -> dict:
    if not tenant_id:
        raise ValueError("A tenant is required for vector operations.")
    filt = {"must": [{"key": "tenant_id", "match": {"value": tenant_id}}]}
    if batches is None:
        return filt
    if not batches:
        raise ValueError("A published corpus must contain at least one batch.")
    conditions = []
    ids = [b for b in batches if b != LEGACY_BATCH]
    if ids:
        conditions.append({"key": "batch_id", "match": {"any": ids}})
    if LEGACY_BATCH in batches:
        conditions.append({"is_empty": {"key": "batch_id"}})
    filt["should"] = conditions
    return filt


class QdrantVectorStore:
    def __init__(self, url=None, api_key=None, collection_prefix=None, timeout=20.0):
        self.url = (url or os.getenv("QDRANT_URL") or _DEFAULT_URL).rstrip("/")
        self.prefix = (collection_prefix or os.getenv("QDRANT_COLLECTION_PREFIX") or "byrag").strip()
        self.docs_collection = f"{self.prefix}_documents"
        self.questions_collection = f"{self.prefix}_questions"
        key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "")
        headers = {"api-key": key, "Authorization": f"Bearer {key}"} if key else {}
        self._client = httpx.Client(
            base_url=self.url, headers=headers, timeout=timeout, trust_env=False, transport=ServiceTransport(),
        )
        self._lock = threading.Lock()

    def close(self):
        self._client.close()

    def health(self):
        try:
            self._client.get("/collections", timeout=2.5).raise_for_status()
            return True, None
        except httpx.HTTPError as exc:
            return False, type(exc).__name__

    def ensure_collection(self, name: str, vector_dim: int):
        with self._lock:
            path = f"/collections/{name}"
            r = self._client.get(path)
            if r.status_code == 404:
                created = self._client.put(path, json={
                    "vectors": {"size": int(vector_dim), "distance": "Cosine"},
                    "hnsw_config": {"m": 16, "ef_construct": 128},
                })
                if created.status_code != 409:  # A different worker may have won creation.
                    created.raise_for_status()
                    for field in ("tenant_id", "batch_id", "source", "doc_id"):
                        self._client.put(
                            f"{path}/index?wait=true",
                            json={"field_name": field, "field_schema": "keyword"},
                        ).raise_for_status()
                    return
                r = self._client.get(path)
            r.raise_for_status()
            cfg = r.json()["result"]["config"]["params"]["vectors"]
            if int(cfg["size"]) != int(vector_dim) or cfg.get("distance") != "Cosine":
                raise VectorSchemaError(
                    f"Qdrant collection {name} does not match the embedding dimension or distance. "
                    "Use a new QDRANT_COLLECTION_PREFIX and rebuild from source."
                )

    def _upsert(self, collection, rows, vectors, make_point):
        if not rows:
            return 0
        if vectors.ndim != 2 or len(rows) != vectors.shape[0] or not np.isfinite(vectors).all():
            raise ValueError("Embedding count, shape or values are invalid.")
        self.ensure_collection(collection, vectors.shape[1])
        for start in range(0, len(rows), 128):
            points = []
            for i in range(start, min(start + 128, len(rows))):
                point_id, payload = make_point(i, rows[i])
                points.append({"id": point_id, "vector": vectors[i].tolist(), "payload": payload})
            resp = self._client.put(f"/collections/{collection}/points?wait=true", json={"points": points})
            resp.raise_for_status()
        return len(rows)

    def upsert_documents(self, tenant_id, documents, vectors, *, batch_id=None):
        def point(_, doc):
            key = str(doc["id"])
            payload = {
                "tenant_id": tenant_id, "doc_id": key, "text": doc["text"],
                "source": doc.get("source") or "", "chunk_size": int(doc.get("chunk_size") or 0),
            }
            if batch_id:
                payload["batch_id"] = batch_id
                key = f"{batch_id}:{key}"
            return _stable_point_id(tenant_id, "doc", key), payload

        return self._upsert(self.docs_collection, documents, vectors, point)

    def upsert_questions(self, tenant_id, questions, question_to_doc_mapping, vectors, *, batch_id=None):
        def point(i, question):
            mapped = question_to_doc_mapping[question]
            doc_ids = [mapped] if isinstance(mapped, str) else list(mapped)
            payload = {"tenant_id": tenant_id, "question": question, "doc_ids": doc_ids}
            key = f"{i}:{question}"
            if batch_id:
                payload["batch_id"] = batch_id
                key = f"{batch_id}:{key}"
            return _stable_point_id(tenant_id, "q", key), payload

        return self._upsert(self.questions_collection, questions, vectors, point)

    def _search(self, collection, tenant_id, query_vector, limit, batches):
        vector = np.asarray(query_vector, dtype="float32").flatten().tolist()
        resp = self._client.post(f"/collections/{collection}/points/query", json={
            "query": vector, "limit": int(limit), "filter": _tenant_filter(tenant_id, batches),
            "with_payload": True, "with_vector": False,
        })
        resp.raise_for_status()
        for pt in resp.json()["result"]["points"]:
            score = float(pt["score"])
            yield pt["payload"], round(max(0.0, 1.0 - score), 6)

    def search_documents(self, tenant_id, query_vector, limit=10, *, batches=None):
        return [
            {"doc_id": p["doc_id"], "source": p.get("source"), "text": p["text"], "distance": d}
            for p, d in self._search(self.docs_collection, tenant_id, query_vector, limit, batches)
        ]

    def search_questions(self, tenant_id, query_vector, limit=10, *, batches=None):
        return [
            {"question": p["question"], "doc_ids": p["doc_ids"], "distance": d}
            for p, d in self._search(self.questions_collection, tenant_id, query_vector, limit, batches)
        ]

    def counts(self, tenant_id: str, batches=None) -> dict:
        result = {}
        for kind, name in (("documents", self.docs_collection), ("questions", self.questions_collection)):
            resp = self._client.post(f"/collections/{name}/points/count", json={
                "filter": _tenant_filter(tenant_id, batches), "exact": True,
            }, timeout=5.0)
            if resp.status_code == 404:
                result[kind] = 0
                continue
            resp.raise_for_status()
            result[kind] = int(resp.json()["result"]["count"])
        return result

    def _pages(self, collection, tenant, batches=None, *, copy_vectors=False):
        params = {"filter": _tenant_filter(tenant, batches), "limit": 128,
                  "with_payload": True if copy_vectors else ["batch_id"], "with_vector": copy_vectors}
        while True:
            response = self._client.post(f"/collections/{collection}/points/scroll", json=params)
            response.raise_for_status()
            result = response.json()["result"]
            yield result["points"]
            offset = result.get("next_page_offset")
            if offset is None:
                break
            if not result["points"] or offset == params.get("offset"):
                raise VectorSchemaError("Qdrant returned an invalid scroll cursor.")
            params["offset"] = offset

    def batch_counts(self, tenant):
        totals = {}
        for kind, col in (("documents", self.docs_collection), ("questions", self.questions_collection)):
            for page in self._pages(col, tenant):
                for point in page:
                    batch = (point.get("payload") or {}).get("batch_id") or LEGACY_BATCH
                    totals.setdefault(batch, {"documents": 0, "questions": 0})[kind] += 1
        return totals

    def copy_batches(self, tenant, batches, new_batch):
        """Copy only published points with fresh IDs, in bounded pages. No embedding calls."""
        if not batches or new_batch in batches:
            raise ValueError("Expected a new batch and an explicit source selection.")
        for kind, col in (("doc", self.docs_collection), ("q", self.questions_collection)):
            for page in self._pages(col, tenant, batches, copy_vectors=True):
                points = []
                for old in page:
                    payload = old["payload"]
                    if payload.get("tenant_id") != tenant or (payload.get("batch_id") or LEGACY_BATCH) not in batches:
                        raise VectorSchemaError("Unexpected point outside the published tenant batches.")
                    points.append({
                        "id": _stable_point_id(tenant, kind, f"{new_batch}:{old['id']}"),
                        "vector": old["vector"], "payload": dict(payload, batch_id=new_batch),
                    })
                if points:
                    self._client.put(f"/collections/{col}/points?wait=true", json={"points": points}).raise_for_status()

    def delete_tenant(self, tenant_id: str, *, batches=None):
        for col in (self.docs_collection, self.questions_collection):
            resp = self._client.post(
                f"/collections/{col}/points/delete?wait=true",
                json={"filter": _tenant_filter(tenant_id, batches)},
            )
            if resp.status_code != 404:
                resp.raise_for_status()


@lru_cache(maxsize=4)
def _store(url, api_key, prefix):
    return QdrantVectorStore(url=url, api_key=api_key, collection_prefix=prefix)


def get_qdrant_store():
    return _store(
        os.getenv("QDRANT_URL") or _DEFAULT_URL,
        os.getenv("QDRANT_API_KEY", ""),
        os.getenv("QDRANT_COLLECTION_PREFIX") or "byrag",
    )
