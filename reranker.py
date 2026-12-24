"""Cross-Encoder Reranking client (Jina Reranker v3.5 / Cohere / vLLM compatible).

Second-stage neural reranking sits directly after first-stage Hybrid RRF fusion
(Q2Q + Document Vector + Bilingual BM25) to re-score top candidates with full
cross-attention between query and passage text.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Dict, List, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def is_reranker_configured() -> bool:
    return bool((os.getenv("RERANK_BASE_URL") or "").strip())


def get_reranker_info() -> dict:
    return {
        "configured": is_reranker_configured(),
        "base_url": os.getenv("RERANK_BASE_URL"),
        "model": os.getenv("RERANK_MODEL", "jinaai/jina-reranker-v3.5"),
    }


@lru_cache(maxsize=4)
def _get_rerank_client(base_url: str, api_key: str) -> httpx.Client:
    timeout = float(os.getenv("RERANK_TIMEOUT", "15"))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers=headers,
        timeout=timeout,
        trust_env=False,
    )


def rerank_documents(
    query: str,
    documents: List[Dict],
    top_n: Optional[int] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> List[Dict]:
    """Rerank candidate retrieval documents using the remote Cross-Encoder API.

    Gracefully returns the original RRF ordering (truncated to ``top_n``) if the
    reranker is unconfigured or temporarily unreachable, so Q&A never breaks.
    """
    if not documents:
        return []

    url = (base_url or os.getenv("RERANK_BASE_URL") or "").strip()
    if not url:
        return documents[:top_n] if top_n else documents

    key = api_key if api_key is not None else os.getenv("RERANK_API_KEY", "")
    model_name = model or os.getenv("RERANK_MODEL", "jinaai/jina-reranker-v3.5")
    texts = [str(doc.get("text") or "")[:3000] for doc in documents]
    limit = min(int(top_n), len(documents)) if top_n and top_n > 0 else len(documents)

    try:
        client = _get_rerank_client(url, key)
        resp = client.post(
            "/rerank",
            json={
                "model": model_name,
                "query": query,
                "documents": texts,
                "top_n": limit,
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        ranked_items = payload.get("results") or []
        if not ranked_items:
            return documents[:limit]

        reranked: List[Dict] = []
        seen_idx = set()
        for item in ranked_items:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(documents) and idx not in seen_idx:
                seen_idx.add(idx)
                enriched = dict(documents[idx])
                enriched["rerank_score"] = round(float(item.get("relevance_score", 0.0)), 6)
                reranked.append(enriched)

        return reranked[:limit] if reranked else documents[:limit]
    except Exception as e:
        logger.warning("Reranker call failed (%s); falling back to RRF ranking", e)
        return documents[:limit]
