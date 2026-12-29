"""Cross-encoder client for compatible rerank endpoints.

Second-stage neural reranking sits directly after first-stage Hybrid RRF fusion
(Q2Q + Document Vector + Bilingual BM25) to re-score top candidates with full
cross-attention between query and passage text.
"""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from typing import Dict, List, Optional

import httpx
from service_http import ServiceTransport
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def is_reranker_configured() -> bool:
    return bool((os.getenv("RERANK_BASE_URL") or "").strip())


def get_reranker_info() -> dict:
    return {
        "configured": is_reranker_configured(),
        "model": os.getenv("RERANK_MODEL"),
    }


@lru_cache(maxsize=4)
def _get_rerank_client(base_url: str, api_key: str) -> httpx.Client:
    timeout = float(os.getenv("RERANK_TIMEOUT", "4"))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers=headers,
        timeout=timeout,
        trust_env=False,
        transport=ServiceTransport(),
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
    model_name = model or os.getenv("RERANK_MODEL")
    texts = [str(doc.get("text") or "")[:3000] for doc in documents]
    limit = min(int(top_n), len(documents)) if top_n and top_n > 0 else len(documents)

    try:
        client = _get_rerank_client(url, key)
        # Request the local top N per batch. Any global top N document must
        # be present in that union. Scores are pointwise cross-encoder scores.
        batch_size = max(1, min(60, int(os.getenv("RERANK_BATCH_SIZE", "8"))))
        scores = {}
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            count = min(limit, len(batch))
            payload = {"query": query, "documents": batch, "top_n": count}
            if model_name:
                payload["model"] = model_name
            response = client.post("/rerank", json=payload)
            response.raise_for_status()
            ranked = response.json().get("results") or []
            if len(ranked) < count:
                raise ValueError("Incomplete reranking batch")
            for item in ranked:
                index = item["index"]
                score = float(item["relevance_score"])
                if (type(index) is not int or not 0 <= index < len(batch)
                        or not math.isfinite(score) or start + index in scores):
                    raise ValueError("Invalid reranking result")
                scores[start + index] = score
        order = sorted(scores, key=lambda i: (-scores[i], i))
        return [dict(documents[i], rerank_score=round(scores[i], 6)) for i in order[:limit]]
    except (httpx.HTTPError, KeyError, ValueError, TypeError, AttributeError) as exc:
        # A partially reranked set would exclude candidates from failed batches.
        logger.warning("Reranker call failed (%s), using RRF for all candidates", type(exc).__name__)
        return documents[:limit]
