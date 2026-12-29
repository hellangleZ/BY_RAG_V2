import copy
import logging
import math
from collections import Counter
import re
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi, BM25Plus  # noqa: F401

from vectorizer import vectorize_questions

logger = logging.getLogger(__name__)

# Reciprocal Rank Fusion smoothing constant (standard k=60)
_RRF_K = 60

# Tokenization regexes: ASCII/Latin/digit words + CJK Unified Ideographs runs
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")


def tokenize_for_bm25(text: str) -> List[str]:
    """Bilingual tokenizer for BM25 supporting both Chinese/CJK and English.

    Produces lowercased alphanumeric words plus CJK character unigrams and
    overlapping bigrams so Chinese queries without whitespace match accurately
    without requiring external dictionary dependencies.
    """
    if not text:
        return []

    tokens: List[str] = []
    # English / numeric tokens
    for word in _LATIN_WORD_RE.findall(text):
        tokens.append(word.lower())

    # CJK unigrams + bigrams (handles Chinese proper names & phrases reliably)
    for run in _CJK_RUN_RE.findall(text):
        run_len = len(run)
        for ch in run:
            tokens.append(ch)
        if run_len >= 2:
            for i in range(run_len - 1):
                tokens.append(run[i:i + 2])

    return tokens


def build_bm25_model(documents: List[dict]):
    """Build a bilingual BM25 model that scores reliably even on tiny (1-2 chunk) corpora.

    Uses ``BM25Plus(..., delta=0.0)`` whose IDF ``log((N + 1) / df)`` remains
    strictly positive for N=1..2 while keeping non-matching documents at 0.0.
    """
    tokenized_corpus = [tokenize_for_bm25(doc.get("text", "")) for doc in documents]
    model = BM25Plus(tokenized_corpus, delta=0.0)
    model.avgdl = model.avgdl or 1.0
    model.document_frequency = Counter(term for freqs in model.doc_freqs for term in freqs)
    return model


def merge_bm25_models(parts):
    """Combine immutable BM25Plus postings. Recompute global statistics without re-tokenizing."""
    if len(parts) == 1:
        return parts[0]
    result = copy.copy(parts[0])
    result.doc_freqs = []
    result.doc_len = []
    df = Counter()
    for part in parts:
        result.doc_freqs.extend(part.doc_freqs)
        result.doc_len.extend(part.doc_len)
        if hasattr(part, "document_frequency"):
            df.update(part.document_frequency)
        else:
            df.update(term for freqs in part.doc_freqs for term in freqs)
    result.document_frequency = df
    result.corpus_size = len(result.doc_len)
    result.avgdl = sum(result.doc_len) / result.corpus_size or 1.0
    result.idf = {term: math.log((result.corpus_size + 1) / count) for term, count in df.items()}
    return result


def _resolve_mapped_doc_ids(mapped) -> List[str]:
    """Normalize question_to_doc_mapping value (str or list[str]) to a list of doc_ids."""
    if not mapped:
        return []
    if isinstance(mapped, str):
        return [mapped]
    if isinstance(mapped, (list, tuple, set)):
        return [str(x) for x in mapped if x]
    return []


def retrieve_documents(
    user_query, documents, vectorizer_params, *, tenant_id, qdrant_store,
    batches, bm25_model=None, top_k=5, doc_by_id=None, query_vector=None,
):
    """Fuse Qdrant question and passage hits with optional bilingual BM25."""
    top_k = max(1, min(int(top_k or 5), 60))
    channel_k = max(top_k, 5)
    if doc_by_id is None:
        doc_by_id = {doc["id"]: doc for doc in documents if isinstance(doc, dict) and "id" in doc}

    results = {
        "related_questions": [],
        "related_documents": [],
    }

    q2q_ranked: List[dict] = []
    doc_vec_ranked: List[dict] = []
    bm25_ranked: List[dict] = []

    if query_vector is None:
        query_vector = vectorize_questions([user_query], **vectorizer_params)
    seen_q2q_docs = set()
    question_hits = qdrant_store.search_questions(
        tenant_id, query_vector, limit=channel_k, batches=batches,
    )
    for q_hit in question_hits:
        dist = float(q_hit["distance"])
        for doc_id in _resolve_mapped_doc_ids(q_hit.get("doc_ids")):
            doc = doc_by_id.get(doc_id)
            if doc is None:
                continue
            results["related_questions"].append({
                "question": q_hit["question"], "doc_id": doc_id, "distance": dist,
            })
            if doc_id not in seen_q2q_docs:
                seen_q2q_docs.add(doc_id)
                q2q_ranked.append({
                    "doc_id": doc_id, "text": doc["text"], "source": doc.get("source"),
                    "question_distance": dist, "distance": dist,
                })

    hits = qdrant_store.search_documents(
        tenant_id, query_vector, limit=channel_k, batches=batches,
    )
    for hit in hits:
        doc = doc_by_id.get(hit["doc_id"])
        if doc is not None:
            doc_vec_ranked.append({
                "doc_id": doc["id"], "text": doc["text"],
                "source": doc.get("source"), "distance": hit["distance"],
            })
    if documents and not doc_vec_ranked:
        raise ValueError("Qdrant has no matching documents. Check corpus consistency and reindex.")

    # --- BM25 lexical search channel ---
    if bm25_model is not None and documents:
        logger.info("开始BM25检索...")
        tokenized_query = tokenize_for_bm25(user_query)
        if tokenized_query:
            bm25_scores = np.asarray(bm25_model.get_scores(tokenized_query), dtype="float64")
            k_b = min(channel_k, len(bm25_scores))
            top_indices = np.argsort(bm25_scores)[-k_b:][::-1]

            for idx in top_indices:
                score = float(bm25_scores[idx])
                # Ignore zero-score non-matches so irrelevant chunks aren't injected.
                if score <= 0.0:
                    continue
                if 0 <= idx < len(documents):
                    doc = documents[idx]
                    bm25_ranked.append({
                        "doc_id": doc["id"],
                        "text": doc["text"],
                        "source": doc.get("source"),
                        "bm25_score": score,
                    })
                else:
                    logger.warning("BM25文档索引超出范围: %s", idx)

    # --- Reciprocal Rank Fusion (RRF) across all active channels ---
    fused: Dict[str, dict] = {}

    def _accumulate(channel_items: List[dict], channel_name: str, weight: float = 1.0):
        for rank, item in enumerate(channel_items, start=1):
            doc_id = item["doc_id"]
            contribution = weight / (_RRF_K + rank)
            if doc_id not in fused:
                fused[doc_id] = {
                    "doc_id": doc_id,
                    "text": item["text"],
                    "source": item.get("source"),
                    "rrf_score": contribution,
                    "matched_via": [channel_name],
                }
            else:
                fused[doc_id]["rrf_score"] += contribution
                if channel_name not in fused[doc_id]["matched_via"]:
                    fused[doc_id]["matched_via"].append(channel_name)

            target = fused[doc_id]
            target.setdefault("channel_ranks", {}).setdefault(channel_name, rank)
            if "distance" in item:
                target["distance"] = min(target.get("distance", float("inf")), item["distance"])
            if "question_distance" in item:
                target["question_distance"] = min(
                    target.get("question_distance", float("inf")), item["question_distance"]
                )
            if "bm25_score" in item:
                target["bm25_score"] = max(target.get("bm25_score", 0.0), item["bm25_score"])

    _accumulate(q2q_ranked, "question_vector", weight=1.05)
    _accumulate(doc_vec_ranked, "document_vector", weight=1.0)
    _accumulate(bm25_ranked, "bm25", weight=1.0)

    final_documents = sorted(
        fused.values(),
        key=lambda d: (-d["rrf_score"], d.get("distance", float("inf"))),
    )[:top_k]

    for rank, doc in enumerate(final_documents, 1):
        doc["retrieval_rank"] = rank
        doc["rrf_score"] = round(float(doc["rrf_score"]), 6)

    results["related_documents"] = final_documents
    return results
