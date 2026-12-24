import logging
import re
from typing import Dict, List, Optional

import faiss  # noqa: F401 - kept for callers expecting faiss importable here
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
    return BM25Plus(tokenized_corpus, delta=0.0)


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
    user_query,
    index_questions,
    index_documents,
    questions,
    question_to_doc_mapping,
    documents,
    vectorizer_params,
    bm25_model=None,
    top_k: int = 5,
    doc_by_id: Optional[Dict[str, dict]] = None,
    qdrant_store=None,
    tenant_id: Optional[str] = None,
):
    """Retrieve relevant questions and documents using Hybrid Search + RRF.

    Supports both local C++ FAISS indexes and remote Rust Qdrant collections
    transparently, fusing up to three channels:
      1. Question-to-Question vector similarity (doc2q2q) -> resolved to source chunks
      2. Document-to-Document vector similarity
      3. Bilingual BM25 lexical matching (when ``bm25_model`` is provided)
    """
    try:
        top_k = max(1, min(int(top_k or 5), 20))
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

        # --- Vector search channels: Rust Qdrant OR local C++ FAISS ---
        if qdrant_store is not None and tenant_id:
            query_vector = vectorize_questions([user_query], **vectorizer_params)
            seen_q2q_docs = set()
            for q_hit in qdrant_store.search_questions(tenant_id, query_vector, limit=channel_k):
                q_text = q_hit["question"]
                dist = float(q_hit["distance"])
                for doc_id in _resolve_mapped_doc_ids(q_hit.get("doc_ids")):
                    if doc_id.startswith("processed_"):
                        continue
                    results["related_questions"].append({
                        "question": q_text,
                        "doc_id": doc_id,
                        "distance": dist,
                    })
                    if doc_id not in seen_q2q_docs:
                        doc = doc_by_id.get(doc_id)
                        if doc is not None:
                            seen_q2q_docs.add(doc_id)
                            q2q_ranked.append({
                                "doc_id": doc["id"],
                                "text": doc["text"],
                                "source": doc.get("source"),
                                "question_distance": dist,
                                "distance": dist,
                            })

            for d_hit in qdrant_store.search_documents(tenant_id, query_vector, limit=channel_k):
                if d_hit.get("doc_id") and not str(d_hit["doc_id"]).startswith("processed_"):
                    doc_vec_ranked.append(d_hit)

        elif index_questions is not None or index_documents is not None:
            query_vector = vectorize_questions([user_query], **vectorizer_params)

            if index_questions is not None and index_questions.ntotal > 0:
                expected_dim = index_questions.d
                if query_vector.shape[1] != expected_dim:
                    raise AssertionError(
                        f"查询向量的维度 {query_vector.shape[1]} 不匹配 FAISS 索引的维度 {expected_dim}"
                    )

                k_q = min(channel_k, index_questions.ntotal)
                D_q, I_q = index_questions.search(query_vector, k_q)

                num_related_questions = sum(1 for idx in I_q[0] if idx >= 0)
                logger.info("L2 向量检索找到的相关问题数量: %d", num_related_questions)

                seen_q2q_docs = set()
                for idx, distance in zip(I_q[0], D_q[0]):
                    if 0 <= idx < len(questions):
                        question = questions[idx]
                        mapped_ids = _resolve_mapped_doc_ids(question_to_doc_mapping.get(question))
                        for doc_id in mapped_ids:
                            if doc_id.startswith("processed_"):
                                continue
                            results["related_questions"].append({
                                "question": question,
                                "doc_id": doc_id,
                                "distance": float(distance),
                            })
                            # Resolve Q2Q hit into an actual candidate document for answer generation!
                            if doc_id not in seen_q2q_docs:
                                doc = doc_by_id.get(doc_id)
                                if doc is not None:
                                    seen_q2q_docs.add(doc_id)
                                    q2q_ranked.append({
                                        "doc_id": doc["id"],
                                        "text": doc["text"],
                                        "source": doc.get("source"),
                                        "question_distance": float(distance),
                                        "distance": float(distance),
                                    })
                    elif idx >= 0:
                        logger.warning("问题索引超出范围: %s", idx)

            if index_documents is not None and index_documents.ntotal > 0:
                expected_dim = index_documents.d
                if query_vector.shape[1] != expected_dim:
                    raise AssertionError(
                        f"查询向量的维度 {query_vector.shape[1]} 不匹配文档 FAISS 索引的维度 {expected_dim}"
                    )

                k_d = min(channel_k, index_documents.ntotal)
                D_d, I_d = index_documents.search(query_vector, k_d)

                num_related_documents = sum(1 for idx in I_d[0] if idx >= 0)
                logger.info("L2 向量检索找到的相关文档数量: %d", num_related_documents)

                for idx, distance in zip(I_d[0], D_d[0]):
                    if 0 <= idx < len(documents):
                        doc = documents[idx]
                        if not doc["id"].startswith("processed_"):
                            doc_vec_ranked.append({
                                "doc_id": doc["id"],
                                "text": doc["text"],
                                "source": doc.get("source"),
                                "distance": float(distance),
                            })
                    elif idx >= 0:
                        logger.warning("文档索引超出范围: %s", idx)
        else:
            logger.info("未选择向量搜索，跳过向量检索。")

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
                        if not doc["id"].startswith("processed_"):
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

        for doc in final_documents:
            doc["rrf_score"] = round(float(doc["rrf_score"]), 6)

        results["related_documents"] = final_documents
        return results

    except AssertionError as ae:
        logger.error("AssertionError: %s", ae)
        raise
    except Exception as e:
        logger.error("检索过程中发生错误: %s", e)
        raise
