"""Tenant-scoped ingestion, hybrid Qdrant retrieval and answer generation."""

import os
import re
import shutil
import hashlib
import logging
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import httpx
from openai import OpenAIError

from dotenv import load_dotenv

from metrics import metrics, track_time
from model_config import ModelConfigError, ModelServiceError
from runtime_cache import runtime_cache
from corpus_store import (
    RESERVED_FILES, CorpusCancelled, CorpusError, TenantPaths, check_counts, check_embedding, clear,
    embedding_id, load_snapshot, merge_mappings, publish, snapshot_bytes,
)
from vector_store import VectorSchemaError, get_qdrant_store

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# --- Base locations -------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Root directory under which every tenant gets its own isolated sub-directory.
# Overridable via the TENANT_DATA_ROOT env var (useful for tests / deployments).
TENANTS_ROOT = os.path.join(BASE_DIR, "tenant_data")

# A tenant id must be a safe path component (no separators / traversal).
_VALID_TENANT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _tenants_root():
    """Returns the active tenant-data root (env override wins, read lazily)."""
    return os.getenv("TENANT_DATA_ROOT") or TENANTS_ROOT


def get_tenant_paths(tenant_id):
    """Validate ``tenant_id`` and return its :class:`TenantPaths`.

    Raises ``ValueError`` for ids that are empty or contain characters that
    could be used for path traversal (e.g. ``..`` or ``/``).
    """
    if not isinstance(tenant_id, str) or not _VALID_TENANT_ID.match(tenant_id):
        raise ValueError(
            "Invalid tenant_id. Must be 1-64 chars of [A-Za-z0-9_-]."
        )
    return TenantPaths(tenant_id, _tenants_root())


# --- Small helpers --------------------------------------------------------

def get_generate_questions_func():
    """Returns the imported generate_questions function (lazy import)."""
    from question_generator import generate_questions as imported_generate_questions
    return imported_generate_questions


def _merge_question_mapping(mapping: dict, question: str, doc_id: str) -> None:
    """Record question -> doc_id without silently clobbering duplicate questions."""
    existing = mapping.get(question)
    if existing is None:
        mapping[question] = doc_id
    elif isinstance(existing, str):
        if existing != doc_id:
            mapping[question] = [existing, doc_id]
    elif isinstance(existing, list):
        if doc_id not in existing:
            existing.append(doc_id)


def process_documents_and_questions(documents_list, generate_questions_func):
    """Processes documents and generates questions for each of them.

    Uses bounded concurrency when processing multiple chunks so multi-chunk
    ingestion is 3-4x faster while still calling ``generate_questions_func([doc])``
    per document (preserving compatibility with existing hooks and mocks).
    """
    logger.info("Starting document processing and question generation...")
    logger.info("Number of documents: %d", len(documents_list))

    questions = []
    question_to_doc_mapping = {}

    if not documents_list:
        return questions, question_to_doc_mapping

    max_workers = max(1, min(int(os.getenv("QUESTION_GEN_WORKERS", "4")), len(documents_list)))

    if max_workers == 1:
        per_doc_questions = [generate_questions_func([doc]) for doc in documents_list]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            per_doc_questions = list(pool.map(lambda d: generate_questions_func([d]), documents_list))

    for doc, generated_qs in zip(documents_list, per_doc_questions):
        if not generated_qs:
            continue
        questions.extend(generated_qs)
        for q in generated_qs:
            _merge_question_mapping(question_to_doc_mapping, q, doc["id"])

    logger.info("Document processing finished. Generated %d questions.", len(questions))
    return questions, question_to_doc_mapping


def generate_file_hash(file_path):
    """Generates the SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


# --- Build / update pipeline ---------------------------------------------

def _generate_chunks(directory, names, chunk_sizes):
    from data_loader import load_documents

    chunks = []
    for name in names:
        parts = load_documents(directory, chunk_sizes=chunk_sizes, specific_files=[name])
        if not parts:
            raise CorpusError(f"No readable text extracted from {name}.")
        chunks.extend(parts)
    if not chunks:
        raise CorpusError("No source documents available.")
    questions, mapping = process_documents_and_questions(chunks, get_generate_questions_func())
    if not questions:
        raise CorpusError("No questions generated. Check the server LLM configuration and input text.")
    return chunks, questions, mapping


def _index(paths, *, documents, questions, mapping, files, hashes, params,
           use_bm25, previous=None, sources=(), started=None, source_by_hash=None, before_publish=None):
    from rank_bm25 import BM25Plus
    from retriever import build_bm25_model, merge_bm25_models
    from vectorizer import vectorize_questions, vectorize_documents, verify_vector_consistency

    q_vecs = vectorize_questions(questions, **params)
    d_vecs = vectorize_documents(documents, **params)
    if not q_vecs.size or not d_vecs.size:
        raise CorpusError("No question or document vectors were generated.")
    verify_vector_consistency(q_vecs, len(questions), "question")
    verify_vector_consistency(d_vecs, len(documents), "document")
    if q_vecs.shape[1] != d_vecs.shape[1]:
        raise CorpusError("Question and document vector dimensions do not match.")

    old = previous or {}
    all_docs = old.get("documents", []) + documents
    all_mapping = merge_mappings(dict(old.get("mapping", {})), mapping)
    old_model = old.get("bm25_model")
    model = None
    delta = {"documents": documents, "questions": questions, "mapping": mapping, "bm25_model": None}
    if use_bm25:
        if isinstance(old_model, BM25Plus) and old_model.delta == 0.0:
            delta["bm25_model"] = build_bm25_model(documents)
            model = merge_bm25_models([old_model, delta["bm25_model"]])
        else:
            model, delta = build_bm25_model(all_docs), None

    snapshot = {
        "documents": all_docs, "questions": old.get("questions", []) + questions,
        "mapping": all_mapping, "embedding_id": embedding_id(params),
        "files": sorted(set(old.get("files", [])) | set(files)),
        "hashes": sorted(set(old.get("hashes", [])) | set(hashes)),
        "source_by_hash": source_by_hash or {},
        "bm25_model": model, "segments": old.get("segments", []),
    }
    counts = publish(paths, snapshot, old.get("batches", []), q_vecs, d_vecs, sources,
                     delta=delta, started=started, before_publish=before_publish)
    return {
        "status": "Vector database built/updated successfully.",
        "vector_backend": "qdrant", "incremental": bool(previous),
        "total_questions": counts["questions"], "total_documents": counts["documents"],
        "qdrant_questions_count": counts["questions"], "qdrant_documents_count": counts["documents"],
        "new_files_processed_count": len(files), "new_chunks_count": len(documents),
        "bm25_enabled": bool(use_bm25), "active_batches": len(snapshot["batches"]),
        "build_ms": snapshot["build_ms"], "snapshot_bytes": snapshot_bytes(paths, snapshot),
    }


def build_or_update_database(tenant_id, uploaded_file_paths, chunk_sizes,
                             vectorizer_params, use_bm25=None, *, corpus_epoch=None, before_publish=None):
    """Build the delta under a shared-volume writer lock, keeping the old snapshot readable."""
    paths = get_tenant_paths(tenant_id)
    try:
        with paths.writer(), tempfile.TemporaryDirectory(dir=paths.tenant_dir) as staging:
            started = time.monotonic()
            if corpus_epoch is not None and paths.epoch() != corpus_epoch:
                raise CorpusCancelled("The corpus was cleared after the upload was queued.")
            previous = load_snapshot(paths, fresh=True)
            if previous:
                check_embedding(previous, vectorizer_params)
                check_counts(paths, previous)

            if use_bm25 is None:
                use_bm25 = previous is None or previous.get("bm25_model") is not None
            known = set((previous or {}).get("hashes", []))
            hashes, names, staged = set(), [], []
            source_by_hash = dict((previous or {}).get("source_by_hash", {}))
            published_names = {}
            os.makedirs(paths.documents_dir, exist_ok=True)
            for src in uploaded_file_paths:
                digest = generate_file_hash(src)
                original = name = os.path.basename(src)
                if digest in hashes or digest in known:
                    published_names[original] = source_by_hash.get(digest, original)
                    continue
                if name in RESERVED_FILES:
                    raise CorpusError(f"Reserved filename: {name}")
                dest = Path(paths.documents_dir, name)
                if dest.exists() or name in names:
                    name = f"{dest.stem}_{digest[:12]}{dest.suffix}"
                if Path(paths.documents_dir, name).exists() or name in names:
                    raise CorpusError(f"Source name conflict: {name}")
                staged.append(Path(staging, name))
                shutil.copyfile(src, staged[-1])
                hashes.add(digest)
                names.append(name)
                source_by_hash[digest] = published_names[original] = name

            if not names:
                return {"status": "No new documents to process.", "vector_backend": "qdrant",
                        "new_files_processed_count": 0, "new_chunks_count": 0, "published_names": published_names}
            docs, qs, mapping = _generate_chunks(staging, names, chunk_sizes)
            result = _index(
                paths, documents=docs, questions=qs, mapping=mapping, files=names,
                hashes=hashes, params=vectorizer_params, use_bm25=use_bm25,
                previous=previous, sources=staged, started=started,
                source_by_hash=source_by_hash, before_publish=before_publish,
            )
            return dict(result, published_names=published_names)
    except ModelConfigError as exc:
        return {"error": str(exc), "status_code": 503}
    except (CorpusError, VectorSchemaError) as exc:
        return {"error": str(exc), "status_code": 409}
    except (httpx.HTTPError, OpenAIError, ModelServiceError) as exc:
        logger.warning("Ingestion dependency failed: %s", type(exc).__name__)
        return {"error": "Indexing service unavailable. The previous corpus remains active.", "status_code": 503}


def reindex_database(tenant_id, vectorizer_params, *, from_sources=False, chunk_sizes=(1000,), use_bm25=True):
    """Explicit server-side migration. Never read an unverified pickle or an old vector file."""
    paths = get_tenant_paths(tenant_id)
    with paths.writer():
        started = time.monotonic()
        if from_sources:
            names = paths.source_names()
            docs, qs, mapping = _generate_chunks(paths.documents_dir, names, chunk_sizes)
            hashes = [generate_file_hash(Path(paths.documents_dir, name)) for name in names]
            source_by_hash = dict(zip(hashes, names))
        else:
            old = load_snapshot(paths, fresh=True)
            if not old:
                raise CorpusError("No saved corpus. Upload documents first or use --from-files.")
            docs, qs, mapping = old["documents"], old["questions"], old["mapping"]
            names, hashes = old["files"], old["hashes"]
            source_by_hash = old.get("source_by_hash", {})
            use_bm25 = old.get("bm25_model") is not None
        return _index(
            paths, documents=docs, questions=qs, mapping=mapping, files=names,
            hashes=hashes, params=vectorizer_params, use_bm25=use_bm25, started=started,
            source_by_hash=source_by_hash,
        )


# --- Query pipeline -------------------------------------------------------

def _prepare_retrieval_and_graph(
    tenant_id: str,
    user_query: str,
    vectorizer_params: dict,
    use_bm25: bool = False,
    use_graph: bool = False,
    top_k: int = 5,
    use_rerank: Optional[bool] = None,
    auto_route: bool = False,
) -> dict:
    """Run optional automatic routing, parallel hybrid+graph fan-out, and Cross-Encoder reranking."""
    from retriever import retrieve_documents
    from reranker import is_reranker_configured, rerank_documents
    from decision_client import is_decision_configured, route_query

    paths = get_tenant_paths(tenant_id)
    try:
        artifacts = load_snapshot(paths)
        if not artifacts:
            return {"error": "Missing required files: corpus metadata. Please build the database first."}
        check_embedding(artifacts, vectorizer_params)
    except ModelConfigError as exc:
        return {"error": str(exc), "status_code": 503}
    except CorpusError as exc:
        return {"error": str(exc), "status_code": 409}

    effective_bm25 = bool(use_bm25)
    effective_graph = bool(use_graph)
    effective_rerank = is_reranker_configured() if use_rerank is None else bool(use_rerank)
    routing_decision = None

    if auto_route and is_decision_configured():
        from graph_builder import is_neo4j_reachable
        bm25_avail = artifacts.get("bm25_model") is not None
        graph_avail, _ = is_neo4j_reachable(timeout_seconds=0.5)
        rerank_avail = is_reranker_configured()
        routing_decision = route_query(
            user_query,
            bm25_available=bm25_avail,
            graph_available=graph_avail,
            rerank_available=rerank_avail,
        )
        if routing_decision:
            effective_bm25 = effective_bm25 or routing_decision["use_bm25"]
            effective_graph = effective_graph or routing_decision["use_graph"]
            effective_rerank = routing_decision["use_rerank"] if use_rerank is None else bool(use_rerank)

    # Fetch wider first-stage candidate pool when second-stage neural reranking is enabled.
    candidate_k = max(int(top_k or 5) * 3, 12) if (effective_rerank and is_reranker_configured()) else int(top_k or 5)

    def _run_retrieval():
        if effective_bm25 and artifacts.get("bm25_model") is None:
            return {"error": "Missing required files: BM25 index. Rebuild with BM25 enabled."}
        try:
            with track_time(metrics.retrieval_duration):
                results = retrieve_documents(
                    user_query=user_query, documents=artifacts["documents"],
                    vectorizer_params=vectorizer_params,
                    bm25_model=artifacts["bm25_model"] if effective_bm25 else None,
                    top_k=candidate_k, doc_by_id=artifacts["doc_by_id"],
                    qdrant_store=get_qdrant_store(), tenant_id=tenant_id,
                    batches=artifacts["batches"],
                )
            return {"retrieval_results": results}
        except ModelConfigError as exc:
            return {"error": str(exc), "status_code": 503}
        except (httpx.HTTPError, OpenAIError, ModelServiceError) as exc:
            logger.warning("Retrieval dependency failed: %s", type(exc).__name__)
            return {"error": "Qdrant or embedding service unavailable.", "status_code": 503}
        except Exception:
            logger.exception("Corpus retrieval failed")
            return {"error": "Document retrieval failed. Check corpus consistency and embedding configuration."}

    # Parallel fan-out: execute hybrid retrieval and graph lookup simultaneously!
    if effective_graph:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_ret = pool.submit(_run_retrieval)
            fut_graph = pool.submit(_get_graph_context, user_query, tenant_id)
            ret_payload = fut_ret.result()
            graph_context = fut_graph.result() or None
    else:
        ret_payload = _run_retrieval()
        graph_context = None

    if "error" in ret_payload:
        return ret_payload

    retrieval_results = ret_payload["retrieval_results"]
    related_docs = retrieval_results.get("related_documents") or []
    related_qs = retrieval_results.get("related_questions") or []
    graph_summary = graph_context.get("summary") if graph_context else None

    # Second-stage Cross-Encoder Reranking
    if effective_rerank and related_docs and is_reranker_configured():
        related_docs = rerank_documents(user_query, related_docs, top_n=int(top_k or 5))
    else:
        related_docs = related_docs[:int(top_k or 5)]

    related_docs = [dict(doc, final_rank=i) for i, doc in enumerate(related_docs, 1)]
    return {
        "related_documents": related_docs,
        "related_questions": related_qs,
        "graph_context": graph_context,
        "graph_summary": graph_summary,
        "effective_graph": effective_graph,
        "routing_decision": routing_decision,
    }


def _answer_context(docs):
    if len(docs) == 1:
        return docs[0].get("text") or ""
    return "\n\n".join(f"[{i}] {doc['text']}" for i, doc in enumerate(docs, 1) if doc.get("text"))


def query_documents(
    tenant_id,
    user_query,
    vectorizer_params,
    use_bm25=False,
    use_graph=False,
    top_k=5,
    use_cache=True,
    use_rerank=None,
    auto_route=False,
    check_groundedness_flag=False,
):
    """Queries a tenant's vector database with L1/L2 caching, parallel hybrid+graph fan-out, reranking & decision guard."""
    from answer_generator import generate_final_answer
    from decision_client import check_groundedness

    cache_key = None
    graph_version = None
    from decision_client import is_decision_configured
    if use_cache and (use_graph or (auto_route and is_decision_configured())):
        graph_version = _graph_revision(tenant_id)
        if graph_version is None:
            use_cache = False
    if use_cache and os.getenv("DISABLE_QUERY_CACHE", "0") != "1":
        corpus_ver = runtime_cache.get_corpus_version(tenant_id)
        from model_config import answer_cache_tag

        model_tag = repr((
            embedding_id(vectorizer_params), answer_cache_tag(), get_tenant_paths(tenant_id).signature(),
            use_rerank, auto_route, check_groundedness_flag, graph_version,
        ))
        cache_key = runtime_cache.make_query_key(
            tenant_id, corpus_ver, user_query, bool(use_bm25), bool(use_graph), int(top_k or 5), model_tag
        )
        cached = runtime_cache.get_query_result(cache_key)
        if cached is not None:
            hit = dict(cached)
            hit["cache_hit"] = True
            return hit

    prep = _prepare_retrieval_and_graph(
        tenant_id=tenant_id,
        user_query=user_query,
        vectorizer_params=vectorizer_params,
        use_bm25=use_bm25,
        use_graph=use_graph,
        top_k=top_k,
        use_rerank=use_rerank,
        auto_route=auto_route,
    )
    if "error" in prep:
        return prep

    related_docs = prep["related_documents"]
    related_qs = prep["related_questions"]
    graph_context = prep["graph_context"]
    graph_summary = prep["graph_summary"]
    effective_graph = prep["effective_graph"]
    routing_decision = prep["routing_decision"]

    if not related_docs and not related_qs and not graph_summary:
        return {
            "answer": "No relevant documents found for your query.",
            "related_documents": [],
            "related_questions": [],
            "graph_context": graph_context if graph_context else None,
            "graph_enhanced": False,
            "routing_decision": routing_decision,
            "cache_hit": False,
        }

    try:
        context = _answer_context(related_docs)
        if graph_summary:
            final_answer = generate_final_answer(context, user_query, graph_context=graph_summary)
        else:
            final_answer = generate_final_answer(context, user_query)

        groundedness = None
        if check_groundedness_flag:
            groundedness = check_groundedness(
                user_query, context, final_answer, documents=related_docs, graph_summary=graph_summary,
            )

        response = {
            "answer": final_answer,
            "related_documents": related_docs,
            "related_questions": related_qs,
            "cache_hit": False,
        }
        if routing_decision is not None:
            response["routing_decision"] = routing_decision
        if groundedness is not None:
            response["groundedness"] = groundedness
        if effective_graph:
            response["graph_context"] = graph_context if graph_context else None
            response["graph_enhanced"] = bool(graph_summary)
            if graph_summary:
                logger.info(
                    "Graph-enhanced answer generated with %d entities, %d relations",
                    len(graph_context.get("entities", [])),
                    len(graph_context.get("relations", [])),
                )

        if cache_key is not None and (not groundedness or groundedness.get("fully_checked")):
            ttl = float(os.getenv("QUERY_CACHE_TTL_SECONDS", "300"))
            runtime_cache.set_query_result(cache_key, response, ttl_seconds=ttl)

        return response
    except ModelConfigError as exc:
        return {"error": str(exc), "status_code": 503}
    except (httpx.HTTPError, OpenAIError, ModelServiceError) as exc:
        logger.warning("Generation dependency failed: %s", type(exc).__name__)
        return {"error": "Generation service unavailable or response incomplete.", "status_code": 503}


def stream_query_documents(
    tenant_id: str,
    user_query: str,
    vectorizer_params: dict,
    use_bm25: bool = False,
    use_graph: bool = False,
    top_k: int = 5,
    use_rerank: Optional[bool] = None,
    auto_route: bool = False,
    check_groundedness_flag: bool = False,
):
    """Generator yielding structured SSE events (meta -> delta* -> done) for low TTFT."""
    from answer_generator import generate_final_answer_stream
    from decision_client import check_groundedness

    prep = _prepare_retrieval_and_graph(
        tenant_id=tenant_id,
        user_query=user_query,
        vectorizer_params=vectorizer_params,
        use_bm25=use_bm25,
        use_graph=use_graph,
        top_k=top_k,
        use_rerank=use_rerank,
        auto_route=auto_route,
    )
    if "error" in prep:
        yield {"event": "error", "data": {"detail": prep["error"]}}
        return

    related_docs = prep["related_documents"]
    related_qs = prep["related_questions"]
    graph_context = prep["graph_context"]
    graph_summary = prep["graph_summary"]
    effective_graph = prep["effective_graph"]
    routing_decision = prep["routing_decision"]

    yield {
        "event": "meta",
        "data": {
            "source_documents": [
                {
                    "id": d.get("doc_id") or d.get("id"),
                    "text": d.get("text", ""),
                    "source": d.get("source"),
                    "distance": d.get("distance"),
                    "question_distance": d.get("question_distance"),
                    "bm25_score": d.get("bm25_score"),
                    "rrf_score": d.get("rrf_score"),
                    "rerank_score": d.get("rerank_score"),
                    "matched_via": d.get("matched_via"),
                    "channel_ranks": d.get("channel_ranks"),
                    "retrieval_rank": d.get("retrieval_rank"),
                    "final_rank": d.get("final_rank"),
                }
                for d in related_docs
            ],
            "related_questions": related_qs,
            "graph_context": graph_context if effective_graph else None,
            "graph_enhanced": bool(graph_summary) if effective_graph else None,
            "routing_decision": routing_decision,
        },
    }

    if not related_docs and not related_qs and not graph_summary:
        msg = "No relevant documents found for your query."
        yield {"event": "delta", "data": {"content": msg}}
        yield {"event": "done", "data": {"answer": msg}}
        return

    context = _answer_context(related_docs)
    full_chunks = []
    try:
        for token in generate_final_answer_stream(context, user_query, graph_context=graph_summary):
            full_chunks.append(token)
            yield {"event": "delta", "data": {"content": token}}
        full_answer = "".join(full_chunks)
        done_payload = {"answer": full_answer}
        if check_groundedness_flag:
            done_payload["groundedness"] = check_groundedness(
                user_query, context, full_answer, documents=related_docs, graph_summary=graph_summary,
            )
        yield {"event": "done", "data": done_payload}
    except Exception as e:
        logger.error("Streaming answer generation failed: %s", type(e).__name__)
        yield {"event": "error", "data": {"detail": "Answer generation failed."}}


def get_previous_questions(tenant_id):
    try:
        snapshot = load_snapshot(get_tenant_paths(tenant_id))
        return list(snapshot["questions"]) if snapshot else []
    except CorpusError:
        return []


def get_tenant_corpus_stats(tenant_id: str) -> dict:
    from model_config import embedding_params

    paths = get_tenant_paths(tenant_id)
    snapshot, error, unreferenced = None, None, None
    try:
        snapshot = load_snapshot(paths)
        if snapshot:
            check_embedding(snapshot, embedding_params())
            visible = check_counts(paths, snapshot)
            total = get_qdrant_store().counts(tenant_id)
            unreferenced = {kind: max(0, total[kind] - count) for kind, count in visible.items()}
    except CorpusError as exc:
        error = str(exc)
    except httpx.HTTPError:
        error = "Qdrant is unavailable. Check the server configuration."

    files = snapshot["files"] if snapshot else paths.source_names()
    if not snapshot and files and not error:
        error = "Source documents exist without a published index. Rebuild from the saved files."
    return {
        "tenant_id": tenant_id,
        "ready": bool(snapshot and not error),
        "index_issue": error,
        "files": files, "file_count": len(files),
        "total_chunks": len(snapshot["documents"]) if snapshot else 0,
        "total_questions": len(snapshot["questions"]) if snapshot else 0,
        "bm25_available": bool(snapshot and snapshot.get("bm25_model") is not None),
        "sample_questions": snapshot["questions"][:12] if snapshot else [],
        "snapshot_bytes": snapshot_bytes(paths, snapshot) if snapshot else 0,
        "build_ms": snapshot.get("build_ms") if snapshot else None,
        "active_batches": len(snapshot["batches"]) if snapshot else 0,
        "active_segments": len(snapshot.get("segments", [])) if snapshot else 0,
        "unreferenced_points": unreferenced,
    }


def clear_tenant_corpus(tenant_id: str) -> dict:
    existed = clear(get_tenant_paths(tenant_id))
    return {
        "status": "Corpus cleared successfully." if existed else "Corpus was already empty.",
        "tenant_id": tenant_id,
        "cleared": existed,
    }


def verify_data_consistency_core(tenant_id):
    """Compare the signed snapshot, question mapping, BM25 and published Qdrant points."""
    from model_config import embedding_params

    paths = get_tenant_paths(tenant_id)
    try:
        snapshot = load_snapshot(paths, fresh=True)
        if snapshot is None:
            return ["Warning: Corpus metadata does not exist. Upload documents first."]
        check_embedding(snapshot, embedding_params())
        counts = check_counts(paths, snapshot)
        report = [
            f"Info: Qdrant documents: {counts['documents']}, questions: {counts['questions']}.",
            "Info: Metadata and question mapping verified.",
        ]
        if not snapshot.get("embedding_id"):
            report.append("Info: Legacy metadata, original embedding model was not recorded.")
        missing = set(snapshot["files"]) - set(paths.source_names())
        if missing:
            report.append(f"Warning: {len(missing)} source file(s) missing.")
        return report
    except CorpusError as exc:
        return [f"Error: {exc}"]
    except httpx.HTTPError:
        return ["Error: Qdrant unavailable. Unable to verify vector counts."]


# --- Orchestration helpers (thin wrappers used by the API layer) ----------

def handle_document_processing_pipeline(tenant_id, uploaded_file_paths_list,
                                        chunk_sizes_list, vectorizer_config,
                                        build_bm25_flag, *, corpus_epoch=None, before_publish=None):
    """Orchestrates the document processing pipeline for a tenant."""
    logger.info("[tenant=%s] Process documents: %d file(s)", tenant_id, len(uploaded_file_paths_list))

    result = build_or_update_database(
        tenant_id=tenant_id,
        uploaded_file_paths=uploaded_file_paths_list,
        chunk_sizes=chunk_sizes_list,
        vectorizer_params=vectorizer_config,
        use_bm25=build_bm25_flag,
        corpus_epoch=corpus_epoch, before_publish=before_publish,
    )
    logger.info("Processing result: %s", result)
    return result


def handle_query_pipeline(
    tenant_id,
    user_query_text,
    vectorizer_config,
    use_bm25_flag,
    use_graph=False,
    top_k=5,
    use_rerank=None,
    auto_route=False,
    check_groundedness_flag=False,
):
    """Orchestrates the query pipeline for a tenant."""
    logger.info("[tenant=%s] Query length %d", tenant_id, len(user_query_text))

    result = query_documents(
        tenant_id=tenant_id,
        user_query=user_query_text,
        vectorizer_params=vectorizer_config,
        use_bm25=use_bm25_flag,
        use_graph=use_graph,
        top_k=top_k,
        use_rerank=use_rerank,
        auto_route=auto_route,
        check_groundedness_flag=check_groundedness_flag,
    )

    logger.info("Query result keys: %s", list(result.keys()))
    return result


def _graph_revision(tenant_id):
    from graph_builder import GraphQuerier, is_neo4j_reachable

    try:
        if not is_neo4j_reachable(timeout_seconds=0.5)[0]:
            return None
        with GraphQuerier(os.getenv("NEO4J_URI", "bolt://localhost:7687"),
                          os.getenv("NEO4J_USER", "neo4j"),
                          os.getenv("NEO4J_PASSWORD", ""), tenant_id=tenant_id) as querier:
            return querier.revision(tenant_id)
    except Exception:
        logger.warning("Cannot verify graph revision. Skipping the answer cache.")
        return None


def _get_graph_context(query: str, tenant_id: Optional[str] = None) -> dict:
    """Extract relevant tenant-scoped, ontology-enriched knowledge graph context."""
    try:
        from graph_builder import GraphQuerier, is_neo4j_reachable

        neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        neo4j_password = os.getenv("NEO4J_PASSWORD", "")

        reachable, err = is_neo4j_reachable(neo4j_uri, timeout_seconds=0.8)
        if not reachable:
            logger.debug("Neo4j unreachable (%s); skipping graph context", err)
            return {}

        with GraphQuerier(neo4j_uri, neo4j_user, neo4j_password, tenant_id=tenant_id) as querier:
            result = querier.context_for_query(query, _extract_keywords(query), tenant_id)
        unique_entities = result.entities
        unique_relations = result.relations

        summary = ""
        if unique_entities:
            summary += "相关实体：\n"
            for e in unique_entities[:10]:
                alias_str = f" [别名: {', '.join(e['aliases'][:4])}]" if e.get("aliases") else ""
                attrs = e.get("attributes") or {}
                attr_str = f" ({', '.join(f'{k}={v}' for k, v in list(attrs.items())[:4])})" if attrs else ""
                desc = f": {e.get('description')}" if e.get("description") else ""
                summary += f"- {e['name']} ({e.get('type', 'Concept')}){alias_str}{attr_str}{desc}\n"

        if unique_relations:
            summary += "\n相关关系：\n"
            for r in unique_relations[:15]:
                conf = r.get("confidence")
                conf_str = f" [conf={conf:.2f}]" if isinstance(conf, (int, float)) else ""
                summary += f"- {r.get('source')} --[{r.get('relation')}]--> {r.get('target')}{conf_str}\n"

        return {
            "entities": unique_entities[:10],
            "relations": unique_relations[:15],
            "summary": summary.strip() if summary else None,
        }

    except Exception as e:
        logger.warning("Graph context extraction failed: %s", e)
        return {}


_CN_STOP_PHRASES = (
    "分别叫什么名字", "是什么关系", "有几个", "是多少", "怎么样", "为什么",
    "在哪里", "在什么地方", "指的是", "有哪些", "怎么", "如何", "什么",
    "哪里", "分别", "后来", "以及", "还是", "或者", "因为", "所以",
    "可以", "需要", "应该", "关于", "对于", "请问", "告诉我",
    "谁", "是", "的", "了", "吗", "呢", "啊", "吧", "和", "与", "跟", "在", "有", "到",
)
_CN_SPLIT_RE = re.compile(
    "|".join(re.escape(p) for p in sorted(_CN_STOP_PHRASES, key=len, reverse=True))
)
_EN_STOP_WORDS = {
    "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "about",
    "does", "do", "did", "can", "could", "tell", "me",
}


def _extract_keywords(text: str) -> list:
    """Extract potential entity keywords from Chinese or English queries."""
    if not text:
        return []

    raw_parts = re.split(r'[\s,，。！？?!、；;：:""\'\'（）()\[\]【】《》]+', text)

    keywords: List[str] = []
    seen = set()

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        sub_parts = _CN_SPLIT_RE.split(part)
        for sub in sub_parts:
            sub = sub.strip()
            if len(sub) < 2:
                continue
            if sub.lower() in _EN_STOP_WORDS:
                continue
            if sub not in seen:
                seen.add(sub)
                keywords.append(sub)

    keywords.sort(key=len, reverse=True)
    return keywords
