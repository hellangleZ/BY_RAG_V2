"""Tenant-scoped ingestion, hybrid Qdrant retrieval and answer generation."""

import os
import re
import shutil
import hashlib
import logging
import tempfile
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import List, Optional

import httpx
from openai import OpenAIError

from dotenv import load_dotenv

from metrics import metrics, track_time
from model_config import ModelConfigError, ModelServiceError, OutputLimitReached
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

# A slow optional decision call may outlive the retrieval deadline. Limit the
# number in flight and let them finish without holding up answers.
_ROUTE_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="query-route")


def _elapsed_ms(start):
    return round((time.perf_counter() - start) * 1000, 1)


def _timed(timings, stage, fn, *args, **kwargs):
    start = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        timings[stage] = _elapsed_ms(start)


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
    from vectorizer import vectorize_questions
    from reranker import is_reranker_configured, rerank_documents
    from decision_client import is_decision_configured, select_channels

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

    timings = {}
    limit = int(top_k or 5)
    bm25_available = artifacts.get("bm25_model") is not None
    if use_bm25 and not bm25_available:
        return {"error": "Missing required files: BM25 index. Rebuild with BM25 enabled."}

    def choose(skip_remote=False):
        return select_channels(
            user_query, skip_remote=skip_remote,
            auto=auto_route, bm25=use_bm25, graph=use_graph, rerank=use_rerank,
            bm25_available=bm25_available, rerank_available=is_reranker_configured(),
        )

    def route_during_embedding():
        start = time.perf_counter()
        route_timings = {}
        pending = _ROUTE_POOL.submit(_timed, route_timings, "route", choose)
        try:
            vector = _timed(timings, "embedding", vectorize_questions, [user_query], **vectorizer_params)
            try:
                route = pending.result(timeout=1.0)
                timings.update(route_timings)
            except FutureTimeout:
                route = choose(skip_remote=True)
                timings["route"] = _elapsed_ms(start)
            return route, vector
        finally:
            pending.cancel()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            with track_time(metrics.retrieval_duration):
                if auto_route and is_decision_configured():
                    route, vector = route_during_embedding()
                else:
                    route, vector = choose(), None
                graph = None
                if route["use_graph"]:
                    graph = pool.submit(_timed, timings, "graph", _get_graph_context, user_query, tenant_id)
                if vector is None:
                    vector = _timed(timings, "embedding", vectorize_questions, [user_query], **vectorizer_params)
                candidate_k = max(limit * 3, 12) if route["use_rerank"] else limit
                results = _timed(
                    timings, "retrieval", retrieve_documents,
                    user_query=user_query, documents=artifacts["documents"],
                    vectorizer_params=vectorizer_params, query_vector=vector,
                    bm25_model=artifacts["bm25_model"] if route["use_bm25"] else None,
                    top_k=candidate_k, doc_by_id=artifacts["doc_by_id"],
                    qdrant_store=get_qdrant_store(), tenant_id=tenant_id, batches=artifacts["batches"],
                )
            docs = results.get("related_documents") or []
            if route["use_rerank"] and docs:
                docs = _timed(timings, "rerank", rerank_documents, user_query, docs, top_n=limit)
                route["use_rerank"] = bool(docs and all("rerank_score" in doc for doc in docs))
                route["rerank_status"] = "applied" if route["use_rerank"] else "fallback"
            else:
                route["use_rerank"] = False
                docs = docs[:limit]
            graph_context = graph.result() if graph is not None else None
    except ModelConfigError as exc:
        return {"error": str(exc), "status_code": 503}
    except (httpx.HTTPError, OpenAIError, ModelServiceError) as exc:
        logger.warning("Retrieval dependency failed: %s", type(exc).__name__)
        return {"error": "Qdrant or embedding service unavailable.", "status_code": 503}
    except Exception:
        logger.exception("Corpus retrieval failed")
        return {"error": "Document retrieval failed. Check corpus consistency and embedding configuration."}

    summary = (graph_context or {}).get("summary")
    if not route["use_graph"]:
        route["graph_status"] = "skipped"
    elif not graph_context:
        route["graph_status"] = "unavailable"
    else:
        route["graph_status"] = "hit" if summary else "no_match"

    logger.info("Query channels source=%s graph=%s reason=%s bm25=%s rerank=%s durations_ms=%s",
                route["route_source"], route["graph_status"], route["graph_reason"],
                route["use_bm25"], route["rerank_status"], timings)
    return {
        "related_documents": [dict(doc, final_rank=i) for i, doc in enumerate(docs, 1)],
        "related_questions": results.get("related_questions") or [],
        "graph_context": graph_context or None, "graph_summary": summary,
        "effective_graph": route["use_graph"], "routing_decision": route, "timings_ms": timings,
    }


def retrieval_metadata(result):
    """Public evidence format shared by retrieval, ordinary Q&A and SSE."""
    fields = (
        "source", "distance", "question_distance", "bm25_score", "rrf_score", "rerank_score",
        "matched_via", "channel_ranks", "retrieval_rank", "final_rank",
    )
    documents = [
        {"id": doc.get("doc_id") or doc.get("id"), "text": doc.get("text", ""),
         **{field: doc.get(field) for field in fields}}
        for doc in result.get("related_documents") or []
    ]
    graph = result.get("graph_context")
    return {
        "source_documents": documents, "related_questions": result.get("related_questions") or [],
        "graph_context": graph,
        "graph_enhanced": result.get("graph_enhanced", bool(graph and graph.get("summary"))),
        "routing_decision": result.get("routing_decision"),
        "timings_ms": dict(result.get("timings_ms") or {}),
    }


def retrieve_evidence(tenant_id, user_query, vectorizer_params, **channels):
    """Fetch ranked evidence without invoking answer generation, verification or the answer cache."""
    result = _prepare_retrieval_and_graph(tenant_id, user_query, vectorizer_params, **channels)
    return result if "error" in result else retrieval_metadata(result)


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
    if use_cache and (use_graph or auto_route):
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
            hit["timings_ms"] = {}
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
    timings = prep.get("timings_ms", {})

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
        generation_start = time.perf_counter()
        if graph_summary:
            final_answer = generate_final_answer(context, user_query, graph_context=graph_summary)
        else:
            final_answer = generate_final_answer(context, user_query)

        timings["generation"] = _elapsed_ms(generation_start)
        groundedness = None
        if check_groundedness_flag:
            groundedness = _timed(timings, "verify", check_groundedness,
                user_query, context, final_answer, documents=related_docs, graph_summary=graph_summary,
            )

        response = {
            "answer": final_answer,
            "timings_ms": timings,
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

        route = routing_decision or {}
        degraded = (route.get("route_source") == "fallback" or route.get("graph_status") == "unavailable"
                    or route.get("rerank_status") == "fallback")
        if cache_key is not None and not degraded and (not groundedness or groundedness.get("fully_checked")):
            ttl = float(os.getenv("QUERY_CACHE_TTL_SECONDS", "300"))
            runtime_cache.set_query_result(cache_key, response, ttl_seconds=ttl)

        return response
    except ModelConfigError as exc:
        return {"error": str(exc), "status_code": 503}
    except (httpx.HTTPError, OpenAIError, ModelServiceError) as exc:
        if isinstance(exc, OutputLimitReached):
            return {"error": "回答达到模型输出上限，内容可能不完整。请缩小问题范围或调高服务端输出上限。", "status_code": 503}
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
    """Stream evidence, answer, optional verification and an explicit terminal event."""
    started = time.perf_counter()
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
    graph_summary = prep["graph_summary"]
    timings = prep.get("timings_ms", {})

    yield {"event": "meta", "data": retrieval_metadata(prep)}

    if not related_docs and not related_qs and not graph_summary:
        msg = "No relevant documents found for your query."
        yield {"event": "delta", "data": {"content": msg}}
        yield {"event": "done", "data": {"answer": msg}}
        return

    context = _answer_context(related_docs)
    full_chunks = []
    generation_start = time.perf_counter()
    try:
        for token in generate_final_answer_stream(context, user_query, graph_context=graph_summary):
            if not full_chunks:
                timings["first_text"] = _elapsed_ms(started)
            full_chunks.append(token)
            yield {"event": "delta", "data": {"content": token}}
    except Exception as exc:
        limited = isinstance(exc, OutputLimitReached)
        logger.warning("Streaming stopped (%s), received_text=%s", type(exc).__name__, bool(full_chunks))
        yield {"event": "error", "data": {
            "code": "output_limit" if limited else "interrupted",
            "detail": ("达到模型输出上限，请缩小问题范围或调高服务端输出上限。" if limited
                       else "回答生成中断，请重新提问。"),
        }}
        return

    timings["generation"] = _elapsed_ms(generation_start)
    full_answer = "".join(full_chunks)
    done_payload = {"answer": full_answer, "timings_ms": timings}
    if check_groundedness_flag:
        yield {"event": "verifying", "data": {"timings_ms": dict(timings)}}
        done_payload["groundedness"] = _timed(
            timings, "verify", check_groundedness,
            user_query, context, full_answer, documents=related_docs, graph_summary=graph_summary,
        )
    logger.info("Answer complete durations_ms=%s", timings)
    yield {"event": "done", "data": done_payload}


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
                description = f" · {r['description']}" if r.get("description") else ""
                summary += f"- {r.get('source')} --[{r.get('relation')}]--> {r.get('target')}{description}{conf_str}\n"

        return {
            "entities": unique_entities[:10],
            "relations": unique_relations[:15],
            "summary": summary.strip() if summary else None,
        }

    except Exception as e:
        logger.warning("Graph context extraction failed: %s", type(e).__name__)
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
