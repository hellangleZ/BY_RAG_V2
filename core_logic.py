"""Core business logic for the document QA system.

This module is intentionally free of any web-framework code so it can be reused
by the FastAPI service, and unit-tested in isolation.

Multi-tenancy
-------------
All persistent artefacts (FAISS indexes, pickled question/document lists, the
BM25 model and the uploaded source documents) are stored *per tenant* under
``<BASE_DIR>/tenant_data/<tenant_id>/``.  Every public function therefore takes a
``tenant_id`` argument and operates only on that tenant's data, giving complete
data isolation between tenants.

Heavy/optional dependencies
---------------------------
``faiss``, ``sentence_transformers`` and ``rank_bm25`` are only imported inside
the functions that actually need them.  This keeps the module importable (e.g.
for the auth/API layer and its tests) in environments where the ML stack is not
installed.
"""

import os
import re
import shutil
import hashlib
import logging
import tempfile
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from dotenv import load_dotenv

from metrics import metrics, track_time
from runtime_cache import runtime_cache
from secure_pickle import secure_pickle_dump, secure_pickle_load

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

# Per-tenant reentrant locks to prevent concurrent build/query/clear races.
# Held only through weak references, so a lock disappears as soon as no caller is
# using it: public registration can create unlimited tenants without growing this
# registry, while a lock that is currently held always stays alive (its holder
# keeps a strong reference), so concurrent callers of one tenant still share it.
_TENANT_LOCKS_GUARD = threading.Lock()
_TENANT_LOCKS: "weakref.WeakValueDictionary[str, threading.RLock]" = weakref.WeakValueDictionary()

# Mtime-validated LRU cache of loaded FAISS indexes & pickled tenant artifacts.
_TENANT_CACHE_LOCK = threading.Lock()
_TENANT_CACHE: "OrderedDict[str, dict]" = OrderedDict()
# Same, for lightweight corpus metadata (counts + question list) used by status polls.
_STATS_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_TENANT_CACHE_MAX_SIZE = int(os.getenv("TENANT_CACHE_MAX_SIZE", "16"))

# Upper bound on new chunks (== LLM question-generation calls) produced by one build.
MAX_CHUNKS_PER_BUILD = int(os.getenv("MAX_CHUNKS_PER_BUILD", "5000"))


def _get_tenant_lock(tenant_id: str) -> threading.RLock:
    with _TENANT_LOCKS_GUARD:
        lock = _TENANT_LOCKS.get(tenant_id)
        if lock is None:
            lock = threading.RLock()
            _TENANT_LOCKS[tenant_id] = lock
        return lock


def invalidate_tenant_cache(tenant_id: str) -> None:
    """Drop cached in-memory artifacts and bump distributed corpus version for a tenant."""
    paths = get_tenant_paths(tenant_id)
    with _TENANT_CACHE_LOCK:
        _TENANT_CACHE.pop(paths.tenant_dir, None)
        _STATS_CACHE.pop(paths.tenant_dir, None)
    runtime_cache.bump_corpus_version(tenant_id)


def _file_signature(filepath: str) -> Optional[tuple]:
    try:
        st = os.stat(filepath)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _atomic_write_faiss(index, filepath: str) -> None:
    """Atomically persist a FAISS index to disk via temporary file + replace."""
    import faiss

    parent_dir = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(dir=parent_dir, prefix=".tmp_faiss_")
        os.close(fd)
        faiss.write_index(index, tmp_path)
        os.replace(tmp_path, filepath)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_lines(filepath: str, lines) -> None:
    """Atomically write newline-delimited strings to a file."""
    parent_dir = os.path.dirname(os.path.abspath(filepath))
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=parent_dir, prefix=".tmp_txt_", delete=False
        ) as f:
            tmp_path = f.name
            for item in sorted(lines):
                f.write(f"{item}\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, filepath)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _tenants_root():
    """Returns the active tenant-data root (env override wins, read lazily)."""
    return os.getenv("TENANT_DATA_ROOT") or TENANTS_ROOT


class TenantPaths:
    """Resolves and holds every file path used for a single tenant."""

    __slots__ = (
        "tenant_id",
        "tenant_dir",
        "documents_dir",
        "index_questions",
        "index_documents",
        "mapping_file",
        "questions_file",
        "documents_file",
        "bm25_model_file",
        "processed_files_path",
        "processed_hashes_path",
    )

    def __init__(self, tenant_id):
        self.tenant_id = tenant_id
        self.tenant_dir = os.path.join(_tenants_root(), tenant_id)
        self.documents_dir = os.path.join(self.tenant_dir, "documents")
        self.index_questions = os.path.join(self.tenant_dir, "vector_index_questions.faiss")
        self.index_documents = os.path.join(self.tenant_dir, "vector_index_documents.faiss")
        self.mapping_file = os.path.join(self.tenant_dir, "question_to_doc_mapping.pkl")
        self.questions_file = os.path.join(self.tenant_dir, "questions.pkl")
        self.documents_file = os.path.join(self.tenant_dir, "documents.pkl")
        self.bm25_model_file = os.path.join(self.tenant_dir, "bm25_model.pkl")
        self.processed_files_path = os.path.join(self.documents_dir, "processed_files.txt")
        self.processed_hashes_path = os.path.join(self.documents_dir, "processed_hashes.txt")


def get_tenant_paths(tenant_id):
    """Validate ``tenant_id`` and return its :class:`TenantPaths`.

    Raises ``ValueError`` for ids that are empty or contain characters that
    could be used for path traversal (e.g. ``..`` or ``/``).
    """
    if not isinstance(tenant_id, str) or not _VALID_TENANT_ID.match(tenant_id):
        raise ValueError(
            "Invalid tenant_id. Must be 1-64 chars of [A-Za-z0-9_-]."
        )
    return TenantPaths(tenant_id)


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


def _remove_files_quietly(file_paths) -> None:
    """Best-effort removal of files created by a build that did not complete."""
    for file_path in file_paths:
        try:
            os.remove(file_path)
        except OSError as e:
            logger.warning("Failed to remove staged document %s: %s", os.path.basename(file_path), e)


def generate_file_hash(file_path):
    """Generates the SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


# --- Build / update pipeline ---------------------------------------------

def _safe_load_existing_pickle(filepath: str, default_value, label: str):
    try:
        return secure_pickle_load(filepath)
    except FileNotFoundError:
        return default_value
    except ValueError as e:
        logger.warning("%s integrity check failed, starting fresh: %s", label, e)
        return default_value


def build_or_update_database(tenant_id, uploaded_file_paths, chunk_sizes,
                             vectorizer_params, use_bm25=False):
    """Builds or incrementally updates the vector database for a single tenant."""
    import faiss
    from data_loader import load_documents
    from retriever import build_bm25_model
    from vectorizer import vectorize_questions, vectorize_documents, build_vector_db

    paths = get_tenant_paths(tenant_id)
    tenant_lock = _get_tenant_lock(tenant_id)

    with tenant_lock:
        os.makedirs(paths.documents_dir, exist_ok=True)

        if os.path.exists(paths.processed_files_path):
            with open(paths.processed_files_path, "r", encoding="utf-8") as pf:
                processed_files_names = set(line.strip() for line in pf if line.strip())
        else:
            processed_files_names = set()

        if os.path.exists(paths.processed_hashes_path):
            with open(paths.processed_hashes_path, "r", encoding="utf-8") as ph:
                processed_hashes = set(line.strip() for line in ph if line.strip())
        else:
            processed_hashes = set()

        new_files_to_process_info = []
        batch_hashes = set()
        created_paths: List[str] = []

        for uploaded_file_path in uploaded_file_paths:
            # Hash BEFORE copying so duplicate uploads never overwrite or delete
            # an existing stored document!
            file_hash = generate_file_hash(uploaded_file_path)

            if file_hash in processed_hashes or file_hash in batch_hashes:
                logger.info(
                    "File %s (hash: %s) already processed. Skipping.",
                    os.path.basename(uploaded_file_path),
                    file_hash[:12],
                )
                continue

            batch_hashes.add(file_hash)
            file_name = os.path.basename(uploaded_file_path)
            dest_path = os.path.join(paths.documents_dir, file_name)

            # If a DIFFERENT file already exists under the same name, disambiguate
            # instead of clobbering the previous file & colliding chunk IDs.
            if os.path.abspath(uploaded_file_path) != os.path.abspath(dest_path):
                if os.path.exists(dest_path):
                    stem, ext = os.path.splitext(file_name)
                    file_name = f"{stem}_{file_hash[:8]}{ext}"
                    dest_path = os.path.join(paths.documents_dir, file_name)
                if not os.path.exists(dest_path):
                    created_paths.append(dest_path)
                shutil.copy2(uploaded_file_path, dest_path)

            new_files_to_process_info.append(
                {"name": file_name, "path": dest_path, "hash": file_hash}
            )

        if not new_files_to_process_info:
            return {"status": "No new documents to process."}

        build_succeeded = False
        try:
            existing_questions = _safe_load_existing_pickle(paths.questions_file, [], "Questions file")
            existing_documents = _safe_load_existing_pickle(paths.documents_file, [], "Documents file")
            existing_mapping = _safe_load_existing_pickle(paths.mapping_file, {}, "Mapping file")

            newly_loaded_documents = load_documents(
                paths.documents_dir,
                chunk_sizes=chunk_sizes,
                specific_files=[info["path"] for info in new_files_to_process_info],
            )

            if not newly_loaded_documents:
                return {"status": "No new documents were successfully loaded or extracted."}

            if len(newly_loaded_documents) > MAX_CHUNKS_PER_BUILD:
                return {
                    "error": (
                        f"Build would create {len(newly_loaded_documents)} chunks, exceeding the limit of "
                        f"{MAX_CHUNKS_PER_BUILD}. Use larger chunk sizes or upload fewer/smaller files."
                    )
                }

            generate_questions_fn = get_generate_questions_func()
            new_questions, new_question_to_doc_mapping = process_documents_and_questions(
                newly_loaded_documents, generate_questions_fn
            )

            if not new_questions:
                return {"status": "No new questions generated from the new documents."}

            all_documents = existing_documents + newly_loaded_documents
            all_questions = existing_questions + new_questions
            all_question_to_doc_mapping = dict(existing_mapping)
            for q, mapped in new_question_to_doc_mapping.items():
                if isinstance(mapped, list):
                    for did in mapped:
                        _merge_question_mapping(all_question_to_doc_mapping, q, did)
                else:
                    _merge_question_mapping(all_question_to_doc_mapping, q, mapped)

            # Incremental vectorization: if existing FAISS indexes match existing lists,
            # only embed the newly added questions & documents and append to the indexes!
            incremental_used = False
            indices = None

            if (
                existing_questions
                and existing_documents
                and os.path.exists(paths.index_questions)
                and os.path.exists(paths.index_documents)
            ):
                try:
                    existing_idx_q = faiss.read_index(paths.index_questions)
                    existing_idx_d = faiss.read_index(paths.index_documents)
                    if (
                        existing_idx_q.ntotal == len(existing_questions)
                        and existing_idx_d.ntotal == len(existing_documents)
                    ):
                        logger.info(
                            "Incremental vectorization: embedding %d new questions and %d new chunks...",
                            len(new_questions),
                            len(newly_loaded_documents),
                        )
                        new_q_vecs = vectorize_questions(new_questions, **vectorizer_params)
                        if new_q_vecs.size == 0:
                            return {"error": "No question vectors were generated."}

                        new_d_vecs = vectorize_documents(newly_loaded_documents, **vectorizer_params)
                        if new_d_vecs.size == 0:
                            return {"error": "No document vectors were generated."}

                        if new_q_vecs.shape[1] != new_d_vecs.shape[1]:
                            return {"error": "Question and document vector dimensions do not match."}

                        if new_q_vecs.shape[1] == existing_idx_q.d and new_d_vecs.shape[1] == existing_idx_d.d:
                            existing_idx_q.add(new_q_vecs)
                            existing_idx_d.add(new_d_vecs)
                            indices = {"questions": existing_idx_q, "documents": existing_idx_d}
                            incremental_used = True
                        else:
                            logger.info(
                                "Embedding dimension changed (%d -> %d); performing full rebuild.",
                                existing_idx_d.d,
                                new_d_vecs.shape[1],
                            )
                except Exception as e:
                    logger.warning("Incremental index load failed, falling back to full rebuild: %s", e)

            if not incremental_used:
                logger.info("Vectorizing all %d questions...", len(all_questions))
                question_vectors = vectorize_questions(all_questions, **vectorizer_params)
                if question_vectors.size == 0:
                    return {"error": "No question vectors were generated."}

                logger.info("Vectorizing all %d documents...", len(all_documents))
                document_vectors = vectorize_documents(all_documents, **vectorizer_params)
                if document_vectors.size == 0:
                    return {"error": "No document vectors were generated."}

                if question_vectors.shape[1] != document_vectors.shape[1]:
                    return {"error": "Question and document vector dimensions do not match."}

                indices = build_vector_db(question_vectors, document_vectors)

            _atomic_write_faiss(indices["questions"], paths.index_questions)
            _atomic_write_faiss(indices["documents"], paths.index_documents)

            secure_pickle_dump(all_question_to_doc_mapping, paths.mapping_file)
            secure_pickle_dump(all_questions, paths.questions_file)
            secure_pickle_dump(all_documents, paths.documents_file)

            for info in new_files_to_process_info:
                processed_files_names.add(info["name"])
                processed_hashes.add(info["hash"])

            _atomic_write_lines(paths.processed_files_path, processed_files_names)
            _atomic_write_lines(paths.processed_hashes_path, processed_hashes)

            # Point of no return: the uploads are now tracked, so they must be kept even
            # if a later optional step (BM25) fails.
            build_succeeded = True
            invalidate_tenant_cache(tenant_id)

            if use_bm25:
                logger.info("Building bilingual BM25 model...")
                bm25_model = build_bm25_model(all_documents)
                secure_pickle_dump(bm25_model, paths.bm25_model_file)
                logger.info("BM25 model built and saved.")
            elif os.path.exists(paths.bm25_model_file):
                os.remove(paths.bm25_model_file)
                logger.info("BM25 model file removed as per 'use_bm25=False'.")

            return {
                "status": "Vector database built/updated successfully.",
                "total_questions": len(all_questions),
                "total_documents": len(all_documents),
                "faiss_questions_count": indices["questions"].ntotal,
                "faiss_documents_count": indices["documents"].ntotal,
                "new_files_processed_count": len(new_files_to_process_info),
                "incremental": incremental_used,
                "bm25_enabled": bool(use_bm25),
            }
        finally:
            if not build_succeeded:
                # Early return, error or exception before the uploads were recorded:
                # never leave orphan copies behind (processed_hashes is only updated on
                # success, so a retry would otherwise create a new duplicate each time).
                _remove_files_quietly(created_paths)


# --- Query pipeline -------------------------------------------------------

def _load_tenant_artifacts(paths: TenantPaths, use_bm25: bool) -> dict:
    """Load tenant FAISS indexes and pickled structures with mtime-validated LRU caching."""
    import faiss

    core_sig = (
        _file_signature(paths.index_questions),
        _file_signature(paths.index_documents),
        _file_signature(paths.mapping_file),
        _file_signature(paths.questions_file),
        _file_signature(paths.documents_file),
    )
    bm25_sig = _file_signature(paths.bm25_model_file) if use_bm25 else None

    with _TENANT_CACHE_LOCK:
        entry = _TENANT_CACHE.get(paths.tenant_dir)
        if entry is not None and entry["core_sig"] == core_sig:
            _TENANT_CACHE.move_to_end(paths.tenant_dir)
            if not use_bm25 or entry["bm25_sig"] == bm25_sig:
                return entry

    # Cache miss or stale: load from disk
    index_questions = faiss.read_index(paths.index_questions)
    index_documents = faiss.read_index(paths.index_documents)
    question_to_doc_mapping = secure_pickle_load(paths.mapping_file)
    questions = secure_pickle_load(paths.questions_file)
    documents = secure_pickle_load(paths.documents_file)
    doc_by_id = {d["id"]: d for d in documents if isinstance(d, dict) and "id" in d}

    bm25_model = secure_pickle_load(paths.bm25_model_file) if use_bm25 else None

    entry = {
        "core_sig": core_sig,
        "bm25_sig": bm25_sig,
        "index_questions": index_questions,
        "index_documents": index_documents,
        "question_to_doc_mapping": question_to_doc_mapping,
        "questions": questions,
        "documents": documents,
        "doc_by_id": doc_by_id,
        "bm25_model": bm25_model,
    }

    with _TENANT_CACHE_LOCK:
        _TENANT_CACHE[paths.tenant_dir] = entry
        _TENANT_CACHE.move_to_end(paths.tenant_dir)
        while len(_TENANT_CACHE) > _TENANT_CACHE_MAX_SIZE:
            _TENANT_CACHE.popitem(last=False)

    return entry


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
    """Run optional Nemotron routing, parallel hybrid+graph fan-out, and Jina Cross-Encoder reranking."""
    from retriever import retrieve_documents
    from reranker import is_reranker_configured, rerank_documents
    from decision_client import is_decision_configured, route_query

    paths = get_tenant_paths(tenant_id)
    tenant_lock = _get_tenant_lock(tenant_id)

    effective_bm25 = bool(use_bm25)
    effective_graph = bool(use_graph)
    effective_rerank = is_reranker_configured() if use_rerank is None else bool(use_rerank)
    routing_decision = None

    if auto_route and is_decision_configured():
        from graph_builder import is_neo4j_reachable
        bm25_avail = os.path.exists(paths.bm25_model_file)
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

    # Fetch a wider first-stage candidate pool when second-stage neural reranking is enabled
    # (bounded by the retriever's MAX_CANDIDATE_K), then cut to top_k after reranking.
    candidate_k = (
        min(max(int(top_k or 5) * 3, 12), 100)
        if (effective_rerank and is_reranker_configured())
        else int(top_k or 5)
    )

    def _run_retrieval():
        with tenant_lock:
            required_files = [
                paths.index_questions,
                paths.index_documents,
                paths.mapping_file,
                paths.questions_file,
                paths.documents_file,
            ]
            if effective_bm25:
                required_files.append(paths.bm25_model_file)

            missing_files_list = [f for f in required_files if not os.path.exists(f)]
            if missing_files_list:
                missing_names = ", ".join(os.path.basename(f) for f in missing_files_list)
                return {
                    "error": f"Missing required files: {missing_names}. "
                             f"Please rebuild the database."
                }

            try:
                artifacts = _load_tenant_artifacts(paths, use_bm25=effective_bm25)
            except ValueError as e:
                return {"error": f"Data integrity check failed: {str(e)}"}
            except Exception as e:  # noqa: BLE001
                return {"error": f"Error loading database files: {str(e)}"}

            index_questions = artifacts["index_questions"]
            index_documents = artifacts["index_documents"]
            question_to_doc_mapping = artifacts["question_to_doc_mapping"]
            questions = artifacts["questions"]
            documents = artifacts["documents"]
            doc_by_id = artifacts["doc_by_id"]
            bm25_model = artifacts["bm25_model"] if effective_bm25 else None

            if index_questions.ntotal != len(questions):
                return {"error": "Mismatch between FAISS question index size and questions list length."}
            if index_documents.ntotal != len(documents):
                return {"error": "Mismatch between FAISS document index size and documents list length."}

            try:
                with track_time(metrics.retrieval_duration):
                    try:
                        retrieval_results = retrieve_documents(
                            user_query=user_query,
                            index_questions=index_questions,
                            index_documents=index_documents,
                            questions=questions,
                            question_to_doc_mapping=question_to_doc_mapping,
                            documents=documents,
                            vectorizer_params=vectorizer_params,
                            bm25_model=bm25_model,
                            top_k=candidate_k,
                            doc_by_id=doc_by_id,
                        )
                    except TypeError:
                        retrieval_results = retrieve_documents(
                            user_query=user_query,
                            index_questions=index_questions,
                            index_documents=index_documents,
                            questions=questions,
                            question_to_doc_mapping=question_to_doc_mapping,
                            documents=documents,
                            vectorizer_params=vectorizer_params,
                            bm25_model=bm25_model,
                        )
            except Exception as e:  # noqa: BLE001
                return {"error": f"Error during document retrieval: {str(e)}"}

        if not retrieval_results:
            return {"error": "Retrieval failed to produce results."}
        return {"retrieval_results": retrieval_results}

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

    # Second-stage Cross-Encoder Reranking (e.g., Jina Reranker v3.5)
    if effective_rerank and related_docs and is_reranker_configured():
        related_docs = rerank_documents(user_query, related_docs, top_n=int(top_k or 5))
    else:
        related_docs = related_docs[:int(top_k or 5)]

    return {
        "related_documents": related_docs,
        "related_questions": related_qs,
        "graph_context": graph_context,
        "graph_summary": graph_summary,
        "effective_graph": effective_graph,
        "routing_decision": routing_decision,
    }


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
    if use_cache and os.getenv("DISABLE_QUERY_CACHE", "0") != "1":
        corpus_ver = runtime_cache.get_corpus_version(tenant_id)
        model_tag = (
            f"{vectorizer_params.get('model_type')}:"
            f"{vectorizer_params.get('embedding_model') or vectorizer_params.get('model_name') or ''}:"
            f"rr={use_rerank}:ar={auto_route}:cg={check_groundedness_flag}"
        )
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
        relevant_docs_text = [res["text"] for res in related_docs if res.get("text")]
        context = "\n\n".join(relevant_docs_text)
        if graph_summary:
            try:
                final_answer = generate_final_answer(
                    context, user_query, graph_context=graph_summary
                )
            except TypeError:
                combined_context = (
                    f"{graph_summary}\n\n{context}" if context else graph_summary
                )
                final_answer = generate_final_answer(combined_context, user_query)
        else:
            final_answer = generate_final_answer(context, user_query)

        groundedness = None
        if check_groundedness_flag:
            full_evidence = f"{graph_summary}\n\n{context}" if graph_summary else context
            groundedness = check_groundedness(user_query, full_evidence, final_answer)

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

        if cache_key is not None:
            ttl = float(os.getenv("QUERY_CACHE_TTL_SECONDS", "300"))
            runtime_cache.set_query_result(cache_key, response, ttl_seconds=ttl)

        return response
    except Exception as e:  # noqa: BLE001
        return {"error": f"Error generating final answer: {str(e)}"}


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

    if vectorizer_params.get("model_type") == "azure_openai":
        try:
            vectorizer_params = _resolve_azure_vectorizer_config(vectorizer_params)
        except ValueError as e:
            yield {"event": "error", "data": {"detail": str(e)}}
            return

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

    relevant_docs_text = [res["text"] for res in related_docs if res.get("text")]
    context = "\n\n".join(relevant_docs_text)
    full_chunks = []
    try:
        for token in generate_final_answer_stream(context, user_query, graph_context=graph_summary):
            full_chunks.append(token)
            yield {"event": "delta", "data": {"content": token}}
        full_answer = "".join(full_chunks)
        done_payload = {"answer": full_answer}
        if check_groundedness_flag:
            full_evidence = f"{graph_summary}\n\n{context}" if graph_summary else context
            done_payload["groundedness"] = check_groundedness(user_query, full_evidence, full_answer)
        yield {"event": "done", "data": done_payload}
    except Exception as e:
        logger.error("Streaming answer generation failed: %s", e)
        yield {"event": "error", "data": {"detail": "Answer generation failed."}}


def _load_tenant_metadata(paths: TenantPaths) -> dict:
    """Return ``{"total_documents", "questions"}`` for a tenant.

    Mtime-validated and cached, so status polls (``/api/corpus/stats`` every 2 s
    per open console) never re-deserialize the full document/question pickles.
    """
    sig = (_file_signature(paths.documents_file), _file_signature(paths.questions_file))

    with _TENANT_CACHE_LOCK:
        entry = _STATS_CACHE.get(paths.tenant_dir)
        if entry is not None and entry["sig"] == sig:
            _STATS_CACHE.move_to_end(paths.tenant_dir)
            return entry

    total_documents = 0
    questions: List[str] = []

    if os.path.exists(paths.documents_file):
        try:
            total_documents = len(secure_pickle_load(paths.documents_file))
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed reading documents count for %s: %s", paths.tenant_id, e)

    if os.path.exists(paths.questions_file):
        try:
            questions = list(secure_pickle_load(paths.questions_file))
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed reading questions for %s: %s", paths.tenant_id, e)

    entry = {"sig": sig, "total_documents": total_documents, "questions": questions}
    with _TENANT_CACHE_LOCK:
        _STATS_CACHE[paths.tenant_dir] = entry
        _STATS_CACHE.move_to_end(paths.tenant_dir)
        while len(_STATS_CACHE) > _TENANT_CACHE_MAX_SIZE:
            _STATS_CACHE.popitem(last=False)
    return entry


def get_previous_questions(tenant_id):
    """Loads and returns a tenant's list of previously generated questions."""
    paths = get_tenant_paths(tenant_id)
    return list(_load_tenant_metadata(paths)["questions"])


def get_tenant_corpus_stats(tenant_id: str) -> dict:
    """Return summary metadata about a tenant's indexed corpus."""
    paths = get_tenant_paths(tenant_id)
    tenant_lock = _get_tenant_lock(tenant_id)

    with tenant_lock:
        files: List[str] = []
        if os.path.exists(paths.processed_files_path):
            with open(paths.processed_files_path, "r", encoding="utf-8") as pf:
                files = sorted({line.strip() for line in pf if line.strip()})
        elif os.path.isdir(paths.documents_dir):
            meta = {"processed_files.txt", "processed_hashes.txt"}
            files = sorted(
                f for f in os.listdir(paths.documents_dir)
                if f not in meta and os.path.isfile(os.path.join(paths.documents_dir, f))
            )

        meta = _load_tenant_metadata(paths)
        total_documents = meta["total_documents"]
        total_questions = len(meta["questions"])
        sample_questions = list(meta["questions"][:12])

        has_index = (
            os.path.exists(paths.index_questions)
            and os.path.exists(paths.index_documents)
            and total_documents > 0
        )

        return {
            "tenant_id": tenant_id,
            "ready": has_index,
            "files": files,
            "file_count": len(files),
            "total_chunks": total_documents,
            "total_questions": total_questions,
            "bm25_available": os.path.exists(paths.bm25_model_file),
            "sample_questions": sample_questions,
        }


def clear_tenant_corpus(tenant_id: str) -> dict:
    """Remove the indexed corpus of a single tenant.

    Deletes only the corpus artifacts: the ``documents/`` directory (uploaded files
    plus ``processed_files.txt`` / ``processed_hashes.txt``) and every ``*.faiss`` /
    ``*.pkl`` file directly inside the tenant directory. The tenant's
    ``ontology.json`` and in-flight ``.job_staging`` uploads are preserved.
    """
    paths = get_tenant_paths(tenant_id)
    tenant_lock = _get_tenant_lock(tenant_id)

    with tenant_lock:
        removed: List[str] = []
        if os.path.isdir(paths.documents_dir):
            shutil.rmtree(paths.documents_dir, ignore_errors=True)
            removed.append(os.path.basename(paths.documents_dir))

        if os.path.isdir(paths.tenant_dir):
            for name in sorted(os.listdir(paths.tenant_dir)):
                full_path = os.path.join(paths.tenant_dir, name)
                if name.endswith((".faiss", ".pkl")) and os.path.isfile(full_path):
                    try:
                        os.remove(full_path)
                        removed.append(name)
                    except OSError as e:
                        logger.warning("Failed to remove corpus artifact %s: %s", name, e)

        existed = bool(removed)
        invalidate_tenant_cache(tenant_id)

    return {
        "status": "Corpus cleared successfully." if existed else "Corpus was already empty.",
        "tenant_id": tenant_id,
        "cleared": existed,
    }


def verify_data_consistency_core(tenant_id):
    """Verifies data consistency for a tenant's core files.

    Reports basenames only so internal server filesystem paths are not exposed.
    """
    import faiss

    paths = get_tenant_paths(tenant_id)
    issues = []
    files_to_check = {
        paths.questions_file: (list, "Questions list"),
        paths.documents_file: (list, "Documents list"),
        paths.mapping_file: (dict, "Question-document mapping"),
        paths.index_questions: (None, "FAISS Question Index"),
        paths.index_documents: (None, "FAISS Document Index"),
    }

    for filepath, (expected_type, desc) in files_to_check.items():
        fname = os.path.basename(filepath)
        if not os.path.exists(filepath):
            issues.append(f"Warning: {desc} file does not exist: {fname}")
            continue

        if expected_type:
            try:
                data = secure_pickle_load(filepath)
                if not isinstance(data, expected_type):
                    issues.append(
                        f"Warning: {desc} type incorrect. Expected {expected_type.__name__}, got {type(data).__name__}."
                    )
                issues.append(f"Info: {desc} size: {len(data)}")
            except ValueError as e:
                issues.append(f"Error: {desc} integrity check failed: {str(e)}")
            except Exception as e:  # noqa: BLE001
                issues.append(f"Error loading {desc} ({fname}): {str(e)}")
        else:
            issues.append(f"Info: {desc} file exists: {fname}")
            if filepath == paths.index_questions and os.path.exists(paths.questions_file):
                try:
                    idx = faiss.read_index(filepath)
                    q_list = secure_pickle_load(paths.questions_file)
                    if idx.ntotal != len(q_list):
                        issues.append(
                            f"Warning: {desc} count ({idx.ntotal}) != questions list count ({len(q_list)})"
                        )
                except Exception as e:  # noqa: BLE001
                    issues.append(f"Error comparing {desc} and questions list: {str(e)}")

            if filepath == paths.index_documents and os.path.exists(paths.documents_file):
                try:
                    idx = faiss.read_index(filepath)
                    d_list = secure_pickle_load(paths.documents_file)
                    if idx.ntotal != len(d_list):
                        issues.append(
                            f"Warning: {desc} count ({idx.ntotal}) != documents list count ({len(d_list)})"
                        )
                except Exception as e:  # noqa: BLE001
                    issues.append(f"Error comparing {desc} and documents list: {str(e)}")
    return issues


# --- Orchestration helpers (thin wrappers used by the API layer) ----------

def _resolve_azure_vectorizer_config(vectorizer_config: dict) -> dict:
    """Return a copy of ``vectorizer_config`` for Azure embeddings.

    Server credentials are only filled in when the config carries no endpoint of its
    own: a config that overrides ``api_base`` must never be paired with the server's
    ``AZURE_OPENAI_API_KEY`` (that would leak the key to the overridden endpoint).
    """
    cfg = dict(vectorizer_config)
    if not cfg.get("api_base"):
        cfg["api_key"] = cfg.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        cfg["api_base"] = os.getenv("AZURE_OPENAI_ENDPOINT")
    if not all(cfg.get(k) for k in ["api_key", "api_base", "api_version", "embedding_model"]):
        raise ValueError("Missing Azure OpenAI configuration details in vectorizer_params.")
    return cfg


def handle_document_processing_pipeline(tenant_id, uploaded_file_paths_list,
                                        chunk_sizes_list, vectorizer_config,
                                        build_bm25_flag):
    """Orchestrates the document processing pipeline for a tenant."""
    logger.info("[tenant=%s] Process documents: %d file(s)", tenant_id, len(uploaded_file_paths_list))

    if vectorizer_config.get("model_type") == "azure_openai":
        try:
            vectorizer_config = _resolve_azure_vectorizer_config(vectorizer_config)
        except ValueError as e:
            return {"error": str(e)}

    result = build_or_update_database(
        tenant_id=tenant_id,
        uploaded_file_paths=uploaded_file_paths_list,
        chunk_sizes=chunk_sizes_list,
        vectorizer_params=vectorizer_config,
        use_bm25=build_bm25_flag,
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
    logger.info("[tenant=%s] Query: %s", tenant_id, user_query_text[:100])

    if vectorizer_config.get("model_type") == "azure_openai":
        try:
            vectorizer_config = _resolve_azure_vectorizer_config(vectorizer_config)
        except ValueError as e:
            return {"error": str(e)}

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


def _get_graph_context(query: str, tenant_id: Optional[str] = None) -> dict:
    """Extract relevant tenant-scoped, ontology-enriched knowledge graph context."""
    try:
        from graph_builder import GraphQuerier, is_neo4j_reachable

        neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        neo4j_password = os.getenv("NEO4J_PASSWORD", "password")

        reachable, err = is_neo4j_reachable(neo4j_uri, timeout_seconds=0.8)
        if not reachable:
            logger.debug("Neo4j unreachable (%s); skipping graph context", err)
            return {}

        keywords = _extract_keywords(query)
        if not keywords:
            return {}

        all_entities = []
        all_relations = []

        with GraphQuerier(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            tenant_id=tenant_id,
        ) as querier:
            for keyword in keywords[:6]:
                entities = querier.search_entities(keyword, limit=5, tenant_id=tenant_id)
                all_entities.extend(entities)

                for entity in entities[:2]:
                    relations = querier.get_entity_relations(entity["name"], tenant_id=tenant_id)
                    all_relations.extend(relations.relations[:10])

        seen_entities = set()
        unique_entities = []
        for e in all_entities:
            name = e.get("name")
            if name and name not in seen_entities:
                seen_entities.add(name)
                unique_entities.append(e)

        seen_relations = set()
        unique_relations = []
        for r in all_relations:
            key = (r.get("source"), r.get("relation"), r.get("target"))
            if key not in seen_relations:
                seen_relations.add(key)
                unique_relations.append(r)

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
    "谁", "是", "的", "了", "吗", "呢", "啊", "吧", "和", "与", "跟", "在", "上", "中", "有",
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
