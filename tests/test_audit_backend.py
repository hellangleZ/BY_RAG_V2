"""Backend regression tests for the security / robustness audit fixes.

Covers: Azure key back-fill, corpus clear preserving the ontology, per-tenant local
job storage, Redis outage backoff, ``processed_*`` retrieval, orphan uploads,
rerank candidate pool, embedding response validation, ontology caching, startup
guards and the removal of dead / dangerous helpers.
"""

import os
import sys
import threading
import time
import types
from unittest.mock import patch

import numpy as np
import pytest

import core_logic

DIM = 8
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture
def tenant_root(tmp_path, monkeypatch):
    monkeypatch.setattr(core_logic, "TENANTS_ROOT", str(tmp_path / "tenant_data"))
    return tmp_path


def _fake_vectors(items, **kwargs):
    return np.ones((len(items), DIM), dtype="float32")


def _stub_pipeline(monkeypatch, questions=None):
    import vectorizer
    monkeypatch.setattr(vectorizer, "vectorize_questions", _fake_vectors)
    monkeypatch.setattr(vectorizer, "vectorize_documents", _fake_vectors)
    if questions is None:
        questions = lambda docs: [f"q_{d['id']}" for d in docs]  # noqa: E731
    monkeypatch.setattr(core_logic, "get_generate_questions_func", lambda: questions)


def _user_files(documents_dir):
    """Names in ``documents_dir`` excluding the two bookkeeping files."""
    return sorted(f for f in os.listdir(documents_dir) if not f.startswith("processed_"))


def _write_doc(dir_path, name, text):
    p = dir_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _build(tenant_id, file_path, monkeypatch, chunk_sizes=(200,), use_bm25=False):
    _stub_pipeline(monkeypatch)
    return core_logic.build_or_update_database(
        tenant_id=tenant_id,
        uploaded_file_paths=[file_path],
        chunk_sizes=list(chunk_sizes),
        vectorizer_params={"model_type": "local"},
        use_bm25=use_bm25,
    )


# --- Finding 1 (defence in depth): server key never sent to an overridden endpoint

def test_azure_key_is_not_backfilled_for_overridden_endpoint(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "SERVER-SECRET-AZURE-KEY")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://server.example/")
    calls = []
    monkeypatch.setattr(core_logic, "query_documents", lambda **kwargs: calls.append(kwargs) or {"answer": "ok"})

    override = {
        "model_type": "azure_openai",
        "api_base": "http://attacker.example/v1",
        "api_version": "2024-10-21",
        "embedding_model": "m",
    }
    # No key supplied: the server secret must NOT be paired with the overridden endpoint.
    result = core_logic.handle_query_pipeline(
        tenant_id="t", user_query_text="my private question", vectorizer_config=override, use_bm25_flag=False,
    )
    assert "error" in result
    assert calls == []

    # A caller-supplied key only ever travels to the caller's own endpoint.
    result = core_logic.handle_query_pipeline(
        tenant_id="t", user_query_text="q",
        vectorizer_config={**override, "api_key": "caller-key"}, use_bm25_flag=False,
    )
    assert result == {"answer": "ok"}
    assert calls[0]["vectorizer_params"] == {**override, "api_key": "caller-key"}

    # No endpoint override: the server's own configuration is used.
    result = core_logic.handle_query_pipeline(
        tenant_id="t", user_query_text="q",
        vectorizer_config={"model_type": "azure_openai", "api_version": "2024-10-21", "embedding_model": "m"},
        use_bm25_flag=False,
    )
    assert result == {"answer": "ok"}
    cfg = calls[1]["vectorizer_params"]
    assert cfg["api_key"] == "SERVER-SECRET-AZURE-KEY"
    assert cfg["api_base"] == "https://server.example/"


def test_azure_key_backfill_requires_endpoint(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "SERVER-SECRET-AZURE-KEY")
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    result = core_logic.handle_query_pipeline(
        tenant_id="t",
        user_query_text="q",
        vectorizer_config={"model_type": "azure_openai", "api_version": "v", "embedding_model": "m"},
        use_bm25_flag=False,
    )
    assert "error" in result


def test_openai_compatible_override_does_not_receive_server_key(monkeypatch):
    import vectorizer

    monkeypatch.setenv("EMBEDDING_API_KEY", "SERVER-SECRET-EMBED-KEY")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://server.example/v1")
    captured = {}

    def fake_batch(texts, model, api_key, api_base):
        captured.update({"api_key": api_key, "api_base": api_base})
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(vectorizer, "generate_openai_compatible_embeddings_batch", fake_batch)
    vectorizer.vectorize_questions(
        ["q"],
        model_type="openai_compatible",
        api_base="http://attacker.example/v1",
        embedding_model="m",
    )
    assert captured == {"api_key": "", "api_base": "http://attacker.example/v1"}

    vectorizer.vectorize_questions(["q"], model_type="openai_compatible", embedding_model="m")
    assert captured == {"api_key": "SERVER-SECRET-EMBED-KEY", "api_base": "https://server.example/v1"}


# --- Finding 3: hard cap on new chunks per build -----------------------------

def test_build_rejects_chunk_fanout(tenant_root, monkeypatch, tmp_path):
    monkeypatch.setattr(core_logic, "MAX_CHUNKS_PER_BUILD", 3)
    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "big.txt", "word " * 400)  # ~2000 chars -> 20 chunks at size 100
    result = _build("cap", f1, monkeypatch, chunk_sizes=(100,))
    assert "error" in result and "exceeding the limit" in result["error"]
    paths = core_logic.get_tenant_paths("cap")
    assert not os.path.exists(os.path.join(paths.documents_dir, "big.txt"))  # rolled back


# --- Finding 5: clearing the corpus keeps the ontology and job staging -------

def test_clear_corpus_preserves_ontology_and_staging(tenant_root, monkeypatch, tmp_path):
    from ontology import apply_preset_to_tenant, load_tenant_ontology

    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "hello.txt", "Hello corpus management.")
    assert "successfully" in _build("mgr", f1, monkeypatch, use_bm25=True)["status"]

    apply_preset_to_tenant("mgr", "literature")
    paths = core_logic.get_tenant_paths("mgr")
    staging = os.path.join(paths.tenant_dir, ".job_staging", "job_x")
    os.makedirs(staging)
    with open(os.path.join(staging, "pending.txt"), "w", encoding="utf-8") as f:
        f.write("in flight")

    assert core_logic.get_tenant_corpus_stats("mgr")["ready"] is True
    cleared = core_logic.clear_tenant_corpus("mgr")
    assert cleared["cleared"] is True

    # Corpus artifacts are gone...
    for artifact in (paths.documents_dir, paths.index_questions, paths.index_documents,
                     paths.questions_file, paths.documents_file, paths.mapping_file,
                     paths.bm25_model_file):
        assert not os.path.exists(artifact), artifact
    stats = core_logic.get_tenant_corpus_stats("mgr")
    assert stats["ready"] is False and stats["file_count"] == 0 and stats["total_chunks"] == 0

    # ...but the ontology and in-flight staging survive.
    assert load_tenant_ontology("mgr").name == "literature"
    assert os.path.isfile(os.path.join(staging, "pending.txt"))


def test_clear_empty_corpus_reports_nothing_cleared(tenant_root):
    assert core_logic.clear_tenant_corpus("never-built")["cleared"] is False


# --- Finding 6: per-tenant local job storage ---------------------------------

def _record(tenant_id, index, status="completed"):
    return {
        "job_id": f"{tenant_id}{index:04d}",
        "job_type": "build_corpus",
        "tenant_id": tenant_id,
        "status": status,
        "progress": 100 if status == "completed" else 10,
        "created_at": f"2024-01-01T00:00:{index % 60:02d}.{index:06d}",
    }


def test_local_job_store_is_per_tenant_and_never_evicts_running(monkeypatch):
    from job_queue import JobQueue, JobQueueFullError

    monkeypatch.delenv("JOB_BACKEND", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    q = JobQueue()
    q._max_jobs_per_tenant = 10
    q._max_inflight_per_tenant = 3

    running_b = _record("B", 0, status="running")
    q._save_job(running_b)
    for i in range(205):
        q._save_job(_record("A", i))

    # Tenant A flooding cannot erase tenant B's job.
    assert q.get_job(running_b["job_id"], "B")["status"] == "running"
    assert [j["job_id"] for j in q.list_jobs("B")] == [running_b["job_id"]]

    # A is capped at its own limit; only finished jobs were evicted (oldest first).
    a_jobs = q.list_jobs("A", limit=1000)
    assert len(a_jobs) == 10
    assert sorted(j["job_id"] for j in a_jobs) == [f"A{i:04d}" for i in range(195, 205)]
    assert q.get_job("A0000", "A") is None
    assert q.get_job("A0204", "A") is not None
    # Cross-tenant reads are still refused.
    assert q.get_job("A0204", "B") is None

    # A long-running job survives a flood of finished jobs from the same tenant.
    running_a = _record("A", 9999, status="running")
    q._save_job(running_a)
    for i in range(300, 340):
        q._save_job(_record("A", i))
    assert q.get_job(running_a["job_id"], "A") is not None

    # Queued/running records are never evicted: the cap may be exceeded instead.
    for i in range(4):
        q._save_job(_record("C", i, status="queued"))
    assert len(q.list_jobs("C", limit=1000)) == 4

    # And a tenant with a full in-flight queue is refused new submissions.
    with pytest.raises(JobQueueFullError):
        q._ensure_local_capacity("C")
    q._ensure_local_capacity("A")


# --- Finding 7: Redis outage backoff ----------------------------------------

class _FlakyRedisModule:
    """Stand-in for the ``redis`` package whose clients fail or succeed on demand."""

    def __init__(self):
        self.attempts = 0
        self.healthy = False
        self.fail_ops = False
        self.pings = 0
        self.ops = []
        self._lock = threading.Lock()
        outer = self

        class Client:
            def __init__(self):
                with outer._lock:
                    outer.attempts += 1

            def ping(self):
                with outer._lock:
                    outer.pings += 1
                if not outer.healthy:
                    raise ConnectionError("connection refused")
                return True

            def get(self, key):
                outer.ops.append(("get", key))
                self._maybe_fail()
                return None

            def setex(self, key, ttl, value):
                outer.ops.append(("setex", key))
                self._maybe_fail()

            def incr(self, key):
                outer.ops.append(("incr", key))
                self._maybe_fail()
                return 7

            def mget(self, *keys):
                outer.ops.append(("mget", keys))
                self._maybe_fail()
                return [None] * len(keys)

            def lrange(self, key, start, end):
                outer.ops.append(("lrange", key))
                self._maybe_fail()
                return []

            def scan_iter(self, pattern):
                outer.ops.append(("scan_iter", pattern))
                self._maybe_fail()
                return iter([])

            def lpush(self, key, value):
                outer.ops.append(("lpush", key))
                self._maybe_fail()

            def pipeline(self, transaction=False):
                outer.ops.append(("pipeline",))
                self._maybe_fail()
                ops = outer.ops

                class Pipe:
                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        return False

                    def setex(self, key, ttl, value):
                        ops.append(("pipe.setex", key))

                    def execute(self):
                        pass

                return Pipe()

            @staticmethod
            def _maybe_fail():
                if outer.fail_ops:
                    raise ConnectionError("connection reset")

        self.Redis = types.SimpleNamespace(from_url=lambda *a, **k: Client())


@pytest.fixture
def fake_redis(monkeypatch):
    fake = _FlakyRedisModule()
    monkeypatch.setitem(sys.modules, "redis", fake)
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    return fake


def test_tiered_cache_does_not_hammer_unreachable_redis(fake_redis):
    from runtime_cache import TieredCache

    cache = TieredCache()
    assert cache._get_redis() is None
    assert fake_redis.attempts == 1

    start = time.perf_counter()
    assert cache.get_corpus_version("t") == 0
    for i in range(200):
        assert cache._get_redis() is None
        assert cache.get_query_result(f"miss-{i}") is None
        cache.set_query_result(f"miss-{i}", {"answer": "a"})
        assert cache.get_embeddings([f"emb-{i}", f"emb-{i}-b"]) == [None, None]
        cache.set_embeddings({f"emb-{i}": [0.1], f"emb-{i}-b": [0.2]})
        assert cache.bump_corpus_version("t") >= 1
    elapsed = time.perf_counter() - start
    assert fake_redis.ops == []  # not a single Redis command was attempted

    # Still exactly one connect attempt during the cooldown, and no per-call latency.
    assert fake_redis.attempts == 1
    assert fake_redis.pings == 1
    assert elapsed < 1.0

    # L1 keeps working while Redis is down.
    assert cache.get_query_result("miss-0")["answer"] == "a"
    assert cache.get_embedding("emb-0") == [0.1]


def test_tiered_cache_backoff_is_exponential_and_recovers(fake_redis, monkeypatch):
    from runtime_cache import TieredCache

    cache = TieredCache()
    conn = cache._redis_conn
    assert conn._cooldown(1) == 15.0
    assert conn._cooldown(2) == 30.0
    assert conn._cooldown(3) == 60.0
    assert conn._cooldown(10) == 300.0  # capped at 5 minutes

    assert cache._get_redis() is None
    monkeypatch.setattr(conn, "_next_retry_at", 0.0)  # simulate the cooldown expiring
    assert cache._get_redis() is None
    assert fake_redis.attempts == 2

    fake_redis.healthy = True
    monkeypatch.setattr(conn, "_next_retry_at", 0.0)
    assert cache._get_redis() is not None
    assert cache.get_corpus_version("t") == 0
    assert cache.bump_corpus_version("t") == 7

    # An operation failure on a live connection also starts a cooldown.
    fake_redis.fail_ops = True
    cache.set_query_result("k2", {"answer": "x"})
    assert fake_redis.attempts == 3  # two failures + one success; no reconnect during the cooldown
    assert cache._get_redis() is None
    assert fake_redis.attempts == 3


def test_tiered_cache_connects_without_holding_the_lock(fake_redis):
    """A slow connect must not serialize other callers: they return immediately."""
    from runtime_cache import TieredCache

    cache = TieredCache()
    release = threading.Event()
    original_ping = fake_redis.Redis.from_url

    class SlowClient:
        def __init__(self):
            pass

        def ping(self):
            release.wait(5)
            return True

    fake_redis.Redis = types.SimpleNamespace(from_url=lambda *a, **k: SlowClient())
    try:
        results = []
        t = threading.Thread(target=lambda: results.append(cache._get_redis()))
        t.start()
        time.sleep(0.05)
        start = time.perf_counter()
        for _ in range(20):
            assert cache._get_redis() is None  # connection in flight -> fast None
            assert cache.get_query_result("k") is None
        assert time.perf_counter() - start < 0.5
        release.set()
        t.join(5)
        assert results[0] is not None
    finally:
        fake_redis.Redis = original_ping


def test_embedding_cache_batches_redis_reads_and_writes(fake_redis):
    from runtime_cache import TieredCache

    fake_redis.healthy = True
    cache = TieredCache()
    cache.get_embeddings(["k1", "k2", "k3"])
    assert fake_redis.ops[-1] == ("mget", ("k1", "k2", "k3"))

    fake_redis.ops.clear()
    cache.set_embeddings({"k1": [0.1], "k2": [0.2], "k3": [0.3]})
    assert fake_redis.ops == [
        ("pipeline",),
        ("pipe.setex", "k1"),
        ("pipe.setex", "k2"),
        ("pipe.setex", "k3"),
    ]
    # Subsequent reads are served from L1 without any Redis call.
    fake_redis.ops.clear()
    assert cache.get_embeddings(["k1", "k2"]) == [[0.1], [0.2]]
    assert fake_redis.ops == []


def test_job_queue_does_not_hammer_unreachable_redis(fake_redis, monkeypatch):
    from job_queue import JobQueue

    monkeypatch.setenv("JOB_BACKEND", "redis")
    q = JobQueue()

    start = time.perf_counter()
    for _ in range(100):
        assert q.active_backend == "local"
        assert q.list_jobs("t") == []
        assert q.get_job("x", "t") is None
        assert q.active_workers()[0]["mode"] == "local_thread_pool"
    assert time.perf_counter() - start < 1.0
    assert fake_redis.attempts == 1

    # The job API keeps working on the local pool during the outage.
    q._max_inflight_per_tenant = 1
    record = q.submit("build_graph", "t", {"text": "x"})
    assert record["status"] in ("queued", "running")
    assert q.get_job(record["job_id"], "t")["tenant_id"] == "t"


def test_job_queue_batches_list_and_worker_reads(fake_redis, monkeypatch):
    from job_queue import JobQueue

    monkeypatch.setenv("JOB_BACKEND", "redis")
    fake_redis.healthy = True
    q = JobQueue()
    assert q.active_backend == "redis"
    fake_redis.ops.clear()
    assert q.list_jobs("t") == []
    assert q.active_workers() == []
    assert [op[0] for op in fake_redis.ops] == ["lrange", "scan_iter"]
    assert ("mget",) not in [op[:1] for op in fake_redis.ops]  # nothing to MGET yet


# --- Finding 9: processed_* files are retrievable ----------------------------

def test_processed_prefixed_documents_are_retrievable(tenant_root, monkeypatch, tmp_path):
    import faiss
    import retriever

    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "processed_notes.txt", "alpha beta gamma delta epsilon")
    f2 = _write_doc(upload, "normal.txt", "zeta eta theta iota kappa")
    _stub_pipeline(monkeypatch)
    result = core_logic.build_or_update_database(
        tenant_id="proc", uploaded_file_paths=[f1, f2], chunk_sizes=[200],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    assert "successfully" in result["status"]
    assert result["total_documents"] == 2  # both files indexed

    def _distinct_vectors(items, **kwargs):
        if isinstance(items[0], str) and items[0] == "alpha":  # the query
            return np.array([[1, 0, 0, 0, 0, 0, 0, 0]], dtype="float32")
        return np.eye(DIM, dtype="float32")[: len(items)]

    monkeypatch.setattr(retriever, "vectorize_questions", _distinct_vectors)
    paths = core_logic.get_tenant_paths("proc")
    documents = core_logic.secure_pickle_load(paths.documents_file)
    questions = core_logic.secure_pickle_load(paths.questions_file)
    mapping = core_logic.secure_pickle_load(paths.mapping_file)
    idx_q = faiss.read_index(paths.index_questions)
    idx_d = faiss.read_index(paths.index_documents)

    res = retriever.retrieve_documents(
        user_query="alpha",
        index_questions=idx_q,
        index_documents=idx_d,
        questions=questions,
        question_to_doc_mapping=mapping,
        documents=documents,
        vectorizer_params={"model_type": "local"},
        bm25_model=retriever.build_bm25_model(documents),
        top_k=5,
    )
    doc_ids = [d["doc_id"] for d in res["related_documents"]]
    assert any(d.startswith("processed_notes.txt") for d in doc_ids)
    assert any(q["doc_id"].startswith("processed_notes.txt") for q in res["related_questions"])
    assert "bm25" in next(
        d["matched_via"] for d in res["related_documents"] if d["doc_id"].startswith("processed_notes.txt")
    )


# --- Finding 11: no orphan copies when question generation yields nothing ----

def test_failed_build_leaves_no_orphan_copies(tenant_root, monkeypatch, tmp_path):
    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "a.txt", "Some content that yields no questions.")
    paths = core_logic.get_tenant_paths("orphan")

    _stub_pipeline(monkeypatch, questions=lambda docs: [])
    for _ in range(3):
        result = core_logic.build_or_update_database(
            tenant_id="orphan", uploaded_file_paths=[f1], chunk_sizes=[200],
            vectorizer_params={"model_type": "local"}, use_bm25=False,
        )
        assert result["status"] == "No new questions generated from the new documents."

    # No a.txt / a_<hash>.txt copies and no processed_hashes entries.
    assert _user_files(paths.documents_dir) == []
    assert not os.path.exists(paths.processed_hashes_path)
    assert core_logic.get_tenant_corpus_stats("orphan")["file_count"] == 0

    # An exception mid-build cleans up too, and a later successful build still works.
    _stub_pipeline(monkeypatch, questions=lambda docs: (_ for _ in ()).throw(RuntimeError("LLM down")))
    with pytest.raises(RuntimeError):
        core_logic.build_or_update_database(
            tenant_id="orphan", uploaded_file_paths=[f1], chunk_sizes=[200],
            vectorizer_params={"model_type": "local"}, use_bm25=False,
        )
    assert _user_files(paths.documents_dir) == []

    _stub_pipeline(monkeypatch)
    result = core_logic.build_or_update_database(
        tenant_id="orphan", uploaded_file_paths=[f1], chunk_sizes=[200],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    assert "successfully" in result["status"]
    assert _user_files(paths.documents_dir) == ["a.txt"]


def test_failed_build_keeps_pre_existing_documents(tenant_root, monkeypatch, tmp_path):
    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "keep.txt", "Already indexed content.")
    assert "successfully" in _build("keep", f1, monkeypatch)["status"]
    paths = core_logic.get_tenant_paths("keep")
    stored = os.path.join(paths.documents_dir, "keep.txt")
    assert os.path.exists(stored)

    # Same name, different content -> would be stored as keep_<hash>.txt; build fails.
    f2 = _write_doc(upload, "keep.txt", "Different content with the same name.")
    _stub_pipeline(monkeypatch, questions=lambda docs: [])
    result = core_logic.build_or_update_database(
        tenant_id="keep", uploaded_file_paths=[f2], chunk_sizes=[200],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    assert "No new questions" in result["status"]
    assert _user_files(paths.documents_dir) == ["keep.txt"]  # original intact, no orphan copy
    with open(stored, encoding="utf-8") as f:
        assert f.read() == "Already indexed content."


# --- Finding 12: rerank candidate pool ---------------------------------------

def _make_corpus(n=150):
    import faiss
    import retriever

    docs = [{"id": f"d{i:03d}", "text": f"chunk number {i} about widgets", "source": "w.txt"} for i in range(n)]
    questions = [f"question {i}" for i in range(n)]
    mapping = {q: d["id"] for q, d in zip(questions, docs)}
    idx_q = faiss.IndexFlatL2(DIM)
    idx_q.add(np.eye(DIM, dtype="float32")[:n])
    idx_d = faiss.IndexFlatL2(DIM)
    idx_d.add(np.eye(DIM, dtype="float32")[:n])
    bm25 = retriever.build_bm25_model(docs)
    return docs, questions, mapping, idx_q, idx_d, bm25


def test_retriever_returns_candidate_pool_larger_than_top_k(monkeypatch):
    import retriever

    docs, questions, mapping, idx_q, idx_d, bm25 = _make_corpus()
    monkeypatch.setattr(retriever, "vectorize_questions", lambda qs, **kw: np.eye(DIM, dtype="float32")[:1])

    res36 = retriever.retrieve_documents(
        user_query="widgets", index_questions=idx_q, index_documents=idx_d, questions=questions,
        question_to_doc_mapping=mapping, documents=docs, vectorizer_params={"model_type": "local"},
        bm25_model=bm25, top_k=36,
    )
    assert len(res36["related_documents"]) == 36  # not clamped to 20

    res200 = retriever.retrieve_documents(
        user_query="widgets", index_questions=idx_q, index_documents=idx_d, questions=questions,
        question_to_doc_mapping=mapping, documents=docs, vectorizer_params={"model_type": "local"},
        bm25_model=bm25, top_k=200,
    )
    assert len(res200["related_documents"]) == retriever.MAX_CANDIDATE_K == 100


@pytest.mark.parametrize("top_k", [12, 20])
def test_reranker_sees_more_candidates_than_top_k(tenant_root, monkeypatch, tmp_path, top_k):
    import retriever
    import reranker

    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "widgets.txt", " ".join(f"chunk number {i} about widgets and gadgets" for i in range(150)))
    built = _build("rr", f1, monkeypatch, chunk_sizes=(100,))
    assert "successfully" in built["status"] and built["total_documents"] >= 60

    monkeypatch.setattr(retriever, "vectorize_questions", lambda qs, **kw: np.ones((1, DIM), dtype="float32"))
    monkeypatch.setenv("RERANK_BASE_URL", "http://rerank.invalid/v1")
    seen = {}

    def fake_rerank(query, documents, top_n=None):
        seen["candidates"] = len(documents)
        seen["top_n"] = top_n
        return list(reversed(documents))[: top_n]

    monkeypatch.setattr(reranker, "rerank_documents", fake_rerank)
    prep = core_logic._prepare_retrieval_and_graph(
        tenant_id="rr", user_query="widgets", vectorizer_params={"model_type": "local"},
        use_bm25=False, use_graph=False, top_k=top_k, use_rerank=True,
    )
    assert "error" not in prep, prep
    expected_pool = min(max(top_k * 3, 12), 100)
    assert seen["candidates"] == expected_pool
    assert seen["candidates"] > top_k
    assert seen["top_n"] == top_k
    assert len(prep["related_documents"]) == top_k


def test_rerank_pool_is_top_k_without_reranker(tenant_root, monkeypatch, tmp_path):
    import retriever

    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "widgets.txt", " ".join(f"chunk number {i} about widgets and gadgets" for i in range(40)))
    _build("norr", f1, monkeypatch, chunk_sizes=(100,))
    monkeypatch.setattr(retriever, "vectorize_questions", lambda qs, **kw: np.ones((1, DIM), dtype="float32"))
    prep = core_logic._prepare_retrieval_and_graph(
        tenant_id="norr", user_query="widgets", vectorizer_params={"model_type": "local"},
        use_bm25=False, use_graph=False, top_k=3, use_rerank=False,
    )
    assert len(prep["related_documents"]) == 3


# --- Finding 13: embedding response validation -------------------------------

class _EmbedResponse:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self._body


class _EmbedClient:
    def __init__(self, body):
        self.body = body
        self.calls = 0

    def post(self, path, json):
        self.calls += 1
        return _EmbedResponse(self.body)


def _run_openai_compatible(monkeypatch, body, texts=("a", "b", "c")):
    import vectorizer

    client = _EmbedClient(body)
    writes = []
    monkeypatch.setattr(vectorizer, "_get_cached_http_client", lambda *a, **k: client)
    monkeypatch.setattr(vectorizer.runtime_cache, "get_embeddings", lambda keys: [None] * len(keys))
    monkeypatch.setattr(
        vectorizer.runtime_cache, "set_embeddings",
        lambda items, **kw: writes.extend(items.items()),
    )
    try:
        vectors = vectorizer.generate_openai_compatible_embeddings_batch(
            list(texts), model="m", api_key="k", api_base="http://embed.invalid/v1",
        )
        return vectors, writes, client.calls
    except Exception as e:  # noqa: BLE001
        return e, writes, client.calls


def _data(*pairs):
    return {"data": [{"index": i, "embedding": list(v)} for i, v in pairs]}


def test_embedding_response_is_mapped_by_explicit_index(monkeypatch):
    vectors, writes, _ = _run_openai_compatible(
        monkeypatch,
        _data((2, (0.3, 0.4)), (0, (0.1, 0.2)), (1, (0.2, 0.3))),
    )
    assert vectors == [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]]  # not sorted by position
    assert [v for _, v in writes] == vectors

    # A single-input response may omit the index: it can only refer to that one input.
    vectors, _, _ = _run_openai_compatible(monkeypatch, {"data": [{"embedding": [0.5, 0.6]}]}, texts=("only",))
    assert vectors == [[0.5, 0.6]]


def test_short_embedding_response_raises_and_caches_nothing(monkeypatch):
    result, writes, _ = _run_openai_compatible(monkeypatch, _data((0, (0.1, 0.2))))
    assert isinstance(result, RuntimeError)
    assert "1 embeddings for 3 inputs" in str(result)
    assert writes == []


def test_duplicate_index_embedding_response_raises_and_caches_nothing(monkeypatch):
    result, writes, _ = _run_openai_compatible(
        monkeypatch, _data((0, (0.1, 0.2)), (0, (0.2, 0.3)), (1, (0.3, 0.4))),
    )
    assert isinstance(result, RuntimeError)
    assert "duplicate index 0" in str(result)
    assert writes == []


def test_out_of_range_and_malformed_embeddings_are_rejected(monkeypatch):
    result, writes, _ = _run_openai_compatible(
        monkeypatch, _data((0, (0.1,)), (1, (0.2,)), (5, (0.3,))),
    )
    assert isinstance(result, RuntimeError) and "out-of-range index 5" in str(result)

    result, writes, _ = _run_openai_compatible(
        monkeypatch, _data((0, (0.1, float("nan"))), (1, (0.2, 0.3)), (2, (0.3, 0.4))),
    )
    assert isinstance(result, RuntimeError) and "non-finite" in str(result)

    result, writes, _ = _run_openai_compatible(
        monkeypatch, _data((0, (0.1, 0.2)), (1, (0.2,)), (2, (0.3, 0.4))),
    )
    assert isinstance(result, RuntimeError) and "dimension mismatch" in str(result)
    assert writes == []


def test_short_azure_embedding_response_raises_and_caches_nothing(monkeypatch):
    import vectorizer

    class Item:
        def __init__(self, index, embedding):
            self.index = index
            self.embedding = embedding

    class Resp:
        data = [Item(0, [0.1, 0.2])]

    class Client:
        class embeddings:
            @staticmethod
            def create(input, model):
                return Resp()

    writes = []
    monkeypatch.setattr(vectorizer, "get_azure_client", lambda *a, **k: Client())
    monkeypatch.setattr(vectorizer.runtime_cache, "get_embeddings", lambda keys: [None] * len(keys))
    monkeypatch.setattr(vectorizer.runtime_cache, "set_embeddings", lambda items, **kw: writes.extend(items))
    with pytest.raises(RuntimeError, match="1 embeddings for 3 inputs"):
        vectorizer.generate_embeddings_batch(
            ["a", "b", "c"], model="m", azure_api_key="k",
            azure_endpoint="https://x/", azure_api_version="v",
        )
    assert writes == []


def test_vectorize_reports_count_mismatch(monkeypatch):
    import vectorizer

    monkeypatch.setattr(
        vectorizer, "generate_openai_compatible_embeddings_batch",
        lambda texts, **kw: [[0.1, 0.2], [0.3, 0.4]],
    )
    with pytest.raises(RuntimeError, match="输入文本数量"):
        vectorizer.vectorize_questions(["a", "b", "c"], model_type="openai_compatible", api_base="http://x/v1")


def test_embedding_batches_use_batched_cache_calls(monkeypatch):
    import vectorizer

    class Client:
        def post(self, path, json):
            return _EmbedResponse(_data(*[(i, (float(i), 1.0)) for i in range(len(json["input"]))]))

    reads, writes = [], []
    monkeypatch.setattr(vectorizer, "EMBEDDING_BATCH_SIZE", 2)
    monkeypatch.setattr(vectorizer, "_get_cached_http_client", lambda *a, **k: Client())
    monkeypatch.setattr(
        vectorizer.runtime_cache, "get_embeddings",
        lambda keys: reads.append(list(keys)) or [None] * len(keys),
    )
    monkeypatch.setattr(
        vectorizer.runtime_cache, "set_embeddings",
        lambda items, **kw: writes.append(dict(items)),
    )
    texts = ["t0", "t1", "t2", "t0"]  # duplicate -> embedded once
    out = vectorizer.generate_openai_compatible_embeddings_batch(texts, model="m", api_key="k", api_base="http://x/v1")
    assert out == [[0.0, 1.0], [1.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
    assert len(reads) == 1  # one batched read for all 4 texts
    assert len(writes) == 1  # one batched write for all 3 unique texts
    assert len(writes[0]) == 3


# --- Finding 15: locks, ontology cache, dead code, wording -------------------

def test_tenant_locks_do_not_grow_without_bound():
    core_logic._TENANT_LOCKS.clear()
    for i in range(2000):
        core_logic._get_tenant_lock(f"tenant-{i}")
    assert len(core_logic._TENANT_LOCKS) == 0  # nobody holds them -> collected

    held = core_logic._get_tenant_lock("alpha")
    with held:
        assert core_logic._get_tenant_lock("alpha") is held  # concurrent callers share it
    assert len(core_logic._TENANT_LOCKS) >= 1


def test_tenant_lock_serializes_concurrent_builds(tenant_root, monkeypatch, tmp_path):
    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "race.txt", "Concurrent build content.")
    _stub_pipeline(monkeypatch)
    results = []

    def worker():
        results.append(core_logic.build_or_update_database(
            tenant_id="race", uploaded_file_paths=[f1], chunk_sizes=[200],
            vectorizer_params={"model_type": "local"}, use_bm25=False,
        ))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(results) == 4
    assert sum("successfully" in r.get("status", "") for r in results) == 1
    assert sum("No new documents" in r.get("status", "") for r in results) == 3


def test_tenant_ontology_reads_are_cached_and_invalidate_on_change(tenant_root):
    from ontology import apply_preset_to_tenant, load_tenant_ontology, save_tenant_ontology

    apply_preset_to_tenant("c1", "literature")
    first = load_tenant_ontology("c1")
    assert load_tenant_ontology("c1") is first  # served from the mtime cache

    with patch("builtins.open", side_effect=AssertionError("ontology.json re-read")):
        assert load_tenant_ontology("c1") is first

    apply_preset_to_tenant("c1", "enterprise")  # rewritten atomically
    assert load_tenant_ontology("c1").name == "enterprise"
    assert load_tenant_ontology("c1") is not first

    # A missing file falls back to the general preset.
    os.remove(os.path.join(core_logic.get_tenant_paths("c1").tenant_dir, "ontology.json"))
    assert load_tenant_ontology("c1").name == "general"

    # Presets stay isolated copies.
    a = apply_preset_to_tenant("c2", "general")
    a.entity_types[0].name = "MUTATED"
    save_tenant_ontology("c2", a)
    from ontology import get_preset_ontology
    assert get_preset_ontology("general").entity_types[0].name != "MUTATED"


def test_dead_and_dangerous_helpers_are_removed():
    import metrics
    import secure_pickle
    import vectorizer
    import graph_builder

    for module, names in (
        (metrics, ["track_llm_call", "track_embedding_call", "get_metrics_endpoint", "get_metrics_json"]),
        (secure_pickle, ["migrate_pickle_file"]),
        (vectorizer, ["generate_embeddings", "verify_vector_consistency"]),
        (graph_builder, ["_owns_driver"]),
    ):
        for name in names:
            assert not hasattr(module, name), f"{module.__name__}.{name} still exists"

    assert not hasattr(graph_builder.GraphBuilder("bolt://x", "u", "p"), "_owns_driver")
    requirements = open(os.path.join(REPO_ROOT, "requirements.txt"), encoding="utf-8").read()
    assert "structlog" not in requirements


def test_unconfigured_llm_messages_are_provider_agnostic(monkeypatch):
    import answer_generator
    import question_generator

    for var in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    answer = answer_generator.generate_final_answer("context", "question")
    assert "Azure OpenAI" not in answer
    assert "No LLM provider is configured" in answer
    assert "".join(answer_generator.generate_final_answer_stream("context", "question")) == answer
    assert question_generator.generate_questions([{"text": "chunk"}]) == []


def test_local_embedding_requires_sentence_transformers(monkeypatch):
    import vectorizer

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import raises ImportError
    vectorizer._load_local_model.cache_clear()
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        vectorizer.get_vector_model("local", model_name="m", device="cpu")
    vectorizer._load_local_model.cache_clear()


def test_pypdf_is_imported_lazily():
    source = open(os.path.join(REPO_ROOT, "data_loader.py"), encoding="utf-8").read()
    module_level = [line for line in source.splitlines() if line.startswith("import pypdf")]
    assert module_level == []
    assert "import pypdf" in source


# --- Finding 4: multi-worker startup guards ----------------------------------

def test_detect_worker_count(monkeypatch):
    import startup_guards

    monkeypatch.delenv("API_WORKERS", raising=False)
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    assert startup_guards.detect_worker_count() == 1
    monkeypatch.setenv("WEB_CONCURRENCY", "4")
    assert startup_guards.detect_worker_count() == 4
    monkeypatch.setenv("API_WORKERS", "2")
    assert startup_guards.detect_worker_count() == 2
    monkeypatch.setenv("API_WORKERS", "bogus")
    assert startup_guards.detect_worker_count() == 4


@pytest.mark.parametrize("env,fragment", [
    ({}, "AUTH_SECRET_KEY is unset"),
    ({"AUTH_SECRET_KEY": "s" * 32}, "JOB_BACKEND is not 'redis'"),
    ({"AUTH_SECRET_KEY": "s" * 32, "JOB_BACKEND": "redis"}, "JOB_BACKEND is not 'redis'"),
])
def test_multi_worker_startup_is_refused_when_unsafe(monkeypatch, env, fragment):
    import startup_guards

    for key in ("REDIS_URL", "ALLOW_UNSAFE_MULTI_WORKER", "AUTH_SECRET_KEY", "JOB_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match=fragment):
        startup_guards.enforce_multi_process_safety(4)


def test_multi_worker_startup_is_refused_when_redis_is_unreachable(monkeypatch):
    import startup_guards

    monkeypatch.setenv("AUTH_SECRET_KEY", "s" * 32)
    monkeypatch.setenv("JOB_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.delenv("ALLOW_UNSAFE_MULTI_WORKER", raising=False)
    monkeypatch.setattr(startup_guards, "_parent_command_line", lambda: "")
    import job_queue

    monkeypatch.setattr(job_queue.job_queue, "_get_redis", lambda: None)
    with pytest.raises(RuntimeError, match="Redis is unreachable"):
        startup_guards.enforce_multi_process_safety(4)


def test_single_worker_and_safe_multi_worker_are_allowed(monkeypatch):
    import startup_guards

    for key in ("ALLOW_UNSAFE_MULTI_WORKER", "AUTH_SECRET_KEY", "JOB_BACKEND", "REDIS_URL", "WEB_CONCURRENCY"):
        monkeypatch.delenv(key, raising=False)
    startup_guards.enforce_multi_process_safety(1)
    startup_guards.enforce_multi_process_safety()  # detection -> 1 in a plain process

    monkeypatch.setenv("AUTH_SECRET_KEY", "s" * 32)
    monkeypatch.setenv("JOB_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    import job_queue

    monkeypatch.setattr(job_queue.job_queue, "_get_redis", lambda: object())
    startup_guards.enforce_multi_process_safety(4)


def test_unsafe_multi_worker_override_warns_instead(monkeypatch, caplog):
    import startup_guards

    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    monkeypatch.delenv("JOB_BACKEND", raising=False)
    monkeypatch.setenv("ALLOW_UNSAFE_MULTI_WORKER", "1")
    with caplog.at_level("WARNING"):
        startup_guards.enforce_multi_process_safety(4)
    assert "Refusing to start" in caplog.text


def test_dockerfile_defaults_to_a_single_worker():
    dockerfile = open(os.path.join(REPO_ROOT, "Dockerfile"), encoding="utf-8").read()
    cmd = dockerfile.split("CMD ", 1)[1].strip()
    assert '"--workers", "1"' in cmd
    assert '"--workers", "4"' not in cmd


# --- Optimization: stats / questions polls do not re-deserialize pickles -----

def test_stats_and_questions_polling_use_the_metadata_cache(tenant_root, monkeypatch, tmp_path):
    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "poll.txt", "Polling content for stats.")
    assert "successfully" in _build("poll", f1, monkeypatch)["status"]

    stats = core_logic.get_tenant_corpus_stats("poll")
    assert stats["total_chunks"] == 1 and stats["total_questions"] == 1
    assert core_logic.get_previous_questions("poll") == ["q_poll.txt_size_200_chunk_0"]

    real_load = core_logic.secure_pickle_load
    with patch.object(core_logic, "secure_pickle_load", side_effect=AssertionError("re-deserialized")) as spy:
        for _ in range(10):
            assert core_logic.get_tenant_corpus_stats("poll")["total_chunks"] == 1
            assert core_logic.get_previous_questions("poll")
        spy.assert_not_called()

    # A rebuild invalidates the cache and the new numbers show up.
    f2 = _write_doc(upload, "poll2.txt", "More polling content.")
    core_logic.build_or_update_database(
        tenant_id="poll", uploaded_file_paths=[f2], chunk_sizes=[200],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    assert core_logic.get_tenant_corpus_stats("poll")["total_chunks"] == 2
    assert len(core_logic.get_previous_questions("poll")) == 2
    assert real_load is core_logic.secure_pickle_load


def test_questions_file_is_the_single_source_of_truth(tenant_root, monkeypatch, tmp_path):
    upload = tmp_path / "uploads"
    upload.mkdir()
    f1 = _write_doc(upload, "q.txt", "Single source of truth.")
    _build("single", f1, monkeypatch)
    paths = core_logic.get_tenant_paths("single")
    assert os.path.exists(paths.questions_file)
    assert "previous_questions.pkl" not in os.listdir(paths.tenant_dir)  # duplicate write removed
