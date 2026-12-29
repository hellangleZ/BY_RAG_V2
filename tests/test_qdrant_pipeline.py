"""Corpus publication, recovery and real Qdrant integration (opt-in)."""

import os
import uuid
from pathlib import Path

import httpx
import numpy as np
import pytest

import core_logic as core
from corpus_store import CorpusError, load_snapshot
from model_config import embedding_params
from secure_pickle import secure_pickle_dump
from vector_store import LEGACY_BATCH


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    import answer_generator
    import retriever
    import vectorizer

    def vectors(rows, **_):
        return np.tile(np.array([[0.75, 0.25, 0.0, 0.0]], dtype=np.float32), (len(rows), 1))

    monkeypatch.setattr(vectorizer, "vectorize_documents", vectors)
    monkeypatch.setattr(vectorizer, "vectorize_questions", vectors)
    monkeypatch.setattr(retriever, "vectorize_questions", vectors)
    monkeypatch.setattr(core, "get_generate_questions_func", lambda: lambda docs: ["Who owns " + docs[0]["text"]])
    monkeypatch.setattr(answer_generator, "generate_final_answer", lambda ctx, q: ctx)

    def build(name, content, tenant="t1"):
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        return core.build_or_update_database(tenant, [str(path)], [200], embedding_params(), use_bm25=True)

    return build


def test_failed_batch_not_published_or_marked_processed(pipeline, qdrant_stub):
    assert pipeline("one.txt", "alpha")["total_documents"] == 1
    paths = core.get_tenant_paths("t1")
    before = paths.snapshot.read_bytes()
    # Fail the document upload after the questions have been written.
    original = qdrant_stub.handle

    def handler(req):
        if req.method == "PUT" and req.url.path.endswith("/test_documents/points"):
            return httpx.Response(503)
        return original(req)

    qdrant_stub.store._client.close()
    qdrant_stub.store._client = httpx.Client(base_url="http://qdrant.test", transport=httpx.MockTransport(handler))
    result = pipeline("two.txt", "beta")
    assert result["status_code"] == 503
    assert "status" not in result
    assert paths.snapshot.read_bytes() == before
    assert paths.source_names() == ["one.txt"]
    assert qdrant_stub.store.counts("t1") == {"questions": 1, "documents": 1}
    assert core.query_documents("t1", "alpha", embedding_params())["answer"] == "alpha"

    qdrant_stub.store._client.close()
    qdrant_stub.store._client = httpx.Client(base_url="http://qdrant.test", transport=httpx.MockTransport(original))
    assert pipeline("two.txt", "beta")["total_documents"] == 2


def test_failed_deletion_preserves_metadata(pipeline, qdrant_stub):
    pipeline("example.txt", "first")
    qdrant_stub.fail = "/points/delete"
    with pytest.raises(httpx.HTTPStatusError):
        core.clear_tenant_corpus("t1")
    assert core.get_tenant_paths("t1").snapshot.exists()


def test_clear_keeps_ontology_and_queued_uploads(pipeline, qdrant_stub):
    from ontology import apply_preset_to_tenant, load_tenant_ontology

    apply_preset_to_tenant("t1", "enterprise")
    pipeline("one.txt", "alpha")
    stage = Path(core.get_tenant_paths("t1").tenant_dir, ".job_staging")
    stage.mkdir()
    (stage / "pending.txt").write_text("pending")
    assert core.clear_tenant_corpus("t1")["cleared"]
    assert load_tenant_ontology("t1").name == "enterprise"
    assert (stage / "pending.txt").read_text() == "pending"
    assert not core.get_tenant_corpus_stats("t1")["ready"]
    assert not core.clear_tenant_corpus("t1")["cleared"]


def test_config_change_blocks_mixed_embedding_space(pipeline, qdrant_stub, monkeypatch):
    pipeline("one.txt", "alpha")
    monkeypatch.setenv("DEFAULT_LOCAL_MODEL_NAME", "other-same-dimension")
    assert "Embedding configuration changed" in pipeline("two.txt", "beta")["error"]
    assert not core.get_tenant_corpus_stats("t1")["ready"]
    assert core.query_documents("t1", "q", embedding_params())["status_code"] == 409
    assert core.reindex_database("t1", embedding_params())["total_documents"] == 1
    assert core.get_tenant_corpus_stats("t1")["ready"]
    assert pipeline("two.txt", "beta")["total_documents"] == 2


def test_recover_invalid_metadata_only_from_approved_source(pipeline, qdrant_stub):
    pipeline("one.txt", "alpha")
    paths = core.get_tenant_paths("t1")
    paths.snapshot.write_bytes(b"truncated test fixture")
    assert "failed validation" in pipeline("two.txt", "beta")["error"]
    assert paths.snapshot.read_bytes() == b"truncated test fixture"
    with pytest.raises(CorpusError):
        core.reindex_database("t1", embedding_params())
    result = core.reindex_database("t1", embedding_params(), from_sources=True)
    assert result["total_documents"] == 1
    assert core.query_documents("t1", "alpha", embedding_params())["answer"] == "alpha"


def test_missing_remote_points_not_ready(pipeline, qdrant_stub):
    pipeline("one.txt", "alpha")
    qdrant_stub.store.delete_tenant("t1")
    stats = core.get_tenant_corpus_stats("t1")
    assert not stats["ready"] and "Qdrant" in stats["index_issue"]
    assert "Error:" in core.verify_data_consistency_core("t1")[0]
    assert "error" in pipeline("two.txt", "beta")


def test_csv_ids_unique_across_files_and_rows(pipeline, qdrant_stub):
    pipeline("one.csv", 'id,text\n1,"red\nline2"\n1,blue\n')
    assert pipeline("two.csv", "id,text\n1,green\n")["total_documents"] == 3
    data = load_snapshot(core.get_tenant_paths("t1"))
    assert len(data["doc_by_id"]) == 3
    assert data["documents"][0]["text"] == "red\nline2"


def _legacy_roundtrip(store, pipeline):
    tenant = "legacy"
    paths = core.get_tenant_paths(tenant)
    folder = Path(paths.tenant_dir)
    folder.mkdir(parents=True)
    docs = [{"source": "old.txt", "text": "alpha", "id": "oldid"}]
    qs, mapping = ["alpha?"], {"alpha?": "oldid"}
    for filename, content in (("documents.pkl", docs), ("questions.pkl", qs),
                              ("question_to_doc_mapping.pkl", mapping)):
        secure_pickle_dump(content, folder / filename)
    vec = np.array([[1, 0, 0, 0]], dtype="float32")
    store.upsert_documents(tenant, docs, vec)
    store.upsert_questions(tenant, qs, mapping, vec)
    assert core.query_documents(tenant, "alpha", embedding_params())["answer"] == "alpha"
    assert pipeline("new.txt", "beta", tenant)["total_documents"] == 2
    batches = load_snapshot(paths)["batches"]
    assert len(batches) == 2 and batches[0] == LEGACY_BATCH
    store.upsert_documents(tenant, docs, vec, batch_id="unpublished")
    assert store.counts(tenant, batches) == {"documents": 2, "questions": 2}
    assert store.counts(tenant)["documents"] == 3
    assert core.get_tenant_corpus_stats(tenant)["ready"]
    assert pipeline("other.txt", "other", "unrelated")["total_documents"] == 1
    query = core.query_documents(tenant, "alpha", embedding_params(), use_bm25=True)
    assert {doc["source"] for doc in query["related_documents"]} == {"new.txt", "old.txt"}
    assert "bm25" in query["related_documents"][0]["matched_via"]
    assert core.clear_tenant_corpus(tenant)["cleared"]
    assert store.counts(tenant) == {"documents": 0, "questions": 0}
    assert store.counts("unrelated") == {"documents": 1, "questions": 1}


def test_legacy_points_and_unpublished_batch(pipeline, qdrant_stub):
    _legacy_roundtrip(qdrant_stub.store, pipeline)


@pytest.mark.skipif(not os.getenv("BYRAG_TEST_QDRANT_URL"), reason="Requires an isolated Qdrant test server")
def test_real_qdrant_roundtrip(monkeypatch, pipeline):
    from vector_store import get_qdrant_store

    monkeypatch.setenv("QDRANT_URL", os.environ["BYRAG_TEST_QDRANT_URL"])
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", "byrag_test_" + uuid.uuid4().hex)
    store = get_qdrant_store()
    try:
        _legacy_roundtrip(store, pipeline)
    finally:
        for collection in (store.docs_collection, store.questions_collection):
            store._client.delete(f"/collections/{collection}").raise_for_status()


def test_reindex_cli_readonly_until_explicit_apply(pipeline, qdrant_stub, monkeypatch, capsys):
    from reindex_qdrant import main

    monkeypatch.setenv("DEFAULT_LOCAL_MODEL_NAME", "test-encoder")
    pipeline("one.txt", "alpha")
    paths = core.get_tenant_paths("t1")
    snapshot = paths.snapshot.read_bytes()
    assert main([]) == 0
    assert "[t1] 1 source" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--apply"])
    qdrant_stub.store.delete_tenant("t1")
    assert main(["--tenant", "t1"]) == 1
    assert paths.snapshot.read_bytes() == snapshot
    assert not qdrant_stub.store.counts("t1")["documents"]
    assert main(["--tenant", "t1", "--apply"]) == 0
    assert core.get_tenant_corpus_stats("t1")["ready"]
    paths.snapshot.write_bytes(b"truncated")
    args = ["--tenant", "t1", "--from-files", "--chunk-sizes", "200"]
    assert main(args) == 1
    assert paths.snapshot.read_bytes() == b"truncated"
    monkeypatch.setenv("LLM_PROVIDER", "chat")
    monkeypatch.setenv("LLM_BASE_URL", "http://test.invalid")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    assert main([*args, "--apply"]) == 0
    assert core.get_tenant_corpus_stats("t1")["ready"]


def test_switching_provider_or_model_bypasses_old_answers(pipeline, qdrant_stub, monkeypatch):
    import answer_generator

    calls = []

    def answer(context, query):
        calls.append(query)
        return str(len(calls))

    monkeypatch.setattr(answer_generator, "generate_final_answer", answer)
    pipeline("one.txt", "alpha")
    monkeypatch.setenv("LLM_PROVIDER", "responses")
    monkeypatch.setenv("LLM_MODEL", "first")

    def run():
        return core.query_documents("t1", "query", embedding_params())

    assert run()["answer"] == "1"
    assert run()["cache_hit"] is True
    monkeypatch.setenv("LLM_MODEL", "second")
    assert run()["answer"] == "2"
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    assert run()["answer"] == "3"
    assert run()["cache_hit"] is True


def test_stream_failure_does_not_emit_done(pipeline, qdrant_stub, monkeypatch):
    import answer_generator

    def interrupted(*args, **kwargs):
        yield "a partial reply"
        raise ValueError("interrupted")

    pipeline("one.txt", "alpha")
    monkeypatch.setattr(answer_generator, "generate_final_answer_stream", interrupted)
    events = list(core.stream_query_documents("t1", "query", embedding_params()))
    assert [e["event"] for e in events] == ["meta", "delta", "error"]


def test_incremental_tokenization_and_bm25_policy(pipeline, qdrant_stub, tmp_path, monkeypatch):
    import retriever

    def add(name, text, **kwargs):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return core.build_or_update_database("t1", [str(path)], [200], embedding_params(), **kwargs)

    first = add("one.txt", "alpha 上海")
    assert first["bm25_enabled"] and first["snapshot_bytes"] > 0
    paths = core.get_tenant_paths("t1")
    before = load_snapshot(paths)
    old = paths.segment(before["segments"][0])
    stamp = old.stat().st_mtime_ns
    calls, tokenize = [], retriever.tokenize_for_bm25
    monkeypatch.setattr(retriever, "tokenize_for_bm25", lambda text: calls.append(text) or tokenize(text))
    result = add("two.txt", "beta 上海")
    assert result["bm25_enabled"] and result["active_batches"] == 2
    snap = load_snapshot(paths, fresh=True)
    assert calls == ["beta 上海"] and old.stat().st_mtime_ns == stamp
    assert len(snap["segments"]) == 2 and before["bm25_model"].corpus_size == 1
    expected = retriever.build_bm25_model(snap["documents"])
    for query in ["上海", "alpha", "beta", "other"]:
        np.testing.assert_allclose(snap["bm25_model"].get_scores(tokenize(query)), expected.get_scores(tokenize(query)))
    assert not add("three.txt", "gamma", use_bm25=False)["bm25_enabled"]
    assert not add("four.txt", "delta")["bm25_enabled"]
    assert load_snapshot(paths)["bm25_model"] is None
    assert add("five.txt", "theta", use_bm25=True)["bm25_enabled"]
    final = load_snapshot(paths, fresh=True)
    assert final["bm25_model"].corpus_size == 5 and len(final["segments"]) == 1
    stats = core.get_tenant_corpus_stats("t1")
    assert stats["build_ms"] >= 0 and stats["unreferenced_points"] == {"questions": 0, "documents": 0}


def test_manifest_signed_and_atomic(pipeline, qdrant_stub, monkeypatch):
    import corpus_store

    assert pipeline("one.txt", "alpha")["total_documents"] == 1
    paths = core.get_tenant_paths("t1")
    segments = list(paths.segments.iterdir())
    original = corpus_store.secure_pickle_dump

    def fail_manifest(obj, path):
        if path == paths.snapshot:
            raise OSError("injected failure")
        return original(obj, path)

    monkeypatch.setattr(corpus_store, "secure_pickle_dump", fail_manifest)
    with pytest.raises(OSError):
        pipeline("two.txt", "beta")
    assert list(paths.segments.iterdir()) == segments
    assert len(load_snapshot(paths, fresh=True)["documents"]) == 1
    assert qdrant_stub.store.counts("t1") == {"questions": 1, "documents": 1}
    segments[0].write_bytes(b"incomplete")
    with pytest.raises(CorpusError):
        load_snapshot(paths, fresh=True)


def test_repeated_upload_and_shared_question(pipeline, qdrant_stub, monkeypatch):
    monkeypatch.setattr(core, "get_generate_questions_func", lambda: lambda docs: ["both?"])
    pipeline("one.txt", "alpha")
    pipeline("two.txt", "beta")
    paths = core.get_tenant_paths("t1")
    signature = paths.signature()
    assert pipeline("two.txt", "beta")["new_files_processed_count"] == 0
    assert paths.signature() == signature
    snap = load_snapshot(paths, fresh=True)
    assert len(snap["mapping"]["both?"]) == 2
    assert qdrant_stub.store.counts("t1") == {"questions": 2, "documents": 2}


def _maintenance_roundtrip(pipeline, store, monkeypatch):
    import corpus_maintenance as maintenance
    import vectorizer

    for name in ("one", "two", "three"):
        assert "status" in pipeline(name + ".txt", name)
    assert "status" in pipeline("other.txt", "other", "t2")
    paths = core.get_tenant_paths("t1")
    before = paths.signature()
    current = [1000.0]
    monkeypatch.setattr(maintenance, "time", type("Clock", (), {"time": lambda: current[0]}))
    monkeypatch.setattr(vectorizer, "vectorize_documents", lambda *a, **kw: pytest.fail("Re-embedded documents"))
    report = maintenance.maintain("t1", consolidate=True)
    assert report["active_batches"] == 3 and not report["applied"]
    assert paths.signature() == before and not paths.retirement.exists()
    report = maintenance.maintain("t1", apply=True, consolidate=True)
    assert report["active_batches"] == report["active_segments"] == 1
    assert len(report["retained"]) == 6 and not report["deleted"]
    assert core.get_tenant_corpus_stats("t1")["unreferenced_points"] == {"documents": 3, "questions": 3}
    counts = {"questions": 3, "documents": 3}
    assert store.counts("t1", load_snapshot(paths)["batches"]) == counts
    current[0] += 24 * 3600 - 1
    assert not maintenance.maintain("t1", apply=True)["deleted"]
    current[0] += 2
    assert len(maintenance.maintain("t1")["eligible"]) == 6
    assert store.counts("t1")["questions"] == 6
    assert len(maintenance.maintain("t1", apply=True)["deleted"]) == 6
    assert store.counts("t1") == counts
    assert store.counts("t2") == {"documents": 1, "questions": 1}
    assert len(list(paths.segments.iterdir())) == 1
    result = core.query_documents("t1", "one", embedding_params(), use_bm25=True)
    assert len(result["related_documents"]) == 3
    assert result["related_documents"][0]["final_rank"] == 1
    assert result["related_documents"][0]["channel_ranks"]["bm25"] == 1
    with pytest.raises(ValueError):
        maintenance.maintain("t1", apply=True, retention_hours=0)


def test_maintenance_roundtrip(qdrant_stub, monkeypatch, pipeline):
    _maintenance_roundtrip(pipeline, qdrant_stub.store, monkeypatch)


@pytest.mark.skipif(not os.getenv("BYRAG_TEST_QDRANT_URL"), reason="Requires an isolated Qdrant test server")
def test_real_qdrant_maintenance(monkeypatch, pipeline):
    from vector_store import get_qdrant_store

    monkeypatch.setenv("QDRANT_URL", os.environ["BYRAG_TEST_QDRANT_URL"])
    monkeypatch.setenv("QDRANT_COLLECTION_PREFIX", "byrag_test_" + uuid.uuid4().hex)
    store = get_qdrant_store()
    try:
        _maintenance_roundtrip(pipeline, store, monkeypatch)
    finally:
        for collection in (store.docs_collection, store.questions_collection):
            store._client.delete(f"/collections/{collection}").raise_for_status()


def test_maintenance_rollback_and_signed_state(qdrant_stub, monkeypatch, pipeline):
    import corpus_maintenance as maintenance

    pipeline("one.txt", "alpha")
    pipeline("two.txt", "beta")
    paths = core.get_tenant_paths("t1")
    before = paths.signature()
    original = qdrant_stub.store.copy_batches

    def fail_after_copy(*args):
        original(*args)
        raise RuntimeError("simulated compaction failure")

    monkeypatch.setattr(qdrant_stub.store, "copy_batches", fail_after_copy)
    with pytest.raises(RuntimeError):
        maintenance.maintain("t1", apply=True, consolidate=True)
    assert paths.signature() == before
    assert qdrant_stub.store.counts("t1") == {"documents": 2, "questions": 2}
    paths.snapshot.write_bytes(b"incomplete")
    with pytest.raises(CorpusError):
        maintenance.maintain("t1", apply=True)
    assert qdrant_stub.store.counts("t1") == {"documents": 2, "questions": 2}


def test_retrieve_only_uses_published_passages_and_matches_stream_sources(
        pipeline, qdrant_stub, client, auth_headers, monkeypatch):
    import json
    import answer_generator
    from conftest import register_and_login

    tenant = client.get("/api/me", headers=auth_headers).json()["tenant_id"]
    pipeline("source.txt", "Public park near the library.", tenant)
    pipeline("other.txt", "Different collection.", "another")
    req = {"question": "Where is the park?", "use_bm25": True, "auto_route": False, "top_k": 1}
    monkeypatch.setattr(answer_generator, "generate_final_answer", lambda *a, **kw: pytest.fail("generated text"))
    response = client.post("/api/retrieve", json=req, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert "answer" not in data
    assert data["source_documents"][0]["text"] == "Public park near the library."
    assert data["source_documents"][0]["source"] == "source.txt"
    assert data["routing_decision"]["use_bm25"]
    assert data["routing_decision"]["graph_status"] == "skipped"
    other, _ = register_and_login(client, "other")
    assert client.post("/api/retrieve", json=req, headers=other).status_code == 400

    monkeypatch.setattr(answer_generator, "generate_final_answer_stream", lambda *a, **kw: iter(["near the library"]))
    stream = client.post("/api/query/stream", json=req, headers=auth_headers)
    meta = json.loads(next(line[6:] for line in stream.text.splitlines() if line.startswith("data: ")))
    for key in ("source_documents", "related_questions", "graph_context", "graph_enhanced", "routing_decision"):
        assert data[key] == meta[key]
