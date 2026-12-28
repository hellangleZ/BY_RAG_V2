"""Tests for core_logic: tenant path isolation and the build/query pipeline.

HTTP-level doubles replace external services. The snapshot, BM25 index,
retrieval fusion and per-tenant file operations run in temporary directories.
"""

import numpy as np
import pytest

import core_logic


DIM = 8


@pytest.fixture
def tenant_root(tmp_path, monkeypatch, qdrant_stub):
    monkeypatch.setattr(core_logic, "TENANTS_ROOT", str(tmp_path / "tenant_data"))
    return tmp_path


# --- Tenant path validation ----------------------------------------------

def test_tenant_path_isolation(tenant_root):
    a = core_logic.get_tenant_paths("alpha")
    b = core_logic.get_tenant_paths("beta")
    assert a.tenant_dir != b.tenant_dir
    assert "alpha" in str(a.snapshot)
    assert "beta" in str(b.snapshot)


@pytest.mark.parametrize("bad", ["../evil", "a/b", "", "x" * 65, "..", "a b"])
def test_tenant_id_rejects_unsafe(bad, tenant_root):
    with pytest.raises(ValueError):
        core_logic.get_tenant_paths(bad)


# --- Build + query happy path with stubbed embeddings ---------------------

def _fake_vectors(items, **kwargs):
    # Works for both question (list[str]) and document (list[dict]) inputs.
    return np.ones((len(items), DIM), dtype="float32")


def _stub_pipeline(monkeypatch):
    import vectorizer
    monkeypatch.setattr(vectorizer, "vectorize_questions", _fake_vectors)
    monkeypatch.setattr(vectorizer, "vectorize_documents", _fake_vectors)
    monkeypatch.setattr(
        core_logic, "get_generate_questions_func",
        lambda: (lambda docs: [f"q_{d['id']}" for d in docs]),
    )


def _write_doc(dir_path, name, text):
    p = dir_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_build_creates_tenant_files(tenant_root, monkeypatch, tmp_path):
    _stub_pipeline(monkeypatch)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "doc1.txt", "Apples are a fruit.")

    result = core_logic.build_or_update_database(
        tenant_id="alpha",
        uploaded_file_paths=[f1],
        chunk_sizes=[100],
        vectorizer_params={"model_type": "local"},
        use_bm25=True,
    )

    assert "successfully" in result["status"].lower()
    assert result["qdrant_questions_count"] == result["total_questions"]
    paths = core_logic.get_tenant_paths("alpha")
    assert paths.snapshot.exists()
    from corpus_store import load_snapshot
    data = load_snapshot(paths)
    assert data["questions"] and data["mapping"] and data["documents"]
    assert data["bm25_model"] is not None
    assert not list(paths.snapshot.parent.glob("*.index"))


def test_query_after_build(tenant_root, monkeypatch, tmp_path):
    _stub_pipeline(monkeypatch)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "doc1.txt", "Bananas are yellow.")
    core_logic.build_or_update_database(
        tenant_id="alpha", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )

    import retriever
    import answer_generator
    monkeypatch.setattr(
        retriever, "retrieve_documents",
        lambda **kw: {
            "related_questions": [{"question": "q", "doc_id": "doc1.txt", "distance": 0.1}],
            "related_documents": [{"doc_id": "doc1.txt_size_100_chunk_0", "text": "Bananas are yellow.", "distance": 0.1}],
        },
    )
    monkeypatch.setattr(answer_generator, "generate_final_answer", lambda ctx, q: "STUB ANSWER")

    res = core_logic.query_documents(
        tenant_id="alpha", user_query="what color are bananas?",
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    assert res["answer"] == "STUB ANSWER"
    assert res["related_documents"]


def test_query_missing_files_for_other_tenant(tenant_root, monkeypatch, tmp_path):
    _stub_pipeline(monkeypatch)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "doc1.txt", "Cats are mammals.")
    core_logic.build_or_update_database(
        tenant_id="alpha", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )

    # Tenant "beta" has built nothing -> its query must fail with missing files,
    # proving alpha's data is not visible to beta.
    res = core_logic.query_documents(
        tenant_id="beta", user_query="anything",
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    assert "error" in res
    assert "Missing required files" in res["error"]


def test_verify_consistency_reports_missing(tenant_root):
    report = core_logic.verify_data_consistency_core("never-built")
    assert any("does not exist" in line for line in report)


def test_build_returns_error_when_no_vectors(tenant_root, monkeypatch, tmp_path):
    # Stub generation but make vectorization yield an empty array -> error path.
    import vectorizer
    empty = np.empty((0, DIM), dtype="float32")
    monkeypatch.setattr(vectorizer, "vectorize_questions", lambda items, **kw: empty)
    monkeypatch.setattr(vectorizer, "vectorize_documents", lambda items, **kw: empty)
    monkeypatch.setattr(
        core_logic, "get_generate_questions_func",
        lambda: (lambda docs: [f"q_{d['id']}" for d in docs]),
    )
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "doc1.txt", "Some text.")

    result = core_logic.build_or_update_database(
        tenant_id="alpha", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )
    # Must be reported as an error (not a success "status"), so the API returns non-200.
    assert "error" in result
    assert "status" not in result


def test_incremental_build_only_embeds_new_docs_and_keeps_duplicate_safe(tenant_root, monkeypatch, tmp_path):
    """Incremental build embeds only newly added items and duplicate uploads never delete stored files."""
    import os
    import vectorizer

    embedded_doc_counts = []
    embedded_q_counts = []

    def tracking_vec_q(items, **kwargs):
        embedded_q_counts.append(len(items))
        return np.ones((len(items), DIM), dtype="float32")

    def tracking_vec_d(items, **kwargs):
        embedded_doc_counts.append(len(items))
        return np.ones((len(items), DIM), dtype="float32")

    monkeypatch.setattr(vectorizer, "vectorize_questions", tracking_vec_q)
    monkeypatch.setattr(vectorizer, "vectorize_documents", tracking_vec_d)
    monkeypatch.setattr(
        core_logic, "get_generate_questions_func",
        lambda: (lambda docs: [f"q_{d['id']}" for d in docs]),
    )

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "doc1.txt", "First document content.")
    r1 = core_logic.build_or_update_database(
        tenant_id="inc", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=True,
    )
    assert r1["incremental"] is False
    assert embedded_doc_counts == [1]

    # Re-uploading identical doc1.txt must NOT delete tenant's stored doc1.txt!
    dup_res = core_logic.build_or_update_database(
        tenant_id="inc", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=True,
    )
    assert "No new documents" in dup_res["status"]
    paths = core_logic.get_tenant_paths("inc")
    assert os.path.exists(os.path.join(paths.documents_dir, "doc1.txt"))

    # Uploading doc2.txt must incrementally embed ONLY the 1 new chunk & 1 new question.
    f2 = _write_doc(upload_dir, "doc2.txt", "Second document content.")
    r2 = core_logic.build_or_update_database(
        tenant_id="inc", uploaded_file_paths=[f2], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=True,
    )
    assert r2["incremental"] is True
    assert r2["total_documents"] == 2
    assert r2["qdrant_documents_count"] == 2
    assert embedded_doc_counts == [1, 1]
    assert embedded_q_counts == [1, 1]


def test_q2q_and_bilingual_bm25_rrf_retrieval(monkeypatch, qdrant_stub):
    """Q2Q matches resolve into related_documents and Chinese BM25 matches accurately."""
    import retriever

    docs = [
        {"id": "d_q2q", "text": "白嘉轩共有三个儿子，分别是白孝文、白孝武、白孝义。", "source": "bailuyuan.txt"},
        {"id": "d_other", "text": "Unrelated English paragraph about astronomy and stars.", "source": "astro.txt"},
    ]
    questions = ["白嘉轩有几个儿子？", "What is astronomy?"]
    mapping = {"白嘉轩有几个儿子？": "d_q2q", "What is astronomy?": "d_other"}

    # Craft vectors so Q2Q strongly matches d_q2q ([1,0,0,0]) while doc vector matches d_other!
    store = qdrant_stub.store
    q_vecs = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype="float32")
    d_vecs = np.array([[0, 0, 1, 0], [1, 0, 0, 0]], dtype="float32")
    store.upsert_questions("test", questions, mapping, q_vecs, batch_id="one")
    store.upsert_documents("test", docs, d_vecs, batch_id="one")

    bm25 = retriever.build_bm25_model(docs)
    monkeypatch.setattr(
        retriever, "vectorize_questions",
        lambda qs, **kw: np.array([[1, 0, 0, 0]], dtype="float32"),
    )

    res = retriever.retrieve_documents(
        user_query="白嘉轩有几个儿子？",
        qdrant_store=store, tenant_id="test", batches=["one"],
        documents=docs,
        vectorizer_params={"model_type": "local"},
        bm25_model=bm25,
        top_k=2,
    )

    # d_q2q hits BOTH Q2Q vector and Chinese BM25 -> must rank #1 via RRF!
    assert res["related_documents"][0]["doc_id"] == "d_q2q"
    assert "question_vector" in res["related_documents"][0]["matched_via"]
    assert "bm25" in res["related_documents"][0]["matched_via"]
    assert res["related_documents"][0]["source"] == "bailuyuan.txt"


def test_use_graph_injects_context_into_answer(tenant_root, monkeypatch, tmp_path):
    """use_graph=True passes tenant-scoped graph summary into answer generation and sets graph_enhanced."""
    _stub_pipeline(monkeypatch)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "doc1.txt", "White deer plain story.")
    core_logic.build_or_update_database(
        tenant_id="alpha", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=False,
    )

    import retriever
    import answer_generator

    monkeypatch.setattr(
        retriever, "retrieve_documents",
        lambda **kw: {
            "related_questions": [],
            "related_documents": [{"doc_id": "doc1.txt_size_100_chunk_0", "text": "White deer plain story."}],
        },
    )

    captured = {}

    def fake_graph_ctx(query, tenant_id=None):
        captured["tenant_id"] = tenant_id
        return {
            "entities": [{"name": "白嘉轩", "type": "人物"}],
            "relations": [{"source": "白嘉轩", "relation": "父亲", "target": "白孝文"}],
            "summary": "相关实体：\n- 白嘉轩 (人物)",
        }

    def fake_answer(context, user_question, graph_context=None):
        captured["graph_context"] = graph_context
        return "GRAPH-ENHANCED ANSWER"

    monkeypatch.setattr(core_logic, "_get_graph_context", fake_graph_ctx)
    monkeypatch.setattr(answer_generator, "generate_final_answer", fake_answer)

    res = core_logic.handle_query_pipeline(
        tenant_id="alpha",
        user_query_text="白嘉轩是谁？",
        vectorizer_config={"model_type": "local"},
        use_bm25_flag=False,
        use_graph=True,
    )

    assert res["answer"] == "GRAPH-ENHANCED ANSWER"
    assert res["graph_enhanced"] is True
    assert captured["tenant_id"] == "alpha"
    assert "白嘉轩" in captured["graph_context"]


def test_data_loader_encodings_and_flexible_csv(tmp_path):
    """data_loader handles GBK text, UTF-8-BOM arbitrary CSV, and uppercase extensions."""
    import data_loader

    gbk_file = tmp_path / "NOTES.TXT"
    gbk_file.write_bytes("中文GBK编码测试。第二句内容在这里！".encode("gbk"))

    csv_file = tmp_path / "table.CSV"
    csv_file.write_bytes("\ufefftitle,content\nIntro,Hello from flexible CSV\n".encode("utf-8"))

    md_file = tmp_path / "guide.md"
    md_file.write_text("# Heading\nMarkdown content.", encoding="utf-8")

    docs = data_loader.load_documents(str(tmp_path), chunk_sizes=[50])
    sources = {d["source"] for d in docs}
    assert sources == {"NOTES.TXT", "table.CSV", "guide.md"}
    assert any("中文GBK编码测试" in d["text"] for d in docs)
    assert any("Hello from flexible CSV" in d["text"] for d in docs)


def test_graph_builder_chunk_terminates_and_querier_cypher_valid():
    """GraphBuilder.chunk_text never infinite-loops and GraphQuerier emits valid tenant-scoped Cypher."""
    from graph_builder import GraphBuilder, GraphQuerier

    # Previously chunk_size=100 with default chunk_overlap=200 caused an infinite loop!
    builder = GraphBuilder(chunk_size=100, chunk_overlap=200)
    chunks = builder.chunk_text("这是一段测试文本。" * 40)
    assert len(chunks) > 1

    # Verify GraphQuerier uses integer literal bounds (never $depth) and tenant_id filter
    executed = []

    class FakeSession:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def run(self, cypher, **params):
            executed.append((cypher, params))
            class FakeResult:
                def __iter__(self):
                    return iter([])
                def single(self):
                    return None
            return FakeResult()

    class FakeDriver:
        def session(self):
            return FakeSession()
        def close(self):
            pass

    querier = GraphQuerier(tenant_id="tenant_x")
    querier._driver = FakeDriver()
    querier.find_path("A", "B", max_depth=3)
    querier.get_neighbors("A", depth=2)

    assert len(executed) == 2
    for cypher, params in executed:
        assert "$depth" not in cypher
        assert "tenant_id" in cypher
        assert params.get("tenant_id") == "tenant_x"
    assert "*1..3" in executed[0][0]
    assert "*1..2" in executed[1][0]

    with pytest.raises(ValueError):
        querier.find_path("A", "B", max_depth=99)


def test_corpus_stats_and_clear(tenant_root, monkeypatch, tmp_path):
    """Corpus stats reflect indexed docs and clear_tenant_corpus wipes them cleanly."""
    _stub_pipeline(monkeypatch)
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    f1 = _write_doc(upload_dir, "hello.txt", "Hello corpus management.")
    core_logic.build_or_update_database(
        tenant_id="mgr", uploaded_file_paths=[f1], chunk_sizes=[100],
        vectorizer_params={"model_type": "local"}, use_bm25=True,
    )

    stats = core_logic.get_tenant_corpus_stats("mgr")
    assert stats["ready"] is True
    assert stats["files"] == ["hello.txt"]
    assert stats["bm25_available"] is True

    cleared = core_logic.clear_tenant_corpus("mgr")
    assert cleared["cleared"] is True
    stats_after = core_logic.get_tenant_corpus_stats("mgr")
    assert stats_after["ready"] is False
    assert stats_after["file_count"] == 0
