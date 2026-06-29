"""Tests for core_logic: tenant path isolation and the build/query pipeline.

The embedding and retrieval layers are stubbed so these tests run without the
sentence-transformers / Azure stack, while still exercising the real FAISS
index build and the real per-tenant file IO.
"""

import numpy as np
import pytest

import core_logic


DIM = 8


@pytest.fixture
def tenant_root(tmp_path, monkeypatch):
    monkeypatch.setattr(core_logic, "TENANTS_ROOT", str(tmp_path / "tenant_data"))
    return tmp_path


# --- Tenant path validation ----------------------------------------------

def test_tenant_path_isolation(tenant_root):
    a = core_logic.get_tenant_paths("alpha")
    b = core_logic.get_tenant_paths("beta")
    assert a.tenant_dir != b.tenant_dir
    assert "alpha" in a.index_questions
    assert "beta" in b.index_questions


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
    assert result["faiss_questions_count"] == result["total_questions"]
    paths = core_logic.get_tenant_paths("alpha")
    import os
    assert os.path.exists(paths.index_questions)
    assert os.path.exists(paths.index_documents)
    assert os.path.exists(paths.bm25_model_file)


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
