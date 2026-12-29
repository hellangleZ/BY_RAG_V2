"""Comprehensive tests for unified Graph+RAG features, Ontology system, and high-performance architecture."""

import time
from unittest.mock import patch

import numpy as np
import pytest

from conftest import register_and_login


# --- Ontology unit & API tests --------------------------------------------

def test_ontology_presets_and_tenant_persistence(fresh_db):
    from ontology import (
        list_ontology_presets,
        load_tenant_ontology,
        apply_preset_to_tenant,
        save_tenant_ontology,
        Ontology,
    )

    presets = {p["name"] for p in list_ontology_presets()}
    assert {"general", "enterprise", "literature", "legal_finance"}.issubset(presets)

    # Default is general
    default_ont = load_tenant_ontology("tenant_a")
    assert default_ont.name == "general"

    # Switching tenant_a to literature must not affect tenant_b
    apply_preset_to_tenant("tenant_a", "literature")
    assert load_tenant_ontology("tenant_a").name == "literature"
    assert load_tenant_ontology("tenant_b").name == "general"

    # Custom ontology roundtrip
    custom = Ontology.from_dict({
        "name": "medical",
        "version": "1.1",
        "description": "Medical KG",
        "strict_mode": True,
        "entity_types": [
            {"name": "Drug", "label": "药物", "aliases": ["药品"]},
            {"name": "Disease", "label": "疾病", "aliases": ["病症"]},
        ],
        "relation_types": [
            {
                "name": "TREATS",
                "label": "治疗",
                "aliases": ["主治"],
                "source_types": ["Drug"],
                "target_types": ["Disease"],
            }
        ],
    })
    save_tenant_ontology("tenant_a", custom)
    reloaded = load_tenant_ontology("tenant_a")
    assert reloaded.name == "medical"
    assert reloaded.strict_mode is True


def test_ontology_normalization_aliases_and_domain_range_constraints():
    from ontology import get_preset_ontology

    ont = get_preset_ontology("literature")
    ents, rels, warnings = ont.validate_and_normalize(
        raw_entities=[
            {"name": "田小娥", "type": "人物", "aliases": ["小娥"], "attributes": {"fate": "悲剧"}},
            {"name": "黑娃", "type": "角色", "aliases": ["鹿兆谦"]},
            {"name": "白鹿村", "type": "地点"},
        ],
        raw_relations=[
            # Alias "小娥" must resolve to canonical "田小娥", "情人" -> "SPOUSE_OR_LOVER"
            {"source": "小娥", "target": "黑娃", "relation": "情人", "confidence": 0.95},
            # Domain/Range violation: Place -> SPOUSE_OR_LOVER -> Character
            {"source": "白鹿村", "target": "黑娃", "relation": "SPOUSE_OR_LOVER", "confidence": 0.5},
        ],
    )

    by_name = {e["name"]: e for e in ents}
    assert by_name["田小娥"]["type"] == "Character"
    assert by_name["黑娃"]["type"] == "Character"
    assert by_name["白鹿村"]["type"] == "Place"

    # Non-strict mode keeps both but emits a constraint warning
    assert any(r["source"] == "田小娥" and r["relation"] == "SPOUSE_OR_LOVER" for r in rels)
    assert any("Constraint mismatch" in w for w in warnings)

    # Strict mode drops the domain/range violation cleanly
    ont.strict_mode = True
    _, strict_rels, _ = ont.validate_and_normalize(
        raw_entities=[
            {"name": "田小娥", "type": "人物", "aliases": ["小娥"]},
            {"name": "黑娃", "type": "角色"},
            {"name": "白鹿村", "type": "地点"},
        ],
        raw_relations=[
            {"source": "小娥", "target": "黑娃", "relation": "情人"},
            {"source": "白鹿村", "target": "黑娃", "relation": "SPOUSE_OR_LOVER"},
        ],
    )
    assert len(strict_rels) == 1
    assert strict_rels[0]["source"] == "田小娥"


def test_ontology_api_endpoints(client, auth_headers):
    r_get = client.get("/graph/ontology", headers=auth_headers)
    assert r_get.status_code == 200
    assert r_get.json()["name"] == "general"

    r_presets = client.get("/graph/ontology/presets", headers=auth_headers)
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) >= 4

    r_apply = client.post("/graph/ontology/presets/enterprise", headers=auth_headers)
    assert r_apply.status_code == 200
    assert r_apply.json()["name"] == "enterprise"

    # Invalid ontology (empty entity_types) rejected with 422
    r_bad = client.put("/graph/ontology", json={"name": "bad", "entity_types": [], "relation_types": []}, headers=auth_headers)
    assert r_bad.status_code == 422


# --- DOCX, URL SSRF protection, and section chunking ----------------------

def test_docx_loader_paragraphs_and_tables(tmp_path):
    from docx import Document as DocxDocument
    import data_loader

    docx_path = tmp_path / "spec.docx"
    doc = DocxDocument()
    doc.add_paragraph("第一章 系统架构总览")
    doc.add_paragraph("BY_RAG_V2 支持混合检索与本体知识图谱。")
    tbl = doc.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "模块"
    tbl.cell(0, 1).text = "职责"
    doc.save(str(docx_path))

    loaded = data_loader.load_documents(str(tmp_path), chunk_sizes=[500])
    assert loaded
    joined = "\n".join(d["text"] for d in loaded)
    assert "系统架构总览" in joined
    assert "模块 | 职责" in joined
    assert loaded[0]["source"] == "spec.docx"


@pytest.mark.parametrize("bad_url", [
    "http://127.0.0.1:8000/secret",
    "http://localhost/admin",
    "http://169.254.169.254/latest/meta-data/",
    "ftp://example.com/file.txt",
])
def test_url_fetcher_blocks_ssrf(bad_url):
    import data_loader
    with pytest.raises(ValueError):
        data_loader._validate_public_url(bad_url)


# --- Entity Deduplication, Audit & Legacy Migration -----------------------

def test_entity_similarity_and_dedup_scan():
    from graph_builder import compute_entity_similarity, GraphQuerier

    # Alias overlap detects "小娥" == "田小娥" with high confidence
    score_alias, kind_alias = compute_entity_similarity("田小娥", "小娥", aliases1=["小娥"])
    assert kind_alias == "alias"
    assert score_alias >= 0.95

    # Unrelated people who share generic role aliases ("老汉"/"阿公"/"俺爸") MUST NOT collide!
    score_generic, kind_generic = compute_entity_similarity(
        "白嘉轩", "朱先生", aliases1=["阿公", "老汉", "嘉轩"], aliases2=["阿公", "姐夫", "先生"]
    )
    assert kind_generic != "alias"
    assert score_generic < 0.5

    # Conservative scoring avoids false positive on "国民" vs "国民革命"
    score_fp, _ = compute_entity_similarity("国民", "国民革命")
    assert score_fp < 0.78

    # Exact normalized match
    score_exact, kind_exact = compute_entity_similarity("OpenAI Inc.", "openai inc")
    assert kind_exact == "exact"
    assert score_exact == 1.0

    # End-to-end scan_duplicate_entities with fake Neo4j driver
    fake_rows = [
        {"name": "田小娥", "type": "Character", "description": "女性角色", "aliases": ["小娥"], "rel_count": 12},
        {"name": "小娥", "type": "Character", "description": "", "aliases": [], "rel_count": 2},
        {"name": "白嘉轩", "type": "Character", "description": "族长", "aliases": [], "rel_count": 20},
    ]

    class FakeSession:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, cypher, **params):
            return iter(fake_rows)

    class FakeDriver:
        def session(self): return FakeSession()
        def close(self): pass

    q = GraphQuerier(tenant_id="t1")
    q._driver = FakeDriver()
    candidates = q.scan_duplicate_entities(tenant_id="t1", min_similarity=0.78)
    assert len(candidates) == 1
    assert candidates[0]["entity1"]["name"] == "田小娥"
    assert candidates[0]["entity2"]["name"] == "小娥"
    assert candidates[0]["match_type"] == "alias"


def test_ontology_audit_detects_unmodeled_and_violations():
    from graph_builder import GraphQuerier
    from ontology import get_preset_ontology

    ent_rows = [
        {"type": "Character", "cnt": 2},
        {"type": "AlienType", "cnt": 1},
    ]
    rel_rows = [
        {"source": "田小娥", "source_type": "Character", "relation": "SPOUSE_OR_LOVER", "target": "黑娃", "target_type": "Character"},
        {"source": "白鹿村", "source_type": "Place", "relation": "SPOUSE_OR_LOVER", "target": "黑娃", "target_type": "Character"},
        {"source": "田小娥", "source_type": "Character", "relation": "WEIRD_REL", "target": "黑娃", "target_type": "Character"},
    ]

    class FakeSession:
        def __init__(self): self.call = 0
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def run(self, cypher, **params):
            self.call += 1
            return iter(ent_rows if self.call == 1 else rel_rows)

    class FakeDriver:
        def session(self): return FakeSession()
        def close(self): pass

    q = GraphQuerier(tenant_id="t1")
    q._driver = FakeDriver()
    report = q.audit_ontology("t1", ontology=get_preset_ontology("literature"))
    assert report["unmodeled_entity_types"] == {"AlienType": 1}
    assert report["unmodeled_relation_types"] == {"WEIRD_REL": 1}
    assert len(report["constraint_violations"]) == 1
    assert report["compliance_score"] == 50.0


# --- Performance: Tiered Cache, Qdrant, Streaming SSE, Async Jobs & Cluster -

def test_tiered_cache_version_invalidation_and_qdrant_status(monkeypatch, qdrant_stub):
    from runtime_cache import TieredCache
    from vector_store import get_vector_store_info

    cache = TieredCache()
    v0 = cache.get_corpus_version("t1")
    k0 = cache.make_query_key("t1", v0, "hello", True, False, 5)
    cache.set_query_result(k0, {"answer": "cached"}, ttl_seconds=60)
    assert cache.get_query_result(k0)["answer"] == "cached"

    # Bumping corpus version generates a new key -> instant invalidation across nodes
    v1 = cache.bump_corpus_version("t1")
    assert v1 == v0 + 1
    k1 = cache.make_query_key("t1", v1, "hello", True, False, 5)
    assert cache.get_query_result(k1) is None

    assert get_vector_store_info()["backend"] == "qdrant"
    assert get_vector_store_info()["reachable"] is True
    qdrant_stub.fail = "/collections"
    assert get_vector_store_info()["reachable"] is False


def test_streaming_sse_endpoint(client, auth_headers):
    def fake_stream(**kwargs):
        yield {"event": "meta", "data": {"source_documents": [{"id": "d1", "text": "ctx"}], "related_questions": []}}
        yield {"event": "delta", "data": {"content": "Hello "}}
        yield {"event": "delta", "data": {"content": "World"}}
        yield {"event": "done", "data": {"answer": "Hello World"}}

    with patch("api.stream_query_documents", side_effect=fake_stream):
        resp = client.post("/api/query/stream", json={"question": "say hi"}, headers=auth_headers)

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    body = resp.text
    assert "event: meta" in body
    assert "event: delta" in body
    assert "Hello World" in body
    assert "event: done" in body


def test_async_build_job_and_cluster_status(client, auth_headers, qdrant_stub):
    with patch(
        "core_logic.handle_document_processing_pipeline",
        return_value={"status": "Vector database built/updated successfully.", "total_documents": 2, "new_files_processed_count": 1},
    ):
        submit = client.post(
            "/api/jobs/build",
            headers=auth_headers,
            files={"files": ("async_doc.txt", b"Async cluster test document.", "text/plain")},
            data={"chunk_sizes": "500", "use_bm25": "true", "also_build_graph": "false"},
        )
    assert submit.status_code == 202, submit.text
    job_id = submit.json()["job_id"]

    # Poll until local worker completes (should finish within <1s)
    final = None
    for _ in range(30):
        r = client.get(f"/api/jobs/{job_id}", headers=auth_headers)
        assert r.status_code == 200
        final = r.json()
        if final["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert final is not None
    assert final["status"] == "completed"
    assert final["progress"] == 100

    # Different tenant cannot see this job
    h2, _ = register_and_login(client, "other_user", "Secret123")
    assert client.get(f"/api/jobs/{job_id}", headers=h2).status_code == 404

    # Cluster status endpoint reports node & architecture info
    cs = client.get("/api/cluster/status", headers=auth_headers)
    assert cs.status_code == 200
    cs_json = cs.json()
    assert cs_json["node_id"]
    assert cs_json["job_queue_backend"] in ("local", "redis")
    assert "query_cache" in cs_json["cache"]
    assert "models" in cs_json


# --- Remote AI Stack: OpenAI Responses API, Jina Rerank, Nemotron Decision -

def test_openai_responses_api_parsing_and_streaming(monkeypatch):
    import azure_client

    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    # Verify non-stream payload builder & message extraction (skips reasoning item)
    payload = azure_client._messages_to_responses_payload(
        messages=[
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Hello"},
        ],
        model="test-deployment",
        max_tokens=300,
        temperature=0.3,
        response_format={"type": "json_object"},
        stream=False,
    )
    assert payload["max_output_tokens"] >= 1024
    assert "Be concise." in payload["instructions"]
    assert "JSON" in payload["instructions"]

    extracted = azure_client._extract_responses_text({
        "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "thinking..."}]},
            {"type": "message", "content": [{"type": "output_text", "text": "Final grounded answer."}]},
        ]
    })
    assert extracted == "Final grounded answer."


def test_jina_reranker_and_nemotron_decision(monkeypatch):
    import reranker
    import decision_client

    class FakeResp:
        def __init__(self, body):
            self._body = body
        def raise_for_status(self): pass
        def json(self): return self._body

    class FakeRerankClient:
        def post(self, path, json):
            assert path == "/rerank"
            return FakeResp({
                "results": [
                    {"index": 1, "relevance_score": 0.96},
                    {"index": 0, "relevance_score": 0.12},
                ]
            })

    monkeypatch.setenv("RERANK_BASE_URL", "http://fake-rerank/v1")
    monkeypatch.setattr(reranker, "_get_rerank_client", lambda u, k: FakeRerankClient())
    docs = [{"doc_id": "d0", "text": "irrelevant"}, {"doc_id": "d1", "text": "exact match"}]
    out = reranker.rerank_documents("exact query", docs, top_n=1)
    assert len(out) == 1
    assert out[0]["doc_id"] == "d1"
    assert out[0]["rerank_score"] == 0.96

    # Nemotron Decision routing & groundedness
    monkeypatch.setenv("DECISION_API_URL", "http://fake-decision/decide")
    monkeypatch.setattr(
        decision_client,
        "_post_decide",
        lambda state, questions: {
            "ms": 62.5,
            "answers": {
                "need_graph": {"choice": "yes", "confidence": 0.91},
                "need_bm25": {"choice": "yes", "confidence": 0.88},
                "need_rerank": {"choice": "yes", "confidence": 0.95},
                "groundedness": {"choice": "grounded", "confidence": 0.94},
            },
        },
    )
    route = decision_client.route_query("白嘉轩和鹿子霖的关系？", True, True, True)
    assert route["use_graph"] is True
    assert route["use_bm25"] is True
    assert route["use_rerank"] is True

    g = decision_client.check_groundedness("q", "evidence", "answer")
    assert g["verdict"] == "grounded"
    assert g["confidence"] == 0.94


def test_contextual_section_chunking_and_qdrant_plugin(monkeypatch):
    import data_loader
    import vector_store

    book = "第一章\n\n白嘉轩娶了七房女人。\n\n第二章\n\n鹿子霖与白嘉轩争地。"
    chunks = data_loader.chunk_text(book, chunk_size=100, source_name="bailuyuan.txt")
    assert len(chunks) == 2
    assert chunks[0].startswith("[bailuyuan.txt | 第一章]")
    assert chunks[1].startswith("[bailuyuan.txt | 第二章]")

    # Verify QdrantVectorStore multi-tenant upsert & query payload shape
    calls = []

    class FakeResp:
        def __init__(self, status_code=200, body=None):
            self.status_code = status_code
            self._body = body or {}
        def raise_for_status(self): pass
        def json(self): return self._body

    class FakeHttp:
        def get(self, path, **kw):
            calls.append(("GET", path))
            return FakeResp(404)
        def put(self, path, json=None, **kw):
            calls.append(("PUT", path, json))
            return FakeResp(200, {"result": True})
        def post(self, path, json=None, **kw):
            calls.append(("POST", path, json))
            return FakeResp(200, {"result": {"points": [
                {"score": 0.91, "payload": {"doc_id": "d1", "text": "hello", "source": "s.txt"}}
            ]}})
        def close(self): pass

    qs = vector_store.QdrantVectorStore(url="http://fake-qdrant:6333", api_key="k")
    qs._client = FakeHttp()
    cnt = qs.upsert_documents("t_alpha", [{"id": "d1", "text": "hello", "source": "s.txt"}], np.ones((1, 4), dtype="float32"))
    assert cnt == 1
    hits = qs.search_documents("t_alpha", np.ones((1, 4), dtype="float32"), limit=3)
    assert hits[0]["doc_id"] == "d1"
    assert abs(hits[0]["distance"] - 0.09) < 1e-5
    # Ensure tenant_id filter is always enforced
    post_call = [c for c in calls if c[0] == "POST"][0]
    assert post_call[2]["filter"]["must"][0] == {"key": "tenant_id", "match": {"value": "t_alpha"}}


def test_batch_llm_proposes_merges_and_alias_cleanup_without_writing(monkeypatch):
    """Both merging and alias cleanup require an explicit selection."""
    import json
    import azure_client
    from graph_builder import GraphQuerier

    monkeypatch.setattr(azure_client, "is_configured", lambda: True)

    def fake_chat(messages, **kwargs):
        return json.dumps([
            {"id": 1, "are_duplicates": True, "confidence": 0.94, "suggested_name": "朱先生", "reasoning": "OCR错别字"},
            {"id": 2, "are_duplicates": False, "confidence": 0.97, "suggested_name": "", "reasoning": "村庄与小镇不是同一地点"},
        ], ensure_ascii=False)

    monkeypatch.setattr(azure_client, "chat_completion", fake_chat)

    gq = GraphQuerier.__new__(GraphQuerier)
    candidates = [
        {
            "entity1": {"name": "朱先生", "type": "Character", "rel_count": 114, "description": "举人"},
            "entity2": {"name": "朱失生", "type": "Character", "rel_count": 8, "description": "被称为朱先生"},
            "similarity_score": 0.98,
            "match_type": "alias",
        },
        {
            "entity1": {"name": "白鹿村", "type": "Place", "rel_count": 150, "description": "村庄", "aliases": ["白鹿镇"]},
            "entity2": {"name": "白鹿镇", "type": "Place", "rel_count": 8, "description": "位于白鹿村西边的小镇"},
            "similarity_score": 0.98,
            "match_type": "alias",
        },
    ]
    merged_calls = []
    dismissed_calls = []

    monkeypatch.setattr(gq, "scan_duplicate_entities", lambda **kw: candidates)
    monkeypatch.setattr(
        gq,
        "merge_entities",
        lambda surviving_name, merged_name, tenant_id, merge_description=True, **kwargs: (
            merged_calls.append((surviving_name, merged_name)) or {"success": True, "relationships_migrated": 8}
        ),
    )
    monkeypatch.setattr(
        gq,
        "dismiss_false_alias",
        lambda tenant_id, n1, n2: dismissed_calls.append((n1, n2)) or {"success": True},
    )

    res = gq.auto_resolve_duplicates("tenant_test", min_similarity=0.78, min_confidence=0.85)
    assert res["preview"] and res["merged_count"] == res["cleaned_aliases_count"] == 0
    assert not merged_calls and not dismissed_calls
    assert [(a["action"], a["keep"], a["drop"]) for a in res["proposals"]] == [
        ("merge", "朱先生", "朱失生"), ("dismiss", "白鹿村", "白鹿镇")
    ]


def test_decision_client_requires_clear_margin(monkeypatch):
    """Low-margin Nemotron predictions (coin flips) must not return are_duplicates=True."""
    import decision_client

    monkeypatch.setattr(decision_client, "is_decision_configured", lambda: True)
    monkeypatch.setattr(
        decision_client,
        "_post_decide",
        lambda **kw: {"answers": {"same_entity": {"choice": "yes", "confidence": 0.27}}, "ms": 40},
    )
    v = decision_client.decide_entity_duplicate(
        {"name": "白鹿村", "type": "Place", "description": "村庄"},
        {"name": "白鹿镇", "type": "Place", "description": "小镇"},
    )
    assert v is not None
    assert v["are_duplicates"] is False