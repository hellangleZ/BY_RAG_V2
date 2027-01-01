"""Domain scenarios #10–#14: ontology, graph lifecycle, dedup/migration/deletes, async jobs."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict
from urllib.parse import quote

from mock_upstreams import default_extract
from parity_common import (
    DEFAULT_PASSWORD, ScenarioRunner, assert_no_secrets_in_text, build_docx_bytes,
    register_and_login,
)


def run_domain_scenarios(
    runner: ScenarioRunner,
    client: Any,
    mock: Any,
    tmp_dir: Any,
    server: Any,
    bin_path: Any,
    worker_bin_path: Any,
    redis_url: Any,
) -> None:
    st = mock.upstream_state
    shared = runner.shared

    def scenario_10_ontology_endpoints() -> None:
        _, tok_a = register_and_login(client, "ont_a", DEFAULT_PASSWORD)
        _, tok_b = register_and_login(client, "ont_b", DEFAULT_PASSWORD)

        default_ont = client.get("/graph/ontology", token=tok_a)
        assert default_ont.status == 200 and default_ont.json()["name"] == "general"
        assert len(default_ont.json()["entity_types"]) == 7, "general preset has 7 entity types"
        assert len(default_ont.json()["relation_types"]) == 10, "general preset has 10 relation types"

        presets = client.get("/graph/ontology/presets", token=tok_a)
        assert presets.status == 200
        pnames = {p["name"] for p in presets.json()["presets"]}
        assert {"general", "enterprise", "literature", "legal_finance"}.issubset(pnames), f"presets missing required names: {pnames}"

        ap1 = client.post("/graph/ontology/presets/enterprise", {}, token=tok_a)
        assert ap1.status == 200 and ap1.json()["name"] == "enterprise"
        ap2 = client.post("/graph/ontology/presets/literature", {}, token=tok_a)
        assert ap2.status == 200 and ap2.json()["name"] == "literature"
        assert client.get("/graph/ontology", token=tok_a).json()["name"] == "literature"
        assert client.get("/graph/ontology", token=tok_b).json()["name"] == "general", "tenant ontology isolation"

        # Bad PUTs → 422
        assert client.put("/graph/ontology", {"name": "bad", "entity_types": [], "relation_types": []}, token=tok_a).status == 422
        assert client.put("/graph/ontology", {"name": "bad", "entity_types": [{"name": "A"}], "relation_types": []}, token=tok_a).status == 422

        # Unknown preset → 400
        assert client.post("/graph/ontology/presets/not_real_preset", {}, token=tok_a).status == 400

        # Suggest ontology
        s_short = client.post("/graph/ontology/suggest", {"sample_text": "太短"}, token=tok_a)
        assert s_short.status == 422, f"suggest <20 chars must be 422, got {s_short.status}"
        s_ok = client.post("/graph/ontology/suggest", {
            "sample_text": "阿司匹林是一种解热镇痛药，用于治疗感冒发热和缓解轻中度疼痛。医生常根据病情开具处方。",
            "domain_hint": "医药",
        }, token=tok_a)
        assert s_ok.status == 200 and s_ok.json().get("name") == "medical_kb", f"suggest failed: {s_ok.status} {s_ok.text()}"

        # Custom ontology persists and appears in next /graph/build prompt
        custom = {
            "name": "literature",
            "version": "2.0",
            "strict_mode": True,
            "entity_types": [
                {"name": "Character", "label": "人物", "aliases": ["人物", "角色"]},
                {"name": "Place", "label": "地点", "aliases": ["地点"]},
            ],
            "relation_types": [
                {"name": "SPOUSE_OR_LOVER", "label": "配偶/情感", "aliases": ["情人"], "source_types": ["Character"], "target_types": ["Character"]},
            ],
        }
        # First do non-strict literature test (preset literature already active):
        with st.lock:
            old_extract = st.llm_extract
            st.llm_extract = json.dumps({
                "entities": [
                    {"name": "田小娥", "type": "人物", "aliases": ["小娥"]},
                    {"name": "黑娃", "type": "角色"},
                    {"name": "白鹿村", "type": "地点"},
                ],
                "relations": [
                    {"source": "小娥", "target": "黑娃", "relation": "情人", "confidence": 0.95},
                    {"source": "白鹿村", "target": "黑娃", "relation": "SPOUSE_OR_LOVER", "confidence": 0.5},
                ],
            }, ensure_ascii=False)
            st.llm_prompts.clear()
        b_norm = client.post("/graph/build", {"text": "田小娥与黑娃在白鹿村。", "source": "norm.txt", "chunk_size": 4000}, token=tok_a)
        assert b_norm.status == 200, f"ontology-normalized build failed: {b_norm.status} {b_norm.text()}"
        bnj = b_norm.json()
        assert bnj["ontology_name"] == "literature", f"{bnj}"
        assert any("Constraint mismatch" in w for w in bnj["ontology_warnings"]), f"non-strict mode must emit Constraint mismatch warning: {bnj}"
        # Type normalization via /graph/search: 田小娥 type Character
        s_xe = client.get(f"/graph/search?keyword={quote('田小娥')}", token=tok_a).json()
        assert any(e["name"] == "田小娥" and e["type"] == "Character" for e in s_xe.get("entities", [])), f"人物 must normalize to Character: {s_xe}"

        # Strict mode drops domain/range violation
        put_c = client.put("/graph/ontology", custom, token=tok_a)
        assert put_c.status == 200, f"custom PUT failed: {put_c.status} {put_c.text()}"
        with st.lock:
            st.llm_prompts.clear()
        b_strict = client.post("/graph/build", {"text": "田小娥与黑娃在白鹿村。", "source": "strict.txt", "chunk_size": 4000}, token=tok_a)
        assert b_strict.status == 200
        bsj = b_strict.json()
        assert bsj["unique_relations"] == 1, f"strict mode must keep only 1 valid relation (drop Place->SPOUSE_OR_LOVER): {bsj}"
        with st.lock:
            assert any("Ontology: literature" in p and "SPOUSE_OR_LOVER" in p for p in st.llm_prompts), f"ontology prompt sent to LLM must contain ontology schema: {st.llm_prompts}"
        with st.lock:
            st.llm_extract = old_extract

        # Audit endpoint on tenant with some graph data (already built above for tenant ont_a)
        audit = client.get("/graph/ontology/audit", token=tok_a)
        assert audit.status == 200, f"audit failed: {audit.status} {audit.text()}"
        aj = audit.json()
        for key in ("ontology_name", "compliance_score", "total_entities", "compliant_entities", "total_relations", "compliant_relations", "unmodeled_entity_types", "unmodeled_relation_types", "constraint_violations"):
            assert key in aj, f"audit report missing '{key}': {aj}"

    runner.run("Ontology: presets, persistence, normalization, strict mode, custom prompt, suggest & audit", scenario_10_ontology_endpoints)

    def scenario_11_graph_lifecycle() -> None:
        (u_a, tok_a), (u_b, tok_b) = register_and_login(client, "graph_a", DEFAULT_PASSWORD), register_and_login(client, "graph_b", DEFAULT_PASSWORD)
        tid_a = u_a["tenant_id"]
        tid_b = u_b["tenant_id"]
        shared["ga_tok"], shared["gb_tok"] = tok_a, tok_b

        gb = client.post("/graph/build", {"text": "白嘉轩是白鹿村的族长，白孝文是他的儿子。", "source": "bailuyuan.txt", "chunk_size": 4000}, token=tok_a)
        assert gb.status == 200, f"/graph/build failed: {gb.status} {gb.text()}"
        gj = gb.json()
        expected_keys = {
            "status", "total_entities", "total_relations", "unique_entities", "unique_relations",
            "chunks_processed", "duration_seconds", "ontology_name", "ontology_version", "ontology_warnings", "errors",
        }
        assert expected_keys.issubset(gj.keys()), f"GraphBuildResponse missing keys: {expected_keys - set(gj.keys())} in {gj}"
        assert gj["status"] == "success" and gj["unique_entities"] >= 3 and gj["unique_relations"] >= 2, f"{gj}"

        # Source tag `<tenant_id>:...` in graph data
        gd = client.get("/graph/data?limit=120", token=tok_a)
        assert gd.status == 200, f"/graph/data failed: {gd.text()}"
        gdj = gd.json()
        for k in ("entities", "relations", "node_count", "edge_count", "color_map"):
            assert k in gdj, f"/graph/data missing {k}: {gdj}"
        assert gdj["node_count"] == len(gdj["entities"]) and gdj["edge_count"] == len(gdj["relations"])
        assert isinstance(gdj["color_map"], dict) and len(gdj["color_map"]) >= 1
        assert any(str(e.get("source", "")).startswith(f"{tid_a}:") for e in gdj["entities"]), f"source tag must start with <tenant_id>: got {[e.get('source') for e in gdj['entities']]}"

        # build-file with .txt and .docx
        bf_txt = client.multipart("POST", "/graph/build-file", tok_a, {}, [("file", "plain.txt", "白嘉轩在白鹿村生活。".encode("utf-8"), "text/plain")])
        assert bf_txt.status == 200 and bf_txt.json().get("unique_entities", 0) >= 1, f"build-file txt: {bf_txt.status} {bf_txt.text()}"
        docx_b = build_docx_bytes(["白孝文的故事。"], [("人物", "白嘉轩")])
        bf_docx = client.multipart("POST", "/graph/build-file", tok_a, {}, [("file", "story.docx", docx_b, "application/octet-stream")])
        assert bf_docx.status == 200 and bf_docx.json().get("chunks_processed", 0) >= 1, f"build-file docx: {bf_docx.status} {bf_docx.text()}"

        # Search by keyword AND by q alias
        for qparam in ("keyword", "q"):
            sr = client.get(f"/graph/search?{qparam}={quote('白嘉轩')}", token=tok_a)
            if qparam == "keyword":
                assert sr.status == 200, f"/graph/search?keyword=... failed: {sr.status} {sr.text()}"
                names = [e["name"] for e in sr.json().get("entities", [])]
                assert "白嘉轩" in names, f"search 白嘉轩 must find entity: {sr.text()}"
            else:
                # `q` is supported by web console / Rust compat; accept either found or 400/422 ONLY if keyword-only enforced.
                # Original Python only declares `keyword`, so `?q=` on pure Python FastAPI → 422 (missing keyword).
                # Web console uses keyword. Check non-500 and non-404:
                assert sr.status in (200, 422, 400), f"/graph/search?q= returned unexpected {sr.status}: {sr.text()}"

        # Relations, neighbors, path
        rel = client.get(f"/graph/entity/{quote('白嘉轩')}/relations", token=tok_a)
        assert rel.status == 200 and isinstance(rel.json().get("relations"), list) and rel.json()["relations"], f"relations: {rel.text()}"

        nb = client.get(f"/graph/entity/{quote('白嘉轩')}/neighbors?depth=2", token=tok_a)
        assert nb.status == 200 and nb.json().get("entities") and nb.json().get("relations"), f"neighbors depth=2: {nb.text()}"

        # Path from 白孝文 to 白嘉轩 (relation endpoints 白嘉轩 -[:父子]-> 白孝文)
        sp = client.get(f"/graph/path?from_entity={quote('白嘉轩')}&to_entity={quote('白孝文')}&max_depth=3", token=tok_a)
        assert sp.status == 200 and sp.json().get("found") is True, f"path 白嘉轩->白孝文: {sp.status} {sp.text()}"
        assert isinstance(sp.json()["path"].get("nodes"), list) and len(sp.json()["path"]["nodes"]) >= 2

        # Validation bounds
        assert client.get("/graph/path?from_entity=A&to_entity=B&max_depth=99", token=tok_a).status == 422
        assert client.get("/graph/entity/A/neighbors?depth=0", token=tok_a).status == 422
        assert client.get("/graph/search", token=tok_a).status == 422
        assert client.get("/graph/data?limit=0", token=tok_a).status == 422
        assert client.get("/graph/data?limit=501", token=tok_a).status == 422

        # Stats
        gs = client.get("/graph/stats", token=tok_a)
        assert gs.status == 200 and gs.json()["neo4j_available"] is True and gs.json()["total_entities"] >= 3

        # Documents list with entity_count
        docs = client.get("/graph/documents", token=tok_a)
        assert docs.status == 200 and docs.json().get("neo4j_available") is True
        srcs = docs.json().get("sources") or []
        assert srcs and all("source" in s and "entity_count" in s for s in srcs), f"sources list: {srcs}"

        # Tenant B's graph is empty (isolation)
        gs_b = client.get("/graph/stats", token=tok_b).json()
        assert gs_b["total_entities"] == 0, f"tenant B must not see tenant A graph: {gs_b}"

        # Error sanitization when Neo4j returns error containing secret host
        with st.lock:
            st.neo4j_fail_message = "bolt://secret-host:7687 auth fail"
        # Fresh server or client without cached success: use a separate tenant (each request runs fresh Cypher).
        try:
            err_r = client.get("/graph/stats", token=tok_b)
            # Rust Neo4jClient caches is_reachable after success and query_for_tenant returns Err → handler returns 500
            assert err_r.status == 500, f"Neo4j failure on /graph/stats must return 500 (when reachable), got {err_r.status} {err_r.text()}"
            assert "secret-host" not in err_r.detail() and "Reference:" in err_r.detail(), f"graph error leak or missing Reference: {err_r.detail()}"
        finally:
            with st.lock:
                st.neo4j_fail_message = None

    runner.run("Graph full lifecycle: build, build-file, search, neighbors, path, stats, data, documents, error sanitization", scenario_11_graph_lifecycle)

    def scenario_12_dedup_migrate_and_deletes() -> None:
        _, tok_a = register_and_login(client, "dedup_user", DEFAULT_PASSWORD)
        _, tok_b = register_and_login(client, "dedup_other", DEFAULT_PASSWORD)

        # Seed duplicate candidates through /graph/build with scripted extraction:
        # 田小娥 with alias 小娥, and standalone 小娥.
        with st.lock:
            st.llm_extract = json.dumps({
                "entities": [
                    {"name": "田小娥", "type": "人物", "description": "女性角色", "aliases": ["小娥"]},
                    {"name": "白嘉轩", "type": "人物", "description": "族长", "aliases": []},
                ],
                "relations": [
                    {"source": "白嘉轩", "target": "田小娥", "relation": "相关", "confidence": 0.9},
                ],
            }, ensure_ascii=False)
        b1 = client.post("/graph/build", {"text": "田小娥与白嘉轩。", "source": "d1.txt", "chunk_size": 4000}, token=tok_a)
        assert b1.status == 200, f"dedup seed 1 failed: {b1.text()}"
        with st.lock:
            st.llm_extract = json.dumps({
                "entities": [{"name": "小娥", "type": "人物", "description": "", "aliases": []}],
                "relations": [],
            }, ensure_ascii=False)
        b2 = client.post("/graph/build", {"text": "小娥单独出现。", "source": "d2.txt", "chunk_size": 4000}, token=tok_a)
        assert b2.status == 200, f"dedup seed 2 failed: {b2.text()}"
        with st.lock:
            st.llm_extract = json.dumps(default_extract(), ensure_ascii=False)

        # Candidates at default min_similarity=0.78 → finds 田小娥 / 小娥 alias pair
        cand = client.get("/graph/dedup/candidates?min_similarity=0.78", token=tok_a)
        assert cand.status == 200 and cand.json().get("neo4j_available") is True, f"candidates: {cand.status} {cand.text()}"
        cands = cand.json().get("candidates") or []
        pair = [c for c in cands if {c["entity1"]["name"], c["entity2"]["name"]} == {"田小娥", "小娥"}]
        assert pair and pair[0]["match_type"] == "alias", f"田小娥/小娥 alias candidate expected: {cands}"

        # Confirm via Decision `same_entity`
        with st.lock:
            st.decide_scenario["same_entity"] = "yes"
            dec_before = len(st.decide_calls)
        conf = client.post("/graph/dedup/confirm", {
            "entity1": pair[0]["entity1"], "entity2": pair[0]["entity2"],
        }, token=tok_a)
        assert conf.status == 200, f"dedup confirm failed: {conf.status} {conf.text()}"
        cj = conf.json()
        assert "are_duplicates" in cj and "suggested_name" in cj and cj["are_duplicates"] is True, f"{cj}"
        with st.lock:
            assert len(st.decide_calls) > dec_before, "dedup confirm must consult Decision service when configured"

        # Merge self → 422, nonexistent → 404
        self_m = client.post("/graph/dedup/merge", {"surviving_name": "田小娥", "merged_name": "田小娥"}, token=tok_a)
        assert self_m.status == 422, f"self merge must be 422, got {self_m.status} {self_m.text()}"
        nf_m = client.post("/graph/dedup/merge", {"surviving_name": "田小娥", "merged_name": "不存在的实体XYZ"}, token=tok_a)
        assert nf_m.status == 404, f"merge nonexistent must be 404, got {nf_m.status} {nf_m.text()}"

        # Real merge → subsequent stats reflect deletion and surviving node
        before_stats = client.get("/graph/stats", token=tok_a).json()
        m = client.post("/graph/dedup/merge", {"surviving_name": "田小娥", "merged_name": "小娥", "merge_description": True}, token=tok_a)
        assert m.status == 200 and m.json().get("success") is True, f"merge failed: {m.status} {m.text()}"
        after_stats = client.get("/graph/stats", token=tok_a).json()
        assert after_stats["total_entities"] == before_stats["total_entities"] - 1, f"stats after merge: before={before_stats} after={after_stats}"

        # Legacy migration from Graphiti: seed legacy nodes with group_id (tenant_id None) into mock Neo4j directly
        with st.lock:
            st.neo_nodes[("", "张三")] = {
                "tenant": "", "name": "张三", "type": "Person", "description": "旧节点甲", "aliases": [],
                "attributes_json": "", "source": "", "sources": [], "ontology": "",
                "group_id": "legacy_grp_1", "labels": ["Entity", "Person"], "summary": "旧节点甲",
            }
            st.neo_nodes[("", "李四")] = {
                "tenant": "", "name": "李四", "type": "Person", "description": "旧节点乙", "aliases": [],
                "attributes_json": "", "source": "", "sources": [], "ontology": "",
                "group_id": "legacy_grp_1", "labels": ["Entity", "Person"], "summary": "旧节点乙",
            }
            st.neo_edges.append({
                "tenant": "", "src": "张三", "dst": "李四", "type": "RELATED_TO", "label": "RELATES_TO",
                "description": "朋友", "confidence": 0.8, "source": "", "fact": "张三认识李四", "group_id": "legacy_grp_1",
            })
        mig = client.post("/graph/migrate-legacy", {"from_group_id": "legacy_grp_1"}, token=tok_b)
        assert mig.status == 200, f"migrate-legacy failed: {mig.status} {mig.text()}"
        mj = mig.json()
        assert mj.get("migrated_entities", 0) >= 2, f"migrated_entities >= 2: {mj}"
        # Tenant A must not see 张三 from tenant B's migration
        sa = client.get(f"/graph/search?keyword={quote('张三')}", token=tok_a).json()
        assert not any(e.get("name") == "张三" for e in sa.get("entities", [])), f"cross-tenant graph leak after migration: {sa}"

        # DELETE /graph/documents/{source}: remove source d2.txt's standalone contribution (already merged; delete nonexistent-safe returns counts)
        del_src = client.delete(f"/graph/documents/{quote('d1.txt', safe='')}", token=tok_a)
        assert del_src.status == 200 and "deleted_relations" in del_src.json() and "deleted_entities" in del_src.json(), f"delete source response: {del_src.status} {del_src.text()}"

        # DELETE /graph clears only caller's graph
        b_count_before = client.get("/graph/stats", token=tok_b).json()["total_entities"]
        cl_a = client.delete("/graph", token=tok_a)
        assert cl_a.status == 200 and "deleted_entities" in cl_a.json(), f"DELETE /graph: {cl_a.text()}"
        assert client.get("/graph/stats", token=tok_a).json()["total_entities"] == 0
        assert client.get("/graph/stats", token=tok_b).json()["total_entities"] == b_count_before, "DELETE /graph must not affect other tenants"

    runner.run("Dedup candidates/confirm/merge (422 self, 404 nonexistent), legacy migration, source & tenant deletes", scenario_12_dedup_migrate_and_deletes)

    def scenario_13_async_jobs_local_and_cluster_status() -> None:
        _, tok = register_and_login(client, "jobs_user", DEFAULT_PASSWORD)
        _, tok_other = register_and_login(client, "jobs_other", DEFAULT_PASSWORD)

        sub = client.multipart("POST", "/api/jobs/build", tok, {
            "chunk_sizes": "500", "use_bm25": "true", "also_build_graph": "false",
        }, [("files", "async_doc.txt", b"Async cluster test document.", "text/plain")])
        assert sub.status == 202, f"POST /api/jobs/build must return 202, got {sub.status} {sub.text()}"
        sj = sub.json()
        for k in ("job_id", "job_type", "tenant_id", "status", "progress", "message", "worker_id", "created_at", "updated_at", "duration_seconds", "result", "error"):
            assert k in sj, f"job record missing key '{k}': {sj}"
        jid = sj["job_id"]
        assert re.fullmatch(r"[0-9a-f]{16}", jid), f"job_id must be 16 hex chars, got {jid}"

        final = None
        deadline = time.time() + 30
        while time.time() < deadline:
            r = client.get(f"/api/jobs/{jid}", token=tok)
            assert r.status == 200, f"poll job failed: {r.status} {r.text()}"
            final = r.json()
            if final.get("status") in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert final is not None and final["status"] == "completed", f"job must complete within 30s: {final}"
        assert final["progress"] == 100, f"completed job progress must be 100: {final}"
        assert isinstance(final.get("result"), dict) and final["result"].get("corpus"), f"result.corpus non-empty expected: {final}"
        assert final.get("duration_seconds") is not None and final.get("worker_id"), f"duration_seconds/worker_id expected: {final}"

        # Cross-tenant 404
        assert client.get(f"/api/jobs/{jid}", token=tok_other).status == 404, "cross-tenant job read must return 404"

        # List jobs only own
        mine = client.get("/api/jobs", token=tok).json().get("jobs") or []
        assert any(j["job_id"] == jid for j in mine), f"own jobs list must include {jid}: {mine}"
        others = client.get("/api/jobs", token=tok_other).json().get("jobs") or []
        assert all(j["job_id"] != jid for j in others), "other tenant's job list must not contain my job"

        # Jobs graph-build (also_build_graph=true variant on corpus too)
        sub2 = client.multipart("POST", "/api/jobs/build", tok, {
            "chunk_sizes": "500", "use_bm25": "true", "also_build_graph": "true",
        }, [("files", "async_doc2.txt", b"Async document with graph build enabled.", "text/plain")])
        assert sub2.status == 202, f"jobs/build also_build_graph=true: {sub2.status} {sub2.text()}"
        jid2 = sub2.json()["job_id"]
        deadline = time.time() + 30
        f2 = {}
        while time.time() < deadline:
            f2 = client.get(f"/api/jobs/{jid2}", token=tok).json()
            if f2.get("status") in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert f2.get("status") == "completed", f"also_build_graph=true job must complete: {f2}"

        gsub = client.post("/api/jobs/graph-build", {"text": "白嘉轩是白鹿村的族长。", "source": "async_g.txt", "chunk_size": 4000}, token=tok)
        assert gsub.status == 202, f"/api/jobs/graph-build must return 202: {gsub.status} {gsub.text()}"
        gid = gsub.json()["job_id"]
        deadline = time.time() + 30
        gf = {}
        while time.time() < deadline:
            gf = client.get(f"/api/jobs/{gid}", token=tok).json()
            if gf.get("status") in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert gf.get("status") == "completed", f"graph job must complete: {gf}"
        assert gf.get("result", {}).get("status") in ("success", "partial_success"), f"graph job result status: {gf}"

        # Cluster status keys (Python api.py lines 875-902)
        cs = client.get("/api/cluster/status", token=tok)
        assert cs.status == 200, f"/api/cluster/status failed: {cs.status} {cs.text()}"
        cj = cs.json()
        for k in ("node_id", "node_role", "models", "cache", "corpus_version", "job_queue_backend", "workers", "vector_engine", "neo4j"):
            assert k in cj, f"/api/cluster/status missing key '{k}': {list(cj.keys())}"
        assert cj["job_queue_backend"] in ("local", "redis"), f"job_queue_backend: {cj['job_queue_backend']}"
        for mkey in ("llm", "embedding", "reranker", "decision"):
            assert mkey in cj["models"], f"cluster status models.{mkey} missing: {cj['models']}"
        assert "query_cache" in cj["cache"] and "embedding_cache" in cj["cache"] and "backend" in cj["cache"], f"cache stats keys: {cj['cache']}"
        assert_no_secrets_in_text(json.dumps(cj, ensure_ascii=False))

    runner.run("Async jobs (local): build/graph-build 202 → completed 100%, isolation, cluster status", scenario_13_async_jobs_local_and_cluster_status)

    def scenario_14_job_staging_and_chunk_validation() -> None:
        _, tok = register_and_login(client, "job_val_user", DEFAULT_PASSWORD)
        assert client.multipart("POST", "/api/jobs/build", tok, {"chunk_sizes": "0"}, [("files", "a.txt", b"hi", "text/plain")]).status == 422
        assert client.multipart("POST", "/api/jobs/build", tok, {"chunk_sizes": "100"}, [("files", "a.exe", b"MZ", "application/octet-stream")]).status == 422

    runner.run("Async job validation: bad chunk_sizes and unsupported extension → 422", scenario_14_job_staging_and_chunk_validation)
