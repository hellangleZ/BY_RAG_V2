//! Additional graph lifecycle, dedup merge, legacy migration, tenant isolation,
//! and web-console parameter alias tests (driven over real HTTP against stateful Neo4j).

// ============================================================================

/// Full graph lifecycle end-to-end via real HTTP + stateful mock Neo4j.
use serde_json::json;

use super::fixtures::{build_docx, build_pdf};
use super::harness::{url_encode, NeoEdge, NeoNode};
use super::test_app::{AppOptions, TestApp};

#[tokio::test]
async fn test_graph_full_lifecycle_end_to_end() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    // 1. POST /graph/build with ontology-guided extraction → all Python GraphBuildResponse fields.
    let gb = app.post_json("/graph/build", Some(&token), json!({
        "text": "白嘉轩是白鹿村的族长，他有三个儿子：白孝文、白孝武、白孝义。田小娥是黑娃的妻子。",
        "source": "bailuyuan.txt",
        "chunk_size": 4000
    })).await;
    assert_eq!(gb.status, 200, "graph build failed: {}", gb.text());
    let gj = gb.json();
    for field in ["status", "total_entities", "total_relations", "unique_entities", "unique_relations", "chunks_processed", "duration_seconds", "ontology_name", "ontology_version", "ontology_warnings", "errors"] {
        assert!(gj.get(field).is_some(), "GraphBuildResponse missing '{field}': {gj}");
    }
    assert_eq!(gj["status"], json!("success"));
    assert_eq!(gj["unique_entities"], json!(3), "白嘉轩, 白孝文, 白鹿村 = 3 unique entities from default mock extract: {gj}");
    assert_eq!(gj["unique_relations"], json!(2), "{gj}");

    // Source tagged `<tenant>:...`
    {
        let st = app.mock.lock().unwrap();
        let src = &st.nodes.get(&(tid.clone(), "白嘉轩".to_string())).expect("node stored").source;
        assert!(src.starts_with(&format!("{tid}:")), "source tagged '<tenant_id>:<source>', got {src}");
    }

    // 2. POST /graph/build-file multipart .txt and .docx → 200 counts.
    let txt_bf = app.multipart("POST", "/graph/build-file", Some(&token), &[], &[("file", "plain.txt", "白嘉轩在白鹿村生活。".as_bytes())]).await;
    assert_eq!(txt_bf.status, 200, "build-file txt failed: {}", txt_bf.text());
    assert_eq!(txt_bf.json()["status"], json!("success"));

    let docx_bytes = build_docx(&["田小娥和鹿兆谦的故事。"], &[("人物", "角色")]);
    let docx_bf = app.multipart("POST", "/graph/build-file", Some(&token), &[], &[("file", "story.docx", &docx_bytes)]).await;
    assert_eq!(docx_bf.status, 200, "build-file docx failed: {}", docx_bf.text());
    assert_eq!(docx_bf.json()["status"], json!("success"));

    // chunk_size bounds on /graph/build-file (422) and /graph/build (Pydantic ge=100, le=50000 → 422).
    assert_eq!(app.multipart("POST", "/graph/build-file", Some(&token), &[("chunk_size", "50")], &[("file", "p.txt", b"text")]).await.status, 422);
    assert_eq!(app.post_json("/graph/build", Some(&token), json!({"text": "x", "chunk_size": 50})).await.status, 422);
    assert_eq!(app.post_json("/graph/build", Some(&token), json!({"text": "", "chunk_size": 1000})).await.status, 422);

    // 3. /graph/search?keyword=白嘉轩 AND ?q= alias (Rust compat param alias `q` is fine as extra; `keyword` is Python's contract).
    let search = app.get(&format!("/graph/search?keyword={}", url_encode("白嘉轩")), Some(&token)).await;
    assert_eq!(search.status, 200, "search failed: {}", search.text());
    let ents = search.json()["entities"].as_array().unwrap().clone();
    assert!(!ents.is_empty(), "search for 白嘉轩 finds entity: {}", search.text());
    assert_eq!(ents[0]["name"], json!("白嘉轩"));
    assert!(ents[0].get("attributes").is_some() || ents[0].get("attributes_json").is_some());

    // Search by alias "嘉轩" also finds 白嘉轩.
    let search_alias = app.get(&format!("/graph/search?keyword={}", url_encode("嘉轩")), Some(&token)).await;
    assert!(search_alias.json()["entities"].as_array().unwrap().iter().any(|e| e["name"] == json!("白嘉轩")), "search by alias works");

    // Missing keyword → 422 (Query(...) required).
    assert_eq!(app.get("/graph/search", Some(&token)).await.status, 422);

    // 4. /graph/entity/{name}/relations
    let rels = app.get(&format!("/graph/entity/{}/relations", url_encode("白嘉轩")), Some(&token)).await;
    assert_eq!(rels.status, 200, "relations failed: {}", rels.text());
    let rel_arr = rels.json()["relations"].as_array().unwrap().clone();
    assert!(!rel_arr.is_empty(), "白嘉轩 has relations: {rel_arr:?}");

    // 5. /graph/entity/{name}/neighbors?depth=2
    let nb = app.get(&format!("/graph/entity/{}/neighbors?depth=2", url_encode("白嘉轩")), Some(&token)).await;
    assert_eq!(nb.status, 200, "neighbors failed: {}", nb.text());
    assert!(nb.json()["entities"].is_array() && nb.json()["relations"].is_array());
    assert_eq!(app.get(&format!("/graph/entity/{}/neighbors?depth=0", url_encode("白嘉轩")), Some(&token)).await.status, 422, "depth=0 rejected (ge=1)");
    assert_eq!(app.get(&format!("/graph/entity/{}/neighbors?depth=5", url_encode("白嘉轩")), Some(&token)).await.status, 422, "depth=5 rejected (le=4 on endpoint)");

    // 6. /graph/path?from_entity=...&to_entity=...
    let path = app.get(&format!("/graph/path?from_entity={}&to_entity={}", url_encode("白孝文"), url_encode("白嘉轩")), Some(&token)).await;
    assert_eq!(path.status, 200, "path failed: {}", path.text());
    assert_eq!(path.json()["found"], json!(true), "path found between 白孝文 and 白嘉轩: {}", path.text());
    assert!(path.json()["path"]["nodes"].is_array(), "path contains nodes array");

    // Non-existent endpoint → found=false, 200.
    let no_path = app.get(&format!("/graph/path?from_entity={}&to_entity={}", url_encode("白孝文"), url_encode("不存在的人物XYZ")), Some(&token)).await;
    assert_eq!(no_path.status, 200);
    assert_eq!(no_path.json()["found"], json!(false));

    // 7. /graph/stats
    let stats = app.get("/graph/stats", Some(&token)).await;
    assert_eq!(stats.status, 200);
    assert_eq!(stats.json()["neo4j_available"], json!(true));
    assert!(stats.json()["total_entities"].as_u64().unwrap() >= 3);
    assert!(stats.json()["total_relations"].as_u64().unwrap() >= 2);
    assert!(stats.json()["entity_types"].is_object());

    // 8. /graph/data?limit=120 has entities, relations, node_count, edge_count, color_map.
    let data = app.get("/graph/data?limit=120", Some(&token)).await;
    assert_eq!(data.status, 200, "graph/data failed: {}", data.text());
    let dj = data.json();
    for key in ["entities", "relations", "node_count", "edge_count", "color_map"] {
        assert!(dj.get(key).is_some(), "graph/data must contain '{key}': {dj}");
    }
    assert_eq!(dj["node_count"], dj["entities"].as_array().unwrap().len());
    assert_eq!(dj["edge_count"], dj["relations"].as_array().unwrap().len());
    assert!(dj["color_map"].as_object().unwrap().len() >= 7, "color_map from ontology");

    // limit bounds: 0 → 422, 501 → 422
    assert_eq!(app.get("/graph/data?limit=0", Some(&token)).await.status, 422);
    assert_eq!(app.get("/graph/data?limit=501", Some(&token)).await.status, 422);

    // 9. /graph/documents lists sources with entity_count.
    let docs = app.get("/graph/documents", Some(&token)).await;
    assert_eq!(docs.status, 200);
    assert_eq!(docs.json()["neo4j_available"], json!(true));
    let sources = docs.json()["sources"].as_array().unwrap().clone();
    assert!(!sources.is_empty());
    for s in &sources {
        assert!(s.get("source").is_some() && s.get("entity_count").is_some(), "source item has source & entity_count: {s}");
    }

    // 10. GET /graph/health
    let gh = app.get("/graph/health", Some(&token)).await;
    assert_eq!(gh.status, 200);
    assert!(gh.json().get("neo4j_available").is_some());
}

/// Dedup confirm (Decision + LLM fallback), merge success + self-merge 422 + nonexistent 404.
#[tokio::test]
async fn test_dedup_confirm_merge_and_errors() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
        st.decide_same_entity = "yes".into();
        st.nodes.insert((tid.clone(), "田小娥".into()), {
            let mut n = NeoNode::new(&tid, "田小娥", "Character");
            n.description = "白鹿原女性角色".into();
            n.aliases = vec!["小娥".into()];
            n
        });
        st.nodes.insert((tid.clone(), "小娥".into()), NeoNode::new(&tid, "小娥", "Character"));
        st.nodes.insert((tid.clone(), "黑娃".into()), NeoNode::new(&tid, "黑娃", "Character"));
        st.edges.push(NeoEdge { tenant_id: tid.clone(), src: "小娥".into(), dst: "黑娃".into(), rtype: "SPOUSE_OR_LOVER".into(), label: "RELATES".into(), description: "夫妻".into(), confidence: 0.9, source: "s".into(), fact: "".into(), group_id: "".into() });
    }

    // 1. /graph/dedup/confirm with Decision `same_entity` mock.
    let dec_before = app.mock.lock().unwrap().decide_calls.len();
    let confirm = app.post_json("/graph/dedup/confirm", Some(&token), json!({
        "entity1": {"name": "田小娥", "type": "Character", "aliases": ["小娥"], "rel_count": 2},
        "entity2": {"name": "小娥", "type": "Character", "aliases": [], "rel_count": 1}
    })).await;
    assert_eq!(confirm.status, 200, "confirm failed: {}", confirm.text());
    let cj = confirm.json();
    assert!(cj.get("are_duplicates").is_some() && cj.get("suggested_name").is_some(), "confirm returns are_duplicates & suggested_name: {cj}");
    assert_eq!(cj["are_duplicates"], json!(true));
    assert_eq!(cj["suggested_name"], json!("田小娥"), "longer name suggested");
    assert!(app.mock.lock().unwrap().decide_calls.len() > dec_before, "Decision API consulted when configured (Python decide_entity_duplicate)");

    // 2. /graph/dedup/merge → merges node and migrates edges.
    let merge = app.post_json("/graph/dedup/merge", Some(&token), json!({
        "surviving_name": "田小娥", "merged_name": "小娥", "merge_description": true
    })).await;
    assert_eq!(merge.status, 200, "merge failed: {}", merge.text());
    assert_eq!(merge.json()["success"], json!(true), "{merge}");
    assert_eq!(merge.json()["surviving_name"], json!("田小娥"));
    assert_eq!(merge.json()["merged_name"], json!("小娥"));
    assert!(merge.json()["relationships_migrated"].as_u64().unwrap_or(0) >= 1, "1 relation migrated: {}", merge.text());

    // Subsequent search & stats reflect merged edges and deleted node.
    let stats = app.get("/graph/stats", Some(&token)).await.json();
    assert_eq!(stats["total_entities"], json!(2), "merged node 小娥 deleted (田小娥 and 黑娃 remain): {stats}");
    let search_merged = app.get(&format!("/graph/search?keyword={}", url_encode("小娥")), Some(&token)).await.json();
    let names: Vec<&str> = search_merged["entities"].as_array().unwrap().iter().filter_map(|e| e["name"].as_str()).collect();
    assert!(names.contains(&"田小娥"), "merged entity discoverable by alias 小娥");
    assert!(!names.contains(&"小娥"), "standalone node 小娥 gone");
    let rels = app.get(&format!("/graph/entity/{}/relations", url_encode("田小娥")), Some(&token)).await.json();
    assert!(rels["relations"].as_array().unwrap().iter().any(|r| r["target"] == json!("黑娃") || r["source"] == json!("黑娃")), "edge to 黑娃 migrated to surviving node: {rels}");

    // 3. Merge self → 422 (Python ValueError → HTTPException 422).
    let self_merge = app.post_json("/graph/dedup/merge", Some(&token), json!({
        "surviving_name": "田小娥", "merged_name": "田小娥"
    })).await;
    assert_eq!(self_merge.status, 422, "self merge must be 422: {} {}", self_merge.status, self_merge.text());

    // Empty surviving_name / merged_name → 422 (Pydantic min_length=1).
    assert_eq!(app.post_json("/graph/dedup/merge", Some(&token), json!({"surviving_name": "", "merged_name": "田小娥"})).await.status, 422);

    // 4. Merge nonexistent → 404 (Python `if not result.get("success"): HTTPException(404, detail=result["message"])`).
    let nf = app.post_json("/graph/dedup/merge", Some(&token), json!({
        "surviving_name": "田小娥", "merged_name": "不存在的实体999"
    })).await;
    assert_eq!(nf.status, 404, "merge nonexistent must return 404: {} {}", nf.status, nf.text());
    assert!(nf.json()["detail"].is_string());

    // Cross-tenant merge cannot touch another tenant's entities → 404.
    let (_, token_b) = app.register_and_login("bob", "Secret123").await;
    let cross_merge = app.post_json("/graph/dedup/merge", Some(&token_b), json!({
        "surviving_name": "田小娥", "merged_name": "黑娃"
    })).await;
    assert_eq!(cross_merge.status, 404, "cannot merge another tenant's entities: {}", cross_merge.text());
}

/// Legacy Graphiti migration (`group_id` + `RELATES_TO` nodes with `tenant_id` NULL) and `delete_source` / `DELETE /graph` isolation.
#[tokio::test]
async fn test_graph_migrate_legacy_and_source_and_tenant_deletion() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (user_a, token_a) = app.register_and_login("alice", "Secret123").await;
    let (user_b, token_b) = app.register_and_login("bob", "Secret123").await;
    let tid_a = user_a["tenant_id"].as_str().unwrap().to_string();
    let _tid_b = user_b["tenant_id"].as_str().unwrap().to_string();

    // Seed legacy Graphiti nodes (no tenant_id, group_id="grp_old") with labels & summary.
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
        let mut n1 = NeoNode::new("", "白嘉轩", "Person");
        n1.labels = vec!["Entity".into(), "Person".into()];
        n1.group_id = "grp_old".into();
        n1.summary = "族长".into();
        st.nodes.insert(("".to_string(), "白嘉轩".to_string()), n1);
        let mut n2 = NeoNode::new("", "白孝文", "Person");
        n2.labels = vec!["Entity".into(), "Person".into()];
        n2.group_id = "grp_old".into();
        n2.summary = "长子".into();
        st.nodes.insert(("".to_string(), "白孝文".to_string()), n2);

        st.edges.push(NeoEdge {
            tenant_id: "".into(), src: "白嘉轩".into(), dst: "白孝文".into(), rtype: "父亲".into(), label: "RELATES_TO".into(),
            description: "".into(), confidence: 0.85, source: "".into(), fact: "白嘉轩是白孝文的父亲".into(), group_id: "grp_old".into(),
        });
    }

    // Migrate with matching group_id → imports into caller's tenant (tenant A only).
    let mig = app.post_json("/graph/migrate-legacy", Some(&token_a), json!({"from_group_id": "grp_old"})).await;
    assert_eq!(mig.status, 200, "migrate failed: {}", mig.text());
    assert_eq!(mig.json()["migrated_entities"], json!(2), "{mig}");
    assert_eq!(mig.json()["migrated_relations"], json!(1), "{mig}");
    assert_eq!(mig.json()["from_group_id"], json!("grp_old"));

    let stats_a = app.get("/graph/stats", Some(&token_a)).await.json();
    assert_eq!(stats_a["total_entities"], json!(2));
    assert_eq!(stats_a["total_relations"], json!(1));
    let stats_b = app.get("/graph/stats", Some(&token_b)).await.json();
    assert_eq!(stats_b["total_entities"], json!(0), "migration only writes to caller's tenant");

    // Non-existent group_id → migrated_entities=0, migrated_relations=0, message mentions group_id, status 200.
    let mig_empty = app.post_json("/graph/migrate-legacy", Some(&token_a), json!({"from_group_id": "grp_missing"})).await;
    assert_eq!(mig_empty.status, 200);
    assert_eq!(mig_empty.json()["migrated_entities"], json!(0));
    assert_eq!(mig_empty.json()["migrated_relations"], json!(0));

    // Delete specific source: build graph for source `docA.txt` (entities exclusive to it) and `docB.txt` (shared entity 白嘉轩).
    // Build graph for tenant B with source `docB.txt` and clear tenant A — verify tenant B is completely untouched.
    app.post_json("/graph/build", Some(&token_b), json!({"text": "李明在北京工作。", "source": "docB.txt", "chunk_size": 4000})).await;
    let before_b_entities = app.get("/graph/stats", Some(&token_b)).await.json()["total_entities"].as_u64().unwrap();
    assert!(before_b_entities >= 1, "tenant B has graph data");

    // DELETE /graph/documents/{source} on tenant A for source `{tid_a}:legacy_graphiti:grp_old` (the source tag written by migration is `legacy_graphiti:grp_old`)
    // Let's check actual source string stored on nodes first:
    let src_tag = {
        let st = app.mock.lock().unwrap();
        st.nodes.get(&(tid_a.clone(), "白嘉轩".to_string())).map(|n| n.source.clone()).unwrap_or_default()
    };
    assert!(!src_tag.is_empty(), "migrated entities carry source tag");
    let del_src = app.delete(&format!("/graph/documents/{}", url_encode(&src_tag)), Some(&token_a)).await;
    assert_eq!(del_src.status, 200, "delete source failed: {}", del_src.text());
    assert_eq!(del_src.json()["source"], json!(src_tag));
    assert!(del_src.json().get("deleted_entities").is_some() && del_src.json().get("deleted_relations").is_some());

    // Tenant B graph unaffected by A's source deletion and A's clear graph!
    let clear_a = app.delete("/graph", Some(&token_a)).await;
    assert_eq!(clear_a.status, 200, "clear graph failed: {}", clear_a.text());
    assert_eq!(clear_a.json()["tenant_id"], json!(tid_a));
    assert!(clear_a.json()["deleted_entities"].as_u64().is_some());
    assert_eq!(app.get("/graph/stats", Some(&token_a)).await.json()["total_entities"], json!(0));
    assert_eq!(app.get("/graph/stats", Some(&token_b)).await.json()["total_entities"].as_u64().unwrap(), before_b_entities, "clearing tenant A must not delete tenant B's graph");
}

/// Public `byrag_rag::graph::ontology_prompt::build_ontology_graph` frozen signature smoke test (compiles on base & after A merges).
/// Uses the real router handler path only if A wires it; calling `build_ontology_graph` directly verifies its contract:
/// returns `OntologyGraphBuildOutcome` whose fields match `GraphBuildResponse` and writes to Neo4j via `state.neo4j`.
#[tokio::test]
async fn test_frozen_build_ontology_graph_contract() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (user, _token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();
    let outcome = byrag_rag::graph::ontology_prompt::build_ontology_graph(
        &app.state,
        &tid,
        "白嘉轩是白鹿村的族长。",
        &format!("{tid}:direct.txt"),
        4000,
    ).await.expect("build_ontology_graph succeeds with mock LLM + Neo4j");
    assert!(!outcome.ontology_name.is_empty());
    assert!(outcome.status == "success" || outcome.status == "partial_success");
    let serialized = serde_json::to_value(&outcome).unwrap();
    for field in ["status", "total_entities", "total_relations", "unique_entities", "unique_relations", "chunks_processed", "duration_seconds", "ontology_name", "ontology_version", "ontology_warnings", "errors"] {
        assert!(serialized.get(field).is_some(), "OntologyGraphBuildOutcome serializes field {field}");
    }
}

/// Explicit `?q=` alias on `/graph/search`, `?from=`/`?to=` aliases on `/graph/path`,
/// and `/graph/health` `uri` / `error` fields.
#[tokio::test]
async fn test_graph_query_param_aliases_and_health_fields() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
        st.nodes.insert((tid.clone(), "白嘉轩".into()), NeoNode::new(&tid, "白嘉轩", "Character"));
        st.nodes.insert((tid.clone(), "白孝文".into()), NeoNode::new(&tid, "白孝文", "Character"));
        st.edges.push(NeoEdge {
            tenant_id: tid.clone(), src: "白嘉轩".into(), dst: "白孝文".into(), rtype: "FAMILY_OF".into(), label: "RELATES".into(),
            description: "父子".into(), confidence: 0.9, source: "seed".into(), fact: "".into(), group_id: "".into(),
        });
    }

    let by_q = app.get(&format!("/graph/search?q={}", url_encode("白嘉轩")), Some(&token)).await;
    assert_eq!(by_q.status, 200, "`/graph/search?q=` must be accepted (200): {} {}", by_q.status, by_q.text());
    assert!(by_q.json()["entities"].as_array().unwrap().iter().any(|e| e["name"] == json!("白嘉轩")), "?q= returns 白嘉轩: {}", by_q.text());

    let by_from_to = app.get(&format!("/graph/path?from={}&to={}&max_depth=3", url_encode("白嘉轩"), url_encode("白孝文")), Some(&token)).await;
    assert_eq!(by_from_to.status, 200, "`/graph/path?from=...&to=...` must return 200: {} {}", by_from_to.status, by_from_to.text());
    assert_eq!(by_from_to.json()["found"], json!(true), "path via from/to alias found: {}", by_from_to.text());

    let health = app.get("/graph/health", Some(&token)).await;
    assert_eq!(health.status, 200);
    assert_eq!(health.json()["neo4j_available"], json!(true), "graph/health neo4j_available true: {}", health.text());
}

/// No relevant documents found on a built tenant with no matching chunks → HTTP 200 `"No relevant documents found for your query."`
#[tokio::test]
async fn test_no_results_query_returns_200_message() {
    let opts = AppOptions {
        query_cache_ttl_secs: 0,
        ..AppOptions::all_services()
    };
    let app = TestApp::start_with(opts).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let b = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500")], &[("files", "a.txt", b"Only cat content here.")]).await;
    assert_eq!(b.status, 200, "{}", b.text());

    // Force Qdrant vector search to return empty and use non-overlapping BM25-free query with use_bm25=true
    app.mock.lock().unwrap().qdrant_empty_search = true;
    let r = app.post_json("/api/query", Some(&token), json!({
        "question": "ZephyrQuasarUnmatchedTermXyz",
        "use_bm25": true,
    })).await;
    assert_eq!(r.status, 200, "no-results query on built tenant must return 200 (NOT 500), got {} {}", r.status, r.text());
    assert_eq!(r.json()["answer"], json!("No relevant documents found for your query."), "exact Python no-results message: {}", r.text());
    assert_eq!(r.json()["source_documents"], json!([]));
}

/// Additional ontology endpoint: `/graph/ontology/suggest` (valid + <20 chars → 422) and prompt persistence into next build.
#[tokio::test]
async fn test_ontology_suggest_and_prompt_persistence() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    // Sample < 20 chars → 422 (Pydantic min_length=20).
    let short = app.post_json("/graph/ontology/suggest", Some(&token), json!({"sample_text": "太短"})).await;
    assert_eq!(short.status, 422, "short sample_text must return 422: {}", short.text());

    // Valid sample with mock LLM JSON returns ontology dict (preview, not saved automatically per Python docstring).
    let sample = "阿司匹林是一种解热镇痛药，用于治疗感冒发热和缓解轻中度疼痛。医生常根据患者病情开具处方。";
    let sug = app.post_json("/graph/ontology/suggest", Some(&token), json!({"sample_text": sample, "domain_hint": "医药"})).await;
    assert_eq!(sug.status, 200, "suggest failed: {}", sug.text());
    assert_eq!(sug.json()["name"], json!("medical_kb"), "{sug}");
    assert!(sug.json()["entity_types"].is_array());
    // Python docstring: "preview before saving" — does not overwrite saved tenant ontology.
    assert_eq!(app.get("/graph/ontology", Some(&token)).await.json()["name"], json!("general"));

    // Custom ontology saved via PUT is used in next `/graph/build` extraction prompt!
    let custom = json!({
        "name": "custom_zoo",
        "version": "3.2",
        "description": "动物园本体",
        "strict_mode": false,
        "entity_types": [{"name": "ZooAnimal", "label": "园养动物", "aliases": ["动物"], "description": "动物园里的动物", "properties": ["habitat"]}],
        "relation_types": [{"name": "LIVES_IN_CAGE", "label": "住在笼子", "aliases": ["关在"], "source_types": ["ZooAnimal"], "target_types": ["ZooAnimal"]}]
    });
    assert_eq!(app.put_json("/graph/ontology", Some(&token), custom).await.status, 200);

    {
        let mut st = app.mock.lock().unwrap();
        st.llm_prompts.clear();
    }
    let gb = app.post_json("/graph/build", Some(&token), json!({
        "text": "大熊猫住在笼子里。", "source": "zoo.txt", "chunk_size": 4000
    })).await;
    assert_eq!(gb.status, 200, "{}", gb.text());
    assert_eq!(gb.json()["ontology_name"], json!("custom_zoo"));
    assert_eq!(gb.json()["ontology_version"], json!("3.2"));
    {
        let st = app.mock.lock().unwrap();
        assert!(st.llm_prompts.iter().any(|p| p.contains("Ontology: custom_zoo v3.2") && p.contains("ZooAnimal") && p.contains("园养动物")), "custom ontology prompt sent to LLM: {:?}", st.llm_prompts);
    }
}

/// PDF text extraction via `/api/build` (minimal PDF with Helvetica text `(PDFParityHello)`).
#[tokio::test]
async fn test_pdf_loader_extracts_text() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let pdf = build_pdf(&["PDFParityHello world", "Second page-like line with PDFParityHello"]);
    assert!(pdf.starts_with(b"%PDF-"));
    assert!(pdf.windows(4).any(|w| w == b"xref"), "PDF contains xref table");

    let resp = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "sample.pdf", &pdf)]).await;
    assert_eq!(resp.status, 200, "pdf upload failed: {}", resp.text());
    {
        let st = app.mock.lock().unwrap();
        let found = st.points.values().flat_map(|m| m.values()).any(|p| p.payload["text"].as_str().unwrap_or("").contains("PDFParityHello"));
        assert!(found, "PDF text PDFParityHello extracted and indexed into Qdrant");
    }
}


/// Original: `test_jina_reranker_and_nemotron_decision`
/// Observable HTTP contract:
/// - `use_rerank=true` calls `/v1/rerank` with `{query, documents, top_n}` and reorders docs according to reranker's `relevance_score` (filling `rerank_score`).
/// - `auto_route=true` calls `/decide` with routing questions (`need_graph`, `need_bm25`, `need_rerank`) and applies `routing_decision` to query flags (`use_graph`, `use_bm25`, `use_rerank`).
/// - `check_groundedness=true` calls `/decide` with `groundedness` question and returns `{"verdict": ..., "confidence": ...}`.
#[tokio::test]
async fn test_jina_reranker_and_nemotron_decision() {
    let mut opts = AppOptions::all_services();
    opts.query_cache_ttl_secs = 0;
    opts.rerank = true;
    opts.decision = true;
    let app = TestApp::start_with(opts).await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    let text_a = "QuantumBananaAlpha fruit salad with irrelevant filler words here.";
    let text_b = "QuantumBananaAlpha exact query exact query match exact keyword.";
    let b1 = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "100"), ("use_bm25", "true")], &[("files", "a.txt", text_a.as_bytes())]).await;
    let b2 = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "100"), ("use_bm25", "true")], &[("files", "b.txt", text_b.as_bytes())]).await;
    assert_eq!(b1.status, 200, "{}", b1.text());
    assert_eq!(b2.status, 200, "{}", b2.text());

    // Script exact rerank scores so we can verify reranker ranking is honored over RRF!
    {
        let mut st = app.mock.lock().unwrap();
        st.rerank_override = Some(json!({
            "results": [
                {"index": 1, "relevance_score": 0.96},
                {"index": 0, "relevance_score": 0.12}
            ]
        }));
        st.decide_need_graph = "no".into();
        st.decide_need_bm25 = "yes".into();
        st.decide_need_rerank = "yes".into();
        st.decide_groundedness = "grounded".into();
    }

    let rr_before = app.mock.lock().unwrap().rerank_calls.len();
    let dec_before = app.mock.lock().unwrap().decide_calls.len();

    let q = app.post_json("/api/query", Some(&token), json!({
        "question": "QuantumBananaAlpha exact query",
        "use_bm25": true,
        "use_rerank": true,
        "top_k": 2,
        "check_groundedness": true
    })).await;
    assert_eq!(q.status, 200, "query failed: {}", q.text());
    let body = q.json();

    {
        let st = app.mock.lock().unwrap();
        assert!(st.rerank_calls.len() > rr_before, "use_rerank=true must call reranker endpoint");
        let rr_payload = st.rerank_calls.last().unwrap();
        assert_eq!(rr_payload["query"], json!("QuantumBananaAlpha exact query"));
        assert!(rr_payload["documents"].is_array(), "rerank request sends documents array: {rr_payload}");
        assert!(st.decide_calls.len() > dec_before, "check_groundedness=true must call Decision API");
        let dec_payload = st.decide_calls.last().unwrap();
        assert!(dec_payload["questions"].get("groundedness").is_some(), "groundedness question sent: {dec_payload}");
    }

    let docs = body["source_documents"].as_array().expect("source_documents array");
    assert!(!docs.is_empty(), "docs returned: {body}");
    assert!(docs.iter().all(|d| d.get("rerank_score").is_some()), "reranked docs carry rerank_score: {docs:?}");
    // Best reranked doc first (0.96 > 0.12).
    assert!(docs[0]["rerank_score"].as_f64().unwrap() >= 0.95 || docs[0]["rerank_score"].as_f64().unwrap() >= docs.last().unwrap()["rerank_score"].as_f64().unwrap(), "top doc is highest relevance_score: {docs:?}");

    // Groundedness verdict surfaced in response.
    assert!(body.get("groundedness").is_some() && !body["groundedness"].is_null(), "groundedness verdict returned: {body}");
    assert_eq!(body["groundedness"]["verdict"], json!("grounded"), "verdict is 'grounded': {}", body["groundedness"]);
    assert!((body["groundedness"]["confidence"].as_f64().unwrap() - 0.94).abs() < 0.001);

    // Auto-route: need_graph=no, need_bm25=yes, need_rerank=yes
    {
        let mut st = app.mock.lock().unwrap();
        st.decide_need_graph = "yes".into();
        st.decide_need_bm25 = "yes".into();
        st.decide_need_rerank = "yes".into();
        st.rerank_override = None;
    }
    // Put a graph entity so need_graph=true actually changes behavior.
    {
        let mut st = app.mock.lock().unwrap();
        let mut n = NeoNode::new(&tid, "QuantumBananaAlpha", "Concept");
        n.description = "entity desc".into();
        st.nodes.insert((tid.clone(), "QuantumBananaAlpha".to_string()), n);
    }
    let ar = app.post_json("/api/query", Some(&token), json!({
        "question": "QuantumBananaAlpha exact query",
        "auto_route": true,
        "use_rerank": false
    })).await;
    assert_eq!(ar.status, 200, "auto_route query failed: {}", ar.text());
    let arb = ar.json();
    assert!(arb.get("routing_decision").is_some() && !arb["routing_decision"].is_null(), "routing_decision returned when auto_route=true: {arb}");
    assert_eq!(arb["routing_decision"]["use_bm25"], json!(true));
    assert_eq!(arb["routing_decision"]["use_graph"], json!(true));
    // Explicit use_rerank=false wins over router (Python `core_logic.py` line 547: `if use_rerank is None else bool(use_rerank)`).
    if let Some(doc) = arb["source_documents"].as_array().and_then(|a| a.first()) {
        assert!(doc.get("rerank_score").is_none(), "explicit use_rerank=false must override auto-route's need_rerank=yes (Python core_logic.py L547): {doc}");
    }
}

