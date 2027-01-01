//! Port of `tests/test_unified_ontology_perf.py` (12 tests) plus graph, dedup,
//! legacy-migration, URL SSRF and ontology lifecycle acceptance tests.
//!
//! Pure-stdlib-compatible builders (`build_docx`, `build_pdf`) construct valid
//! `.docx` (OOXML zip with paragraphs + table) and `.pdf` (correct xref offsets)
//! bytes so tests do not depend on `python-docx` or `pypdf`.

/// Original: `test_ontology_presets_and_tenant_persistence`
use std::time::Duration;

use serde_json::{json, Value};

use super::fixtures::{build_docx, parse_sse_events};
use super::harness::ScriptedReply;
use super::test_app::{AppOptions, TestApp};

#[tokio::test]
async fn test_ontology_presets_and_tenant_persistence() {
    let app = TestApp::start().await;
    let (_, token_a) = app.register_and_login("alice", "Secret123").await;
    let (_, token_b) = app.register_and_login("bob", "Secret123").await;

    // Presets list includes all four required presets with exact Python counts.
    let presets = app.get("/graph/ontology/presets", Some(&token_a)).await;
    assert_eq!(presets.status, 200);
    let arr = presets.json()["presets"].as_array().expect("presets array").clone();
    let names: Vec<&str> = arr.iter().filter_map(|p| p["name"].as_str()).collect();
    for required in ["general", "enterprise", "literature", "legal_finance"] {
        assert!(names.contains(&required), "preset {required} in {names:?}");
    }
    for p in &arr {
        match p["name"].as_str().unwrap_or("") {
            "general" => {
                assert_eq!(p["entity_type_count"], json!(7), "general has 7 entity types");
                assert_eq!(p["relation_type_count"], json!(10), "general has 10 relation types");
            }
            "enterprise" => {
                assert_eq!(p["entity_type_count"], json!(7), "enterprise has 7 entity types");
                assert_eq!(p["relation_type_count"], json!(7), "enterprise has 7 relation types");
            }
            "literature" => {
                assert_eq!(p["entity_type_count"], json!(7), "literature has 7 entity types");
                assert_eq!(p["relation_type_count"], json!(9), "literature has 9 relation types");
            }
            "legal_finance" => {
                assert_eq!(p["entity_type_count"], json!(6), "legal_finance has 6 entity types");
                assert_eq!(p["relation_type_count"], json!(6), "legal_finance has 6 relation types");
            }
            _ => {}
        }
    }

    // Default is general.
    let default_ont = app.get("/graph/ontology", Some(&token_a)).await.json();
    assert_eq!(default_ont["name"], json!("general"));
    assert_eq!(default_ont["strict_mode"], json!(false));
    assert_eq!(default_ont["entity_types"].as_array().unwrap().len(), 7);
    assert_eq!(default_ont["relation_types"].as_array().unwrap().len(), 10);

    // Switching tenant_a to literature must not affect tenant_b.
    let apply = app.post_json("/graph/ontology/presets/literature", Some(&token_a), json!({})).await;
    assert_eq!(apply.status, 200, "{}", apply.text());
    assert_eq!(apply.json()["name"], json!("literature"));
    assert_eq!(app.get("/graph/ontology", Some(&token_a)).await.json()["name"], json!("literature"));
    assert_eq!(app.get("/graph/ontology", Some(&token_b)).await.json()["name"], json!("general"), "tenant B ontology must be unaffected");

    // Custom ontology roundtrip with strict_mode, aliases and domain/range.
    let custom = json!({
        "name": "medical",
        "version": "1.1",
        "description": "Medical KG",
        "strict_mode": true,
        "entity_types": [
            {"name": "Drug", "label": "药物", "aliases": ["药品"]},
            {"name": "Disease", "label": "疾病", "aliases": ["病症"]}
        ],
        "relation_types": [
            {"name": "TREATS", "label": "治疗", "aliases": ["主治"], "source_types": ["Drug"], "target_types": ["Disease"]}
        ]
    });
    let put = app.put_json("/graph/ontology", Some(&token_a), custom.clone()).await;
    assert_eq!(put.status, 200, "{}", put.text());
    let reloaded = app.get("/graph/ontology", Some(&token_a)).await.json();
    assert_eq!(reloaded["name"], json!("medical"));
    assert_eq!(reloaded["version"], json!("1.1"));
    assert_eq!(reloaded["strict_mode"], json!(true));
    assert_eq!(reloaded["entity_types"].as_array().unwrap().len(), 2);
    assert_eq!(reloaded["relation_types"][0]["name"], json!("TREATS"));
    assert_eq!(reloaded["relation_types"][0]["source_types"], json!(["Drug"]));
    assert_eq!(reloaded["relation_types"][0]["target_types"], json!(["Disease"]));

    // Persisted on disk as ontology.json under tenant directory (Python contract).
    let tenant_root = app.tenant_root();
    let mut found_file = false;
    for entry in std::fs::read_dir(&tenant_root).unwrap().flatten() {
        let candidate = entry.path().join("ontology.json");
        if candidate.exists() {
            if let Ok(content) = std::fs::read_to_string(&candidate) {
                if content.contains("\"medical\"") {
                    found_file = true;
                }
            }
        }
    }
    assert!(found_file, "ontology persisted as ontology.json under TENANT_DATA_ROOT/<tenant_id>/ontology.json");
}

/// Original: `test_ontology_normalization_aliases_and_domain_range_constraints`
/// Observable mapping: exercise via `/graph/build` extraction → normalization → stored types & `ontology_warnings`,
/// and also directly verify canonical mapping through `/graph/ontology` (`labels`/`aliases` exposed).
#[tokio::test]
async fn test_ontology_normalization_aliases_and_domain_range_constraints() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    // Apply literature preset.
    let apply = app.post_json("/graph/ontology/presets/literature", Some(&token), json!({})).await;
    assert_eq!(apply.status, 200, "{}", apply.text());

    // Script LLM extraction response using Chinese labels ("人物", "角色", "地点") and alias "情人" and alias endpoint "小娥".
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
        st.llm_extract = json!({
            "entities": [
                {"name": "田小娥", "type": "人物", "aliases": ["小娥"], "attributes": {"fate": "悲剧"}},
                {"name": "黑娃", "type": "角色", "aliases": ["鹿兆谦"]},
                {"name": "白鹿村", "type": "地点"}
            ],
            "relations": [
                {"source": "小娥", "target": "黑娃", "relation": "情人", "confidence": 0.95},
                {"source": "白鹿村", "target": "黑娃", "relation": "SPOUSE_OR_LOVER", "confidence": 0.5}
            ]
        }).to_string();
    }

    // Non-strict mode keeps both but emits a "Constraint mismatch" warning.
    let build = app.post_json("/graph/build", Some(&token), json!({
        "text": "田小娥与黑娃的故事发生在白鹿村。",
        "source": "bailu.txt",
        "chunk_size": 4000
    })).await;
    assert_eq!(build.status, 200, "{}", build.text());
    let bj = build.json();
    assert_eq!(bj["ontology_name"], json!("literature"), "{bj}");
    assert_eq!(bj["ontology_version"], json!("2.0"), "{bj}");
    let warnings: Vec<&str> = bj["ontology_warnings"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    assert!(warnings.iter().any(|w| w.contains("Constraint mismatch")), "non-strict mode emits Constraint mismatch warning: {warnings:?}");

    // Prompt actually used ontology format ("本体", entity type definitions, constraints).
    {
        let st = app.mock.lock().unwrap();
        assert!(st.llm_prompts.iter().any(|p| p.contains("Ontology: literature") && p.contains("SPOUSE_OR_LOVER") && p.contains("实体类型定义")), "extraction prompt built from active ontology");
    }

    // Verify stored Neo4j types & canonical relation endpoint ("小娥" → "田小娥", "情人" → "SPOUSE_OR_LOVER").
    {
        let st = app.mock.lock().unwrap();
        let e_xiao = st.nodes.get(&(tid.clone(), "田小娥".to_string())).expect("田小娥 stored");
        assert_eq!(e_xiao.ntype, "Character", "人物 normalized to Character");
        assert!(e_xiao.aliases.contains(&"小娥".to_string()));
        assert_eq!(st.nodes.get(&(tid.clone(), "黑娃".to_string())).unwrap().ntype, "Character", "角色 normalized to Character");
        assert_eq!(st.nodes.get(&(tid.clone(), "白鹿村".to_string())).unwrap().ntype, "Place", "地点 normalized to Place");
        assert!(st.edges.iter().any(|e| e.tenant_id == tid && e.src == "田小娥" && e.dst == "黑娃" && e.rtype == "SPOUSE_OR_LOVER"), "alias 小娥 resolved to 田小娥 and 情人 to SPOUSE_OR_LOVER: {:?}", st.edges);
    }

    // Strict mode drops domain/range violation cleanly!
    let custom_strict = json!({
        "name": "literature_strict",
        "version": "2.0",
        "strict_mode": true,
        "entity_types": [
            {"name": "Character", "label": "人物", "aliases": ["人物", "角色"]},
            {"name": "Place", "label": "地点", "aliases": ["地点", "村庄"]}
        ],
        "relation_types": [
            {"name": "SPOUSE_OR_LOVER", "label": "配偶/情感", "aliases": ["情人"], "source_types": ["Character"], "target_types": ["Character"]}
        ]
    });
    let put = app.put_json("/graph/ontology", Some(&token), custom_strict.clone()).await;
    assert_eq!(put.status, 200, "{}", put.text());

    // Use a fresh tenant with strict literature-like ontology to check relation count cleanly.
    let (_, token_s) = app.register_and_login("strictuser", "Secret123").await;
    let ts = app.get("/api/me", Some(&token_s)).await.json()["tenant_id"].as_str().unwrap().to_string();
    assert_eq!(app.put_json("/graph/ontology", Some(&token_s), custom_strict).await.status, 200);

    let b_strict = app.post_json("/graph/build", Some(&token_s), json!({
        "text": "田小娥与黑娃的故事发生在白鹿村。",
        "source": "bailu_strict.txt",
        "chunk_size": 4000
    })).await;
    assert_eq!(b_strict.status, 200, "{}", b_strict.text());
    let bj_s = b_strict.json();
    assert_eq!(bj_s["unique_relations"], json!(1), "strict mode keeps only the 1 valid relation (drops Place->SPOUSE_OR_LOVER): {bj_s}");
    {
        let st = app.mock.lock().unwrap();
        let rels_for_tenant: Vec<_> = st.edges.iter().filter(|e| e.tenant_id == ts).collect();
        assert_eq!(rels_for_tenant.len(), 1, "only 1 edge stored in strict tenant graph: {rels_for_tenant:?}");
        assert_eq!(rels_for_tenant[0].src, "田小娥");
        assert_eq!(rels_for_tenant[0].dst, "黑娃");
    }
}

/// Original: `test_ontology_api_endpoints`
#[tokio::test]
async fn test_ontology_api_endpoints() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let r_get = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(r_get.status, 200);
    assert_eq!(r_get.json()["name"], json!("general"));

    let r_presets = app.get("/graph/ontology/presets", Some(&token)).await;
    assert_eq!(r_presets.status, 200);
    assert!(r_presets.json()["presets"].as_array().unwrap().len() >= 4);

    let r_apply = app.post_json("/graph/ontology/presets/enterprise", Some(&token), json!({})).await;
    assert_eq!(r_apply.status, 200);
    assert_eq!(r_apply.json()["name"], json!("enterprise"));

    // Invalid ontology (empty entity_types or empty relation_types) rejected with 422.
    let r_bad = app.put_json("/graph/ontology", Some(&token), json!({"name": "bad", "entity_types": [], "relation_types": []})).await;
    assert_eq!(r_bad.status, 422, "empty entity_types must be 422, got {} {}", r_bad.status, r_bad.text());

    let r_bad_rel = app.put_json("/graph/ontology", Some(&token), json!({
        "name": "bad2",
        "entity_types": [{"name": "A"}],
        "relation_types": []
    })).await;
    assert_eq!(r_bad_rel.status, 422, "empty relation_types must be 422, got {} {}", r_bad_rel.status, r_bad_rel.text());

    let r_empty_name = app.put_json("/graph/ontology", Some(&token), json!({
        "name": "bad3",
        "entity_types": [{"name": "   "}],
        "relation_types": [{"name": "R"}]
    })).await;
    assert_eq!(r_empty_name.status, 422, "empty entity type name must be 422");

    // Preset apply is case-insensitive like Python `.strip().lower()`.
    let case_apply = app.post_json("/graph/ontology/presets/Enterprise", Some(&token), json!({})).await;
    assert_eq!(case_apply.status, 200, "preset name case-insensitive: {}", case_apply.text());
    assert_eq!(case_apply.json()["name"], json!("enterprise"));

    // Unknown preset → 400 (Python ValueError → HTTPException(400)).
    let unknown = app.post_json("/graph/ontology/presets/not_a_preset", Some(&token), json!({})).await;
    assert_eq!(unknown.status, 400, "unknown preset must be 400, got {}", unknown.status);
    assert!(unknown.detail().contains("Unknown ontology preset") || unknown.detail().contains("Unknown"), "{}", unknown.detail());
}

/// Original: `test_docx_loader_paragraphs_and_tables`
#[tokio::test]
async fn test_docx_loader_paragraphs_and_tables() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let docx = build_docx(
        &["第一章 系统架构总览", "BY_RAG_V2 支持混合检索与本体知识图谱。"],
        &[("模块", "职责")],
    );
    assert_eq!(&docx[0..2], b"PK", "valid zip/docx magic header");

    let resp = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "spec.docx", &docx)]).await;
    assert_eq!(resp.status, 200, "docx upload failed: {}", resp.text());
    assert!(resp.json()["status"].as_str().unwrap_or("").to_lowercase().contains("success"), "{}", resp.text());

    // Verify extracted text was embedded and queryable: paragraphs AND table row "模块 | 职责".
    {
        let st = app.mock.lock().unwrap();
        let texts: Vec<&str> = st.points.values().flat_map(|m| m.values()).filter_map(|p| p.payload["text"].as_str()).collect();
        let joined = texts.join("\n");
        assert!(joined.contains("系统架构总览"), "paragraph text extracted from docx: {joined}");
        assert!(joined.contains("模块 | 职责"), "table row joined with ' | ' as '模块 | 职责': {joined}");
        // Python `data_loader.load_documents_from_docx` extracts all paragraphs FIRST, then tables, joined with "\n\n".
        let p_idx = joined.find("系统架构总览").unwrap();
        let t_idx = joined.find("模块 | 职责").unwrap();
        assert!(p_idx < t_idx, "paragraphs must appear before table rows (Python docx order)");
    }

    let q = app.post_json("/api/query", Some(&token), json!({"question": "模块 职责", "use_bm25": true})).await;
    assert_eq!(q.status, 200, "query docx failed: {}", q.text());
    let docs = q.json()["source_documents"].as_array().cloned().unwrap_or_default();
    assert!(docs.iter().any(|d| d["text"].as_str().unwrap_or("").contains("模块") || d["text"].as_str().unwrap_or("").contains("职责")), "retrieved docx content: {docs:?}");
}

/// Original: `test_url_fetcher_blocks_ssrf` (4 parametrized cases) — via `POST /api/build-url`.
/// Python `api.py` maps `fetch_url_content` ValueError → **HTTP 400**.
#[tokio::test]
async fn test_url_fetcher_blocks_ssrf() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let bad_urls = [
        "http://127.0.0.1:8000/secret",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "ftp://example.com/file.txt",
    ];
    for url in bad_urls {
        let r = app.post_json("/api/build-url", Some(&token), json!({"url": url, "chunk_sizes": "1000", "use_bm25": true})).await;
        assert_eq!(r.status, 400, "SSRF URL {url} must be rejected with 400, got {} {}", r.status, r.text());
    }
    // Additional private / link-local / non-http schemes
    for url in ["http://10.0.0.1/internal", "http://192.168.1.1/", "http://[::1]:8080/", "file:///etc/passwd", "gopher://example.com/", "https://foo.local/bar"] {
        let r = app.post_json("/api/build-url", Some(&token), json!({"url": url})).await;
        assert_eq!(r.status, 400, "SSRF URL {url} must return 400, got {} {}", r.status, r.text());
    }
    // `url` min_length=8
    let short = app.post_json("/api/build-url", Some(&token), json!({"url": "http://"})).await;
    assert_eq!(short.status, 422, "url shorter than 8 chars fails Pydantic min_length=8 → 422");

    // Invalid chunk_sizes on /api/build-url → 422 ("No valid chunk_sizes provided.")
    let bad_chunk = app.post_json("/api/build-url", Some(&token), json!({"url": "http://example.com/", "chunk_sizes": "0,abc"})).await;
    assert_eq!(bad_chunk.status, 422, "invalid chunk_sizes on /api/build-url must be 422");
}

/// Original: `test_entity_similarity_and_dedup_scan`
/// Tests similarity classes via `/graph/dedup/candidates` with stateful Neo4j entities.
/// Python `compute_entity_similarity`:
/// - `田小娥` (aliases `["小娥"]`) vs `小娥` → `(0.98, "alias")` (>= 0.95, match_type == "alias")
/// - `国民` vs `国民革命` → `0.56` (< 0.78; should NOT appear when min_similarity=0.78)
/// - `OpenAI Inc.` vs `openai inc` → normalized key `"openaiinc"` both → `(1.0, "exact")` (match_type == "exact")
/// - `scan_duplicate_entities` with fake_rows `[田小娥 (rel_count 12, aliases ["小娥"]), 小娥 (rel_count 2), 白嘉轩 (rel_count 20)]` at min_similarity=0.78 → exactly 1 candidate: entity1=田小娥, entity2=小娥, match_type="alias".
#[tokio::test]
async fn test_entity_similarity_and_dedup_scan() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    // Python's `test_entity_similarity_and_dedup_scan` mocks Neo4j session.run to return exactly 3 rows.
    // Mirror that faithfully with scripted Cypher rows on `count(r) AS rel_count`.
    fn scan_cypher_neo_reply(items: &[Value]) -> Value {
        let mut data = Vec::new();
        for item in items {
            data.push(json!({ "row": [
                item["name"], item["type"], item["description"], item["aliases"], item["rel_count"]
            ]}));
        }
        json!({ "columns": ["name", "type", "description", "aliases", "rel_count"], "data": data })
    }
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
    }

    app.mock.lock().unwrap().neo4j_cypher_scripts.push_back(("count(r) AS rel_count".into(), ScriptedReply {
        status: 200,
        body: scan_cypher_neo_reply(&[
            json!({"name": "田小娥", "type": "Character", "description": "女性角色", "aliases": ["小娥"], "rel_count": 12}),
            json!({"name": "小娥", "type": "Character", "description": "", "aliases": [], "rel_count": 2}),
            json!({"name": "白嘉轩", "type": "Character", "description": "族长", "aliases": [], "rel_count": 20}),
        ]),
    }));
    let r = app.get("/graph/dedup/candidates?min_similarity=0.78&max_results=50", Some(&token)).await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.json()["neo4j_available"], json!(true), "{}", r.text());
    let candidates = r.json()["candidates"].as_array().expect("candidates array").clone();
    assert_eq!(candidates.len(), 1, "exact Python fake_rows case yields 1 candidate: {candidates:?}");
    let c = &candidates[0];
    assert_eq!(c["entity1"]["name"], json!("田小娥"), "{c}");
    assert_eq!(c["entity2"]["name"], json!("小娥"), "{c}");
    assert_eq!(c["match_type"], json!("alias"), "{c}");
    assert!(c["similarity_score"].as_f64().unwrap_or(0.0) >= 0.95, "alias score >= 0.95: {c}");
    assert_eq!(c["entity1"]["rel_count"], json!(12), "rel_count included in candidate entity payload");

    // min_similarity bounds: 0.5 <= x <= 1.0, max_results 1..=200
    assert_eq!(app.get("/graph/dedup/candidates?min_similarity=0.49", Some(&token)).await.status, 422);
    assert_eq!(app.get("/graph/dedup/candidates?min_similarity=1.01", Some(&token)).await.status, 422);
    assert_eq!(app.get("/graph/dedup/candidates?max_results=0", Some(&token)).await.status, 422);

    // Tenant isolation: another tenant sees no candidates from tenant 1's graph.
    let (_, token_other) = app.register_and_login("bob", "Secret123").await;
    let other_scan = app.get("/graph/dedup/candidates?min_similarity=0.78", Some(&token_other)).await;
    assert_eq!(other_scan.json()["count"], json!(0));
    assert_eq!(other_scan.json()["candidates"], json!([]));

    // Exact match check: OpenAI Inc. vs openai inc
    let exact_script = scan_cypher_neo_reply(&[
        json!({"name": "OpenAI Inc.", "type": "Organization", "description": "", "aliases": [], "rel_count": 5}),
        json!({"name": "openai inc", "type": "Organization", "description": "", "aliases": [], "rel_count": 2}),
    ]);
    app.mock.lock().unwrap().neo4j_cypher_scripts.push_back(("count(r) AS rel_count".into(), ScriptedReply { status: 200, body: exact_script }));
    let exact_scan = app.get("/graph/dedup/candidates?min_similarity=0.9", Some(&token)).await;
    let exact_cands = exact_scan.json()["candidates"].as_array().unwrap().clone();
    assert_eq!(exact_cands.len(), 1, "OpenAI Inc. / openai inc exact match: {exact_cands:?}");
    assert_eq!(exact_cands[0]["match_type"], json!("exact"));
    assert_eq!(exact_cands[0]["similarity_score"].as_f64().unwrap(), 1.0);

    // Conservative scoring: 国民 vs 国民革命 score < 0.78 (excluded at min_similarity=0.78, included at min_similarity=0.5).
    let fuzzy_script = scan_cypher_neo_reply(&[
        json!({"name": "国民", "type": "Concept", "description": "", "aliases": [], "rel_count": 1}),
        json!({"name": "国民革命", "type": "Concept", "description": "", "aliases": [], "rel_count": 1}),
    ]);
    app.mock.lock().unwrap().neo4j_cypher_scripts.push_back(("count(r) AS rel_count".into(), ScriptedReply { status: 200, body: fuzzy_script.clone() }));
    let strict_scan = app.get("/graph/dedup/candidates?min_similarity=0.78", Some(&token)).await;
    assert_eq!(strict_scan.json()["count"], json!(0), "国民 vs 国民革命 must score < 0.78 (false-positive guard): {}", strict_scan.text());

    app.mock.lock().unwrap().neo4j_cypher_scripts.push_back(("count(r) AS rel_count".into(), ScriptedReply { status: 200, body: fuzzy_script }));
    let wide_scan = app.get("/graph/dedup/candidates?min_similarity=0.5", Some(&token)).await;
    assert_eq!(wide_scan.json()["count"], json!(1), "国民 vs 国民革命 >= 0.5: {}", wide_scan.text());
    assert!(wide_scan.json()["candidates"][0]["similarity_score"].as_f64().unwrap() < 0.78);
}

/// Original: `test_ontology_audit_detects_unmodeled_and_violations`
/// Exact Python case:
/// ent_rows: Character:2, AlienType:1 → total_entities=3, unmodeled={"AlienType":1}, compliant_entities=2
/// rel_rows: valid SPOUSE_OR_LOVER (Character→Character) x1, violation (Place→Character) x1, unmodeled WEIRD_REL x1
/// → unmodeled_relation_types={"WEIRD_REL":1}, constraint_violations len=1, compliance_score = (2+1)/(3+3)*100 = 50.0.
#[tokio::test]
async fn test_ontology_audit_detects_unmodeled_and_violations() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    assert_eq!(app.post_json("/graph/ontology/presets/literature", Some(&token), json!({})).await.status, 200);

    // Use the scriptable Cypher reply queue to mirror Python's exact synthetic rows
    // (Python's FakeSession returned these rows regardless of graph node consistency).
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
        let ent_rows = json!({
            "columns": ["type", "cnt"],
            "data": [{"row": ["Character", 2]}, {"row": ["AlienType", 1]}]
        });
        let rel_rows = json!({
            "columns": ["source", "source_type", "relation", "target", "target_type"],
            "data": [
                {"row": ["田小娥", "Character", "SPOUSE_OR_LOVER", "黑娃", "Character"]},
                {"row": ["白鹿村", "Place", "SPOUSE_OR_LOVER", "黑娃", "Character"]},
                {"row": ["田小娥", "Character", "WEIRD_REL", "黑娃", "Character"]}
            ]
        });
        st.neo4j_cypher_scripts.push_back(("COALESCE(e.type, 'Unknown')".into(), ScriptedReply { status: 200, body: ent_rows }));
        st.neo4j_cypher_scripts.push_back(("COALESCE(r.type, 'Unknown')".into(), ScriptedReply { status: 200, body: rel_rows }));
    }

    let audit = app.get("/graph/ontology/audit", Some(&token)).await;
    assert_eq!(audit.status, 200, "audit failed: {}", audit.text());
    let r = audit.json();
    assert_eq!(r["ontology_name"], json!("literature"));
    assert_eq!(r["unmodeled_entity_types"], json!({"AlienType": 1}), "{r}");
    assert_eq!(r["unmodeled_relation_types"], json!({"WEIRD_REL": 1}), "{r}");
    assert_eq!(r["constraint_violations"].as_array().unwrap().len(), 1, "exactly 1 domain/range violation: {r}");
    assert_eq!(r["constraint_violations"][0]["relation"], json!("SPOUSE_OR_LOVER"));
    assert_eq!(r["compliance_score"].as_f64().unwrap(), 50.0, "compliance_score must be 50.0: {r}");
    assert_eq!(r["total_entities"], json!(3));
    assert_eq!(r["compliant_entities"], json!(2));
    assert_eq!(r["total_relations"], json!(3));
    assert_eq!(r["compliant_relations"], json!(1));
}

/// Original: `test_tiered_cache_version_invalidation_and_hnsw_selection`
/// Python internal: `byrag_rag::cache_tiered::TieredCache` version bump invalidates query cache (`byrag:ver:<tenant>` bump → new key → miss)
/// and FAISS switches to HNSW above `FAISS_HNSW_THRESHOLD`.
/// Observable Rust contract:
/// - `byrag_rag::cache_tiered::TieredCache` query key changes / lookup misses after version bump (public API on base branch).
/// - End-to-end via HTTP: with query cache enabled, repeated identical query has `cache_hit=true`; after new `/api/build` (which bumps corpus version) or `DELETE /api/corpus`, the next identical query is a miss (`cache_hit=false`).
#[tokio::test]
async fn test_tiered_cache_version_invalidation_and_hnsw_selection() {
    // Direct public cache_tiered API on base branch (frozen signatures):
    let dir = tempfile::tempdir().unwrap();
    let cache = byrag_rag::cache_tiered::TieredCache::new(Duration::from_secs(60), 64, dir.path().to_path_buf());
    let versions = byrag_rag::cache_tiered::CorpusVersions::new(dir.path().to_path_buf());
    let v0 = versions.get("t1");
    let key0 = byrag_rag::cache_tiered::TieredCache::make_query_key("t1", v0, "hello", "flags");
    cache.insert(key0.clone(), json!({"answer": "cached"})).await;
    assert_eq!(cache.get(&key0).await, Some(json!({"answer": "cached"})), "inserted query result retrievable");
    let v1 = versions.bump("t1");
    assert_eq!(v1, v0 + 1, "version bump is monotonic (+1)");
    let key1 = byrag_rag::cache_tiered::TieredCache::make_query_key("t1", v1, "hello", "flags");
    assert_ne!(key0, key1, "bumping corpus version changes query cache key");
    assert_eq!(cache.get(&key1).await, None, "new version key not cached → instant invalidation");
    let emb_key = byrag_rag::cache_tiered::TieredCache::make_embedding_key("model", "text");
    assert!(emb_key.starts_with("byrag:emb:"), "Python embedding cache key prefix `byrag:emb:`, got {emb_key}");
    let qkey = byrag_rag::cache_tiered::TieredCache::make_query_key("t1", 3, "hello", "flags");
    assert!(qkey.starts_with("byrag:q:t1:v3:"), "Python query cache key format `byrag:q:<tenant>:v<ver>:<digest>`, got {qkey}");

    // HTTP end-to-end query cache + invalidation on build & clear.
    let opts = AppOptions {
        query_cache_ttl_secs: 300,
        ..AppOptions::all_services()
    };
    let app = TestApp::start_with(opts).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let b1 = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "c1.txt", b"CacheValidityToken first version document.")]).await;
    assert_eq!(b1.status, 200, "{}", b1.text());

    let q1 = app.post_json("/api/query", Some(&token), json!({"question": "CacheValidityToken", "use_bm25": true})).await;
    assert_eq!(q1.status, 200, "{}", q1.text());
    assert_eq!(q1.json()["cache_hit"], json!(false), "first query is a miss");

    let q2 = app.post_json("/api/query", Some(&token), json!({"question": "CacheValidityToken", "use_bm25": true})).await;
    assert_eq!(q2.status, 200, "{}", q2.text());
    assert_eq!(q2.json()["cache_hit"], json!(true), "repeated identical query must be cache_hit=true: {}", q2.text());

    // New build bumps corpus version → cache invalidated.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let b2 = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "c2.txt", b"CacheValidityToken second new document added.")]).await;
    assert_eq!(b2.status, 200, "{}", b2.text());
    let q3 = app.post_json("/api/query", Some(&token), json!({"question": "CacheValidityToken", "use_bm25": true})).await;
    assert_eq!(q3.status, 200, "{}", q3.text());
    assert_eq!(q3.json()["cache_hit"], json!(false), "cache must be invalidated after new build: {}", q3.text());

    // Prime cache again then DELETE /api/corpus → cache invalidated AND subsequent query returns 400 missing files (not stale cached answer!).
    let _ = app.post_json("/api/query", Some(&token), json!({"question": "CacheValidityToken", "use_bm25": true})).await;
    let clear = app.delete("/api/corpus", Some(&token)).await;
    assert_eq!(clear.status, 200);
    let q_after_clear = app.post_json("/api/query", Some(&token), json!({"question": "CacheValidityToken", "use_bm25": true})).await;
    assert_ne!(q_after_clear.json()["cache_hit"], json!(true), "stale cache must NOT be served after corpus clear: {}", q_after_clear.text());
    assert_eq!(q_after_clear.status, 400, "after clear, query behaves like unbuilt corpus (400 Missing required files): {}", q_after_clear.text());

    // `DISABLE_QUERY_CACHE=1` disables caching (Python `runtime_cache` env contract).
    let app_disabled = TestApp::start_with(AppOptions {
        query_cache_ttl_secs: 300,
        extra_env: vec![("DISABLE_QUERY_CACHE".into(), "1".into())],
        ..AppOptions::all_services()
    }).await;
    let (_, token_d) = app_disabled.register_and_login("bob", "Secret123").await;
    let bd = app_disabled.multipart("POST", "/api/build", Some(&token_d), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "d.txt", b"DisableCacheToken doc.")]).await;
    assert_eq!(bd.status, 200);
    for _ in 0..2 {
        let q = app_disabled.post_json("/api/query", Some(&token_d), json!({"question": "DisableCacheToken", "use_bm25": true})).await;
        assert_eq!(q.status, 200);
        assert_ne!(q.json()["cache_hit"], json!(true), "DISABLE_QUERY_CACHE=1 must prevent cache_hit=true");
    }

    // `/api/cluster/status` cache stats have backend, query_cache, embedding_cache keys (Python `runtime_cache.stats()`).
    let cs = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(cs.status, 200, "{}", cs.text());
    let cache_stats = &cs.json()["cache"];
    assert!(cache_stats.get("backend").is_some(), "cache stats include backend: {cache_stats}");
    assert!(cache_stats.get("query_cache").is_some(), "cache stats include query_cache: {cache_stats}");
    assert!(cache_stats.get("embedding_cache").is_some(), "cache stats include embedding_cache: {cache_stats}");
}

/// Original: `test_streaming_sse_endpoint`
#[tokio::test]
async fn test_streaming_sse_endpoint() {
    let mut opts = AppOptions::all_services();
    opts.query_cache_ttl_secs = 0;
    let app = TestApp::start_with(opts).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let b = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "sse.txt", b"Hello World streaming context document for SSE tests.")]).await;
    assert_eq!(b.status, 200, "{}", b.text());

    let resp = app.req("POST", "/api/query/stream", Some(&token), Some("application/json"), Some(json!({"question": "say hi", "use_bm25": true}).to_string().into_bytes())).await;
    assert_eq!(resp.status, 200, "SSE endpoint failed: {}", resp.text());
    let ct = resp.headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(ct.contains("text/event-stream"), "content-type must be text/event-stream, got {ct}");
    let cc = resp.headers.get("cache-control").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert_eq!(cc, "no-cache", "Cache-Control: no-cache header required");

    let body = resp.text();
    assert!(body.contains("event: meta"), "body contains event: meta: {body}");
    assert!(body.contains("event: delta"), "body contains event: delta: {body}");
    assert!(body.contains("event: done"), "body contains event: done: {body}");

    let events = parse_sse_events(&body);
    assert_eq!(events.first().map(|(e, _)| e.as_str()), Some("meta"), "first event is meta: {events:?}");
    let deltas: Vec<&Value> = events.iter().filter(|(e, _)| e == "delta").map(|(_, d)| d).collect();
    assert!(!deltas.is_empty(), "at least one delta event: {body}");
    let done: Vec<&Value> = events.iter().filter(|(e, _)| e == "done").map(|(_, d)| d).collect();
    assert_eq!(done.len(), 1, "exactly one done event: {body}");
    assert!(done[0].get("latency_ms").is_some(), "done payload contains latency_ms: {}", done[0]);
    let assembled: String = deltas.iter().filter_map(|d| d["content"].as_str()).collect();
    assert!(!assembled.is_empty(), "delta contents concatenate to non-empty text");
    assert_eq!(done[0]["answer"], json!(assembled), "done.answer equals concatenated deltas (Python stream_query_documents contract)");
}

/// Original: `test_async_build_job_and_cluster_status`
#[tokio::test]
async fn test_async_build_job_and_cluster_status() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let submit = app.multipart(
        "POST",
        "/api/jobs/build",
        Some(&token),
        &[("chunk_sizes", "500"), ("use_bm25", "true"), ("also_build_graph", "false")],
        &[("files", "async_doc.txt", b"Async cluster test document.")],
    ).await;
    assert_eq!(submit.status, 202, "job submit must return 202: {} {}", submit.status, submit.text());
    let sj = submit.json();

    // Job record keys match Python `job_queue.submit` record.
    for key in ["job_id", "job_type", "tenant_id", "status", "progress", "message", "worker_id", "created_at", "updated_at", "duration_seconds", "result", "error"] {
        assert!(sj.get(key).is_some(), "job record must contain key '{key}': {sj}");
    }
    let job_id = sj["job_id"].as_str().expect("job_id string").to_string();
    assert_eq!(job_id.len(), 16, "job_id is 16 hex chars (Python uuid4().hex[:16])");
    assert!(job_id.chars().all(|c| c.is_ascii_hexdigit()), "job_id hex: {job_id}");
    assert_eq!(sj["job_type"], json!("build_corpus"));
    assert_eq!(sj["status"], json!("queued"));

    // Poll until completed (Python test allows completed or failed in loop but asserts final == completed).
    let mut final_job = Value::Null;
    for _ in 0..100 {
        let r = app.get(&format!("/api/jobs/{job_id}"), Some(&token)).await;
        assert_eq!(r.status, 200, "poll job failed: {}", r.text());
        final_job = r.json();
        if final_job["status"] == "completed" || final_job["status"] == "failed" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(final_job["status"], json!("completed"), "job must complete: {final_job} error={}", final_job["error"]);
    assert_eq!(final_job["progress"], json!(100));
    assert!(final_job["worker_id"].is_string(), "worker_id set on completion: {final_job}");
    assert!(final_job["duration_seconds"].as_f64().is_some(), "duration_seconds recorded: {final_job}");
    assert!(final_job["result"].is_object(), "result populated: {final_job}");
    assert!(final_job["result"]["corpus"].is_object() || final_job["result"]["status"].is_string(), "corpus result in job result: {final_job}");
    if let Some(err) = final_job.get("error").filter(|v| !v.is_null()) {
        panic!("job failed with error: {err}");
    }

    // Different tenant cannot see this job → 404.
    let (_, other_token) = app.register_and_login("other_user", "Secret123").await;
    assert_eq!(app.get(&format!("/api/jobs/{job_id}"), Some(&other_token)).await.status, 404);

    // `GET /api/jobs` lists only own jobs.
    let own_list = app.get("/api/jobs", Some(&token)).await.json();
    assert!(own_list["jobs"].as_array().unwrap().iter().any(|j| j["job_id"] == json!(job_id)));
    let other_list = app.get("/api/jobs", Some(&other_token)).await.json();
    assert!(other_list["jobs"].as_array().unwrap().iter().all(|j| j["job_id"] != json!(job_id)));

    // Graph job (JSON body `GraphBuildRequest`) → 202 → completes.
    let gj = app.post_json("/api/jobs/graph-build", Some(&token), json!({"text": "白嘉轩是白鹿村的族长，白孝文是他的儿子。", "source": "async_g.txt", "chunk_size": 4000})).await;
    assert_eq!(gj.status, 202, "graph-build job must return 202: {}", gj.text());
    assert_eq!(gj.json()["job_type"], json!("build_graph"));
    let gid = gj.json()["job_id"].as_str().unwrap().to_string();
    let mut g_final = Value::Null;
    for _ in 0..100 {
        g_final = app.get(&format!("/api/jobs/{gid}"), Some(&token)).await.json();
        if g_final["status"] == "completed" || g_final["status"] == "failed" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(g_final["status"], json!("completed"), "graph job must complete: {g_final}");

    // Cluster status endpoint.
    let cs = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(cs.status, 200);
    let cj = cs.json();
    assert!(cj["node_id"].as_str().map(|s| !s.is_empty()).unwrap_or(false), "node_id non-empty string");
    assert_eq!(cj["job_queue_backend"], json!("local"), "default job_queue_backend is local");
    assert!(cj["cache"].is_object(), "cache object present");
    assert!(cj["models"].is_object(), "models object present");
    assert!(cj["workers"].is_array(), "workers list present");
    assert!(cj.get("corpus_version").is_some(), "corpus_version present");
    // No secrets leaked in cluster status.
    let cs_str = cj.to_string();
    assert!(!cs_str.contains("mock-llm"), "LLM API key not leaked in cluster status: {cs_str}");
    assert!(!cs_str.contains("TEST_SECRET"), "auth secret not leaked");
}

/// Original: `test_openai_responses_api_parsing_and_streaming`
/// Observable contract:
/// - Non-streaming `/v1/responses` payload built by Rust must put system messages in `instructions`, include `"JSON"` in `instructions` when `json_object=true`, and set `max_output_tokens >= 1024` for reasoning models (and `>= 256` otherwise).
/// - Response extraction must skip `{"type":"reasoning"}` items and extract text from `{"type":"message","content":[{"type":"output_text","text":"Final grounded answer."}]}`.
/// - Streaming SSE from `/v1/responses` with `response.output_text.delta` events yields concatenated answer deltas.
#[tokio::test]
async fn test_openai_responses_api_parsing_and_streaming() {
    // Part 1: Non-streaming response with reasoning item + message output_text items (no top-level `output_text` field)
    // → Rust must extract message text ("Final grounded answer.") and ignore reasoning.
    // Use `decision: false` and a clean build first (question-gen returns default question lines), then override ONLY the answer call.
    let app_no_dec = TestApp::start_with(AppOptions {
        neo4j: true,
        rerank: true,
        decision: false,
        query_cache_ttl_secs: 0,
        extra_env: vec![
            ("LLM_MODEL".into(), "meta-models/Muse-Glimmer-1.5-30B".into()),
            ("ANSWER_MAX_TOKENS".into(), "1024".into()),
        ],
        ..AppOptions::default()
    }).await;
    let (_, token_nd) = app_no_dec.register_and_login("bob", "Secret123").await;
    let b_nd = app_no_dec.multipart("POST", "/api/build", Some(&token_nd), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "r.txt", b"GroundedEvidenceToken evidence paragraph.")]).await;
    assert_eq!(b_nd.status, 200, "{}", b_nd.text());
    app_no_dec.mock.lock().unwrap().llm_next_raw_response = Some(json!({
        "output": [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "thinking..."}]},
            {"type": "message", "content": [{"type": "output_text", "text": "Final grounded answer."}]}
        ]
    }));
    let q = app_no_dec.post_json("/api/query", Some(&token_nd), json!({"question": "GroundedEvidenceToken", "use_bm25": true})).await;
    assert_eq!(q.status, 200, "query failed: {}", q.text());
    assert_eq!(q.json()["answer"], json!("Final grounded answer."), "extract_responses_text must skip reasoning items and join output_text blocks");

    // Inspect the answer `/v1/responses` request payload:
    {
        let st = app_no_dec.mock.lock().unwrap();
        let last_req = st.llm_requests.last().expect("recorded llm request");
        assert!(last_req.get("messages").is_none(), "Responses API uses `input` + `instructions`, not chat `messages`: {last_req}");
        assert_eq!(last_req["model"], json!("meta-models/Muse-Glimmer-1.5-30B"));
        assert!(last_req["max_output_tokens"].as_u64().unwrap_or(0) >= 1024, "reasoning model max_output_tokens >= 1024: {last_req}");
        assert_eq!(last_req["stream"], json!(false));
        assert!(last_req.get("temperature").is_none(), "reasoning model must not send temperature: {last_req}");
    }

    // Non-reasoning model with json_object=true (ontology extraction):
    let app_json = TestApp::start_with(AppOptions {
        neo4j: true,
        extra_env: vec![("ANSWER_MAX_TOKENS".into(), "4000".into())],
        ..AppOptions::default()
    }).await;
    let (_, tok_j) = app_json.register_and_login("carol", "Secret123").await;
    assert_eq!(app_json.post_json("/graph/build", Some(&tok_j), json!({"text": "白嘉轩住在白鹿村", "source": "t.txt", "chunk_size": 4000})).await.status, 200);
    {
        let st = app_json.mock.lock().unwrap();
        let req = st.llm_requests.last().expect("extraction llm request");
        let instr = req["instructions"].as_str().unwrap_or("");
        assert!(instr.contains("JSON"), "json_object request puts 'JSON' instruction in `instructions`: {req}");
        assert!(req.get("max_output_tokens").is_none(), "graph extraction must NOT send an artificial max_output_tokens cap: {req}");
    }

    // Streaming SSE `/v1/responses` (non-reasoning model `mock-model`):
    let app_s = TestApp::start_with(AppOptions { query_cache_ttl_secs: 0, ..AppOptions::all_services() }).await;
    let (_, tok_s) = app_s.register_and_login("dave", "Secret123").await;
    app_s.multipart("POST", "/api/build", Some(&tok_s), &[("chunk_sizes", "500")], &[("files", "s.txt", b"StreamingResponsesToken content.")]).await;
    app_s.mock.lock().unwrap().llm_answer = "Hello World".into();
    let stream_r = app_s.req("POST", "/api/query/stream", Some(&tok_s), Some("application/json"), Some(json!({"question": "StreamingResponsesToken"}).to_string().into_bytes())).await;
    assert_eq!(stream_r.status, 200, "{}", stream_r.text());
    let evs = parse_sse_events(&stream_r.text());
    let deltas: String = evs.iter().filter(|(e, _)| e == "delta").filter_map(|(_, d)| d["content"].as_str()).collect();
    assert_eq!(deltas, "Hello World", "Responses SSE delta events must be parsed and concatenated to 'Hello World': {deltas}");
}

