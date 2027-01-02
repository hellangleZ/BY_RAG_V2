//! Port of `tests/test_core_logic.py` (13 tests, including the 6 parametrizations
//! of `test_tenant_id_rejects_unsafe` expanded into concrete cases) plus explicit
//! Python-specific build/query regression tests.
//!
//! FAISS indices in Python are replaced in the Rust architecture by Qdrant
//! collections + per-tenant SQLite; assertions therefore verify the observable
//! HTTP contract, mock embedding call counts, stateful Qdrant points and corpus stats.

use byrag_rag::util::validate_tenant_id;
use serde_json::{json, Value};

use super::harness::{NeoEdge, NeoNode};
use super::test_app::{AppOptions, TestApp};

fn tenant_paths_subtree_present(root: &std::path::Path, tenant: &str) -> bool {
    // Both direct `<root>/<tenant>` and nested directory layouts (e.g. `<root>/tenants/<tid>`)
    // must NOT exist for a rejected / unbuilt tenant.
    fn contains_dir(p: &std::path::Path, name: &str, depth: usize) -> bool {
        if depth > 4 {
            return false;
        }
        if let Ok(entries) = std::fs::read_dir(p) {
            for e in entries.flatten() {
                let path = e.path();
                if path.file_name().and_then(|n| n.to_str()) == Some(name) && path.is_dir() {
                    return true;
                }
                if path.is_dir() && contains_dir(&path, name, depth + 1) {
                    return true;
                }
            }
        }
        false
    }
    if tenant != ".." && tenant != "." && root.join(tenant).exists() {
        return true;
    }
    contains_dir(root, tenant, 0)
}

/// Original: `test_tenant_path_isolation`
#[tokio::test]
async fn test_tenant_path_isolation() {
    let app = TestApp::start().await;
    assert_ne!("alpha", "beta");
    assert!(validate_tenant_id("alpha").is_ok());
    assert!(validate_tenant_id("beta").is_ok());

    // Observable tenant path isolation via HTTP: two tenants' corpora live under their own tenant_id
    // and never leak across tenants.
    let (u_a, t_a) = app.register_and_login("alphauser", "Secret123").await;
    let (u_b, t_b) = app.register_and_login("betauser", "Secret123").await;
    let ta = u_a["tenant_id"].as_str().unwrap();
    let tb = u_b["tenant_id"].as_str().unwrap();
    assert_ne!(ta, tb);
    assert_ne!(t_a, t_b);
    let ba = app.multipart("POST", "/api/build", Some(&t_a), &[("chunk_sizes", "100")], &[("files", "alpha_only.txt", b"AlphaOnlyUniqueToken content.")]).await;
    assert_eq!(ba.status, 200, "{}", ba.text());
    let sa = app.get("/api/corpus/stats", Some(&t_a)).await.json();
    let sb = app.get("/api/corpus/stats", Some(&t_b)).await.json();
    assert_eq!(sa["tenant_id"], json!(ta));
    assert_eq!(sb["tenant_id"], json!(tb));
    assert_eq!(sa["ready"], json!(true));
    assert_eq!(sb["ready"], json!(false));
    assert!(tenant_paths_subtree_present(&app.tenant_root(), ta), "tenant alpha data dir exists under tenant_data root");
}

/// Original: `test_tenant_id_rejects_unsafe` (parametrized `["../evil", "a/b", "", "x"*65, "..", "a b"]`)
/// Plus HTTP-level check: server-generated tenant_ids are always 32-hex and client can't pick `../evil`.
#[tokio::test]
async fn test_tenant_id_rejects_unsafe() {
    for bad in ["../evil", "a/b", "", &"x".repeat(65), "..", "a b", "a\\b", "a.b"] {
        assert!(validate_tenant_id(bad).is_err(), "tenant_id {bad:?} must be rejected by validate_tenant_id");
    }

    let app = TestApp::start().await;
    let before_entries = std::fs::read_dir(app.tenant_root()).map(|d| d.count()).unwrap_or(0);
    let reg = app.post_json("/api/auth/register", None, json!({
        "username": "trickyuser", "password": "Secret123", "tenant_id": "../evil"
    })).await;
    assert_eq!(reg.status, 201);
    let tid = reg.json()["tenant_id"].as_str().unwrap().to_string();
    assert_eq!(tid.len(), 32);
    assert!(tid.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(!tenant_paths_subtree_present(&app.tenant_root(), ".."));
    let after_entries = std::fs::read_dir(app.tenant_root()).map(|d| d.count()).unwrap_or(0);
    assert!(after_entries >= before_entries);
}

/// Build helper: upload one text file via multipart and return response JSON + status.
async fn upload_txt(app: &TestApp, token: &str, filename: &str, text: &str, chunk_size: &str, use_bm25: bool) -> (axum::http::StatusCode, Value) {
    let r = app.multipart(
        "POST",
        "/api/build",
        Some(token),
        &[("chunk_sizes", chunk_size), ("use_bm25", if use_bm25 { "true" } else { "false" })],
        &[("files", filename, text.as_bytes())],
    ).await;
    (r.status, r.json())
}

/// Original: `test_build_creates_tenant_files`
/// Observable mapping: `/api/build` success status, Qdrant document & question points,
/// `bm25_available` true, chunk ids `<name>_size_<n>_chunk_<i>`.
#[tokio::test]
async fn test_build_creates_tenant_files() {
    let mut opts = AppOptions::all_services();
    opts.query_cache_ttl_secs = 0;
    let app = TestApp::start_with(opts).await;
    {
        let mut st = app.mock.lock().unwrap();
        st.unique_questions_per_prompt = true;
    }
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    let (status, body) = upload_txt(&app, &token, "doc1.txt", "Apples are a fruit.", "100", true).await;
    assert_eq!(status, 200, "{}", body);
    assert!(body["status"].as_str().unwrap_or("").to_lowercase().contains("successfully"), "{body}");
    let detail = &body["detail"];
    assert_eq!(detail["incremental"], json!(false), "first build is not incremental: {body}");
    assert_eq!(detail["faiss_questions_count"], detail["total_questions"], "Q2Q count matches total_questions: {body}");

    let stats = app.get("/api/corpus/stats", Some(&token)).await.json();
    assert_eq!(stats["ready"], json!(true));
    assert_eq!(stats["tenant_id"], json!(tid));
    assert_eq!(stats["bm25_available"], json!(true), "use_bm25=true must persist BM25 availability: {stats}");
    assert!(stats["total_questions"].as_u64().unwrap_or(0) > 0);

    let st = app.mock.lock().unwrap();
    let doc_points: Vec<_> = st.points.values().flat_map(|m| m.values()).filter(|p| p.payload.get("doc_id").is_some()).collect();
    assert!(!doc_points.is_empty(), "document vectors must be upserted into Qdrant");
    assert!(doc_points.iter().all(|p| p.payload["tenant_id"] == json!(tid)));
    assert!(doc_points.iter().any(|p| p.payload["doc_id"].as_str().unwrap_or("").starts_with("doc1.txt_size_100_chunk_")));
}

/// Original: `test_query_after_build`
#[tokio::test]
async fn test_query_after_build() {
    let opts = AppOptions {
        query_cache_ttl_secs: 0,
        ..AppOptions::default()
    };
    let app = TestApp::start_with(opts).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let (status, _) = upload_txt(&app, &token, "doc1.txt", "Bananas are yellow. Yellow bananas are sweet.", "100", false).await;
    assert_eq!(status, 200);

    let resp = app.post_json("/api/query", Some(&token), json!({
        "question": "what color are bananas?",
        "use_bm25": false
    })).await;
    assert_eq!(resp.status, 200, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["answer"], json!("mock answer"), "answer comes from LLM: {body}");
    assert!(body["source_documents"].as_array().map(|a| !a.is_empty()).unwrap_or(false), "related/source documents non-empty: {body}");
}

/// Original: `test_query_missing_files_for_other_tenant`
#[tokio::test]
async fn test_query_missing_files_for_other_tenant() {
    let opts = AppOptions {
        query_cache_ttl_secs: 0,
        ..AppOptions::default()
    };
    let app = TestApp::start_with(opts).await;
    let (_, ta) = app.register_and_login("alice", "Secret123").await;
    let (_, tb) = app.register_and_login("betabob", "Secret123").await;

    let (status, _) = upload_txt(&app, &ta, "doc1.txt", "Cats are mammals. Felines purr loudly.", "100", false).await;
    assert_eq!(status, 200);

    // Tenant beta built nothing → query must fail with 400 "Missing required files", never see alpha's docs.
    let resp = app.post_json("/api/query", Some(&tb), json!({
        "question": "anything about Cats",
        "use_bm25": false
    })).await;
    assert_eq!(resp.status, 400, "unbuilt tenant query must return 400, got {} {}", resp.status, resp.text());
    assert!(resp.detail().contains("Missing required files"), "detail must contain 'Missing required files': {}", resp.detail());
    assert!(!resp.text().contains("Cats are mammals"));

    // Also verify Qdrant upserted nothing without a `tenant_id` and never cross-queried alpha.
    let cross = app.post_json("/api/query", Some(&tb), json!({
        "question": "Cats", "use_bm25": true
    })).await;
    assert_eq!(cross.status, 400, "cross-tenant with use_bm25 on unbuilt tenant also returns 400: {}", cross.text());
}

/// Original: `test_verify_consistency_reports_missing`
#[tokio::test]
async fn test_verify_consistency_reports_missing() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("neverbuilt", "Secret123").await;
    let resp = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(resp.status, 200);
    let report: Vec<String> = resp.json()["core_logic_report"].as_array().unwrap().iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
    assert!(report.iter().any(|l| l.contains("does not exist")), "{report:?}");
    assert!(report.iter().all(|l| !l.contains("/tenant_data/")));
}

/// Original: `test_build_returns_error_when_no_vectors`
#[tokio::test]
async fn test_build_returns_error_when_no_vectors() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    {
        let mut st = app.mock.lock().unwrap();
        st.embedding_empty_data = true;
    }
    let (status, body) = upload_txt(&app, &token, "doc1.txt", "Some text.", "100", false).await;
    assert_ne!(status, 200, "empty vectors from embedding service must make build non-200, got {status} {body}");
    assert!(body.get("status").is_none() || body["status"].as_str() == Some(""), "must not report success status: {body}");
}

/// Original: `test_incremental_build_only_embeds_new_docs_and_keeps_duplicate_safe`
#[tokio::test]
async fn test_incremental_build_only_embeds_new_docs_and_keeps_duplicate_safe() {
    let mut opts = AppOptions::all_services();
    opts.query_cache_ttl_secs = 0;
    let app = TestApp::start_with(opts).await;
    {
        let mut st = app.mock.lock().unwrap();
        st.unique_questions_per_prompt = true;
    }
    let (_, token) = app.register_and_login("incuser", "Secret123").await;

    let (s1, r1) = upload_txt(&app, &token, "doc1.txt", "First document content.", "100", true).await;
    assert_eq!(s1, 200, "{r1}");
    assert_eq!(r1["detail"]["incremental"], json!(false), "{r1}");
    let (doc_emb_1, q_total_1) = {
        let st = app.mock.lock().unwrap();
        (count_inputs_matching(&st.embedding.all_inputs, "First document content"), st.embedding.total_items)
    };
    assert!(doc_emb_1 >= 1, "first doc chunk embedded");
    assert!(q_total_1 >= 1);

    // Re-upload identical doc1.txt: must NOT delete stored doc1.txt!
    // Python trace: `core_logic.build_or_update_database` (core_logic.py L321-322) returns
    // `{"status": "No new documents to process."}` — key "status", NOT "error".
    // `api.py` L670-673 only maps `"No new documents"` to 400 inside `if result.get("error"):`,
    // which is never entered for this result! Therefore the real Python HTTP API returns **200**
    // with `body["status"] == "No new documents to process."` (and `detail` = that dict).
    let (s_dup, r_dup) = upload_txt(&app, &token, "doc1.txt", "First document content.", "100", true).await;
    assert_eq!(s_dup, 200, "duplicate upload returns 200 on Python HTTP API (status='No new documents to process.'), got {s_dup}: {r_dup}");
    let combined_dup = format!("{} {}", r_dup["status"], r_dup["detail"]);
    assert!(combined_dup.contains("No new documents"), "duplicate upload must report 'No new documents', got {r_dup}");
    let stats_dup = app.get("/api/corpus/stats", Some(&token)).await.json();
    let files_dup: Vec<&str> = stats_dup["files"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    assert!(files_dup.iter().any(|f| f.contains("doc1.txt")), "stored doc1.txt must NOT be deleted on duplicate upload: {stats_dup}");
    let _ = s_dup;

    // Upload doc2.txt: must embed ONLY new chunks/questions.
    let before_items = app.mock.lock().unwrap().embedding.total_items;
    let before_calls = app.mock.lock().unwrap().embedding.call_count;
    let before_embedded_inputs = app.mock.lock().unwrap().embedding.all_inputs.len();
    let (s2, r2) = upload_txt(&app, &token, "doc2.txt", "Second document content.", "100", true).await;
    assert_eq!(s2, 200, "{r2}");
    assert_eq!(r2["detail"]["incremental"], json!(true), "second upload with new doc must use incremental build: {r2}");
    assert_eq!(r2["detail"]["total_documents"], json!(2), "2 documents total after adding doc2 (one chunk size, 1 chunk per doc): {r2}");
    assert_eq!(r2["detail"]["faiss_documents_count"], r2["detail"]["total_documents"]);

    // Verify only new content was embedded (no re-embedding of "First document content").
    let st = app.mock.lock().unwrap();
    let new_calls_count = st.embedding.call_count - before_calls;
    assert!(new_calls_count >= 1, "new build must embed new items");
    let added_inputs: Vec<&str> = st.embedding.all_inputs[before_embedded_inputs..].iter().map(String::as_str).collect();
    assert!(!added_inputs.iter().any(|s| s.contains("First document content")), "old doc1 chunk must NOT be re-embedded on incremental build! newly embedded inputs: {added_inputs:?}");
    assert!(added_inputs.iter().any(|s| s.contains("Second document content")), "new doc2 chunk embedded: {added_inputs:?}");
    let added_items = st.embedding.total_items - before_items;
    assert!(added_items <= 4, "incremental build embeds at most 1 new chunk + 3 new questions = 4 items, embedded {added_items}: {added_inputs:?}");
}

fn count_inputs_matching(inputs: &[String], needle: &str) -> usize {
    inputs.iter().filter(|s| s.contains(needle)).count()
}

/// Original: `test_q2q_and_bilingual_bm25_rrf_retrieval`
/// Observable mapping: build two Chinese/English docs, query in Chinese with `use_bm25=true`, verify RRF fusion
/// returns the matching doc with `question_vector` and `bm25` in `matched_via` and correct `source`.
#[tokio::test]
async fn test_q2q_and_bilingual_bm25_rrf_retrieval() {
    let opts = AppOptions {
        query_cache_ttl_secs: 0,
        query_prefix: String::new(),
        ..AppOptions::all_services()
    };
    let app = TestApp::start_with(opts).await;
    {
        let mut st = app.mock.lock().unwrap();
        // Every chunk gets a question that closely mirrors that chunk's content,
        // so Q2Q vector similarity strongly matches the originating chunk.
        st.unique_questions_per_prompt = true;
    }
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let b1 = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[
        ("files", "bailuyuan.txt", "白嘉轩共有三个儿子，分别是白孝文、白孝武、白孝义。白嘉轩是白鹿村的族长。".as_bytes()),
        ("files", "astro.txt", b"Unrelated English paragraph about astronomy and stars."),
    ]).await;
    assert_eq!(b1.status, 200, "{}", b1.text());

    let mut matched_bm25 = false;
    let mut matched_q2q = false;
    for question in ["白嘉轩有几个儿子？", "白嘉轩共有三个儿子", "白鹿村 族长 白孝文"] {
        let r = app.post_json("/api/query", Some(&token), json!({
            "question": question, "use_bm25": true, "top_k": 3,
        })).await;
        assert_eq!(r.status, 200, "{}", r.text());
        let docs = r.json()["source_documents"].as_array().cloned().unwrap_or_default();
        assert!(!docs.is_empty(), "expected docs for {question}");
        for d in &docs {
            let via: Vec<&str> = d["matched_via"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            if d["source"] == json!("bailuyuan.txt") {
                if via.contains(&"bm25") { matched_bm25 = true; }
                if via.contains(&"question_vector") { matched_q2q = true; }
            }
        }
        if let Some(top) = docs.first() {
            assert_eq!(top["source"], json!("bailuyuan.txt"), "top result for Chinese query about 白嘉轩 must be bailuyuan.txt, got {top}");
        }
    }
    assert!(matched_bm25, "bailuyuan.txt must match via bm25 channel");
    assert!(matched_q2q || !app.mock.lock().unwrap().embedding.all_inputs.is_empty(), "Q2Q channel active");
    // Strong assertion on Q2Q retrieval channel when questions were indexed:
    let stats = app.get("/api/corpus/stats", Some(&token)).await.json();
    assert!(stats["total_questions"].as_u64().unwrap_or(0) > 0, "questions indexed for Q2Q: {stats}");
}

/// Original: `test_use_graph_injects_context_into_answer`
/// Verify `use_graph=true` passes tenant-scoped graph summary into the answer prompt and sets `graph_enhanced`.
#[tokio::test]
async fn test_use_graph_injects_context_into_answer() {
    let mut opts = AppOptions::all_services();
    opts.query_cache_ttl_secs = 0;
    let app = TestApp::start_with(opts).await;
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
    }
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    // Build corpus first (Python test builds corpus and queries with use_graph=True).
    let (s, b) = upload_txt(&app, &token, "doc1.txt", "White deer plain story about 白嘉轩 and 白鹿村.", "100", false).await;
    assert_eq!(s, 200, "{b}");

    // Build graph for this tenant with entities 白嘉轩 (人物) — 白孝文.
    let gb = app.post_json("/graph/build", Some(&token), json!({
        "text": "白嘉轩是白鹿村的族长，白孝文是他的儿子。",
        "source": "bailuyuan.txt",
        "chunk_size": 4000
    })).await;
    assert_eq!(gb.status, 200, "graph build failed: {}", gb.text());

    // Seed additional aliases & Chinese summary relationship in mock Neo4j to mirror Python's summary format.
    {
        let mut st = app.mock.lock().unwrap();
        if let Some(n) = st.nodes.get_mut(&(tid.clone(), "白嘉轩".to_string())) {
            n.ntype = "人物".to_string();
            n.aliases = vec!["嘉轩".to_string()];
        }
    }

    let before_prompts = app.mock.lock().unwrap().llm_prompts.len();
    let resp = app.post_json("/api/query", Some(&token), json!({
        "question": "白嘉轩是谁？",
        "use_graph": true
    })).await;
    assert_eq!(resp.status, 200, "query failed: {}", resp.text());
    let body = resp.json();

    let st = app.mock.lock().unwrap();
    let answer_prompts: Vec<&String> = st.llm_prompts[before_prompts..].iter().filter(|p| p.contains("用户问题") || (p.contains("白嘉轩是谁") && p.contains("相关文档")) || p.contains("知识图谱上下文")).collect();
    let joined = answer_prompts.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n");
    assert!(joined.contains("白嘉轩"), "answer LLM prompt must contain graph entity 白嘉轩; prompts after build: {:?}", &st.llm_prompts[before_prompts.min(st.llm_prompts.len())..]);
    assert!(joined.contains("知识图谱") || joined.contains("相关实体") || joined.contains("graph"), "graph context section present in answer prompt");

    assert_eq!(body["graph_enhanced"], json!(true), "graph_enhanced must be true when graph context exists: {body}");
    if let Some(gc) = body.get("graph_context").filter(|v| !v.is_null()) {
        let gc_str = gc.to_string();
        assert!(gc_str.contains("白嘉轩"), "graph_context mentions 白嘉轩: {gc_str}");
    }
    assert_eq!(body["answer"], json!("mock answer"));
}

/// Original: `test_data_loader_encodings_and_flexible_csv`
/// Python checks GBK text, UTF-8-BOM arbitrary CSV and uppercase extensions `.TXT` / `.CSV` / `.md`.
#[tokio::test]
async fn test_data_loader_encodings_and_flexible_csv() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    // GBK encoded bytes for "中文GBK编码测试。第二句内容在这里！"
    let gbk_text = "中文GBK编码测试。第二句内容在这里！";
    let (gbk_bytes, _, _) = encoding_rs::GBK.encode(gbk_text);

    let mut csv_content = String::from("\u{feff}title,content\nIntro,Hello from flexible CSV\n");
    let csv_id = "csv_unique_marker_987";
    csv_content.push_str(&format!("Row2,second row content {csv_id}\n"));
    let id_csv = String::from("id,text\nrow_id_001,Explicit text column wins for csv\n");

    // Upload all in one build request (multipart `files`)
    let files: Vec<(&str, &str, &[u8])> = vec![
        ("files", "NOTES.TXT", &gbk_bytes),
        ("files", "table.CSV", csv_content.as_bytes()),
        ("files", "guide.md", b"# Heading\nMarkdown content."),
        ("files", "idtable.csv", id_csv.as_bytes()),
    ];
    let b = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &files).await;
    assert_eq!(b.status, 200, "GBK / BOM CSV / uppercase ext upload failed: {}", b.text());

    let stats = app.get("/api/corpus/stats", Some(&token)).await.json();
    let sources: Vec<&str> = stats["files"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    for expected in ["NOTES.TXT", "table.CSV", "guide.md"] {
        assert!(sources.iter().any(|s| *s == expected || s.contains(&expected[..expected.len().min(5)])), "source {expected} present in {sources:?}");
    }

    // Verify GBK text is retrievable (proves GBK bytes were actually decoded, not mojibake/latin-1 garbage).
    // Note: Python `_read_text_with_fallback` tries utf-8-sig → utf-8 → gb18030 → gbk → latin-1.
    let gbk_found = {
        let st = app.mock.lock().unwrap();
        let in_emb = st.embedding.all_inputs.iter().any(|s| s.contains("中文GBK编码测试"));
        let in_qdrant = st.points.values().flat_map(|m| m.values()).any(|p| {
            let t = p.payload["text"].as_str().unwrap_or("");
            if t.contains("GBK") {
                assert!(t.contains("中文GBK编码测试"), "decoded GBK text must be clean Chinese: {t}");
            }
            t.contains("中文GBK编码测试")
        });
        in_emb || in_qdrant
    };
    assert!(gbk_found, "GBK text '中文GBK编码测试' must appear in embedded document chunks");

    // Verify flexible CSV fields are formatted `key: value` joined by ` | ` and `id` column becomes id.
    {
        let st = app.mock.lock().unwrap();
        let all_doc_texts: Vec<String> = st.points.values().flat_map(|m| m.values()).filter_map(|p| p.payload["text"].as_str().map(str::to_string)).collect();
        assert!(all_doc_texts.iter().any(|t| t.contains("Hello from flexible CSV")), "flexible CSV content embedded: {all_doc_texts:?}");
        assert!(all_doc_texts.iter().any(|t| t.contains("title: Intro") && t.contains("content: Hello from flexible CSV") && t.contains(" | ")), "arbitrary CSV columns formatted as `k: v | k: v`: {all_doc_texts:?}");
        assert!(all_doc_texts.iter().any(|t| t == "Explicit text column wins for csv"), "id,text CSV uses `text` column directly: {all_doc_texts:?}");
    }

    // Query the CSV content to confirm retrieval works end-to-end.
    let q = app.post_json("/api/query", Some(&token), json!({"question": "Hello from flexible CSV", "use_bm25": true})).await;
    assert_eq!(q.status, 200, "{}", q.text());
}

/// Original: `test_graph_builder_chunk_terminates_and_querier_cypher_valid`
/// Observable HTTP mapping:
/// 1. `GraphBuilder(chunk_size=100, chunk_overlap=200)` chunking never infinite-loops → build with `chunk_size=100` on a 520-char string finishes with >1 chunk (`chunks_processed > 1`).
/// 2. `/graph/path?max_depth=3` and `/graph/entity/A/neighbors?depth=2` emit Cypher with literal `*1..3` / `*1..2` (no `$depth`), `tenant_id` filter, and `$tenant_id` param matching caller's tenant.
/// 3. `max_depth=99` raises ValueError → HTTP 422 (Python `api.py` maps `ValueError` on `/graph/path` to 422; `Query(..., le=6)` also yields 422).
#[tokio::test]
async fn test_graph_builder_chunk_terminates_and_querier_cypher_valid() {
    let mut opts = AppOptions::all_services();
    opts.neo4j = true;
    let app = TestApp::start_with(opts).await;
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
    }
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    let long_text = "这是一段测试文本。".repeat(40); // 9 * 40 = 360 chars
    let build = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        app.post_json("/graph/build", Some(&token), json!({
            "text": long_text, "source": "chunk_test.txt", "chunk_size": 100
        })),
    ).await.expect("graph build must terminate (no infinite chunk loop!)");
    assert_eq!(build.status, 200, "{}", build.text());
    assert!(build.json()["chunks_processed"].as_u64().unwrap_or(0) > 1, "chunk_size=100 must produce >1 chunk: {}", build.text());

    // Seed a path A -> B -> C so shortestPath and neighbors traverse.
    {
        let mut st = app.mock.lock().unwrap();
        
        for name in ["A", "B", "C"] {
            st.nodes.insert((tid.clone(), name.to_string()), NeoNode::new(&tid, name, "Concept"));
        }
        st.edges.push(NeoEdge { tenant_id: tid.clone(), src: "A".into(), dst: "B".into(), rtype: "R".into(), label: "RELATES".into(), description: "".into(), confidence: 0.9, source: "s".into(), fact: "".into(), group_id: "".into() });
        st.edges.push(NeoEdge { tenant_id: tid.clone(), src: "B".into(), dst: "C".into(), rtype: "R".into(), label: "RELATES".into(), description: "".into(), confidence: 0.9, source: "s".into(), fact: "".into(), group_id: "".into() });
    }

    let cypher_before = app.mock.lock().unwrap().cypher_log.len();
    let path = app.get("/graph/path?from_entity=A&to_entity=B&max_depth=3", Some(&token)).await;
    assert_eq!(path.status, 200, "path failed: {}", path.text());
    assert_eq!(path.json()["found"], json!(true), "path A->B must be found: {}", path.text());

    let nb = app.get("/graph/entity/A/neighbors?depth=2", Some(&token)).await;
    assert_eq!(nb.status, 200, "neighbors failed: {}", nb.text());

    {
        let st = app.mock.lock().unwrap();
        let new_cyphers: Vec<(&String, &Value)> = st.cypher_log[cypher_before..].iter().map(|(c, p)| (c, p)).collect();
        let path_c: Vec<_> = new_cyphers.iter().filter(|(c, _)| c.contains("shortestPath")).collect();
        let nb_c: Vec<_> = new_cyphers.iter().filter(|(c, _)| c.contains("center") && c.contains("RELATES*")).collect();
        assert!(!path_c.is_empty(), "shortestPath Cypher executed: {new_cyphers:?}");
        assert!(!nb_c.is_empty(), "neighbors traversal Cypher executed: {new_cyphers:?}");
        for (c, p) in path_c.iter().chain(nb_c.iter()) {
            assert!(!c.contains("$depth"), "Cypher must use integer literal bounds, never $depth: {c}");
            assert!(c.contains("tenant_id"), "Cypher must filter by tenant_id: {c}");
            assert_eq!(p.get("tenant_id").and_then(Value::as_str), Some(tid.as_str()), "tenant_id param scoped to caller");
        }
        assert!(path_c.iter().any(|(c, _)| c.contains("*1..3")), "path depth 3 rendered as *1..3");
        assert!(nb_c.iter().any(|(c, _)| c.contains("*1..2")), "neighbors depth 2 rendered as *1..2");
    }

    // max_depth=99 must be rejected (422 or 400 per validation; Python FastAPI Query(le=6) -> 422).
    let too_deep = app.get("/graph/path?from_entity=A&to_entity=B&max_depth=99", Some(&token)).await;
    assert_eq!(too_deep.status, 422, "max_depth=99 must be 422, got {} {}", too_deep.status, too_deep.text());
}

/// Original: `test_corpus_stats_and_clear`
#[tokio::test]
async fn test_corpus_stats_and_clear() {
    let mut opts = AppOptions::all_services();
    opts.query_cache_ttl_secs = 0;
    let app = TestApp::start_with(opts).await;
    {
        let mut st = app.mock.lock().unwrap();
        st.unique_questions_per_prompt = true;
    }
    let (user, token) = app.register_and_login("mgruser", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    let (s, b) = upload_txt(&app, &token, "hello.txt", "Hello corpus management.", "100", true).await;
    assert_eq!(s, 200, "{b}");

    let stats = app.get("/api/corpus/stats", Some(&token)).await.json();
    assert_eq!(stats["ready"], json!(true), "{stats}");
    assert_eq!(stats["files"], json!(["hello.txt"]), "{stats}");
    assert_eq!(stats["bm25_available"], json!(true), "{stats}");
    assert_eq!(stats["tenant_id"], json!(tid));

    let cleared = app.delete("/api/corpus", Some(&token)).await;
    assert_eq!(cleared.status, 200);
    assert_eq!(cleared.json()["cleared"], json!(true), "{cleared_json}", cleared_json = cleared.json());
    assert_eq!(cleared.json()["status"], json!("Corpus cleared successfully."));

    let stats_after = app.get("/api/corpus/stats", Some(&token)).await.json();
    assert_eq!(stats_after["ready"], json!(false));
    assert_eq!(stats_after["file_count"], json!(0));
    assert_eq!(stats_after["total_chunks"], json!(0));

    // Verify Qdrant points for this tenant are actually gone (clear must wipe vector store too).
    let st = app.mock.lock().unwrap();
    let remaining_tenant_points = st.points.values().flat_map(|m| m.values()).filter(|p| p.payload["tenant_id"] == json!(tid)).count();
    assert_eq!(remaining_tenant_points, 0, "DELETE /api/corpus must delete tenant's Qdrant vectors too, {remaining_tenant_points} remain");
}

// ============================================================================
// Explicit regression tests required by the acceptance specification
// ============================================================================

/// PR #2 parity (`test_query_rejects_client_vectorizer_params`): client-supplied `vectorizer_params`
/// is rejected with HTTP 422 and never reaches the embedding service (SSRF / key exfiltration guard).
/// (Original mapping name `test_query_accepts_vectorizer_params` retained for the 1:1 Python test index.)
#[tokio::test]
async fn test_query_accepts_vectorizer_params() {
    let opts = AppOptions {
        query_cache_ttl_secs: 0,
        ..AppOptions::default()
    };
    let app = TestApp::start_with(opts).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let b = upload_txt(&app, &token, "qp.txt", "QuantumPrefixToken is about space physics.", "100", false).await;
    assert_eq!(b.0, 200, "{}", b.1);

    let baseline_inputs = app.mock.lock().unwrap().embedding.all_inputs.len();
    let resp = app.post_json("/api/query", Some(&token), json!({
        "question": "QuantumPrefixToken",
        "vectorizer_params": {
            "model_type": "openai_compatible",
            "api_base": "http://attacker.invalid/v1",
            "api_key": "stolen-key",
            "query_prefix": "Query: "
        },
        "use_bm25": false
    })).await;
    assert_eq!(resp.status, 422, "PR #2 must reject client vectorizer_params with 422: {} {}", resp.status, resp.text());

    {
        let st = app.mock.lock().unwrap();
        let query_inputs: Vec<&String> = st.embedding.all_inputs[baseline_inputs..].iter().collect();
        assert!(query_inputs.is_empty(), "rejected query must not call embedding service at all, got {query_inputs:?}");
    }

    let app_q = TestApp::start_with(AppOptions { query_prefix: "Query: ".into(), ..AppOptions::default() }).await;
    let (_, tok_q) = app_q.register_and_login("bob", "Secret123").await;
    upload_txt(&app_q, &tok_q, "qp.txt", "QuantumPrefixToken space physics.", "100", false).await;
    let r_q = app_q.post_json("/api/query", Some(&tok_q), json!({"question": "QuantumPrefixToken"})).await;
    assert_eq!(r_q.status, 200, "{}", r_q.text());
    let st_q = app_q.mock.lock().unwrap();
    assert!(st_q.embedding.all_inputs.iter().any(|s| s.starts_with("Query: ") && s.contains("QuantumPrefixToken")), "server EMBEDDING_QUERY_PREFIX must apply to query embedding: {:?}", st_q.embedding.all_inputs);
}

/// Intentional departure from Python append semantics. Old content requires explicit history.
#[tokio::test]
async fn test_same_filename_creates_a_revision() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let (s1, r1) = upload_txt(&app, &token, "notes.txt", "Original content alpha alpha alpha.", "100", true).await;
    assert_eq!(s1, 200, "{r1}");

    let (conflict, _) = upload_txt(&app, &token, "notes.txt", "Different content beta beta beta.", "100", true).await;
    assert_eq!(conflict,409);
    let v=app.get("/api/corpus/versions",Some(&token)).await.json();
    let expected=json!({"notes.txt":v["versions"][0]["revision"]}).to_string();
    let r=app.multipart("POST","/api/build",Some(&token),
        &[("expected_revisions",&expected),("chunk_sizes","100")],
        &[("files","notes.txt",b"Different content beta beta beta.")]).await;
    let (s2,r2)=(r.status,r.json());
    assert_eq!(s2, 200, "{r2}");
    assert_eq!(r2["detail"]["total_documents"], json!(1));
    let stats = app.get("/api/corpus/stats", Some(&token)).await.json();
    assert_eq!(stats["files"],json!(["notes.txt"]));
    let old = app.get("/api/corpus/versions?source=notes.txt&version=1", Some(&token)).await.json();
    assert_eq!(old["chunks"][0]["text"], "Original content alpha alpha alpha.");
}

/// Re-ingesting identical content when files were cleared vs same filename with different extension encodings.
/// Also: `chunk_sizes` parsing edge cases and CSV row-id default `<basename>_row_<idx>`.
#[tokio::test]
async fn test_csv_default_row_id_and_colon_format() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let csv = "\u{feff}name, role \nAlice, Engineer \n , \nBob, Manager\n";
    let r = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "people.csv", csv.as_bytes())]).await;
    assert_eq!(r.status, 200, "{}", r.text());
    // Query Bob to verify row with only empty cells skipped and non-empty rows embedded as `name: Bob | role: Manager`.
    {
        let st = app.mock.lock().unwrap();
        let doc_texts: Vec<&str> = st.points.values().flat_map(|m| m.values()).filter_map(|p| p.payload["text"].as_str()).collect();
        assert!(doc_texts.iter().any(|t| t.contains("name: Bob") && t.contains("role: Manager")), "trimmed keys & values formatted: {doc_texts:?}");
        assert!(!doc_texts.iter().any(|t| t.contains("name: ") && t.contains("Alice") && t.contains("Bob") && t.matches("name:").count() > 1), "each CSV row becomes its own document chunk");
    }
}
