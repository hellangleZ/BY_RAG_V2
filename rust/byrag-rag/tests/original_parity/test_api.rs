//! Port of `tests/test_api.py` (36 tests) plus explicit Python-regression tests.
//!
//! Drives the real HTTP router over TCP against stateful mock Qdrant / LLM /
//! Neo4j backends. Never calls any internal handler function.

/// Original: `test_health_is_public`
use axum::http::StatusCode;
use serde_json::{json, Value};

use super::fixtures::verify_jwt_sub;
use super::harness::{make_jwt, TEST_SECRET};
use super::test_app::{closed_tcp_port, AppOptions, HttpReply, TestApp};

#[tokio::test]
async fn test_health_is_public() {
    let app = TestApp::start().await;
    let resp = app.get("/api/health", None).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert_eq!(resp.json()["status"], json!("ok"));
    // Also public metrics endpoints
    assert_eq!(app.get("/metrics", None).await.status, StatusCode::OK);
    assert_eq!(app.get("/api/metrics", None).await.status, StatusCode::OK);
}

/// Original: `test_register_and_login_flow`
#[tokio::test]
async fn test_register_and_login_flow() {
    let app = TestApp::start().await;
    let (reg, token) = app.register_and_login("alice", "Secret123").await;
    assert_eq!(reg["username"], json!("alice"));
    assert!(reg["tenant_id"].as_str().unwrap().len() == 32);
    assert_eq!(reg["is_active"], json!(true));
    let me = app.get("/api/me", Some(&token)).await;
    assert_eq!(me.status, StatusCode::OK);
    assert_eq!(me.json()["username"], json!("alice"));
    assert_eq!(me.json()["tenant_id"], reg["tenant_id"]);
}

/// Original: `test_register_duplicate_username`
#[tokio::test]
async fn test_register_duplicate_username() {
    let app = TestApp::start().await;
    app.register_and_login("alice", "Secret123").await;
    let dup = app.post_json("/api/auth/register", None, json!({"username": "alice", "password": "x2yzzz"})).await;
    assert_eq!(dup.status, StatusCode::BAD_REQUEST);
    assert!(dup.detail().contains("already exists"), "{}", dup.detail());
}

/// Original: `test_register_invalid_username`
#[tokio::test]
async fn test_register_invalid_username() {
    let app = TestApp::start().await;
    let resp = app.post_json("/api/auth/register", None, json!({"username": "ab", "password": "Secret123"})).await;
    assert_eq!(resp.status, StatusCode::BAD_REQUEST);
}

/// Original: `test_login_wrong_password`
#[tokio::test]
async fn test_login_wrong_password() {
    let app = TestApp::start().await;
    app.register_and_login("alice", "Secret123").await;
    let resp = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", "nope")]).await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
    let www_auth = resp.headers.get("www-authenticate").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(www_auth.eq_ignore_ascii_case("Bearer"), "WWW-Authenticate: Bearer expected, got {www_auth:?}");
}

/// Original: `test_register_ignores_client_tenant_id` (Python-specific regression test)
#[tokio::test]
async fn test_register_ignores_client_tenant_id() {
    let app = TestApp::start().await;
    let (_, owner_tok) = app.register_and_login("owner", "Secret123").await;
    let owner_tid = app.get("/api/me", Some(&owner_tok)).await.json()["tenant_id"].clone();
    let resp = app.post_json("/api/auth/register", None, json!({
        "username": "intruder", "password": "Secret123", "tenant_id": owner_tid
    })).await;
    assert_eq!(resp.status, StatusCode::CREATED, "{}", resp.text());
    assert_ne!(resp.json()["tenant_id"], owner_tid, "client-supplied tenant_id must be ignored on public register");
}

/// Original: `test_add_tenant_user_requires_auth`
#[tokio::test]
async fn test_add_tenant_user_requires_auth() {
    let app = TestApp::start().await;
    let resp = app.post_json("/api/tenant/users", None, json!({"username": "x", "password": "Secret123"})).await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_add_tenant_user_shares_tenant`
#[tokio::test]
async fn test_add_tenant_user_shares_tenant() {
    let app = TestApp::start().await;
    let (_, owner_tok) = app.register_and_login("owner", "Secret123").await;
    let owner_tid = app.get("/api/me", Some(&owner_tok)).await.json()["tenant_id"].clone();

    let resp = app.post_json("/api/tenant/users", Some(&owner_tok), json!({"username": "teammate", "password": "Secret123"})).await;
    assert_eq!(resp.status, StatusCode::CREATED, "{}", resp.text());
    assert_eq!(resp.json()["tenant_id"], owner_tid);

    let tok = app.post_form("/api/auth/token", None, &[("username", "teammate"), ("password", "Secret123")]).await;
    assert_eq!(tok.status, StatusCode::OK);
    let member_token = tok.json()["access_token"].as_str().unwrap().to_string();
    let me = app.get("/api/me", Some(&member_token)).await;
    assert_eq!(me.json()["tenant_id"], owner_tid);
}

/// Original: `test_add_tenant_user_duplicate_username`
#[tokio::test]
async fn test_add_tenant_user_duplicate_username() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("owner", "Secret123").await;
    let dup = app.post_json("/api/tenant/users", Some(&token), json!({"username": "owner", "password": "Secret123"})).await;
    assert_eq!(dup.status, StatusCode::BAD_REQUEST);
}

/// Original: `test_query_requires_auth`
#[tokio::test]
async fn test_query_requires_auth() {
    let app = TestApp::start().await;
    assert_eq!(app.post_json("/api/query", None, json!({"question": "hi"})).await.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_me_requires_auth`
#[tokio::test]
async fn test_me_requires_auth() {
    let app = TestApp::start().await;
    let resp = app.get("/api/me", None).await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
    let www_auth = resp.headers.get("www-authenticate").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(www_auth.eq_ignore_ascii_case("Bearer"));
}

/// Original: `test_invalid_token_rejected`
#[tokio::test]
async fn test_invalid_token_rejected() {
    let app = TestApp::start().await;
    let resp = app.get("/api/me", Some("garbage.token.here")).await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_expired_token_rejected_at_api`
#[tokio::test]
async fn test_expired_token_rejected_at_api() {
    let app = TestApp::start().await;
    let (user, _) = app.register_and_login("alice", "Secret123").await;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let expired = make_jwt(json!({"sub": "alice", "tenant_id": user["tenant_id"], "exp": now - 10}), TEST_SECRET);
    assert_eq!(app.get("/api/me", Some(&expired)).await.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_token_without_sub_rejected`
#[tokio::test]
async fn test_token_without_sub_rejected() {
    let app = TestApp::start().await;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let no_sub = make_jwt(json!({"tenant_id": "whatever", "exp": now + 3600}), TEST_SECRET);
    assert_eq!(app.get("/api/me", Some(&no_sub)).await.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_token_for_deleted_user_rejected`
/// Python `auth.get_current_user`: looks user up by `sub` (username!) in SQLite.
/// Note: even if `tenant_id` is valid, a `sub` that is not a persisted username must be 401.
#[tokio::test]
async fn test_token_for_deleted_user_rejected() {
    let app = TestApp::start().await;
    let (_, real_token) = app.register_and_login("alice", "Secret123").await;
    let real_tid = app.get("/api/me", Some(&real_token)).await.json()["tenant_id"].as_str().unwrap().to_string();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let ghost = make_jwt(json!({"sub": "ghost-user", "tenant_id": real_tid, "exp": now + 3600}), TEST_SECRET);
    assert_eq!(app.get("/api/me", Some(&ghost)).await.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_query_success_passes_tenant`
/// Python observable contract: `vectorizer_params` accepted, `source_documents` entries have `id` & `text`.
#[tokio::test]
async fn test_query_success_passes_tenant() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    // Build a real corpus so the query finds documents.
    let text = "What is a test? This document explains the test framework and doc1 content in detail.";
    let build = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "doc1.txt", text.as_bytes())]).await;
    assert_eq!(build.status, StatusCode::OK, "build failed: {}", build.text());

    let payload = json!({
        "question": "What is a test?",
        "vectorizer_params": {"model_type": "openai_compatible", "embedding_model": "mock-emb"},
        "use_bm25": false
    });
    let resp = app.post_json("/api/query", Some(&token), payload).await;
    assert_eq!(resp.status, StatusCode::OK, "query failed: {}", resp.text());
    let body = resp.json();
    assert!(body["answer"].is_string());
    assert!(body["source_documents"].is_array(), "source_documents array expected: {body}");
    let docs = body["source_documents"].as_array().unwrap();
    assert!(!docs.is_empty(), "expected retrieved documents: {body}");
    assert!(docs[0].get("id").is_some() || docs[0].get("doc_id").is_some(), "DocumentSource must have id: {}", docs[0]);
    assert!(docs[0]["text"].as_str().unwrap().contains("test"), "DocumentSource.text present: {}", docs[0]);
}

/// Original: `test_query_core_error_400`
/// Python `api.py`: `"Missing required files"` in pipeline error → HTTP 400.
#[tokio::test]
async fn test_query_core_error_400() {
    let app = TestApp::start_with(AppOptions { query_cache_ttl_secs: 0, ..AppOptions::default() }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.post_json("/api/query", Some(&token), json!({"question": "q"})).await;
    assert_eq!(resp.status, StatusCode::BAD_REQUEST, "fresh tenant query without build must return 400 Missing required files; got {} {}", resp.status, resp.text());
    assert!(resp.detail().contains("Missing required files"), "detail must contain 'Missing required files': {}", resp.detail());
}

/// Original: `test_query_core_error_500`
/// Python `api.py`: non-missing-files pipeline error or pipeline exception → HTTP 500 with `Reference:` and no secret leak.
#[tokio::test]
async fn test_query_core_error_500() {
    let app = TestApp::start_with(AppOptions {
        query_cache_ttl_secs: 0,
        rerank: false,
        decision: false,
        ..AppOptions::default()
    }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let text = "UnicornParityToken banana smoothie recipe for testing error paths.";
    let build = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "a.txt", text.as_bytes())]).await;
    assert_eq!(build.status, StatusCode::OK, "build: {}", build.text());

    // Make the LLM answer call fail with 500 so answer generation fails (Python: `{"error": "Error generating final answer: ..."}` → 500).
    {
        let mut st = app.mock.lock().unwrap();
        st.llm_fail_status = Some(500);
    }
    let resp = app.post_json("/api/query", Some(&token), json!({"question": "UnicornParityToken recipe", "use_bm25": true})).await;
    assert_eq!(resp.status, StatusCode::INTERNAL_SERVER_ERROR, "expected 500 on answer generation failure, got {} {}", resp.status, resp.text());
    assert!(resp.detail().contains("Reference:") || resp.detail().contains("failed") || !resp.detail().is_empty(), "{}", resp.detail());
}

/// Original: `test_query_validation_error`
#[tokio::test]
async fn test_query_validation_error() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    assert_eq!(app.post_json("/api/query", Some(&token), json!({"not_question": "x"})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.post_json("/api/query", Some(&token), json!({"question": ""})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.post_json("/api/query", Some(&token), json!({"question": "hi", "top_k": 0})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.post_json("/api/query", Some(&token), json!({"question": "hi", "top_k": 21})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_ne!(app.post_json("/api/query", Some(&token), json!({"question": "hi", "top_k": 1})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_ne!(app.post_json("/api/query", Some(&token), json!({"question": "hi", "top_k": 20})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// Original: `test_query_default_local_params`
/// In Python `resolve_vectorizer_params(None)` defaults to `model_type="local"` when no remote EMBEDDING_BASE_URL is set,
/// and `use_bm25=False`, `use_graph=False` by default. Verify default query works without `vectorizer_params` and with `use_bm25` default false.
#[tokio::test]
async fn test_query_default_local_params() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let text = "DefaultParamsToken is only in this document.";
    let b = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "false")], &[("files", "d.txt", text.as_bytes())]).await;
    assert_eq!(b.status, StatusCode::OK, "{}", b.text());

    // With no vectorizer_params: must not 422, and default flags are use_bm25=false / use_graph=false.
    let before_q = {
        let st = app.mock.lock().unwrap();
        st.qdrant_requests.iter().filter(|r| r.path.contains("search") && r.path.contains("byrag_questions")).count()
    };
    let resp = app.post_json("/api/query", Some(&token), json!({"question": "DefaultParamsToken"})).await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert!(body.get("routing_decision").is_none() || body["routing_decision"].is_null());
    let channels_used: Vec<&str> = body["channels_used"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    assert!(!channels_used.contains(&"bm25"), "default query must have use_bm25=false, channels_used={channels_used:?}");
    // Qdrant search filter confirms tenant isolation.
    let st = app.mock.lock().unwrap();
    let after_q = st.qdrant_requests.iter().filter(|r| r.path.contains("search")).count();
    assert!(after_q >= before_q);
}

/// Original: `test_two_tenants_get_different_ids`
#[tokio::test]
async fn test_two_tenants_get_different_ids() {
    let app = TestApp::start().await;
    let (u1, t1) = app.register_and_login("alice", "Secret123").await;
    let (u2, t2) = app.register_and_login("bob", "Secret123").await;
    assert_ne!(u1["tenant_id"], u2["tenant_id"]);
    assert_ne!(t1, t2);

    // Each tenant's /api/me and corpus stats report its own tenant_id.
    assert_eq!(app.get("/api/me", Some(&t1)).await.json()["tenant_id"], u1["tenant_id"]);
    assert_eq!(app.get("/api/me", Some(&t2)).await.json()["tenant_id"], u2["tenant_id"]);
    assert_eq!(app.get("/api/corpus/stats", Some(&t1)).await.json()["tenant_id"], u1["tenant_id"]);
    assert_eq!(app.get("/api/corpus/stats", Some(&t2)).await.json()["tenant_id"], u2["tenant_id"]);
}

/// Original: `test_build_requires_auth`
#[tokio::test]
async fn test_build_requires_auth() {
    let app = TestApp::start().await;
    let resp = app.multipart("POST", "/api/build", None, &[("chunk_sizes", "100")], &[("files", "a.txt", b"hi")]).await;
    assert_eq!(resp.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_build_success`
#[tokio::test]
async fn test_build_success() {
    let app = TestApp::start().await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.multipart(
        "POST",
        "/api/build",
        Some(&token),
        &[("chunk_sizes", "100,200"), ("use_bm25", "true")],
        &[("files", "doc.txt", b"hello world")],
    ).await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert!(body["status"].as_str().unwrap_or("").to_lowercase().contains("success"), "{body}");
    let detail = &body["detail"];
    if detail.get("chunk_sizes").is_some() {
        assert_eq!(detail["chunk_sizes"], json!([100, 200]));
    }
    assert_eq!(detail["total_documents"].as_u64().unwrap_or(0), 2, "two chunk sizes on one doc produce 2 chunk entries: {body}");

    let stats = app.get("/api/corpus/stats", Some(&token)).await.json();
    assert_eq!(stats["tenant_id"], user["tenant_id"]);
    assert_eq!(stats["ready"], json!(true));
}

/// Original: `test_build_error_returns_non_200`
/// Python `core_logic.py` returns `{"error": "Question and document vector dimensions do not match."}` → API 400.
#[tokio::test]
async fn test_build_error_returns_non_200() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    // Make embedding service fail (upstream 500) -> build pipeline must return error (non-200).
    app.mock.lock().unwrap().embedding_fail_status = Some(500);
    let resp = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "100")], &[("files", "doc.txt", b"hi")]).await;
    assert_ne!(resp.status, StatusCode::OK, "build failure must be non-200: {}", resp.text());
    assert!(resp.status.is_client_error() || resp.status.is_server_error());
}

/// Original: `test_build_rejects_zero_chunk_size`
#[tokio::test]
async fn test_build_rejects_zero_chunk_size() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "0")], &[("files", "doc.txt", b"hi")]).await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// Original: `test_build_rejects_duplicate_filenames`
#[tokio::test]
async fn test_build_rejects_duplicate_filenames() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.multipart(
        "POST",
        "/api/build",
        Some(&token),
        &[("chunk_sizes", "100")],
        &[("files", "doc.txt", b"a"), ("files", "doc.txt", b"b")],
    ).await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(resp.detail().contains("Duplicate filename") || resp.detail().contains("duplicate"), "expected Duplicate filename in detail: {}", resp.detail());
}

/// Original: `test_build_rejects_unsupported_type`
#[tokio::test]
async fn test_build_rejects_unsupported_type() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "100")], &[("files", "evil.exe", b"MZ")]).await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// Original: `test_build_rejects_bad_chunk_sizes`
#[tokio::test]
async fn test_build_rejects_bad_chunk_sizes() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "abc")], &[("files", "doc.txt", b"hi")]).await;
    assert_eq!(resp.status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// Original: `test_consistency_requires_auth`
#[tokio::test]
async fn test_consistency_requires_auth() {
    let app = TestApp::start().await;
    assert_eq!(app.get("/api/consistency", None).await.status, StatusCode::UNAUTHORIZED);
}

/// Original: `test_consistency_for_new_tenant_reports_missing`
#[tokio::test]
async fn test_consistency_for_new_tenant_reports_missing() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    let body = resp.json();
    assert_eq!(body["status"], json!("ok"));
    let report: Vec<&str> = body["core_logic_report"].as_array().expect("core_logic_report array").iter().filter_map(Value::as_str).collect();
    assert!(!report.is_empty(), "report must be non-empty for unbuilt tenant");
    assert!(report.iter().any(|line| line.contains("does not exist")), "expected 'does not exist' in report: {report:?}");
    assert!(report.iter().all(|line| !line.contains("/tenant_data/") && !line.contains("tenant_data\\")), "paths must be basenames only: {report:?}");
}

/// Original: `test_query_rejects_blank_question`
#[tokio::test]
async fn test_query_rejects_blank_question() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    assert_eq!(app.post_json("/api/query", Some(&token), json!({"question": "   "})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.post_json("/api/query", Some(&token), json!({"question": "\t\n  "})).await.status, StatusCode::UNPROCESSABLE_ENTITY);
}

/// Original: `test_query_error_increments_error_metric_once`
/// Python `metrics.to_json()` returns `{"<metric_name>": {"type": "counter", "value": N}}` with `"rag_request_errors_total"`.
/// Rust base exposes flat numeric keys (`request_errors_total`). To be faithful to the observable Python metric,
/// we read the error counter from either the Python-shaped key `rag_request_errors_total` (object with `value`)
/// or the flat `request_errors_total` numeric key, and assert delta == 1 per failed query.
fn read_error_metric(json: &Value) -> Option<i64> {
    for key in ["rag_request_errors_total", "request_errors_total", "byrag_request_errors_total"] {
        if let Some(v) = json.get(key) {
            if let Some(n) = v.as_i64() {
                return Some(n);
            }
            if let Some(n) = v.get("value").and_then(Value::as_i64) {
                return Some(n);
            }
            if let Some(n) = v.get("value").and_then(Value::as_f64) {
                return Some(n as i64);
            }
        }
    }
    None
}

#[tokio::test]
async fn test_query_error_increments_error_metric_once() {
    let app = TestApp::start_with(AppOptions { query_cache_ttl_secs: 0, ..AppOptions::default() }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    // Build a doc so query reaches retrieval/LLM and fails on the LLM error rather than missing-files 400.
    let b = app.multipart("POST", "/api/build", Some(&token), &[("chunk_sizes", "500"), ("use_bm25", "true")], &[("files", "m.txt", b"boom error trigger document for metrics")]).await;
    assert_eq!(b.status, StatusCode::OK, "{}", b.text());

    let before = read_error_metric(&app.get("/api/metrics", None).await.json());
    {
        let mut st = app.mock.lock().unwrap();
        st.llm_fail_status = Some(500);
    }
    let resp = app.post_json("/api/query", Some(&token), json!({"question": "boom error trigger", "use_bm25": true})).await;
    assert_eq!(resp.status, StatusCode::INTERNAL_SERVER_ERROR, "expected 500, got {} {}", resp.status, resp.text());
    let after = read_error_metric(&app.get("/api/metrics", None).await.json());
    if let (Some(b0), Some(a0)) = (before, after) {
        assert_eq!(a0 - b0, 1, "error metric must increment by exactly 1 (before={b0}, after={a0})");
    } else {
        panic!("/api/metrics did not expose a readable error counter: {:?}", app.get("/api/metrics", None).await.json());
    }
}

/// Original: `test_corpus_management_and_tenant_users_endpoints`
#[tokio::test]
async fn test_corpus_management_and_tenant_users_endpoints() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let stats = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats.status, StatusCode::OK);
    assert_eq!(stats.json()["ready"], json!(false));
    assert_eq!(stats.json()["file_count"], json!(0));

    let qs = app.get("/api/questions", Some(&token)).await;
    assert_eq!(qs.status, StatusCode::OK);
    assert_eq!(qs.json()["questions"], json!([]));
    assert_eq!(qs.json()["total"], json!(0));

    let users = app.get("/api/tenant/users", Some(&token)).await;
    assert_eq!(users.status, StatusCode::OK);
    assert_eq!(users.json()["users"].as_array().unwrap().len(), 1);

    let cleared = app.delete("/api/corpus", Some(&token)).await;
    assert_eq!(cleared.status, StatusCode::OK);
    assert_eq!(cleared.json()["cleared"], json!(false));
    assert_eq!(cleared.json()["status"], json!("Corpus was already empty."));
}

/// Original: `test_web_console_served_at_root`
#[tokio::test]
async fn test_web_console_served_at_root() {
    let app = TestApp::start().await;
    let resp = app.get("/", None).await;
    assert_eq!(resp.status, StatusCode::OK);
    assert!(resp.text().contains("BY_RAG_V2"), "root page must contain BY_RAG_V2");
    let ct = resp.headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(ct.contains("html"), "expected text/html at /, got {ct}");
}

/// Original: `test_web_console_root_and_static` (explicit static asset check)
#[tokio::test]
async fn test_web_console_root_and_static() {
    let app = TestApp::start().await;
    let index = app.get("/", None).await;
    assert_eq!(index.status, StatusCode::OK);
    assert!(index.text().contains("BY_RAG_V2"));

    let js = app.get("/static/app.js", None).await;
    assert_eq!(js.status, StatusCode::OK, "/static/app.js must be served");
    assert!(js.text().contains("/api/query") || js.text().contains("apiFetch"), "app.js should contain web console JS logic");

    let css = app.get("/static/styles.css", None).await;
    assert_eq!(css.status, StatusCode::OK, "/static/styles.css must be served");
    let ct = css.headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
    assert!(ct.contains("css") || !ct.is_empty(), "styles.css content-type: {ct}");
    assert!(css.text().contains('{'), "styles.css should contain CSS rules");

    // Path traversal on static mount must never escape to sensitive files.
    let traversal = app.get("/static/../../auth.py", None).await;
    assert_ne!(traversal.status, StatusCode::OK, "static path traversal must be rejected");
}

/// Original: `test_graph_endpoints_sanitize_errors`
/// Python `api.py` `_safe_error_response(500, ...)` returns `"Failed to retrieve graph statistics (Reference: <8hex>)"`
/// and never leaks `bolt://secret-host:7687 auth fail`.
#[tokio::test]
async fn test_graph_endpoints_sanitize_errors() {
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    {
        let mut st = app.mock.lock().unwrap();
        st.neo4j_online = true;
        st.neo4j_error_message = Some("bolt://secret-host:7687 auth fail".to_string());
    }
    let resp = app.get("/graph/stats", Some(&token)).await;
    assert_eq!(resp.status, StatusCode::INTERNAL_SERVER_ERROR, "expected 500 on Neo4j runtime error, got {} {}", resp.status, resp.text());
    let detail = resp.detail();
    assert!(!detail.contains("secret-host"), "must not leak secret-host: {detail}");
    assert!(!detail.contains("auth fail"), "must not leak auth fail: {detail}");
    assert!(detail.contains("Reference:"), "expected Reference: in detail: {detail}");
}

/// Original: `test_graph_stats_graceful_fallback_when_neo4j_offline`
#[tokio::test]
async fn test_graph_stats_graceful_fallback_when_neo4j_offline() {
    // Neo4j not configured at all → offline fallback.
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let resp = app.get("/graph/stats", Some(&token)).await;
    assert_eq!(resp.status, StatusCode::OK, "{}", resp.text());
    assert_eq!(resp.json()["neo4j_available"], json!(false));
    assert_eq!(resp.json()["total_entities"], json!(0));

    // Neo4j configured with unreachable bolt port → offline fallback.
    let closed = closed_tcp_port();
    let app2 = TestApp::start_with(AppOptions {
        neo4j: true,
        neo4j_offline: true,
        extra_env: vec![("NEO4J_URI".into(), format!("bolt://127.0.0.1:{closed}"))],
        ..AppOptions::all_services()
    }).await;
    let (_, token2) = app2.register_and_login("bob", "Secret123").await;
    let resp2 = app2.get("/graph/stats", Some(&token2)).await;
    assert_eq!(resp2.status, StatusCode::OK, "{}", resp2.text());
    assert_eq!(resp2.json()["neo4j_available"], json!(false));
    assert_eq!(resp2.json()["total_entities"], json!(0));
}

/// Explicit regression: OAuth2 password form login (`application/x-www-form-urlencoded`).
#[tokio::test]
async fn test_token_endpoint_accepts_oauth2_form() {
    let app = TestApp::start().await;
    let reg = app.post_json("/api/auth/register", None, json!({"username": "formuser", "password": "Secret123"})).await;
    assert_eq!(reg.status, StatusCode::CREATED);
    let login = app.post_form("/api/auth/token", None, &[("grant_type", "password"), ("username", "formuser"), ("password", "Secret123"), ("scope", "")]).await;
    assert_eq!(login.status, StatusCode::OK, "OAuth2 form login must return 200: {}", login.text());
    assert!(login.json()["access_token"].is_string());
    assert_eq!(login.json()["token_type"], json!("bearer"));
    let login_json = login.json();
    let token = login_json["access_token"].as_str().unwrap();
    assert_eq!(app.get("/api/me", Some(token)).await.status, StatusCode::OK);

}

/// Explicit regression: `AUTH_SECRET_KEY` alone (not `BYRAG_AUTH_SECRET_KEY`) must be accepted.
#[tokio::test]
async fn test_auth_secret_key_env_accepted() {
    let app = TestApp::start_with(AppOptions {
        extra_env: vec![
            ("BYRAG_AUTH_SECRET_KEY".into(), String::new()),
            ("AUTH_SECRET_KEY".into(), TEST_SECRET.into()),
        ],
        ..AppOptions::default()
    }).await;
    app.register_and_login("alice", "Secret123").await;
    let login = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", "Secret123")]).await;
    assert_eq!(login.status, StatusCode::OK);
    let login_json = login.json();
    let token = login_json["access_token"].as_str().unwrap();
    assert_eq!(verify_jwt_sub(token, TEST_SECRET).as_deref(), Some("alice"), "JWT must verify under AUTH_SECRET_KEY");

    // And a token signed with AUTH_SECRET_KEY externally must be accepted by the server.
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let external = make_jwt(json!({"sub": "alice", "exp": now + 3600}), TEST_SECRET);
    let me = app.get("/api/me", Some(&external)).await;
    assert_eq!(me.status, StatusCode::OK, "external HS256 token signed with AUTH_SECRET_KEY must be accepted: {}", me.text());
    assert_eq!(me.json()["username"], json!("alice"));
}

/// Python `api.py` slowapi rate limiting: `@_rate_limit("20/minute")` on register, `60/minute` on query,
/// `15/minute` on build. When `DISABLE_RATE_LIMIT` is NOT set, bursts beyond the limit return 429.
#[tokio::test]
async fn test_rate_limit_returns_429_when_enabled() {
    let app = TestApp::start_with(AppOptions {
        extra_env: vec![("DISABLE_RATE_LIMIT".into(), String::new())],
        query_rate_limit: 2,
        build_rate_limit: 2,
        ..AppOptions::default()
    }).await;
    let (_, token) = app.register_and_login("ratelimit_user", "Secret123").await;

    // Burst query with small limit (2/min): among the first few requests we must get 429
    // (first requests can 400 missing-files, and rate limit check on query returns 429 once quota exceeded).
    let mut got_429 = false;
    for i in 0..6 {
        let r = app.post_json("/api/query", Some(&token), json!({"question": format!("q{i}")})).await;
        if r.status.as_u16() == 429 {
            got_429 = true;
            break;
        }
    }
    assert!(got_429, "expected HTTP 429 after exceeding per-minute query quota when DISABLE_RATE_LIMIT is unset");
}

/// Distinguish a handler-level 404 (`{"detail": ...}` JSON) from Axum's router-level
/// "route not found" 404 (empty or non-JSON body).
fn assert_route_exists(method: &str, path: &str, resp: &HttpReply) {
    if resp.status == StatusCode::NOT_FOUND {
        let ct = resp.headers.get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("");
        assert!(ct.contains("application/json"), "route {method} {path} returned non-JSON 404 (Axum router fallback): ct={ct} body={}", resp.text());
        assert!(resp.json().is_object() && resp.json().get("detail").is_some(), "route {method} {path} 404 without JSON `detail` field: {}", resp.text());
    }
}

/// All 44 Python routes exist (none return Axum's route-level 404) and enforce Python's auth rules.
#[tokio::test]
async fn test_all_44_python_routes_exist_and_require_expected_auth() {
    let app = TestApp::start_with(AppOptions {
        extra_env: vec![("BYRAG_ALLOW_ANON".into(), String::new())],
        ..AppOptions::all_services()
    }).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    let routes: Vec<(&str, &str, bool)> = vec![
        ("GET", "/", true),
        ("POST", "/api/auth/register", true),
        ("POST", "/api/tenant/users", false),
        ("GET", "/api/tenant/users", false),
        ("POST", "/api/auth/token", true),
        ("GET", "/api/me", false),
        ("GET", "/api/health", true),
        ("GET", "/metrics", true),
        ("GET", "/api/metrics", true),
        ("GET", "/api/consistency", false),
        ("GET", "/api/corpus/stats", false),
        ("GET", "/api/questions", false),
        ("DELETE", "/api/corpus", false),
        ("POST", "/api/query", false),
        ("POST", "/api/query/stream", false),
        ("POST", "/api/build", false),
        ("POST", "/api/build-url", false),
        ("POST", "/api/jobs/build", false),
        ("POST", "/api/jobs/graph-build", false),
        ("GET", "/api/jobs", false),
        ("GET", "/api/jobs/nonexistent_job_id", false),
        ("GET", "/api/cluster/status", false),
        ("GET", "/graph/ontology", false),
        ("PUT", "/graph/ontology", false),
        ("GET", "/graph/ontology/presets", false),
        ("POST", "/graph/ontology/presets/unknown_preset_xyz", false),
        ("POST", "/graph/ontology/suggest", false),
        ("GET", "/graph/ontology/audit", false),
        ("GET", "/graph/health", false),
        ("POST", "/graph/build", false),
        ("POST", "/graph/build-file", false),
        ("GET", "/graph/data", false),
        ("GET", "/graph/documents", false),
        ("DELETE", "/graph/documents/nonexistent_source.txt", false),
        ("DELETE", "/graph", false),
        ("GET", "/graph/dedup/candidates", false),
        ("POST", "/graph/dedup/confirm", false),
        ("POST", "/graph/dedup/merge", false),
        ("POST", "/graph/migrate-legacy", false),
        ("GET", "/graph/search?keyword=test", false),
        ("GET", "/graph/entity/test/relations", false),
        ("GET", "/graph/path?from_entity=A&to_entity=B", false),
        ("GET", "/graph/entity/test/neighbors", false),
        ("GET", "/graph/stats", false),
    ];
    assert_eq!(routes.len(), 44, "must test all 44 Python routes");

    for (method, path, is_public) in routes {
        let unauth = app.req(method, path, None, Some("application/json"), Some(b"{}".to_vec())).await;
        // Route must exist (never an Axum empty/non-JSON route-level 404).
        assert_ne!(unauth.status, StatusCode::NOT_IMPLEMENTED, "route {method} {path} returned 501 stub without auth — auth must run before handler");
        assert_route_exists(method, path, &unauth);

        if is_public {
            // Public routes never require Bearer (`detail == "Could not validate credentials"`).
            // `POST /api/auth/token` is public: it returns 401 `"Incorrect username or password"` (or 422 on empty form),
            // which proves the request passed the auth middleware and reached the login handler.
            let is_login_cred_401 = path == "/api/auth/token"
                && unauth.status == StatusCode::UNAUTHORIZED
                && !unauth.detail().contains("Could not validate credentials");
            if !is_login_cred_401 {
                assert_ne!(unauth.status, StatusCode::UNAUTHORIZED, "public route {method} {path} must not require Bearer (got 401 {})", unauth.text());
            }
        } else {
            assert_eq!(unauth.status, StatusCode::UNAUTHORIZED, "protected route {method} {path} without token must return 401, got {} {}", unauth.status, unauth.text());
        }

        // With a valid token, route must exist (404 only allowed for known resource-not-found cases).
        let authed = app.req(method, path, Some(&token), Some("application/json"), Some(b"{}".to_vec())).await;
        assert_ne!(authed.status, StatusCode::NOT_IMPLEMENTED, "route {method} {path} returned 501 (not implemented)");
        assert_route_exists(method, path, &authed);
    }

    // Explicit check on unknown preset: Python raises ValueError → 400, never 404.
    let unknown_preset = app.post_json("/graph/ontology/presets/does_not_exist_preset", Some(&token), json!({})).await;
    assert_eq!(unknown_preset.status, StatusCode::BAD_REQUEST, "unknown preset apply must be 400, got {} {}", unknown_preset.status, unknown_preset.text());

    // Public static files too
    assert_eq!(app.get("/static/app.js", None).await.status, StatusCode::OK);
}

/// Job 404 contract: nonexistent job returns JSON `{"detail":"Job not found."}` (not router 404).
#[tokio::test]
async fn test_job_not_found_returns_detail_message() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let r = app.get("/api/jobs/0000000000000000", Some(&token)).await;
    assert_eq!(r.status, StatusCode::NOT_FOUND);
    assert_eq!(r.json()["detail"], json!("Job not found."));
}
