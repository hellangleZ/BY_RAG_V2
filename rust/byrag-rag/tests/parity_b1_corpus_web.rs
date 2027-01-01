//! Python parity tests for corpus governance, consistency, cluster status, web console, CORS and rate limits (Worker B1).

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use byrag_rag::{http, AppState, Config};
use common::{Options, Reply, TestApp};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

struct CustomApp {
    router: Router,
    state: Arc<AppState>,
    _mock: common::Mock,
    _dir: tempfile::TempDir,
}

async fn start_custom(extra: &[(&str, &str)]) -> CustomApp {
    let mock = common::Mock::start().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let mut pairs: Vec<(String, String)> = vec![
        ("BYRAG_AUTH_SECRET_KEY".into(), "mock-signing-secret".into()),
        (
            "AUTH_DB_PATH".into(),
            dir.path().join("auth.db").to_string_lossy().into_owned(),
        ),
        (
            "TENANT_DATA_ROOT".into(),
            dir.path()
                .join("tenant_data")
                .to_string_lossy()
                .into_owned(),
        ),
        ("BYRAG_BCRYPT_COST".into(), "4".into()),
        ("LLM_BASE_URL".into(), mock.url("/v1")),
        ("LLM_API_KEY".into(), "mock-llm-key".into()),
        ("LLM_MODEL".into(), "mock-model".into()),
        ("EMBEDDING_BASE_URL".into(), mock.url("/v1")),
        ("EMBEDDING_API_KEY".into(), "mock-embedding-key".into()),
        ("EMBEDDING_MODEL".into(), "mock-embedding-model".into()),
        ("QDRANT_URL".into(), mock.url("/qdrant")),
        ("QDRANT_API_KEY".into(), "mock-qdrant-key".into()),
    ];
    for (key, value) in extra {
        pairs.retain(|(existing, _)| existing != key);
        pairs.push(((*key).to_string(), (*value).to_string()));
    }
    let map: HashMap<String, String> = pairs.into_iter().collect();
    let config = Config::from_lookup(|key| map.get(key).cloned());
    let state = AppState::new(config).expect("app state");
    byrag_rag::http_compat::bootstrap_background(&state);
    let router = http::router(state.clone());

    mock.always("embeddings", common::embeddings_reply(4));
    mock.always("qdrant.documents.search", common::qdrant_points(&[]));
    mock.always("qdrant.questions.search", common::qdrant_points(&[]));
    mock.always(
        "qdrant.scroll",
        Reply::ok(json!({ "result": { "points": [] } })),
    );
    mock.always(
        "qdrant.documents.delete",
        Reply::ok(json!({ "result": { "status": "completed" } })),
    );
    mock.always(
        "qdrant.questions.delete",
        Reply::ok(json!({ "result": { "status": "completed" } })),
    );
    mock.always("llm.responses", common::responses_reply("mock answer"));

    CustomApp {
        router,
        state,
        _mock: mock,
        _dir: dir,
    }
}

impl CustomApp {
    async fn request_with_headers(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<(Vec<u8>, &str)>,
    ) -> (StatusCode, axum::http::HeaderMap, Bytes) {
        let mut builder = Request::builder().method(method).uri(path);
        for (k, v) in headers {
            builder = builder.header(*k, *v);
        }
        let req = match body {
            Some((bytes, ct)) => builder
                .header(header::CONTENT_TYPE, ct)
                .body(Body::from(bytes))
                .expect("request"),
            None => builder.body(Body::empty()).expect("request"),
        };
        let response = self.router.clone().oneshot(req).await.expect("response");
        let status = response.status();
        let hdrs = response.headers().clone();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes();
        (status, hdrs, bytes)
    }

    async fn call(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut headers = Vec::new();
        if let Some(tok) = token {
            headers.push(("authorization", format!("Bearer {tok}")));
        }
        let header_refs: Vec<(&str, &str)> =
            headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let payload = body.map(|v| (v.to_string().into_bytes(), "application/json"));
        let (status, _, bytes) = self
            .request_with_headers(method, path, &header_refs, payload)
            .await;
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }
}

// --- Consistency ------------------------------------------------------------

#[tokio::test]
async fn consistency_requires_auth() {
    let app = TestApp::start(Options::default()).await;
    assert_eq!(
        app.get("/api/consistency", None).await.0,
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn fresh_tenant_consistency_reports_missing_basenames_only() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    let (status, body) = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "ok");
    assert_eq!(body["message"], "Tenant data reported consistency issues.");
    let report: Vec<&str> = body["core_logic_report"]
        .as_array()
        .expect("report array")
        .iter()
        .map(|line| line.as_str().unwrap())
        .collect();
    assert!(
        report.iter().any(|line| line.contains("does not exist")),
        "{report:?}"
    );
    assert!(
        report
            .iter()
            .all(|line| !line.contains("/tenant_data/") && !line.contains('/')),
        "{report:?}"
    );
    // Read paths must not create the tenant directory.
    assert!(!app
        .state
        .config
        .tenant_data_root
        .join(app_user_tenant(&app, "alice").await)
        .exists());
}

async fn app_user_tenant(app: &TestApp, username: &str) -> String {
    app.state.auth.user_public(username).unwrap().tenant_id
}

#[tokio::test]
async fn seeded_tenant_consistency_is_clean_without_warnings() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tid = TestApp::tenant_of(&user);
    app.seed_chunks(
        &tid,
        &[("seed_doc_0", "The quick brown fox jumps over the lazy dog.")],
    );

    let (status, body) = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    let report: Vec<&str> = body["core_logic_report"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        report
            .iter()
            .all(|line| !line.contains("Warning:") && !line.contains("Error:")),
        "{report:?}"
    );
    assert_eq!(body["message"], "Tenant data looks consistent.");
    assert!(report.iter().all(|line| !line.contains("/tenant_data/")));
}

// --- Corpus clear -------------------------------------------------------------

#[tokio::test]
async fn clear_fresh_tenant_is_idempotent_and_returns_cleared_false() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tid = TestApp::tenant_of(&user);

    assert_eq!(
        app.send("DELETE", "/api/corpus", None, None).await.0,
        StatusCode::UNAUTHORIZED
    );

    let (status, body) = delete_corpus(&app, &token).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["cleared"], false);
    assert_eq!(body["status"], "Corpus was already empty.");
    assert_eq!(body["tenant_id"], tid);

    // Still false on repeated clear.
    let (_, body2) = delete_corpus(&app, &token).await;
    assert_eq!(body2["cleared"], false);

    // No Qdrant deletes when tenant had no corpus? Actually Python clears local only;
    // our best-effort Qdrant filter must still be tenant-scoped.
    let tid_copy = tid.clone();
    let doc_deletes = app.mock.requests("qdrant.documents.delete");
    assert!(doc_deletes
        .iter()
        .all(|r| r.body["filter"]["must"][0]["match"]["value"] == tid_copy));
}

async fn delete_corpus(app: &TestApp, token: &str) -> (StatusCode, Value) {
    let (status, bytes) = app.send("DELETE", "/api/corpus", Some(token), None).await;
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

#[tokio::test]
async fn clear_seeded_corpus_wipes_only_target_tenant_and_resets_stats() {
    let app = TestApp::start(Options::default()).await;
    let (alice, alice_token) = app.register("alice").await;
    let (bob, bob_token) = app.register("bob").await;
    let alice_tid = TestApp::tenant_of(&alice);
    let bob_tid = TestApp::tenant_of(&bob);

    app.seed_chunks(
        &alice_tid,
        &[("doc_a_size_1000_chunk_0", "alice secret alpha content")],
    );
    app.seed_chunks(
        &bob_tid,
        &[("doc_b_size_1000_chunk_0", "bob private beta content")],
    );

    // Write an extra stored source file inside alice's tenant directory to confirm full wipe.
    let alice_dir = app.state.config.tenant_data_root.join(&alice_tid);
    std::fs::create_dir_all(alice_dir.join("documents")).unwrap();
    std::fs::write(alice_dir.join("documents/notes.txt"), b"raw upload").unwrap();

    let (_, stats_before) = app.get("/api/corpus/stats", Some(&alice_token)).await;
    assert_eq!(stats_before["ready"], true);
    assert_eq!(stats_before["total_chunks"], 1);

    let (status, cleared) = delete_corpus(&app, &alice_token).await;
    assert_eq!(status, StatusCode::OK, "{cleared}");
    assert_eq!(cleared["cleared"], true);
    assert_eq!(cleared["status"], "Corpus cleared successfully.");
    assert_eq!(cleared["tenant_id"], alice_tid);
    assert!(!alice_dir.join("corpus.sqlite").exists(), "corpus.sqlite removed");
    assert!(!alice_dir.join("documents").exists(), "documents/ removed");

    // Qdrant deletions were scoped to alice, both collections, and never touched bob.
    for key in ["qdrant.documents.delete", "qdrant.questions.delete"] {
        let reqs = app.mock.requests(key);
        assert!(!reqs.is_empty(), "{key} called");
        assert!(reqs.iter().any(|r| {
            r.body["filter"]["must"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|cond| cond["key"] == "tenant_id" && cond["match"]["value"] == alice_tid)
        }));
        assert!(
            reqs.iter().all(|r| {
                r.body.to_string().contains(&alice_tid) && !r.body.to_string().contains(&bob_tid)
            }),
            "{key} only touches alice"
        );
    }

    let (_, stats_after) = app.get("/api/corpus/stats", Some(&alice_token)).await;
    assert_eq!(stats_after["ready"], false);
    assert_eq!(stats_after["total_chunks"], 0);
    assert_eq!(stats_after["file_count"], 0);

    // Second clear reports already empty.
    let (_, second) = delete_corpus(&app, &alice_token).await;
    assert_eq!(second["cleared"], false);
    assert_eq!(second["status"], "Corpus was already empty.");

    // Bob is completely unaffected.
    let (_, bob_stats) = app.get("/api/corpus/stats", Some(&bob_token)).await;
    assert_eq!(bob_stats["ready"], true);
    assert_eq!(bob_stats["total_chunks"], 1);
    assert_eq!(app.chunk_count(&bob_tid), Some(1));

    // Alice's consistency report is back to missing artifacts after clear.
    let (_, report) = app.get("/api/consistency", Some(&alice_token)).await;
    let lines: Vec<&str> = report["core_logic_report"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(
        lines.iter().any(|l| l.contains("does not exist")),
        "{lines:?}"
    );
}

// --- Cluster status ---------------------------------------------------------

#[tokio::test]
async fn cluster_status_requires_auth_and_returns_expected_shape_without_secrets() {
    let app = TestApp::start(Options::default()).await;
    assert_eq!(
        app.get("/api/cluster/status", None).await.0,
        StatusCode::UNAUTHORIZED
    );

    let (user, token) = app.register("alice").await;
    let (status, cs) = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{cs}");

    assert!(cs["node_id"].as_str().is_some_and(|s| !s.is_empty()));
    assert_eq!(cs["node_role"], "hybrid");
    assert_eq!(cs["job_queue_backend"], "local");
    assert!(cs["workers"].is_array());

    assert_eq!(cs["models"]["llm"]["configured"], true);
    assert_eq!(cs["models"]["llm"]["provider"], "openai_responses");
    assert_eq!(cs["models"]["llm"]["model"], "mock-model");
    assert_eq!(cs["models"]["embedding"]["provider"], "openai_compatible");
    assert_eq!(cs["models"]["embedding"]["model"], "mock-embedding-model");
    assert_eq!(cs["models"]["reranker"]["configured"], false);
    assert_eq!(
        cs["models"]["reranker"]["model"],
        "jinaai/jina-reranker-v3.5"
    );
    assert_eq!(
        cs["models"]["decision"]["model"],
        "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
    );

    assert!(cs["cache"].get("query_cache").is_some(), "{cs}");
    assert!(cs["cache"].get("embedding_cache").is_some(), "{cs}");
    assert!(cs["corpus_version"].is_u64());
    assert_eq!(cs["vector_engine"]["faiss_hnsw_threshold"], 5000);
    assert_eq!(cs["vector_engine"]["embedding_batch_size"], 64);
    assert_eq!(cs["vector_engine"]["embedding_max_workers"], 4);
    assert_eq!(cs["neo4j"]["configured"], false);
    assert_eq!(cs["neo4j"]["reachable"], false);
    assert_eq!(cs["neo4j"]["available"], false);

    let rendered = cs.to_string();
    for forbidden in [
        "mock-llm-key",
        "mock-qdrant-key",
        "mock-embedding-key",
        "mock-signing-secret",
        "127.0.0.1",
        "http://",
        "bolt://",
    ] {
        assert!(
            !rendered.contains(forbidden),
            "cluster status leaked {forbidden}: {rendered}"
        );
    }

    let _ = user;
}

// --- Web console & static assets --------------------------------------------

#[tokio::test]
async fn web_console_root_and_static_assets_are_public() {
    let app = TestApp::start(Options::default()).await;
    let (status, bytes) = app.send("GET", "/", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let html = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(html.contains("<html"), "{html}");
    assert!(html.contains("BY_RAG_V2"));

    // Verify content-type header is text/html.
    let response = app
        .router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let ct = response
        .headers()
        .get(header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(ct.starts_with("text/html"), "{ct}");

    for (path, marker, expected_ct) in [
        ("/static/app.js", "BY_RAG_V2", "javascript"),
        ("/static/styles.css", "--bg", "text/css"),
        ("/static/index.html", "<html", "text/html"),
    ] {
        let response = app
            .router
            .clone()
            .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{path}");
        let ct = response
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        assert!(ct.contains(expected_ct), "{path}: {ct}");
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        assert!(String::from_utf8_lossy(&bytes).contains(marker), "{path}");
    }
}

#[tokio::test]
async fn static_traversal_dotfiles_and_unknown_extensions_are_blocked() {
    let app = TestApp::start(Options::default()).await;
    for bad in [
        "/static/missing.js",
        "/static/.env",
        "/static/.git/config",
        "/static/auth.py",
        "/static/../auth.py",
        "/static/..%2f..%2fCargo.toml",
        "/static/..%2Fauth.py",
        "/static/%2e%2e/%2e%2e/auth.py",
        "/static/sub/..%2fapp.js",
        "/static/app.js%00.txt",
        "/static/Cargo.toml",
    ] {
        let response = app
            .router
            .clone()
            .oneshot(Request::builder().uri(bad).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{bad}");
    }

    // Confirm static routes do not require auth.
    let status = app.send("GET", "/static/app.js", None, None).await.0;
    assert_eq!(status, StatusCode::OK);
}

// --- CORS -------------------------------------------------------------------

#[tokio::test]
async fn cors_disabled_by_default_emits_no_cors_headers() {
    let app = TestApp::start(Options::default()).await;
    let (status, headers, _) = app
        .router
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/health")
                .header("Origin", "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .map(|r| (r.status(), r.headers().clone(), ()))
        .unwrap();
    assert_eq!(status, StatusCode::OK);
    assert!(headers.get("access-control-allow-origin").is_none());
    assert!(headers.get("access-control-allow-credentials").is_none());

    let preflight = app
        .router
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/api/query")
                .header("Origin", "https://evil.example")
                .header("Access-Control-Request-Method", "POST")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(preflight
        .headers()
        .get("access-control-allow-origin")
        .is_none());
}

#[tokio::test]
async fn cors_allows_configured_origin_with_credentials_and_preflight() {
    let app = start_custom(&[(
        "ALLOWED_ORIGINS",
        "https://app.example.com, https://admin.example.com",
    )])
    .await;

    let (status, headers, _) = app
        .request_with_headers(
            "GET",
            "/api/health",
            &[("Origin", "https://app.example.com")],
            None,
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        headers.get("access-control-allow-origin").unwrap(),
        "https://app.example.com"
    );
    assert_eq!(
        headers.get("access-control-allow-credentials").unwrap(),
        "true"
    );

    // Preflight to a protected route must succeed before auth (CORS wraps the whole router).
    let (status, headers, _) = app
        .request_with_headers(
            "OPTIONS",
            "/api/query",
            &[
                ("Origin", "https://app.example.com"),
                ("Access-Control-Request-Method", "POST"),
                (
                    "Access-Control-Request-Headers",
                    "authorization,content-type",
                ),
            ],
            None,
        )
        .await;
    assert!(status.is_success(), "preflight status {status}");
    assert_eq!(
        headers.get("access-control-allow-origin").unwrap(),
        "https://app.example.com"
    );
    let methods = headers
        .get("access-control-allow-methods")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    for m in ["GET", "POST", "PUT", "DELETE"] {
        assert!(methods.contains(m), "methods {methods} missing {m}");
    }
    let allow_headers = headers
        .get("access-control-allow-headers")
        .map(|v| v.to_str().unwrap().to_lowercase())
        .unwrap_or_default();
    assert!(
        allow_headers.contains("authorization") && allow_headers.contains("content-type"),
        "{allow_headers}"
    );

    // Disallowed origin receives no allow-origin header.
    let (_, headers, _) = app
        .request_with_headers(
            "GET",
            "/api/health",
            &[("Origin", "https://evil.example")],
            None,
        )
        .await;
    assert!(headers.get("access-control-allow-origin").is_none());

    // Second configured origin also works.
    let (_, headers, _) = app
        .request_with_headers(
            "GET",
            "/api/health",
            &[("Origin", "https://admin.example.com")],
            None,
        )
        .await;
    assert_eq!(
        headers.get("access-control-allow-origin").unwrap(),
        "https://admin.example.com"
    );
}

#[tokio::test]
async fn cors_wildcard_disables_credentials_and_never_reflects_origin() {
    for config in ["*", "*,https://app.example.com"] {
        let app = start_custom(&[("ALLOWED_ORIGINS", config)]).await;
        let (status, headers, _) = app
            .request_with_headers(
                "GET",
                "/api/health",
                &[("Origin", "https://evil.example")],
                None,
            )
            .await;
        assert_eq!(status, StatusCode::OK, "config {config}");
        let allow_origin = headers
            .get("access-control-allow-origin")
            .expect("wildcard origin allowed")
            .to_str()
            .unwrap()
            .to_string();
        assert_eq!(allow_origin, "*", "config {config} must not reflect origin");
        assert!(
            headers.get("access-control-allow-credentials").is_none(),
            "config {config} must never combine wildcard with credentials"
        );

        let (pre_status, pre_headers, _) = app
            .request_with_headers(
                "OPTIONS",
                "/api/query",
                &[
                    ("Origin", "https://evil.example"),
                    ("Access-Control-Request-Method", "POST"),
                    ("Access-Control-Request-Headers", "authorization,content-type"),
                ],
                None,
            )
            .await;
        assert!(pre_status.is_success(), "preflight status {pre_status}");
        assert_eq!(
            pre_headers.get("access-control-allow-origin").unwrap(),
            "*"
        );
        assert!(pre_headers.get("access-control-allow-credentials").is_none());
    }

    // Explicit origins still allow credentials and never emit `*`.
    let explicit = start_custom(&[("ALLOWED_ORIGINS", "https://app.example.com")]).await;
    let (_, headers, _) = explicit
        .request_with_headers(
            "GET",
            "/api/health",
            &[("Origin", "https://app.example.com")],
            None,
        )
        .await;
    assert_eq!(
        headers.get("access-control-allow-origin").unwrap(),
        "https://app.example.com"
    );
    assert_eq!(headers.get("access-control-allow-credentials").unwrap(), "true");
}

// --- Rate limits ------------------------------------------------------------

#[tokio::test]
async fn public_login_and_register_are_rate_limited_and_respect_disable_config() {
    // Default limits: register 20/min, login 30/min.
    let limited = start_custom(&[]).await;
    for i in 0..30 {
        let status = limited
            .call(
                "POST",
                "/api/auth/token",
                None,
                Some(json!({"username": "nobody", "password": "Passw0rd1"})),
            )
            .await
            .0;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "request {i} within quota");
    }
    let status = limited
        .call(
            "POST",
            "/api/auth/token",
            None,
            Some(json!({"username": "nobody", "password": "Passw0rd1"})),
        )
        .await
        .0;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "31st login within a minute is 429"
    );

    // disable_rate_limit via config (`DISABLE_RATE_LIMIT=1` in lookup).
    let disabled = start_custom(&[("DISABLE_RATE_LIMIT", "1")]).await;
    for i in 0..35 {
        let status = disabled
            .call(
                "POST",
                "/api/auth/token",
                None,
                Some(json!({"username": "nobody", "password": "Passw0rd1"})),
            )
            .await
            .0;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "request {i} bypasses limit: got {status}"
        );
    }

    // Register limit: 20 allowed, 21st is 429 (usernames are all distinct & invalid-or-valid; validation comes after limiter).
    let register_app = start_custom(&[]).await;
    for i in 0..20 {
        let status = register_app
            .call(
                "POST",
                "/api/auth/register",
                None,
                Some(json!({"username": format!("user{i}"), "password": "Secret123"})),
            )
            .await
            .0;
        assert_eq!(status, StatusCode::CREATED, "request {i}");
    }
    let status = register_app
        .call(
            "POST",
            "/api/auth/register",
            None,
            Some(json!({"username": "usertwentyone", "password": "Secret123"})),
        )
        .await
        .0;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
}

#[tokio::test]
async fn clear_corpus_is_fail_open_on_qdrant_error_and_handles_dir_without_db() {
    let app = TestApp::start(Options::default()).await;
    let (alice, token) = app.register("alice").await;
    let tid = TestApp::tenant_of(&alice);

    // Case 1: tenant directory exists (e.g. saved ontology or uploads) without corpus.sqlite.
    let tenant_dir = app.state.config.tenant_data_root.join(&tid);
    std::fs::create_dir_all(&tenant_dir).unwrap();
    std::fs::write(tenant_dir.join("ontology.json"), b"{\"entities\":[]}").unwrap();

    // Consistency still reports missing corpus basenames.
    let (_, report) = app.get("/api/consistency", Some(&token)).await;
    assert!(report["core_logic_report"]
        .as_array()
        .unwrap()
        .iter()
        .any(|line| line.as_str().unwrap().contains("does not exist")));

    // Qdrant returns 500 — local clear must still succeed (best-effort external vector delete).
    app.mock.always(
        "qdrant.documents.delete",
        Reply::json(500, json!({"error": "boom"})),
    );
    let (status, cleared) = delete_corpus(&app, &token).await;
    assert_eq!(status, StatusCode::OK, "{cleared}");
    // PR #2: a tenant with ONLY ontology.json (no documents/ or index artifacts) has
    // `cleared: false` ("Corpus was already empty.") and keeps ontology.json.
    assert_eq!(
        cleared["cleared"], false,
        "unbuilt tenant with only ontology.json reports cleared=false (PR #2 removed list is empty)"
    );
    assert_eq!(cleared["status"], "Corpus was already empty.");
    assert!(tenant_dir.join("ontology.json").exists(), "ontology.json preserved");

    // Qdrant 500 is still best-effort/fail-open when real corpus artifacts exist.
    std::fs::create_dir_all(tenant_dir.join("documents")).unwrap();
    std::fs::write(tenant_dir.join("documents/notes.txt"), b"raw").unwrap();
    let (status, cleared2) = delete_corpus(&app, &token).await;
    assert_eq!(status, StatusCode::OK, "{cleared2}");
    assert_eq!(cleared2["cleared"], true, "documents/ existed so removed is non-empty");
    assert!(!tenant_dir.join("documents").exists());
    assert!(tenant_dir.join("ontology.json").exists(), "ontology.json still preserved");
}

#[tokio::test]
async fn static_rejects_backslash_and_encoded_backslash_traversal() {
    let app = TestApp::start(Options::default()).await;
    for bad in [
        "/static/%5c..%5cauth.py",
        "/static/..%5cauth.py",
        "/static/a/b/%2e%2e/app.js",
        "/static/APP.PY",
    ] {
        let (status, _) = app.send("GET", bad, None, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{bad}");
    }
}

#[tokio::test]
async fn cluster_status_reflects_configured_rerank_decision_and_neo4j_without_uris() {
    let app = TestApp::start_all().await;
    let (_, token) = app.register("alice").await;
    let (status, cs) = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cs["models"]["reranker"]["configured"], true);
    assert_eq!(cs["models"]["reranker"]["model"], "mock-reranker");
    assert_eq!(cs["models"]["decision"]["configured"], true);
    assert_eq!(cs["neo4j"]["configured"], true);
    assert_eq!(
        cs["neo4j"]["reachable"], true,
        "HTTP endpoint configured, no bolt URI to probe"
    );
    let rendered = cs.to_string();
    assert!(
        !rendered.contains("bolt://")
            && !rendered.contains("7687")
            && !rendered.contains("bW9jay1uZW80ajp0ZXN0"),
        "neo4j URI or password must never leak: {rendered}"
    );
    assert!(!rendered.contains("mock-rerank-key"));
    assert!(!rendered.contains("mock-decision-key"));
}

#[tokio::test]
async fn disable_rate_limit_true_string_in_config_disables_public_limits() {
    let app = start_custom(&[("DISABLE_RATE_LIMIT", "true")]).await;
    assert!(app.state.config.compat.disable_rate_limit);
    for _ in 0..40 {
        let status = app
            .call(
                "POST",
                "/api/auth/token",
                None,
                Some(json!({"username": "ghost", "password": "Wrong1ng"})),
            )
            .await
            .0;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
}
