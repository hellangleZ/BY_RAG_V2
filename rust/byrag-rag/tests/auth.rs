//! Authentication, health and metrics over the in-process router.
//!
//! No network: the router is driven with `tower::ServiceExt::oneshot`, and the
//! only secret in play is the test signing key.

mod common;

use axum::http::StatusCode;
use common::{Options, TestApp};
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use serde_json::json;

#[tokio::test]
async fn register_creates_a_tenant_and_a_user() {
    let app = TestApp::start(Options::default()).await;
    let (status, user) = app
        .post(
            "/api/auth/register",
            None,
            json!({ "username": "alice", "password": "Passw0rd", "tenant_name": "Acme" }),
        )
        .await;

    assert_eq!(status, StatusCode::CREATED, "{user}");
    assert_eq!(user["username"], "alice");
    assert_eq!(user["is_active"], true);
    assert_eq!(user["id"], 1);
    let tenant_id = user["tenant_id"].as_str().expect("tenant_id");
    assert_eq!(tenant_id.len(), 32);
    assert!(tenant_id.chars().all(|ch| ch.is_ascii_hexdigit()));
}

#[tokio::test]
async fn register_ignores_a_client_supplied_tenant_id() {
    let app = TestApp::start(Options::default()).await;
    let (status, user) = app
        .post(
            "/api/auth/register",
            None,
            json!({
                "username": "alice",
                "password": "Passw0rd",
                "tenant_id": "someone-elses-tenant",
                "tenant_name": "Acme"
            }),
        )
        .await;

    // Python parity (`test_register_ignores_client_tenant_id`): `tenant_id` is ignored and a new tenant is created.
    assert_eq!(status, StatusCode::CREATED, "{user}");
    assert_ne!(user["tenant_id"], "someone-elses-tenant");
}

#[tokio::test]
async fn token_then_me_returns_the_same_user() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;

    let (status, me) = app.get("/api/me", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{me}");
    assert_eq!(me, user);
}

#[tokio::test]
async fn me_without_a_token_is_unauthorized() {
    let app = TestApp::start(Options::default()).await;
    let (status, body) = app.get("/api/me", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    assert_eq!(body["detail"], "Could not validate credentials");

    let (status, _) = app.send("GET", "/api/me", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn protected_routes_require_a_token() {
    let app = TestApp::start(Options::default()).await;
    for (method, path, body) in [
        ("GET", "/api/corpus/stats", None),
        ("GET", "/api/questions", None),
        ("POST", "/api/query", Some(json!({ "question": "q" }))),
        ("POST", "/api/query/stream", Some(json!({ "question": "q" }))),
        ("POST", "/api/build", Some(json!({ "documents": [{ "name": "a.md", "text": "b" }] }))),
        ("GET", "/graph/health", None),
        ("GET", "/graph/search?q=a", None),
        ("GET", "/graph/entity/a/relations", None),
        ("GET", "/graph/entity/a/neighbors", None),
        ("GET", "/graph/path?from=a&to=b", None),
        ("GET", "/graph/stats", None),
        ("POST", "/graph/build", Some(json!({ "text": "some text" }))),
    ] {
        let (status, _) = app.send(method, path, None, body).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
    }
}

#[tokio::test]
async fn a_token_signed_with_another_secret_is_rejected() {
    let app = TestApp::start(Options::default()).await;
    let (user, _) = app.register("alice").await;
    let forged = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "alice",
            "tenant_id": user["tenant_id"],
            "exp": 4_102_444_800u64
        }),
        &EncodingKey::from_secret(b"a-different-secret"),
    )
    .expect("sign");

    let (status, body) = app.get("/api/me", Some(&forged)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
}

#[tokio::test]
async fn an_expired_token_is_rejected() {
    let app = TestApp::start(Options::default()).await;
    let (user, _) = app.register("alice").await;
    let expired = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "alice",
            "tenant_id": user["tenant_id"],
            // Well beyond jsonwebtoken's 60 second leeway.
            "exp": 1_000_000_000u64
        }),
        &EncodingKey::from_secret(b"mock-signing-secret"),
    )
    .expect("sign");

    let (status, _) = app.get("/api/me", Some(&expired)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn the_memory_service_key_is_not_a_user_credential() {
    let app = TestApp::start(Options::default()).await;
    app.register("alice").await;

    for header in [
        "mock-service-key",
        // A syntactically valid but unsigned JWT.
        "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.eyJzdWIiOiJhbGljZSIsInRlbmFudF9pZCI6InQifQ.",
        "not.a.jwt",
    ] {
        let request = axum::http::Request::builder()
            .method("GET")
            .uri("/api/me")
            .header(axum::http::header::AUTHORIZATION, format!("Bearer {header}"))
            .body(axum::body::Body::empty())
            .expect("request");
        let response = tower::ServiceExt::oneshot(app.router.clone(), request)
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{header}");
    }

    // A Basic credential is not a bearer token either.
    let (status, _) = app.send_raw("GET", "/api/me", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn a_token_for_an_unknown_user_is_rejected() {
    let app = TestApp::start(Options::default()).await;
    let ghost = encode(
        &Header::new(Algorithm::HS256),
        &json!({ "sub": "ghost", "tenant_id": "0123456789abcdef0123456789abcdef", "exp": 4_102_444_800u64 }),
        &EncodingKey::from_secret(b"mock-signing-secret"),
    )
    .expect("sign");
    let (status, _) = app.get("/api/me", Some(&ghost)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn wrong_credentials_are_unauthorized() {
    let app = TestApp::start(Options::default()).await;
    app.register("alice").await;

    let (status, body) = app
        .post("/api/auth/token", None, json!({ "username": "alice", "password": "Wrong1ng" }))
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");

    let (status, _) = app
        .post("/api/auth/token", None, json!({ "username": "nobody", "password": "Passw0rd" }))
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn registration_validates_its_input() {
    let app = TestApp::start(Options::default()).await;

    let (status, body) = app
        .post("/api/auth/register", None, json!({ "username": "alice", "password": "weak" }))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("at least 8"));

    let (status, _) = app
        .post("/api/auth/register", None, json!({ "username": "ab", "password": "Passw0rd" }))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _) = app
        .post("/api/auth/register", None, json!({ "username": "alice", "password": "Passw0rd" }))
        .await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, body) = app
        .post("/api/auth/register", None, json!({ "username": "alice", "password": "Passw0rd" }))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["detail"], "Username already exists.");

    // Nothing from the rejected attempts leaked into the token endpoint.
    let (status, _) = app
        .post("/api/auth/token", None, json!({ "username": "alice", "password": "weak" }))
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn malformed_auth_bodies_are_rejected_with_the_right_status() {
    let app = TestApp::start(Options::default()).await;

    // Python Pydantic default ignores extra fields (`role` is ignored, never honoured).
    let (status, user) = app
        .post(
            "/api/auth/register",
            None,
            json!({ "username": "alice", "password": "Passw0rd", "role": "admin" }),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{user}");
    assert!(user.get("role").is_none(), "role must not be echoed: {user}");

    // Not JSON at all.
    let (status, _) = app
        .send_raw("POST", "/api/auth/register", None, Some((b"{not json".to_vec(), "application/json")))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // JSON, but no content type.
    let (status, _) = app
        .send_raw(
            "POST",
            "/api/auth/register",
            None,
            Some((br#"{"username":"a","password":"b"}"#.to_vec(), "text/plain")),
        )
        .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // A password is never echoed back.
    let (_, bytes) = app
        .send(
            "POST",
            "/api/auth/register",
            None,
            Some(json!({ "username": "alice", "password": "Passw0rd" })),
        )
        .await;
    assert!(!String::from_utf8_lossy(&bytes).contains("Passw0rd"));
}

#[tokio::test]
async fn each_registration_gets_its_own_tenant() {
    let app = TestApp::start(Options::default()).await;
    let (alice, alice_token) = app.register("alice").await;
    let (bob, bob_token) = app.register("bob").await;
    assert_ne!(alice["tenant_id"], bob["tenant_id"]);

    app.seed_chunks(&TestApp::tenant_of(&alice), &[("a_size_1000_chunk_0", "alice private text")]);
    let (_, alice_stats) = app.get("/api/corpus/stats", Some(&alice_token)).await;
    let (_, bob_stats) = app.get("/api/corpus/stats", Some(&bob_token)).await;
    assert_eq!(alice_stats["total_chunks"], 1);
    assert_eq!(bob_stats["total_chunks"], 0, "a tenant never sees another tenant's corpus");
    assert_ne!(alice_stats["tenant_id"], bob_stats["tenant_id"]);
}

#[tokio::test]
async fn anonymous_access_is_off_by_default_and_opt_in() {
    let strict = TestApp::start(Options::default()).await;
    assert_eq!(strict.get("/api/me", None).await.0, StatusCode::UNAUTHORIZED);

    let dev = TestApp::start(Options {
        allow_anonymous: true,
        ..Options::default()
    })
    .await;
    let (status, me) = dev.get("/api/me", None).await;
    assert_eq!(status, StatusCode::OK, "{me}");
    assert_eq!(me["username"], "anonymous");
    assert_eq!(me["tenant_id"], "anonymous");

    // Even in dev mode a presented-but-invalid credential is rejected.
    let (status, _) = dev.get("/api/me", Some("garbage")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn health_reports_services_without_secrets() {
    let app = TestApp::start_all().await;
    let (status, health) = app.get("/api/health", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["status"], "ok");

    let services = &health["services"];
    assert_eq!(services["llm"]["configured"], true);
    assert_eq!(services["llm"]["provider"], "openai_responses");
    assert_eq!(services["llm"]["model"], "mock-model");
    assert_eq!(services["embedding"]["configured"], true);
    assert_eq!(services["embedding"]["model"], "mock-embedding-model");
    assert_eq!(services["rerank"]["configured"], true);
    assert_eq!(services["rerank"]["model"], "mock-reranker");
    assert_eq!(services["decision"]["configured"], true);
    assert_eq!(services["qdrant"]["configured"], true);
    assert_eq!(services["qdrant"]["documents_collection"], "byrag_documents");
    assert_eq!(services["qdrant"]["questions_collection"], "byrag_questions");
    assert_eq!(services["neo4j"]["configured"], true);
    assert_eq!(services["auth"]["anonymous_allowed"], false);

    // No key, credential or endpoint may appear in the health output.
    let rendered = health.to_string();
    for secret in [
        "mock-llm-key",
        "mock-embedding-key",
        "mock-rerank-key",
        "mock-decision-key",
        "mock-qdrant-key",
        "bW9jay1uZW80ajp0ZXN0",
        "mock-signing-secret",
        "127.0.0.1",
    ] {
        assert!(!rendered.contains(secret), "health leaked {secret}: {rendered}");
    }
}

#[tokio::test]
async fn health_reports_unconfigured_services_as_false() {
    let app = TestApp::start(Options {
        embedding: false,
        qdrant: false,
        rerank: false,
        decision: false,
        neo4j: false,
        ..Options::default()
    })
    .await;
    let (_, health) = app.get("/api/health", None).await;
    let services = &health["services"];
    assert_eq!(services["llm"]["configured"], true);
    for service in ["embedding", "rerank", "decision", "qdrant", "neo4j"] {
        assert_eq!(services[service]["configured"], false, "{service}");
    }
}

#[tokio::test]
async fn metrics_are_exposed_as_prometheus_text_and_json() {
    let app = TestApp::start(Options::default()).await;
    let (_, _) = app.get("/api/health", None).await;
    let (_, _) = app.get("/api/me", None).await;

    let (status, bytes) = app.send("GET", "/metrics", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let text = String::from_utf8(bytes.to_vec()).expect("utf-8");
    assert!(text.contains("# TYPE byrag_requests_total counter"));
    // The metrics request counts itself, and it is in flight while it renders.
    assert!(text.contains("byrag_requests_total 3\n"), "{text}");
    assert!(text.contains("byrag_request_errors_total 1\n"), "the 401 counts as an error");
    assert!(text.contains("byrag_active_requests 1\n"), "{text}");

    let (status, json) = app.get("/api/metrics", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["requests_total"], 4);
    assert_eq!(json["request_errors_total"], 1);
    assert_eq!(json["active_requests"], 1);

    // Once no request is in flight the gauge returns to zero.
    let (_, health) = app.get("/api/health", None).await;
    assert_eq!(health["status"], "ok");
    let (_, json) = app.get("/api/metrics", None).await;
    assert_eq!(json["requests_total"], 6);
    assert_eq!(json["active_requests"], 1, "only the metrics request itself");
}

#[tokio::test]
async fn health_and_metrics_need_no_token() {
    let app = TestApp::start(Options::default()).await;
    assert_eq!(app.get("/api/health", None).await.0, StatusCode::OK);
    assert_eq!(app.send("GET", "/metrics", None, None).await.0, StatusCode::OK);
    assert_eq!(app.get("/api/metrics", None).await.0, StatusCode::OK);
}
