//! W5 deployment & `http_compat` regression tests:
//! - tenant user DB calls offloaded to blocking threads + `/api/consistency` blocking offload
//! - `/api/cluster/status` unified `crate::util::node_id()` and `DECISION_MODEL` label override
//! - compose deployment hardening invariants (loopback binds, required secrets, volatile-lru)

mod common;

use std::path::Path;

use axum::http::StatusCode;
use common::{Options, TestApp};
use serde_json::json;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tenant_users_handlers_offload_sqlite_and_keep_contract() {
    let app = TestApp::start(Options::default()).await;

    // Unauthenticated requests are rejected before touching SQLite.
    assert_eq!(
        app.get("/api/tenant/users", None).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        app.post(
            "/api/tenant/users",
            None,
            json!({"username": "bob", "password": "Secret123"}),
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED,
    );

    let (owner, token) = app.register("alice").await;
    let tenant_id = TestApp::tenant_of(&owner);

    // Non-JSON media type -> 415.
    let (status, _) = app
        .send_raw(
            "POST",
            "/api/tenant/users",
            Some(&token),
            Some((br#"{"username":"x","password":"Secret123"}"#.to_vec(), "text/plain")),
        )
        .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Fire many concurrent add + list requests across a 2-thread runtime; all DB
    // work runs through crate::util::blocking so connections aren't shared across threads.
    let mut handles = Vec::new();
    for idx in 0..12 {
        let router = app.router.clone();
        let task_token = token.clone();
        handles.push(tokio::spawn(async move {
            use http_body_util::BodyExt;
            use tower::ServiceExt;
            let body = json!({
                "username": format!("member{idx}"),
                "password": "Secret123",
            });
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/api/tenant/users")
                .header(axum::http::header::AUTHORIZATION, format!("Bearer {task_token}"))
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(axum::body::Body::from(body.to_string()))
                .unwrap();
            let resp = router.oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            (status, value)
        }));
        // Interleave reads while writes are in flight.
        let (list_status, listed) = app.get("/api/tenant/users", Some(&token)).await;
        assert_eq!(list_status, StatusCode::OK, "{listed}");
        assert_eq!(listed["tenant_id"], json!(tenant_id));
    }
    for handle in handles {
        let (status, body) = handle.await.expect("task join");
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert!(body["username"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(body.get("password").is_none());
        assert!(body.get("hashed_password").is_none());
    }

    let (status, listed) = app.get("/api/tenant/users", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["tenant_id"], json!(tenant_id));
    assert_eq!(listed["tenant_name"], json!("Test Tenant"));
    let users = listed["users"].as_array().expect("users array");
    assert_eq!(users.len(), 13, "owner + 12 concurrent members: {listed}");

    // Duplicate username -> 400.
    let (dup_status, dup_body) = app
        .post(
            "/api/tenant/users",
            Some(&token),
            json!({"username": "member0", "password": "Secret123"}),
        )
        .await;
    assert_eq!(dup_status, StatusCode::BAD_REQUEST, "{dup_body}");

    // Consistency handler also runs its SQLite inspection via util::blocking.
    app.seed_chunks(&tenant_id, &[("c1", "hello deployment world")]);
    let (c_status, c_body) = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(c_status, StatusCode::OK, "{c_body}");
    assert_eq!(c_body["status"], json!("ok"));
    assert!(c_body["core_logic_report"].is_array(), "{c_body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cluster_status_uses_unified_node_id_and_decision_model_env() {
    // Only test in this binary that mutates process env vars (integration test binaries are separate processes).
    std::env::remove_var("DECISION_MODEL");
    std::env::set_var("NODE_ID", "fx-w5-shared-node");
    std::env::set_var("HOSTNAME", "fx-w5-hostname-should-not-win");

    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("carol").await;

    let (status, cs) = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{cs}");
    assert_eq!(cs["node_id"], json!(byrag_rag::util::node_id()));
    assert_eq!(cs["node_id"], json!("fx-w5-shared-node"));
    assert_eq!(
        cs["models"]["decision"]["model"],
        json!("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16")
    );
    assert_eq!(cs["models"]["decision"]["configured"], json!(true));
    assert_eq!(
        cs["neo4j"]["reachable"],
        cs["neo4j"]["available"],
        "reachable and available share one probe result"
    );

    std::env::set_var("DECISION_MODEL", "  vendor/custom-decision-9b  ");
    let (status, cs) = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{cs}");
    assert_eq!(
        cs["models"]["decision"]["model"],
        json!("vendor/custom-decision-9b")
    );

    // Blank/whitespace-only value falls back to the documented default.
    std::env::set_var("DECISION_MODEL", "   ");
    let (_, cs) = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(
        cs["models"]["decision"]["model"],
        json!("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16")
    );

    std::env::remove_var("DECISION_MODEL");
    std::env::remove_var("NODE_ID");
}

#[test]
fn compose_files_enforce_deployment_security_invariants() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cluster = std::fs::read_to_string(root.join("docker-compose.rust.yml"))
        .expect("read docker-compose.rust.yml");
    let single = std::fs::read_to_string(root.join("docker-compose.rust.single.yml"))
        .expect("read docker-compose.rust.single.yml");

    for (name, raw) in [
        ("docker-compose.rust.yml", &cluster),
        ("docker-compose.rust.single.yml", &single),
    ] {
        let text = raw
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !text.contains("allkeys-lru"),
            "{name} must not configure allkeys-lru"
        );
        assert!(
            !text.contains("password123"),
            "{name} must not ship password123 defaults"
        );
        assert!(
            !text.contains("\"6379:6379\"") && !text.contains("\"6333:6333\""),
            "{name} must not bind data stores to 0.0.0.0"
        );
        assert!(
            text.contains("${AUTH_SECRET_KEY:?"),
            "{name} must require AUTH_SECRET_KEY"
        );
        assert!(
            text.contains("${NEO4J_PASSWORD:?"),
            "{name} must require NEO4J_PASSWORD"
        );
        assert!(
            text.contains("${QDRANT_API_KEY:?") && text.contains("QDRANT__SERVICE__API_KEY"),
            "{name} must require and wire Qdrant API key"
        );
        assert!(
            text.contains("${BIND_ADDR:-127.0.0.1}"),
            "{name} API host ports default to loopback"
        );
    }

    assert!(cluster.contains("\"--maxmemory-policy\"") && cluster.contains("\"volatile-lru\""));
    assert!(cluster.contains("\"--requirepass\""));
    assert!(cluster.contains("${REDIS_PASSWORD:?"));
    assert!(cluster.contains("CMD-SHELL"));
    assert!(cluster.contains("REDISCLI_AUTH=\\\"$$REDIS_PASSWORD\\\""));
    assert!(cluster.contains("redis-cli ping | grep -q PONG"));
    assert!(cluster.contains("redis://:${REDIS_PASSWORD}@redis:6379/0"));
    assert!(!single.contains("redis://:${REDIS_PASSWORD}"), "single has no Redis");
}
