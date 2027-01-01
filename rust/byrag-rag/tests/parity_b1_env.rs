//! Process-environment rate-limit switch tests (isolated in their own test binary
//! so `set_var("DISABLE_RATE_LIMIT", ...)` cannot race with parallel tests in other files).

mod common;

use axum::http::StatusCode;
use common::{Options, TestApp};
use serde_json::json;

#[tokio::test]
async fn disable_rate_limit_env_disables_pipeline_limits_without_bootstrap() {
    std::env::set_var("DISABLE_RATE_LIMIT", "1");
    let app = TestApp::start(Options {
        query_rate_limit: "2",
        build_rate_limit: "2",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&user), &[("s0", "rate limit seed")]);
    for i in 0..8 {
        let (status, body) = app
            .post("/api/query", Some(&token), json!({"question": "hi"}))
            .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "request {i} bypasses query limit: {body}"
        );
    }
    std::env::remove_var("DISABLE_RATE_LIMIT");
}

#[tokio::test]
async fn node_role_and_node_id_env_override_in_cluster_status() {
    std::env::set_var("NODE_ROLE", "worker");
    std::env::set_var("NODE_ID", "custom-node-01");
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    let (_, cs) = app.get("/api/cluster/status", Some(&token)).await;
    std::env::remove_var("NODE_ROLE");
    std::env::remove_var("NODE_ID");
    assert_eq!(cs["node_role"], "worker");
    assert_eq!(cs["node_id"], "custom-node-01");
}

#[tokio::test]
async fn static_fallback_when_index_missing_in_custom_static_dir() {
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    let tmp = tempfile::tempdir().unwrap();
    std::env::set_var("BYRAG_STATIC_DIR", tmp.path());
    let app = TestApp::start(Options::default()).await;
    let response = app
        .router
        .clone()
        .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let ct = response
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    std::env::remove_var("BYRAG_STATIC_DIR");
    assert!(ct.starts_with("text/plain"), "{ct}");
    assert_eq!(
        String::from_utf8_lossy(&bytes),
        "BY_RAG_V2 API is running. Visit /docs for OpenAPI documentation."
    );
}
