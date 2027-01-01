//! Route-coverage check: every `/graph/*` route from Python `api.py` is mounted and authenticated.

#![allow(dead_code)]

mod common;

use axum::http::StatusCode;
use common::{Options, TestApp};
use serde_json::{json, Value};

#[tokio::test]
async fn all_python_graph_routes_are_registered_and_require_auth() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let user = app
        .state
        .auth
        .register("route_check", "Passw0rd", Some("Route Tenant"))
        .unwrap();
    let token = app
        .state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();

    // All 22 @app.<verb>("/graph...") routes in api.py.
    let routes: [(&str, &str, Option<Value>); 22] = [
        ("GET", "/graph/ontology", None),
        (
            "PUT",
            "/graph/ontology",
            Some(json!({"entity_types": [], "relation_types": []})),
        ),
        ("GET", "/graph/ontology/presets", None),
        ("POST", "/graph/ontology/presets/general", Some(json!({}))),
        (
            "POST",
            "/graph/ontology/suggest",
            Some(json!({"sample_text": "a sample text long enough to pass twenty chars"})),
        ),
        ("GET", "/graph/ontology/audit", None),
        ("GET", "/graph/health", None),
        (
            "POST",
            "/graph/build",
            Some(json!({"text": "Alice works at Acme."})),
        ),
        ("POST", "/graph/build-file", None),
        ("GET", "/graph/data", None),
        ("GET", "/graph/documents", None),
        ("DELETE", "/graph/documents/notes.md", None),
        ("DELETE", "/graph", None),
        ("GET", "/graph/dedup/candidates", None),
        (
            "POST",
            "/graph/dedup/confirm",
            Some(json!({"entity1": {"name": "A"}, "entity2": {"name": "A"}})),
        ),
        (
            "POST",
            "/graph/dedup/merge",
            Some(json!({"surviving_name": "A", "merged_name": "B"})),
        ),
        ("POST", "/graph/migrate-legacy", Some(json!({}))),
        ("GET", "/graph/search?q=Alice", None),
        ("GET", "/graph/entity/Alice/relations", None),
        ("GET", "/graph/path?from_entity=Alice&to_entity=Acme", None),
        ("GET", "/graph/entity/Alice/neighbors", None),
        ("GET", "/graph/stats", None),
    ];

    for (method, path, body) in routes {
        // Unauthenticated requests must never be 200 and never 404/405 (auth runs first).
        let (unauth_status, _) = app.send(method, path, None, body.clone()).await;
        assert_eq!(
            unauth_status,
            StatusCode::UNAUTHORIZED,
            "unauthenticated {method} {path} must return 401, got {unauth_status}"
        );

        let (status, resp_body) = app.send(method, path, Some(&token), body).await;
        let body_val: Value = serde_json::from_slice(&resp_body).unwrap_or(Value::Null);
        assert!(
            !(status == StatusCode::NOT_FOUND && body_val["detail"] == "Not Found"),
            "{method} {path} returned router 404: {body_val}"
        );
        assert_ne!(
            status,
            StatusCode::METHOD_NOT_ALLOWED,
            "{method} {path} returned 405: {body_val}"
        );
    }
}
