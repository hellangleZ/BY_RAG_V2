//! Additional parity, edge-case and security tests for `/graph/*` endpoints.

#![allow(dead_code)]

mod common;

use axum::http::StatusCode;
use common::{responses_reply, Options, Reply, TestApp};
use serde_json::{json, Value};

async fn user_token(app: &TestApp, username: &str) -> (String, String) {
    let user = app
        .state
        .auth
        .register(username, "Passw0rd", Some("Security Tenant"))
        .expect("register");
    let token = app
        .state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .expect("token");
    (user.tenant_id, token)
}

fn all_statements(app: &TestApp) -> Vec<(String, Value)> {
    app.mock
        .all_requests()
        .into_iter()
        .filter(|r| r.path.ends_with("/tx/commit"))
        .flat_map(|r| {
            r.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|s| {
                    (
                        s["statement"].as_str().unwrap_or_default().to_string(),
                        s["parameters"].clone(),
                    )
                })
        })
        .collect()
}

#[tokio::test]
async fn put_ontology_ignores_client_supplied_tenant_id_and_corrupt_file_falls_back() {
    let app = TestApp::start(Options::default()).await;
    let (tenant, token) = user_token(&app, "ont_tenant_a").await;

    let payload = json!({
        "tenant_id": "another_tenant",
        "entity_types": [{"name": "Widget", "label": "部件"}],
        "relation_types": [{"name": "LINKS", "label": "连接"}]
    });
    let (status, bytes) = app
        .send("PUT", "/graph/ontology", Some(&token), Some(payload))
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(!app
        .state
        .config
        .tenant_data_root
        .join("another_tenant")
        .join("ontology.json")
        .exists());
    assert!(app
        .state
        .config
        .tenant_data_root
        .join(&tenant)
        .join("ontology.json")
        .exists());

    // Corrupt file on disk -> general preset fallback (never 500).
    let path = app
        .state
        .config
        .tenant_data_root
        .join(&tenant)
        .join("ontology.json");
    std::fs::write(&path, "{\"entity_types\": \"not a list\"}").unwrap();
    let (status, loaded) = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(loaded["name"], "general");
}

#[tokio::test]
async fn upstream_neo4j_errors_are_sanitized_across_endpoints() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = user_token(&app, "sanitizer_user").await;
    app.mock.always(
        "neo4j.search",
        Reply::json(
            500,
            json!({ "errors": [{ "message": "bolt://secret-host:7687 user neo4j password topsecret123" }] }),
        ),
    );
    app.mock.always(
        "neo4j.stats",
        Reply::json(
            500,
            json!({ "errors": [{ "message": "bolt://secret-host:7687 password topsecret123" }] }),
        ),
    );

    for (method, path, body) in [
        ("GET", "/graph/stats", None),
        ("GET", "/graph/data", None),
        ("GET", "/graph/documents", None),
        ("GET", "/graph/ontology/audit", None),
        ("GET", "/graph/dedup/candidates", None),
        ("DELETE", "/graph", None),
        ("DELETE", "/graph/documents/doc.txt", None),
        ("POST", "/graph/migrate-legacy", Some(json!({}))),
        (
            "POST",
            "/graph/dedup/merge",
            Some(json!({"surviving_name": "A", "merged_name": "B"})),
        ),
    ] {
        let (status, bytes) = app.send(method, path, Some(&token), body).await;
        assert_ne!(
            status,
            StatusCode::OK,
            "{method} {path} should fail upstream"
        );
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains("secret-host"),
            "{method} {path} leaked host: {text}"
        );
        assert!(
            !text.contains("topsecret123"),
            "{method} {path} leaked password: {text}"
        );
        assert!(
            !text.contains("bolt://"),
            "{method} {path} leaked bolt URI: {text}"
        );
    }
}

#[tokio::test]
async fn dedup_merge_rename_collision_keeps_surviving_name() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "merge_collision").await;

    app.mock.always(
        "neo4j.search",
        Reply::dynamic(|request| {
            let stmts = request.body["statements"].as_array().cloned().unwrap_or_default();
            let results: Vec<Value> = stmts
                .iter()
                .map(|stmt| {
                    let cypher = stmt["statement"].as_str().unwrap_or_default();
                    if cypher.contains("AS s_name") {
                        json!({"columns": ["s_name", "m_name"], "data": [{"row": ["Alice", "Alicia"]}]})
                    } else if cypher.contains("RETURN count(e) AS c") {
                        // Collision found: another entity already has `new_name`.
                        json!({"columns": ["c"], "data": [{"row": [1]}]})
                    } else {
                        json!({"columns": [], "data": []})
                    }
                })
                .collect();
            Reply::ok(json!({"results": results, "errors": []}))
        }),
    );

    // Rename collision is rejected cleanly (422) with ZERO write statements sent,
    // so survivor `Alice` and merged `Alicia` both remain untouched.
    let (status, merged) = app
        .post(
            "/graph/dedup/merge",
            Some(&token),
            json!({
                "surviving_name": "Alice",
                "merged_name": "Alicia",
                "new_name": "Bob"
            }),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{merged}");
    assert!(merged["detail"].is_string(), "{merged}");

    let stmts = all_statements(&app);
    assert!(!stmts.is_empty());
    for (cypher, params) in &stmts {
        assert_eq!(params["tenant_id"], tenant);
        assert!(!cypher.contains("DETACH DELETE"), "no write on collision: {cypher}");
        assert!(!cypher.contains("SET s."), "no write on collision: {cypher}");
        assert!(!cypher.contains("MERGE ("), "no write on collision: {cypher}");
    }
}

#[tokio::test]
async fn dedup_confirm_invalid_llm_json_returns_similarity_fallback() {
    // feat `cf5edef` `confirm_duplicate_with_llm`: invalid model JSON NEVER falls back
    // to a blind similarity score (which caused false auto-merges); it abstains.
    let app = TestApp::start(Options::default()).await;
    let (_, token) = user_token(&app, "bad_llm_dedup").await;
    app.mock
        .always("llm.responses", responses_reply("not a json object at all"));
    let (status, res) = app
        .post(
            "/graph/dedup/confirm",
            Some(&token),
            json!({
                "entity1": {"name": "城东村", "aliases": []},
                "entity2": {"name": "城东镇", "aliases": []}
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{res}");
    assert_eq!(res["are_duplicates"], false, "{res}");
    assert_eq!(res["skip"], true, "{res}");
    assert_eq!(res["confidence"], json!(0.0), "{res}");
}


#[tokio::test]
async fn build_file_sanitizes_traversal_filename_and_never_interpolates_in_cypher() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "traversal_user").await;
    app.mock.always(
        "llm.responses",
        responses_reply("{\"entities\":[{\"name\":\"X\",\"type\":\"Concept\"}],\"relations\":[]}"),
    );

    let filename = "../../etc/passwd OR 1=1;.txt";
    let mut body = Vec::new();
    body.extend_from_slice(b"--B\r\n");
    body.extend_from_slice(
        format!("Content-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n\r\n")
            .as_bytes(),
    );
    body.extend_from_slice(b"alice and bob know each other");
    body.extend_from_slice(b"\r\n--B--\r\n");

    let (status, raw) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, "multipart/form-data; boundary=B")),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&raw));

    for (cypher, params) in all_statements(&app) {
        assert!(
            !cypher.contains("OR 1=1"),
            "filename must not be interpolated: {cypher}"
        );
        assert!(
            !cypher.contains(".."),
            "no traversal path in Cypher: {cypher}"
        );
        assert_eq!(params["tenant_id"], tenant);
        let source = params["source"].as_str().unwrap_or_default();
        assert!(!source.contains('/'), "basename only: {source}");
        assert_eq!(source, format!("{tenant}:passwd OR 1=1;.txt"));
    }
}

#[tokio::test]
async fn migrate_legacy_unconfigured_database_returns_503() {
    static MIG_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    let _lock = MIG_ENV_LOCK.lock().await;
    let prev_admin = std::env::var("BYRAG_ADMIN_USERS").ok();
    std::env::set_var("BYRAG_ADMIN_USERS", "mig_offline");
    struct Restore(Option<String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            match self.0.take() {
                Some(v) => std::env::set_var("BYRAG_ADMIN_USERS", v),
                None => std::env::remove_var("BYRAG_ADMIN_USERS"),
            }
        }
    }
    let _restore = Restore(prev_admin);

    let app = TestApp::start(Options::default()).await;
    let (_, token) = user_token(&app, "mig_offline").await;
    let (status, body) = app
        .post(
            "/graph/migrate-legacy",
            Some(&token),
            json!({ "from_group_id": "g" }),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body["detail"].as_str().unwrap().contains("NEO4J_HTTP_URL"));
    assert_eq!(app.mock.total_requests(), 0);
}

#[tokio::test]
async fn graph_data_and_dedup_return_graceful_offline_when_neo4j_tcp_unreachable() {
    // Configured HTTP URL + unreachable bolt URI (TCP probe fails).
    let base = TestApp::start(Options::default()).await;
    let dir = base.dir.path().to_path_buf();
    let config = byrag_rag::Config::from_lookup(|key| match key {
        "BYRAG_AUTH_SECRET_KEY" => Some("mock-signing-secret".to_string()),
        "AUTH_DB_PATH" => Some(dir.join("auth.db").to_string_lossy().into_owned()),
        "TENANT_DATA_ROOT" => Some(dir.join("td").to_string_lossy().into_owned()),
        "BYRAG_BCRYPT_COST" => Some("4".to_string()),
        // Port 1 on 127.0.0.1 is closed.
        "NEO4J_HTTP_URL" => Some(base.mock.url("/neo4j/tx/commit")),
        "NEO4J_URI" => Some("bolt://127.0.0.1:1".to_string()),
        _ => None,
    });
    let state = byrag_rag::AppState::new(config).unwrap();
    let router = byrag_rag::http::router(state.clone());
    let user = state
        .auth
        .register("bolt_offline", "Passw0rd", Some("BO"))
        .unwrap();
    let token = state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();

    for path in [
        "/graph/stats",
        "/graph/data",
        "/graph/documents",
        "/graph/dedup/candidates",
    ] {
        let req = axum::http::Request::builder()
            .uri(path)
            .header("Authorization", format!("Bearer {token}"))
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = tower::ServiceExt::oneshot(router.clone(), req)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = http_body_util::BodyExt::collect(resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["neo4j_available"], false, "{path}: {value}");
    }
    assert_eq!(
        base.mock.total_requests(),
        0,
        "no HTTP queries when TCP probe fails"
    );
}
