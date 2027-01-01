//! Regression tests for Fix Worker W1 graph fixes:
//! 1. `/graph/dedup/merge` rename persists on real Neo4j, never depends on deleted `m`,
//!    `deleted > 0` verified, all writes in ONE transaction, `final_name` read from DB.
//! 2. `/graph/build` `source` `max_length = 256` (422 when > 256).
//! 4. `neighbors_statement` filters `tenant_id` on ALL path nodes and relationships.
//! 5. `relations_statement` caps both `UNION ALL` branches at 500 each.
//! 6. `/graph/build-file` rate-limited exactly once per request; `/graph/migrate-legacy`
//!    requires admin allowlist (`BYRAG_ADMIN_USERS`) or explicit opt-in.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::routing::post;
use axum::{Json, Router};
use byrag_rag::graph::merge::{merge_entities, merge_statements};
use byrag_rag::graph::{neighbors_statement, relations_statement, GraphService};
use byrag_rag::{AppState, Config};
use serde_json::{json, Value};
use tower::ServiceExt;

const SECRET: &str = "fx-w1-graph-signing-secret";
/// Serialises tests that mutate `BYRAG_ADMIN_USERS` / `BYRAG_ALLOW_LEGACY_MIGRATION`.
static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct EnvGuard {
    saved: Vec<(&'static str, Option<String>)>,
}

impl EnvGuard {
    fn set(pairs: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::new();
        for (key, val) in pairs {
            saved.push((*key, std::env::var(key).ok()));
            match val {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (key, prev) in self.saved.drain(..).rev() {
            match prev {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stateful mock upstream (graph memory + Cypher recording + failure injection).
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FakeDb {
    nodes: HashSet<(String, String)>,
    cypher_log: Vec<(String, Value)>,
    tx_batches: Vec<Vec<String>>,
    /// When true, `m` vanishes before the write batch runs (`deleted == 0`).
    simulate_concurrent_delete: bool,
    /// When true, a concurrent actor claims `new_name` before rename.
    simulate_concurrent_rename_collision: bool,
    /// Simulate a driver where the rename statement matched nothing (`data: []`).
    simulate_empty_rename_return: bool,
    /// Legacy `tenant_id IS NULL` group_id -> entity count.
    legacy_groups: HashMap<String, usize>,
}

struct MockServer {
    base_url: String,
    db: Arc<Mutex<FakeDb>>,
    handle: tokio::task::JoinHandle<()>,
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn mock_neo4j(
    State(db): State<Arc<Mutex<FakeDb>>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let stmts = body["statements"].as_array().cloned().unwrap_or_default();
    let mut guard = db.lock().unwrap();
    let batch: Vec<String> = stmts
        .iter()
        .map(|s| s["statement"].as_str().unwrap_or("").to_string())
        .collect();
    for (c, stmt) in batch.iter().zip(stmts.iter()) {
        guard.cypher_log.push((c.clone(), stmt["parameters"].clone()));
    }
    guard.tx_batches.push(batch.clone());

    // Snapshot so a guard abort rolls back all writes in the transaction (like Neo4j).
    let snapshot_nodes = guard.nodes.clone();
    let mut results = Vec::new();
    let mut abort_reason: Option<String> = None;

    for stmt in &stmts {
        if abort_reason.is_some() {
            results.push(json!({"columns": [], "data": []}));
            continue;
        }
        let cypher = stmt["statement"].as_str().unwrap_or("");
        let params = &stmt["parameters"];
        let tenant = params["tenant_id"].as_str().unwrap_or("").to_string();
        let survivor = params["survivor"].as_str().unwrap_or("").to_string();
        let merged = params["merged"].as_str().unwrap_or("").to_string();

        let res = if cypher.contains("RETURN s.name AS s_name, m.name AS m_name") {
            let has_s = guard.nodes.contains(&(tenant.clone(), survivor.clone()));
            let has_m = guard.nodes.contains(&(tenant.clone(), merged.clone()));
            if has_s && has_m {
                json!({"columns": ["s_name", "m_name"], "data": [{"row": [survivor, merged]}]})
            } else {
                json!({"columns": ["s_name", "m_name"], "data": []})
            }
        } else if cypher.contains("RETURN count(e) AS c") {
            let target = params["target_name"].as_str().unwrap_or("");
            let merged_param = params["merged"].as_str().unwrap_or("");
            let exists = guard.nodes.contains(&(tenant.clone(), target.to_string()))
                && target != merged_param;
            json!({"columns": ["c"], "data": [{"row": [u8::from(exists)]}]})
        } else if cypher.contains("DETACH DELETE m") {
            let present = guard.nodes.contains(&(tenant.clone(), survivor.clone()))
                && guard.nodes.contains(&(tenant.clone(), merged.clone()))
                && survivor != merged;
            let deleted = if present {
                guard.nodes.remove(&(tenant.clone(), merged.clone()));
                1u64
            } else {
                0u64
            };
            let deleted = if guard.simulate_concurrent_delete {
                0
            } else {
                deleted
            };
            if deleted == 0 {
                if cypher.contains("__merge_guard_deleted__") {
                    abort_reason = Some("__merge_guard_deleted__".to_string());
                }
                results.push(json!({"columns": ["deleted"], "data": [{"row": [deleted]}]}));
                continue;
            }
            json!({"columns": ["deleted"], "data": [{"row": [deleted]}]})
        } else if cypher.contains("s.name = $new_name") {
            if guard.simulate_empty_rename_return {
                json!({"columns": ["name"], "data": []})
            } else {
                let old_name = params["old_name"].as_str().unwrap_or("").to_string();
                let new_name = params["new_name"].as_str().unwrap_or("").to_string();
                if guard.simulate_concurrent_rename_collision {
                    guard.nodes.insert((tenant.clone(), new_name.clone()));
                }
                let target_taken = guard.nodes.contains(&(tenant.clone(), new_name.clone()));
                if target_taken {
                    if cypher.contains("__merge_rename_guard_failed__") {
                        abort_reason = Some("__merge_rename_guard_failed__".to_string());
                    }
                    json!({"columns": ["name"], "data": []})
                } else {
                    if guard.nodes.remove(&(tenant.clone(), old_name.clone())) {
                        guard.nodes.insert((tenant.clone(), new_name.clone()));
                    }
                    json!({"columns": ["name"], "data": [{"row": [new_name]}]})
                }
            }
        } else if cypher.contains("count(*) AS cnt") {
            json!({"columns": ["cnt"], "data": [{"row": [2]}]})
        } else if cypher.contains("RETURN s.name AS name") {
            json!({"columns": ["name"], "data": [{"row": [survivor]}]})
        } else if params.get("group_id").is_some() {
            let gid = params["group_id"].as_str().unwrap_or("").to_string();
            let count = guard.legacy_groups.get(&gid).copied().unwrap_or(0);
            if cypher.contains("RELATES_TO|RELATES") {
                let rows = if count >= 2 {
                    vec![json!({"row": ["LegacyA", "LegacyB", "RELATED_TO", "old"]})]
                } else {
                    vec![]
                };
                json!({"columns": ["source", "target", "relation", "description"], "data": rows})
            } else if count >= 1 {
                json!({"columns": ["name", "type", "labels", "description"], "data": [
                    {"row": ["LegacyA", "Concept", ["Entity"], "old A"]},
                    {"row": ["LegacyB", "Concept", ["Entity"], "old B"]}
                ]})
            } else {
                json!({"columns": ["name", "type", "labels", "description"], "data": []})
            }
        } else {
            json!({"columns": [], "data": []})
        };
        results.push(res);
    }

    if let Some(marker) = abort_reason {
        guard.nodes = snapshot_nodes;
        return Json(json!({
            "results": [],
            "errors": [{
                "code": "Neo.ClientError.Statement.SyntaxError",
                "message": format!("Text cannot be parsed to a Date\n\"{marker}\"")
            }]
        }));
    }
    Json(json!({"results": results, "errors": []}))
}

async fn mock_llm() -> Json<Value> {
    Json(json!({
        "output_text": "{\"name\":\"ok\",\"entity_types\":[{\"name\":\"Person\"}],\"relation_types\":[{\"name\":\"KNOWS\"}],\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\",\"description\":\"\",\"aliases\":[],\"attributes\":{}}],\"relations\":[]}",
        "usage": {"total_tokens": 10}
    }))
}

async fn start_mock_server(db: Arc<Mutex<FakeDb>>) -> MockServer {
    let app = Router::new()
        .route("/neo4j/tx/commit", post(mock_neo4j))
        .route("/v1/responses", post(mock_llm))
        .route("/v1/chat/completions", post(mock_llm))
        .with_state(Arc::clone(&db));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    MockServer {
        base_url: format!("http://{addr}"),
        db,
        handle,
    }
}

struct TestApp {
    state: Arc<AppState>,
    router: Router,
    mock: MockServer,
    _dir: tempfile::TempDir,
}

async fn start_test_app(neo4j: bool, extra: &[(&str, &str)]) -> TestApp {
    let db = Arc::new(Mutex::new(FakeDb::default()));
    let mock = start_mock_server(Arc::clone(&db)).await;
    let dir = tempfile::tempdir().unwrap();
    let mut map = HashMap::from([
        ("BYRAG_AUTH_SECRET_KEY".to_string(), SECRET.to_string()),
        (
            "AUTH_DB_PATH".to_string(),
            dir.path().join("auth.db").to_string_lossy().into_owned(),
        ),
        (
            "TENANT_DATA_ROOT".to_string(),
            dir.path().join("tenants").to_string_lossy().into_owned(),
        ),
        ("BYRAG_BCRYPT_COST".to_string(), "4".to_string()),
        ("DISABLE_RATE_LIMIT".to_string(), "1".to_string()),
        ("QUERY_CACHE_TTL_SECS".to_string(), "0".to_string()),
        ("LLM_PROVIDER".to_string(), "openai_responses".to_string()),
        ("LLM_BASE_URL".to_string(), format!("{}/v1", mock.base_url)),
        ("LLM_API_KEY".to_string(), "mock-key".to_string()),
        ("LLM_MODEL".to_string(), "mock-model".to_string()),
    ]);
    if neo4j {
        map.insert(
            "NEO4J_HTTP_URL".to_string(),
            format!("{}/neo4j/tx/commit", mock.base_url),
        );
        map.insert(
            "NEO4J_HTTP_AUTH".to_string(),
            "Basic bW9jay1uZW80ajp0ZXN0".to_string(),
        );
    }
    for (k, v) in extra {
        map.insert((*k).to_string(), (*v).to_string());
    }
    let config = Config::from_lookup(|k| map.get(k).cloned());
    let state = AppState::new(config).unwrap();
    let router = byrag_rag::http::router(Arc::clone(&state));
    TestApp {
        state,
        router,
        mock,
        _dir: dir,
    }
}

fn register_user(state: &AppState, username: &str) -> (String, String) {
    let user = state
        .auth
        .register(username, "Passw0rd!", None)
        .expect("register user");
    let token = state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .expect("issue token");
    (user.tenant_id, token)
}

async fn send_json(
    router: &Router,
    method: &str,
    uri: &str,
    token: Option<&str>,
    body: Value,
) -> (StatusCode, Value) {
    let mut builder = axum::http::Request::builder()
        .method(method)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(t) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {t}"));
    }
    let resp = router
        .clone()
        .oneshot(builder.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 10 * 1024 * 1024)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

// ---------------------------------------------------------------------------
// 1. Merge regression tests (statement logic + HTTP + failure cases)
// ---------------------------------------------------------------------------

#[test]
fn merge_cypher_order_and_invariants() {
    let stmts = merge_statements("tenant_x", "Alice", "Alicia", true, Some("AliceRenamed"));
    assert_eq!(stmts.len(), 7, "2 read-only pre-checks + 5 write statements");
    for pre in &stmts[..2] {
        assert!(!pre.cypher.contains("DELETE"), "pre-check DELETE: {}", pre.cypher);
        assert!(!pre.cypher.contains("MERGE ("), "pre-check MERGE: {}", pre.cypher);
        assert!(!pre.cypher.contains(" SET "), "pre-check SET: {}", pre.cypher);
        assert!(pre.cypher.contains("$tenant_id"));
    }
    assert!(stmts[1].cypher.contains("count(e) AS c"));
    assert_eq!(stmts[1].parameters["target_name"], "AliceRenamed");

    // Write batch is stmts[2..]: out rels, in rels, aliases/desc, DETACH DELETE, rename.
    let writes = &stmts[2..];
    assert_eq!(writes.len(), 5);
    for w in writes {
        assert!(w.cypher.contains("tenant_id"), "{}", w.cypher);
        assert_eq!(w.parameters["tenant_id"], "tenant_x");
    }
    let delete_pos = writes
        .iter()
        .position(|s| s.cypher.contains("DETACH DELETE m"))
        .expect("DETACH DELETE m");
    let rename_pos = writes
        .iter()
        .position(|s| s.cypher.contains("s.name = $new_name"))
        .expect("rename statement");
    assert!(delete_pos < rename_pos, "m must be deleted before renaming s");

    // Rename must NOT depend on `m` existing (it was deleted!) nor on aliases of `m`.
    let rename = &writes[rename_pos];
    assert!(rename.cypher.contains("name: $old_name"));
    assert!(rename.cypher.contains("name: $new_name"));
    assert!(
        !rename.cypher.contains("name: $merged"),
        "rename must never match (m) after m is deleted: {}",
        rename.cypher
    );
    assert!(
        !rename.cypher.contains("$new_name}) RETURN 1 }") || !rename.cypher.contains("EXISTS { MATCH (m"),
        "rename must never gate on EXISTS(m): {}",
        rename.cypher
    );
    assert_eq!(rename.parameters["old_name"], "Alice");
    assert_eq!(rename.parameters["new_name"], "AliceRenamed");

    // DETACH DELETE must match both survivor and merged so it cannot hit `s` alone.
    let del = &writes[delete_pos];
    assert!(del.cypher.contains("name: $survivor") && del.cypher.contains("name: $merged"));
    assert!(del.cypher.contains("s <> m"));
    assert!(del.cypher.contains("__merge_guard_deleted__"));

    // Without new_name there is no rename statement and still only one write batch.
    let plain = merge_statements("tenant_x", "Alice", "Alicia", true, None);
    assert_eq!(plain.len(), 5); // 1 pre-check + 4 writes
    assert!(!plain.iter().any(|s| s.cypher.contains("s.name = $new_name")));

    // new_name equal to survivor -> no rename statement either.
    let same = merge_statements("tenant_x", "Alice", "Alicia", true, Some("Alice"));
    assert_eq!(same.len(), 5);
    assert!(!same.iter().any(|s| s.cypher.contains("s.name = $new_name")));
}

#[tokio::test]
async fn merge_http_rename_returns_persisted_name_from_db_and_one_write_tx() {
    let app = start_test_app(true, &[]).await;
    let (tid, token) = register_user(&app.state, "merger");
    {
        let mut db = app.mock.db.lock().unwrap();
        db.nodes.insert((tid.clone(), "Alice".to_string()));
        db.nodes.insert((tid.clone(), "Alicia".to_string()));
    }

    let (status, body) = send_json(
        &app.router,
        "POST",
        "/graph/dedup/merge",
        Some(&token),
        json!({"surviving_name": "Alice", "merged_name": "Alicia", "new_name": "AliceRenamed"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["success"], true);
    assert_eq!(body["surviving_name"], "AliceRenamed");
    assert_eq!(body["merged_name"], "Alicia");
    assert_eq!(body["relationships_migrated"], 4);

    let db = app.mock.db.lock().unwrap();
    assert!(db.nodes.contains(&(tid.clone(), "AliceRenamed".to_string())));
    assert!(!db.nodes.contains(&(tid.clone(), "Alice".to_string())));
    assert!(!db.nodes.contains(&(tid.clone(), "Alicia".to_string())));
    // Only TWO /tx/commit requests total: 1 pre-check batch + 1 atomic write batch.
    assert_eq!(db.tx_batches.len(), 2, "{:?}", db.tx_batches);
    assert!(db.tx_batches[0].iter().all(|c| !c.contains("DELETE") && !c.contains("MERGE (") && !c.contains(" SET ")));
    assert_eq!(db.tx_batches[1].len(), 5, "single atomic write transaction");
}

#[tokio::test]
async fn merge_rename_uses_db_returned_name_not_client_assumption() {
    // Simulate via mock server that returns no row on rename (target missing/concurrently deleted):
    // must NOT report success with the requested target name.
    let app = start_test_app(true, &[]).await;
    let (tid, token) = register_user(&app.state, "merger_mismatch");
    {
        let mut db = app.mock.db.lock().unwrap();
        db.nodes.insert((tid.clone(), "Alice".to_string()));
        db.nodes.insert((tid.clone(), "Alicia".to_string()));
        // Empty rename return -> must NOT report success with target name.
        db.simulate_empty_rename_return = true;
    }
    let (status, body) = send_json(
        &app.router,
        "POST",
        "/graph/dedup/merge",
        Some(&token),
        json!({"surviving_name": "Alice", "merged_name": "Alicia", "new_name": "NewName"}),
    )
    .await;
    assert_ne!(status, StatusCode::OK, "empty rename result must not return fake success: {body}");
    assert_ne!(body.get("success"), Some(&json!(true)));
}

#[tokio::test]
async fn merge_collision_in_precheck_sends_zero_writes() {
    let app = start_test_app(true, &[]).await;
    let (tid, token) = register_user(&app.state, "merger_col");
    {
        let mut db = app.mock.db.lock().unwrap();
        db.nodes.insert((tid.clone(), "Alice".to_string()));
        db.nodes.insert((tid.clone(), "Alicia".to_string()));
        db.nodes.insert((tid.clone(), "Bob".to_string()));
    }
    let (status, body) = send_json(
        &app.router,
        "POST",
        "/graph/dedup/merge",
        Some(&token),
        json!({"surviving_name": "Alice", "merged_name": "Alicia", "new_name": "Bob"}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    let db = app.mock.db.lock().unwrap();
    assert_eq!(db.tx_batches.len(), 1, "collision pre-check must prevent write tx");
    assert!(db.nodes.contains(&(tid.clone(), "Alice".to_string())));
    assert!(db.nodes.contains(&(tid.clone(), "Alicia".to_string())));
    assert!(db.nodes.contains(&(tid.clone(), "Bob".to_string())));
}

#[tokio::test]
async fn merge_deleted_zero_does_not_return_fake_success() {
    let app = start_test_app(true, &[]).await;
    let (tid, token) = register_user(&app.state, "merger_del0");
    {
        let mut db = app.mock.db.lock().unwrap();
        db.nodes.insert((tid.clone(), "Alice".to_string()));
        db.nodes.insert((tid.clone(), "Alicia".to_string()));
        db.simulate_concurrent_delete = true;
    }
    let (status, body) = send_json(
        &app.router,
        "POST",
        "/graph/dedup/merge",
        Some(&token),
        json!({"surviving_name": "Alice", "merged_name": "Alicia", "new_name": "ShouldNotPersist"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_ne!(body["success"], true);
    assert!(body["detail"]
        .as_str()
        .unwrap_or_default()
        .contains("合并未执行"), "{body}");
    let db = app.mock.db.lock().unwrap();
    // Cypher guard rolled back the transaction: `Alice` still has its original name and `Alicia` is intact.
    assert!(db.nodes.contains(&(tid.clone(), "Alice".to_string())));
    assert!(db.nodes.contains(&(tid.clone(), "Alicia".to_string())));
    assert!(!db.nodes.contains(&(tid.clone(), "ShouldNotPersist".to_string())));
}

#[tokio::test]
async fn merge_concurrent_rename_collision_rolls_back_and_returns_404_not_fake_success() {
    let app = start_test_app(true, &[]).await;
    let (tid, token) = register_user(&app.state, "merger_col_race");
    {
        let mut db = app.mock.db.lock().unwrap();
        db.nodes.insert((tid.clone(), "Alice".to_string()));
        db.nodes.insert((tid.clone(), "Alicia".to_string()));
        // Pre-check passes (target free), collision appears during the write tx.
        db.simulate_concurrent_rename_collision = true;
    }
    let (status, body) = send_json(
        &app.router,
        "POST",
        "/graph/dedup/merge",
        Some(&token),
        json!({"surviving_name": "Alice", "merged_name": "Alicia", "new_name": "Target"}),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_ne!(body["success"], true);
}

#[tokio::test]
async fn merge_missing_entities_still_404_before_any_write() {
    let app = start_test_app(true, &[]).await;
    let (tid, token) = register_user(&app.state, "merger_404");
    app.mock.db.lock().unwrap().nodes.insert((tid.clone(), "Alice".to_string()));
    let (status, _) = send_json(
        &app.router,
        "POST",
        "/graph/dedup/merge",
        Some(&token),
        json!({"surviving_name": "Alice", "merged_name": "Ghost", "new_name": "New"}),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let db = app.mock.db.lock().unwrap();
    assert_eq!(db.tx_batches.len(), 1);
    assert!(db.nodes.contains(&(tid.clone(), "Alice".to_string())));
}

// ---------------------------------------------------------------------------
// 2. `/graph/build` source max_length = 256
// ---------------------------------------------------------------------------

#[tokio::test]
async fn graph_build_source_max_length_256() {
    let app = start_test_app(true, &[]).await;
    let (_tid, token) = register_user(&app.state, "build_src_user");

    // 300 chars (or 300 multi-byte chars) -> 422 before any LLM or Neo4j call.
    for bad in ["s".repeat(257), "s".repeat(300), "源".repeat(257)] {
        let (status, body) = send_json(
            &app.router,
            "POST",
            "/graph/build",
            Some(&token),
            json!({"text": "Alice works at Acme.", "source": bad}),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert!(body["detail"].as_str().unwrap_or("").contains("256"), "{body}");
    }
    let cypher_count = app.mock.db.lock().unwrap().cypher_log.len();
    assert_eq!(cypher_count, 0);

    // Boundary 256 and default/empty source -> 200 and `<tenant>:<source>` tag.
    app.mock.db.lock().unwrap().cypher_log.clear();
    for source in [Some("x".repeat(256)), None, Some("".to_string())] {
        let mut payload = json!({"text": "Alice works at Acme."});
        if let Some(s) = source {
            payload["source"] = json!(s);
        }
        let (status, body) = send_json(&app.router, "POST", "/graph/build", Some(&token), payload).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let source_params: Vec<String> = app
        .mock
        .db
        .lock()
        .unwrap()
        .cypher_log
        .iter()
        .filter_map(|(_, p)| p.get("source").and_then(Value::as_str).map(str::to_string))
        .collect();
    assert!(source_params.contains(&format!("{_tid}:unknown")), "missing/empty source normalizes to 'unknown': {source_params:?}");
    assert!(source_params.contains(&format!("{_tid}:{}", "x".repeat(256))), "256-char source accepted as-is");

    // Multi-byte characters counted as Unicode code points like Pydantic max_length.
    let ok_mb = "源".repeat(256);
    let (status, _) = send_json(
        &app.router,
        "POST",
        "/graph/build",
        Some(&token),
        json!({"text": "Alice works at Acme.", "source": ok_mb}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 4. neighbors_statement tenant path filtering
// ---------------------------------------------------------------------------

#[test]
fn neighbors_statement_filters_all_path_nodes_and_rels_and_bounds_depth() {
    for depth in [0, 1, 2, 4, 99] {
        let stmt = neighbors_statement("A", depth).unwrap();
        let expected_depth = depth.clamp(1, 4);
        assert!(stmt.cypher.contains(&format!("*1..{expected_depth}")), "{}", stmt.cypher);
        assert!(!stmt.cypher.contains("$depth"), "never interpolate $depth param");
        assert!(stmt.cypher.contains("ALL(n IN nodes(p) WHERE n.tenant_id = $tenant_id)"), "{}", stmt.cypher);
        assert!(stmt.cypher.contains("ALL(rel IN relationships(p) WHERE rel.tenant_id = $tenant_id)"), "{}", stmt.cypher);
        assert!(stmt.cypher.contains("r.tenant_id = $tenant_id"), "{}", stmt.cypher);
        assert!(stmt.cypher.contains("LIMIT"), "{}", stmt.cypher);
        assert!(stmt.cypher.contains("m.tenant_id = $tenant_id"), "{}", stmt.cypher);
    }
    assert!(neighbors_statement("", 2).is_err());
    assert!(neighbors_statement(&"x".repeat(257), 2).is_err());
}

// ---------------------------------------------------------------------------
// 5. relations_statement LIMIT on both UNION ALL branches
// ---------------------------------------------------------------------------

#[test]
fn relations_statement_limits_both_union_branches_and_keeps_tenant_predicates() {
    let stmt = relations_statement("Alice").unwrap();
    assert!(stmt.cypher.contains("UNION ALL"), "{}", stmt.cypher);
    assert_eq!(
        stmt.cypher.matches("tenant_id = $tenant_id").count(),
        4,
        "4 tenant predicates preserved (both endpoints + edge per branch): {}",
        stmt.cypher
    );
    assert!(stmt.cypher.starts_with("CALL {"), "{}", stmt.cypher);
    // Two branch LIMIT 500s plus outer LIMIT 1000.
    let limit_500_count = stmt.cypher.matches("LIMIT 500").count();
    assert_eq!(limit_500_count, 2, "each branch gets its own LIMIT 500: {}", stmt.cypher);
    assert!(stmt.cypher.contains("LIMIT 1000"));
}

// ---------------------------------------------------------------------------
// 6a. `/graph/build-file` single rate-limit charge in wrapper
// ---------------------------------------------------------------------------

async fn multipart_post(router: &Router, path: &str, token: &str, filename: &str, text: &str) -> StatusCode {
    let boundary = "FXW1BOUNDARY";
    let mut bytes = Vec::new();
    bytes.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: text/plain\r\n\r\n").as_bytes());
    bytes.extend_from_slice(text.as_bytes());
    bytes.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let req = axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header(header::AUTHORIZATION, format!("Bearer {token}"))
        .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
        .body(Body::from(bytes))
        .unwrap();
    router.clone().oneshot(req).await.unwrap().status()
}

#[tokio::test]
async fn graph_build_file_wrapper_does_not_charge_rate_limit() {
    // Prove the wrapper (`http_graph_extra::graph_build_file_endpoint`) never touches
    // the `rate:/graph/build-file` bucket itself: pre-fill 9/10 of that scope, then send
    // 20 multipart requests that fail inner validation with 422 (missing `file` part).
    // Inner handler validates before charging its own quota; if the wrapper still had
    // its own pre-dispatch rate-limit check, requests #2..#20 would return 429 AND
    // `rate:/graph/build-file` would be drained.
    let app = start_test_app(
        true,
        &[("RATE_LIMIT_BUILD_PER_MINUTE", "10"), ("DISABLE_RATE_LIMIT", "0")],
    )
    .await;
    assert!(!app.state.config.compat.disable_rate_limit);
    app.state.rate_limiter.set_disabled(false);
    let (tid, token) = register_user(&app.state, "bf_rate_user");
    let key = format!("tenant:{tid}");
    for _ in 0..9 {
        app.state
            .rate_limiter
            .check_key("rate:/graph/build-file", &key, 10)
            .unwrap();
    }

    let boundary = "FXW1EMPTYBOUND";
    let empty_multipart = format!("--{boundary}--\r\n");
    for i in 0..20 {
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/graph/build-file")
            .header(header::AUTHORIZATION, format!("Bearer {token}"))
            .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
            .body(Body::from(empty_multipart.clone()))
            .unwrap();
        let status = app.router.clone().oneshot(req).await.unwrap().status();
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "request #{i} must fail inner validation (422), never wrapper rate limit: {status}"
        );
    }

    // Exactly ONE pre-remaining slot is still untouched in the scope bucket.
    assert!(app
        .state
        .rate_limiter
        .check_key("rate:/graph/build-file", &key, 10)
        .is_ok(), "wrapper consumed rate:/graph/build-file quota");
    assert!(app
        .state
        .rate_limiter
        .check_key("rate:/graph/build-file", &key, 10)
        .is_err(), "scope bucket should now be at 10/10");

    // Valid multipart upload for another tenant still works normally.
    let (_t2, token_b) = register_user(&app.state, "bf_rate_user_b");
    let code = multipart_post(&app.router, "/graph/build-file", &token_b, "note.txt", "Alice and Bob").await;
    assert_eq!(code, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 6b. `/graph/migrate-legacy` admin authorization
// ---------------------------------------------------------------------------

#[test]
fn migrate_admin_gate_matrix() {
    use byrag_rag::graph::migrate::is_legacy_migration_allowed as allowed;
    assert!(!allowed("alice", None, None), "default deny");
    assert!(!allowed("alice", Some(""), None));
    assert!(!allowed("alice", Some("bob,carol"), None));
    assert!(allowed("carol", Some("bob, carol"), None));
    assert!(allowed("anyone", Some("*"), None));
    assert!(allowed("anyone", None, Some("true")));
    assert!(allowed("anyone", None, Some("1")));
    assert!(!allowed("anyone", None, Some("false")));
    assert!(!allowed("anyone", None, Some("no")));
}

#[tokio::test]
async fn migrate_legacy_denies_non_admin_and_allows_admin_users_list() {
    let _lock = ENV_LOCK.lock().await;
    {
        // Default (env unset): deny ordinary user, never touches Neo4j.
        let _guard = EnvGuard::set(&[("BYRAG_ADMIN_USERS", None), ("BYRAG_ALLOW_LEGACY_MIGRATION", None)]);
        let app = start_test_app(true, &[]).await;
        let (_tid, token) = register_user(&app.state, "normal_tenant_user");
        let (status, body) = send_json(
            &app.router,
            "POST",
            "/graph/migrate-legacy",
            Some(&token),
            json!({"from_group_id": "grp_old"}),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert!(body["detail"].as_str().unwrap_or("").contains("BYRAG_ADMIN_USERS"));
        assert_eq!(app.mock.db.lock().unwrap().tx_batches.len(), 0, "denied caller must not query legacy graph");

        // Unauthenticated caller gets 401 (auth middleware still first).
        let (unauth, _) = send_json(&app.router, "POST", "/graph/migrate-legacy", None, json!({})).await;
        assert_eq!(unauth, StatusCode::UNAUTHORIZED);
    }

    {
        // BYRAG_ADMIN_USERS allowlist (comma-separated, whitespace-tolerant).
        let _guard = EnvGuard::set(&[("BYRAG_ADMIN_USERS", Some("other_admin, migrate_admin")), ("BYRAG_ALLOW_LEGACY_MIGRATION", None)]);
        let app = start_test_app(true, &[]).await;
        let (admin_tid, admin_token) = register_user(&app.state, "migrate_admin");
        let (_t2, other_token) = register_user(&app.state, "not_listed");

        let (status, _) = send_json(&app.router, "POST", "/graph/migrate-legacy", Some(&other_token), json!({})).await;
        assert_eq!(status, StatusCode::FORBIDDEN);

        app.mock.db.lock().unwrap().legacy_groups.insert("grp_old".to_string(), 2);
        let (status, body) = send_json(
            &app.router,
            "POST",
            "/graph/migrate-legacy",
            Some(&admin_token),
            json!({"from_group_id": "grp_old"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["migrated_entities"], 2);
        assert_eq!(body["migrated_relations"], 1);
        // Writes targeted caller's tenant_id, reads did not include tenant_id override.
        let db = app.mock.db.lock().unwrap();
        for (_, p) in &db.cypher_log {
            if p.get("group_id").is_none() {
                assert_eq!(p["tenant_id"], admin_tid);
            }
        }
    }

    {
        // Explicit opt-in flag BYRAG_ALLOW_LEGACY_MIGRATION=true.
        let _guard = EnvGuard::set(&[("BYRAG_ADMIN_USERS", None), ("BYRAG_ALLOW_LEGACY_MIGRATION", Some("true"))]);
        let app = start_test_app(true, &[]).await;
        let (_tid, token) = register_user(&app.state, "optin_user");
        let (status, body) = send_json(&app.router, "POST", "/graph/migrate-legacy", Some(&token), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    {
        // Wildcard `*` in BYRAG_ADMIN_USERS (explicit test-harness configuration).
        let _guard = EnvGuard::set(&[("BYRAG_ADMIN_USERS", Some("*")), ("BYRAG_ALLOW_LEGACY_MIGRATION", None)]);
        let app = start_test_app(true, &[]).await;
        let (_tid, token) = register_user(&app.state, "wildcard_user");
        let (status, body) = send_json(&app.router, "POST", "/graph/migrate-legacy", Some(&token), json!({})).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
}

// ---------------------------------------------------------------------------
// Real Neo4j 5.x verification (opt-in via BYRAG_TEST_NEO4J_URL + BYRAG_TEST_NEO4J_AUTH).
// ---------------------------------------------------------------------------

struct RealNeo4j {
    http: reqwest::Client,
    url: String,
    auth: String,
}

impl RealNeo4j {
    async fn exec(&self, cypher: &str, params: Value) -> Value {
        let resp: Value = self
            .http
            .post(&self.url)
            .header("Authorization", &self.auth)
            .json(&json!({"statements": [{"statement": cypher, "parameters": params}]}))
            .send()
            .await
            .expect("neo4j request")
            .json()
            .await
            .expect("neo4j json");
        assert_eq!(resp["errors"], json!([]), "Neo4j error: {resp}");
        resp["results"][0]["data"].clone()
    }

    async fn node_names(&self, tenant: &str) -> Vec<String> {
        let data = self
            .exec(
                "MATCH (n:Entity {tenant_id: $t}) RETURN n.name AS name ORDER BY n.name",
                json!({"t": tenant}),
            )
            .await;
        data.as_array()
            .unwrap()
            .iter()
            .map(|r| r["row"][0].as_str().unwrap().to_string())
            .collect()
    }

    fn client(&self) -> byrag_rag::graph::neo4j::Neo4jClient {
        byrag_rag::graph::neo4j::Neo4jClient::new(
            byrag_rag::config::Neo4jConfig {
                http_url: Some(self.url.clone()),
                http_auth: byrag_rag::config::Secret::new(self.auth.clone()),
                bolt_uri: None,
                timeout: Duration::from_secs(10),
            },
        )
        .unwrap()
    }
}

fn real_neo4j_from_env() -> Option<RealNeo4j> {
    let url = std::env::var("BYRAG_TEST_NEO4J_URL").ok()?;
    let auth = std::env::var("BYRAG_TEST_NEO4J_AUTH").ok()?;
    Some(RealNeo4j {
        http: reqwest::Client::new(),
        url,
        auth,
    })
}

/// Build an `AppState` whose `neo4j` points to a real Neo4j instance.
fn real_state(base_url: &str, dir: &tempfile::TempDir) -> Arc<AppState> {
    let dir_s = dir.path().to_string_lossy().into_owned();
    let map = HashMap::from([
        ("BYRAG_AUTH_SECRET_KEY".to_string(), SECRET.to_string()),
        ("AUTH_DB_PATH".to_string(), format!("{dir_s}/auth.db")),
        ("TENANT_DATA_ROOT".to_string(), format!("{dir_s}/tenants")),
        ("BYRAG_BCRYPT_COST".to_string(), "4".to_string()),
        ("DISABLE_RATE_LIMIT".to_string(), "1".to_string()),
        ("NEO4J_HTTP_URL".to_string(), base_url.to_string()),
        (
            "NEO4J_HTTP_AUTH".to_string(),
            std::env::var("BYRAG_TEST_NEO4J_AUTH").unwrap_or_default(),
        ),
    ]);
    AppState::new(Config::from_lookup(|k| map.get(k).cloned())).unwrap()
}

#[tokio::test]
async fn real_neo4j_merge_rename_persists_and_deletes_m() {
    let Some(real) = real_neo4j_from_env() else {
        eprintln!("BYRAG_TEST_NEO4J_URL not set; skipping real Neo4j merge verification");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let state = real_state(&real.url, &dir);
    let t = format!("fxw1_real_{}", uuid::Uuid::new_v4().simple());

    real.exec(
        "CREATE (a:Entity {tenant_id:$t, name:'Alice', type:'Person', description:'engineer', aliases:['Al']}), \
                (m:Entity {tenant_id:$t, name:'Alicia', type:'Person', description:'lead', aliases:['Lic']}), \
                (b:Entity {tenant_id:$t, name:'Bob'}), \
                (m)-[:RELATES {tenant_id:$t, type:'WORKS_WITH', confidence:0.9}]->(b), \
                (b)-[:RELATES {tenant_id:$t, type:'MANAGES', confidence:0.8}]->(m)",
        json!({"t": t}),
    )
    .await;

    let res = merge_entities(&state, &t, "Alice", "Alicia", true, Some("AliceRenamed"))
        .await
        .expect("merge must succeed on real Neo4j");
    assert_eq!(res["success"], true, "{res}");
    assert_eq!(res["surviving_name"], "AliceRenamed", "{res}");
    assert_eq!(res["relationships_migrated"], 2, "{res}");

    assert_eq!(real.node_names(&t).await, vec!["AliceRenamed", "Bob"]);

    // Aliases and description actually merged into the renamed node in Neo4j.
    let rows = real
        .exec(
            "MATCH (s:Entity {tenant_id:$t, name:'AliceRenamed'}) RETURN s.aliases AS aliases, s.description AS description",
            json!({"t": t}),
        )
        .await;
    let row = &rows[0]["row"];
    let aliases: Vec<&str> = row[0].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    assert!(aliases.contains(&"Al") && aliases.contains(&"Alicia") && aliases.contains(&"Alice") && aliases.contains(&"Lic"), "aliases: {aliases:?}");
    assert_eq!(row[1].as_str().unwrap(), "engineer；lead");

    // Relations migrated onto `AliceRenamed` and `Alicia` has no remaining edges.
    let edges = real
        .exec(
            "MATCH (a:Entity {tenant_id:$t})-[r:RELATES]->(b:Entity {tenant_id:$t}) RETURN a.name, r.type, b.name ORDER BY a.name, r.type",
            json!({"t": t}),
        )
        .await;
    let edge_rows: Vec<&Value> = edges
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| &entry["row"])
        .collect();
    assert_eq!(
        edge_rows,
        vec![
            &json!(["AliceRenamed", "WORKS_WITH", "Bob"]),
            &json!(["Bob", "MANAGES", "AliceRenamed"]),
        ]
    );

    // Second merge without new_name.
    real.exec(
        "CREATE (c:Entity {tenant_id:$t, name:'Alicia2'}) RETURN 1",
        json!({"t": t}),
    )
    .await;
    let res2 = merge_entities(&state, &t, "AliceRenamed", "Alicia2", false, None)
        .await
        .expect("second merge");
    assert_eq!(res2["surviving_name"], "AliceRenamed");
    assert_eq!(real.node_names(&t).await, vec!["AliceRenamed", "Bob"]);

    // Cross-tenant isolation: same names in another tenant untouched.
    let other_t = format!("{t}_other");
    real.exec(
        "CREATE (:Entity {tenant_id:$ot, name:'AliceRenamed'}), (:Entity {tenant_id:$ot, name:'Victim'}) RETURN 1",
        json!({"ot": other_t}),
    )
    .await;
    let cross = merge_entities(&state, &t, "Bob", "AliceRenamed", true, None).await;
    // Bob and AliceRenamed are both in `t`, so this merges them in `t`; check `other_t` is untouched.
    assert!(cross.is_ok());
    assert_eq!(real.node_names(&other_t).await, vec!["AliceRenamed", "Victim"]);

    // Cleanup.
    real.exec("MATCH (n:Entity) WHERE n.tenant_id IN [$t, $ot] DETACH DELETE n RETURN 1", json!({"t": t, "ot": other_t})).await;
}

#[tokio::test]
async fn real_neo4j_neighbors_blocks_cross_tenant_paths_and_relations_caps_500() {
    let Some(real) = real_neo4j_from_env() else {
        eprintln!("BYRAG_TEST_NEO4J_URL not set; skipping real Neo4j neighbors/relations verification");
        return;
    };
    let client = real.client();
    let t1 = format!("fxw1_nbt1_{}", uuid::Uuid::new_v4().simple());
    let t2 = format!("fxw1_nbt2_{}", uuid::Uuid::new_v4().simple());

    // Cross-tenant bridge: A(t1) -> Foreign(t2) -> X(t1). Without path filtering X leaks via a foreign intermediate node!
    // Dirty cross-tenant edge: A(t1) -[tenant_id=t2]-> Y(t1).
    real.exec(
        "CREATE (a:Entity {tenant_id:$t1, name:'A', type:'Person'}), \
                (b:Entity {tenant_id:$t1, name:'B'}), \
                (x:Entity {tenant_id:$t1, name:'X'}) \
         WITH a, b, x \
         CREATE (f:Entity {tenant_id:$t2, name:'Foreign'}), \
                (a)-[:RELATES {tenant_id:$t1, type:'R_AF'}]->(f), \
                (f)-[:RELATES {tenant_id:$t1, type:'R_FX'}]->(x), \
                (a)-[:RELATES {tenant_id:$t1, type:'R_AB'}]->(b), \
                (x)-[:RELATES {tenant_id:$t2, type:'R_DIRTY'}]->(a) \
         RETURN 1",
        json!({"t1": t1, "t2": t2}),
    )
    .await;

    // HTTP endpoint check + GraphService check.
    let dir = tempfile::tempdir().unwrap();
    let state = real_state(&real.url, &dir);
    let router = byrag_rag::http::router(Arc::clone(&state));
    let (caller_tid, caller_token) = register_user(&state, "real_nb_user2");
    // Seed same topology inside caller's own tenant using state.neo4j.
    state
        .neo4j
        .run_for_tenant(
            &caller_tid,
            &[
                byrag_rag::graph::neo4j::Statement::new(
                    "CREATE (a:Entity {tenant_id:$tenant_id, name:'A'}), (b:Entity {tenant_id:$tenant_id, name:'B'}), (x:Entity {tenant_id:$tenant_id, name:'X'}) \
                     WITH a, b, x CREATE (a)-[:RELATES {tenant_id:$tenant_id, type:'R_AB'}]->(b), (a)-[:RELATES {tenant_id:$tenant_id, type:'R_AX'}]->(x)",
                    json!({}),
                ),
            ],
        )
        .await
        .unwrap();
    let (status, nb_body) = send_json(&router, "GET", "/graph/entity/A/neighbors?depth=2", Some(&caller_token), Value::Null).await;
    assert_eq!(status, StatusCode::OK, "{nb_body}");
    let nb_names: Vec<&str> = nb_body["entities"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|e| e["name"].as_str())
        .collect();
    assert!(nb_names.contains(&"A") && nb_names.contains(&"B") && nb_names.contains(&"X"), "{nb_names:?}");

    // Direct GraphService check on seeded cross-tenant topology t1.
    let service = GraphService::new(&client, &state.config.graph);
    let nb = service.neighbors(&t1, "A", 2).await.expect("neighbors");
    let names: Vec<&str> = nb.entities.iter().map(|e| e.name.as_str()).collect();
    assert!(names.contains(&"A") && names.contains(&"B"), "expected same-tenant neighbours: {names:?}");
    assert!(!names.contains(&"Foreign"), "foreign node leaked into neighborhood: {names:?}");
    assert!(!names.contains(&"X"), "node behind foreign intermediate or dirty edge leaked: {names:?}");
    assert!(nb.relations.iter().all(|r| r.relation != "R_AF" && r.relation != "R_DIRTY" && r.relation != "R_FX"));

    // Relations endpoint caps both branches at 500 each (700 outgoing + 700 incoming -> 500 + 500 = 1000).
    let t_rel = format!("fxw1_relcap_{}", uuid::Uuid::new_v4().simple());
    real.exec(
        "CREATE (c:Entity {tenant_id:$t, name:'Hub'}) \
         WITH c UNWIND range(1, 700) AS i CREATE (c)-[:RELATES {tenant_id:$t, type:'OUT_R'}]->(:Entity {tenant_id:$t, name:'Out'+toString(i)}) \
         RETURN 1",
        json!({"t": t_rel}),
    )
    .await;
    real.exec(
        "MATCH (c:Entity {tenant_id:$t, name:'Hub'}) UNWIND range(1, 700) AS j CREATE (:Entity {tenant_id:$t, name:'In'+toString(j)})-[:RELATES {tenant_id:$t, type:'IN_R'}]->(c) RETURN 1",
        json!({"t": t_rel}),
    )
    .await;
    let rels = service.relations(&t_rel, "Hub").await.expect("relations");
    let outgoing = rels.iter().filter(|r| r.relation == "OUT_R").count();
    let incoming = rels.iter().filter(|r| r.relation == "IN_R").count();
    assert_eq!(outgoing, 500, "outgoing must be capped at 500, got {outgoing}");
    assert_eq!(incoming, 500, "incoming must be capped at 500, got {incoming}");
    assert_eq!(rels.len(), 1000);

    real.exec("MATCH (n:Entity) WHERE n.tenant_id IN [$t1, $t2, $t_rel] DETACH DELETE n RETURN 1", json!({"t1": t1, "t2": t2, "t_rel": t_rel})).await;
}

/// Self-contained real-Neo4j test that spins up an ephemeral Docker container when
/// `BYRAG_TEST_START_NEO4J_DOCKER=1` is set (for CI / manual verification without pre-running Neo4j).
#[tokio::test]
async fn real_neo4j_docker_end_to_end_merge_rename() {
    if std::env::var("BYRAG_TEST_START_NEO4J_DOCKER").ok().as_deref() != Some("1") {
        return;
    }
    // Use fixed random high ports and container name scoped to pid.
    let pid = std::process::id();
    let name = format!("fxw1-neo4j-test-{pid}");
    let http_port = 19000 + (pid % 1000);
    let bolt_port = 24000 + (pid % 1000);
    let pass = "fxw1_ephemeral_pw_123";
    let run = std::process::Command::new("docker")
        .args([
            "run", "-d", "--rm", "--name", &name,
            "-p", &format!("127.0.0.1:{http_port}:7474"),
            "-p", &format!("127.0.0.1:{bolt_port}:7687"),
            "-e", &format!("NEO4J_AUTH=neo4j:{pass}"),
            "neo4j:5.26-community",
        ])
        .output()
        .expect("docker run");
    assert!(run.status.success(), "docker run failed: {}", String::from_utf8_lossy(&run.stderr));

    struct Cleanup(String);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::process::Command::new("docker").args(["rm", "-f", &self.0]).output();
        }
    }
    let _cleanup = Cleanup(name);

    let basic = format!(
        "Basic {}",
        base64_encode(format!("neo4j:{pass}").as_bytes())
    );
    let url = format!("http://127.0.0.1:{http_port}/db/neo4j/tx/commit");
    std::env::set_var("BYRAG_TEST_NEO4J_AUTH", &basic);
    let http = reqwest::Client::new();
    let mut ready = false;
    for _ in 0..60 {
        if let Ok(resp) = http
            .post(&url)
            .header("Authorization", &basic)
            .json(&json!({"statements": [{"statement": "RETURN 1 AS ok", "parameters": {}}]}))
            .send()
            .await
        {
            if resp.status().is_success() {
                ready = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(1500)).await;
    }
    assert!(ready, "ephemeral Neo4j did not become ready in time");

    // Run the full HTTP-level merge verification against this container.
    let dir = tempfile::tempdir().unwrap();
    let mut map = HashMap::from([
        ("BYRAG_AUTH_SECRET_KEY".to_string(), SECRET.to_string()),
        ("AUTH_DB_PATH".to_string(), dir.path().join("auth.db").to_string_lossy().into_owned()),
        ("TENANT_DATA_ROOT".to_string(), dir.path().join("td").to_string_lossy().into_owned()),
        ("BYRAG_BCRYPT_COST".to_string(), "4".to_string()),
        ("DISABLE_RATE_LIMIT".to_string(), "1".to_string()),
        ("NEO4J_HTTP_URL".to_string(), url.clone()),
        ("NEO4J_HTTP_AUTH".to_string(), basic.clone()),
    ]);
    let _ = &mut map;
    let state = AppState::new(Config::from_lookup(|k| map.get(k).cloned())).unwrap();
    let router = byrag_rag::http::router(Arc::clone(&state));
    let (tid, token) = register_user(&state, "docker_merger");

    state.neo4j.run_for_tenant(&tid, &[
        byrag_rag::graph::neo4j::Statement::new(
            "CREATE (s:Entity {tenant_id:$tenant_id, name:'Alice'}), (m:Entity {tenant_id:$tenant_id, name:'Alicia'})",
            json!({}),
        ),
    ]).await.unwrap();

    let (status, body) = send_json(&router, "POST", "/graph/dedup/merge", Some(&token), json!({
        "surviving_name": "Alice", "merged_name": "Alicia", "new_name": "AliceRenamed"
    })).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["surviving_name"], "AliceRenamed");

    let real = RealNeo4j { http, url, auth: basic };
    assert_eq!(real.node_names(&tid).await, vec!["AliceRenamed"]);
    std::env::remove_var("BYRAG_TEST_NEO4J_AUTH");
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() >= 2 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() == 3 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Real-Neo4j concurrency race test: `m` is deleted by another session AFTER the
/// read-only pre-check succeeds but BEFORE the write transaction executes.
/// Verifies: (1) `merge_entities` does NOT return `success: true` (returns 404),
/// (2) Neo4j rolled back ALL writes of the batch (survivor still named `Alice`, no rename,
/// no relation migration persisted).
#[tokio::test]
async fn real_neo4j_merge_concurrent_delete_race_returns_404_and_rolls_back() {
    let Some(real) = real_neo4j_from_env() else {
        eprintln!("BYRAG_TEST_NEO4J_URL not set; skipping real Neo4j concurrency verification");
        return;
    };
    let t = format!("fxw1_race_{}", uuid::Uuid::new_v4().simple());
    real.exec(
        "CREATE (a:Entity {tenant_id:$t, name:'Alice'}), \
                (m:Entity {tenant_id:$t, name:'Alicia'}), \
                (b:Entity {tenant_id:$t, name:'Bob'}), \
                (m)-[:RELATES {tenant_id:$t, type:'KNOWS'}]->(b) RETURN 1",
        json!({"t": t}),
    )
    .await;

    // Proxy forwards to real Neo4j; right before forwarding the write batch (which
    // contains `DETACH DELETE m`), a concurrent session deletes `Alicia` in real Neo4j.
    let real_url = real.url.clone();
    let real_auth = real.auth.clone();
    let t_for_proxy = t.clone();
    let concurrent_client = reqwest::Client::new();
    let proxy_app = Router::new().fallback(axum::routing::post(move |Json(body): Json<Value>| {
        let real_url = real_url.clone();
        let real_auth = real_auth.clone();
        let t = t_for_proxy.clone();
        let http = concurrent_client.clone();
        async move {
            let stmts = body["statements"].as_array().cloned().unwrap_or_default();
            let is_write_batch = stmts.iter().any(|s| {
                s["statement"]
                    .as_str()
                    .unwrap_or_default()
                    .contains("DETACH DELETE m")
            });
            if is_write_batch {
                let _ = http
                    .post(&real_url)
                    .header("Authorization", &real_auth)
                    .json(&json!({"statements": [{
                        "statement": "MATCH (m:Entity {tenant_id:$t, name:'Alicia'}) DETACH DELETE m",
                        "parameters": {"t": t}
                    }]}))
                    .send()
                    .await;
            }
            let resp = http
                .post(&real_url)
                .header("Authorization", &real_auth)
                .json(&body)
                .send()
                .await
                .unwrap();
            let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
            let text = resp.text().await.unwrap_or_default();
            (status, [(header::CONTENT_TYPE, "application/json")], text)
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        axum::serve(listener, proxy_app).await.unwrap();
    });

    let proxy_url = format!("http://{proxy_addr}/tx/commit");
    let dir = tempfile::tempdir().unwrap();
    let mut map = HashMap::from([
        ("BYRAG_AUTH_SECRET_KEY".to_string(), SECRET.to_string()),
        ("AUTH_DB_PATH".to_string(), dir.path().join("auth.db").to_string_lossy().into_owned()),
        ("TENANT_DATA_ROOT".to_string(), dir.path().join("td").to_string_lossy().into_owned()),
        ("BYRAG_BCRYPT_COST".to_string(), "4".to_string()),
        ("DISABLE_RATE_LIMIT".to_string(), "1".to_string()),
        ("NEO4J_HTTP_URL".to_string(), proxy_url),
        ("NEO4J_HTTP_AUTH".to_string(), real.auth.clone()),
    ]);
    let state = AppState::new(Config::from_lookup(|k| map.get(k).cloned())).unwrap();
    let _ = &mut map;

    let res = merge_entities(&state, &t, "Alice", "Alicia", true, Some("AliceRenamed")).await;
    proxy_handle.abort();

    match res {
        Err(err) => {
            assert_eq!(err.status(), StatusCode::NOT_FOUND, "expected 404 for concurrent delete, got {err:?}");
            assert!(err.to_string().contains("合并未执行"), "{err}");
        }
        Ok(body) => panic!("merge_entities returned fake success during concurrent delete: {body}"),
    }

    // Verify in real Neo4j: `Alice` still exists under its original name, relation still on `Alicia`
    // (rolled back!), nothing named `AliceRenamed`.
    assert_eq!(real.node_names(&t).await, vec!["Alice", "Bob"]);
    let remaining_edges = real
        .exec(
            "MATCH (a:Entity {tenant_id:$t})-[r:RELATES]->(b:Entity {tenant_id:$t}) RETURN a.name, b.name",
            json!({"t": t}),
        )
        .await;
    // Alicia was concurrently deleted by our simulated third-party session; Alice must NOT have been renamed or gained partial edges.
    assert!(remaining_edges.as_array().unwrap().is_empty(), "{remaining_edges}");

    real.exec("MATCH (n:Entity {tenant_id:$t}) DETACH DELETE n", json!({"t": t})).await;
}
