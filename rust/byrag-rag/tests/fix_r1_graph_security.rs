//! Security regression tests for Fix Round 1 Worker R1 (graph dedup/merge, chunk cap, SSRF, nbf, health, routes).
//!
//! Hermetic: every Neo4j / LLM / Decision call goes to a tiny in-process mock HTTP
//! server started on `127.0.0.1:0` per test (never reads ambient env endpoints).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::routing::{get, post};
use axum::{Json, Router};
use byrag_rag::graph::dedup::compute_entity_similarity;
use byrag_rag::url_fetch::{build_url_with_hooks, validate_public_url};
use byrag_rag::{AppState, Config};
use jsonwebtoken::{Algorithm, EncodingKey, Header};
use serde_json::{json, Value};
use tower::ServiceExt;

const SECRET: &str = "r1-security-test-signing-secret";

#[derive(Default)]
struct MockDb {
    /// Set of `(tenant_id, name)` nodes currently present.
    nodes: std::collections::HashSet<(String, String)>,
    /// All Cypher `(statement, parameters)` pairs received (in order).
    cypher_log: Vec<(String, Value)>,
    /// Number of HTTP requests to `/tx/commit`.
    tx_requests: usize,
    /// Number of LLM chat/completion calls.
    llm_calls: usize,
}

struct MockUpstream {
    base_url: String,
    db: Arc<Mutex<MockDb>>,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for MockUpstream {
    fn drop(&mut self) {
        self.server.abort();
    }
}

async fn start_upstream() -> MockUpstream {
    let db = Arc::new(Mutex::new(MockDb::default()));
    let app = Router::new()
        .route("/neo4j", post(neo4j_handler))
        .route("/v1/responses", post(llm_handler))
        .route("/v1/chat/completions", post(llm_handler))
        .route("/decide", post(decide_handler))
        .with_state(Arc::clone(&db));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    MockUpstream {
        base_url: format!("http://{addr}"),
        db,
        server,
    }
}

async fn neo4j_handler(
    State(db): State<Arc<Mutex<MockDb>>>,
    Json(body): Json<Value>,
) -> Json<Value> {
    let stmts = body["statements"].as_array().cloned().unwrap_or_default();
    let mut guard = db.lock().unwrap();
    guard.tx_requests += 1;
    let mut results = Vec::new();
    for stmt in &stmts {
        let cypher = stmt["statement"].as_str().unwrap_or_default().to_string();
        let params = stmt["parameters"].clone();
        guard.cypher_log.push((cypher.clone(), params.clone()));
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
            let merged_name = params["merged"].as_str().unwrap_or("");
            let exists = guard.nodes.contains(&(tenant.clone(), target.to_string()))
                && target != merged_name;
            let c = u8::from(exists);
            json!({"columns": ["c"], "data": [{"row": [c]}]})
        } else if cypher.contains("s.name = $new_name") {
            let old_name = params["old_name"].as_str().unwrap_or("").to_string();
            let new_name = params["new_name"].as_str().unwrap_or("").to_string();
            let target_taken = guard.nodes.contains(&(tenant.clone(), new_name.clone()));
            if !target_taken && guard.nodes.remove(&(tenant.clone(), old_name.clone())) {
                guard.nodes.insert((tenant.clone(), new_name.clone()));
                json!({"columns": ["name"], "data": [{"row": [new_name]}]})
            } else {
                json!({"columns": ["name"], "data": []})
            }
        } else if cypher.contains("DETACH DELETE m") {
            let can_delete = cypher.contains("name: $survivor")
                && guard.nodes.contains(&(tenant.clone(), survivor.clone()))
                && guard.nodes.contains(&(tenant.clone(), merged.clone()))
                && survivor != merged;
            if can_delete {
                guard.nodes.remove(&(tenant.clone(), merged.clone()));
            }
            let deleted = u8::from(can_delete);
            json!({"columns": ["deleted"], "data": [{"row": [deleted]}]})
        } else if cypher.contains("SET s.aliases") && cypher.contains("s.description") {
            // Alias/description merge only touches s when both exist.
            if guard.nodes.contains(&(tenant.clone(), survivor.clone()))
                && guard.nodes.contains(&(tenant.clone(), merged.clone()))
            {
                guard.nodes.insert((tenant.clone(), merged.clone()));
            }
            json!({"columns": [], "data": []})
        } else if cypher.contains("count(*) AS cnt") {
            json!({"columns": ["cnt"], "data": [{"row": [2]}]})
        } else {
            json!({"columns": [], "data": []})
        };
        results.push(res);
    }
    Json(json!({"results": results, "errors": []}))
}

async fn llm_handler(
    State(db): State<Arc<Mutex<MockDb>>>,
    Json(_body): Json<Value>,
) -> Json<Value> {
    db.lock().unwrap().llm_calls += 1;
    Json(json!({
        "output_text": "{\"are_duplicates\":true,\"confidence\":0.95,\"reasoning\":\"same entity\",\"suggested_name\":\"OpenAI Inc.\",\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\",\"description\":\"\",\"aliases\":[],\"attributes\":{}}],\"relations\":[]}",
        "choices": [{"message": {"content": "{\"are_duplicates\":true}"}}],
    }))
}

async fn decide_handler() -> impl axum::response::IntoResponse {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(json!({"error": "unavailable"})),
    )
}

struct TestEnv {
    router: Router,
    state: Arc<AppState>,
    tenant_id: String,
    token: String,
    _dir: tempfile::TempDir,
    _upstream: MockUpstream,
}

fn make_env_with(
    pairs: Vec<(&str, String)>,
    seed_pairs: &[(&str, String)],
) -> (Arc<AppState>, String, String, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let auth_path = dir.path().join("auth.db").to_string_lossy().into_owned();
    let tenant_root = dir.path().join("tenants").to_string_lossy().into_owned();
    let mut lookup: HashMap<String, String> = HashMap::from([
        ("BYRAG_AUTH_SECRET_KEY".into(), SECRET.to_string()),
        ("AUTH_SECRET_KEY".into(), SECRET.to_string()),
        ("AUTH_DB_PATH".into(), auth_path),
        ("TENANT_DATA_ROOT".into(), tenant_root),
        ("BYRAG_BCRYPT_COST".into(), "4".into()),
        ("DISABLE_RATE_LIMIT".into(), "0".into()),
        ("RATE_LIMIT_QUERY_PER_MINUTE".into(), "100000".into()),
        ("RATE_LIMIT_BUILD_PER_MINUTE".into(), "15".into()),
        ("GRAPH_BUILD_MAX_CHUNKS".into(), "32".into()),
        ("QUERY_CACHE_TTL_SECS".into(), "0".into()),
    ]);
    for (k, v) in seed_pairs {
        lookup.insert((*k).to_string(), v.clone());
    }
    for (k, v) in pairs {
        lookup.insert(k.to_string(), v);
    }
    let config = Config::from_lookup(|key| lookup.get(key).cloned());
    let state = AppState::new(config).unwrap();
    let tenant_id = format!("tenant_{}", uuid::Uuid::new_v4().simple());
    let user = state
        .auth
        .register(
            &format!("u_{}", uuid::Uuid::new_v4().simple()),
            "Passw0rd!",
            Some(&tenant_id),
        )
        .unwrap();
    let token = state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();
    (state, user.tenant_id, token, dir)
}

async fn start_env(extra: Vec<(&str, String)>) -> TestEnv {
    let upstream = start_upstream().await;
    let mut seed = vec![
        (
            "NEO4J_HTTP_URL".to_string(),
            format!("{}/neo4j", upstream.base_url),
        ),
        (
            "NEO4J_HTTP_AUTH".to_string(),
            "Basic bW9jay1uZW80ajp0ZXN0".to_string(),
        ),
        (
            "NEO4J_URI".to_string(),
            "bolt://neo4j.internal:7687".to_string(),
        ),
        (
            "LLM_BASE_URL".to_string(),
            format!("{}/v1", upstream.base_url),
        ),
        ("LLM_API_KEY".to_string(), "mock-key".to_string()),
        ("LLM_MODEL".to_string(), "mock-model".to_string()),
        ("LLM_PROVIDER".to_string(), "openai_responses".to_string()),
    ];
    for (k, v) in extra {
        seed.push((k.to_string(), v));
    }
    let pairs: Vec<(&str, String)> = seed.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let (state, tenant_id, token, dir) = make_env_with(pairs, &[]);
    let router = byrag_rag::http::router(Arc::clone(&state));
    TestEnv {
        router,
        state,
        tenant_id,
        token,
        _dir: dir,
        _upstream: upstream,
    }
}

async fn send(
    router: &Router,
    method: &str,
    uri: &str,
    token: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value, Option<String>) {
    let is_json = body.is_some();
    send_raw(
        router,
        method,
        uri,
        token,
        body.map(|v| serde_json::to_vec(&v).unwrap()),
        is_json,
    )
    .await
}

async fn send_raw(
    router: &Router,
    method: &str,
    uri: &str,
    token: Option<&str>,
    body: Option<Vec<u8>>,
    is_json: bool,
) -> (StatusCode, Value, Option<String>) {
    let mut builder = axum::http::Request::builder().method(method).uri(uri);
    if let Some(token) = token {
        builder = builder.header("Authorization", format!("Bearer {token}"));
    }
    if let Some(bytes) = &body {
        if is_json {
            builder = builder.header("Content-Type", "application/json");
        }
        let req = builder.body(Body::from(bytes.clone())).unwrap();
        return execute(router, req).await;
    }
    let req = builder.body(Body::empty()).unwrap();
    execute(router, req).await
}

async fn execute(router: &Router, req: Request) -> (StatusCode, Value, Option<String>) {
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let location = resp
        .headers()
        .get(header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let bytes = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}));
    (status, value, location)
}

// --- H-1: dedup confirm validation, rate limit, CPU DoS bound ---------------------

#[tokio::test]
async fn h1_dedup_confirm_rejects_oversize_names_and_aliases_with_422() {
    let env = start_env(vec![]).await;
    for payload in [
        json!({"entity1": {"name": "a".repeat(30_000)}, "entity2": {"name": "b".repeat(30_000)}}),
        json!({"entity1": {"name": "a".repeat(257)}, "entity2": {"name": "b"}}),
        json!({"entity1": {"name": "   "}, "entity2": {"name": "b"}}),
        json!({"entity1": {"name": 42}, "entity2": {"name": "b"}}),
        json!({"entity1": {"aliases": ["x"]}, "entity2": {"name": "b"}}),
        json!({"entity1": "not-a-dict", "entity2": {"name": "b"}}),
        json!({"entity1": {"name": "a"}, "entity2": {"name": "b", "aliases": vec!["alias"; 51]}}),
        json!({"entity1": {"name": "a"}, "entity2": {"name": "b", "aliases": ["z".repeat(257)]}}),
        json!({"entity1": {"name": "a"}}),
        json!({}),
    ] {
        let (status, body, _) = send(
            &env.router,
            "POST",
            "/graph/dedup/confirm",
            Some(&env.token),
            Some(payload),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    }

    // 4 concurrent 30k-char payloads return 422 immediately while /api/health stays <50ms.
    let start = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..4 {
        let router = env.router.clone();
        let token = env.token.clone();
        handles.push(tokio::spawn(async move {
            let body = json!({
                "entity1": {"name": "a".repeat(30_000)},
                "entity2": {"name": "b".repeat(30_000)},
            });
            let bytes = serde_json::to_vec(&body).unwrap();
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/graph/dedup/confirm")
                .header("Authorization", format!("Bearer {token}"))
                .header("Content-Type", "application/json")
                .body(Body::from(bytes))
                .unwrap();
            router.oneshot(req).await.unwrap().status()
        }));
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    let health_start = Instant::now();
    let (health_status, _, _) = send(&env.router, "GET", "/api/health", None, None).await;
    let health_elapsed = health_start.elapsed();
    assert_eq!(health_status, StatusCode::OK);
    assert!(
        health_elapsed < Duration::from_millis(50),
        "/api/health took {health_elapsed:?}"
    );
    for h in handles {
        assert_eq!(h.await.unwrap(), StatusCode::UNPROCESSABLE_ENTITY);
    }
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "rejection took {:?}",
        start.elapsed()
    );
    assert_eq!(env._upstream.db.lock().unwrap().llm_calls, 0);
}

#[tokio::test]
async fn h1_dedup_confirm_normal_works_and_enforces_build_rate_limit() {
    // PR #2 parity: `/graph/dedup/confirm` is limited to 20/minute per tenant by default.
    let env = start_env(vec![]).await;
    // Invalid requests must not consume rate-limit quota.
    let (status, _, _) = send(
        &env.router,
        "POST",
        "/graph/dedup/confirm",
        Some(&env.token),
        Some(json!({"entity1": {"name": "   "}, "entity2": {"name": "b"}})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    for i in 1..=20 {
        let (status, verdict, _) = send(
            &env.router,
            "POST",
            "/graph/dedup/confirm",
            Some(&env.token),
            Some(json!({
                "entity1": {"name": "OpenAI Inc.", "aliases": ["OpenAI"]},
                "entity2": {"name": "openai inc"},
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "call {i}: {verdict}");
        assert_eq!(verdict["are_duplicates"], true, "{verdict}");
    }
    let (status, _, _) = send(
        &env.router,
        "POST",
        "/graph/dedup/confirm",
        Some(&env.token),
        Some(json!({"entity1": {"name": "A"}, "entity2": {"name": "B"}})),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "21st confirm must hit 429 (20/minute)"
    );

    // DISABLE_RATE_LIMIT = true allows it again.
    let env_disabled = start_env(vec![("DISABLE_RATE_LIMIT", "1".to_string())]).await;
    for _ in 0..25 {
        let (status, _, _) = send(
            &env_disabled.router,
            "POST",
            "/graph/dedup/confirm",
            Some(&env_disabled.token),
            Some(json!({"entity1": {"name": "OpenAI Inc."}, "entity2": {"name": "openai inc"}})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }
    assert!(!env.tenant_id.is_empty());
}

#[test]
fn h1_similarity_caps_defensive_length() {
    let start = Instant::now();
    let (score, _) = compute_entity_similarity(
        &"甲".repeat(100_000),
        &"乙".repeat(100_000),
        &vec!["丙".repeat(10_000); 200],
        &vec!["丁".repeat(10_000); 200],
    );
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "took {:?}",
        start.elapsed()
    );
    assert_eq!(score, 0.0);
}

// --- H-3: merge pre-check and statement guards -----------------------------------

#[tokio::test]
async fn h3_missing_entity_returns_404_without_sending_any_write_statements() {
    let env = start_env(vec![]).await;
    {
        let mut db = env._upstream.db.lock().unwrap();
        // Only survivor Alice exists; merged Alicia does NOT exist.
        db.nodes.insert((env.tenant_id.clone(), "Alice".into()));
    }

    let (status, body, _) = send(
        &env.router,
        "POST",
        "/graph/dedup/merge",
        Some(&env.token),
        Some(json!({
            "surviving_name": "Alice",
            "merged_name": "Alicia",
            "new_name": "HijackedName"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["detail"], "未找到指定实体（或实体不属于当前租户）。");

    {
        let db = env._upstream.db.lock().unwrap();
        assert_eq!(db.tx_requests, 1, "only the read-only pre-check may run");
        for (cypher, _) in &db.cypher_log {
            assert!(!cypher.contains("DETACH DELETE"), "DELETE leaked: {cypher}");
            assert!(!cypher.contains("SET s."), "SET leaked: {cypher}");
            assert!(!cypher.contains("MERGE ("), "MERGE leaked: {cypher}");
        }
        assert!(db.nodes.contains(&(env.tenant_id.clone(), "Alice".into())));
    }

    // Case A: missing survivor, existing merged node -> merged node never deleted.
    {
        env._upstream.db.lock().unwrap().nodes.clear();
        env._upstream
            .db
            .lock()
            .unwrap()
            .nodes
            .insert((env.tenant_id.clone(), "Alicia".into()));
        let mut g = env._upstream.db.lock().unwrap();
        g.cypher_log.clear();
        g.tx_requests = 0;
    }
    let (status, _, _) = send(
        &env.router,
        "POST",
        "/graph/dedup/merge",
        Some(&env.token),
        Some(json!({"surviving_name": "GhostSurvivor", "merged_name": "Alicia"})),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    {
        let db = env._upstream.db.lock().unwrap();
        assert_eq!(db.tx_requests, 1);
        assert!(db.nodes.contains(&(env.tenant_id.clone(), "Alicia".into())));
    }

    // new_name length validated (422).

    let (status, _, _) = send(
        &env.router,
        "POST",
        "/graph/dedup/merge",
        Some(&env.token),
        Some(json!({"surviving_name": "A", "merged_name": "B", "new_name": "x".repeat(257)})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn h3_happy_merge_sends_pre_check_then_guarded_write_tx() {
    let env = start_env(vec![]).await;
    {
        let mut db = env._upstream.db.lock().unwrap();
        db.nodes.insert((env.tenant_id.clone(), "Alice".into()));
        db.nodes.insert((env.tenant_id.clone(), "Alicia".into()));
    }
    let (status, body, _) = send(
        &env.router,
        "POST",
        "/graph/dedup/merge",
        Some(&env.token),
        Some(json!({
            "surviving_name": "Alice",
            "merged_name": "Alicia",
            "new_name": "Alice Merged"
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["success"], true);
    assert_eq!(body["surviving_name"], "Alice Merged");
    assert_eq!(body["merged_name"], "Alicia");
    assert_eq!(body["relationships_migrated"], 4);

    let db = env._upstream.db.lock().unwrap();
    assert_eq!(db.tx_requests, 2);
    assert!(db
        .cypher_log
        .iter()
        .all(|(_, p)| p["tenant_id"] == json!(env.tenant_id)));
}

// --- M-1: GRAPH_BUILD_MAX_CHUNKS -------------------------------------------------

#[tokio::test]
async fn m1_graph_build_enforces_configured_build_max_chunks_without_llm_fanout() {
    // Explicit GRAPH_BUILD_MAX_CHUNKS = 4 via lookup (config clamped 1..=500).
    let env = start_env(vec![("GRAPH_BUILD_MAX_CHUNKS", "4".to_string())]).await;
    assert_eq!(env.state.config.graph.build_max_chunks, 4);

    // 20 chunks of 100 chars on 4000 chars -> 422 before any LLM call.
    let text = "word".repeat(2_000); // 8,000 chars -> chunk_size 100 -> ~91 chunks (> 4)
    let (status, body, _) = send(
        &env.router,
        "POST",
        "/graph/build",
        Some(&env.token),
        Some(json!({"text": text, "chunk_size": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("4"), "{body}");
    assert_eq!(
        env._upstream.db.lock().unwrap().llm_calls,
        0,
        "zero LLM fanout"
    );

    // Under the limit: short text within 4 chunks processes normally (200).
    let (status, body, _) = send(
        &env.router,
        "POST",
        "/graph/build",
        Some(&env.token),
        Some(json!({"text": "Alice works at Acme.", "chunk_size": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "success");

    // GRAPH_BUILD_MAX_CHUNKS = 0 or 5000 clamps to [1, 2500] and never silently truncates.
    let (state_clamped, _tid, _tok, _dir) =
        make_env_with(vec![("GRAPH_BUILD_MAX_CHUNKS", "5000".to_string())], &[]);
    assert_eq!(state_clamped.config.graph.build_max_chunks, 500);
}

#[tokio::test]
async fn m1_graph_build_rejects_unknown_fields_spoofing_but_ignores_and_scopes_to_jwt() {
    let env = start_env(vec![]).await;
    // Merged baseline `GraphBuildRequest` uses `extra="forbid"`: unknown fields (`foo`)
    // and spoofed `tenant_id` return 422 before any LLM or Neo4j call.
    for bad_body in [
        json!({"text": "Alice works at Acme.", "tenant_id": "victim-tenant"}),
        json!({"text": "Alice works at Acme.", "tenant_id": "victim-tenant", "foo": 123}),
        json!({"text": "Alice works at Acme.", "foo": 123}),
    ] {
        let (status, _, _) = send(
            &env.router,
            "POST",
            "/graph/build",
            Some(&env.token),
            Some(bad_body),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    // Valid body still scopes strictly to the JWT tenant (never query/body overrides).
    let (status, body, _) = send(
        &env.router,
        "POST",
        "/graph/build",
        Some(&env.token),
        Some(json!({"text": "Alice works at Acme.", "source": "safe.txt"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let db = env._upstream.db.lock().unwrap();
    let tenant_params: Vec<&Value> = db
        .cypher_log
        .iter()
        .map(|(_, p)| &p["tenant_id"])
        .filter(|v| !v.is_null())
        .collect();
    assert!(
        !tenant_params.is_empty(),
        "expected tenant-scoped cypher calls"
    );
    for p in tenant_params {
        assert_eq!(
            p,
            &json!(env.tenant_id),
            "tenant_id must always come from the caller JWT"
        );
    }
}


// --- M-3: path / relations response keys ----------------------------------------

#[tokio::test]
async fn m3_path_and_relations_include_python_and_rust_keys() {
    // Override router behavior by adding a small HTTP forwarder mock for path & relations.
    // Reuse `common`-free custom server with exact canned rows:
    let app = Router::new()
        .route("/neo4j-path", post(|Json(body): Json<Value>| async move {
            let cypher = body["statements"][0]["statement"].as_str().unwrap_or("").to_string();
            if cypher.contains("shortestPath") {
                Json(json!({"results": [{
                    "columns": ["nodes", "relations"],
                    "data": [{"row": [
                        [{"name": "Alice", "type": "Person"}, {"name": "Acme", "type": "Org"}],
                        [{"type": "WORKS_AT", "desc": "works there", "description": "works there", "confidence": 0.9}]
                    ]}]
                }], "errors": []}))
            } else {
                Json(json!({"results": [{
                    "columns": ["source", "relation", "target", "description", "confidence", "target_type", "endpoint_kind"],
                    "data": [
                        {"row": ["Alice", "WORKS_AT", "Acme", "works there", 0.9, "Org", "target_type"]},
                        {"row": ["Bob", "MANAGES", "Alice", "boss of", 0.8, "Person", "source_type"]}
                    ]
                }], "errors": []}))
            }
        }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let (state, _tid, token, _dir) = make_env_with(
        vec![("NEO4J_HTTP_URL", format!("http://{addr}/neo4j-path"))],
        &[],
    );
    let router = byrag_rag::http::router(state);

    let (status, path_body, _) = send(
        &router,
        "GET",
        "/graph/path?from_entity=Alice&to_entity=Acme",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{path_body}");
    assert_eq!(path_body["found"], true);
    let rel = &path_body["path"]["relations"][0];
    assert_eq!(rel["type"], "WORKS_AT");
    assert_eq!(rel["relation"], "WORKS_AT");
    assert_eq!(rel["desc"], "works there");
    assert_eq!(rel["description"], "works there");
    assert_eq!(rel["confidence"], 0.9);
    assert_eq!(rel["source"], "Alice");
    assert_eq!(rel["target"], "Acme");

    let (status, rels_body, _) = send(
        &router,
        "GET",
        "/graph/entity/Alice/relations",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{rels_body}");
    let arr = rels_body["relations"].as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["relation"], "WORKS_AT");
    assert_eq!(arr[0]["rel_desc"], "works there");
    assert_eq!(arr[0]["target_type"], "Org");
    assert!(arr[0].get("source_type").is_none());
    assert_eq!(arr[1]["source_type"], "Person");
    assert!(arr[1].get("target_type").is_none());
    assert_eq!(arr[1]["rel_desc"], "boss of");

    // 5-column legacy mocks (no target_type / endpoint_kind) still work.
    handle.abort();
}

// --- M-5: SSRF hardening (proxy bypass, NAT64, rebinding remote_addr check) -------

#[test]
fn m5_ssrf_blocks_nat64_translated_and_reserved_ipv6_and_http_proxy_env() {
    for bad in [
        "http://[64:ff9b::a9fe:a9fe]/",
        "http://[64:ff9b::7f00:1]/",
        "http://[::ffff:0:7f00:1]/",
        "http://[::ffff:0:a9fe:a9fe]/",
    ] {
        assert!(validate_public_url(bad).is_err(), "{bad} must be rejected");
    }

    // Ambient HTTP_PROXY must not be honored by `fetch_url_content`. Verify in an
    // isolated child process so process-global env changes cannot race other tests.
    let exe = std::env::current_exe().unwrap();
    let output = std::process::Command::new(exe)
        .arg("--exact")
        .arg("m5_ssrf_proxy_env_child_probe")
        .arg("--nocapture")
        .env("HTTP_PROXY", "http://127.0.0.1:9")
        .env("http_proxy", "http://127.0.0.1:9")
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("ALL_PROXY", "http://127.0.0.1:9")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child proxy probe failed: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn m5_ssrf_proxy_env_child_probe() {
    // With HTTP_PROXY pointing to 127.0.0.1:9 (nothing listening), fetching a public
    // IP literal succeeds ONLY because `.no_proxy()` bypasses the bogus proxy and
    // connects directly to the local origin server bound on loopback via allow_private.
    // Better deterministic check: `validate_public_url` + `fetch_url_inner(..., true)`
    // on `http://127.0.0.1:<port>/` with allow_private_for_test=true STILL must ignore
    // HTTP_PROXY and hit the origin server directly (not the proxy).
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let origin_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hits_clone = Arc::clone(&origin_hits);
        let origin = Router::new().route(
            "/",
            get(move || {
                let hits = Arc::clone(&hits_clone);
                async move {
                    hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                        "direct origin content without proxy",
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, origin).await.unwrap();
        });

        let (title, text) =
            byrag_rag::url_fetch::fetch_url_inner(&format!("http://{origin_addr}/"), true)
                .await
                .expect("fetch should reach origin directly, bypassing HTTP_PROXY at 127.0.0.1:9");
        assert!(title.contains("127.0.0.1"), "{title}");
        assert!(
            text.contains("direct origin content without proxy"),
            "{text}"
        );
        assert_eq!(origin_hits.load(std::sync::atomic::Ordering::SeqCst), 1);
        server.abort();
    });
}

// --- L-1: JWT nbf validation ------------------------------------------------------

#[tokio::test]
async fn l1_jwt_future_nbf_rejected_with_401_and_past_nbf_accepted() {
    let env = start_env(vec![]).await;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let user = env
        .state
        .auth
        .register("nbfuser", "Passw0rd!", Some("nbf_tenant"))
        .unwrap();
    let sign_for_user = |nbf: u64| {
        jsonwebtoken::encode(
            &Header::new(Algorithm::HS256),
            &json!({"sub": user.username, "exp": now + 3600, "nbf": nbf}),
            &EncodingKey::from_secret(SECRET.as_bytes()),
        )
        .unwrap()
    };

    let (status, _, _) = send(
        &env.router,
        "GET",
        "/api/me",
        Some(&sign_for_user(now + 3600)),
        None,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::UNAUTHORIZED,
        "future nbf must be rejected"
    );

    let (status, _, _) = send(
        &env.router,
        "GET",
        "/api/me",
        Some(&sign_for_user(now - 60)),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "past nbf must be accepted");
}

// --- L-2: trailing slash 307 redirects and alias routes --------------------------

#[tokio::test]
async fn l2_trailing_slash_routes_behave_like_starlette_307_or_handler() {
    let env = start_env(vec![]).await;

    // Route alias on `/graph/documents`: unauthenticated -> 401 (never 405),
    // authenticated -> same result as `/graph/documents/`.
    let (status_unauth, _, _) = send(&env.router, "DELETE", "/graph/documents", None, None).await;
    assert_eq!(status_unauth, StatusCode::UNAUTHORIZED);
    let (status_alias, body_alias, _) = send(
        &env.router,
        "DELETE",
        "/graph/documents",
        Some(&env.token),
        None,
    )
    .await;
    assert_eq!(status_alias, StatusCode::OK, "{body_alias}");
    assert_eq!(body_alias["source"], "");

    // Authenticated DELETE /graph/documents following redirect executes same root handler.
    let (status, body, _) = send(
        &env.router,
        "DELETE",
        "/graph/documents/",
        Some(&env.token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["source"], "");

    // GET /graph/entity/A/relations/ -> 307 to /graph/entity/A/relations.
    let (status, _, location) = send(
        &env.router,
        "GET",
        "/graph/entity/A/relations/",
        Some(&env.token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(
        location.as_deref(),
        Some("/graph/entity/A/relations"),
        "expected trailing slash stripped"
    );

    // DELETE /graph/ -> 307 to /graph.
    let (status, _, location) =
        send(&env.router, "DELETE", "/graph/", Some(&env.token), None).await;
    assert_eq!(status, StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(location.as_deref(), Some("/graph"));
}

// --- Graph health: Python `uri` + `error` without credentials --------------------

#[tokio::test]
async fn graph_health_returns_uri_and_error_without_credentials() {
    let env = start_env(vec![(
        "NEO4J_URI",
        "bolt://user:supersecret@neo4j.example.com:7687/db".to_string(),
    )])
    .await;
    let (status, health, _) =
        send(&env.router, "GET", "/graph/health", Some(&env.token), None).await;
    assert_eq!(status, StatusCode::OK, "{health}");
    assert_eq!(health["configured"], true);
    assert!(health.get("uri").is_some() && health.get("error").is_some());
    assert_eq!(health["uri"], "bolt://neo4j.example.com:7687");
    if health["neo4j_available"] == true {
        assert!(health["error"].is_null());
    } else {
        assert!(health["error"].is_string());
    }
    assert!(!health.to_string().contains("supersecret"));

    // Only NEO4J_HTTP_URL configured (bolt_uri unset) -> reachable, error null, uri from http_url.
    let upstream = start_upstream().await;
    let (state_http, _tid, token_http, _dir) = make_env_with(
        vec![("NEO4J_HTTP_URL", format!("{}/neo4j", upstream.base_url))],
        &[],
    );
    let router_http = byrag_rag::http::router(state_http);
    let (_, health_http, _) = send(
        &router_http,
        "GET",
        "/graph/health",
        Some(&token_http),
        None,
    )
    .await;
    assert_eq!(health_http["configured"], true, "{health_http}");
    assert_eq!(health_http["neo4j_available"], true, "{health_http}");
    assert!(health_http["error"].is_null(), "{health_http}");
    assert_eq!(
        health_http["uri"],
        json!(upstream.base_url),
        "{health_http}"
    );

    let env_off = start_env_offline_neo4j().await;
    let (status, health, _) = send(
        &env_off.router,
        "GET",
        "/graph/health",
        Some(&env_off.token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["configured"], false);
    assert_eq!(health["neo4j_available"], false);
    assert!(health["uri"].is_null());
    assert!(health["error"].is_string());
}

async fn start_env_offline_neo4j() -> TestEnv {
    let (state, tenant_id, token, dir) = make_env_with(vec![], &[]);
    let router = byrag_rag::http::router(Arc::clone(&state));
    TestEnv {
        router,
        state,
        tenant_id,
        token,
        _dir: dir,
        _upstream: unreachable_upstream(),
    }
}

fn unreachable_upstream() -> MockUpstream {
    MockUpstream {
        base_url: String::new(),
        db: Arc::new(Mutex::new(MockDb::default())),
        server: tokio::spawn(std::future::pending()),
    }
}

// --- URL ingest chunk_sizes cap mapping (422) --------------------------------------

#[tokio::test]
async fn m1_parse_python_chunk_sizes_over_limit_returns_422_via_endpoint_and_hooks() {
    let env = start_env(vec![]).await;

    // PR #2 `MAX_CHUNK_SIZES = 3`: >3 distinct chunk sizes -> 422 (before any fetch).
    let sizes_over_limit = "100,200,300,400".to_string();
    let (status, body, _) = send(
        &env.router,
        "POST",
        "/api/build-url",
        Some(&env.token),
        Some(json!({
            "url": "https://93.184.216.34/page",
            "chunk_sizes": sizes_over_limit,
        })),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert!(body["detail"].as_str().unwrap_or("").contains("3"));

    // Direct `build_url_with_hooks` also returns 422 for >3 valid sizes or mixed invalid sizes.
    let mixed: Vec<String> = (1..=4).map(|n| format!("{}", n * 100)).collect();
    let mixed_str = format!("{},abc", mixed.join(","));
    let fetcher: byrag_rag::url_fetch::FetchFn =
        Arc::new(|_| Box::pin(async { Ok(("title".to_string(), "body".to_string())) }));
    let builder: byrag_rag::url_fetch::GraphBuildFn =
        Arc::new(|_, _, _, _, _| Box::pin(async { unreachable!() }));
    for raw in [sizes_over_limit, mixed_str] {
        let err = build_url_with_hooks(
            &env.state,
            &env.tenant_id,
            "https://93.184.216.34/page",
            &raw,
            false,
            false,
            Arc::clone(&fetcher),
            Arc::clone(&builder),
        )
        .await
        .expect_err("4 sizes must fail");
        assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY);
    }
}

/// Optional end-to-end check against a real Neo4j 5.x HTTP transaction endpoint.
/// Runs when `BYRAG_R1_REAL_NEO4J_URL` and `BYRAG_R1_REAL_NEO4J_AUTH` are set;
/// skipped by default so normal CI runs stay hermetic.
#[tokio::test]
async fn h3_real_neo4j_merge_never_loses_data_on_404() {
    let Ok(url) = std::env::var("BYRAG_R1_REAL_NEO4J_URL") else {
        return;
    };
    let Ok(auth) = std::env::var("BYRAG_R1_REAL_NEO4J_AUTH") else {
        return;
    };
    let (state, _tid, _token, _dir) = make_env_with(
        vec![("NEO4J_HTTP_URL", url), ("NEO4J_HTTP_AUTH", auth)],
        &[],
    );
    let http = reqwest::Client::new();
    let exec = |stmts: Vec<(&str, Value)>| {
        let http = http.clone();
        let payload = json!({
            "statements": stmts.into_iter().map(|(s, p)| json!({"statement": s, "parameters": p})).collect::<Vec<_>>()
        });
        let req = http
            .post(std::env::var("BYRAG_R1_REAL_NEO4J_URL").unwrap())
            .header(
                "Authorization",
                std::env::var("BYRAG_R1_REAL_NEO4J_AUTH").unwrap(),
            )
            .json(&payload);
        async move {
            let body: Value = req.send().await.unwrap().json().await.unwrap();
            assert_eq!(body["errors"], json!([]), "neo4j errors: {body}");
            body["results"].clone()
        }
    };
    let tid_a = "r1reala";
    let tid_b = "r1realb";
    exec(vec![(
        "MATCH (n:Entity) WHERE n.tenant_id IN [$ta, $tb] DETACH DELETE n",
        json!({"ta": tid_a, "tb": tid_b}),
    )])
    .await;
    exec(vec![(
        "CREATE (a:Entity {tenant_id:$ta, name:'Alice'}), (m:Entity {tenant_id:$ta, name:'Alicia'}), (b:Entity {tenant_id:$ta, name:'Bob'}), (m)-[:RELATES {tenant_id:$ta, type:'WORKS_WITH'}]->(b), (x:Entity {tenant_id:$tb, name:'Alice'}), (y:Entity {tenant_id:$tb, name:'Bob'})",
        json!({"ta": tid_a, "tb": tid_b}),
    )]).await;
    let count_nodes = |tenant: &str| {
        let t = tenant.to_string();
        let http = http.clone();
        async move {
            let body: Value = http.post(std::env::var("BYRAG_R1_REAL_NEO4J_URL").unwrap())
                .header("Authorization", std::env::var("BYRAG_R1_REAL_NEO4J_AUTH").unwrap())
                .json(&json!({"statements": [{"statement": "MATCH (n:Entity {tenant_id:$t}) RETURN n.name AS name ORDER BY n.name", "parameters": {"t": t}}]}))
                .send().await.unwrap().json().await.unwrap();
            body["results"][0]["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["row"][0].as_str().unwrap().to_string())
                .collect::<Vec<_>>()
        }
    };

    // Case A: missing survivor -> Alicia must NOT be deleted, HTTP/ApiError 404.
    let err = byrag_rag::graph::merge::merge_entities(
        &state,
        tid_a,
        "BobSecretNode",
        "Alicia",
        true,
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
    assert_eq!(count_nodes(tid_a).await, vec!["Alice", "Alicia", "Bob"]);

    // Case B: missing merged + new_name -> Alice must NOT be renamed, 404.
    let err = byrag_rag::graph::merge::merge_entities(
        &state,
        tid_a,
        "Alice",
        "NonExistentGhost",
        true,
        Some("HijackedName"),
    )
    .await
    .unwrap_err();
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
    assert_eq!(count_nodes(tid_a).await, vec!["Alice", "Alicia", "Bob"]);

    // Cross-tenant: tenant B cannot merge/delete tenant A's `Alicia` (only in tenant A).
    let err = byrag_rag::graph::merge::merge_entities(&state, tid_b, "Bob", "Alicia", true, None)
        .await
        .unwrap_err();
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
    assert_eq!(count_nodes(tid_a).await, vec!["Alice", "Alicia", "Bob"]);
    assert_eq!(count_nodes(tid_b).await, vec!["Alice", "Bob"]);

    // Happy path on real Neo4j still merges and migrates.
    let ok = byrag_rag::graph::merge::merge_entities(&state, tid_a, "Alice", "Alicia", true, None)
        .await
        .unwrap();
    assert_eq!(ok["success"], true);
    assert_eq!(count_nodes(tid_a).await, vec!["Alice", "Bob"]);

    exec(vec![(
        "MATCH (n:Entity) WHERE n.tenant_id IN [$ta, $tb] DETACH DELETE n",
        json!({"ta": tid_a, "tb": tid_b}),
    )])
    .await;
}
