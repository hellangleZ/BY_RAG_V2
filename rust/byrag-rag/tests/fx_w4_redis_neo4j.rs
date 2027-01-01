//! W4 regression tests: Redis L2 concurrency + LRU behavior, and Neo4j
//! reachability recovery after a transport-level outage (no permanent latch).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use byrag_rag::cache_tiered::{CorpusVersions, TieredCache};
use byrag_rag::config::{Neo4jConfig, Secret};
use byrag_rag::graph::neo4j::{Neo4jClient, Statement};
use byrag_rag::{http, AppState, Config};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

const SLOW_KEY: &str = "byrag:q:t1:v1:slow";

/// Minimal RESP2 server in-process so tests never need a system Redis.
/// `GET` for `SLOW_KEY` sleeps 500 ms before answering, simulating a slow command.
struct MiniRespRedis {
    url: String,
    store: Arc<Mutex<HashMap<String, String>>>,
    stop: Arc<AtomicBool>,
}

impl MiniRespRedis {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let store: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));

        let store_c = Arc::clone(&store);
        let stop_c = Arc::clone(&stop);
        tokio::spawn(async move {
            loop {
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let store = Arc::clone(&store_c);
                tokio::spawn(async move {
                    handle_resp_client(stream, store).await;
                });
            }
        });

        Self {
            url: format!("redis://{addr}/0"),
            store,
            stop,
        }
    }

    fn set_raw(&self, key: &str, value: &str) {
        self.store
            .lock()
            .unwrap()
            .insert(key.to_string(), value.to_string());
    }
}

impl Drop for MiniRespRedis {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Wake `accept()` so the accept loop observes `stop` promptly.
        if let Ok(mut stream) = std::net::TcpStream::connect(self.url.trim_start_matches("redis://")) {
            use std::io::Write;
            let _ = stream.write_all(b"*1\r\n$4\r\nQUIT\r\n");
        }
    }
}

async fn read_resp_array(
    reader: &mut BufReader<tokio::net::TcpStream>,
) -> Option<Vec<Vec<u8>>> {
    let mut header = String::new();
    if reader.read_line(&mut header).await.ok()? == 0 {
        return None;
    }
    let count: usize = header.trim().strip_prefix('*')?.parse().ok()?;
    let mut parts = Vec::with_capacity(count);
    for _ in 0..count {
        let mut len_line = String::new();
        reader.read_line(&mut len_line).await.ok()?;
        let len: usize = len_line.trim().strip_prefix('$')?.parse().ok()?;
        let mut buf = vec![0u8; len + 2];
        reader.read_exact(&mut buf).await.ok()?;
        parts.push(buf[..len].to_vec());
    }
    Some(parts)
}

async fn handle_resp_client(
    stream: tokio::net::TcpStream,
    store: Arc<Mutex<HashMap<String, String>>>,
) {
    let mut reader = BufReader::new(stream);
    while let Some(parts) = read_resp_array(&mut reader).await {
        let cmd = parts
            .first()
            .map(|p| String::from_utf8_lossy(p).to_ascii_uppercase())
            .unwrap_or_default();
        let arg = |idx: usize| -> String {
            parts
                .get(idx)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default()
        };
        if cmd == "QUIT" {
            let _ = reader.get_mut().write_all(b"+OK\r\n").await;
            return;
        }
        let reply: Vec<u8> = match cmd.as_str() {
            "PING" => b"+PONG\r\n".to_vec(),
            "SETEX" => {
                store.lock().unwrap().insert(arg(1), arg(3));
                b"+OK\r\n".to_vec()
            }
            "GET" => {
                if arg(1) == SLOW_KEY {
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
                match store.lock().unwrap().get(&arg(1)).cloned() {
                    Some(text) => format!("${}\r\n{text}\r\n", text.len()).into_bytes(),
                    None => b"$-1\r\n".to_vec(),
                }
            }
            "INCR" => {
                let mut map = store.lock().unwrap();
                let next = map
                    .get(&arg(1))
                    .and_then(|raw| raw.parse::<i64>().ok())
                    .unwrap_or(0)
                    + 1;
                map.insert(arg(1), next.to_string());
                format!(":{next}\r\n").into_bytes()
            }
            _ => b"+OK\r\n".to_vec(),
        };
        if reader.get_mut().write_all(&reply).await.is_err() {
            return;
        }
    }
}

#[tokio::test]
async fn tiered_cache_and_versions_work_with_l2_redis() {
    let server = MiniRespRedis::start().await;
    let dir = tempfile::tempdir().unwrap();

    let cache_a = TieredCache::with_redis(
        Duration::from_secs(300),
        64,
        dir.path().join("a"),
        Some(server.url.clone()),
    );
    let cache_b = TieredCache::with_redis(
        Duration::from_secs(300),
        64,
        dir.path().join("b"),
        Some(server.url.clone()),
    );

    cache_a
        .insert("byrag:q:t1:v1:abc".to_string(), json!({"answer": "hi"}))
        .await;
    assert_eq!(
        cache_b.get("byrag:q:t1:v1:abc").await,
        Some(json!({"answer": "hi"}))
    );

    let emb_key = TieredCache::make_embedding_key("model", "question");
    cache_a.set_embedding(&emb_key, &[0.1, -0.2, 0.3], 60).await;
    assert_eq!(
        cache_b.get_embedding(&emb_key).await,
        Some(vec![0.1, -0.2, 0.3])
    );

    let v1 = CorpusVersions::with_redis(dir.path().join("v1"), Some(server.url.clone()));
    let v2 = CorpusVersions::with_redis(dir.path().join("v2"), Some(server.url.clone()));
    assert_eq!(v1.bump_async("tenant_x").await, 1);
    assert_eq!(v1.bump_async("tenant_x").await, 2);
    assert_eq!(v2.get_async("tenant_x").await, 2);
}

#[tokio::test]
async fn concurrent_redis_queries_do_not_serialize_behind_a_slow_command() {
    let server = MiniRespRedis::start().await;
    server.set_raw(SLOW_KEY, r#"{"who":"slow"}"#);
    server.set_raw("byrag:q:t1:v1:fastB", r#"{"who":"B"}"#);
    server.set_raw("byrag:q:t1:v1:fastC", r#"{"who":"C"}"#);

    let dir = tempfile::tempdir().unwrap();
    let cache = Arc::new(TieredCache::with_redis(
        Duration::from_secs(60),
        16,
        dir.path().to_path_buf(),
        Some(server.url.clone()),
    ));

    // Warm the connection pool once via a non-slow key on a separate tenant key.
    let c_slow = Arc::clone(&cache);
    let slow_handle = tokio::spawn(async move {
        let start = Instant::now();
        let out = c_slow.get(SLOW_KEY).await;
        (start.elapsed(), out)
    });

    // Let the slow query dispatch to Redis before starting B and C.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let bc_start = Instant::now();
    let c_b = Arc::clone(&cache);
    let c_c = Arc::clone(&cache);
    let (got_b, got_c) = tokio::join!(
        async move { c_b.get("byrag:q:t1:v1:fastB").await },
        async move { c_c.get("byrag:q:t1:v1:fastC").await },
    );
    let bc_elapsed = bc_start.elapsed();

    assert_eq!(got_b, Some(json!({"who": "B"})));
    assert_eq!(got_c, Some(json!({"who": "C"})));
    assert!(
        bc_elapsed < Duration::from_millis(200),
        "B and C must not serialize behind slow A (500ms) on one connection/mutex: {bc_elapsed:?}"
    );

    let (slow_elapsed, slow_out) = slow_handle.await.unwrap();
    assert_eq!(slow_out, Some(json!({"who": "slow"})));
    assert!(
        slow_elapsed >= Duration::from_millis(450),
        "sanity: slow command actually took 500ms on server, got {slow_elapsed:?}"
    );
}

/// Build a valid Neo4j HTTP transaction response body.
fn neo4j_ok_body() -> Value {
    json!({
        "results": [{ "columns": ["n"], "data": [{ "row": [1] }] }],
        "errors": []
    })
}

struct Neo4jMock {
    base_url: String,
    shutdown: tokio::sync::oneshot::Sender<()>,
    handle: tokio::task::JoinHandle<()>,
}

impl Neo4jMock {
    async fn start() -> Self {
        Self::start_on("127.0.0.1:0").await
    }

    async fn start_on(bind: &str) -> Self {
        let listener = TcpListener::bind(bind).await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/db/neo4j/tx/commit",
            post(|| async move { (StatusCode::OK, Json(neo4j_ok_body())) }),
        );
        let (shutdown, rx) = tokio::sync::oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = rx.await;
                })
                .await;
        });
        Self {
            base_url: format!("http://{addr}"),
            shutdown,
            handle,
        }
    }

    async fn stop(self) {
        let _ = self.shutdown.send(());
        self.handle.abort();
        let _ = self.handle.await;
    }
}

fn http_only_client(url: &str) -> Neo4jClient {
    Neo4jClient::new(Neo4jConfig {
        http_url: Some(format!("{url}/db/neo4j/tx/commit")),
        http_auth: Secret::default(),
        bolt_uri: None,
        timeout: Duration::from_millis(800),
    })
    .unwrap()
}

#[tokio::test]
async fn neo4j_is_reachable_flips_false_after_transport_outage_and_recovers() {
    let mock = Neo4jMock::start().await;
    let addr = mock
        .base_url
        .trim_start_matches("http://")
        .to_string();
    let client = http_only_client(&mock.base_url);
    let stmt = Statement::new("RETURN 1", json!({}));

    assert!(client.is_reachable().await);
    let rows = client.query(stmt.clone()).await.expect("initial query works");
    assert_eq!(rows[0]["n"], 1);
    assert!(client.is_reachable().await);

    // Take the server down: transport failure must immediately clear reachability.
    mock.stop().await;
    assert!(client.query(stmt.clone()).await.is_err());
    assert!(
        !client.is_reachable().await,
        "after a failed query against a closed port is_reachable() must be false immediately"
    );

    // Recovery within FAILURE_TTL (5s) still reports false (cooldown window), then
    // after the 5s window is_reachable() returns true again for HTTP-only config.
    let bind = addr.clone();
    tokio::time::sleep(Duration::from_millis(5200)).await;
    let restarted = Neo4jMock::start_on(&bind).await;
    assert!(client.is_reachable().await, "recovers once FAILURE_TTL elapses");
    let rows = client.query(stmt).await.expect("query works after recovery");
    assert_eq!(rows[0]["n"], 1);
    assert!(client.is_reachable().await);
    restarted.stop().await;
}

#[tokio::test]
async fn graph_health_and_stats_reflect_neo4j_outage_immediately() {
    let mock = Neo4jMock::start().await;
    let dir = tempfile::tempdir().unwrap();
    let commit_url = format!("{}/db/neo4j/tx/commit", mock.base_url);
    let auth_db = dir.path().join("auth.db");
    let data_root = dir.path().join("data");

    let config = Config::from_lookup(|key| match key {
        "BYRAG_AUTH_SECRET_KEY" => Some("w4-test-secret".to_string()),
        "AUTH_DB_PATH" => Some(auth_db.to_string_lossy().into_owned()),
        "TENANT_DATA_ROOT" => Some(data_root.to_string_lossy().into_owned()),
        "BYRAG_BCRYPT_COST" => Some("4".to_string()),
        "NEO4J_HTTP_URL" => Some(commit_url.clone()),
        "DISABLE_RATE_LIMIT" => Some("1".to_string()),
        _ => None,
    });
    let state = AppState::new(config).unwrap();
    let user = state.auth.register("neo4juser", "Passw0rd", None).unwrap();
    let token = state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();

    assert!(state.neo4j.is_reachable().await);
    state
        .neo4j
        .query(Statement::new("RETURN 1", json!({})))
        .await
        .unwrap();

    mock.stop().await;
    assert!(state
        .neo4j
        .query(Statement::new("RETURN 1", json!({})))
        .await
        .is_err());

    let router = http::router(state.clone());
    let health_resp = tower::ServiceExt::oneshot(
        router.clone(),
        axum::http::Request::builder()
            .uri("/graph/health")
            .header("Authorization", format!("Bearer {token}"))
            .body(axum::body::Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_bytes = http_body_util::BodyExt::collect(health_resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let health: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health["configured"], true, "{health}");
    assert_eq!(health["neo4j_available"], false, "{health}");
    assert_eq!(health["error"], "unreachable", "{health}");

    let stats_resp = tower::ServiceExt::oneshot(
        router,
        axum::http::Request::builder()
            .uri("/graph/stats")
            .header("Authorization", format!("Bearer {token}"))
            .body(axum::body::Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(stats_resp.status(), StatusCode::OK);
    let stats_bytes = http_body_util::BodyExt::collect(stats_resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    let stats: Value = serde_json::from_slice(&stats_bytes).unwrap();
    assert_eq!(stats["neo4j_available"], false, "{stats}");
    assert_eq!(stats["total_entities"], 0);
}
