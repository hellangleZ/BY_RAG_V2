//! Fix Round 1 (Worker R2) regression tests:
//! H-2 clear/build race, M-4 stale Q2Q on JSON replace, M-2 Redis LPUSH fallback split-brain,
//! M-1 multipart / job-submit limits & validation, L-3 XFF trust, L-4 SCAN/MGET, L-5 MAX_UPLOAD_BYTES,
//! and Python `extra='ignore'` parity on JSON `/api/build`.

use std::collections::{HashMap, VecDeque};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, Method, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use byrag_rag::jobs::JobQueue;
use byrag_rag::{http, AppState, Config};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tower::ServiceExt;

// ---------------------------------------------------------------------------
// Scriptable mock services (embeddings, LLM, stateful Qdrant, Neo4j)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MockQdrantState {
    /// collection name -> point id -> (vector, payload)
    points: HashMap<String, HashMap<String, (Vec<f32>, Value)>>,
    upserted_question_texts: Vec<String>,
    question_delete_requests: Vec<Value>,
    document_delete_requests: Vec<Value>,
}

#[derive(Default)]
struct MockServices {
    qdrant: MockQdrantState,
    qdrant_collections: std::collections::HashSet<String>,
    embed_calls: usize,
    embed_gated: bool,
    first_embed_notify: Option<Arc<Notify>>,
    embed_release: Arc<Notify>,
    llm_question_answers: Vec<String>,
}

struct MockServer {
    base_url: String,
    state: Arc<Mutex<MockServices>>,
}

impl MockServer {
    async fn start() -> Arc<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(MockServices {
            llm_question_answers: vec![
                "What is the Apollo moon landing program?".to_string(),
                "Which ingredients make banana bread soft?".to_string(),
            ],
            embed_release: Arc::new(Notify::new()),
            ..MockServices::default()
        }));
        let router = Router::new()
            .fallback(any(mock_handle))
            .with_state(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Arc::new(Self {
            base_url: format!("http://{addr}"),
            state,
        })
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{path}", self.base_url)
    }

    fn with_mut<R>(&self, f: impl FnOnce(&mut MockServices) -> R) -> R {
        let mut guard = self.state.lock().unwrap();
        f(&mut guard)
    }

    fn arm_embedding_gate(&self) -> Arc<Notify> {
        let notify = Arc::new(Notify::new());
        self.with_mut(|s| {
            s.embed_gated = true;
            s.first_embed_notify = Some(notify.clone());
        });
        notify
    }

    fn arm_embedding_gate_for_test(&self) -> Arc<Notify> {
        self.arm_embedding_gate()
    }

    fn release_embedding(&self) {
        let release = { self.state.lock().unwrap().embed_release.clone() };
        release.notify_one();
    }

    fn qdrant_point_count(&self, collection: &str, tenant_id: &str) -> usize {
        self.with_mut(|s| {
            s.qdrant
                .points
                .get(collection)
                .map(|m| {
                    m.values()
                        .filter(|(_, p)| {
                            p.get("tenant_id").and_then(Value::as_str) == Some(tenant_id)
                        })
                        .count()
                })
                .unwrap_or(0)
        })
    }

    fn qdrant_documents_matching(&self, tenant_id: &str, needle: &str) -> usize {
        self.with_mut(|s| {
            s.qdrant
                .points
                .get("byrag_documents")
                .map(|m| {
                    m.values()
                        .filter(|(_, p)| {
                            p.get("tenant_id").and_then(Value::as_str) == Some(tenant_id)
                                && p.get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(|t| t.contains(needle))
                        })
                        .count()
                })
                .unwrap_or(0)
        })
    }
}

fn filter_matches(filter: &Value, payload: &Value) -> bool {
    let Some(must) = filter.get("must").and_then(Value::as_array) else {
        return true;
    };
    for cond in must {
        let key = cond.get("key").and_then(Value::as_str).unwrap_or("");
        let val = payload.get(key).unwrap_or(&Value::Null);
        if let Some(want) = cond.get("match").and_then(|m| m.get("value")) {
            if val != want {
                return false;
            }
        }
        if let Some(any_vals) = cond
            .get("match")
            .and_then(|m| m.get("any"))
            .and_then(Value::as_array)
        {
            let matches_any = match val {
                Value::Array(arr) => arr.iter().any(|v| any_vals.contains(v)),
                other => any_vals.contains(other),
            };
            if !matches_any {
                return false;
            }
        }
    }
    true
}

async fn mock_handle(
    State(state): State<Arc<Mutex<MockServices>>>,
    method: Method,
    uri: Uri,
    body: Bytes,
) -> Response {
    let path = uri.path().to_string();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);

    if path.ends_with("/embeddings") {
        let release = {
            let mut s = state.lock().unwrap();
            s.embed_calls += 1;
            if s.embed_gated {
                s.embed_gated = false;
                if let Some(n) = s.first_embed_notify.take() {
                    n.notify_one();
                }
                Some(s.embed_release.clone())
            } else {
                None
            }
        };
        if let Some(release_notify) = release {
            release_notify.notified().await;
        }
        let inputs = parsed
            .get("input")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(i, _)| json!({"index": i, "embedding": vec![0.1f32, 0.2, 0.3, 0.4]}))
            .collect();
        return (
            StatusCode::OK,
            Json(json!({"data": data, "model": "mock-embedding"})),
        )
            .into_response();
    }

    handle_non_embed(&state, &path, method.as_str(), &parsed).await
}

async fn handle_non_embed(
    state: &Arc<Mutex<MockServices>>,
    path: &str,
    _method: &str,
    body: &Value,
) -> Response {
    if path.ends_with("/chat/completions") || path.ends_with("/responses") {
        let answer = {
            let mut s = state.lock().unwrap();
            if s.llm_question_answers.len() >= 2 {
                s.llm_question_answers.remove(0)
            } else {
                s.llm_question_answers.first().cloned().unwrap_or_default()
            }
        };
        return (
            StatusCode::OK,
            Json(json!({
                "output_text": answer,
                "choices": [{"message": {"role": "assistant", "content": answer}}],
            })),
        )
            .into_response();
    }

    if path.ends_with("/tx/commit") {
        return (
            StatusCode::OK,
            Json(json!({
                "results": [{"columns": [], "data": []}],
                "errors": []
            })),
        )
            .into_response();
    }

    let Some(rest) = path.strip_prefix("/qdrant/collections/") else {
        return (StatusCode::OK, Json(json!({}))).into_response();
    };
    let (collection, sub) = match rest.split_once('/') {
        Some((name, tail)) => (name.to_string(), tail.to_string()),
        None => (rest.to_string(), String::new()),
    };

    match (_method, sub.as_str()) {
        ("GET", "") => {
            (StatusCode::OK, Json(json!({"result": {"status": "green"}}))).into_response()
        }
        ("PUT", "") => {
            state.lock().unwrap().qdrant_collections.insert(collection);
            (StatusCode::OK, Json(json!({"result": true}))).into_response()
        }
        ("PUT", "points") => {
            let points = body
                .get("points")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut s = state.lock().unwrap();
            for pt in &points {
                let id = pt.get("id").map(|v| v.to_string()).unwrap_or_default();
                let vector = pt
                    .get("vector")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_f64())
                            .map(|n| n as f32)
                            .collect()
                    })
                    .unwrap_or_else(|| vec![0.0, 0.0, 0.0, 0.0]);
                let payload = pt.get("payload").cloned().unwrap_or(Value::Null);
                if collection.contains("questions") {
                    if let Some(q) = payload.get("question").and_then(Value::as_str) {
                        s.qdrant.upserted_question_texts.push(q.to_string());
                    }
                }
                s.qdrant
                    .points
                    .entry(collection.clone())
                    .or_default()
                    .insert(id, (vector, payload));
            }
            (
                StatusCode::OK,
                Json(json!({"result": {"status": "completed"}})),
            )
                .into_response()
        }
        ("POST", "points/delete") => {
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let mut s = state.lock().unwrap();
            if collection.contains("questions") {
                s.qdrant.question_delete_requests.push(filter.clone());
            } else {
                s.qdrant.document_delete_requests.push(filter.clone());
            }
            if let Some(map) = s.qdrant.points.get_mut(&collection) {
                map.retain(|_, (_, payload)| !filter_matches(&filter, payload));
            }
            (
                StatusCode::OK,
                Json(json!({"result": {"status": "completed"}})),
            )
                .into_response()
        }
        ("POST", "points/search") => {
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let s = state.lock().unwrap();
            let hits: Vec<Value> = s
                .qdrant
                .points
                .get(&collection)
                .map(|m| {
                    m.iter()
                        .filter(|(_, (_, p))| filter_matches(&filter, p))
                        .enumerate()
                        .map(|(i, (id, (_, p)))| {
                            json!({"id": id, "score": 0.9 - i as f64 * 0.01, "payload": p})
                        })
                        .collect()
                })
                .unwrap_or_default();
            (
                StatusCode::OK,
                Json(json!({"result": hits, "status": "ok"})),
            )
                .into_response()
        }
        ("POST", "points/scroll") => {
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let s = state.lock().unwrap();
            let hits: Vec<Value> = s
                .qdrant
                .points
                .get(&collection)
                .map(|m| {
                    m.iter()
                        .filter(|(_, (_, p))| filter_matches(&filter, p))
                        .map(|(id, (_, p))| json!({"id": id, "payload": p}))
                        .collect()
                })
                .unwrap_or_default();
            (StatusCode::OK, Json(json!({"result": {"points": hits}}))).into_response()
        }
        _ => (StatusCode::OK, Json(json!({"result": {}}))).into_response(),
    }
}

// ---------------------------------------------------------------------------
// App harness
// ---------------------------------------------------------------------------

struct Harness {
    router: Router,
    state: Arc<AppState>,
    mock: Arc<MockServer>,
    _dir: tempfile::TempDir,
}

impl Harness {
    async fn start(extra: &[(&str, &str)]) -> Self {
        Self::start_with_jobs(extra, None).await
    }

    async fn start_with_jobs(extra: &[(&str, &str)], jobs: Option<JobQueue>) -> Self {
        let mock = MockServer::start().await;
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
            ("LLM_PROVIDER".into(), "openai_responses".into()),
            ("LLM_BASE_URL".into(), mock.endpoint("/v1")),
            ("LLM_API_KEY".into(), "mock-llm-key".into()),
            ("LLM_MODEL".into(), "mock-model".into()),
            ("LLM_MAX_RETRIES".into(), "0".into()),
            ("EMBEDDING_BASE_URL".into(), mock.endpoint("/v1")),
            ("EMBEDDING_API_KEY".into(), "mock-embedding-key".into()),
            ("EMBEDDING_MODEL".into(), "mock-embedding".into()),
            ("QDRANT_URL".into(), mock.endpoint("/qdrant")),
            ("QDRANT_API_KEY".into(), "mock-qdrant-key".into()),
            ("QDRANT_VECTOR_SIZE".into(), "4".into()),
            ("QUERY_CACHE_TTL_SECS".into(), "0".into()),
            ("RATE_LIMIT_QUERY_PER_MINUTE".into(), "100000".into()),
            ("RATE_LIMIT_BUILD_PER_MINUTE".into(), "100000".into()),
            ("DISABLE_RATE_LIMIT".into(), "1".into()),
            ("NEO4J_HTTP_URL".into(), mock.endpoint("/neo4j/tx/commit")),
            (
                "NEO4J_HTTP_AUTH".into(),
                "Basic bW9jay1uZW80ajp0ZXN0".into(),
            ),
        ];
        for (k, v) in extra {
            pairs.retain(|(pk, _)| pk != k);
            pairs.push(((*k).to_string(), (*v).to_string()));
        }
        let config = Config::from_lookup(|key| {
            pairs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        });
        let state = AppState::new(config).expect("app state");
        let state = match jobs {
            Some(jq) => {
                let mut inner =
                    Arc::try_unwrap(state).unwrap_or_else(|_| unreachable!("unshared AppState"));
                inner.jobs = jq;
                Arc::new(inner)
            }
            None => state,
        };
        state.jobs.bind_state(&state);
        let router = http::router(state.clone());
        Self {
            router,
            state,
            mock,
            _dir: dir,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_raw(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Vec<u8>,
        content_type: Option<&str>,
        peer: Option<SocketAddr>,
        extra_headers: &[(&str, &str)],
    ) -> (StatusCode, Bytes) {
        let mut builder = Request::builder().method(method).uri(path);
        if let Some(t) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {t}"));
        }
        if let Some(ct) = content_type {
            builder = builder.header(header::CONTENT_TYPE, ct);
        }
        for (k, v) in extra_headers {
            builder = builder.header(*k, *v);
        }
        let mut req = builder.body(Body::from(body)).expect("request");
        if let Some(peer_addr) = peer {
            req.extensions_mut()
                .insert(axum::extract::ConnectInfo(peer_addr));
        }
        let resp = self
            .router
            .clone()
            .oneshot(req)
            .await
            .expect("router response");
        let status = resp.status();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        (status, bytes)
    }

    async fn send(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let (bytes, ct) = match body {
            Some(b) => (b.to_string().into_bytes(), Some("application/json")),
            None => (Vec::new(), None),
        };
        let (status, raw) = self
            .send_raw(method, path, token, bytes, ct, None, &[])
            .await;
        (status, serde_json::from_slice(&raw).unwrap_or(Value::Null))
    }

    async fn post_multipart(
        &self,
        path: &str,
        token: Option<&str>,
        fields: &[(&str, Option<&str>, &[u8])],
    ) -> (StatusCode, Value) {
        let mut body = Vec::new();
        let boundary = "r2testboundary123";
        for (name, filename, content) in fields {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(fname) => body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                    )
                    .as_bytes(),
                ),
                None => body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                ),
            }
            body.extend_from_slice(content);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (status, raw) = self
            .send_raw(path_method(), path, token, body, Some(&ct), None, &[])
            .await;
        (status, serde_json::from_slice(&raw).unwrap_or(Value::Null))
    }

    async fn register(&self, username: &str) -> (String, String) {
        // Direct auth register + token issue avoids public IP rate-limit buckets when
        // many users are created in a single test.
        let name = username.to_string();
        let auth = self.state.auth.clone();
        let (user, token) = tokio::task::spawn_blocking(move || {
            let user = auth
                .register(&name, "Passw0rd", Some("Test Tenant"))
                .unwrap();
            let tok = auth.issue_token(&user.username, &user.tenant_id).unwrap();
            (user, tok)
        })
        .await
        .unwrap();
        (user.tenant_id, token)
    }
}

fn path_method() -> &'static str {
    "POST"
}

// ---------------------------------------------------------------------------
// Minimal in-process RESP server (configurable fault injection for M-2 / L-4)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MiniRedisState {
    strings: HashMap<String, Vec<u8>>,
    lists: HashMap<String, VecDeque<Vec<u8>>>,
    /// Commands recorded for inspection.
    commands: Vec<(String, Vec<Vec<u8>>)>,
    fail_queue_lpush: bool,
    fail_cleanup_writes: bool,
    fail_all_commands: bool,
    fail_scan: bool,
}

struct MiniRedis {
    url: String,
    state: Arc<Mutex<MiniRedisState>>,
}

impl MiniRedis {
    async fn start() -> Self {
        Self::start_with(|_| ()).await
    }

    async fn start_with(configure: impl FnOnce(&mut MiniRedisState)) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind redis");
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(MiniRedisState::default()));
        configure(&mut state.lock().unwrap());
        let listener_state = state.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let st = listener_state.clone();
                tokio::spawn(async move {
                    let _ = mini_redis_conn(stream, st).await;
                });
            }
        });
        Self {
            url: format!("redis://{addr}/0"),
            state,
        }
    }

    fn set<F: FnOnce(&mut MiniRedisState)>(&self, f: F) {
        f(&mut self.state.lock().unwrap());
    }

    fn get_string(&self, key: &str) -> Option<String> {
        self.state
            .lock()
            .unwrap()
            .strings
            .get(key)
            .map(|b| String::from_utf8_lossy(b).into_owned())
    }

    fn command_count(&self, name: &str) -> usize {
        self.state
            .lock()
            .unwrap()
            .commands
            .iter()
            .filter(|(c, _)| c == name)
            .count()
    }
}

fn mini_wildcard_match(pattern: &[u8], text: &[u8]) -> bool {
    if pattern == b"*" {
        return true;
    }
    if !pattern.contains(&b'*') {
        return pattern == text;
    }
    let parts: Vec<&[u8]> = pattern.split(|b| *b == b'*').collect();
    let mut pos = 0usize;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        let found = if idx == 0 {
            if !text[pos..].starts_with(part) {
                None
            } else {
                Some(pos)
            }
        } else if idx == parts.len() - 1 {
            if text.len() >= part.len() && &text[text.len() - part.len()..] == *part {
                Some(text.len() - part.len())
            } else {
                None
            }
        } else {
            text[pos..]
                .windows(part.len())
                .position(|w| w == *part)
                .map(|p| p + pos)
        };
        match found {
            Some(p) => pos = p + part.len(),
            None => return false,
        }
    }
    true
}

fn resp_bulk(data: &[u8]) -> Vec<u8> {
    let mut out = format!("${}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

fn resp_array(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", items.len()).into_bytes();
    for item in items {
        out.extend_from_slice(&resp_bulk(item));
    }
    out
}

async fn read_resp_command(reader: &mut BufReader<TcpStream>) -> Option<Vec<Vec<u8>>> {
    let mut line = Vec::new();
    let n = reader.read_until(b'\n', &mut line).await.ok()?;
    if n == 0 || line.first() != Some(&b'*') {
        return None;
    }
    while line.last() == Some(&b'\r') || line.last() == Some(&b'\n') {
        line.pop();
    }
    let count: usize = std::str::from_utf8(&line[1..]).ok()?.parse().ok()?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        line.clear();
        if reader.read_until(b'\n', &mut line).await.ok()? == 0 {
            return None;
        }
        while line.last() == Some(&b'\r') || line.last() == Some(&b'\n') {
            line.pop();
        }
        let len: usize = std::str::from_utf8(line.get(1..)?).ok()?.parse().ok()?;
        let mut buf = vec![0u8; len + 2];
        reader.read_exact(&mut buf).await.ok()?;
        buf.truncate(len);
        out.push(buf);
    }
    Some(out)
}

async fn mini_redis_conn(
    stream: TcpStream,
    state: Arc<Mutex<MiniRedisState>>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream);
    loop {
        let Some(args) = read_resp_command(&mut reader).await else {
            return Ok(());
        };
        if args.is_empty() {
            continue;
        }
        let cmd = String::from_utf8_lossy(&args[0]).to_ascii_uppercase();
        let rest: Vec<Vec<u8>> = args[1..].to_vec();
        let reply: Vec<u8> = {
            let mut st = state.lock().unwrap();
            st.commands.push((cmd.clone(), rest.clone()));
            if st.fail_all_commands && cmd != "AUTH" && cmd != "CLIENT" {
                b"-MISCONF Redis is configured to save RDB snapshots, but it is currently not able to persist on disk.\r\n".to_vec()
            } else {
                match cmd.as_str() {
                    "PING" => b"+PONG\r\n".to_vec(),
                    "AUTH" | "SELECT" => b"+OK\r\n".to_vec(),
                    "CLIENT" => b"+OK\r\n".to_vec(),
                    "SETEX" | "SET" => {
                        let key = String::from_utf8_lossy(&rest[0]).into_owned();
                        let val = if cmd == "SETEX" {
                            rest[2].clone()
                        } else {
                            rest[1].clone()
                        };
                        st.strings.insert(key, val);
                        b"+OK\r\n".to_vec()
                    }
                    "GET" => {
                        let key = String::from_utf8_lossy(&rest[0]).into_owned();
                        match st.strings.get(&key) {
                            Some(v) => resp_bulk(v),
                            None => b"$-1\r\n".to_vec(),
                        }
                    }
                    "DEL" => {
                        let mut blocked = false;
                        let mut removed = 0i64;
                        for k in &rest {
                            let key = String::from_utf8_lossy(k).into_owned();
                            if st.fail_cleanup_writes && key.starts_with("byrag:jobs:state:") {
                                st.fail_cleanup_writes = false;
                                blocked = true;
                            } else if st.strings.remove(&key).is_some() {
                                removed += 1;
                            }
                            if !blocked && st.lists.remove(&key).is_some() {
                                removed += 1;
                            }
                        }
                        if blocked {
                            b"-READONLY You can't write against a read only replica.\r\n".to_vec()
                        } else {
                            format!(":{removed}\r\n").into_bytes()
                        }
                    }
                    "INCR" => {
                        let key = String::from_utf8_lossy(&rest[0]).into_owned();
                        let cur: i64 = st
                            .strings
                            .get(&key)
                            .and_then(|v| std::str::from_utf8(v).ok())
                            .and_then(|s| s.trim().parse().ok())
                            .unwrap_or(0);
                        let next = cur + 1;
                        st.strings.insert(key, next.to_string().into_bytes());
                        format!(":{next}\r\n").into_bytes()
                    }
                    "LPUSH" => {
                        let key = String::from_utf8_lossy(&rest[0]).into_owned();
                        if st.fail_queue_lpush && key == "byrag:jobs:queue" {
                            b"-MISCONF Redis is configured to save RDB snapshots, but it is currently not able to persist on disk.\r\n".to_vec()
                        } else {
                            let list = st.lists.entry(key).or_default();
                            for v in rest.iter().skip(1) {
                                list.push_front(v.clone());
                            }
                            format!(":{}\r\n", list.len()).into_bytes()
                        }
                    }
                    "LREM" => {
                        let key = String::from_utf8_lossy(&rest[0]).into_owned();
                        let target = rest.get(2).cloned().unwrap_or_default();
                        let mut removed = 0i64;
                        if let Some(list) = st.lists.get_mut(&key) {
                            let before = list.len();
                            list.retain(|item| item != &target);
                            removed = (before - list.len()) as i64;
                        }
                        format!(":{removed}\r\n").into_bytes()
                    }
                    "LTRIM" => b"+OK\r\n".to_vec(),
                    "LRANGE" => {
                        let key = String::from_utf8_lossy(&rest[0]).into_owned();
                        let stop: i64 = String::from_utf8_lossy(
                            rest.get(2).map(Vec::as_slice).unwrap_or(b"-1"),
                        )
                        .parse()
                        .unwrap_or(-1);
                        let items: Vec<Vec<u8>> = st
                            .lists
                            .get(&key)
                            .map(|l| {
                                let end = if stop < 0 {
                                    l.len() as i64
                                } else {
                                    (stop + 1).min(l.len() as i64)
                                };
                                l.iter().take(end.max(0) as usize).cloned().collect()
                            })
                            .unwrap_or_default();
                        resp_array(&items)
                    }
                    "SCAN" => {
                        if st.fail_scan {
                            b"-ERR unknown command 'SCAN'\r\n".to_vec()
                        } else {
                            let mut pattern: &[u8] = b"*";
                            let mut i = 1;
                            while i < rest.len() {
                                if rest[i].eq_ignore_ascii_case(b"MATCH") && i + 1 < rest.len() {
                                    pattern = &rest[i + 1];
                                }
                                i += 2;
                            }
                            let keys: Vec<Vec<u8>> = st
                                .strings
                                .keys()
                                .filter(|k| mini_wildcard_match(pattern, k.as_bytes()))
                                .map(|k| k.as_bytes().to_vec())
                                .collect();
                            let mut out = b"*2\r\n$1\r\n0\r\n".to_vec();
                            out.extend_from_slice(&resp_array(&keys));
                            out
                        }
                    }
                    "MGET" => {
                        let vals: Vec<Vec<u8>> = rest
                            .iter()
                            .map(|k| {
                                let key = String::from_utf8_lossy(k).into_owned();
                                match st.strings.get(&key) {
                                    Some(v) => resp_bulk(v),
                                    None => b"$-1\r\n".to_vec(),
                                }
                            })
                            .collect();
                        // MGET returns bulk strings (already RESP-encoded).
                        let mut out = format!("*{}\r\n", vals.len()).into_bytes();
                        for v in vals {
                            out.extend_from_slice(&v);
                        }
                        out
                    }
                    "KEYS" => b"-ERR KEYS is forbidden in test\r\n".to_vec(),
                    _ => b"-ERR unsupported\r\n".to_vec(),
                }
            }
        };
        reader.get_mut().write_all(&reply).await?;
        reader.get_mut().flush().await?;
    }
}

// ---------------------------------------------------------------------------
// H-2 — DELETE /api/corpus race with in-flight builds
// ---------------------------------------------------------------------------

#[tokio::test]
async fn h2_clear_corpus_waits_for_inflight_build_and_leaves_zero_state() {
    let app = Harness::start(&[]).await;
    let (tenant_id, token) = app.register("h2clearuser").await;

    // Pause the very first embedding HTTP call so the build is parked holding its tenant lock.
    let entered = app.mock.arm_embedding_gate_for_test();

    let app_router = app.router.clone();
    let build_token = token.clone();
    let build_task = tokio::spawn(async move {
        let text = "TOP_SECRET_declassified_plan_untainted ".repeat(20); // >20 chunks
        let body = json!({
            "documents": [{"name": "secret.md", "text": text}],
            "chunk_sizes": "100",
            "generate_questions": false
        })
        .to_string()
        .into_bytes();
        let req = Request::builder()
            .method("POST")
            .uri("/api/build")
            .header(header::AUTHORIZATION, format!("Bearer {build_token}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .unwrap();
        let resp = app_router.oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    });

    tokio::time::timeout(Duration::from_secs(10), entered.notified())
        .await
        .expect("build must reach the slow embedding call");

    // Concurrent DELETE /api/corpus.
    let app_for_del = app.router.clone();
    let del_token = token.clone();
    let del_task = tokio::spawn(async move {
        let req = Request::builder()
            .method("DELETE")
            .uri("/api/corpus")
            .header(header::AUTHORIZATION, format!("Bearer {del_token}"))
            .body(Body::empty())
            .unwrap();
        let resp = app_for_del.oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
        )
    });

    // While the build is blocked inside embedding, DELETE must NOT have finished (waits on tenant lock).
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert!(
        !del_task.is_finished(),
        "DELETE /api/corpus must wait for the in-flight build's tenant lock instead of reporting cleared early"
    );

    // Let embedding finish; build completes, releases lock, THEN clear deletes everything it wrote.
    app.mock.release_embedding();

    let (build_status, build_body) = tokio::time::timeout(Duration::from_secs(15), build_task)
        .await
        .expect("build finishes")
        .unwrap();
    assert_eq!(build_status, StatusCode::OK, "{build_body}");

    let (del_status, del_body) = tokio::time::timeout(Duration::from_secs(15), del_task)
        .await
        .expect("clear finishes after build")
        .unwrap();
    assert_eq!(del_status, StatusCode::OK, "{del_body}");
    assert_eq!(del_body["cleared"], true, "{del_body}");

    // Final state must be completely clean — local and Qdrant.
    let (_, stats) = app
        .send("GET", "/api/corpus/stats", Some(&token), None)
        .await;
    assert_eq!(stats["ready"], false, "{stats}");
    assert_eq!(stats["total_chunks"], 0, "{stats}");
    assert_eq!(
        app.mock.qdrant_point_count("byrag_documents", &tenant_id),
        0,
        "no deleted document vectors may remain in Qdrant after clear"
    );
    assert_eq!(
        app.mock.qdrant_point_count("byrag_questions", &tenant_id),
        0,
        "no deleted question vectors may remain in Qdrant after clear"
    );
    let tenant_dir = app.state.config.tenant_data_root.join(&tenant_id);
    assert!(
        !tenant_dir.join("corpus.sqlite").exists(),
        "corpus.sqlite must not resurrect after clear returned cleared:true"
    );
    // PR #2 `clear_tenant_corpus` keeps the tenant directory (preserving ontology.json
    // and .job_staging) while removing `documents/` and corpus index files.
    assert!(
        !tenant_dir.join("documents").exists(),
        "tenant documents directory must be removed by DELETE /api/corpus"
    );

    // A query must not retrieve the deleted secret text.
    let (q_status, q_resp) = app
        .send(
            "POST",
            "/api/query",
            Some(&token),
            Some(json!({"question": "TOP_SECRET declassified plan untainted", "use_bm25": false})),
        )
        .await;
    assert!(
        q_status == StatusCode::OK || q_status == StatusCode::BAD_REQUEST,
        "{q_status} {q_resp}"
    );
    if q_status == StatusCode::OK {
        assert!(
            q_resp["source_documents"]
                .as_array()
                .map(Vec::is_empty)
                .unwrap_or(false),
            "deleted secret text must not be retrieved after clear: {q_resp}"
        );
    }
    assert_eq!(
        app.mock
            .qdrant_documents_matching(&tenant_id, "TOP_SECRET_declassified_plan_untainted"),
        0
    );
}

#[tokio::test]
async fn h2_cross_process_version_fence_aborts_upsert_after_concurrent_clear_bump() {
    // Simulate a cross-process clear (another container bumps corpus_versions while this
    // process's local mutex cannot block the other process).
    let app = Harness::start(&[]).await;
    let (tenant_id, _token) = app.register("h2fence").await;

    let entered = app.mock.arm_embedding_gate_for_test();
    let state = app.state.clone();
    let tid = tenant_id.clone();
    let files = vec![byrag_rag::ingest_pipeline::IngestFile {
        name: "cross_proc_secret.txt".to_string(),
        bytes: "TOP_SECRET_cross_process_payload ".repeat(15).into_bytes(),
    }];
    let ingest_task = tokio::spawn(async move {
        byrag_rag::ingest_pipeline::ingest_files(&state, &tid, files, vec![100], false, false).await
    });

    tokio::time::timeout(Duration::from_secs(10), entered.notified())
        .await
        .expect("ingest reaches embedding");

    // Cross-process clear bumps the version counter (without this process's mutex).
    let bumped = app.state.corpus_versions.bump_async(&tenant_id).await;
    assert!(bumped > 0);

    app.mock.release_embedding();
    let res = tokio::time::timeout(Duration::from_secs(15), ingest_task)
        .await
        .expect("ingest finishes")
        .unwrap();
    assert!(
        res.is_err(),
        "ingest_files must abort when corpus_versions changed during embedding, got {res:?}"
    );
    assert_eq!(
        app.mock.qdrant_point_count("byrag_documents", &tenant_id),
        0,
        "fenced ingest must never write to Qdrant after version bump"
    );
    let local_count = app
        .state
        .corpus
        .get(&tenant_id, false)
        .ok()
        .flatten()
        .and_then(|c| c.chunk_count().ok())
        .unwrap_or(0);
    assert_eq!(
        local_count, 0,
        "no local chunks may remain after aborted ingest"
    );
}

// ---------------------------------------------------------------------------
// M-4 — Stale Q2Q questions on JSON replace
// ---------------------------------------------------------------------------

#[tokio::test]
async fn m4_json_replace_clears_old_questions_in_sqlite_and_qdrant() {
    let app = Harness::start(&[]).await;
    let (tenant_id, token) = app.register("m4q2q").await;

    // 1) First build with generate_questions=true -> LLM returns Q1.
    let (s1, r1) = app
        .send(
            "POST",
            "/api/build",
            Some(&token),
            Some(json!({
                "documents": [{"name": "notes.md", "text": "Apollo eleven mission landed astronauts on the moon in July nineteen sixty nine."}],
                "chunk_sizes": "1000",
                "generate_questions": true
            })),
        )
        .await;
    assert_eq!(s1, StatusCode::OK, "{r1}");
    let (_, qs1) = app.send("GET", "/api/questions", Some(&token), None).await;
    assert_eq!(qs1["total"], 1, "{qs1}");
    assert_eq!(
        qs1["questions"],
        json!(["What is the Apollo moon landing program?"]),
        "{qs1}"
    );
    assert_eq!(
        app.mock.qdrant_point_count("byrag_questions", &tenant_id),
        1
    );

    let (_,versions)=app.send("GET","/api/corpus/versions",Some(&token),None).await;
    // Same logical positions, different immutable vector keys.
    let (s2, r2) = app
        .send(
            "POST",
            "/api/build",
            Some(&token),
            Some(json!({
                "expected_revisions":{"notes.md":versions["versions"][0]["revision"]},
                "documents": [{"name": "notes.md", "text": "Banana bread uses ripe bananas flour butter sugar and eggs baked slowly."}],
                "chunk_sizes": "1000",
                "generate_questions": true
            })),
        )
        .await;
    assert_eq!(s2, StatusCode::OK, "{r2}");
    assert_eq!(
        r2["detail"]["chunks_removed"], 0,
        "chunk ids unchanged (M-4 stale-empty case)"
    );
    assert_eq!(r2["detail"]["corpus_total_questions"], 1, "{r2}");

    let (_, qs2) = app.send("GET", "/api/questions", Some(&token), None).await;
    assert_eq!(
        qs2["total"], 1,
        "old Apollo question must not accumulate: {qs2}"
    );
    assert_eq!(
        qs2["questions"],
        json!(["Which ingredients make banana bread soft?"]),
        "{qs2}"
    );
    assert_eq!(
        app.mock.qdrant_point_count("byrag_questions", &tenant_id),
        1,
        "old Q1 vector must be deleted from Qdrant so only Q2 remains"
    );
    {
        let s = app.mock.state.lock().unwrap();
        let q_points = s.qdrant.points.get("byrag_questions").unwrap();
        let has_q1 = q_points.values().any(|(_, p)| {
            p.get("question").and_then(Value::as_str)
                == Some("What is the Apollo moon landing program?")
        });
        assert!(!has_q1, "Q1 must not remain in Qdrant questions collection");
        assert!(
            !s.qdrant.question_delete_requests.is_empty(),
            "delete_questions_for_chunks must have been called"
        );
    }

    let (_,versions)=app.send("GET","/api/corpus/versions",Some(&token),None).await;
    // 3) Replace again with generate_questions=false -> old questions cleared everywhere.
    let (s3, r3) = app
        .send(
            "POST",
            "/api/build",
            Some(&token),
            Some(json!({
                "expected_revisions":{"notes.md":versions["versions"][0]["revision"]},
                "documents": [{"name": "notes.md", "text": "Completely different plain prose about mountain hiking trails in autumn."}],
                "chunk_sizes": "1000",
                "generate_questions": false
            })),
        )
        .await;
    assert_eq!(s3, StatusCode::OK, "{r3}");
    let (_, qs3) = app.send("GET", "/api/questions", Some(&token), None).await;
    assert_eq!(
        qs3["total"], 0,
        "replace with generate_questions=false must clear old questions: {qs3}"
    );
    assert_eq!(
        app.mock.qdrant_point_count("byrag_questions", &tenant_id),
        0
    );
}

// ---------------------------------------------------------------------------
// M-2 — Redis LPUSH failure after SETEX must not strand jobs stuck `running`/10
// ---------------------------------------------------------------------------

fn configure_mock_llm_for_jobs(mock: &MockServer) {
    // Make every LLM call return a valid question line so local graph hooks can run.
    mock.with_mut(|s| {
        s.llm_question_answers = vec!["What is banana bread made of?".to_string()];
    });
}

async fn poll_http_job(app: &Harness, token: &str, job_id: &str, timeout: Duration) -> Value {
    let deadline = Instant::now() + timeout;
    let mut last = Value::Null;
    while Instant::now() < deadline {
        let (status, body) = app
            .send("GET", &format!("/api/jobs/{job_id}"), Some(token), None)
            .await;
        last = body.clone();
        if status == StatusCode::OK {
            let st = body["status"].as_str().unwrap_or("");
            if st == "completed" || st == "failed" {
                return body;
            }
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    last
}

#[tokio::test]
async fn m2_queue_lpush_misconf_cleans_redis_and_completes_locally_to_100() {
    configure_llm_answers();

    let redis = MiniRedis::start_with(|s| s.fail_queue_lpush = true).await;
    let jobs = JobQueue::with_backend(Some(redis.url.clone()), false);
    let app = Harness::start_with_jobs(
        &[("JOB_BACKEND", "redis"), ("DISABLE_RATE_LIMIT", "1")],
        Some(jobs),
    )
    .await;
    configure_mock_llm_for_jobs(&app.mock);
    app.state.jobs.set_hooks(byrag_rag::jobs::JobExecutorHooks {
        graph_builder: Arc::new(|_, _, _, _, _| {
            Box::pin(async {
                Ok(
                    byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome {
                        status: "success".into(),
                        total_entities: 2,
                        total_relations: 1,
                        unique_entities: 2,
                        unique_relations: 1,
                        chunks_processed: 1,
                        duration_seconds: 0.01,
                        ontology_name: "general".into(),
                        ontology_version: "2.0".into(),
                        ontology_warnings: vec![],
                        errors: vec![],
                    },
                )
            })
        }),
    });

    let (tenant_id, token) = app.register("m2lpush").await;
    let (status, sub) = app
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&token),
            Some(json!({"text": "Banana bread is a sweet quick bread made from mashed bananas.", "source": "m2", "chunk_size": 4000})),
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{sub}");
    let job_id = sub["job_id"].as_str().unwrap().to_string();
    let state_key = format!("byrag:jobs:state:{job_id}");
    let tenant_key = format!("byrag:jobs:tenant:{tenant_id}");

    // Redis pre-written `queued` key must have been cleaned up by DEL (no zombie queued/running).
    assert_eq!(
        redis.get_string(&state_key),
        None,
        "orphan Redis state key must be DEL'd"
    );
    let has_tenant_member = redis
        .state
        .lock()
        .unwrap()
        .lists
        .get(&tenant_key)
        .map(|l| l.iter().any(|v| v.as_slice() == job_id.as_bytes()))
        .unwrap_or(false);
    assert!(
        !has_tenant_member,
        "job must be removed from Redis tenant index"
    );

    // Another JobQueue instance reading only Redis must NOT see a stuck running/queued job.
    let other_node = JobQueue::with_backend(Some(redis.url.clone()), false);
    assert!(
        other_node.get_job(&job_id, &tenant_id).await.is_none(),
        "other nodes must see 404/None for a locally-fallback job rather than a Redis zombie"
    );

    // Polling via HTTP reaches `completed` with progress == 100 (never stuck at running/10).
    let final_rec = poll_http_job(&app, &token, &job_id, Duration::from_secs(10)).await;
    assert_eq!(final_rec["status"], "completed", "{final_rec}");
    assert_eq!(final_rec["progress"], 100, "{final_rec}");
    let listed = app.send("GET", "/api/jobs", Some(&token), None).await.1;
    let jobs_arr = listed["jobs"].as_array().unwrap();
    let listed_item = jobs_arr
        .iter()
        .find(|j| j["job_id"] == json!(job_id))
        .unwrap();
    assert_eq!(listed_item["status"], "completed");
    assert_eq!(listed_item["progress"], 100);
}

fn configure_llm_answers() {
    // Keep helpers explicit; no ambient env mutation needed because tests set DISABLE_RATE_LIMIT.
}

#[tokio::test]
async fn m2_queue_lpush_failure_even_if_redis_cleanup_fails_still_completes_locally() {
    let redis = MiniRedis::start_with(|s| {
        s.fail_queue_lpush = true;
        s.fail_cleanup_writes = true;
    })
    .await;
    let jobs = JobQueue::with_backend(Some(redis.url.clone()), false);
    let app = Harness::start_with_jobs(
        &[("JOB_BACKEND", "redis"), ("DISABLE_RATE_LIMIT", "1")],
        Some(jobs),
    )
    .await;
    app.state.jobs.set_hooks(byrag_rag::jobs::JobExecutorHooks {
        graph_builder: Arc::new(|_, _, _, _, _| {
            Box::pin(async {
                Ok(
                    byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome {
                        status: "success".into(),
                        total_entities: 1,
                        total_relations: 0,
                        unique_entities: 1,
                        unique_relations: 0,
                        chunks_processed: 1,
                        duration_seconds: 0.01,
                        ontology_name: "general".into(),
                        ontology_version: "2.0".into(),
                        ontology_warnings: vec![],
                        errors: vec![],
                    },
                )
            })
        }),
    });
    let (tenant_id, token) = app.register("m2cleanupfail").await;
    let (status, sub) = app
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&token),
            Some(json!({"text": "Graph entity extraction test input for fallback.", "source": "x", "chunk_size": 4000})),
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{sub}");
    let job_id = sub["job_id"].as_str().unwrap().to_string();

    // Even though DEL failed and a stale `queued` key remains in Redis, THIS node returns local state.
    let final_rec = poll_http_job(&app, &token, &job_id, Duration::from_secs(10)).await;
    assert_eq!(final_rec["status"], "completed", "{final_rec}");
    assert_eq!(final_rec["progress"], 100);

    // Redis must never have been polluted with `running` progress from a local job.
    let raw_redis = redis
        .get_string(&format!("byrag:jobs:state:{job_id}"))
        .unwrap_or_default();
    assert!(
        !raw_redis.contains("\"status\":\"running\""),
        "local fallback must never write running state to Redis: {raw_redis}"
    );
    let _ = tenant_id;
}

#[tokio::test]
async fn m2_redis_fully_down_fails_open_to_local_and_completes() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let dead_url = format!("redis://127.0.0.1:{port}/0");
    let jobs = JobQueue::with_backend(Some(dead_url), false);
    let app = Harness::start_with_jobs(&[("DISABLE_RATE_LIMIT", "1")], Some(jobs)).await;
    app.state.jobs.set_hooks(byrag_rag::jobs::JobExecutorHooks {
        graph_builder: Arc::new(|_, _, _, _, _| {
            Box::pin(async {
                Ok(
                    byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome {
                        status: "success".into(),
                        total_entities: 3,
                        total_relations: 1,
                        unique_entities: 3,
                        unique_relations: 1,
                        chunks_processed: 1,
                        duration_seconds: 0.01,
                        ontology_name: "general".into(),
                        ontology_version: "2.0".into(),
                        ontology_warnings: vec![],
                        errors: vec![],
                    },
                )
            })
        }),
    });
    let (tenant_id, token) = app.register("m2down").await;
    let rec = app
        .state
        .jobs
        .submit(
            "build_graph",
            &tenant_id,
            json!({"text": "hello world", "source": "s", "chunk_size": 4000}),
        )
        .await
        .expect("submit falls back to local");
    let job_id = rec["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut last = Value::Null;
    while Instant::now() < deadline {
        if let Some(r) = app.state.jobs.get_job(&job_id, &tenant_id).await {
            if r["status"] == "completed" {
                last = r;
                break;
            }
            last = r;
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    assert_eq!(last["status"], "completed", "{last}");
    assert_eq!(last["progress"], 100);
    let _ = token;
}

// ---------------------------------------------------------------------------
// L-4 — active_workers uses SCAN + MGET (never KEYS)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn l4_active_workers_uses_scan_and_mget_not_keys() {
    let redis = MiniRedis::start().await;
    redis.set(|s| {
        for i in 0..3 {
            let key = format!("byrag:workers:hb:worker-{i}");
            s.strings.insert(
                key,
                json!({"worker_id": format!("worker-{i}"), "status": "online"})
                    .to_string()
                    .into_bytes(),
            );
        }
        s.strings
            .insert("byrag:jobs:state:other".into(), b"{}".to_vec());
    });
    let jobs = JobQueue::with_backend(Some(redis.url.clone()), false);
    let workers = jobs.active_workers().await;
    assert_eq!(
        workers.len(),
        3,
        "expected 3 active workers from heartbeats, got {workers:?}"
    );
    assert_eq!(
        redis.command_count("KEYS"),
        0,
        "must never call blocking KEYS"
    );
    assert!(
        redis.command_count("SCAN") >= 1,
        "must use SCAN cursor loop"
    );
    assert_eq!(redis.command_count("MGET"), 1, "batch MGET in one call");
}

// ---------------------------------------------------------------------------
// M-1 — Job submit validation, rate limits, chunk budgets and multipart body cap
// ---------------------------------------------------------------------------

#[tokio::test]
async fn graph_job_submission_validates_text_length_and_chunk_budget_up_front() {
    let app = Harness::start(&[("GRAPH_BUILD_MAX_CHUNKS", "5")]).await;
    let (_, token) = app.register("jobval1").await;

    // Text > 200,000 chars -> 422 immediately at submit.
    let big_text = "a ".repeat(110_000); // 220,000 chars
    let (s, body) = app
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&token),
            Some(json!({"text": big_text, "chunk_size": 5000})),
        )
        .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{body}");

    // Over GRAPH_BUILD_MAX_CHUNKS=5 budget (20 chunks of size 100 from 2000 chars) -> 422.
    let (s2, b2) = app
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&token),
            Some(json!({"text": "word ".repeat(400), "chunk_size": 100})),
        )
        .await;
    assert_eq!(s2, StatusCode::UNPROCESSABLE_ENTITY, "{b2}");

    // Oversized HTTP body (3 MiB) -> 422 before queueing.
    let huge_payload = format!(
        "{{\"text\":\"{}\",\"chunk_size\":5000}}",
        "a".repeat(3 * 1024 * 1024)
    );
    let (s3, _) = app
        .send_raw(
            "POST",
            "/api/jobs/graph-build",
            Some(&token),
            huge_payload.into_bytes(),
            Some("application/json"),
            None,
            &[],
        )
        .await;
    assert_eq!(s3, StatusCode::UNPROCESSABLE_ENTITY);

    // Normal-sized input -> 202.
    let (s4, b4) = app
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&token),
            Some(
                json!({"text": "Alice built a small graph engine in Python.", "chunk_size": 4000}),
            ),
        )
        .await;
    assert_eq!(s4, StatusCode::ACCEPTED, "{b4}");
}

#[tokio::test]
async fn job_submit_endpoints_enforce_build_rate_limit() {
    let app = Harness::start(&[
        ("DISABLE_RATE_LIMIT", ""),
        ("RATE_LIMIT_BUILD_PER_MINUTE", "2"),
    ])
    .await;
    let (tenant_id, token) = app.register("jobratelimit").await;

    let mut statuses = Vec::new();
    for i in 0..3 {
        let (s, _) = app
            .post_multipart(
                "/api/jobs/build",
                Some(&token),
                &[
                    (
                        "files",
                        Some(&format!("doc{i}.txt")),
                        b"small rate limit probe text",
                    ),
                    ("chunk_sizes", None, b"1000"),
                    ("generate_questions", None, b"false"),
                ],
            )
            .await;
        statuses.push(s);
    }
    assert_eq!(statuses[0], StatusCode::ACCEPTED, "{statuses:?}");
    assert_eq!(statuses[1], StatusCode::ACCEPTED, "{statuses:?}");
    assert_eq!(
        statuses[2],
        StatusCode::TOO_MANY_REQUESTS,
        "3rd job submit must 429: {statuses:?}"
    );
    let _ = tenant_id;

    // Fresh limiter for graph job check.
    let app2 = Arc::new(
        Harness::start(&[
            ("DISABLE_RATE_LIMIT", ""),
            ("RATE_LIMIT_BUILD_PER_MINUTE", "1"),
        ])
        .await,
    );
    let (_, tok2) = app2.register("rateuser2").await;
    let (s1, _) = app2
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&tok2),
            Some(json!({"text": "First graph build job text.", "source": "a"})),
        )
        .await;
    let (s2, _) = app2
        .send(
            "POST",
            "/api/jobs/graph-build",
            Some(&tok2),
            Some(json!({"text": "Second graph build job text.", "source": "b"})),
        )
        .await;
    assert_eq!(s1, StatusCode::ACCEPTED);
    assert_eq!(
        s2,
        StatusCode::TOO_MANY_REQUESTS,
        "graph job submit must also be build-rate-limited"
    );
}

#[tokio::test]
async fn jobs_build_rejects_more_than_3_chunk_sizes_and_chunk_budget_overruns() {
    let app = Harness::start(&[("MAX_CHUNKS_PER_BUILD", "5")]).await;
    let (_, token) = app.register("jobchunklim").await;

    let many_sizes = "100,200,300,400";
    let (s, _) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&token),
            &[
                ("files", Some("a.txt"), b"small doc"),
                ("chunk_sizes", None, many_sizes.as_bytes()),
            ],
        )
        .await;
    assert_eq!(
        s,
        StatusCode::UNPROCESSABLE_ENTITY,
        ">3 chunk_sizes must 422 (PR #2 MAX_CHUNK_SIZES = 3)"
    );

    let (s2, b2) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&token),
            &[
                ("files", Some("b.txt"), &b"abcdefghij".repeat(500)),
                ("chunk_sizes", None, b"100"),
            ],
        )
        .await;
    assert_eq!(
        s2,
        StatusCode::UNPROCESSABLE_ENTITY,
        "over chunk budget must 422 at submit: {b2}"
    );
}

#[tokio::test]
async fn l5_max_upload_bytes_and_multipart_limits_are_enforced() {
    // L-5: MAX_UPLOAD_BYTES overrides default 30MB per-file cap when smaller.
    let app = Harness::start(&[("MAX_UPLOAD_BYTES", "4096")]).await;
    assert_eq!(app.state.config.build.max_upload_bytes, 4096);
    let (_, token) = app.register("l5limit").await;

    let big_payload = vec![b'a'; 8192]; // 8 KiB > 4 KiB MAX_UPLOAD_BYTES, well under 30MB MAX_FILE_SIZE_MB
    let (s, b) = app
        .post_multipart(
            "/api/build/upload",
            Some(&token),
            &[("files", Some("big.txt"), &big_payload)],
        )
        .await;
    assert_eq!(
        s,
        StatusCode::PAYLOAD_TOO_LARGE,
        "8 KiB file must exceed 4 KiB MAX_UPLOAD_BYTES: {b}"
    );

    let (s_ok, b_ok) = app
        .post_multipart(
            "/api/build/upload",
            Some(&token),
            &[
                (
                    "files",
                    Some("ok.txt"),
                    b"small file under MAX_UPLOAD_BYTES",
                ),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(s_ok, StatusCode::OK, "{b_ok}");

    // Direct ingest_files chunk_sizes > 3 (or out of [100, 50000]) is rejected with 422.
    let sizes: Vec<usize> = vec![100, 200, 300, 400];
    let res = byrag_rag::ingest_pipeline::ingest_files(
        &app.state,
        "l5_tenant_direct",
        vec![byrag_rag::ingest_pipeline::IngestFile {
            name: "tiny.txt".into(),
            bytes: b"hi there".to_vec(),
        }],
        sizes,
        false,
        false,
    )
    .await;
    assert_eq!(res.unwrap_err().status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn json_build_ignores_extra_fields_and_body_tenant_id_cannot_impersonate() {
    let app = Harness::start(&[]).await;
    let (tenant_id, token) = app.register("json_extra").await;
    let (status, body) = app
        .send(
            "POST",
            "/api/build",
            Some(&token),
            Some(json!({
                "documents": [{"name": "extra.md", "text": "extra fields are ignored by serde"}],
                "tenant_id": "another_tenant_id",
                "vectorizer_params": {"k": 1},
                "surprise": true
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, mine_stats) = app
        .send("GET", "/api/corpus/stats", Some(&token), None)
        .await;
    assert_eq!(mine_stats["tenant_id"], tenant_id);
    assert_eq!(tenant_chunk_count(&app.state, "another_tenant_id").await, 0);
}

async fn tenant_chunk_count(state: &AppState, tenant: &str) -> usize {
    state
        .corpus
        .get(tenant, false)
        .ok()
        .flatten()
        .and_then(|c| c.chunk_count().ok())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// L-3 — X-Forwarded-For only honoured when BYRAG_TRUST_PROXY=1 on loopback peer
// ---------------------------------------------------------------------------

#[tokio::test]
async fn byrag_trust_proxy_env_controls_xff_for_rate_limit_key() {
    // Exercises the public HTTP surface over a real loopback TCP socket so `ConnectInfo` is 127.0.0.1.
    std::env::set_var("BYRAG_TRUST_PROXY", "0");
    let app = Harness::start(&[("DISABLE_RATE_LIMIT", "")]).await;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = app.router.clone();
    let srv = tokio::spawn(async move {
        let _ = axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await;
    });

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    // Default (trust_proxy != 1): changing XFF must NOT evade the loopback IP rate limit.
    let mut got_429_default = false;
    for i in 0..35 {
        let xff = format!("198.51.100.{}", (i % 250) + 1);
        let resp = client
            .post(format!("http://{addr}/api/auth/token"))
            .header("x-forwarded-for", xff)
            .form(&[("username", "nobody_here"), ("password", "WrongPass1")])
            .send()
            .await
            .unwrap();
        if resp.status().as_u16() == 429 {
            got_429_default = true;
            break;
        }
    }
    assert!(
        got_429_default,
        "without BYRAG_TRUST_PROXY=1, spoofed XFF from loopback must NOT bypass rate limit"
    );

    // With BYRAG_TRUST_PROXY=1, distinct XFF IPs from the loopback proxy get distinct buckets.
    std::env::set_var("BYRAG_TRUST_PROXY", "1");
    let mut got_429_trusted = 0;
    for i in 0..35 {
        let xff = format!("203.0.113.{}", (i % 200) + 1);
        let resp = client
            .post(format!("http://{addr}/api/auth/token"))
            .header("x-forwarded-for", xff)
            .form(&[("username", "nobody_here3"), ("password", "WrongPass1")])
            .send()
            .await
            .unwrap();
        if resp.status().as_u16() == 429 {
            got_429_trusted += 1;
        }
    }
    assert_eq!(
        got_429_trusted, 0,
        "with BYRAG_TRUST_PROXY=1, distinct XFF IPs from loopback proxy get distinct buckets"
    );
    std::env::remove_var("BYRAG_TRUST_PROXY");
    srv.abort();
}
