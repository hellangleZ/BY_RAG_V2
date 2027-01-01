#![allow(dead_code)]
#![allow(unused_imports)]
#![allow(missing_docs)]

//! In-process RESP2 Redis test double (pure Rust, `tokio` + `std` only).
//! Owned by Worker B2 — hermetic Redis L2 / job-queue / worker tests without external `redis-server`.
//!
//! Supported commands: `PING`, `AUTH`, `SELECT`, `CLIENT ...`, `ECHO`, `SET`, `SETEX`, `GET`,
//! `DEL`, `EXISTS`, `INCR`, `LPUSH`, `RPUSH`, `LRANGE`, `LTRIM`, `LREM`, `LLEN`, `BRPOP`,
//! `KEYS`, `SCAN`. TTLs are enforced on read and written to an inspection log so tests can
//! assert exact TTLs (`86400`, `20`, etc.) and exact keys (`byrag:ver:<tenant>`, …).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;

#[derive(Default)]
pub struct FakeState {
    pub strings: HashMap<String, (Vec<u8>, Option<Instant>)>,
    pub lists: HashMap<String, VecDeque<Vec<u8>>>,
    /// Command log: `(uppercase command name, raw arguments)`.
    pub commands: Vec<(String, Vec<Vec<u8>>)>,
}

pub struct FakeRedis {
    pub url: String,
    pub port: u16,
    pub state: Arc<Mutex<FakeState>>,
    notify_push: Arc<Notify>,
}

impl FakeRedis {
    pub async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fake redis");
        let addr = listener.local_addr().expect("fake redis addr");
        let state = Arc::new(Mutex::new(FakeState::default()));
        let notify_push = Arc::new(Notify::new());
        let listener_state = state.clone();
        let listener_notify = notify_push.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let s = listener_state.clone();
                let n = listener_notify.clone();
                tokio::spawn(async move {
                    let _ = serve_connection(stream, s, n).await;
                });
            }
        });
        Self {
            url: format!("redis://{addr}/0"),
            port: addr.port(),
            state,
            notify_push,
        }
    }

    pub fn get_string(&self, key: &str) -> Option<String> {
        let mut st = self.state.lock().unwrap();
        read_string(&mut st, key).map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn has_key(&self, key: &str) -> bool {
        self.get_string(key).is_some()
            || !self
                .state
                .lock()
                .unwrap()
                .lists
                .get(key)
                .map(VecDeque::is_empty)
                .unwrap_or(true)
    }

    pub fn command_count(&self, name: &str) -> usize {
        let upper = name.to_ascii_uppercase();
        self.state
            .lock()
            .unwrap()
            .commands
            .iter()
            .filter(|(cmd, _)| *cmd == upper)
            .count()
    }

    /// Snapshot of all commands with given name (`(args)` vectors).
    pub fn commands_named(&self, name: &str) -> Vec<Vec<Vec<u8>>> {
        let upper = name.to_ascii_uppercase();
        self.state
            .lock()
            .unwrap()
            .commands
            .iter()
            .filter(|(cmd, _)| *cmd == upper)
            .map(|(_, args)| args.clone())
            .collect()
    }

    pub fn key_prefix_count(&self, prefix: &str) -> usize {
        let st = self.state.lock().unwrap();
        st.strings.keys().filter(|k| k.starts_with(prefix)).count()
    }
}

fn now() -> Instant {
    Instant::now()
}

fn purge_expired(st: &mut FakeState, key: &str) {
    if let Some((_, Some(exp))) = st.strings.get(key) {
        if now() >= *exp {
            st.strings.remove(key);
        }
    }
}

fn read_string(st: &mut FakeState, key: &str) -> Option<Vec<u8>> {
    purge_expired(st, key);
    st.strings.get(key).map(|(v, _)| v.clone())
}

fn wildcard_match(pattern: &[u8], text: &[u8]) -> bool {
    if pattern == b"*" {
        return true;
    }
    if !pattern.contains(&b'*') {
        return pattern == text;
    }
    let parts: Vec<&[u8]> = pattern.split(|b| *b == b'*').collect();
    let mut pos = 0usize;
    let anchored_start = !parts.is_empty() && !parts[0].is_empty();
    let mut part_idx = 0;
    if anchored_start {
        if !text.starts_with(parts[0]) {
            return false;
        }
        pos = parts[0].len();
        part_idx = 1;
    }
    while part_idx < parts.len() {
        let part = parts[part_idx];
        let is_last = part_idx == parts.len() - 1;
        if part.is_empty() {
            part_idx += 1;
            continue;
        }
        if is_last {
            return text.len() >= pos + part.len() && text[text.len() - part.len()..] == *part;
        }
        match find_subslice(&text[pos..], part) {
            Some(offset) => {
                pos += offset + part.len();
                part_idx += 1;
            }
            None => return false,
        }
    }
    true
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

async fn parse_resp_array(reader: &mut BufReader<TcpStream>) -> Option<Vec<Vec<u8>>> {
    let mut line = Vec::new();
    let n = reader.read_until(b'\n', &mut line).await.ok()?;
    if n == 0 {
        return None;
    }
    while line.last() == Some(&b'\r') || line.last() == Some(&b'\n') {
        line.pop();
    }
    if line.first() != Some(&b'*') {
        return None;
    }
    let count: usize = std::str::from_utf8(&line[1..]).ok()?.parse().ok()?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        line.clear();
        let n = reader.read_until(b'\n', &mut line).await.ok()?;
        if n == 0 || line.first() != Some(&b'$') {
            return None;
        }
        while line.last() == Some(&b'\r') || line.last() == Some(&b'\n') {
            line.pop();
        }
        let len: usize = std::str::from_utf8(&line[1..]).ok()?.parse().ok()?;
        let mut buf = vec![0u8; len + 2];
        reader.read_exact(&mut buf).await.ok()?;
        buf.truncate(len);
        out.push(buf);
    }
    Some(out)
}

fn bulk_bytes(data: &[u8]) -> Vec<u8> {
    let mut out = format!("${}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

fn array_of(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", items.len()).into_bytes();
    for item in items {
        out.extend_from_slice(&bulk_bytes(item));
    }
    out
}

fn simple_int(value: i64) -> Vec<u8> {
    format!(":{value}\r\n").into_bytes()
}

async fn serve_connection(
    stream: TcpStream,
    state: Arc<Mutex<FakeState>>,
    notify: Arc<Notify>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream);
    loop {
        let Some(args) = parse_resp_array(&mut reader).await else {
            break;
        };
        if args.is_empty() {
            continue;
        }
        let cmd = String::from_utf8_lossy(&args[0]).to_ascii_uppercase();
        let rest: Vec<Vec<u8>> = args[1..].to_vec();
        {
            let mut st = state.lock().unwrap();
            st.commands.push((cmd.clone(), rest.clone()));
        }
        let reply: Vec<u8> = match cmd.as_str() {
            "PING" => b"+PONG\r\n".to_vec(),
            "AUTH" | "SELECT" => b"+OK\r\n".to_vec(),
            "CLIENT" => b"+OK\r\n".to_vec(),
            "ECHO" => bulk_bytes(rest.first().map(Vec::as_slice).unwrap_or(b"")),
            "SET" => {
                if rest.len() < 2 {
                    b"-ERR wrong number of arguments for 'set'\r\n".to_vec()
                } else {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    let mut exp = None;
                    let mut idx = 2;
                    while idx < rest.len() {
                        let flag = String::from_utf8_lossy(&rest[idx]).to_ascii_uppercase();
                        if flag == "EX" && idx + 1 < rest.len() {
                            let secs: u64 = String::from_utf8_lossy(&rest[idx + 1])
                                .parse()
                                .unwrap_or(60);
                            exp = Some(now() + Duration::from_secs(secs));
                            idx += 2;
                        } else {
                            idx += 1;
                        }
                    }
                    state
                        .lock()
                        .unwrap()
                        .strings
                        .insert(key, (rest[1].clone(), exp));
                    b"+OK\r\n".to_vec()
                }
            }
            "SETEX" => {
                if rest.len() < 3 {
                    b"-ERR wrong number of arguments for 'setex'\r\n".to_vec()
                } else {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    let secs: u64 = String::from_utf8_lossy(&rest[1]).parse().unwrap_or(60);
                    state.lock().unwrap().strings.insert(
                        key,
                        (rest[2].clone(), Some(now() + Duration::from_secs(secs))),
                    );
                    b"+OK\r\n".to_vec()
                }
            }
            "GET" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                match read_string(&mut state.lock().unwrap(), &key) {
                    Some(val) => bulk_bytes(&val),
                    None => b"$-1\r\n".to_vec(),
                }
            }
            "DEL" => {
                let mut removed = 0i64;
                let mut st = state.lock().unwrap();
                for k in &rest {
                    let key = String::from_utf8_lossy(k).into_owned();
                    if st.strings.remove(&key).is_some() {
                        removed += 1;
                    }
                    if st.lists.remove(&key).is_some() {
                        removed += 1;
                    }
                }
                simple_int(removed)
            }
            "EXISTS" => {
                let mut st = state.lock().unwrap();
                let mut found = 0i64;
                for k in &rest {
                    let key = String::from_utf8_lossy(k).into_owned();
                    purge_expired(&mut st, &key);
                    if st.strings.contains_key(&key)
                        || st.lists.get(&key).is_some_and(|q| !q.is_empty())
                    {
                        found += 1;
                    }
                }
                simple_int(found)
            }
            "INCR" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                let mut st = state.lock().unwrap();
                let cur = read_string(&mut st, &key)
                    .and_then(|bytes| String::from_utf8(bytes).ok())
                    .and_then(|s| s.trim().parse::<i64>().ok())
                    .unwrap_or(0);
                let next = cur.saturating_add(1);
                let exp = st.strings.get(&key).and_then(|(_, e)| *e);
                st.strings.insert(key, (next.to_string().into_bytes(), exp));
                simple_int(next)
            }
            "LPUSH" | "RPUSH" => {
                if rest.len() < 2 {
                    b"-ERR wrong number of arguments\r\n".to_vec()
                } else {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    let len = {
                        let mut st = state.lock().unwrap();
                        let list = st.lists.entry(key).or_default();
                        for value in &rest[1..] {
                            if cmd == "LPUSH" {
                                list.push_front(value.clone());
                            } else {
                                list.push_back(value.clone());
                            }
                        }
                        list.len() as i64
                    };
                    notify.notify_waiters();
                    simple_int(len)
                }
            }
            "LRANGE" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                let start: i64 =
                    String::from_utf8_lossy(rest.get(1).map(Vec::as_slice).unwrap_or(b"0"))
                        .parse()
                        .unwrap_or(0);
                let stop: i64 =
                    String::from_utf8_lossy(rest.get(2).map(Vec::as_slice).unwrap_or(b"-1"))
                        .parse()
                        .unwrap_or(-1);
                let st = state.lock().unwrap();
                let items = lrange_items(&st, &key, start, stop);
                array_of(&items)
            }
            "LTRIM" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                let start: i64 =
                    String::from_utf8_lossy(rest.get(1).map(Vec::as_slice).unwrap_or(b"0"))
                        .parse()
                        .unwrap_or(0);
                let stop: i64 =
                    String::from_utf8_lossy(rest.get(2).map(Vec::as_slice).unwrap_or(b"-1"))
                        .parse()
                        .unwrap_or(-1);
                let mut st = state.lock().unwrap();
                if let Some(list) = st.lists.get_mut(&key) {
                    let kept = lrange_vec(list, start, stop);
                    *list = kept;
                }
                b"+OK\r\n".to_vec()
            }
            "LREM" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                let target = rest.get(2).cloned().unwrap_or_default();
                let mut removed = 0i64;
                let mut st = state.lock().unwrap();
                if let Some(list) = st.lists.get_mut(&key) {
                    let before = list.len();
                    list.retain(|item| item != &target);
                    removed = (before - list.len()) as i64;
                }
                simple_int(removed)
            }
            "LLEN" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                let len = state
                    .lock()
                    .unwrap()
                    .lists
                    .get(&key)
                    .map(|q| q.len() as i64)
                    .unwrap_or(0);
                simple_int(len)
            }
            "BRPOP" => {
                let key = String::from_utf8_lossy(rest.first().map(Vec::as_slice).unwrap_or(b""))
                    .into_owned();
                let timeout_secs: f64 =
                    String::from_utf8_lossy(rest.get(1).map(Vec::as_slice).unwrap_or(b"0"))
                        .parse()
                        .unwrap_or(0.0);
                let deadline = if timeout_secs > 0.0 {
                    Some(now() + Duration::from_secs_f64(timeout_secs))
                } else {
                    None
                };
                loop {
                    let notified = notify.notified();
                    tokio::pin!(notified);
                    // Ensure interest registered before checking the queue (no missed wakeups).
                    tokio::select! {
                        _ = &mut notified => {}
                        _ = tokio::task::yield_now() => {}
                    }
                    let popped = {
                        let mut st = state.lock().unwrap();
                        st.lists
                            .get_mut(&key)
                            .and_then(|list| list.pop_back())
                            .map(|val| {
                                (
                                    val,
                                    st.lists.get(&key).map(|q| q.is_empty()).unwrap_or(true),
                                )
                            })
                    };
                    if let Some((val, _empty)) = popped {
                        break array_of(&[key.as_bytes().to_vec(), val]);
                    }
                    let wait_fut = notify.notified();
                    match deadline {
                        Some(at) => {
                            let remaining = at.saturating_duration_since(now());
                            if remaining.is_zero() {
                                break b"*-1\r\n".to_vec();
                            }
                            let expired = tokio::time::timeout(
                                remaining.min(Duration::from_millis(500)),
                                wait_fut,
                            )
                            .await
                            .is_err()
                                && now() >= at;
                            if expired {
                                break b"*-1\r\n".to_vec();
                            }
                        }
                        None => {
                            wait_fut.await;
                        }
                    }
                }
            }
            "KEYS" => {
                let pattern = rest.first().cloned().unwrap_or_else(|| b"*".to_vec());
                let mut st = state.lock().unwrap();
                let all_keys: Vec<String> = st.strings.keys().cloned().collect();
                for k in &all_keys {
                    purge_expired(&mut st, k);
                }
                let matched: Vec<Vec<u8>> = st
                    .strings
                    .keys()
                    .filter(|k| wildcard_match(&pattern, k.as_bytes()))
                    .map(|k| k.as_bytes().to_vec())
                    .collect();
                array_of(&matched)
            }
            "SCAN" => {
                let mut pattern: Vec<u8> = b"*".to_vec();
                let mut idx = 1;
                while idx < rest.len() {
                    let flag = String::from_utf8_lossy(&rest[idx]).to_ascii_uppercase();
                    if flag == "MATCH" && idx + 1 < rest.len() {
                        pattern = rest[idx + 1].clone();
                        idx += 2;
                    } else {
                        idx += 2;
                    }
                }
                let mut st = state.lock().unwrap();
                let all_keys: Vec<String> = st.strings.keys().cloned().collect();
                for k in &all_keys {
                    purge_expired(&mut st, k);
                }
                let matched: Vec<Vec<u8>> = st
                    .strings
                    .keys()
                    .filter(|k| wildcard_match(&pattern, k.as_bytes()))
                    .map(|k| k.as_bytes().to_vec())
                    .collect();
                let mut out = b"*2\r\n$1\r\n0\r\n".to_vec();
                out.extend_from_slice(&array_of(&matched));
                out
            }
            _ => format!("-ERR unknown command '{}'\r\n", cmd).into_bytes(),
        };
        reader.get_mut().write_all(&reply).await?;
        reader.get_mut().flush().await?;
    }
    Ok(())
}

fn lrange_vec(list: &VecDeque<Vec<u8>>, start: i64, stop: i64) -> VecDeque<Vec<u8>> {
    let len = list.len() as i64;
    let norm = |i: i64| -> i64 {
        let v = if i < 0 { len + i } else { i };
        v.max(0)
    };
    let s = norm(start);
    let e = if stop < 0 { len + stop } else { stop }.min(len - 1);
    if s > e || s >= len || e < 0 {
        return VecDeque::new();
    }
    list.iter()
        .skip(s as usize)
        .take((e - s + 1) as usize)
        .cloned()
        .collect()
}

fn lrange_items(st: &FakeState, key: &str, start: i64, stop: i64) -> Vec<Vec<u8>> {
    match st.lists.get(key) {
        Some(list) => lrange_vec(list, start, stop).into_iter().collect(),
        None => Vec::new(),
    }
}

// Self-contained hermetic app harness (bypasses B1 auth HTTP stubs).

// ---------------------------------------------------------------------------

use axum::body::{Body, Bytes};
use axum::http::{header, Request, StatusCode};
use byrag_rag::cache_tiered::{CorpusVersions, TieredCache};
use byrag_rag::jobs::JobQueue;
use byrag_rag::{http, AppState, Config};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use common::{
    chat_reply, embeddings_reply, neo4j_empty, neo4j_results, qdrant_points, responses_reply, Mock,
    Options, Reply,
};

pub struct B2App {
    pub router: axum::Router,
    pub state: Arc<AppState>,
    pub mock: Mock,
    pub dir: tempfile::TempDir,
}

impl B2App {
    pub async fn start(options: Options, redis_url: Option<String>) -> Self {
        let mock = Mock::start().await;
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
            ("LLM_PROVIDER".into(), options.llm_provider.into()),
            ("LLM_BASE_URL".into(), mock.url("/v1")),
            ("LLM_API_KEY".into(), "mock-llm-key".into()),
            ("LLM_MODEL".into(), options.llm_model.into()),
            (
                "LLM_REASONING_EFFORT".into(),
                options.reasoning_effort.into(),
            ),
            (
                "LLM_MAX_RETRIES".into(),
                options.llm_max_retries.to_string(),
            ),
            ("QDRANT_VECTOR_SIZE".into(), options.vector_size.to_string()),
            ("QUERY_CACHE_TTL_SECS".into(), options.cache_ttl_secs.into()),
            (
                "RATE_LIMIT_QUERY_PER_MINUTE".into(),
                options.query_rate_limit.into(),
            ),
            (
                "RATE_LIMIT_BUILD_PER_MINUTE".into(),
                options.build_rate_limit.into(),
            ),
        ];
        if options.embedding {
            pairs.push(("EMBEDDING_BASE_URL".into(), mock.url("/v1")));
            pairs.push(("EMBEDDING_API_KEY".into(), "mock-embedding-key".into()));
            pairs.push(("EMBEDDING_MODEL".into(), "mock-embedding-model".into()));
        }
        if options.qdrant {
            pairs.push(("QDRANT_URL".into(), mock.url("/qdrant")));
            pairs.push(("QDRANT_API_KEY".into(), "mock-qdrant-key".into()));
        }
        if options.neo4j {
            pairs.push((
                "NEO4J_HTTP_URL".into(),
                mock.url("/neo4j/db/neo4j/tx/commit"),
            ));
            pairs.push((
                "NEO4J_HTTP_AUTH".into(),
                "Basic bW9jay1uZW80ajp0ZXN0".into(),
            ));
        }

        let config =
            Config::from_lookup(|key| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()));
        let mut state = AppState::new(config).expect("app state");
        {
            let inner = Arc::get_mut(&mut state).expect("unique Arc<AppState> before sharing");
            let tenant_root = inner.config.tenant_data_root.clone();
            let cache_ttl = inner.config.cache.ttl;
            let cache_cap = inner.config.cache.capacity;
            inner.jobs = JobQueue::with_backend(redis_url.clone(), redis_url.is_none());
            inner.cache = TieredCache::with_redis(
                cache_ttl,
                cache_cap,
                tenant_root.join("cache"),
                redis_url.clone(),
            );
            inner.corpus_versions = CorpusVersions::with_redis(tenant_root, redis_url);
        }
        let router = http::router(state.clone());

        mock.always("embeddings", embeddings_reply(options.vector_size));
        mock.always(
            "qdrant.collection.get",
            Reply::ok(json!({ "result": { "status": "green" } })),
        );
        mock.always("qdrant.documents.search", qdrant_points(&[]));
        mock.always("qdrant.questions.search", qdrant_points(&[]));
        mock.always(
            "qdrant.scroll",
            Reply::ok(json!({ "result": { "points": [] } })),
        );
        mock.always(
            "qdrant.documents.upsert",
            Reply::ok(json!({ "result": { "status": "completed" } })),
        );
        mock.always(
            "qdrant.questions.upsert",
            Reply::ok(json!({ "result": { "status": "completed" } })),
        );
        mock.always(
            "qdrant.documents.delete",
            Reply::ok(json!({ "result": { "status": "completed" } })),
        );
        mock.always(
            "qdrant.questions.delete",
            Reply::ok(json!({ "result": { "status": "completed" } })),
        );
        mock.always("neo4j.search", neo4j_empty());
        mock.always("neo4j.upsert_entities", neo4j_results(&[]));
        mock.always("neo4j.upsert_relations", neo4j_results(&[]));
        mock.always("llm.responses", responses_reply("mock answer"));
        mock.always("llm.chat", chat_reply("mock answer"));

        Self {
            router,
            state,
            mock,
            dir,
        }
    }

    pub async fn register(&self, username: &str) -> (String, String, String) {
        let auth = self.state.auth.clone();
        let name = username.to_string();
        let (user, token) = tokio::task::spawn_blocking(move || {
            let user = auth
                .register(&name, "Passw0rd", Some("Test Tenant"))
                .expect("register");
            let token = auth
                .issue_token(&user.username, &user.tenant_id)
                .expect("token");
            (user, token)
        })
        .await
        .expect("join");
        (user.tenant_id.clone(), token, user.tenant_id)
    }

    pub async fn send(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<(Vec<u8>, &str)>,
    ) -> (StatusCode, Bytes) {
        let mut builder = Request::builder().method(method).uri(path);
        if let Some(token) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        let req = match body {
            Some((bytes, ct)) => builder
                .header(header::CONTENT_TYPE, ct)
                .body(Body::from(bytes))
                .unwrap(),
            None => builder.body(Body::empty()).unwrap(),
        };
        let response = self.router.clone().oneshot(req).await.expect("response");
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes();
        (status, bytes)
    }

    pub async fn post_json(
        &self,
        path: &str,
        token: Option<&str>,
        body: Value,
    ) -> (StatusCode, Value) {
        let (status, bytes) = self
            .send(
                "POST",
                path,
                token,
                Some((body.to_string().into_bytes(), "application/json")),
            )
            .await;
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    pub async fn post_multipart(
        &self,
        path: &str,
        token: Option<&str>,
        parts: &[(&str, Option<&str>, &[u8])],
    ) -> (StatusCode, Value) {
        let boundary = "b2boundaryxyz";
        let mut body: Vec<u8> = Vec::new();
        for (name, filename, content) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(f) => body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n\r\n"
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
        let (status, bytes) = self
            .send("POST", path, token, Some((body, ct.as_str())))
            .await;
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    pub async fn get_json(&self, path: &str, token: Option<&str>) -> (StatusCode, Value) {
        let (status, bytes) = self.send("GET", path, token, None).await;
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    pub fn seed_chunks(&self, tenant_id: &str, chunks: &[(&str, &str)]) {
        let corpus = self.state.corpus.get(tenant_id, true).unwrap().unwrap();
        let list: Vec<byrag_rag::corpus::Chunk> = chunks
            .iter()
            .map(|(id, text)| byrag_rag::corpus::Chunk {
                id: (*id).to_string(),
                source: "seed.md".to_string(),
                chunk_size: 1000,
                text: (*text).to_string(),
            })
            .collect();
        corpus.upsert_chunks(&list).unwrap();
    }

    pub fn upsert_payloads(&self, collection: &str) -> Vec<Value> {
        self.mock
            .requests(&format!("qdrant.{collection}.upsert"))
            .into_iter()
            .flat_map(|r| {
                r.body["points"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|p| p["payload"].clone())
            })
            .collect()
    }
}

#[path = "common/mod.rs"]
pub mod common;
