//! Real-TCP Axum `TestApp` spawner and HTTP client for black-box tests.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::http::{header, HeaderMap, Method, StatusCode};
use axum::routing::any;
use axum::Router;
use byrag_rag::{http, AppState, Config};
use serde_json::{json, Value};
use tokio::net::TcpListener;

use super::harness::{mock_handle, url_encode, MockState, TEST_SECRET};

pub fn closed_tcp_port() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    l.local_addr().expect("addr").port()
}

// ============================================================================
// In-process HTTP client over real TCP socket
// ============================================================================

pub struct AppOptions {
    pub dim: usize,
    pub llm_provider: &'static str,
    pub query_cache_ttl_secs: u64,
    pub rerank: bool,
    pub decision: bool,
    pub neo4j: bool,
    pub embedding: bool,
    pub qdrant: bool,
    pub allow_anonymous: bool,
    pub query_rate_limit: u32,
    pub build_rate_limit: u32,
    pub query_prefix: String,
    pub neo4j_offline: bool,
    pub extra_env: Vec<(String, String)>,
}

impl Default for AppOptions {
    fn default() -> Self {
        Self {
            dim: 8,
            llm_provider: "openai_responses",
            query_cache_ttl_secs: 0,
            rerank: false,
            decision: false,
            neo4j: false,
            embedding: true,
            qdrant: true,
            allow_anonymous: false,
            query_rate_limit: 100_000,
            build_rate_limit: 100_000,
            query_prefix: String::new(),
            neo4j_offline: false,
            extra_env: Vec::new(),
        }
    }
}

impl AppOptions {
    pub fn all_services() -> Self {
        Self {
            rerank: true,
            decision: true,
            neo4j: true,
            ..Self::default()
        }
    }
}

pub struct HttpReply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl std::fmt::Display for HttpReply {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HTTP {} {}", self.status.as_u16(), self.text())
    }
}

impl HttpReply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }

    pub fn detail(&self) -> String {
        let j = self.json();
        match j.get("detail") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => self.text(),
        }
    }
}

pub struct TestApp {
    pub base_url: String,
    pub mock_base: String,
    pub mock: Arc<Mutex<MockState>>,
    pub state: Arc<AppState>,
    pub dir: tempfile::TempDir,
    pub http: reqwest::Client,
}

impl TestApp {
    pub async fn start() -> Self {
        Self::start_with(AppOptions::default()).await
    }

    pub async fn start_with(opts: AppOptions) -> Self {
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.expect("mock bind");
        let mock_addr = mock_listener.local_addr().expect("mock addr");
        let mut initial = MockState {
            dim: opts.dim,
            ..MockState::default()
        };
        if opts.neo4j_offline {
            initial.neo4j_online = false;
        }
        let mock_state = Arc::new(Mutex::new(initial));
        let mock_router = Router::new().fallback(any(mock_handle)).with_state(mock_state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_router).await;
        });

        let dir = tempfile::tempdir().expect("tempdir");
        let mut map: HashMap<String, String> = HashMap::new();
        map.insert("BYRAG_AUTH_SECRET_KEY".into(), TEST_SECRET.into());
        map.insert("AUTH_SECRET_KEY".into(), TEST_SECRET.into());
        map.insert("AUTH_DB_PATH".into(), dir.path().join("auth.db").to_string_lossy().into_owned());
        map.insert("TENANT_DATA_ROOT".into(), dir.path().join("tenant_data").to_string_lossy().into_owned());
        map.insert("BYRAG_BCRYPT_COST".into(), "4".into());
        map.insert("LLM_PROVIDER".into(), opts.llm_provider.into());
        map.insert("LLM_BASE_URL".into(), format!("http://{mock_addr}/v1"));
        map.insert("LLM_API_KEY".into(), "mock-llm".into());
        map.insert("LLM_MODEL".into(), "mock-model".into());
        map.insert("LLM_REASONING_EFFORT".into(), "low".into());
        map.insert("LLM_MAX_RETRIES".into(), "0".into());
        map.insert("QDRANT_VECTOR_SIZE".into(), opts.dim.to_string());
        map.insert("DISABLE_RATE_LIMIT".into(), "1".into());
        map.insert("BYRAG_ADMIN_USERS".into(), "*".into());
        map.insert("QUERY_CACHE_TTL_SECS".into(), opts.query_cache_ttl_secs.to_string());
        map.insert("RATE_LIMIT_QUERY_PER_MINUTE".into(), opts.query_rate_limit.to_string());
        map.insert("RATE_LIMIT_BUILD_PER_MINUTE".into(), opts.build_rate_limit.to_string());
        map.insert("EMBEDDING_QUERY_PREFIX".into(), opts.query_prefix.clone());
        map.insert("BYRAG_ALLOW_ANON".into(), if opts.allow_anonymous { "1".into() } else { "0".into() });
        // Point bolt URI to a closed local port ONLY when testing offline fallback,
        // otherwise leave unset so HTTP reachability governs.
        if opts.neo4j_offline {
            let closed = closed_tcp_port();
            map.insert("NEO4J_URI".into(), format!("bolt://127.0.0.1:{closed}"));
        }

        if opts.embedding {
            map.insert("EMBEDDING_BASE_URL".into(), format!("http://{mock_addr}/v1"));
            map.insert("EMBEDDING_API_KEY".into(), "mock-emb".into());
            map.insert("EMBEDDING_MODEL".into(), "mock-emb".into());
        }
        if opts.qdrant {
            map.insert("QDRANT_URL".into(), format!("http://{mock_addr}/qdrant"));
            map.insert("QDRANT_API_KEY".into(), "mock-qdrant".into());
        }
        if opts.rerank {
            map.insert("RERANK_BASE_URL".into(), format!("http://{mock_addr}/v1"));
            map.insert("RERANK_API_KEY".into(), "mock-rr".into());
            map.insert("RERANK_MODEL".into(), "mock-rr".into());
        }
        if opts.decision {
            map.insert("DECISION_API_URL".into(), format!("http://{mock_addr}/decide"));
            map.insert("DECISION_API_KEY".into(), "mock-dec".into());
        }
        if opts.neo4j {
            map.insert("NEO4J_HTTP_URL".into(), format!("http://{mock_addr}/neo4j/db/neo4j/tx/commit"));
            map.insert("NEO4J_HTTP_AUTH".into(), "Basic bW9jazptb2Nr".into());
        }
        for (k, v) in &opts.extra_env {
            if v.is_empty() {
                map.remove(k);
            } else {
                map.insert(k.clone(), v.clone());
            }
        }

        let config = Config::from_lookup(|k| map.get(k).cloned());
        let state = AppState::new(config).expect("AppState::new");
        byrag_rag::http_compat::bootstrap_background(&state);
        let app_router = http::router(state.clone());

        let app_listener = TcpListener::bind("127.0.0.1:0").await.expect("app bind");
        let app_addr = app_listener.local_addr().expect("app addr");
        tokio::spawn(async move {
            let _ = axum::serve(app_listener, app_router.into_make_service()).await;
        });

        let http = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(30)).build().expect("reqwest client");
        Self {
            base_url: format!("http://{app_addr}"),
            mock_base: format!("http://{mock_addr}"),
            mock: mock_state,
            state,
            dir,
            http,
        }
    }

    pub fn auth_db_path(&self) -> PathBuf {
        self.dir.path().join("auth.db")
    }

    pub fn tenant_root(&self) -> PathBuf {
        self.dir.path().join("tenant_data")
    }

    pub async fn req(&self, method: &str, path: &str, token: Option<&str>, content_type: Option<&str>, body: Option<Vec<u8>>) -> HttpReply {
        let mut rb = self.http.request(
            method.parse::<Method>().unwrap_or(Method::GET),
            format!("{}{}", self.base_url, path),
        );
        if let Some(t) = token {
            rb = rb.header(header::AUTHORIZATION, format!("Bearer {t}"));
        }
        if let Some(ct) = content_type {
            rb = rb.header(header::CONTENT_TYPE, ct);
        }
        if let Some(b) = body {
            rb = rb.body(b);
        }
        let resp = rb.send().await.expect("HTTP request to app under test failed");
        let status = resp.status();
        let headers = resp.headers().clone();
        let body = resp.bytes().await.unwrap_or_default();
        HttpReply { status, headers, body }
    }

    pub async fn get(&self, path: &str, token: Option<&str>) -> HttpReply {
        self.req("GET", path, token, None, None).await
    }

    pub async fn delete(&self, path: &str, token: Option<&str>) -> HttpReply {
        self.req("DELETE", path, token, None, None).await
    }

    pub async fn post_json(&self, path: &str, token: Option<&str>, body: Value) -> HttpReply {
        self.req("POST", path, token, Some("application/json"), Some(body.to_string().into_bytes())).await
    }

    pub async fn put_json(&self, path: &str, token: Option<&str>, body: Value) -> HttpReply {
        self.req("PUT", path, token, Some("application/json"), Some(body.to_string().into_bytes())).await
    }

    pub async fn post_form(&self, path: &str, token: Option<&str>, form_pairs: &[(&str, &str)]) -> HttpReply {
        let encoded: Vec<String> = form_pairs.iter().map(|(k, v)| format!("{}={}", url_encode(k), url_encode(v))).collect();
        self.req("POST", path, token, Some("application/x-www-form-urlencoded"), Some(encoded.join("&").into_bytes())).await
    }

    pub async fn multipart(&self, method: &str, path: &str, token: Option<&str>, fields: &[(&str, &str)], files: &[(&str, &str, &[u8])]) -> HttpReply {
        let boundary = "byragParityBoundary42";
        let mut buf = Vec::new();
        for (name, val) in fields {
            buf.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n").as_bytes());
        }
        for (field, filename, content) in files {
            buf.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n").as_bytes());
            buf.extend_from_slice(content);
            buf.extend_from_slice(b"\r\n");
        }
        buf.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        self.req(method, path, token, Some(&format!("multipart/form-data; boundary={boundary}")), Some(buf)).await
    }

    /// Register a user and login via OAuth2 form-urlencoded → `(user_json, bearer_token)`.
    pub async fn register_and_login(&self, username: &str, password: &str) -> (Value, String) {
        let reg = self.post_json("/api/auth/register", None, json!({"username": username, "password": password})).await;
        assert_eq!(reg.status, StatusCode::CREATED, "register failed: {}", reg.text());
        let user = reg.json();
        let tok = self.post_form("/api/auth/token", None, &[("username", username), ("password", password)]).await;
        assert_eq!(tok.status, StatusCode::OK, "login failed: {}", tok.text());
        let token = tok.json()["access_token"].as_str().expect("access_token").to_string();
        (user, token)
    }

}

