//! Shared harness for the integration tests.
//!
//! Every test gets its own scripted mock of all external services (LLM,
//! embedding, rerank, decision, Qdrant, Neo4j) on `127.0.0.1:0`, its own
//! temporary `auth.db` and tenant data root, and an in-process router. No test
//! reaches the network, and the only "keys" are obvious mock placeholders.

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, HeaderMap, Method, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use byrag_rag::corpus::Chunk;
use byrag_rag::{http, AppState, Config};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tower::ServiceExt;

// --- mock server ------------------------------------------------------------

/// What a mock reply sends.
#[derive(Clone)]
pub enum ReplyBody {
    /// A JSON document.
    Json(Value),
    /// Raw text with a content type (used for SSE).
    Text(String, &'static str),
    /// A reply computed from the request it answers.
    Dynamic(Arc<dyn Fn(&Recorded) -> Reply + Send + Sync>),
}

impl std::fmt::Debug for ReplyBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(value) => write!(f, "Json({value})"),
            Self::Text(text, content_type) => write!(f, "Text({text:?}, {content_type})"),
            Self::Dynamic(_) => f.write_str("Dynamic"),
        }
    }
}

/// One scripted mock reply.
#[derive(Clone, Debug)]
pub struct Reply {
    /// HTTP status.
    pub status: u16,
    /// Body.
    pub body: ReplyBody,
}

impl Reply {
    /// A JSON reply with the given status.
    pub fn json(status: u16, body: Value) -> Self {
        Self {
            status,
            body: ReplyBody::Json(body),
        }
    }

    /// A 200 JSON reply.
    pub fn ok(body: Value) -> Self {
        Self::json(200, body)
    }

    /// A raw text reply.
    pub fn text(status: u16, text: impl Into<String>, content_type: &'static str) -> Self {
        Self {
            status,
            body: ReplyBody::Text(text.into(), content_type),
        }
    }

    /// A reply computed from the request.
    pub fn dynamic<F>(f: F) -> Self
    where
        F: Fn(&Recorded) -> Reply + Send + Sync + 'static,
    {
        Self {
            status: 200,
            body: ReplyBody::Dynamic(Arc::new(f)),
        }
    }
}

impl IntoResponse for Reply {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        match self.body {
            ReplyBody::Json(value) => (status, Json(value)).into_response(),
            ReplyBody::Text(text, content_type) => {
                (status, [(header::CONTENT_TYPE, content_type)], text).into_response()
            }
            ReplyBody::Dynamic(_) => {
                (StatusCode::INTERNAL_SERVER_ERROR, "dynamic reply was not resolved").into_response()
            }
        }
    }
}

/// A request the mock received.
#[derive(Clone, Debug)]
pub struct Recorded {
    /// HTTP method.
    pub method: String,
    /// Request path (no query string).
    pub path: String,
    /// Query string as received, e.g. `wait=true`.
    pub query: Option<String>,
    /// Script key the request was filed under.
    pub key: String,
    /// Request headers, names lower-cased.
    pub headers: HashMap<String, String>,
    /// Parsed JSON body, or `Null`.
    pub body: Value,
}

impl Recorded {
    /// A header value.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

#[derive(Default)]
struct MockState {
    scripts: HashMap<String, VecDeque<Reply>>,
    defaults: HashMap<String, Reply>,
    recorded: Vec<Recorded>,
}

/// Which scripted reply a request uses.
///
/// Services are told apart by path; Qdrant operations additionally by the
/// collection (`documents` / `questions`) and Neo4j by the statement text, so a
/// test can script one operation without affecting the others.
fn script_key(method: &str, path: &str, body: &Value) -> String {
    let trimmed = path.trim_end_matches('/');
    let collection = if trimmed.contains("questions") {
        "questions"
    } else {
        "documents"
    };
    if trimmed.ends_with("/points/search") {
        return format!("qdrant.{collection}.search");
    }
    if trimmed.ends_with("/points/scroll") {
        return "qdrant.scroll".to_string();
    }
    if trimmed.ends_with("/points/delete") {
        return format!("qdrant.{collection}.delete");
    }
    if trimmed.ends_with("/points") && method == "PUT" {
        return format!("qdrant.{collection}.upsert");
    }
    if trimmed.ends_with("/points") && method == "POST" {
        // In Qdrant this is the batch-update endpoint, not upsert.
        return format!("qdrant.{collection}.batch_update");
    }
    if trimmed.ends_with("/v1/embeddings") {
        return "embeddings".to_string();
    }
    if trimmed.ends_with("/v1/responses") {
        return "llm.responses".to_string();
    }
    if trimmed.ends_with("/v1/chat/completions") {
        return "llm.chat".to_string();
    }
    if trimmed.ends_with("/v1/rerank") {
        return "rerank".to_string();
    }
    if trimmed.ends_with("/decide") {
        return "decide".to_string();
    }
    if trimmed.ends_with("/tx/commit") {
        let statement = body
            .get("statements")
            .and_then(Value::as_array)
            .and_then(|statements| statements.first())
            .and_then(|statement| statement.get("statement"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        return if statement.contains("shortestPath") {
            "neo4j.path".to_string()
        } else if statement.contains("UNION ALL") {
            "neo4j.relations".to_string()
        } else if statement.contains("count(e) AS cnt") {
            "neo4j.stats".to_string()
        } else if statement.contains("MERGE (e:Entity") {
            "neo4j.upsert_entities".to_string()
        } else if statement.contains("MERGE (a:Entity") {
            "neo4j.upsert_relations".to_string()
        } else {
            "neo4j.search".to_string()
        };
    }
    if trimmed.contains("/collections/") {
        return match method {
            "GET" => "qdrant.collection.get".to_string(),
            "PUT" => "qdrant.collection.create".to_string(),
            other => format!("qdrant.collection.{other}"),
        };
    }
    format!("{method} {path}")
}

async fn handle(
    State(state): State<Arc<Mutex<MockState>>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path = uri.path().to_string();
    let query = uri.query().map(str::to_string);
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let key = script_key(method.as_str(), &path, &parsed);
    let recorded = Recorded {
        method: method.to_string(),
        path,
        query,
        key: key.clone(),
        headers: headers
            .iter()
            .filter_map(|(name, value)| {
                value
                    .to_str()
                    .ok()
                    .map(|value| (name.as_str().to_ascii_lowercase(), value.to_string()))
            })
            .collect(),
        body: parsed,
    };

    let reply = {
        let mut guard = state.lock().expect("mock state");
        let scripted = guard.scripts.get_mut(&key).and_then(VecDeque::pop_front);
        let reply = scripted
            .or_else(|| guard.defaults.get(&key).cloned())
            .unwrap_or_else(|| Reply::json(404, json!({ "error": format!("no mock reply for {key}") })));
        guard.recorded.push(recorded.clone());
        reply
    };

    // Model Qdrant's real /points routing when a test has not scripted a reply:
    // PUT /points is upsert ({"points": [...]}), while POST /points is batch
    // update ({"ids": [...]}) and rejects an upsert-shaped body with 400.
    let scripted = {
        let guard = state.lock().expect("mock state");
        guard
            .defaults
            .contains_key(&key)
            || guard.scripts.get(&key).is_some_and(|queue| !queue.is_empty())
    };
    if !scripted {
        let missing_points = key.starts_with("qdrant.")
            && key.ends_with(".upsert")
            && recorded.body.get("points").and_then(Value::as_array).is_none();
        let missing_ids = key.starts_with("qdrant.")
            && key.ends_with(".batch_update")
            && (recorded.body.get("points").is_some() || recorded.body.get("ids").is_none());
        if missing_points {
            return Reply::json(
                400,
                json!({ "status": { "error": "Format error in JSON body: missing field `points`" } }),
            )
            .into_response();
        }
        if missing_ids {
            return Reply::json(
                400,
                json!({ "status": { "error": "Format error in JSON body: missing field `ids`" } }),
            )
            .into_response();
        }
    }

    match reply.body {
        ReplyBody::Dynamic(compute) => compute(&recorded).into_response(),
        other => Reply {
            status: reply.status,
            body: other,
        }
        .into_response(),
    }
}

/// A scripted mock of all external services.
pub struct Mock {
    /// Base URL, e.g. `http://127.0.0.1:34567`.
    pub base_url: String,
    state: Arc<Mutex<MockState>>,
}

impl Mock {
    /// Start the mock on an ephemeral port.
    pub async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let address = listener.local_addr().expect("mock address");
        let state = Arc::new(Mutex::new(MockState::default()));
        let router = Router::new().fallback(any(handle)).with_state(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            base_url: format!("http://{address}"),
            state,
        }
    }

    /// Absolute URL of a path on the mock.
    pub fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    /// Queue one reply for the next request with this key (first in, first out).
    pub fn on(&self, key: &str, reply: Reply) {
        self.state
            .lock()
            .expect("mock state")
            .scripts
            .entry(key.to_string())
            .or_default()
            .push_back(reply);
    }

    /// Reply to every request with this key that has no queued reply.
    pub fn always(&self, key: &str, reply: Reply) {
        self.state
            .lock()
            .expect("mock state")
            .defaults
            .insert(key.to_string(), reply);
    }

    /// Every request recorded for a key, in order.
    pub fn requests(&self, key: &str) -> Vec<Recorded> {
        self.state
            .lock()
            .expect("mock state")
            .recorded
            .iter()
            .filter(|request| request.key == key)
            .cloned()
            .collect()
    }

    /// How many requests were recorded for a key.
    pub fn count(&self, key: &str) -> usize {
        self.requests(key).len()
    }

    /// The last request recorded for a key.
    pub fn last(&self, key: &str) -> Option<Recorded> {
        self.requests(key).pop()
    }

    /// Every recorded request, in arrival order.
    pub fn all_requests(&self) -> Vec<Recorded> {
        self.state.lock().expect("mock state").recorded.clone()
    }

    /// Total number of recorded requests.
    pub fn total_requests(&self) -> usize {
        self.state.lock().expect("mock state").recorded.len()
    }
}

// --- reply builders ---------------------------------------------------------

/// An OpenAI-compatible embeddings reply: one vector per input.
pub fn embeddings_reply(vector_size: usize) -> Reply {
    Reply::dynamic(move |request| {
        let inputs = request
            .body
            .get("input")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let length = text.as_str().map_or(0, |text| text.chars().count()) as f64;
                let mut vector = vec![0.0; vector_size];
                if vector_size >= 2 {
                    vector[0] = length / 100.0;
                    vector[1] = index as f64;
                }
                json!({ "index": index, "embedding": vector })
            })
            .collect();
        Reply::ok(json!({ "data": data, "model": "mock-embedding-model" }))
    })
}

/// A Responses API reply with `output_text`.
pub fn responses_reply(text: &str) -> Reply {
    Reply::ok(json!({ "output_text": text, "usage": { "total_tokens": 12 } }))
}

/// A Chat Completions reply.
pub fn chat_reply(text: &str) -> Reply {
    Reply::ok(json!({
        "choices": [{ "message": { "role": "assistant", "content": text } }],
        "usage": { "total_tokens": 12 }
    }))
}

/// A Qdrant search reply: `(score, payload)` pairs.
pub fn qdrant_points(points: &[(f64, Value)]) -> Reply {
    Reply::ok(json!({
        "result": points
            .iter()
            .map(|(score, payload)| json!({ "id": 1, "score": score, "payload": payload }))
            .collect::<Vec<_>>(),
        "status": "ok"
    }))
}

/// A Qdrant document payload.
pub fn doc_payload(tenant_id: &str, doc_id: &str, text: &str) -> Value {
    json!({ "tenant_id": tenant_id, "doc_id": doc_id, "source": "seed.md", "text": text })
}

/// A Qdrant question payload.
pub fn question_payload(tenant_id: &str, question: &str, doc_ids: &[&str]) -> Value {
    json!({ "tenant_id": tenant_id, "question": question, "doc_ids": doc_ids })
}

/// A Neo4j transaction reply: `(columns, rows)` per result.
pub fn neo4j_results(results: &[(&[&str], Vec<Vec<Value>>)]) -> Reply {
    Reply::ok(json!({
        "results": results
            .iter()
            .map(|(columns, rows)| json!({
                "columns": columns,
                "data": rows.iter().map(|row| json!({ "row": row })).collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>(),
        "errors": []
    }))
}

/// A Neo4j reply with no rows.
pub fn neo4j_empty() -> Reply {
    neo4j_results(&[(&["name"], Vec::new())])
}

/// A decision reply: `answers` is an object of `{question: {choice, confidence}}`.
pub fn decision_reply(answers: Value) -> Reply {
    Reply::ok(json!({ "answers": answers, "ms": 42 }))
}

/// A routing decision reply.
pub fn routing_reply(graph: &str, bm25: &str, rerank: &str) -> Reply {
    decision_reply(json!({
        "need_graph": { "choice": graph, "confidence": 0.9 },
        "need_bm25": { "choice": bm25, "confidence": 0.8 },
        "need_rerank": { "choice": rerank, "confidence": 0.7 },
    }))
}

// --- the application under test ----------------------------------------------

/// Which services are configured for a test.
#[derive(Clone, Debug)]
pub struct Options {
    /// LLM provider (`openai_responses` or `openai_compatible`).
    pub llm_provider: &'static str,
    /// `LLM_MODEL`.
    pub llm_model: &'static str,
    /// `LLM_REASONING_EFFORT`.
    pub reasoning_effort: &'static str,
    /// `LLM_MAX_RETRIES`.
    pub llm_max_retries: u32,
    /// Configure the embedding service.
    pub embedding: bool,
    /// Configure the vector store.
    pub qdrant: bool,
    /// Configure the reranker.
    pub rerank: bool,
    /// Configure the decision service.
    pub decision: bool,
    /// `DECISION_TIMEOUT`.
    pub decision_timeout: &'static str,
    /// `DECISION_MAX_RETRIES`.
    pub decision_max_retries: u32,
    /// Configure the graph database.
    pub neo4j: bool,
    /// `QUERY_CACHE_TTL_SECS`; `0` disables the cache.
    pub cache_ttl_secs: &'static str,
    /// `BYRAG_ALLOW_ANON`.
    pub allow_anonymous: bool,
    /// Vector dimension used by the store.
    pub vector_size: usize,
    /// `RATE_LIMIT_QUERY_PER_MINUTE`.
    pub query_rate_limit: &'static str,
    /// `RATE_LIMIT_BUILD_PER_MINUTE`.
    pub build_rate_limit: &'static str,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            llm_provider: "openai_responses",
            llm_model: "mock-model",
            reasoning_effort: "low",
            llm_max_retries: 0,
            embedding: true,
            qdrant: true,
            rerank: false,
            decision: false,
            decision_timeout: "10",
            decision_max_retries: 2,
            neo4j: false,
            cache_ttl_secs: "0",
            allow_anonymous: false,
            vector_size: 4,
            query_rate_limit: "100000",
            build_rate_limit: "100000",
        }
    }
}

/// An in-process API instance with its own mock services and data directory.
pub struct TestApp {
    /// The router under test.
    pub router: Router,
    /// Shared application state.
    pub state: Arc<AppState>,
    /// The mock services.
    pub mock: Mock,
    /// Temporary data directory (`auth.db`, tenant data).
    pub dir: tempfile::TempDir,
}

impl TestApp {
    /// Start the mock, then the API configured by `options` plus extra env pairs
    /// (e.g. `BYRAG_TENANT_PROJECTION_KEY`, `BYRAG_OIDC_PROVIDERS`) without mutating
    /// process-global environment variables.
    pub async fn start_with_extra_env(options: Options, extra: &[(&str, &str)]) -> Self {
        Self::start_inner(options, extra).await
    }

    /// Start the mock, then the API configured by `options`.
    pub async fn start(options: Options) -> Self {
        Self::start_inner(options, &[]).await
    }

    async fn start_inner(options: Options, extra: &[(&str, &str)]) -> Self {
        let mock = Mock::start().await;
        let dir = tempfile::tempdir().expect("temp dir");

        let mut pairs: Vec<(String, String)> = vec![
            ("BYRAG_AUTH_SECRET_KEY".into(), "mock-signing-secret".into()),
            ("AUTH_DB_PATH".into(), dir.path().join("auth.db").to_string_lossy().into_owned()),
            (
                "TENANT_DATA_ROOT".into(),
                dir.path().join("tenant_data").to_string_lossy().into_owned(),
            ),
            ("BYRAG_BCRYPT_COST".into(), "4".into()),
            ("LLM_PROVIDER".into(), options.llm_provider.into()),
            ("LLM_BASE_URL".into(), mock.url("/v1")),
            ("LLM_API_KEY".into(), "mock-llm-key".into()),
            ("LLM_MODEL".into(), options.llm_model.into()),
            ("LLM_REASONING_EFFORT".into(), options.reasoning_effort.into()),
            ("LLM_MAX_RETRIES".into(), options.llm_max_retries.to_string()),
            ("QDRANT_VECTOR_SIZE".into(), options.vector_size.to_string()),
            ("QUERY_CACHE_TTL_SECS".into(), options.cache_ttl_secs.into()),
            ("RATE_LIMIT_QUERY_PER_MINUTE".into(), options.query_rate_limit.into()),
            ("RATE_LIMIT_BUILD_PER_MINUTE".into(), options.build_rate_limit.into()),
            ("BYRAG_ADMIN_USERS".into(), "*".into()),
        ];
        if options.allow_anonymous {
            pairs.push(("BYRAG_ALLOW_ANON".into(), "1".into()));
        }
        if options.embedding {
            pairs.push(("EMBEDDING_BASE_URL".into(), mock.url("/v1")));
            pairs.push(("EMBEDDING_API_KEY".into(), "mock-embedding-key".into()));
            pairs.push(("EMBEDDING_MODEL".into(), "mock-embedding-model".into()));
        }
        if options.qdrant {
            pairs.push(("QDRANT_URL".into(), mock.url("/qdrant")));
            pairs.push(("QDRANT_API_KEY".into(), "mock-qdrant-key".into()));
        }
        if options.rerank {
            pairs.push(("RERANK_BASE_URL".into(), mock.url("/v1")));
            pairs.push(("RERANK_API_KEY".into(), "mock-rerank-key".into()));
            pairs.push(("RERANK_MODEL".into(), "mock-reranker".into()));
        }
        if options.decision {
            pairs.push(("DECISION_API_URL".into(), mock.url("/decide")));
            pairs.push(("DECISION_API_KEY".into(), "mock-decision-key".into()));
            pairs.push(("DECISION_TIMEOUT".into(), options.decision_timeout.into()));
            pairs.push(("DECISION_MAX_RETRIES".into(), options.decision_max_retries.to_string()));
        }
        if options.neo4j {
            pairs.push(("NEO4J_HTTP_URL".into(), mock.url("/neo4j/db/neo4j/tx/commit")));
            pairs.push(("NEO4J_HTTP_AUTH".into(), "Basic bW9jay1uZW80ajp0ZXN0".into()));
        }
        for (name, value) in extra {
            pairs.retain(|(existing, _)| existing != *name);
            pairs.push(((*name).to_string(), (*value).to_string()));
        }

        let config = Config::from_lookup(|key| {
            pairs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        });
        let state = AppState::new(config).expect("app state");
        let router = http::router(state.clone());

        // Defaults that keep unrelated channels quiet.
        mock.always("embeddings", embeddings_reply(options.vector_size));
        mock.always("qdrant.collection.get", Reply::ok(json!({ "result": { "status": "green" } })));
        mock.always("qdrant.documents.search", qdrant_points(&[]));
        mock.always("qdrant.questions.search", qdrant_points(&[]));
        mock.always("qdrant.scroll", Reply::ok(json!({ "result": { "points": [] } })));
        mock.always("qdrant.documents.upsert", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("qdrant.questions.upsert", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("qdrant.documents.delete", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("qdrant.questions.delete", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("neo4j.search", neo4j_empty());
        mock.always("neo4j.relations", neo4j_empty());
        mock.always("neo4j.path", neo4j_empty());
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

    /// Start with every service configured.
    pub async fn start_all() -> Self {
        Self::start(Options {
            rerank: true,
            decision: true,
            neo4j: true,
            ..Options::default()
        })
        .await
    }

    /// Send a request; returns the status and the raw body.
    pub async fn send(&self, method: &str, path: &str, token: Option<&str>, body: Option<Value>) -> (StatusCode, Bytes) {
        self.send_raw(
            method,
            path,
            token,
            body.map(|body| (body.to_string().into_bytes(), "application/json")),
        )
        .await
    }

    /// Send a request with a raw body and content type.
    pub async fn send_raw(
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
        let request = match body {
            Some((bytes, content_type)) => builder
                .header(header::CONTENT_TYPE, content_type)
                .body(Body::from(bytes))
                .expect("request"),
            None => builder.body(Body::empty()).expect("request"),
        };
        let response = self.router.clone().oneshot(request).await.expect("response");
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes();
        (status, bytes)
    }

    /// POST a JSON body and parse the JSON response.
    pub async fn post(&self, path: &str, token: Option<&str>, body: Value) -> (StatusCode, Value) {
        let (status, bytes) = self.send("POST", path, token, Some(body)).await;
        (status, parse_json(&bytes))
    }

    /// Send a request with arbitrary headers and an optional JSON body.
    pub async fn send_headers(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder().method(method).uri(path);
        for (name, value) in headers {
            builder = builder.header(*name, *value);
        }
        let request = match body {
            Some(value) => builder
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(value.to_string()))
                .expect("request"),
            None => builder.body(Body::empty()).expect("request"),
        };
        let response = self.router.clone().oneshot(request).await.expect("response");
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("body")
            .to_bytes();
        (status, parse_json(&bytes))
    }

    /// GET and parse the JSON response.
    pub async fn get(&self, path: &str, token: Option<&str>) -> (StatusCode, Value) {
        let (status, bytes) = self.send("GET", path, token, None).await;
        (status, parse_json(&bytes))
    }

    /// Register a user in a new tenant and return `(user, access token)`.
    pub async fn register(&self, username: &str) -> (Value, String) {
        let (status, user) = self
            .post(
                "/api/auth/register",
                None,
                json!({ "username": username, "password": "Passw0rd", "tenant_name": "Test Tenant" }),
            )
            .await;
        assert_eq!(status, StatusCode::CREATED, "register failed: {user}");
        let token = self
            .post(
                "/api/auth/token",
                None,
                json!({ "username": username, "password": "Passw0rd" }),
            )
            .await
            .1["access_token"]
            .as_str()
            .expect("access token")
            .to_string();
        (user, token)
    }

    /// The tenant id of a user object returned by `register`.
    pub fn tenant_of(user: &Value) -> String {
        user["tenant_id"].as_str().expect("tenant_id").to_string()
    }

    /// Write chunks straight into a tenant's corpus (bypassing ingestion).
    pub fn seed_chunks(&self, tenant_id: &str, chunks: &[(&str, &str)]) {
        let corpus = self
            .state
            .corpus
            .get(tenant_id, true)
            .expect("corpus")
            .expect("corpus exists");
        let chunks: Vec<Chunk> = chunks
            .iter()
            .map(|(id, text)| Chunk {
                id: (*id).to_string(),
                source: "seed.md".to_string(),
                chunk_size: 1000,
                text: (*text).to_string(),
            })
            .collect();
        corpus.upsert_chunks(&chunks).expect("seed chunks");
    }

    /// Number of chunks in a tenant's corpus (`None` when it has no corpus file).
    pub fn chunk_count(&self, tenant_id: &str) -> Option<usize> {
        self.state
            .corpus
            .get(tenant_id, false)
            .expect("corpus")
            .map(|corpus| corpus.chunk_count().expect("count"))
    }
}

/// Parse a response body as JSON; `Null` when it is not JSON.
pub fn parse_json(bytes: &Bytes) -> Value {
    serde_json::from_slice(bytes).unwrap_or(Value::Null)
}

/// Build a `multipart/form-data` body: `(field name, filename, content)` parts.
pub fn multipart_body(boundary: &str, parts: &[(&str, Option<&str>, &str)]) -> (Vec<u8>, String) {
    let mut body = Vec::new();
    for (name, filename, content) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match filename {
            Some(filename) => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n\r\n").as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(content.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

/// The `id` values of `source_documents`, in order.
pub fn doc_ids(response: &Value) -> Vec<String> {
    response["source_documents"]
        .as_array()
        .expect("source_documents")
        .iter()
        .map(|doc| doc["id"].as_str().unwrap_or_default().to_string())
        .collect()
}
