//! Local mock of the embedding, rerank and Qdrant HTTP endpoints.
//!
//! The server binds `127.0.0.1:0`; no test reaches the network or needs a key.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Method, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::any;
use axum::{Json, Router};
use byrag_vector::{MemoryPoint, MemoryVectorIndex, VectorConfig};
use serde_json::{json, Value};
use tokio::task::JoinHandle;

pub const DIM: usize = 1024;
pub const COLLECTION: &str = "byrag_amf_memory";
pub const EMBEDDINGS_PATH: &str = "/v1/embeddings";
pub const RERANK_PATH: &str = "/v1/rerank";
pub const TENANT: &str = "tenant-1";
pub const WORKSPACE: &str = "workspace-1";
pub const OWNER: &str = "user-1";
/// A fake credential; it is never sent anywhere but the local mock.
pub const TEST_KEY: &str = "test-key-not-a-secret";

pub fn collection_path(suffix: &str) -> String {
    format!("/collections/{COLLECTION}{suffix}")
}

pub fn points_path() -> String {
    collection_path("/points")
}

pub fn query_path() -> String {
    collection_path("/points/query")
}

pub fn delete_path() -> String {
    collection_path("/points/delete")
}

/// One request the mock received.
#[derive(Clone, Debug)]
pub struct RecordedRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

impl RecordedRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    /// The strings of the `input` array (embedding requests).
    pub fn inputs(&self) -> Vec<String> {
        self.body["input"]
            .as_array()
            .expect("input array")
            .iter()
            .map(|value| value.as_str().expect("string input").to_string())
            .collect()
    }
}

/// What the mock answers with.
#[derive(Clone, Debug)]
pub struct MockResponse {
    pub status: u16,
    pub body: Value,
    pub raw: Option<String>,
    pub delay: Option<Duration>,
}

impl MockResponse {
    pub fn ok(body: Value) -> Self {
        Self {
            status: 200,
            body,
            raw: None,
            delay: None,
        }
    }

    pub fn status(status: u16) -> Self {
        Self {
            status,
            body: json!({"status": {"error": format!("mock status {status}")}}),
            raw: None,
            delay: None,
        }
    }

    pub fn raw(status: u16, raw: impl Into<String>) -> Self {
        Self {
            status,
            body: Value::Null,
            raw: Some(raw.into()),
            delay: None,
        }
    }

    pub fn delayed(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }
}

pub type Responder = Arc<dyn Fn(&RecordedRequest) -> MockResponse + Send + Sync>;

/// Shared record of requests and per-route responders.
#[derive(Default)]
pub struct MockState {
    requests: Mutex<Vec<RecordedRequest>>,
    routes: Mutex<HashMap<(String, String), Responder>>,
}

impl MockState {
    /// Answer `method path` with `responder` (replacing any earlier one).
    pub fn on<F>(&self, method: &str, path: &str, responder: F)
    where
        F: Fn(&RecordedRequest) -> MockResponse + Send + Sync + 'static,
    {
        self.routes().insert(
            (method.to_ascii_uppercase(), path.to_string()),
            Arc::new(responder),
        );
    }

    /// Answer `method path` with a shared responder.
    pub fn on_responder(&self, method: &str, path: &str, responder: Responder) {
        self.routes()
            .insert((method.to_ascii_uppercase(), path.to_string()), responder);
    }

    /// Register the default Qdrant routes (collection exists, writes succeed).
    pub fn register_qdrant_routes(&self, dim: usize) {
        for prefix in ["", "/qdrant"] {
            self.on(
                "GET",
                &format!("{prefix}{}", collection_path("")),
                move |_| {
                    MockResponse::ok(json!({"result": {"config": {"params": {
                        "vectors": {"size": dim, "distance": "Cosine"}
                    }}}}))
                },
            );
            self.on("PUT", &format!("{prefix}{}", collection_path("")), |_| {
                MockResponse::ok(json!({"result": true}))
            });
            self.on("PUT", &format!("{prefix}{}", points_path()), |_| {
                MockResponse::ok(json!({"result": {"operation_id": 1, "status": "completed"}}))
            });
            self.on("POST", &format!("{prefix}{}", delete_path()), |_| {
                MockResponse::ok(json!({"result": {"operation_id": 2, "status": "completed"}}))
            });
            self.on("POST", &format!("{prefix}{}", query_path()), |_| {
                MockResponse::ok(json!({"result": {"points": []}}))
            });
        }
    }

    pub fn requests(&self) -> Vec<RecordedRequest> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn requests_for(&self, method: &str, path: &str) -> Vec<RecordedRequest> {
        let method = method.to_ascii_uppercase();
        self.requests()
            .into_iter()
            .filter(|request| request.method == method && request.path == path)
            .collect()
    }

    fn push(&self, request: RecordedRequest) {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(request);
    }

    fn responder(&self, method: &Method, path: &str) -> Option<Responder> {
        self.routes()
            .get(&(method.as_str().to_ascii_uppercase(), path.to_string()))
            .cloned()
    }

    fn routes(&self) -> MutexGuard<'_, HashMap<(String, String), Responder>> {
        self.routes.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

async fn dispatch(
    State(state): State<Arc<MockState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> impl IntoResponse {
    let request = RecordedRequest {
        method: method.as_str().to_ascii_uppercase(),
        path: uri.path().to_string(),
        query: uri.query().unwrap_or_default().to_string(),
        headers: headers
            .iter()
            .map(|(name, value)| {
                (
                    name.as_str().to_string(),
                    value.to_str().unwrap_or_default().to_string(),
                )
            })
            .collect(),
        body: serde_json::from_slice(&body).unwrap_or(Value::Null),
    };
    state.push(request.clone());
    let Some(responder) = state.responder(&method, &request.path) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"unexpected_route": request.path})),
        )
            .into_response();
    };
    let response = responder(&request);
    if let Some(delay) = response.delay {
        tokio::time::sleep(delay).await;
    }
    let status = StatusCode::from_u16(response.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    match response.raw {
        Some(raw) => (status, raw).into_response(),
        None => (status, Json(response.body)).into_response(),
    }
}

/// A mock server bound to an ephemeral loopback port.
pub struct MockServer {
    pub base_url: String,
    pub state: Arc<MockState>,
    handle: JoinHandle<()>,
}

impl MockServer {
    pub async fn start() -> Self {
        let state = Arc::new(MockState::default());
        state.register_qdrant_routes(DIM);
        state.on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
        let app = Router::new()
            .fallback(any(dispatch))
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock server");
        let address = listener.local_addr().expect("mock server address");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{address}"),
            state,
            handle,
        }
    }

    /// Direct Qdrant root (`api-key` auth).
    pub fn qdrant_url(&self) -> String {
        self.base_url.clone()
    }

    /// Qdrant behind the `/qdrant` proxy path (`Bearer` auth).
    pub fn qdrant_proxy_url(&self) -> String {
        format!("{}/qdrant", self.base_url)
    }

    /// OpenAI-compatible root serving `/embeddings` and `/rerank`.
    pub fn openai_url(&self) -> String {
        format!("{}/v1", self.base_url)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

/// Read a JSON array of numbers as `f32`.
///
/// Vectors travel as the shortest decimal that round-trips as `f32`, so the
/// mock parses them into `f64` values that differ in the low bits from the
/// widened `f32`; comparing as `f32` is what "the same vector" means here.
pub fn f32_vector(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .expect("vector array")
        .iter()
        .map(|component| component.as_f64().expect("vector component") as f32)
        .collect()
}

/// The vectors of a Qdrant upsert request, in request order.
pub fn stored_vectors(request: &RecordedRequest) -> Vec<Vec<f32>> {
    request.body["points"]
        .as_array()
        .expect("points array")
        .iter()
        .map(|point| f32_vector(&point["vector"]))
        .collect()
}

/// The vector the mock embedder returns for `text`.
pub fn vector_for(text: &str, dim: usize) -> Vec<f32> {
    let seed = text
        .chars()
        .fold(0_u32, |acc, c| acc.wrapping_mul(31).wrapping_add(c as u32));
    (0..dim)
        .map(|j| ((seed.wrapping_add(j as u32) % 251) as f32) / 251.0)
        .collect()
}

/// An embedder returning one distinct vector per input text.
///
/// With `reverse`, the `data` array is sent in reverse order, so a client that
/// ignores the `index` field would mix the vectors up.
pub fn embeddings(dim: usize, reverse: bool) -> Responder {
    Arc::new(move |request| {
        let inputs = request.body["input"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let mut data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, text)| {
                json!({
                    "index": index,
                    "embedding": vector_for(text.as_str().unwrap_or_default(), dim),
                })
            })
            .collect();
        if reverse {
            data.reverse();
        }
        MockResponse::ok(json!({"data": data, "model": request.body["model"]}))
    })
}

/// A Qdrant query responder returning `points`.
pub fn query_responder(points: Vec<Value>) -> Responder {
    Arc::new(move |_| MockResponse::ok(json!({"result": {"points": points.clone()}})))
}

/// One Qdrant scored point for `entry_id`, with `extra` merged into the payload.
pub fn scored(entry_id: &str, score: f64, extra: Value) -> Value {
    let mut payload = json!({
        "entry_id": entry_id,
        "amf_tenant_id": TENANT,
        "amf_workspace_id": WORKSPACE,
        "owner_user_id": "",
        "tier": "semantic",
        "scope": "workspace",
        "path": format!("memory/{entry_id}.md"),
        "line": 1,
        "memory_kind": "note",
        "created_at": "2026-01-01T00:00:00Z",
        "text": format!("text of {entry_id}"),
        "content_hash": format!("hash-of-{entry_id}"),
    });
    if let (Some(map), Some(extra)) = (payload.as_object_mut(), extra.as_object()) {
        for (key, value) in extra {
            map.insert(key.clone(), value.clone());
        }
    }
    json!({"id": "00000000-0000-5000-8000-000000000000", "score": score, "payload": payload})
}

/// Configuration pointing every upstream at `server`.
pub fn config(server: &MockServer, overrides: &[(&str, &str)]) -> VectorConfig {
    let mut env = HashMap::from([
        ("EMBEDDING_BASE_URL".to_string(), server.openai_url()),
        ("RERANK_BASE_URL".to_string(), server.openai_url()),
        ("QDRANT_URL".to_string(), server.qdrant_url()),
    ]);
    for (key, value) in overrides {
        env.insert((*key).to_string(), (*value).to_string());
    }
    VectorConfig::from_lookup(move |key| env.get(key).cloned())
}

/// An index talking to `server`.
pub fn index_for(server: &MockServer, overrides: &[(&str, &str)]) -> MemoryVectorIndex {
    MemoryVectorIndex::new(config(server, overrides))
        .expect("mock collection is a memory collection")
}

/// An index talking to `server`; alias of [`index_for`].
pub fn index(server: &MockServer, overrides: &[(&str, &str)]) -> MemoryVectorIndex {
    index_for(server, overrides)
}

/// A fully populated memory point of the default tenant/workspace.
pub fn point(entry_id: &str, text: &str) -> MemoryPoint {
    MemoryPoint::new(entry_id, TENANT, WORKSPACE, text)
        .with_owner(OWNER)
        .with_tier("semantic", "workspace")
        .with_location(format!("memory/{entry_id}.md"), 1)
        .with_kind("note")
        .with_created_at("2026-01-01T00:00:00Z")
}
