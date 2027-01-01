//! A scripted mock of both upstreams for the integration tests.
//!
//! Each mock binds `127.0.0.1:0`, records every request (method, path, query,
//! headers, body) and answers from a route table. Nothing here reaches the
//! network, and the only "secrets" are obvious test placeholders.

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Method, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;

/// One recorded upstream request.
#[derive(Debug, Clone)]
pub struct Recorded {
    /// HTTP method.
    pub method: String,
    /// Request path.
    pub path: String,
    /// Raw query string, without `?`.
    pub query: String,
    /// Request headers, lower-cased names.
    pub headers: HashMap<String, String>,
    /// The body parsed as JSON, or `Null` when it was not JSON.
    pub body: Value,
}

impl Recorded {
    /// A header value by lower-cased name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }

    /// The decoded query parameters.
    pub fn query_pairs(&self) -> Vec<(String, String)> {
        query_pairs(&self.query)
    }

    /// A query parameter by name.
    pub fn query_param(&self, name: &str) -> Option<String> {
        self.query_pairs()
            .into_iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value)
    }

    /// The body as a JSON object.
    pub fn form(&self) -> &serde_json::Map<String, Value> {
        self.body.as_object().expect("a JSON object body")
    }
}

/// What a mock answers with.
#[derive(Debug, Clone)]
pub struct Reply {
    /// HTTP status.
    pub status: u16,
    /// JSON body.
    pub body: Value,
    /// Artificial delay before answering, in milliseconds (0 = immediate).
    pub delay_ms: u64,
}

impl Reply {
    /// A `200` with a JSON body.
    pub fn ok(body: Value) -> Self {
        Self {
            status: 200,
            body,
            delay_ms: 0,
        }
    }

    /// A status with a JSON body.
    pub fn status(status: u16, body: Value) -> Self {
        Self {
            status,
            body,
            delay_ms: 0,
        }
    }

    /// A memory-service error envelope.
    pub fn memory_error(status: u16, message: &str) -> Self {
        Self {
            status,
            body: json!({ "status": "error", "message": message, "code": status }),
            delay_ms: 0,
        }
    }

    /// A RAG-server error body.
    pub fn rag_error(status: u16, detail: &str) -> Self {
        Self {
            status,
            body: json!({ "detail": detail }),
            delay_ms: 0,
        }
    }

    /// A success envelope wrapping `data`.
    pub fn success(data: Value) -> Self {
        Self::ok(json!({ "status": "success", "data": data }))
    }

    /// Same reply with an artificial response delay (milliseconds).
    pub fn delayed(mut self, delay_ms: u64) -> Self {
        self.delay_ms = delay_ms;
        self
    }
}

/// A running mock upstream.
pub struct Mock {
    /// Base URL of the mock, e.g. `http://127.0.0.1:41234`.
    pub base_url: String,
    /// Every request received so far, in order.
    pub requests: Arc<Mutex<Vec<Recorded>>>,
}

#[derive(Clone)]
struct MockState {
    routes: Arc<HashMap<String, Reply>>,
    requests: Arc<Mutex<Vec<Recorded>>>,
}

impl Mock {
    /// Start a mock that answers `routes` (keyed by `METHOD /path`) and `200 {}`
    /// for anything else.
    pub async fn start(routes: &[(&str, Reply)]) -> Self {
        Self::start_with_default(routes, Reply::ok(json!({}))).await
    }

    /// Start a mock with an explicit fallback reply.
    pub async fn start_with_default(routes: &[(&str, Reply)], fallback: Reply) -> Self {
        let mut table: HashMap<String, Reply> = routes
            .iter()
            .map(|(key, reply)| (key.to_string(), reply.clone()))
            .collect();
        table.entry("DEFAULT".to_string()).or_insert(fallback);

        let requests = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            routes: Arc::new(table),
            requests: Arc::clone(&requests),
        };
        let app = Router::new().fallback(any(handler)).with_state(state);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let address = listener.local_addr().expect("mock address");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{address}"),
            requests,
        }
    }

    /// A copy of every request received so far.
    pub fn recorded(&self) -> Vec<Recorded> {
        self.requests.lock().expect("mock lock").clone()
    }

    /// The only request received so far.
    pub fn only(&self) -> Recorded {
        let requests = self.recorded();
        assert_eq!(requests.len(), 1, "expected exactly one upstream request");
        requests.into_iter().next().expect("one request")
    }

    /// How many requests were received.
    pub fn count(&self) -> usize {
        self.requests.lock().expect("mock lock").len()
    }
}

async fn handler(State(state): State<MockState>, request: Request<Body>) -> Response {
    let (parts, body) = request.into_parts();
    let bytes = axum::body::to_bytes(body, 8 * 1024 * 1024)
        .await
        .unwrap_or_else(|_| Bytes::new());
    let recorded = record(&parts.method, &parts.uri, &parts.headers, &bytes);
    let key = format!("{} {}", recorded.method, recorded.path);
    state.requests.lock().expect("mock lock").push(recorded);

    let reply = state
        .routes
        .get(&key)
        .or_else(|| state.routes.get("DEFAULT"))
        .cloned()
        .unwrap_or_else(|| Reply::ok(json!({})));
    if reply.delay_ms > 0 {
        tokio::time::sleep(std::time::Duration::from_millis(reply.delay_ms)).await;
    }
    let status = StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(reply.body)).into_response()
}

fn record(method: &Method, uri: &Uri, headers: &HeaderMap, bytes: &[u8]) -> Recorded {
    Recorded {
        method: method.to_string(),
        path: uri.path().to_string(),
        query: uri.query().unwrap_or_default().to_string(),
        headers: headers
            .iter()
            .filter_map(|(name, value)| {
                value
                    .to_str()
                    .ok()
                    .map(|value| (name.as_str().to_ascii_lowercase(), value.to_string()))
            })
            .collect(),
        body: serde_json::from_slice(bytes).unwrap_or(Value::Null),
    }
}

/// Decode `a=1&b=x+y` into pairs (percent-decoding, `+` is a space).
fn query_pairs(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| match pair.split_once('=') {
            Some((key, value)) => (decode(key), decode(value)),
            None => (decode(pair), String::new()),
        })
        .collect()
}

/// Percent-decode one query component.
fn decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => out.push(b' '),
            b'%' if index + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(byte) => {
                        out.push(byte);
                        index += 2;
                    }
                    Err(_) => out.push(b'%'),
                }
            }
            byte => out.push(byte),
        }
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
