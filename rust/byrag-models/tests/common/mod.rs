//! Shared mock HTTP server for the integration tests.
//!
//! Every test binds an axum server to `127.0.0.1:0`, so no real network,
//! credentials or fixed ports are involved. The responder closure receives
//! each recorded request and the zero-based call index, and returns the
//! response to send. Keep assertions out of responders: a panic inside the
//! handler only shows up as a connection reset on the client side, so assert
//! on [`MockServer::requests`] from the test body instead.

#![allow(dead_code)]

use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::HeaderMap;
use axum::response::Response;
use axum::Router;
use serde_json::Value;
use tokio::net::TcpListener;

/// One request received by the mock server.
#[derive(Debug, Clone)]
pub struct Recorded {
    /// Upper-case HTTP method.
    pub method: String,
    /// Request path, without the query string.
    pub path: String,
    /// Raw query string (empty when absent).
    pub query: String,
    /// Request headers, names lower-cased.
    pub headers: Vec<(String, String)>,
    /// Body parsed as JSON, or `Value::Null` when it is not JSON.
    pub body: Value,
    /// Raw body text.
    pub raw_body: String,
}

impl Recorded {
    /// First value of a header, matched case-insensitively.
    pub fn header(&self, name: &str) -> Option<&str> {
        let wanted = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(key, _)| *key == wanted)
            .map(|(_, value)| value.as_str())
    }
}

type Responder = Arc<dyn Fn(&Recorded, usize) -> Response + Send + Sync>;

#[derive(Clone)]
struct MockState {
    requests: Arc<Mutex<Vec<Recorded>>>,
    responder: Responder,
}

/// A running mock server and the requests it has received.
pub struct MockServer {
    /// Base URL of the server, e.g. `http://127.0.0.1:53124`.
    pub base_url: String,
    requests: Arc<Mutex<Vec<Recorded>>>,
}

impl MockServer {
    /// Start a server on an ephemeral loopback port.
    pub async fn start<F>(responder: F) -> Self
    where
        F: Fn(&Recorded, usize) -> Response + Send + Sync + 'static,
    {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            requests: Arc::clone(&requests),
            responder: Arc::new(responder),
        };
        let app = Router::new().fallback(handler).with_state(state);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock server");
        let addr = listener.local_addr().expect("read local address");
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{addr}"),
            requests,
        }
    }

    /// Start a server that answers every request with the same JSON body.
    pub async fn json(status: u16, body: Value) -> Self {
        Self::start(move |_, _| json(status, body.clone())).await
    }

    /// Every request received so far, in arrival order.
    pub fn requests(&self) -> Vec<Recorded> {
        self.requests.lock().expect("requests lock").clone()
    }

    /// Number of requests received so far.
    pub fn count(&self) -> usize {
        self.requests.lock().expect("requests lock").len()
    }

    /// The most recent request.
    pub fn last(&self) -> Recorded {
        self.requests()
            .pop()
            .expect("at least one request was recorded")
    }

    /// The only request; panics unless exactly one was received.
    pub fn only(&self) -> Recorded {
        let all = self.requests();
        assert_eq!(all.len(), 1, "expected exactly one request");
        all.into_iter().next().expect("one request")
    }

    /// Host and port of the server, for bolt-style probes.
    pub fn host_port(&self) -> (String, u16) {
        let rest = self
            .base_url
            .strip_prefix("http://")
            .expect("http base url");
        let (host, port) = rest.rsplit_once(':').expect("host:port");
        (host.to_string(), port.parse().expect("numeric port"))
    }
}

async fn handler(State(state): State<MockState>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, 8 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let recorded = Recorded {
        method: parts.method.as_str().to_string(),
        path: parts.uri.path().to_string(),
        query: parts.uri.query().unwrap_or_default().to_string(),
        headers: header_pairs(&parts.headers),
        body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        raw_body: String::from_utf8_lossy(&bytes).into_owned(),
    };
    let index = {
        let mut guard = state.requests.lock().expect("requests lock");
        guard.push(recorded.clone());
        guard.len() - 1
    };
    (state.responder)(&recorded, index)
}

fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(name, value)| {
            (
                name.as_str().to_ascii_lowercase(),
                value.to_str().unwrap_or_default().to_string(),
            )
        })
        .collect()
}

/// JSON response with the given status.
pub fn json(status: u16, body: Value) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .expect("build json response")
}

/// Plain-text response with the given status.
pub fn text(status: u16, body: &str) -> Response {
    Response::builder()
        .status(status)
        .header("content-type", "text/plain")
        .body(Body::from(body.to_string()))
        .expect("build text response")
}

/// Server-sent-events response.
pub fn sse(body: String) -> Response {
    Response::builder()
        .status(200)
        .header("content-type", "text/event-stream")
        .body(Body::from(body))
        .expect("build sse response")
}

/// JSON response whose body is only sent after `delay`.
pub fn json_delayed(status: u16, body: Value, delay: std::time::Duration) -> Response {
    let payload = body.to_string();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, std::io::Error>>(1);
    tokio::spawn(async move {
        tokio::time::sleep(delay).await;
        let _ = tx.send(Ok(payload)).await;
    });
    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::from_stream(stream))
        .expect("build delayed json response")
}

/// A base URL on a loopback port that nothing is listening on.
pub async fn closed_port_url() -> String {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind temporary listener");
    let addr = listener.local_addr().expect("read local address");
    drop(listener);
    format!("http://{addr}")
}
