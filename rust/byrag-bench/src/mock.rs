//! Local mock of the embedding and Qdrant endpoints used by the dedupe
//! scenario. Binds `127.0.0.1:0`; no credential, no network.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{Method, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

/// Embedding dimension of the mock.
pub const DIM: usize = 8;
/// Collection the mock answers for.
pub const COLLECTION: &str = "byrag_amf_memory";

/// Shared counters of the mock.
#[derive(Default)]
pub struct MockState {
    /// Number of texts embedded so far (one request per text here).
    pub embedded_texts: AtomicUsize,
    /// Number of Qdrant search requests so far.
    pub queries: AtomicUsize,
}

/// A running mock server.
pub struct MockServer {
    /// Base URL (`http://127.0.0.1:<port>`).
    pub base_url: String,
    /// Counters.
    pub state: Arc<MockState>,
    handle: JoinHandle<()>,
}

impl MockServer {
    /// Start the mock; every embedding request takes `embed_delay`.
    pub async fn start(embed_delay: Duration) -> Self {
        let state = Arc::new(MockState::default());
        let app = Router::new()
            .fallback(any(dispatch))
            .with_state((Arc::clone(&state), embed_delay));
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock server");
        let address = listener.local_addr().expect("mock address");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{address}"),
            state,
            handle,
        }
    }

    /// Texts embedded so far.
    pub fn embedded_texts(&self) -> usize {
        self.state.embedded_texts.load(Ordering::SeqCst)
    }

    /// Qdrant search requests so far.
    pub fn queries(&self) -> usize {
        self.state.queries.load(Ordering::SeqCst)
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn dispatch(
    State((state, delay)): State<(Arc<MockState>, Duration)>,
    method: Method,
    uri: Uri,
    body: Bytes,
) -> impl IntoResponse {
    let path = uri.path().to_string();
    let method = method.as_str().to_ascii_uppercase();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);

    if path == "/v1/embeddings" {
        let inputs = parsed["input"].as_array().cloned().unwrap_or_default();
        state
            .embedded_texts
            .fetch_add(inputs.len(), Ordering::SeqCst);
        tokio::time::sleep(delay).await;
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let seed = text
                    .as_str()
                    .unwrap_or_default()
                    .chars()
                    .fold(0_u32, |acc, c| acc.wrapping_mul(31).wrapping_add(c as u32));
                let vector: Vec<f64> = (0..DIM)
                    .map(|j| ((seed.wrapping_add(j as u32) % 251) as f64) / 251.0)
                    .collect();
                json!({"index": index, "embedding": vector})
            })
            .collect();
        return (StatusCode::OK, Json(json!({"data": data}))).into_response();
    }

    let collection = format!("/collections/{COLLECTION}");
    let points = format!("{collection}/points");
    let query = format!("{collection}/points/query");
    match (method.as_str(), path.as_str()) {
        ("GET", p) if p == collection => (
            StatusCode::OK,
            Json(json!({"result": {"config": {"params": {"vectors": {"size": DIM}}}}})),
        )
            .into_response(),
        ("PUT", p) if p == collection || p == points => (
            StatusCode::OK,
            Json(json!({"result": {"status": "completed"}})),
        )
            .into_response(),
        ("POST", p) if p == query => {
            state.queries.fetch_add(1, Ordering::SeqCst);
            (StatusCode::OK, Json(json!({"result": {"points": []}}))).into_response()
        }
        _ => (StatusCode::NOT_FOUND, Json(json!({"unexpected": path}))).into_response(),
    }
}
