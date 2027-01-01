//! Shared helpers for the integration tests: both transports and a client.

#![allow(dead_code)]

use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use byrag_mcp::config::Config;
use byrag_mcp::server::Server;
use byrag_mcp::{http, SharedServer};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

pub mod mock;

#[allow(unused_imports)]
pub use mock::{Mock, Recorded, Reply};

/// The memory service key used throughout; a test placeholder, not a secret.
pub const MEMORY_KEY: &str = "test-memory-key";
/// The RAG JWT used throughout; an unsigned test placeholder, not a secret.
pub const RAG_JWT: &str = "test-rag-jwt";
/// The tenant the tests default to.
pub const TENANT: &str = "tenant-a";
/// The workspace the tests default to.
pub const WORKSPACE: &str = "workspace-a";
/// The actor the tests default to.
pub const ACTOR: &str = "alice";

/// The `memory_write` + `memory_search` roundtrip reply set, shared by the
/// transport-parity and smoke tests.
pub fn roundtrip_replies() -> Vec<(&'static str, Reply)> {
    vec![
        (
            "POST /v1/memory/write",
            Reply::success(json!({
                "entry_id": "e1",
                "path": "memory/2026-01-01.md",
                "line_start": 1,
                "created_at": "2026-01-01T00:00:00+00:00"
            })),
        ),
        (
            "POST /v1/memory/search",
            Reply::success(json!({
                "hits": [{
                    "score": 1.0,
                    "snippet": "hello",
                    "path": "memory/2026-01-01.md",
                    "line": 1
                }]
            })),
        ),
    ]
}

/// A configuration pointing at `memory` and `rag`.
pub fn config(memory: &Mock, rag: &Mock) -> Config {
    Config {
        memory_url: memory.base_url.clone(),
        memory_key: Some(MEMORY_KEY.to_string()),
        rag_url: rag.base_url.clone(),
        rag_jwt: Some(RAG_JWT.to_string()),
        tenant_id: TENANT.to_string(),
        workspace_id: WORKSPACE.to_string(),
        actor_user_id: Some(ACTOR.to_string()),
        actor_role: "user".to_string(),
        context_url: None,
        bind: "127.0.0.1:0".to_string(),
        ..Config::default()
    }
}

/// A server for `config`.
pub fn server(config: Config) -> SharedServer {
    Arc::new(Server::new(config))
}

/// What the stdio transport answered to one line.
pub async fn stdio(server: &SharedServer, line: &str) -> Value {
    let response = server.handle_line(line).await.expect("a response line");
    assert!(!response.contains('\n'), "one response is one line");
    serde_json::from_str(&response).expect("a JSON response")
}

/// What the stdio transport answered to one request object.
pub async fn stdio_request(server: &SharedServer, request: Value) -> Value {
    stdio(server, &request.to_string()).await
}

/// The raw body the HTTP transport answered with.
pub async fn http_raw(
    server: &SharedServer,
    request: Request<Body>,
) -> (StatusCode, String, String) {
    let response = http::router(Arc::clone(server))
        .oneshot(request)
        .await
        .expect("router response");
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    (
        status,
        content_type,
        String::from_utf8_lossy(&bytes).into_owned(),
    )
}

/// A `POST /mcp` request builder.
pub fn post(body: Value) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/mcp")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::ACCEPT, "application/json, text/event-stream")
        .body(Body::from(body.to_string()))
        .expect("request")
}

/// What the HTTP transport answered to one request object.
pub async fn http_request(server: &SharedServer, request: Value) -> Value {
    let (status, content_type, body) = http_raw(server, post(request)).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert!(
        content_type.starts_with("application/json"),
        "content-type: {content_type}"
    );
    serde_json::from_str(&body).expect("a JSON response")
}

/// A JSON-RPC request.
pub fn rpc(id: u32, method: &str, params: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })
}

/// A `tools/call` request.
pub fn call(id: u32, name: &str, arguments: Value) -> Value {
    rpc(
        id,
        "tools/call",
        json!({ "name": name, "arguments": arguments }),
    )
}

/// The text of the single content block of a tool result.
pub fn text_of(response: &Value) -> &str {
    let blocks = response["result"]["content"]
        .as_array()
        .expect("content blocks");
    assert_eq!(blocks.len(), 1, "one content block");
    assert_eq!(blocks[0]["type"], json!("text"));
    blocks[0]["text"].as_str().expect("text")
}

/// `true` when the tool result is an error.
pub fn is_error(response: &Value) -> bool {
    response["result"]["isError"].as_bool().expect("isError")
}

/// A live HTTP MCP server bound to `127.0.0.1:0` (so real HTTP status codes and
/// headers can be asserted with `reqwest`).
pub struct LiveHttp {
    /// Base URL, e.g. `http://127.0.0.1:51234`.
    pub base_url: String,
    handle: tokio::task::JoinHandle<()>,
}

impl LiveHttp {
    /// Spawn the HTTP transport for `server` and serve until dropped.
    pub async fn start(server: SharedServer) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind live http");
        let addr = listener.local_addr().expect("addr");
        let app = http::router(server);
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{addr}"),
            handle,
        }
    }
}

impl Drop for LiveHttp {
    fn drop(&mut self) {
        self.handle.abort();
    }
}
