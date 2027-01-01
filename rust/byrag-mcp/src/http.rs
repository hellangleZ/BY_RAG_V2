//! The streamable-HTTP transport: `POST /mcp` speaking the same JSON-RPC.
//!
//! The handler is [`crate::server::Server::handle`], the same one the stdio
//! transport uses. A request is answered with a single JSON document
//! (`application/json`), whether or not the client also accepts
//! `text/event-stream`; a notification is answered with `202` and no body.
//!
//! The port carries no authentication of its own: every credential is the
//! adapter's own (the memory service key, the RAG JWT) and never comes from the
//! caller. Bind it to loopback (the default) or put it behind your own gate.

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::jsonrpc::PARSE_ERROR;
use crate::schema::TOOLS;
use crate::server::{SharedServer, PROTOCOL_VERSION, SERVER_NAME, SERVER_VERSION};

/// Largest accepted request body.
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// The router of the HTTP transport.
pub fn router(server: SharedServer) -> Router {
    Router::new()
        .route("/mcp", post(handle).get(method_not_allowed))
        .route("/mcp/health", get(health))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(server)
}

/// `POST /mcp`
async fn handle(State(server): State<SharedServer>, body: Bytes) -> Response {
    let message = match serde_json::from_slice::<Value>(&body) {
        Ok(message) => message,
        Err(error) => {
            return Json(crate::jsonrpc::error(
                &Value::Null,
                PARSE_ERROR,
                format!("Parse error: {error}"),
            ))
            .into_response()
        }
    };
    match server.handle(message).await {
        Some(response) => Json(response).into_response(),
        None => StatusCode::ACCEPTED.into_response(),
    }
}

/// `GET /mcp`: there is no server-initiated stream, only `POST`.
async fn method_not_allowed() -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        [(header::ALLOW, "POST")],
        Json(json!({
            "error": "method not allowed",
            "message": "POST a JSON-RPC message to /mcp; GET /mcp/health reports liveness"
        })),
    )
        .into_response()
}

/// `GET /mcp/health`
async fn health() -> Json<Value> {
    Json(json!({
        "status": "ok",
        "server": SERVER_NAME,
        "version": SERVER_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "tools": TOOLS.len()
    }))
}
