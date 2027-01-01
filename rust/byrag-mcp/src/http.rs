//! The streamable-HTTP transport: `POST /mcp` speaking the same JSON-RPC.
//!
//! The handler is [`crate::server::Server::handle`], the same one the stdio
//! transport uses. A request is answered with a single JSON document
//! (`application/json`), whether or not the client also accepts
//! `text/event-stream`; a notification is answered with `202` and no body.
//!
//! When callers send `X-Byrag-Tenant-Key` / `X-Tenant-Id` (checked against
//! `BYRAG_MCP_TENANT_SERVICE_KEYS` or `BYRAG_MCP_RAG_PROJECTION_KEY`) or
//! `Authorization: Bearer <jwt>` (checked against `byrag-rag` `/api/me`), the
//! verified tenant/user identity governs every tool call. Requests without
//! identity headers use the env-configured scope with `actor_role` override
//! disabled by default (`BYRAG_MCP_ALLOW_ACTOR_OVERRIDE`).

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};

use crate::caller::resolve_http_caller;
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
async fn handle(State(server): State<SharedServer>, headers: HeaderMap, body: Bytes) -> Response {
    // Verify per-request tenant keys / bearer tokens BEFORE any tool runs.
    let caller = match resolve_http_caller(
        server.config(),
        server.upstream(),
        server.jwt_cache(),
        &headers,
    )
    .await
    {
        Ok(caller) => caller,
        Err(failure) => {
            let status = StatusCode::from_u16(failure.status).unwrap_or(StatusCode::UNAUTHORIZED);
            return (
                status,
                Json(json!({
                    "status": "error",
                    "error": failure.message,
                    "code": failure.status,
                })),
            )
                .into_response();
        }
    };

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
    match server.handle_with_caller(message, &caller).await {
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
