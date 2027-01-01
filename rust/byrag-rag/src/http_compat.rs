//! Non-ingest, non-job compatibility handlers: auth endpoints, tenant members, corpus clear, consistency,
//! cluster status, static console, CORS layer, shared helpers (owned exclusively by Worker B1).
#![allow(missing_docs)]

use std::sync::Arc;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde_json::Value;
use tower_http::cors::CorsLayer;

use crate::error::{ApiError, ApiResult};
use crate::state::AppState;


/// In-memory per-tenant monotonic corpus version helper used by caches.
#[derive(Clone, Debug)]
pub struct LocalVersions;
impl LocalVersions {
    pub fn get(&self, _tenant: &str) -> u64 { 0 }
    pub fn bump(&self, _tenant: &str) -> u64 { 0 }
}

pub fn public_compat_routes(_state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route("/", get(crate::static_web::serve_index))
        .route("/static/{*path}", get(crate::static_web::serve_static))
        .route("/api/auth/register", post(register_handler))
        .route("/api/auth/token", post(token_handler))
}

pub fn protected_compat_routes(_state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/tenant/users", post(add_tenant_user_handler).get(list_tenant_users_handler))
        .route("/api/consistency", get(consistency_handler))
        .route("/api/corpus", delete(clear_corpus_handler))
        .route("/api/cluster/status", get(cluster_status_handler))
}

pub async fn register_handler(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub async fn token_handler(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub async fn add_tenant_user_handler() -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub async fn list_tenant_users_handler() -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub async fn consistency_handler() -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub async fn clear_corpus_handler() -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub async fn cluster_status_handler() -> Response {
    ApiError::not_implemented("pending worker B1").into_response()
}

pub fn cors_layer(_state: &Arc<AppState>) -> CorsLayer {
    CorsLayer::new()
}

pub fn bootstrap_background(_state: &Arc<AppState>) {}

/// Validate JSON request body with standard error mapping (same as `http::read_json`).
pub async fn parse_json_body(headers: &HeaderMap, body: axum::body::Body, max_bytes: usize) -> ApiResult<Value> {
    let ct = headers.get(axum::http::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or_default();
    if !ct.split(';').next().unwrap_or_default().trim().eq_ignore_ascii_case("application/json") {
        return Err(ApiError::unsupported_media_type("Expected request with `Content-Type: application/json`"));
    }
    let bytes = axum::body::to_bytes(body, max_bytes).await.map_err(|_| ApiError::bad_request("Failed to read the request body"))?;
    serde_json::from_slice(&bytes).map_err(|e| {
        if e.is_syntax() || e.is_eof() { ApiError::bad_request(format!("Failed to parse the request body as JSON: {e}")) }
        else { ApiError::unprocessable(format!("Failed to deserialize the JSON body: {e}")) }
    })
}

/// Resolve the authenticated caller principal from request extensions (works with `http::Caller`).
pub fn principal_from_extensions(ext: &axum::http::Extensions) -> ApiResult<crate::auth::Principal> {
    crate::http::principal_from_extensions(ext)
}

pub fn json_ok(value: Value) -> Response {
    (StatusCode::OK, Json(value)).into_response()
}
