//! HTTP surface (Axum): routing, auth, JSON envelopes, metrics.
//!
//! Every response uses the shared envelope:
//!
//! * success: `{"status":"success","data":…}`
//! * error:   `{"status":"error","message":"…","code":<http status>}`
//!
//! Check order for `/v1/memory/*` (fail closed, auth before any body handling):
//!
//! 1. service key configured?                      no  -> `503`
//! 2. `x-agent-memory-service-key` present & equal? no  -> `401`
//! 3. body is JSON with non-empty `tenant_id` / `workspace_id`? no -> `400`
//! 4. tenant allow-listed?                         no  -> `403`
//! 5. body matches the endpoint's request type?    no  -> `422`
//!
//! Bodies are read as raw bytes and parsed by hand so that every failure —
//! including malformed JSON and wrong field types — comes back in the error
//! envelope instead of Axum's plain-text rejection.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use byrag_types::{
    ApiError, DeleteByPathRequest, DeleteRequest, GetRequest, ReadRequest, RebuildRequest,
    RetrieveRequest, SearchRequest, StatsRequest, StatusRequest, SuccessEnvelope, WriteRequest,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::auth::{authorize_key, authorize_tenant, SERVICE_KEY_HEADER};
use crate::service::MemoryService;

/// Maximum accepted request body size.
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Build the router for a service instance.
pub fn router(service: Arc<MemoryService>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/memory/write", post(write))
        .route("/v1/memory/search", post(search))
        .route("/v1/memory/list", post(list))
        .route("/v1/memory/read", post(read))
        .route("/v1/memory/retrieve", post(retrieve))
        .route("/v1/memory/get", post(get_memory))
        .route("/v1/memory/delete_by_path", post(delete_by_path))
        .route("/v1/memory/delete", post(delete))
        .route("/v1/memory/stats", post(stats))
        .route("/v1/memory/index/rebuild", post(rebuild))
        .route("/v1/memory/status", get(status))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(service)
}

/// `GET /health`: public liveness plus the AMF capability view (derived from the
/// environment; never a secret).
async fn health(State(service): State<Arc<MemoryService>>) -> Json<Value> {
    let capabilities = crate::service::Capabilities::from_env();
    let vector = service.config().vector.is_enabled();
    Json(serde_json::json!({
        "status": "healthy",
        "message": "Memory service is running",
        "mode": "byrag",
        "profile": "byrag",
        "backend": "byrag_memory",
        "degraded": false,
        "checks": {
            "store": true,
            "retrieve": true,
            "fts": true,
            "vector": vector,
            "rerank": capabilities.rerank,
            "decision": capabilities.decision,
            "llm": capabilities.llm,
        },
    }))
}

async fn metrics(State(service): State<Arc<MemoryService>>) -> Response {
    (
        StatusCode::OK,
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        service.metrics_text(),
    )
        .into_response()
}

async fn write(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: WriteRequest| async move { encode(service.write(request).await?) },
    )
    .await
}

async fn list(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(&service, &headers, body, |service, request| async move {
        service.list(request).await
    })
    .await
}

async fn search(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: SearchRequest| async move { encode(service.search(request).await?) },
    )
    .await
}

async fn read(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: ReadRequest| async move { encode(service.read(request).await?) },
    )
    .await
}

async fn retrieve(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: RetrieveRequest| async move { encode(service.retrieve(request).await?) },
    )
    .await
}

async fn get_memory(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: GetRequest| async move { encode(service.get(request).await?) },
    )
    .await
}

async fn delete_by_path(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: DeleteByPathRequest| async move {
            encode(service.delete_by_path(request).await?)
        },
    )
    .await
}

async fn delete(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: DeleteRequest| async move { encode(service.delete(request).await?) },
    )
    .await
}

async fn stats(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: StatsRequest| async move { encode(service.stats(request).await?) },
    )
    .await
}

async fn rebuild(
    State(service): State<Arc<MemoryService>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    run(
        &service,
        &headers,
        body,
        |service, request: RebuildRequest| async move { encode(service.rebuild(request).await?) },
    )
    .await
}

/// `GET /v1/memory/status`: service key required, no scope, no body.
async fn status(State(service): State<Arc<MemoryService>>, headers: HeaderMap) -> Response {
    service.metrics().inc_requests();
    let supplied = headers
        .get(SERVICE_KEY_HEADER)
        .and_then(|value| value.to_str().ok());
    if let Some(error) = authorize_key(service.config(), supplied).into_error() {
        return error_response(&service, &error);
    }
    match encode(service.status(StatusRequest::default())) {
        Ok(data) => success_response(data),
        Err(error) => error_response(&service, &error),
    }
}

/// Shared request pipeline: metrics, auth, scope pre-check, typed parse, handler.
async fn run<R, F, Fut>(
    service: &Arc<MemoryService>,
    headers: &HeaderMap,
    body: Bytes,
    handler: F,
) -> Response
where
    R: DeserializeOwned,
    F: FnOnce(Arc<MemoryService>, R) -> Fut,
    Fut: std::future::Future<Output = Result<Value, ApiError>>,
{
    service.metrics().inc_requests();

    let supplied = headers
        .get(SERVICE_KEY_HEADER)
        .and_then(|value| value.to_str().ok());
    if let Some(error) = authorize_key(service.config(), supplied).into_error() {
        return error_response(service, &error);
    }

    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(_) => return error_response(service, &ApiError::bad_request("Invalid JSON body")),
    };
    let tenant_id = match scope_string(&value, "tenant_id") {
        Ok(tenant_id) => tenant_id,
        Err(error) => return error_response(service, &error),
    };
    if let Err(error) = scope_string(&value, "workspace_id") {
        return error_response(service, &error);
    }
    if let Err(error) = authorize_tenant(service.config(), &tenant_id) {
        return error_response(service, &error);
    }

    let request: R = match serde_json::from_value(value) {
        Ok(request) => request,
        Err(error) => {
            return error_response(
                service,
                &ApiError::unprocessable(format!("Invalid request body: {error}")),
            )
        }
    };

    match handler(service.clone(), request).await {
        Ok(data) => success_response(data),
        Err(error) => error_response(service, &error),
    }
}

/// Non-empty string field of the body (`400` when missing, blank or not a string).
fn scope_string(value: &Value, field: &str) -> Result<String, ApiError> {
    value
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .ok_or_else(|| ApiError::bad_request(format!("Missing {field}")))
}

/// Serialize a response payload into the envelope's `data`.
fn encode<T: serde::Serialize>(value: T) -> Result<Value, ApiError> {
    serde_json::to_value(value).map_err(|error| {
        tracing::error!(error = %error, "failed to encode response");
        ApiError::internal("Internal server error")
    })
}

fn success_response(data: Value) -> Response {
    (StatusCode::OK, Json(SuccessEnvelope::new(data))).into_response()
}

fn error_response(service: &Arc<MemoryService>, error: &ApiError) -> Response {
    service.metrics().inc_error(error.code);
    let status = StatusCode::from_u16(error.code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(error.to_envelope())).into_response()
}
