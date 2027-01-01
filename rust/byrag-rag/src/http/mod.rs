//! The Axum surface: authentication, query, ingestion, graph, health and metrics.
//!
//! Every route except the public ones (`/api/health`, `/metrics`, `/api/metrics`,
//! `/api/auth/register`, `/api/auth/token`) requires a user JWT. With
//! `BYRAG_ALLOW_ANON=1` the protected routes accept unauthenticated requests
//! under the `anonymous` tenant instead; this is a development switch.

use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Path, Query, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::auth::{bearer_token, Principal, UserPublic};
use crate::build::{self, BuildRequest, BuildResponse, DocumentInput};
use crate::chunking::parse_chunk_sizes;
use crate::error::{ApiError, ApiResult};
use crate::graph::extract::{extract_graph, GraphBuildResult, MAX_BUILD_TEXT_CHARS};
use crate::graph::{GraphService, Neighborhood, Path as GraphPath, Relation};
use crate::metrics::Counter;
use crate::pipeline::{self, QueryRequest, QueryResponse};
use crate::state::AppState;
use crate::stream;

/// Largest JSON body accepted on the ordinary routes.
const MAX_JSON_BODY_BYTES: usize = 2 * 1024 * 1024;
/// Largest multipart upload accepted by `/api/build`.
const MAX_UPLOAD_BODY_BYTES: usize = 64 * 1024 * 1024;

/// The request extension carrying the authenticated caller.
#[derive(Clone, Debug)]
struct Caller(Principal);

/// Request bodies with the standard JSON limit.
fn json_body_limit() -> DefaultBodyLimit {
    DefaultBodyLimit::max(MAX_JSON_BODY_BYTES)
}

/// The full router.
pub fn router(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route("/api/me", get(me))
        .route("/api/query", post(query))
        .route("/api/query/stream", post(query_stream))
        .route("/api/build", post(build_json))
        .route("/api/build/upload", post(build_upload).layer(DefaultBodyLimit::max(MAX_UPLOAD_BODY_BYTES)))
        .route("/api/corpus/stats", get(corpus_stats))
        .route("/api/questions", get(questions))
        .route("/graph/health", get(graph_health))
        .route("/graph/search", get(graph_search))
        .route("/graph/entity/{name}/relations", get(graph_relations))
        .route("/graph/entity/{name}/neighbors", get(graph_neighbors))
        .route("/graph/path", get(graph_path))
        .route("/graph/stats", get(graph_stats))
        .route("/graph/build", post(graph_build))
        .layer(json_body_limit())
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth));

    Router::new()
        .route("/api/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/api/metrics", get(json_metrics))
        .route("/api/auth/register", post(register))
        .route("/api/auth/token", post(token))
        .merge(protected)
        .layer(middleware::from_fn_with_state(state.clone(), count_requests))
        .with_state(state)
}

/// Keeps the in-flight gauge accurate: the decrement runs on drop, including
/// when a handler panics.
struct ActiveRequest(Arc<crate::metrics::Metrics>);

impl Drop for ActiveRequest {
    fn drop(&mut self) {
        self.0.active_requests.dec();
    }
}

/// Count requests and errors.
async fn count_requests(State(state): State<Arc<AppState>>, request: Request, next: Next) -> Response {
    let metrics = state.metrics.clone();
    metrics.requests_total.inc();
    metrics.active_requests.inc();
    let _active = ActiveRequest(metrics.clone());
    let response = next.run(request).await;
    if response.status().is_client_error() || response.status().is_server_error() {
        metrics.request_errors_total.inc();
    }
    response
}

/// Resolve the caller from the `Authorization` header.
///
/// Only a user JWT is accepted: the memory service key is not a user credential.
/// When `BYRAG_ALLOW_ANON=1` a missing header yields the `anonymous` principal;
/// a *present but invalid* header is always rejected.
async fn require_auth(State(state): State<Arc<AppState>>, mut request: Request, next: Next) -> Response {
    let principal = match request.headers().get(header::AUTHORIZATION).and_then(|value| value.to_str().ok()) {
        Some(header_value) => match bearer_token(header_value) {
            Some(token) => match state.auth.authenticate(token) {
                Ok(principal) => principal,
                Err(error) => return error.into_response(),
            },
            None => return ApiError::unauthorized("Could not validate credentials").into_response(),
        },
        None if state.auth.allows_anonymous() => Principal::anonymous(),
        None => return ApiError::unauthorized("Could not validate credentials").into_response(),
    };
    request.extensions_mut().insert(Caller(principal));
    next.run(request).await
}

/// Validate an optional bounded parameter: `None` yields `default`, a value
/// outside `min..=max` is rejected (422) rather than silently clamped.
fn bounded(value: Option<u32>, default: u32, min: u32, max: u32, name: &str) -> ApiResult<u32> {
    match value {
        None => Ok(default),
        Some(value) if (min..=max).contains(&value) => Ok(value),
        Some(value) => Err(ApiError::unprocessable(format!(
            "{name} must be between {min} and {max} (got {value})"
        ))),
    }
}

fn caller(extensions: &axum::http::Extensions) -> ApiResult<Principal> {
    extensions
        .get::<Caller>()
        .map(|caller| caller.0.clone())
        .ok_or_else(|| ApiError::unauthorized("Could not validate credentials"))
}

// --- authentication ---------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RegisterRequest {
    username: String,
    password: String,
    #[serde(default)]
    tenant_name: Option<String>,
}

async fn register(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<RegisterRequest>,
) -> ApiResult<(StatusCode, Json<UserPublic>)> {
    let user = state
        .auth
        .register(&payload.username, &payload.password, payload.tenant_name.as_deref())?;
    Ok((StatusCode::CREATED, Json(user)))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenRequest {
    username: String,
    password: String,
}

#[derive(Debug, Serialize)]
struct TokenResponse {
    access_token: String,
    token_type: &'static str,
}

async fn token(State(state): State<Arc<AppState>>, Json(payload): Json<TokenRequest>) -> ApiResult<Json<TokenResponse>> {
    let access_token = state.auth.login(&payload.username, &payload.password)?;
    Ok(Json(TokenResponse {
        access_token,
        token_type: "bearer",
    }))
}

async fn me(State(state): State<Arc<AppState>>, request: Request) -> ApiResult<Json<UserPublic>> {
    let principal = caller(request.extensions())?;
    if principal.username == crate::auth::ANONYMOUS_TENANT {
        return Ok(Json(UserPublic {
            id: 0,
            username: principal.username,
            tenant_id: principal.tenant_id,
            is_active: true,
        }));
    }
    Ok(Json(state.auth.user_public(&principal.username)?))
}

// --- health and metrics -----------------------------------------------------

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "ok",
        "message": "API is healthy.",
        "services": {
            "llm": {
                "configured": state.llm.is_configured(),
                "provider": state.llm.provider().as_str(),
                "model": state.llm.model(),
            },
            "embedding": {
                "configured": state.embedding.is_configured(),
                "model": state.embedding.model(),
            },
            "rerank": {
                "configured": state.rerank.is_configured(),
                "model": state.rerank.model(),
            },
            "decision": { "configured": state.decision.is_configured() },
            "qdrant": {
                "configured": state.qdrant.is_configured(),
                "documents_collection": state.qdrant.documents_collection(),
                "questions_collection": state.qdrant.questions_collection(),
            },
            "neo4j": {
                "configured": state.neo4j.is_configured(),
                "http": state.neo4j.is_configured(),
                "bolt": state.config.neo4j.bolt_uri.is_some(),
            },
            "auth": {
                "anonymous_allowed": state.auth.allows_anonymous(),
            },
            "cache": { "enabled": state.cache.is_enabled() },
        },
    }))
}

async fn prometheus_metrics(State(state): State<Arc<AppState>>) -> Response {
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        state.metrics.to_prometheus(),
    )
        .into_response()
}

async fn json_metrics(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.metrics.to_json())
}

// --- query ------------------------------------------------------------------

async fn query(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<QueryResponse>> {
    let principal = caller(request.extensions())?;
    let (parts, body) = request.into_parts();
    let payload = read_json::<QueryRequest>(parts.headers, body).await?;
    let response = pipeline::run_query(&state, &principal.tenant_id, &payload).await?;
    Ok(Json(response))
}

async fn query_stream(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let principal = match caller(request.extensions()) {
        Ok(principal) => principal,
        Err(error) => return error.into_response(),
    };
    let (parts, body) = request.into_parts();
    let payload = match read_json::<QueryRequest>(parts.headers, body).await {
        Ok(payload) => payload,
        Err(error) => return error.into_response(),
    };
    match stream::stream_query(state, principal.tenant_id, payload) {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

/// Buffer and deserialize a JSON body, mapping every rejection to a JSON error
/// with the right status (malformed JSON 400, schema/unknown-field 422,
/// missing content type 415, too large 413).
async fn read_json<T: serde::de::DeserializeOwned>(headers: HeaderMap, body: axum::body::Body) -> ApiResult<T> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if !content_type.split(';').next().unwrap_or_default().trim().eq_ignore_ascii_case("application/json") {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json`",
        ));
    }
    let bytes = axum::body::to_bytes(body, MAX_JSON_BODY_BYTES)
        .await
        .map_err(|error| {
            if is_length_limit(&error) {
                ApiError::payload_too_large(format!("Request body exceeds the {MAX_JSON_BODY_BYTES} byte limit"))
            } else {
                ApiError::bad_request("Failed to read the request body")
            }
        })?;
    serde_json::from_slice(&bytes).map_err(|error| {
        // serde reports both syntax errors and data errors here; a syntax error
        // means the body is not JSON at all, anything else is a schema violation.
        if error.is_syntax() || error.is_eof() {
            ApiError::bad_request(format!("Failed to parse the request body as JSON: {error}"))
        } else {
            ApiError::unprocessable(format!("Failed to deserialize the JSON body: {error}"))
        }
    })
}

fn is_length_limit(error: &axum::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if current.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        source = current.source();
    }
    false
}

// --- ingestion --------------------------------------------------------------

async fn build_json(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<BuildResponse>> {
    let principal = caller(request.extensions())?;
    let (parts, body) = request.into_parts();
    let payload = read_json::<BuildRequest>(parts.headers, body).await?;
    let outcome = build::build(&state, &principal.tenant_id, &payload).await?;
    Ok(Json(BuildResponse {
        status: build_status(&outcome.errors),
        detail: outcome.detail(),
    }))
}

fn build_status(errors: &[String]) -> String {
    if errors.is_empty() {
        "success".to_string()
    } else {
        "partial_success".to_string()
    }
}

/// Multipart upload: `files` (one or more text parts) plus `chunk_sizes` and
/// `generate_questions` text fields.
async fn build_upload(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<BuildResponse>> {
    let principal = caller(request.extensions())?;
    let (parts, body) = request.into_parts();
    let content_type = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    let media_type = content_type.split(';').next().unwrap_or_default().trim();
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return Err(ApiError::unsupported_media_type("Expected a multipart/form-data request"));
    }
    let mut multipart = Multipart::from_request(axum::http::Request::from_parts(parts, body), &state)
        .await
        .map_err(|rejection| match rejection.status() {
            StatusCode::PAYLOAD_TOO_LARGE => ApiError::payload_too_large("Upload exceeds the size limit"),
            StatusCode::UNSUPPORTED_MEDIA_TYPE => {
                ApiError::unsupported_media_type("Expected a multipart/form-data request")
            }
            _ => ApiError::bad_request("Failed to read the multipart body"),
        })?;

    let mut documents = Vec::new();
    let mut chunk_sizes = "1000".to_string();
    let mut generate_questions = false;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| map_multipart_error(&error))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "files" | "file" | "documents" => {
                let file_name = field
                    .file_name()
                    .map(str::to_string)
                    .ok_or_else(|| ApiError::unprocessable("Each uploaded file needs a filename"))?;
                let bytes = field.bytes().await.map_err(|error| map_multipart_error(&error))?;
                if bytes.len() > state.config.build.max_upload_bytes {
                    return Err(ApiError::payload_too_large(format!(
                        "File {file_name} exceeds the {} byte limit",
                        state.config.build.max_upload_bytes
                    )));
                }
                let text = String::from_utf8(bytes.to_vec())
                    .map_err(|_| ApiError::unprocessable(format!("File {file_name} is not valid UTF-8 text")))?;
                documents.push(DocumentInput { name: file_name, text });
            }
            "chunk_sizes" => {
                chunk_sizes = field.text().await.map_err(|error| map_multipart_error(&error))?;
            }
            "generate_questions" => {
                let value = field.text().await.map_err(|error| map_multipart_error(&error))?;
                generate_questions = matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
            }
            _ => {
                // Unknown parts are ignored, but their bytes are drained.
                let _ = field.bytes().await;
            }
        }
    }
    if documents.is_empty() {
        return Err(ApiError::unprocessable("At least one file is required."));
    }
    // Validate the sizes here so the message is specific to the upload route.
    parse_chunk_sizes(&chunk_sizes)?;
    let payload = BuildRequest {
        documents,
        chunk_sizes,
        generate_questions,
    };
    let outcome = build::build(&state, &principal.tenant_id, &payload).await?;
    Ok(Json(BuildResponse {
        status: build_status(&outcome.errors),
        detail: outcome.detail(),
    }))
}

fn map_multipart_error(error: &axum::extract::multipart::MultipartError) -> ApiError {
    match error.status() {
        StatusCode::PAYLOAD_TOO_LARGE => ApiError::payload_too_large("Upload exceeds the size limit"),
        _ => ApiError::bad_request(format!("Invalid multipart body: {}", error.body_text())),
    }
}

async fn corpus_stats(State(state): State<Arc<AppState>>, request: Request) -> ApiResult<Json<crate::corpus::CorpusStats>> {
    let principal = caller(request.extensions())?;
    let tenant_id = principal.tenant_id.clone();
    let corpus = state.corpus.get(&tenant_id, false)?;
    let stats = match corpus {
        Some(corpus) => crate::util::blocking(move || corpus.stats(&tenant_id)).await?,
        None => crate::corpus::CorpusStats {
            tenant_id: principal.tenant_id.clone(),
            ..Default::default()
        },
    };
    Ok(Json(stats))
}

#[derive(Debug, Deserialize)]
struct QuestionsQuery {
    #[serde(default)]
    limit: Option<u32>,
}

async fn questions(
    State(state): State<Arc<AppState>>,
    Query(query): Query<QuestionsQuery>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    let limit = query.limit.unwrap_or(20).clamp(1, 200) as usize;
    let corpus = state.corpus.get(&principal.tenant_id, false)?;
    let (questions, total) = match corpus {
        Some(corpus) => {
            crate::util::blocking(move || Ok((corpus.list_questions(limit)?, corpus.question_count()?))).await?
        }
        None => (Vec::new(), 0),
    };
    Ok(Json(json!({ "questions": questions, "total": total })))
}

// --- knowledge graph --------------------------------------------------------

async fn graph_health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let reachable = state.neo4j.is_reachable().await;
    Json(json!({
        "neo4j_available": reachable,
        "configured": state.neo4j.is_configured(),
    }))
}

#[derive(Debug, Deserialize)]
struct SearchQuery {
    #[serde(alias = "keyword")]
    q: String,
    #[serde(default)]
    limit: Option<u32>,
}

async fn graph_search(
    State(state): State<Arc<AppState>>,
    Query(query): Query<SearchQuery>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    let limit = bounded(query.limit, 20, 1, 200, "limit")? as usize;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let entities = service.search(&principal.tenant_id, &query.q, limit).await?;
    Ok(Json(json!({ "entities": entities })))
}

async fn graph_relations(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let relations: Vec<Relation> = service.relations(&principal.tenant_id, &name).await?;
    Ok(Json(json!({ "relations": relations })))
}

#[derive(Debug, Deserialize)]
struct NeighborsQuery {
    #[serde(default)]
    depth: Option<u32>,
}

async fn graph_neighbors(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    Query(query): Query<NeighborsQuery>,
    request: Request,
) -> ApiResult<Json<Neighborhood>> {
    let principal = caller(request.extensions())?;
    let depth = bounded(query.depth, 1, 1, 4, "depth")?;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    Ok(Json(service.neighbors(&principal.tenant_id, &name, depth).await?))
}

#[derive(Debug, Deserialize)]
struct PathQuery {
    from: String,
    to: String,
    #[serde(default)]
    max_depth: Option<u32>,
}

async fn graph_path(
    State(state): State<Arc<AppState>>,
    Query(query): Query<PathQuery>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    let depth = bounded(query.max_depth, 4, 1, 6, "max_depth")?;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    match service.path(&principal.tenant_id, &query.from, &query.to, depth).await? {
        Some(path) => {
            let path: GraphPath = path;
            Ok(Json(json!({
                "found": true,
                "path": {
                    "nodes": path.nodes.iter().map(|node| json!({ "name": node.name, "type": node.entity_type })).collect::<Vec<_>>(),
                    "relations": path.relations,
                }
            })))
        }
        None => Ok(Json(json!({ "found": false, "path": null }))),
    }
}

async fn graph_stats(State(state): State<Arc<AppState>>, request: Request) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    if !state.neo4j.is_reachable().await {
        return Ok(Json(json!({
            "total_entities": 0,
            "total_relations": 0,
            "entity_types": {},
            "neo4j_available": false,
        })));
    }
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let stats = service.stats(&principal.tenant_id).await?;
    let mut value = serde_json::to_value(stats).unwrap_or(Value::Null);
    if let Some(object) = value.as_object_mut() {
        object.insert("neo4j_available".to_string(), Value::Bool(true));
    }
    Ok(Json(value))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GraphBuildRequest {
    text: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    chunk_size: Option<u32>,
}

async fn graph_build(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<GraphBuildResult>> {
    let principal = caller(request.extensions())?;
    let (parts, body) = request.into_parts();
    let payload = read_json::<GraphBuildRequest>(parts.headers, body).await?;

    let text = payload.text.trim();
    if text.is_empty() {
        return Err(ApiError::unprocessable("text must not be blank"));
    }
    if crate::util::char_len(text) > MAX_BUILD_TEXT_CHARS {
        return Err(ApiError::unprocessable(format!(
            "text must be at most {MAX_BUILD_TEXT_CHARS} characters"
        )));
    }
    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable("Graph is not configured (set NEO4J_HTTP_URL)"));
    }
    state
        .rate_limiter
        .check(crate::rate_limit::LimitClass::Build, &principal.tenant_id)?;

    let chunk_size = bounded(
        payload.chunk_size,
        state.config.graph.build_chunk_size.min(50_000) as u32,
        100,
        50_000,
        "chunk_size",
    )? as usize;
    let source = format!(
        "{}:{}",
        principal.tenant_id,
        payload.source.as_deref().map(str::trim).filter(|s| !s.is_empty()).unwrap_or("unknown")
    );
    let (extraction, chunks_processed, errors) = extract_graph(
        &state.llm,
        text,
        chunk_size,
        state.config.graph.build_max_chunks,
        state.config.graph.build_concurrency,
    )
    .await?;

    let service = GraphService::new(&state.neo4j, &state.config.graph);
    service
        .upsert(
            &principal.tenant_id,
            &extraction.entities,
            &extraction.relations,
            &source,
        )
        .await?;

    let status = if errors.is_empty() { "success" } else { "partial_success" };
    Ok(Json(GraphBuildResult {
        status: status.to_string(),
        total_entities: extraction.entities.len(),
        total_relations: extraction.relations.len(),
        chunks_processed,
        errors,
    }))
}
