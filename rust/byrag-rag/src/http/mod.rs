//! The Axum surface: authentication, query, ingestion, graph, health and metrics.
//!
//! Every route except the public ones (`/api/health`, `/metrics`, `/api/metrics`,
//! `/api/auth/register`, `/api/auth/token`) requires a user JWT. With
//! `BYRAG_ALLOW_ANON=1` the protected routes accept unauthenticated requests
//! under the `anonymous` tenant instead; this is a development switch.

mod documents;
use std::sync::Arc;

use axum::extract::{Query, Request, State};
use axum::http::{header, HeaderMap};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::auth::{Principal, UserPublic};
use crate::error::{ApiError, ApiResult};
use crate::metrics::Counter;
use crate::pipeline::{self, QueryRequest, QueryResponse, RetrieveRequest, RetrieveResponse};
use crate::state::AppState;
use crate::stream;

/// Largest JSON body accepted on the ordinary routes.
pub(crate) const MAX_JSON_BODY_BYTES: usize = 2 * 1024 * 1024;
/// The request extension carrying the authenticated caller.
#[derive(Clone, Debug)]
struct Caller(Principal);

/// Resolve the caller principal from request extensions.
pub fn principal_from_extensions(extensions: &axum::http::Extensions) -> ApiResult<Principal> {
    caller(extensions)
}

/// Build the full Axum router (auth middleware applied to protected routes).
pub fn router(state: Arc<AppState>) -> Router {
    let protected = Router::new()
        .route("/api/me", get(me))
        .route("/api/me/", get(me))
        .route("/api/query", post(query))
        .route("/api/query/stream", post(query_stream))
        .route("/api/retrieve", post(retrieve))
        .route("/api/passage", post(passage))
        .route("/api/corpus/versions", get(versions))
        .route("/api/documents", get(documents::catalog))
        .route("/api/documents/stage", post(documents::stage))
        .route("/api/documents/publish", post(documents::publish))
        .route("/api/documents/readers", post(documents::readers))
        .route("/api/documents/acl", post(documents::acl))
        .route("/api/documents/groups", post(documents::groups))
        .route("/api/build", post(crate::ingest_pipeline::build_endpoint))
        .route(
            "/api/build/upload",
            post(crate::ingest_pipeline::build_endpoint),
        )
        .route("/api/build-url", post(crate::url_fetch::build_url_endpoint))
        .route("/api/jobs/build", post(crate::jobs::submit_build_endpoint))
        .route(
            "/api/jobs/graph-build",
            post(crate::jobs::submit_graph_build_endpoint),
        )
        .route("/api/jobs", get(crate::jobs::list_jobs_endpoint))
        .route("/api/jobs/{job_id}", get(crate::jobs::get_job_endpoint))
        .route("/api/corpus/stats", get(corpus_stats))
        .route("/api/questions", get(questions))
        .merge(crate::http_projection::protected_sync_routes())
        .merge(crate::http_binding::protected_binding_routes())
        .merge(crate::http_graph_extra::graph_routes(&state))
        .merge(crate::http_compat::protected_compat_routes(&state))
        .route_layer(middleware::from_fn_with_state(state.clone(), require_auth));

    Router::new()
        .route("/api/health", get(health))
        .route("/metrics", get(prometheus_metrics))
        .route("/api/metrics", get(json_metrics))
        .merge(crate::http_compat::public_compat_routes(&state))
        .merge(protected)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            count_requests,
        ))
        .layer(crate::http_compat::cors_layer(&state))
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
async fn count_requests(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    let metrics = state.metrics.clone();
    metrics.requests_total.inc();
    metrics.active_requests.inc();
    let _active = ActiveRequest(metrics.clone());
    let started = std::time::Instant::now();
    let response = next.run(request).await;
    let micros = started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
    metrics
        .request_duration_count
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    metrics
        .request_duration_sum_us
        .fetch_add(micros, std::sync::atomic::Ordering::Relaxed);
    if response.status().is_client_error() || response.status().is_server_error() {
        metrics.request_errors_total.inc();
    }
    response
}

/// Resolve the caller from authentication headers:
/// 1. `Authorization: Bearer <token>` — native BY_RAG JWT first, then configured
///    external OIDC providers via JWKS (asymmetric algorithms only).
/// 2. `X-Byrag-Tenant-Key` (+ `X-Tenant-Id` / optional `X-Workspace-Id` /
///    `X-Actor-User-Id`) — enterprise tenant projection service key.
/// 3. No credential header — `BYRAG_ALLOW_ANON=1` anonymous fallback for ordinary
///    protected routes (never for `/api/tenant/sync/*` and never when an
///    untrusted `X-Tenant-Id` was presented without a key/token).
///
/// A present-but-invalid credential is always rejected and never falls back to
/// anonymous access.
async fn require_auth(
    State(state): State<Arc<AppState>>,
    mut request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path().to_string();
    if let Some(result) =
        crate::http_projection::resolve_projection_principal(&state, &path, request.headers()).await
    {
        return match result {
            Ok(resolved) => {
                if let Some(marker) = resolved.projection_auth {
                    request.extensions_mut().insert(marker);
                }
                let view = match documents::request_view(&request, &resolved.principal) {
                    Ok(view) => view,
                    Err(error) => return error.into_response(),
                };
                request.extensions_mut().insert(Caller(resolved.principal));
                crate::corpus::governed::VIEW.scope(view, next.run(request)).await
            }
            Err(error) => error.into_response(),
        };
    }

    let principal =
        if crate::http_binding::is_keyless_redeem_candidate(&path, &state, request.headers()) {
            // Invite redeem when no BYRAG_TENANT_PROJECTION_KEY is configured: the handler
            // validates the 256-bit single-use token itself (and rejects native JWTs).
            Principal::anonymous()
        } else if crate::http_projection::is_sync_route(&path)
            || crate::http_binding::is_binding_route(&path)
        {
            // Sync & binding endpoints never allow BYRAG_ALLOW_ANON anonymous fallback.
            return ApiError::unauthorized("Could not validate credentials").into_response();
        } else if state.auth.allows_anonymous() {
            Principal::anonymous()
        } else {
            return ApiError::unauthorized("Could not validate credentials").into_response();
        };
    request.extensions_mut().insert(Caller(principal));
    next.run(request).await
}

/// Validate an optional bounded parameter: `None` yields `default`, a value
/// outside `min..=max` is rejected (422) rather than silently clamped.
#[allow(dead_code)]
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
    let auth = state.auth.clone();
    let username = principal.username.clone();
    let user = crate::util::blocking(move || auth.user_public(&username)).await?;
    Ok(Json(user))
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
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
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

async fn retrieve(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<RetrieveResponse>> {
    let principal = caller(request.extensions())?;
    let (parts, body) = request.into_parts();
    let payload = read_json::<RetrieveRequest>(parts.headers, body).await?;
    let response = pipeline::run_retrieve(&state, &principal.tenant_id, &payload).await?;
    Ok(Json(response))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VersionsQuery {
    source: Option<String>,
    version: Option<i64>,
}

async fn versions(State(state): State<Arc<AppState>>, Query(q): Query<VersionsQuery>, request: Request) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    if q.version.is_some() && q.source.is_none() {
        return Err(ApiError::unprocessable("Specify source with version"));
    }
    match state.corpus.get(&principal.tenant_id, false)? {
        Some(corpus) => crate::util::blocking(move || corpus.history(q.source, q.version)).await.map(Json),
        None if q.version.is_some() => Err(ApiError::not_found("Unknown document version")),
        None => Ok(Json(json!({"versions":[]}))),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PassageRequest {
    id: String,
    passage_revision: String,
}

/// Resolve only the exact passage previously cited. Never substitute a newer version.
async fn passage(State(state): State<Arc<AppState>>, request: Request) -> ApiResult<Json<Value>> {
    let principal = caller(request.extensions())?;
    let (parts, body) = request.into_parts();
    let req = read_json::<PassageRequest>(parts.headers, body).await?;
    if req.id.is_empty()
        || req.id.len() > 4096
        || req.passage_revision.len() != 64
        || !req.passage_revision.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(ApiError::unprocessable("Invalid passage reference"));
    }
    let missing = || ApiError::not_found("Passage no longer available");
    let corpus = state
        .corpus
        .get(&principal.tenant_id, false)?
        .ok_or_else(missing)?;
    let view=crate::corpus::governed::view();
    let chunk=crate::util::blocking(move || {
        if req.id.starts_with("controlled:") {return corpus.resolve_controlled(&req.id,&view);}
        corpus.chunks_by_ids(&[req.id])?.into_iter().next().ok_or_else(missing)
    }).await?;
    if crate::retrieval::passage_revision(&chunk.text) != req.passage_revision {
        return Err(ApiError::conflict("The cited passage has changed"));
    }
    Ok(Json(
        json!({"id":chunk.id,"source":chunk.source,"text":chunk.text,
        "passage_revision":req.passage_revision}),
    ))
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
async fn read_json<T: serde::de::DeserializeOwned>(
    headers: HeaderMap,
    body: axum::body::Body,
) -> ApiResult<T> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if !content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("application/json")
    {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json`",
        ));
    }
    let bytes = axum::body::to_bytes(body, MAX_JSON_BODY_BYTES)
        .await
        .map_err(|error| {
            if is_length_limit(&error) {
                ApiError::payload_too_large(format!(
                    "Request body exceeds the {MAX_JSON_BODY_BYTES} byte limit"
                ))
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

pub(crate) fn is_length_limit(error: &axum::Error) -> bool {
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

async fn corpus_stats(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<crate::corpus::CorpusStats>> {
    let principal = caller(request.extensions())?;
    let tenant_id = principal.tenant_id.clone();
    let corpus = state.corpus.get(&tenant_id, false)?;
    let stats = match corpus {
        Some(corpus) => {
            let view=crate::corpus::governed::view();
            crate::util::blocking(move || {
                let mut stats=corpus.stats(&tenant_id)?;
                let selected=corpus.selection(&view)?;
                for item in selected.values(){
                    stats.files.push(format!("{} · {} · v{}",item.label,&item.doc[..8],item.version));
                    stats.total_chunks+=corpus.visible_count(&item.revision)?;
                    stats.file_count+=1;
                    stats.ready=true;
                    stats.bm25_available=true;
                }
                Ok(stats)
            }).await?
        },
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
            crate::util::blocking(move || {
                Ok((corpus.list_questions(limit)?, corpus.question_count()?))
            })
            .await?
        }
        None => (Vec::new(), 0),
    };
    Ok(Json(json!({ "questions": questions, "total": total })))
}
