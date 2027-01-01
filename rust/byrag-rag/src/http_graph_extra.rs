//! All `/graph/*` HTTP handlers and routes (23 endpoints, tenant-scoped).
//!
//! Mounted by `crate::http::router` inside the authenticated (`require_auth`) router.
//! Every handler resolves the caller via [`crate::http::principal_from_extensions`]
//! and never accepts `tenant_id` from the body or query string to override it.

use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::auth::Principal;
use crate::error::{ApiError, ApiResult};
use crate::graph::extract::MAX_BUILD_TEXT_CHARS;
use crate::graph::govern;
use crate::graph::{dedup, migrate, validate_name, GraphService};
use crate::ontology::{
    apply_preset_to_tenant, get_preset_ontology, list_ontology_presets, load_tenant_ontology,
    save_tenant_ontology, suggest_ontology_from_text, Ontology,
};
use crate::state::AppState;
use crate::util::{char_len, validate_tenant_id};

/// Extra multipart framing allowance on top of the max file size for `/graph/build-file`.
const MULTIPART_FRAMING_ALLOWANCE: usize = 512 * 1024;
/// Default maximum upload size in MB when not configured.
const DEFAULT_MAX_FILE_SIZE_MB: usize = 30;
/// Maximum characters for `sample_text` on `/graph/ontology/suggest`.
const MAX_SUGGEST_SAMPLE_CHARS: usize = 20_000;
/// Minimum characters for `sample_text` on `/graph/ontology/suggest`.
const MIN_SUGGEST_SAMPLE_CHARS: usize = 20;
/// Maximum characters for keyword on `/graph/search` (Python `max_length=200`).
const MAX_SEARCH_KEYWORD_CHARS: usize = 200;
/// Maximum characters for `from`/`to` on `/graph/path` (Python `max_length=200`).
const MAX_PATH_ENDPOINT_CHARS: usize = 200;
/// Maximum characters for `source` on `/graph/build` (Python `max_length=256`).
const MAX_BUILD_SOURCE_CHARS: usize = 256;
/// Maximum number of aliases accepted per entity on `/graph/dedup/confirm`.
const MAX_CONFIRM_ALIASES: usize = 50;
/// Maximum characters per alias on `/graph/dedup/confirm`.
const MAX_CONFIRM_ALIAS_CHARS: usize = crate::graph::MAX_NAME_CHARS;

/// Routes for all 23 Python `/graph/*` endpoints (plus existing paths), WITHOUT the auth layer.
pub fn graph_routes(state: &Arc<AppState>) -> Router<Arc<AppState>> {
    let max_upload_bytes = max_file_size_bytes(state);
    let upload_body_cap = max_upload_bytes.saturating_add(MULTIPART_FRAMING_ALLOWANCE);

    Router::new()
        // Ontology management (6 routes).
        .route(
            "/graph/ontology",
            get(get_ontology_endpoint).put(put_ontology_endpoint),
        )
        .route(
            "/graph/ontology/presets",
            get(list_ontology_presets_endpoint),
        )
        .route(
            "/graph/ontology/presets/{preset_name}",
            post(apply_ontology_preset_endpoint),
        )
        .route("/graph/ontology/suggest", post(suggest_ontology_endpoint))
        .route("/graph/ontology/audit", get(audit_ontology_endpoint))
        // Graph building & management.
        .route("/graph/health", get(graph_health_endpoint))
        .route("/graph/build", post(graph_build_endpoint))
        .route(
            "/graph/build-file",
            post(graph_build_file_endpoint).layer(DefaultBodyLimit::max(upload_body_cap)),
        )
        .route("/graph/data", get(graph_data_endpoint))
        .route(
            "/graph/documents",
            get(graph_documents_endpoint).delete(delete_graph_document_root_endpoint),
        )
        .route(
            "/graph/documents/{*source}",
            delete(delete_graph_document_endpoint),
        )
        .route(
            "/graph/documents/",
            delete(delete_graph_document_root_endpoint),
        )
        // Deduplication & legacy migration.
        .route("/graph/dedup/candidates", get(dedup_candidates_endpoint))
        .route("/graph/dedup/confirm", post(dedup_confirm_endpoint))
        .route("/graph/dedup/merge", post(dedup_merge_endpoint))
        .route("/graph/migrate-legacy", post(migrate_legacy_endpoint))
        // Graph queries.
        .route("/graph/search", get(graph_search_endpoint))
        .route(
            "/graph/entity/{name}/relations",
            get(graph_relations_endpoint),
        )
        .route(
            "/graph/entity/{name}/relations/",
            get(graph_relations_slash_endpoint),
        )
        .route("/graph/path", get(graph_path_endpoint))
        .route(
            "/graph/entity/{name}/neighbors",
            get(graph_neighbors_endpoint),
        )
        .route("/graph/stats", get(graph_stats_endpoint))
        .route("/graph", delete(clear_graph_endpoint))
        .route("/graph/", delete(clear_graph_slash_endpoint))
}

fn max_file_size_bytes(state: &AppState) -> usize {
    let mb = if state.config.compat.max_file_size_mb == 0 {
        DEFAULT_MAX_FILE_SIZE_MB
    } else {
        state.config.compat.max_file_size_mb
    };
    mb.saturating_mul(1024 * 1024)
}

fn caller(request: &Request) -> ApiResult<Principal> {
    crate::http::principal_from_extensions(request.extensions())
}

/// Per-tenant rate limit keyed by `tenant:<tenant_id>` (PR #2 `_rate_limit_key` for JWT callers).
///
/// Honours `state.rate_limiter.is_disabled()` (covers `set_disabled`, `DISABLE_RATE_LIMIT`)
/// as well as `config.compat.disable_rate_limit` without `bootstrap_background`.
fn require_tenant_rate_limit(
    state: &AppState,
    tenant_id: &str,
    scope: &str,
    limit: u32,
) -> ApiResult<()> {
    if state.config.compat.disable_rate_limit {
        return Ok(());
    }
    state
        .rate_limiter
        .check_key(scope, &format!("tenant:{tenant_id}"), limit)
}

/// Starlette-style 307 redirect to `location` (preserves HTTP method when followed).
fn redirect_307(location: &str) -> Response {
    let mut encoded = String::with_capacity(location.len());
    for byte in location.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(*byte, b'/' | b'-' | b'_' | b'.' | b'~') {
            encoded.push(*byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    match HeaderValue::from_str(&encoded) {
        Ok(value) => (StatusCode::TEMPORARY_REDIRECT, [(header::LOCATION, value)]).into_response(),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// Strip any userinfo credentials and return `scheme://host[:port]` for `/graph/health`.
fn sanitized_endpoint_origin(raw: &str) -> Option<String> {
    let mut url = reqwest::Url::parse(raw.trim()).ok()?;
    let host = url.host_str()?.to_string();
    let scheme = url.scheme().to_string();
    let host_part = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    let authority = match url.port() {
        Some(port) => format!("{host_part}:{port}"),
        None => host_part,
    };
    url.set_username("").ok();
    url.set_password(None).ok();
    Some(format!("{scheme}://{authority}"))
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

/// Read a JSON body with the standard 2 MiB cap and error mapping (415/413/400/422).
async fn read_json<T: serde::de::DeserializeOwned>(
    headers: &HeaderMap,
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
    let max_bytes = crate::http::MAX_JSON_BODY_BYTES;
    let bytes = axum::body::to_bytes(body, max_bytes)
        .await
        .map_err(|error| {
            if is_length_limit(&error) {
                ApiError::payload_too_large(format!(
                    "Request body exceeds the {max_bytes} byte limit"
                ))
            } else {
                ApiError::bad_request("Failed to read the request body")
            }
        })?;
    serde_json::from_slice(&bytes).map_err(|error| {
        if error.is_syntax() || error.is_eof() {
            ApiError::bad_request(format!("Failed to parse the request body as JSON: {error}"))
        } else {
            ApiError::unprocessable(format!("Failed to deserialize the JSON body: {error}"))
        }
    })
}

// --- Query-string helpers (exact 400 vs 422 mapping like FastAPI / existing tests) ---

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push((h * 16 + l) as u8);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            other => {
                out.push(other);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn query_pairs(uri: &Uri) -> Vec<(String, String)> {
    let Some(query) = uri.query() else {
        return Vec::new();
    };
    query
        .split('&')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let (key, value) = part.split_once('=').unwrap_or((part, ""));
            (percent_decode(key), percent_decode(value))
        })
        .collect()
}

fn query_param<'a>(pairs: &'a [(String, String)], names: &[&str]) -> Option<&'a str> {
    for name in names {
        if let Some((_, value)) = pairs.iter().find(|(key, _)| key == name) {
            return Some(value.as_str());
        }
    }
    None
}

fn parse_query_i64(pairs: &[(String, String)], name: &str, default: i64) -> ApiResult<i64> {
    match query_param(pairs, &[name]) {
        None => Ok(default),
        Some(raw) => raw
            .trim()
            .parse::<i64>()
            .map_err(|_| ApiError::unprocessable(format!("Invalid integer value for '{name}'"))),
    }
}

fn bounded_i64(value: i64, min: i64, max: i64, name: &str) -> ApiResult<i64> {
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(ApiError::unprocessable(format!(
            "{name} must be between {min} and {max} (got {value})"
        )))
    }
}

fn require_neo4j(state: &AppState) -> ApiResult<()> {
    govern::require_neo4j_configured(state)
}

// --- Ontology endpoints (1–6) -------------------------------------------------

async fn get_ontology_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    validate_tenant_id(&principal.tenant_id)?;
    let ont = load_tenant_ontology(&state, &principal.tenant_id);
    Ok(Json(ont.to_value()))
}

async fn put_ontology_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    validate_tenant_id(&principal.tenant_id)?;
    let (parts, body) = request.into_parts();
    let value: Value = read_json(&parts.headers, body).await?;
    let ont = Ontology::from_value(&value).map_err(ApiError::unprocessable)?;
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:ontology:put", 30)?;
    let saved = save_tenant_ontology(&state, &principal.tenant_id, &ont)?;
    Ok(Json(saved.to_value()))
}

async fn list_ontology_presets_endpoint(
    State(_state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let _principal = caller(&request)?;
    Ok(Json(json!({ "presets": list_ontology_presets() })))
}

async fn apply_ontology_preset_endpoint(
    State(state): State<Arc<AppState>>,
    Path(preset_name): Path<String>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    validate_tenant_id(&principal.tenant_id)?;
    // Unknown presets raise 400 with `Unknown ontology preset` (Python ValueError → 400).
    let _ = get_preset_ontology(&preset_name).map_err(ApiError::bad_request)?;
    let saved = apply_preset_to_tenant(&state, &principal.tenant_id, &preset_name)?;
    Ok(Json(saved.to_value()))
}

#[derive(Debug, Deserialize)]
struct OntologySuggestRequest {
    sample_text: String,
    #[serde(default)]
    domain_hint: String,
}

async fn suggest_ontology_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let (parts, body) = request.into_parts();
    let payload: OntologySuggestRequest = read_json(&parts.headers, body).await?;
    let len = char_len(&payload.sample_text);
    if !(MIN_SUGGEST_SAMPLE_CHARS..=MAX_SUGGEST_SAMPLE_CHARS).contains(&len) {
        return Err(ApiError::unprocessable(format!(
            "sample_text must be between {MIN_SUGGEST_SAMPLE_CHARS} and {MAX_SUGGEST_SAMPLE_CHARS} characters"
        )));
    }
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:ontology:suggest", 10)?;
    let ont =
        suggest_ontology_from_text(&state, &payload.sample_text, &payload.domain_hint).await?;
    Ok(Json(ont.to_value()))
}

async fn audit_ontology_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let report = crate::graph::audit::audit_ontology(&state, &principal.tenant_id).await?;
    Ok(Json(report))
}

// --- Graph health, build, build-file (7–9) ------------------------------------

async fn graph_health_endpoint(State(state): State<Arc<AppState>>) -> Json<Value> {
    let configured = state.neo4j.is_configured();
    let reachable = state.neo4j.is_reachable().await;
    let raw_uri = state
        .config
        .neo4j
        .bolt_uri
        .as_deref()
        .or(state.config.neo4j.http_url.as_deref());
    let uri = raw_uri.and_then(sanitized_endpoint_origin).or_else(|| {
        raw_uri.map(|raw| {
            // Unparseable URI strings: never echo userinfo.
            raw.split('@').next_back().unwrap_or("").to_string()
        })
    });
    let error: Option<&str> = if !configured {
        Some("not configured")
    } else if !reachable {
        Some("unreachable")
    } else {
        None
    };
    Json(json!({
        "configured": configured,
        "neo4j_available": reachable,
        "uri": uri,
        "error": error,
    }))
}

#[derive(Debug, Deserialize)]
struct GraphBuildRequest {
    text: String,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    chunk_size: Option<u32>,
}

fn validate_build_text_and_chunk(text: &str, chunk_size: Option<u32>) -> ApiResult<usize> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ApiError::unprocessable("text must not be blank"));
    }
    if char_len(trimmed) > MAX_BUILD_TEXT_CHARS {
        return Err(ApiError::unprocessable(format!(
            "text must be at most {MAX_BUILD_TEXT_CHARS} characters"
        )));
    }
    let size = chunk_size.unwrap_or(4000) as i64;
    bounded_i64(size, 100, 50_000, "chunk_size").map(|v| v as usize)
}

fn validate_build_source(source: Option<&str>) -> ApiResult<()> {
    if let Some(raw) = source {
        if char_len(raw) > MAX_BUILD_SOURCE_CHARS {
            return Err(ApiError::unprocessable(format!(
                "source must be at most {MAX_BUILD_SOURCE_CHARS} characters"
            )));
        }
    }
    Ok(())
}

async fn graph_build_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let (parts, body) = request.into_parts();
    let payload: GraphBuildRequest = read_json(&parts.headers, body).await?;
    let chunk_size = validate_build_text_and_chunk(&payload.text, payload.chunk_size)?;
    validate_build_source(payload.source.as_deref())?;
    crate::graph::ontology_prompt::enforce_graph_chunk_limit(
        &state,
        payload.text.trim(),
        chunk_size,
    )?;
    let build_limit = state.config.rate_limit.build_per_minute.min(10);
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:/graph/build", build_limit)?;
    require_neo4j(&state)?;
    let source_input = payload
        .source
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("unknown");
    let source = format!("{}:{source_input}", principal.tenant_id);
    let outcome = crate::graph::ontology_prompt::build_ontology_graph(
        &state,
        &principal.tenant_id,
        payload.text.trim(),
        &source,
        chunk_size,
    )
    .await?;
    Ok(Json(serde_json::to_value(outcome).unwrap_or(Value::Null)))
}

async fn graph_build_file_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> Response {
    // Rate limiting is owned solely by `build_file_extract::build_graph_from_file_endpoint`
    // (`rate:/graph/build-file`, min(build_per_minute, 10)) so each request is charged once.
    crate::graph::build_file_extract::build_graph_from_file_endpoint(state, request).await
}

// --- Graph data, documents, clear (10–13) -------------------------------------

async fn graph_data_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let pairs = query_pairs(request.uri());
    let limit = bounded_i64(parse_query_i64(&pairs, "limit", 120)?, 1, 500, "limit")? as usize;
    let source = query_param(&pairs, &["source"]).map(str::to_string);
    let entity_type = query_param(&pairs, &["entity_type"]).map(str::to_string);
    let value = govern::get_graph_data(
        &state,
        &principal.tenant_id,
        limit,
        source.as_deref(),
        entity_type.as_deref(),
    )
    .await?;
    Ok(Json(value))
}

async fn graph_documents_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    Ok(Json(
        govern::list_sources(&state, &principal.tenant_id).await?,
    ))
}

async fn delete_graph_document_endpoint(
    State(state): State<Arc<AppState>>,
    Path(source): Path<String>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    require_tenant_rate_limit(
        &state,
        &principal.tenant_id,
        "rate:graph:documents:delete",
        30,
    )?;
    Ok(Json(
        govern::delete_source(&state, &principal.tenant_id, &source).await?,
    ))
}

async fn delete_graph_document_root_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    require_tenant_rate_limit(
        &state,
        &principal.tenant_id,
        "rate:graph:documents:delete",
        30,
    )?;
    Ok(Json(
        govern::delete_source(&state, &principal.tenant_id, "").await?,
    ))
}

async fn clear_graph_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:graph:clear", 10)?;
    Ok(Json(
        govern::clear_tenant_graph(&state, &principal.tenant_id).await?,
    ))
}

// --- Deduplication & migration (14–17) ----------------------------------------

async fn dedup_candidates_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let pairs = query_pairs(request.uri());
    let min_similarity = match query_param(&pairs, &["min_similarity"]) {
        None => dedup::DEFAULT_MIN_SIMILARITY,
        Some(raw) => raw
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or_else(|| ApiError::bad_request("Invalid number for 'min_similarity'"))?,
    };
    if !(0.5..=1.0).contains(&min_similarity) {
        return Err(ApiError::unprocessable(
            "min_similarity must be between 0.5 and 1.0",
        ));
    }
    let max_results = bounded_i64(
        parse_query_i64(&pairs, "max_results", 50)?,
        1,
        200,
        "max_results",
    )? as usize;
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:dedup:candidates", 10)?;
    let tenant_id = &principal.tenant_id;

    if !govern::neo4j_available(&state).await {
        return Ok(Json(json!({
            "neo4j_available": false,
            "error": null,
            "candidates": [],
            "count": 0,
        })));
    }
    let statement = dedup::dedup_scan_statement();
    let rows = state
        .neo4j
        .query_for_tenant(tenant_id, &statement.cypher, statement.parameters)
        .await?;
    // Offload the O(pairs) candidate-pair scan to the blocking pool so large
    // graphs never stall tokio worker threads.
    let candidates = crate::util::blocking(move || {
        Ok(dedup::scan_duplicate_rows(
            &rows,
            min_similarity,
            max_results,
        ))
    })
    .await?;
    let count = candidates.len();
    Ok(Json(json!({
        "neo4j_available": true,
        "candidates": candidates,
        "count": count,
    })))
}

#[derive(Debug, Deserialize)]
struct DedupConfirmRequest {
    entity1: Value,
    entity2: Value,
}

fn validate_confirm_entity(entity: &Value, label: &str) -> ApiResult<()> {
    let Some(obj) = entity.as_object() else {
        return Err(ApiError::unprocessable(format!(
            "{label} must be an object."
        )));
    };
    let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
        ApiError::unprocessable(format!("{label}.name must be a non-blank string."))
    })?;
    validate_name(name)?;
    if let Some(aliases) = obj.get("aliases").filter(|v| !v.is_null()) {
        let items = aliases.as_array().ok_or_else(|| {
            ApiError::unprocessable(format!("{label}.aliases must be an array of strings"))
        })?;
        if items.len() > MAX_CONFIRM_ALIASES {
            return Err(ApiError::unprocessable(format!(
                "{label}.aliases must contain at most {MAX_CONFIRM_ALIASES} entries"
            )));
        }
        for item in items {
            let alias = item.as_str().ok_or_else(|| {
                ApiError::unprocessable(format!("{label}.aliases entries must be strings"))
            })?;
            if char_len(alias) > MAX_CONFIRM_ALIAS_CHARS {
                return Err(ApiError::unprocessable(format!(
                    "{label}.aliases entries must be at most {MAX_CONFIRM_ALIAS_CHARS} characters"
                )));
            }
        }
    }
    Ok(())
}

async fn dedup_confirm_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let (parts, body) = request.into_parts();
    let payload: DedupConfirmRequest = read_json(&parts.headers, body).await?;
    validate_confirm_entity(&payload.entity1, "entity1")?;
    validate_confirm_entity(&payload.entity2, "entity2")?;
    // PR #2 `20/minute` per-tenant limit (checked AFTER input validation).
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:dedup:confirm", 20)?;
    Ok(Json(
        dedup::confirm_duplicate(&state, &payload.entity1, &payload.entity2).await,
    ))
}

#[derive(Debug, Deserialize)]
struct DedupMergeRequest {
    surviving_name: String,
    merged_name: String,
    #[serde(default = "default_merge_description")]
    merge_description: bool,
    #[serde(default)]
    new_name: Option<String>,
}

fn default_merge_description() -> bool {
    true
}

async fn dedup_merge_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let (parts, body) = request.into_parts();
    let payload: DedupMergeRequest = read_json(&parts.headers, body).await?;
    crate::graph::merge::validate_merge_input(
        &payload.surviving_name,
        &payload.merged_name,
        payload.new_name.as_deref(),
    )?;
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:dedup:merge", 20)?;
    require_neo4j(&state)?;
    let value = crate::graph::merge::merge_entities(
        &state,
        &principal.tenant_id,
        &payload.surviving_name,
        &payload.merged_name,
        payload.merge_description,
        payload.new_name.as_deref(),
    )
    .await?;
    Ok(Json(value))
}

#[derive(Debug, Deserialize)]
struct LegacyMigrateRequest {
    #[serde(default)]
    from_group_id: String,
}

async fn migrate_legacy_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    migrate::require_legacy_migration_admin(&state, &principal)?;
    let (parts, body) = request.into_parts();
    let payload: LegacyMigrateRequest = read_json(&parts.headers, body).await?;
    require_tenant_rate_limit(&state, &principal.tenant_id, "rate:migrate:legacy", 5)?;
    let value =
        migrate::migrate_legacy_graphiti_data(&state, &principal.tenant_id, &payload.from_group_id)
            .await?;
    Ok(Json(value))
}

// --- Graph queries (18–22) + stats --------------------------------------------

async fn graph_search_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let pairs = query_pairs(request.uri());
    let keyword = query_param(&pairs, &["q", "keyword"]).ok_or_else(|| {
        ApiError::unprocessable("Missing required query parameter 'keyword' (or 'q')")
    })?;
    if keyword.trim().is_empty() {
        return Err(ApiError::unprocessable("keyword must not be empty"));
    }
    if char_len(keyword) > MAX_SEARCH_KEYWORD_CHARS {
        return Err(ApiError::unprocessable(format!(
            "keyword must be at most {MAX_SEARCH_KEYWORD_CHARS} characters"
        )));
    }
    let limit = bounded_i64(parse_query_i64(&pairs, "limit", 20)?, 1, 200, "limit")? as usize;
    require_neo4j(&state)?;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let entities = service.search(&principal.tenant_id, keyword, limit).await?;
    Ok(Json(json!({ "entities": entities })))
}

async fn graph_relations_endpoint(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    validate_name(&name)?;
    require_neo4j(&state)?;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let relations = service.relation_items(&principal.tenant_id, &name).await?;
    Ok(Json(json!({ "relations": relations })))
}

async fn graph_relations_slash_endpoint(Path(name): Path<String>) -> Response {
    redirect_307(&format!(
        "/graph/entity/{}/relations",
        urlencode_path_segment(&name)
    ))
}

fn urlencode_path_segment(segment: &str) -> String {
    let mut out = String::new();
    for byte in segment.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(*byte, b'-' | b'_' | b'.' | b'~') {
            out.push(*byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

async fn graph_neighbors_endpoint(
    State(state): State<Arc<AppState>>,
    Path(name): Path<String>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    validate_name(&name)?;
    let pairs = query_pairs(request.uri());
    let depth = bounded_i64(parse_query_i64(&pairs, "depth", 1)?, 1, 4, "depth")? as u32;
    let value = govern::neighbors(&state, &principal.tenant_id, &name, depth).await?;
    Ok(Json(value))
}

async fn graph_path_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    let pairs = query_pairs(request.uri());
    let from = query_param(&pairs, &["from_entity", "from"]).ok_or_else(|| {
        ApiError::unprocessable("Missing required query parameter 'from_entity' (or 'from')")
    })?;
    let to = query_param(&pairs, &["to_entity", "to"]).ok_or_else(|| {
        ApiError::unprocessable("Missing required query parameter 'to_entity' (or 'to')")
    })?;
    if from.trim().is_empty() || to.trim().is_empty() {
        return Err(ApiError::unprocessable(
            "from_entity and to_entity must not be blank",
        ));
    }
    if char_len(from) > MAX_PATH_ENDPOINT_CHARS || char_len(to) > MAX_PATH_ENDPOINT_CHARS {
        return Err(ApiError::unprocessable(format!(
            "from_entity and to_entity must be at most {MAX_PATH_ENDPOINT_CHARS} characters"
        )));
    }
    let depth = bounded_i64(parse_query_i64(&pairs, "max_depth", 4)?, 1, 6, "max_depth")? as u32;
    require_neo4j(&state)?;
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    match service.path(&principal.tenant_id, from, to, depth).await? {
        Some(path) => {
            let relations: Vec<Value> = path
                .relations
                .iter()
                .map(|rel| {
                    json!({
                        "type": rel.relation,
                        "relation": rel.relation,
                        "desc": rel.description,
                        "description": rel.description,
                        "source": rel.source,
                        "target": rel.target,
                        "confidence": rel.confidence,
                    })
                })
                .collect();
            Ok(Json(json!({
                "found": true,
                "path": {
                    "nodes": path.nodes.iter().map(|node| json!({ "name": node.name, "type": node.entity_type })).collect::<Vec<_>>(),
                    "relations": relations,
                }
            })))
        }
        None => Ok(Json(json!({ "found": false, "path": null }))),
    }
}

async fn clear_graph_slash_endpoint() -> Response {
    redirect_307("/graph")
}

async fn graph_stats_endpoint(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let principal = caller(&request)?;
    Ok(Json(govern::get_stats(&state, &principal.tenant_id).await?))
}
