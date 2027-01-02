//! Non-ingest, non-job compatibility handlers: auth endpoints, tenant members, corpus clear, consistency,
//! cluster status, static console, CORS layer, shared helpers (owned exclusively by Worker B1).

use std::net::SocketAddr;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use tower_http::cors::{AllowOrigin, CorsLayer};

use crate::auth::Principal;
use crate::error::{ApiError, ApiResult};
use crate::state::AppState;

const REGISTER_RATE_LIMIT_PER_MINUTE: u32 = 20;
const LOGIN_RATE_LIMIT_PER_MINUTE: u32 = 30;

/// Public compatibility routes, mounted outside `require_auth`.
pub fn public_compat_routes(_state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route("/", get(crate::static_web::serve_index))
        .route("/static/{*path}", get(crate::static_web::serve_static))
        .route("/api/auth/register", post(register_handler))
        .route("/api/auth/token", post(token_handler))
        .route("/docs", get(docs_page))
        .route("/openapi.json", get(openapi_json))
}

/// Offline-capable API documentation page linked from the Web Console (`/docs`).
async fn docs_page() -> impl IntoResponse {
    let html = r##"<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>BY_RAG_V2 API Docs</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0b1220;color:#e2e8f0;margin:0;padding:32px;line-height:1.6}
h1{font-size:24px;margin-top:0} h2{font-size:16px;color:#38bdf8;margin:24px 0 8px;border-bottom:1px solid #1e293b;padding-bottom:4px}
code{font-family:ui-monospace,monospace;background:#1e293b;padding:2px 6px;border-radius:4px;color:#7dd3fc}
table{border-collapse:collapse;width:100%;font-size:13px} td,th{border-bottom:1px solid #1e293b;padding:8px;text-align:left}
.badge{display:inline-block;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:600}
.get{background:#064e3b;color:#6ee7b7}.post{background:#1e3a8a;color:#93c5fd}.del{background:#7f1d1d;color:#fca5a5}.put{background:#713f12;color:#fde047}
a{color:#38bdf8}
</style></head><body>
<h1>BY_RAG_V2 · API Documentation</h1>
<p>Interactive service endpoints. Full machine-readable spec: <a href="/openapi.json">/openapi.json</a> · Prometheus: <a href="/metrics">/metrics</a></p>
<p>Protected endpoints require <code>Authorization: Bearer &lt;token&gt;</code> (obtain via <code>POST /api/auth/token</code> or <code>/api/auth/register</code>).</p>
<h2>认证与租户</h2><table><tr><th>方法</th><th>路径</th><th>说明</th></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/auth/register</code></td><td>注册用户并返回 201 UserPublic</td></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/auth/token</code></td><td>OAuth2 表单或 JSON 登录换取 JWT</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/api/me</code></td><td>当前用户信息</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/api/tenant/users</code></td><td>租户用户列表（POST 新增同租户用户）</td></tr></table>
<h2>文档检索与问答</h2><table><tr><th>方法</th><th>路径</th><th>说明</th></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/retrieve</code></td><td>混合检索证据与溯源（不生成回答）</td></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/query</code></td><td>混合检索问答（支持 groundedness 忠实度校验与 routing_decision）</td></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/query/stream</code></td><td>SSE 流式问答（meta → delta → verifying → done）</td></tr></table>
<h2>语料入库与管理</h2><table><tr><th>方法</th><th>路径</th><th>说明</th></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/build</code></td><td>上传文件（.txt/.md/.pdf/.docx/.csv）或 JSON 构建索引（增量 hash + Q2Q）</td></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/build-url</code></td><td>抓取公网网页入库</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/api/corpus/stats</code></td><td>语料统计（DELETE /api/corpus 清空）</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/api/consistency</code></td><td>一致性校验</td></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/api/jobs/build</code></td><td>提交异步构建任务（GET /api/jobs 查询进度）</td></tr></table>
<h2>知识图谱与本体</h2><table><tr><th>方法</th><th>路径</th><th>说明</th></tr>
<tr><td><span class="badge post">POST</span></td><td><code>/graph/build</code> · <code>/graph/build-file</code></td><td>按 Ontology 抽取实体关系入 Neo4j</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/graph/data</code> · <code>/graph/search</code> · <code>/graph/path</code> · <code>/graph/stats</code></td><td>全图/邻居/路径查询</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/graph/ontology</code></td><td>本体查询 / PUT 更新 / presets / suggest / audit</td></tr>
<tr><td><span class="badge get">GET</span></td><td><code>/graph/dedup/candidates</code> · <code>preview</code></td><td>重复候选 / 去重预览（POST merge / apply / undo / dismiss）</td></tr></table>
</body></html>"##;
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8")], html)
}

async fn openapi_json() -> Json<Value> {
    Json(json!({
        "openapi": "3.0.3",
        "info": {"title": "BY_RAG_V2 API", "version": "2.0.0", "description": "Hybrid RAG, Ontology & Knowledge Graph API (Rust)"},
        "paths": {
            "/api/health": {"get": {"summary": "Health check"}},
            "/api/auth/register": {"post": {"summary": "Register user"}},
            "/api/auth/token": {"post": {"summary": "Obtain JWT token"}},
            "/api/me": {"get": {"summary": "Current user"}},
            "/api/retrieve": {"post": {"summary": "Hybrid retrieval evidence"}},
            "/api/passage": {"post": {"summary": "Resolve an exact passage revision"}},
            "/api/query": {"post": {"summary": "RAG query"}},
            "/api/query/stream": {"post": {"summary": "Streaming RAG query (SSE)"}},
            "/api/build": {"post": {"summary": "Ingest documents"}},
            "/api/build-url": {"post": {"summary": "Ingest URL"}},
            "/graph/data": {"get": {"summary": "Graph visualization data"}},
            "/graph/build": {"post": {"summary": "Build graph from text"}},
            "/graph/ontology": {"get": {"summary": "Get ontology"}, "put": {"summary": "Update ontology"}},
            "/graph/dedup/candidates": {"get": {"summary": "Duplicate candidates"}},
            "/graph/dedup/merge": {"post": {"summary": "Merge entities (preview or commit)"}},
            "/graph/dedup/preview": {"post": {"summary": "Auto-resolution preview"}},
            "/graph/dedup/apply": {"post": {"summary": "Apply reviewed proposals"}},
            "/graph/dedup/undo": {"post": {"summary": "Undo merge batch"}}
        }
    }))
}

/// Protected compatibility routes, mounted inside `require_auth`.
pub fn protected_compat_routes(_state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route(
            "/api/tenant/users",
            post(add_tenant_user_handler).get(list_tenant_users_handler),
        )
        .route("/api/consistency", get(consistency_handler))
        .route("/api/corpus", delete(clear_corpus_handler))
        .route("/api/cluster/status", get(cluster_status_handler))
}

#[derive(Debug, Deserialize)]
struct RegisterPayload {
    username: String,
    password: String,
    #[serde(default)]
    tenant_name: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LoginPayload {
    #[serde(default)]
    username: Option<String>,
    #[serde(default)]
    password: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TenantUserPayload {
    username: String,
    password: String,
}

/// Media type (lowercased, parameters stripped) from a `Content-Type` header.
fn media_type(headers: &HeaderMap) -> String {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

async fn read_body_bytes(body: Body) -> ApiResult<Vec<u8>> {
    let bytes = axum::body::to_bytes(body, crate::http::MAX_JSON_BODY_BYTES)
        .await
        .map_err(|err| {
            if is_length_limit(&err) {
                ApiError::payload_too_large(format!(
                    "Request body exceeds the {} byte limit",
                    crate::http::MAX_JSON_BODY_BYTES
                ))
            } else {
                ApiError::bad_request("Failed to read the request body")
            }
        })?;
    Ok(bytes.to_vec())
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

fn parse_json_slice<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> ApiResult<T> {
    serde_json::from_slice(bytes).map_err(|err| {
        if err.is_syntax() || err.is_eof() {
            ApiError::bad_request(format!("Failed to parse the request body as JSON: {err}"))
        } else {
            ApiError::unprocessable(format!("Failed to deserialize the JSON body: {err}"))
        }
    })
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut index = 0;
    while index < input.len() {
        match input[index] {
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            b'%' if index + 2 < input.len() => {
                match (hex_digit(input[index + 1]), hex_digit(input[index + 2])) {
                    (Some(hi), Some(lo)) => {
                        out.push((hi << 4) | lo);
                        index += 3;
                    }
                    _ => {
                        out.push(b'%');
                        index += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    out
}

/// Decode an `application/x-www-form-urlencoded` payload into key/value pairs.
pub fn parse_form_urlencoded(bytes: &[u8]) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    for part in bytes.split(|byte| *byte == b'&') {
        if part.is_empty() {
            continue;
        }
        let (raw_key, raw_value) = match part.iter().position(|byte| *byte == b'=') {
            Some(pos) => (&part[..pos], &part[pos + 1..]),
            None => (part, &[][..]),
        };
        pairs.push((
            String::from_utf8_lossy(&percent_decode(raw_key)).into_owned(),
            String::from_utf8_lossy(&percent_decode(raw_value)).into_owned(),
        ));
    }
    pairs
}

fn form_value(pairs: &[(String, String)], key: &str) -> Option<String> {
    pairs
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.clone())
}

/// Whether `BYRAG_TRUST_PROXY` explicitly enables honouring `X-Forwarded-For` on loopback peers.
fn trust_proxy_enabled() -> bool {
    std::env::var("BYRAG_TRUST_PROXY")
        .ok()
        .is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// Client key used for public endpoint rate limiting.
///
/// Like Python `slowapi.util.get_remote_address`, keys on the real peer socket IP
/// (`ConnectInfo` or `SocketAddr` extension). `X-Forwarded-For` is ignored by default
/// even on loopback (SSH port-forward / direct local clients cannot spoof buckets);
/// it is honoured only when `BYRAG_TRUST_PROXY=1` is set AND the direct peer is loopback
/// (a trusted local reverse proxy). Without peer info, callers share one bucket.
fn client_rate_key(
    headers: &HeaderMap,
    extensions: &axum::http::Extensions,
    trust_proxy: bool,
) -> String {
    let peer_ip = extensions
        .get::<axum::extract::ConnectInfo<SocketAddr>>()
        .map(|c| c.0.ip())
        .or_else(|| extensions.get::<SocketAddr>().map(|a| a.ip()));
    if let Some(ip) = peer_ip {
        if trust_proxy && ip.is_loopback() {
            if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok()) {
                // Use the right-most non-empty IP appended by the trusted local proxy
                // (left-most entries are client-controlled even behind a proxy).
                if let Some(last) = xff.split(',').rev().map(str::trim).find(|s| !s.is_empty()) {
                    if last.parse::<std::net::IpAddr>().is_ok() {
                        return last.to_string();
                    }
                }
            }
        }
        return ip.to_string();
    }
    "no-peer-bucket".to_string()
}

fn check_public_rate_limit(
    state: &AppState,
    scope: &str,
    headers: &HeaderMap,
    ext: &axum::http::Extensions,
    limit: u32,
) -> ApiResult<()> {
    if state.config.compat.disable_rate_limit || state.rate_limiter.is_disabled() {
        return Ok(());
    }
    let key = client_rate_key(headers, ext, trust_proxy_enabled());
    state.rate_limiter.check_key(scope, &key, limit)
}

/// `POST /api/auth/register` — always creates a brand-new tenant (201 `UserPublic`).
pub async fn register_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    match register_inner(state, req).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn register_inner(state: State<Arc<AppState>>, req: Request) -> ApiResult<Response> {
    let (parts, body) = req.into_parts();
    check_public_rate_limit(
        &state,
        "auth:register",
        &parts.headers,
        &parts.extensions,
        REGISTER_RATE_LIMIT_PER_MINUTE,
    )?;

    // Validate media type before reading the body (matches FastAPI 415 on non-JSON).
    if media_type(&parts.headers) != "application/json" {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json`",
        ));
    }
    let bytes = read_body_bytes(body).await?;
    let payload: RegisterPayload = parse_json_slice(&bytes)?;

    let auth = state.auth.clone();
    let user = crate::util::blocking(move || {
        auth.register(
            &payload.username,
            &payload.password,
            payload.tenant_name.as_deref(),
        )
    })
    .await?;

    Ok((StatusCode::CREATED, Json(user)).into_response())
}

/// `POST /api/auth/token` — OAuth2 password flow (form-urlencoded or JSON) returning `{access_token, token_type}`.
pub async fn token_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    match token_inner(state, req).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn token_inner(state: State<Arc<AppState>>, req: Request) -> ApiResult<Response> {
    let (parts, body) = req.into_parts();
    check_public_rate_limit(
        &state,
        "auth:token",
        &parts.headers,
        &parts.extensions,
        LOGIN_RATE_LIMIT_PER_MINUTE,
    )?;

    let content_type = media_type(&parts.headers);
    let bytes = read_body_bytes(body).await?;

    let (username, password) = match content_type.as_str() {
        "application/x-www-form-urlencoded" => {
            let pairs = parse_form_urlencoded(&bytes);
            (
                form_value(&pairs, "username"),
                form_value(&pairs, "password"),
            )
        }
        "application/json" => {
            let payload: LoginPayload = parse_json_slice(&bytes)?;
            (payload.username, payload.password)
        }
        "" => {
            // Lenient fallback when no Content-Type is sent: prefer JSON when the body starts with `{`.
            let trimmed = String::from_utf8_lossy(&bytes);
            if trimmed.trim_start().starts_with('{') {
                let payload: LoginPayload = parse_json_slice(&bytes)?;
                (payload.username, payload.password)
            } else {
                let pairs = parse_form_urlencoded(&bytes);
                (
                    form_value(&pairs, "username"),
                    form_value(&pairs, "password"),
                )
            }
        }
        _ => {
            return Err(ApiError::unsupported_media_type(
                "Expected `application/x-www-form-urlencoded` or `application/json`",
            ));
        }
    };

    let (Some(username), Some(password)) = (username, password) else {
        return Err(ApiError::unauthorized("Incorrect username or password"));
    };
    if username.is_empty() || password.is_empty() {
        return Err(ApiError::unauthorized("Incorrect username or password"));
    }

    let auth = state.auth.clone();
    let token = crate::util::blocking(move || auth.login(&username, &password)).await?;
    Ok((
        StatusCode::OK,
        Json(json!({
            "access_token": token,
            "token_type": "bearer",
        })),
    )
        .into_response())
}

/// `POST /api/tenant/users` — add a native password member to the caller's own
/// tenant (201 `UserPublic`). Projected identities must use `/api/tenant/sync/users`.
pub async fn add_tenant_user_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    match add_tenant_user_inner(state, req).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn add_tenant_user_inner(state: State<Arc<AppState>>, req: Request) -> ApiResult<Response> {
    let principal = principal_from_extensions(req.extensions())?;
    if req
        .extensions()
        .get::<crate::http_projection::ProjectionAuth>()
        .is_some()
    {
        return Err(ApiError::forbidden(
            "Projected identities must manage users via POST /api/tenant/sync/users",
        ));
    }
    let (parts, body) = req.into_parts();
    if media_type(&parts.headers) != "application/json" {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json`",
        ));
    }
    let bytes = read_body_bytes(body).await?;
    let payload: TenantUserPayload = parse_json_slice(&bytes)?;
    let tenant_id = principal.tenant_id;

    let auth = state.auth.clone();
    let user = crate::util::blocking(move || {
        auth.create_in_tenant(&payload.username, &payload.password, &tenant_id)
    })
    .await?;

    Ok((StatusCode::CREATED, Json(user)).into_response())
}

/// `GET /api/tenant/users` — `{tenant_id, tenant_name, users}` for the caller's tenant.
pub async fn list_tenant_users_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    let principal = match principal_from_extensions(req.extensions()) {
        Ok(principal) => principal,
        Err(error) => return error.into_response(),
    };
    let auth = state.auth.clone();
    let tenant_id = principal.tenant_id.clone();
    let result = crate::util::blocking(move || {
        let name = auth.tenant_name(&tenant_id)?;
        let users = auth.list_tenant_users(&tenant_id)?;
        Ok((name, users))
    })
    .await;

    match result {
        Ok((tenant_name, users)) => json_ok(json!({
            "tenant_id": principal.tenant_id,
            "tenant_name": tenant_name,
            "users": users,
        })),
        Err(error) => error.into_response(),
    }
}

/// `GET /api/consistency` — tenant consistency report (`HealthResponse` shape).
pub async fn consistency_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    let principal = match principal_from_extensions(req.extensions()) {
        Ok(principal) => principal,
        Err(error) => return error.into_response(),
    };
    // `consistency_report` opens SQLite corpus readers synchronously; keep that off async workers.
    let state_arc = state.0.clone();
    let tenant_id = principal.tenant_id;
    let report = crate::util::blocking(move || {
        Ok(crate::consistency::consistency_report(
            &state_arc, &tenant_id,
        ))
    })
    .await;
    match report {
        Ok((message, report)) => json_ok(json!({
            "status": "ok",
            "message": message,
            "core_logic_report": report,
        })),
        Err(error) => error.into_response(),
    }
}

/// `DELETE /api/corpus` — clear only the caller's tenant corpus artifacts and cache.
pub async fn clear_corpus_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    let principal = match principal_from_extensions(req.extensions()) {
        Ok(principal) => principal,
        Err(error) => return error.into_response(),
    };
    match crate::consistency::clear_tenant_corpus(&state, &principal.tenant_id).await {
        Ok(value) => json_ok(value),
        Err(error) => error.into_response(),
    }
}

const DEFAULT_DECISION_MODEL: &str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16";

/// Decision model label reported by `/api/cluster/status` (`DECISION_MODEL` env or default).
fn decision_model_name() -> String {
    std::env::var("DECISION_MODEL")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_DECISION_MODEL.to_string())
}

fn node_role() -> String {
    std::env::var("NODE_ROLE")
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "hybrid".to_string())
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|value| *value >= 1)
        .unwrap_or(default)
}

/// `GET /api/cluster/status` — runtime architecture, model stack, cache and queue metadata.
/// Never includes API keys, passwords, or internal service URIs.
pub async fn cluster_status_handler(state: State<Arc<AppState>>, req: Request) -> Response {
    let principal = match principal_from_extensions(req.extensions()) {
        Ok(principal) => principal,
        Err(error) => return error.into_response(),
    };

    let neo4j_reachable = state.neo4j.is_reachable().await;
    let neo4j_error = if state.config.neo4j.is_configured() && !neo4j_reachable {
        Some("Neo4j is unreachable.")
    } else {
        None
    };
    let qdrant_url = state.config.qdrant.url.clone();
    let qdrant_reachable = if qdrant_url.is_some() {
        state.qdrant.health().await
    } else {
        false
    };
    let corpus_version = state.corpus_versions.get_async(&principal.tenant_id).await;
    let lookup = |key: &str| {
        std::env::var(key)
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let emb_model = if state.config.embedding.model.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(state.config.embedding.model)
    };
    let emb_public = state.config.embedding.public_info();
    let _ = emb_model;

    json_ok(json!({
        "node_id": crate::util::node_id(),
        "node_role": node_role(),
        "model_profile": crate::config::model_profile(&lookup),
        "models": {
            "llm": {
                "provider": state.llm.provider().as_str(),
                "model": state.llm.model(),
                "configured": state.llm.is_configured(),
                "reasoning_effort": state.config.llm.reasoning_effort,
            },
            "embedding": emb_public,
            "reranker": {
                "configured": state.rerank.is_configured(),
                "model": state.rerank.model(),
            },
            "decision": {
                "configured": state.decision.is_configured(),
                "model": decision_model_name(),
            },
        },
        "cache": state.cache.stats(),
        "corpus_version": corpus_version,
        "job_queue_backend": state.jobs.active_backend(),
        "workers": crate::jobs::active_workers(&state).await,
        "vector_engine": {
            "backend": state.config.compat.vector_backend,
            "engine": "Qdrant",
            "reachable": qdrant_reachable,
            "faiss_hnsw_threshold": env_usize("FAISS_HNSW_THRESHOLD", 5000),
            "embedding_batch_size": state.config.embedding.batch_size,
            "embedding_max_workers": state.config.embedding.max_workers,
        },
        "neo4j": {
            "configured": state.neo4j.is_configured(),
            "reachable": neo4j_reachable,
            "available": neo4j_reachable,
            "error": neo4j_error,
        },
    }))
}

/// CORS layer for `ALLOWED_ORIGINS`.
/// - Empty list: CORS disabled (no CORS headers emitted, same as Python).
/// - Explicit origins only: reflected/listed origins with `allow_credentials=true`.
/// - Any `*` present: `Access-Control-Allow-Origin: *` with credentials **disabled**
///   (never reflects an arbitrary `Origin` together with credentials).
pub fn cors_layer(state: &Arc<AppState>) -> CorsLayer {
    let origins: Vec<HeaderValue> = state
        .config
        .compat
        .allowed_origins
        .iter()
        .filter_map(|raw| HeaderValue::from_str(raw.trim()).ok())
        .collect();

    if origins.is_empty() {
        return CorsLayer::new();
    }

    let has_wildcard = origins
        .iter()
        .any(|value| *value == HeaderValue::from_static("*"));
    if has_wildcard {
        return CorsLayer::new()
            .allow_origin(AllowOrigin::exact(HeaderValue::from_static("*")))
            .allow_credentials(false)
            .allow_methods([
                Method::GET,
                Method::POST,
                Method::PUT,
                Method::DELETE,
                Method::OPTIONS,
            ])
            .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE]);
    }

    CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_credentials(true)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers([header::AUTHORIZATION, header::CONTENT_TYPE])
}

/// Startup hook called from `main.rs` before serving traffic.
/// Applies `disable_rate_limit` from config to pipeline-level rate limiting.
pub fn bootstrap_background(state: &Arc<AppState>) {
    if state.config.compat.disable_rate_limit {
        state.rate_limiter.set_disabled(true);
    }
    // Startup stale-job recovery scan for the Redis backend (Python `job_queue` startup parity).
    if state.jobs.active_backend() == "redis" {
        state.jobs.bind_state(state);
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let jobs = state.jobs.clone();
            handle.spawn(async move {
                let _ = jobs.run_startup_recovery().await;
            });
        }
    }
}

/// Validate JSON request body with standard error mapping (same as `http::read_json`).
pub async fn parse_json_body(
    headers: &HeaderMap,
    body: Body,
    max_bytes: usize,
) -> ApiResult<Value> {
    if media_type(headers) != "application/json" {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json`",
        ));
    }
    let bytes = axum::body::to_bytes(body, max_bytes)
        .await
        .map_err(|_| ApiError::bad_request("Failed to read the request body"))?;
    parse_json_slice(&bytes)
}

/// Resolve the authenticated caller principal from request extensions (works with `http::Caller`).
pub fn principal_from_extensions(ext: &axum::http::Extensions) -> ApiResult<Principal> {
    crate::http::principal_from_extensions(ext)
}

/// Wrap a JSON value into a 200 OK response.
pub fn json_ok(value: Value) -> Response {
    (StatusCode::OK, Json(value)).into_response()
}

#[cfg(test)]
mod rate_key_tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn xff_is_ignored_by_default_and_cannot_be_spoofed_by_non_loopback_clients() {
        let mut headers = HeaderMap::new();
        headers.insert("x-forwarded-for", HeaderValue::from_static("1.1.1.1"));
        let mut ext = axum::http::Extensions::new();
        ext.insert(axum::extract::ConnectInfo(
            "203.0.113.7:5555".parse::<SocketAddr>().unwrap(),
        ));
        assert_eq!(client_rate_key(&headers, &ext, false), "203.0.113.7");
        assert_eq!(client_rate_key(&headers, &ext, true), "203.0.113.7");

        // Default (trust_proxy=false): even a loopback peer's XFF is ignored (slowapi parity).
        ext.insert(axum::extract::ConnectInfo(
            "127.0.0.1:5555".parse::<SocketAddr>().unwrap(),
        ));
        headers.insert(
            "x-forwarded-for",
            HeaderValue::from_static("1.1.1.1, 203.0.113.9"),
        );
        assert_eq!(client_rate_key(&headers, &ext, false), "127.0.0.1");

        // trust_proxy=true + loopback reverse proxy: right-most (proxy-appended) IP wins.
        assert_eq!(client_rate_key(&headers, &ext, true), "203.0.113.9");

        headers.insert("x-forwarded-for", HeaderValue::from_static("garbage"));
        assert_eq!(client_rate_key(&headers, &ext, true), "127.0.0.1");

        let empty_ext = axum::http::Extensions::new();
        assert_eq!(
            client_rate_key(&headers, &empty_ext, true),
            "no-peer-bucket"
        );
        assert_eq!(
            client_rate_key(&headers, &empty_ext, false),
            "no-peer-bucket"
        );
    }
}
