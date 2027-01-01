//! Authentication entry points for external tenant projection (service-key
//! headers & external OIDC JWTs) and the `/api/tenant/sync/*` HTTP handlers.

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::auth::{bearer_token, Principal};
use crate::config::WorkspaceIsolation;
use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use crate::tenant_projection::{
    BulkSyncUsersResult, SyncUserInput, TenantProjectionRow, MAX_SYNC_BATCH_USERS,
};
use crate::util::blocking;

/// Header carrying the service projection key (master or per-tenant key).
pub const HEADER_TENANT_KEY: &str = "X-Byrag-Tenant-Key";
/// Header carrying the external tenant id.
pub const HEADER_TENANT_ID: &str = "X-Tenant-Id";
/// Optional header carrying the external workspace id.
pub const HEADER_WORKSPACE_ID: &str = "X-Workspace-Id";
/// Optional header carrying the external actor user id.
pub const HEADER_ACTOR_USER_ID: &str = "X-Actor-User-Id";

const INVALID_CREDENTIALS: &str = "Could not validate credentials";

/// Request-extension marker recording that the caller authenticated through
/// external tenant projection (a service key or an external OIDC JWT) rather
/// than a native BY_RAG session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProjectionAuth {
    /// Credential kind: `"service_key"` or `"oidc"`.
    pub source: &'static str,
    /// External tenant id asserted by the projection credential, when known
    /// (`X-Tenant-Id` header for service keys, OIDC tenant claim for OIDC JWTs).
    pub external_tenant_id: Option<String>,
}

impl ProjectionAuth {
    /// Source label for `X-Byrag-Tenant-Key` service-key authentication.
    pub const SERVICE_KEY: &'static str = "service_key";
    /// Source label for external OIDC JWT authentication.
    pub const OIDC: &'static str = "oidc";
}

/// Principal resolved by `resolve_projection_principal`, tagged with its auth
/// source when the credential came from external tenant projection (`None` for
/// native BY_RAG HS256 JWTs).
#[derive(Debug)]
pub struct ResolvedPrincipal {
    /// Authenticated caller principal.
    pub principal: Principal,
    /// `Some(ProjectionAuth)` for service-key or external OIDC credentials,
    /// `None` for native BY_RAG JWTs.
    pub projection_auth: Option<ProjectionAuth>,
}

impl ResolvedPrincipal {
    fn projected(
        principal: Principal,
        source: &'static str,
        external_tenant_id: Option<String>,
    ) -> Self {
        Self {
            principal,
            projection_auth: Some(ProjectionAuth {
                source,
                external_tenant_id,
            }),
        }
    }

    fn native(principal: Principal) -> Self {
        Self {
            principal,
            projection_auth: None,
        }
    }
}

/// Routes protected by `require_auth` that carry enterprise projection endpoints.
pub fn protected_sync_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route(
            "/api/tenant/sync/tenants",
            post(sync_tenants_endpoint).get(list_tenants_endpoint),
        )
        .route(
            "/api/tenant/sync/users",
            post(sync_users_endpoint).get(list_users_endpoint),
        )
}

/// Constant-time byte comparison (no early exit on mismatch).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (left, right) in a.iter().zip(b.iter()) {
        diff |= left ^ right;
    }
    diff == 0
}

fn header_raw<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| {
        value
            .to_str()
            .ok()
            .or_else(|| std::str::from_utf8(value.as_bytes()).ok())
    })
}

fn non_empty_header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    header_raw(headers, name)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn parse_bearer(header_value: &str) -> Option<&str> {
    bearer_token(header_value)
}

/// `true` for `/api/tenant/sync` and `/api/tenant/sync/*` routes.
pub fn is_sync_route(path: &str) -> bool {
    path == "/api/tenant/sync" || path.starts_with("/api/tenant/sync/")
}

/// Entry point called by `require_auth` to resolve a [`ResolvedPrincipal`].
///
/// Returns `None` only when no credential or tenant-claim header was presented,
/// allowing `BYRAG_ALLOW_ANON=1` anonymous fallback to run for ordinary routes.
/// Any presented credential — even a malformed one — returns `Some(result)` and
/// fails closed (401 or 403), never falling back to anonymous access.
pub async fn resolve_projection_principal(
    state: &AppState,
    path: &str,
    headers: &HeaderMap,
) -> Option<ApiResult<ResolvedPrincipal>> {
    let sync_route = is_sync_route(path);
    let binding_route = crate::http_binding::is_binding_route(path);
    if headers.contains_key(header::AUTHORIZATION) {
        let header_value = match header_raw(headers, header::AUTHORIZATION.as_str()) {
            Some(value) => value,
            None => return Some(Err(ApiError::unauthorized(INVALID_CREDENTIALS))),
        };
        return Some(resolve_bearer(state, header_value).await);
    }

    if headers.contains_key(HEADER_TENANT_KEY) {
        if sync_route || binding_route {
            let header_ext = non_empty_header(headers, HEADER_TENANT_ID).map(str::to_string);
            return Some(
                resolve_sync_route_service_key(state, headers)
                    .await
                    .map(|principal| {
                        ResolvedPrincipal::projected(
                            principal,
                            ProjectionAuth::SERVICE_KEY,
                            header_ext,
                        )
                    }),
            );
        }
        let header_ext = non_empty_header(headers, HEADER_TENANT_ID).map(str::to_string);
        return Some(
            resolve_service_key_headers(state, headers)
                .await
                .map(|principal| {
                    ResolvedPrincipal::projected(principal, ProjectionAuth::SERVICE_KEY, header_ext)
                }),
        );
    }

    if headers.contains_key(HEADER_TENANT_ID) {
        // `X-Tenant-Id` alone is NEVER trusted — not even when BYRAG_ALLOW_ANON=1.
        return Some(Err(ApiError::unauthorized(
            "X-Tenant-Id requires a valid X-Byrag-Tenant-Key or Bearer token",
        )));
    }

    None
}

async fn resolve_sync_route_service_key(
    state: &AppState,
    headers: &HeaderMap,
) -> ApiResult<Principal> {
    let key = non_empty_header(headers, HEADER_TENANT_KEY)
        .ok_or_else(|| ApiError::unauthorized(INVALID_CREDENTIALS))?;
    let header_tenant = non_empty_header(headers, HEADER_TENANT_ID);

    // On sync routes, authenticate the service key itself (wrong key -> 401; per-tenant
    // key bound to a different X-Tenant-Id header -> 403) WITHOUT requiring the target
    // tenant or X-Actor-User-Id to be active — otherwise admins could not reactivate
    // deactivated tenants or users. Per-request tenant/body/query authorization runs
    // in each sync handler via `resolve_sync_caller` + `ensure_tenant_access_async`.
    match authenticate_service_key(state, key, header_tenant)? {
        ServiceKeyScope::Master => Ok(Principal {
            username: "tenant-sync-master-key".to_string(),
            tenant_id: "tenant-sync-master-key".to_string(),
        }),
        ServiceKeyScope::Bound(bound) => Ok(Principal {
            username: "tenant-sync-scoped-key".to_string(),
            tenant_id: format!("bound:{}", sha256_short(&bound)),
        }),
        ServiceKeyScope::None => Err(ApiError::unauthorized(INVALID_CREDENTIALS)),
    }
}

fn sha256_short(value: &str) -> String {
    crate::tenant_projection::sha256_hex(value)[..16].to_string()
}

async fn resolve_bearer(state: &AppState, header_value: &str) -> ApiResult<ResolvedPrincipal> {
    let token =
        parse_bearer(header_value).ok_or_else(|| ApiError::unauthorized(INVALID_CREDENTIALS))?;

    // 1. Native BY_RAG HS256 JWT (preserves every existing user session).
    match state.auth.authenticate(token) {
        Ok(principal) => return Ok(ResolvedPrincipal::native(principal)),
        Err(ApiError::Forbidden(message)) => return Err(ApiError::forbidden(message)),
        Err(_) => {}
    }

    // 2. External OIDC JWT verified against a configured provider JWKS.
    if state.tenant_oidc.enabled() {
        match state.tenant_oidc.verify_token(token).await {
            Ok(identity) => {
                let store = state.tenant_projection.clone();
                let external_tenant_id = identity.external_tenant_id.clone();
                let principal = blocking(move || {
                    let projection = store.resolve_tenant(
                        &identity.external_tenant_id,
                        identity.workspace_id.as_deref(),
                    )?;
                    store.principal_for_external_user(&projection, Some(&identity.external_user_id))
                })
                .await?;
                let external_tenant_id = Some(external_tenant_id);
                return Ok(ResolvedPrincipal::projected(
                    principal,
                    ProjectionAuth::OIDC,
                    external_tenant_id,
                ));
            }
            Err(error) => return Err(error),
        }
    }

    Err(ApiError::unauthorized(INVALID_CREDENTIALS))
}

/// Identity of a caller authorized to call `/api/tenant/sync/*` endpoints.
#[derive(Debug, Clone)]
pub enum SyncCallerScope {
    /// Platform master projection key (all tenants).
    Master,
    /// Bound to a single `external_tenant_id` via `BYRAG_TENANT_SERVICE_KEYS`.
    PerTenantKey(String),
    /// Authenticated BY_RAG user principal (`Principal` belongs to `internal_tenant_id`).
    Principal(Principal),
}

impl SyncCallerScope {
    /// Verify scope permits acting on `(external_tenant_id, projection_store)`.
    /// Async tenant access check (resolves principal's `tenant_id` against persisted mappings).
    pub async fn ensure_tenant_access_async(
        &self,
        ext_tenant: &str,
        state: &Arc<AppState>,
    ) -> ApiResult<()> {
        match self {
            Self::Master => Ok(()),
            Self::PerTenantKey(bound) => {
                if bound == ext_tenant {
                    Ok(())
                } else {
                    Err(ApiError::forbidden(
                        "Service key is not authorized for this external_tenant_id",
                    ))
                }
            }
            Self::Principal(principal) => {
                if principal.username == crate::auth::ANONYMOUS_TENANT {
                    return Err(ApiError::unauthorized(INVALID_CREDENTIALS));
                }
                let store = state.tenant_projection.clone();
                let target_ext = ext_tenant.to_string();
                let principal_tenant = principal.tenant_id.clone();
                let owns = blocking(move || {
                    let tenants = store.list_tenants(Some(&target_ext))?;
                    Ok(tenants
                        .iter()
                        .any(|row| row.internal_tenant_id == principal_tenant))
                })
                .await?;
                if owns {
                    Ok(())
                } else {
                    Err(ApiError::forbidden("Not authorized to sync this tenant"))
                }
            }
        }
    }
}

/// Resolve the sync caller scope from service-key headers, Bearer JWTs, or
/// `require_auth`'s already-verified `Principal`. Never allows anonymous access.
pub async fn resolve_sync_caller(
    state: &Arc<AppState>,
    headers: &HeaderMap,
    principal: &Principal,
) -> ApiResult<SyncCallerScope> {
    if header_raw(headers, header::AUTHORIZATION.as_str()).is_none() {
        if let Some(raw_key) = non_empty_header(headers, HEADER_TENANT_KEY) {
            return match authenticate_service_key(state, raw_key, None)? {
                ServiceKeyScope::Master => Ok(SyncCallerScope::Master),
                ServiceKeyScope::Bound(ext) => Ok(SyncCallerScope::PerTenantKey(ext)),
                ServiceKeyScope::None => Err(ApiError::unauthorized(INVALID_CREDENTIALS)),
            };
        }
    }

    if principal.username == crate::auth::ANONYMOUS_TENANT {
        return Err(ApiError::unauthorized(INVALID_CREDENTIALS));
    }
    Ok(SyncCallerScope::Principal(principal.clone()))
}

pub(crate) enum ServiceKeyScope {
    Master,
    Bound(String),
    None,
}

pub(crate) fn authenticate_service_key_public(
    state: &AppState,
    presented_key: &str,
    target_tenant: Option<&str>,
) -> ApiResult<ServiceKeyScope> {
    authenticate_service_key(state, presented_key, target_tenant)
}

pub(crate) fn header_tenant_key(headers: &HeaderMap) -> Option<&str> {
    non_empty_header(headers, HEADER_TENANT_KEY)
}

pub(crate) fn is_master_key_direct(state: &AppState, presented_key: &str) -> bool {
    let master = &state.config.projection.master_key;
    !master.is_empty() && constant_time_eq(presented_key.as_bytes(), master.expose().as_bytes())
}

fn authenticate_service_key(
    state: &AppState,
    presented_key: &str,
    target_tenant: Option<&str>,
) -> ApiResult<ServiceKeyScope> {
    let projection_cfg = &state.config.projection;
    let master_configured = !projection_cfg.master_key.is_empty();
    let master_matches = master_configured
        && constant_time_eq(
            presented_key.as_bytes(),
            projection_cfg.master_key.expose().as_bytes(),
        );

    let bound_tenant = projection_cfg
        .service_keys
        .iter()
        .find(|(_, secret)| constant_time_eq(presented_key.as_bytes(), secret.expose().as_bytes()))
        .map(|(tenant, _)| tenant.clone());

    if !master_matches && bound_tenant.is_none() {
        return Err(ApiError::unauthorized(INVALID_CREDENTIALS));
    }

    if let Some(bound) = &bound_tenant {
        if let Some(target) = target_tenant {
            if target != bound.as_str() {
                return Err(ApiError::forbidden(
                    "Service key is bound to a different external_tenant_id",
                ));
            }
        }
    }

    if master_matches {
        Ok(ServiceKeyScope::Master)
    } else if let Some(bound) = bound_tenant {
        Ok(ServiceKeyScope::Bound(bound))
    } else {
        Ok(ServiceKeyScope::None)
    }
}

async fn resolve_service_key_headers(
    state: &AppState,
    headers: &HeaderMap,
) -> ApiResult<Principal> {
    let key = non_empty_header(headers, HEADER_TENANT_KEY)
        .ok_or_else(|| ApiError::unauthorized(INVALID_CREDENTIALS))?;

    let raw_ext_tenant = non_empty_header(headers, HEADER_TENANT_ID).ok_or_else(|| {
        ApiError::unauthorized("X-Tenant-Id header is required for service-key projection")
    })?;
    let ext_tenant = crate::tenant_projection::validate_external_tenant_input(raw_ext_tenant)?;
    let _ = authenticate_service_key(state, key, Some(&ext_tenant))?;

    let workspace_id = match header_raw(headers, HEADER_WORKSPACE_ID) {
        Some(raw) if !raw.trim().is_empty() => Some(raw.trim().to_string()),
        Some(_) => None,
        None => None,
    };
    let actor_user_id = match header_raw(headers, HEADER_ACTOR_USER_ID) {
        Some(raw) if !raw.trim().is_empty() => {
            crate::tenant_oidc::validate_external_id(raw.trim(), "X-Actor-User-Id")?;
            Some(raw.trim().to_string())
        }
        _ => None,
    };

    let store = state.tenant_projection.clone();
    blocking(move || {
        let projection = store.resolve_tenant(&ext_tenant, workspace_id.as_deref())?;
        store.principal_for_external_user(&projection, actor_user_id.as_deref())
    })
    .await
}

// --- /api/tenant/sync/* handlers --------------------------------------------

#[derive(Debug, Deserialize)]
struct SyncTenantBody {
    external_tenant_id: String,
    #[serde(default)]
    workspace_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    workspace_isolation: Option<String>,
    #[serde(default)]
    is_active: Option<bool>,
    /// Optional explicit internal tenant id override (platform master key only).
    #[serde(default)]
    internal_tenant_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SyncUsersBody {
    #[serde(default)]
    external_tenant_id: Option<String>,
    #[serde(default)]
    workspace_id: Option<String>,
    users: Vec<SyncUserInput>,
}

#[derive(Debug, Deserialize)]
struct ListSyncQuery {
    #[serde(default)]
    external_tenant_id: Option<String>,
    #[serde(default)]
    workspace_id: Option<String>,
}

pub(crate) async fn read_json_body<T: serde::de::DeserializeOwned>(
    request: Request,
) -> Result<T, Response> {
    let content_type = request
        .headers()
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
        )
        .into_response());
    }
    let bytes = axum::body::to_bytes(request.into_body(), crate::http::MAX_JSON_BODY_BYTES)
        .await
        .map_err(|err| {
            if crate::http::is_length_limit(&err) {
                ApiError::payload_too_large(format!(
                    "Request body exceeds the {} byte limit",
                    crate::http::MAX_JSON_BODY_BYTES
                ))
                .into_response()
            } else {
                ApiError::bad_request("Failed to read the request body").into_response()
            }
        })?;
    serde_json::from_slice::<T>(&bytes).map_err(|err| {
        if err.is_syntax() || err.is_eof() {
            ApiError::bad_request(format!("Failed to parse the request body as JSON: {err}"))
                .into_response()
        } else {
            ApiError::unprocessable(format!("Invalid request body: {err}")).into_response()
        }
    })
}

fn tenant_json(row: &TenantProjectionRow, created: Option<bool>) -> Value {
    let mut value = json!({
        "external_tenant_id": row.external_tenant_id,
        "workspace_id": if row.external_workspace_id.is_empty() { Value::Null } else { json!(row.external_workspace_id) },
        "external_workspace_id": row.external_workspace_id,
        "internal_tenant_id": row.internal_tenant_id,
        "display_name": row.display_name,
        "workspace_isolation": row.workspace_isolation,
        "is_active": row.is_active,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    });
    if let (Some(flag), Some(obj)) = (created, value.as_object_mut()) {
        obj.insert("created".to_string(), json!(flag));
    }
    value
}

async fn sync_tenants_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match sync_tenants_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn sync_tenants_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let principal = crate::http::principal_from_extensions(request.extensions())?;
    let scope = resolve_sync_caller(&state, request.headers(), &principal).await?;
    let body: SyncTenantBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };

    let ext_tenant =
        crate::tenant_projection::validate_external_tenant_input(&body.external_tenant_id)?;
    scope
        .ensure_tenant_access_async(&ext_tenant, &state)
        .await?;

    let isolation = match body
        .workspace_isolation
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        None => None,
        Some("separate") => Some(WorkspaceIsolation::Separate),
        Some("shared") => Some(WorkspaceIsolation::Shared),
        Some(other) => {
            return Err(ApiError::unprocessable(format!(
                "workspace_isolation must be 'separate' or 'shared' (got '{other}')"
            )));
        }
    };

    let explicit_internal = match body
        .internal_tenant_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(custom) => {
            if !matches!(scope, SyncCallerScope::Master) {
                return Err(ApiError::forbidden(
                    "Only the platform master key may set an explicit internal_tenant_id override.",
                ));
            }
            Some(custom.to_string())
        }
        None => None,
    };

    let store = state.tenant_projection.clone();
    let (row, created) = blocking(move || {
        store.upsert_tenant(
            &ext_tenant,
            body.workspace_id.as_deref(),
            body.name.as_deref(),
            isolation,
            body.is_active,
            explicit_internal.as_deref(),
        )
    })
    .await?;

    Ok((StatusCode::OK, Json(tenant_json(&row, Some(created)))).into_response())
}

async fn list_tenants_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match list_tenants_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn list_tenants_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let principal = crate::http::principal_from_extensions(request.extensions())?;
    let scope = resolve_sync_caller(&state, request.headers(), &principal).await?;
    let query: ListSyncQuery = parse_query(request.uri().query())?;

    let store = state.tenant_projection.clone();
    let rows = blocking(move || store.list_tenants(None)).await?;

    let filtered: Vec<Value> = match &scope {
        SyncCallerScope::Master => rows
            .iter()
            .filter(|row| {
                query
                    .external_tenant_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .is_none_or(|wanted| row.external_tenant_id == wanted)
            })
            .map(|row| tenant_json(row, None))
            .collect(),
        SyncCallerScope::PerTenantKey(bound) => rows
            .iter()
            .filter(|row| row.external_tenant_id == *bound)
            .map(|row| tenant_json(row, None))
            .collect(),
        SyncCallerScope::Principal(principal) => rows
            .iter()
            .filter(|row| row.internal_tenant_id == principal.tenant_id)
            .filter(|row| {
                query
                    .external_tenant_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .is_none_or(|wanted| row.external_tenant_id == wanted)
            })
            .map(|row| tenant_json(row, None))
            .collect(),
    };

    Ok(Json(json!({ "tenants": filtered })).into_response())
}

async fn sync_users_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match sync_users_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn sync_users_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let principal = crate::http::principal_from_extensions(request.extensions())?;
    let scope = resolve_sync_caller(&state, request.headers(), &principal).await?;
    let body: SyncUsersBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };

    if body.users.len() > MAX_SYNC_BATCH_USERS {
        return Err(ApiError::unprocessable(format!(
            "users batch must contain at most {MAX_SYNC_BATCH_USERS} items (got {}).",
            body.users.len()
        )));
    }
    if body.users.is_empty() {
        return Err(ApiError::unprocessable("users batch must not be empty."));
    }

    let ext_tenant = resolve_target_tenant_for_caller(&scope, body.external_tenant_id.as_deref())?;
    scope
        .ensure_tenant_access_async(&ext_tenant, &state)
        .await?;

    let tenant_wide = body
        .workspace_id
        .as_deref()
        .map(str::trim)
        .is_none_or(str::is_empty);

    let store = state.tenant_projection.clone();
    let result: BulkSyncUsersResult =
        blocking(move || store.sync_users(&ext_tenant, body.workspace_id.as_deref(), &body.users))
            .await?;

    let mut value = json!(result);
    if let Some(obj) = value.as_object_mut() {
        obj.insert("propagated_tenant_wide".to_string(), json!(tenant_wide));
    }
    Ok(Json(value).into_response())
}

async fn list_users_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match list_users_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn list_users_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let principal = crate::http::principal_from_extensions(request.extensions())?;
    let scope = resolve_sync_caller(&state, request.headers(), &principal).await?;
    let query: ListSyncQuery = parse_query(request.uri().query())?;

    let ext_tenant = resolve_target_tenant_for_caller(&scope, query.external_tenant_id.as_deref())?;
    scope
        .ensure_tenant_access_async(&ext_tenant, &state)
        .await?;

    let workspace_id = query.workspace_id.clone();
    let store = state.tenant_projection.clone();
    let ext_for_query = ext_tenant.clone();
    let (internal_ids, mappings) =
        blocking(move || store.list_users(&ext_for_query, workspace_id.as_deref())).await?;

    let users: Vec<Value> = mappings
        .iter()
        .map(|row| {
            json!({
                "external_user_id": row.external_user_id,
                "internal_tenant_id": row.internal_tenant_id,
                "local_username": row.local_username,
                "is_active": row.is_active,
                "role": row.role,
                "created_at": row.created_at,
                "updated_at": row.updated_at,
            })
        })
        .collect();

    Ok(Json(json!({
        "external_tenant_id": ext_tenant,
        "internal_tenant_id": if internal_ids.len() == 1 { json!(internal_ids[0]) } else { json!(internal_ids) },
        "internal_tenant_ids": internal_ids,
        "users": users,
    }))
    .into_response())
}

fn resolve_target_tenant_for_caller(
    scope: &SyncCallerScope,
    requested: Option<&str>,
) -> ApiResult<String> {
    let cleaned = requested.map(str::trim).filter(|value| !value.is_empty());
    match scope {
        SyncCallerScope::Master | SyncCallerScope::Principal(_) => {
            let raw = cleaned.ok_or_else(|| {
                ApiError::bad_request("external_tenant_id is required for this credential.")
            })?;
            crate::tenant_projection::validate_external_tenant_input(raw)
        }
        SyncCallerScope::PerTenantKey(bound) => match cleaned {
            Some(target) if target != bound.as_str() => Err(ApiError::forbidden(
                "Service key cannot act on a different external_tenant_id",
            )),
            _ => Ok(bound.clone()),
        },
    }
}

fn parse_query<T: serde::de::DeserializeOwned>(query: Option<&str>) -> ApiResult<T> {
    let pairs: Vec<(String, String)> = query
        .unwrap_or("")
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            (percent_decode(key), percent_decode(value))
        })
        .collect();
    let map: serde_json::Map<String, Value> = pairs
        .into_iter()
        .map(|(k, v)| (k, Value::String(v)))
        .collect();
    serde_json::from_value(Value::Object(map))
        .map_err(|err| ApiError::unprocessable(format!("Invalid query parameters: {err}")))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'%' if index + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
                match hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                    Some(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    None => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            other => {
                out.push(other);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Re-export helper used by tests to verify secret debug redaction.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Secret;

    #[test]
    fn constant_time_eq_matches_only_identical_bytes() {
        assert!(constant_time_eq(b"secret-key", b"secret-key"));
        assert!(!constant_time_eq(b"secret-key", b"secret-keY"));
        assert!(!constant_time_eq(b"short", b"shorter"));
    }

    #[test]
    fn percent_decoding_handles_email_addresses() {
        assert_eq!(
            percent_decode("alice.chen%40corp.com"),
            "alice.chen@corp.com"
        );
        assert_eq!(percent_decode("user.123"), "user.123");
    }

    #[test]
    fn secrets_are_redacted_in_debug_output() {
        let s = Secret::new("super-secret-projection-key");
        assert!(!format!("{s:?}").contains("super-secret"));
        assert_eq!(format!("{s}"), "<redacted>");
    }

    #[test]
    fn sync_caller_principal_scope_does_not_bypass_keys() {
        let scope = SyncCallerScope::PerTenantKey("tenant-a".to_string());
        assert!(resolve_target_tenant_for_caller(&scope, Some("tenant-b")).is_err());
        assert_eq!(
            resolve_target_tenant_for_caller(&scope, None).unwrap(),
            "tenant-a".to_string()
        );
    }
}
