//! HTTP handlers for explicit corpus binding (`/api/tenant/bindings*`):
//! - Feature A: platform master-key binding (`POST/GET /api/tenant/bindings`,
//!   `POST /api/tenant/bindings/unbind`, `DELETE /api/tenant/bindings`).
//! - Feature B: native one-time invite binding (`POST/GET /api/tenant/bindings/invites`,
//!   `POST /api/tenant/bindings/invites/revoke`, `POST /api/tenant/bindings/redeem`).

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::json;

use crate::auth::ANONYMOUS_TENANT;
use crate::error::{ApiError, ApiResult};
use crate::http::principal_from_extensions;
use crate::http_projection::{
    authenticate_service_key_public, header_tenant_key, is_master_key_direct, read_json_body,
    ProjectionAuth, ServiceKeyScope, HEADER_TENANT_KEY,
};
use crate::state::AppState;
use crate::tenant_projection::TenantProjectionRow;
use crate::util::blocking;

const MASTER_REQUIRED_MESSAGE: &str =
    "Only the platform master projection key may perform this operation.";
const NATIVE_REQUIRED_MESSAGE: &str =
    "A native BY_RAG user JWT (Authorization: Bearer) is required for this endpoint.";
const REDEEM_RATE_LIMIT_PER_MINUTE: u32 = 30;

/// Routes protected by `require_auth` for explicit corpus binding.
pub fn protected_binding_routes() -> Router<Arc<AppState>> {
    Router::new()
        .route(
            "/api/tenant/bindings",
            post(create_binding_endpoint)
                .get(list_bindings_endpoint)
                .delete(delete_binding_endpoint),
        )
        .route("/api/tenant/bindings/unbind", post(unbind_binding_endpoint))
        .route(
            "/api/tenant/bindings/invites",
            post(create_invite_endpoint).get(list_invites_endpoint),
        )
        .route(
            "/api/tenant/bindings/invites/revoke",
            post(revoke_invite_endpoint),
        )
        .route("/api/tenant/bindings/redeem", post(redeem_invite_endpoint))
}

/// `true` for `/api/tenant/bindings` and `/api/tenant/bindings/*`.
/// Binding routes NEVER allow `BYRAG_ALLOW_ANON=1` anonymous fallback.
pub fn is_binding_route(path: &str) -> bool {
    let trimmed = path.trim_end_matches('/');
    trimmed == "/api/tenant/bindings" || trimmed.starts_with("/api/tenant/bindings/")
}

/// `true` when `/api/tenant/bindings/redeem` may run through `require_auth`
/// without credentials because the server has no master projection key configured
/// (the 256-bit single-use invite token is then the capability secret).
pub fn is_keyless_redeem_candidate(path: &str, state: &AppState, headers: &HeaderMap) -> bool {
    path.trim_end_matches('/') == "/api/tenant/bindings/redeem"
        && state.config.projection.master_key.is_empty()
        && !headers.contains_key(header::AUTHORIZATION)
        && !headers.contains_key(HEADER_TENANT_KEY)
}

// --- Caller authentication helpers ------------------------------------------

fn ensure_master_caller(state: &AppState, headers: &HeaderMap) -> ApiResult<()> {
    if headers.contains_key(header::AUTHORIZATION) {
        return Err(ApiError::forbidden(MASTER_REQUIRED_MESSAGE));
    }
    let key = header_tenant_key(headers)
        .ok_or_else(|| ApiError::unauthorized("Could not validate credentials"))?;
    match authenticate_service_key_public(state, key, None)? {
        ServiceKeyScope::Master if is_master_key_direct(state, key) => Ok(()),
        ServiceKeyScope::Master | ServiceKeyScope::Bound(_) => {
            Err(ApiError::forbidden(MASTER_REQUIRED_MESSAGE))
        }
        ServiceKeyScope::None => Err(ApiError::unauthorized("Could not validate credentials")),
    }
}

/// Extract owned caller facts synchronously so no `&Request` borrow crosses `.await`.
fn native_caller_parts(request: &Request) -> (bool, ApiResult<crate::auth::Principal>) {
    let is_projected = request.extensions().get::<ProjectionAuth>().is_some()
        || request.headers().contains_key(HEADER_TENANT_KEY);
    (
        is_projected,
        principal_from_extensions(request.extensions()),
    )
}

/// Resolve a native BY_RAG user caller: rejects `ProjectionAuth` callers, service
/// keys, anonymous users, inactive `users` rows, and tenant-mismatched users.
async fn check_native_principal(
    state: &Arc<AppState>,
    is_projected: bool,
    principal_result: ApiResult<crate::auth::Principal>,
) -> ApiResult<(String, String)> {
    if is_projected {
        return Err(ApiError::forbidden(NATIVE_REQUIRED_MESSAGE));
    }
    let principal = principal_result?;
    if principal.username == ANONYMOUS_TENANT {
        return Err(ApiError::unauthorized("Could not validate credentials"));
    }
    let auth = state.auth.clone();
    let username = principal.username.clone();
    let user = blocking(move || auth.user_public(&username)).await?;
    if !user.is_active {
        return Err(ApiError::forbidden("Inactive user"));
    }
    if user.tenant_id != principal.tenant_id {
        return Err(ApiError::forbidden(NATIVE_REQUIRED_MESSAGE));
    }
    Ok((user.username, user.tenant_id))
}

fn binding_response(
    row: &TenantProjectionRow,
    kind: &str,
    created: Option<bool>,
    status: axum::http::StatusCode,
) -> Response {
    let mut body = json!({
        "external_tenant_id": row.external_tenant_id,
        "internal_tenant_id": row.internal_tenant_id,
        "binding_kind": kind,
        "bound": true,
        "is_active": row.is_active,
    });
    if let (Some(flag), Some(obj)) = (created, body.as_object_mut()) {
        obj.insert("created".to_string(), json!(flag));
    }
    (status, Json(body)).into_response()
}

// --- Feature A: master-key binding endpoints ---------------------------------

#[derive(Debug, Deserialize)]
struct CreateBindingBody {
    external_tenant_id: String,
    internal_tenant_id: String,
    #[serde(default)]
    #[allow(dead_code)]
    workspace_id: Option<String>,
}

async fn create_binding_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match create_binding_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn create_binding_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    ensure_master_caller(&state, request.headers())?;
    let body: CreateBindingBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };

    let store = state.tenant_projection.clone();
    let (row, created) = blocking(move || {
        store.create_master_binding(&body.external_tenant_id, &body.internal_tenant_id)
    })
    .await?;
    let status = if created {
        axum::http::StatusCode::CREATED
    } else {
        axum::http::StatusCode::OK
    };
    Ok(binding_response(&row, "master", Some(created), status))
}

async fn list_bindings_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    if let Err(error) = ensure_master_caller(&state, request.headers()) {
        return error.into_response();
    }
    let store = state.tenant_projection.clone();
    match blocking(move || store.list_bindings()).await {
        Ok(bindings) => Json(json!({ "bindings": bindings })).into_response(),
        Err(error) => error.into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct UnbindQuery {
    #[serde(default)]
    external_tenant_id: Option<String>,
}

async fn delete_binding_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    if let Err(error) = ensure_master_caller(&state, request.headers()) {
        return error.into_response();
    }
    let query = match parse_query(request.uri().query()) {
        Ok(query) => query,
        Err(error) => return error.into_response(),
    };
    let Some(ext) = query
        .external_tenant_id
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
    else {
        return ApiError::bad_request("external_tenant_id query parameter is required.")
            .into_response();
    };
    do_unbind_master(&state, &ext).await
}

#[derive(Debug, Deserialize)]
struct UnbindBody {
    external_tenant_id: String,
}

async fn unbind_binding_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match unbind_binding_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn unbind_binding_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let has_authz = request.headers().contains_key(header::AUTHORIZATION);
    let (is_proj, principal_res) = native_caller_parts(&request);
    let native_caller = if has_authz {
        let (_username, internal_tenant_id) =
            check_native_principal(&state, is_proj, principal_res).await?;
        Some(internal_tenant_id)
    } else {
        ensure_master_caller(&state, request.headers())?;
        None
    };
    let body: UnbindBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };
    let store = state.tenant_projection.clone();
    let ext = body.external_tenant_id.clone();
    let caller_tenant = native_caller.clone();
    let unbound_internal =
        blocking(move || store.unbind(&body.external_tenant_id, caller_tenant.as_deref())).await?;

    Ok(Json(json!({
        "external_tenant_id": ext,
        "internal_tenant_id": unbound_internal,
        "bound": false,
        "unbound": true,
    }))
    .into_response())
}

async fn do_unbind_master(state: &Arc<AppState>, ext: &str) -> Response {
    let store = state.tenant_projection.clone();
    let ext_owned = ext.to_string();
    match blocking(move || store.unbind(&ext_owned, None)).await {
        Ok(unbound_internal) => Json(json!({
            "external_tenant_id": ext,
            "internal_tenant_id": unbound_internal,
            "bound": false,
            "unbound": true,
        }))
        .into_response(),
        Err(error) => error.into_response(),
    }
}

// --- Feature B: invite endpoints ---------------------------------------------

#[derive(Debug, Deserialize)]
struct CreateInviteBody {
    #[serde(default)]
    expires_in_secs: Option<i64>,
    #[serde(default)]
    external_tenant_id: Option<String>,
}

async fn create_invite_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match create_invite_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn create_invite_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let (is_proj, principal_res) = native_caller_parts(&request);
    let (username, internal_tenant_id) =
        check_native_principal(&state, is_proj, principal_res).await?;
    let body: CreateInviteBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };
    let store = state.tenant_projection.clone();
    let invite = blocking(move || {
        store.create_invite(
            &internal_tenant_id,
            &username,
            body.expires_in_secs,
            body.external_tenant_id.as_deref(),
        )
    })
    .await?;

    Ok((
        axum::http::StatusCode::CREATED,
        Json(json!({
            "invite_token": invite.invite_token,
            "expires_at": invite.expires_at,
            "internal_tenant_id": invite.internal_tenant_id,
            "external_tenant_id": invite.external_tenant_id,
        })),
    )
        .into_response())
}

async fn list_invites_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    let (is_proj, principal_res) = native_caller_parts(&request);
    let (_username, internal_tenant_id) =
        match check_native_principal(&state, is_proj, principal_res).await {
            Ok(ids) => ids,
            Err(error) => return error.into_response(),
        };
    let store = state.tenant_projection.clone();
    match blocking(move || store.list_invites(&internal_tenant_id)).await {
        Ok(invites) => Json(json!({ "invites": invites })).into_response(),
        Err(error) => error.into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct RevokeInviteBody {
    id: i64,
}

async fn revoke_invite_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match revoke_invite_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn revoke_invite_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let (is_proj, principal_res) = native_caller_parts(&request);
    let (_username, internal_tenant_id) =
        check_native_principal(&state, is_proj, principal_res).await?;
    let body: RevokeInviteBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };
    let store = state.tenant_projection.clone();
    let meta = blocking(move || store.revoke_invite(body.id, &internal_tenant_id)).await?;
    Ok(Json(json!(meta)).into_response())
}

#[derive(Debug, Deserialize)]
struct RedeemInviteBody {
    invite_token: String,
    external_tenant_id: String,
}

async fn redeem_invite_endpoint(State(state): State<Arc<AppState>>, request: Request) -> Response {
    match redeem_invite_inner(state, request).await {
        Ok(response) => response,
        Err(error) => error.into_response(),
    }
}

async fn redeem_invite_inner(state: Arc<AppState>, request: Request) -> ApiResult<Response> {
    let headers = request.headers().clone();
    let projection_marker = request.extensions().get::<ProjectionAuth>().cloned();

    // Native BY_RAG Bearer JWT is the issuer side and can never redeem invites.
    if headers.contains_key(header::AUTHORIZATION) {
        let is_external_oidc = projection_marker
            .as_ref()
            .is_some_and(|m| m.source == ProjectionAuth::OIDC);
        if !is_external_oidc {
            return Err(ApiError::forbidden(
                "Native BY_RAG JWT credentials cannot redeem corpus invites.",
            ));
        }
    }
    let body: RedeemInviteBody = match read_json_body(request).await {
        Ok(body) => body,
        Err(response) => return Ok(response),
    };

    // Rate-limit redeem attempts (keyed by target external tenant, never by token).
    state.rate_limiter.check_key(
        "tenant_binding_redeem",
        body.external_tenant_id.trim(),
        REDEEM_RATE_LIMIT_PER_MINUTE,
    )?;

    if headers.contains_key(header::AUTHORIZATION) {
        // External OIDC JWT caller (marker guaranteed above): resolved external tenant must match.
        let oidc_ext = projection_marker
            .and_then(|m| m.external_tenant_id)
            .ok_or_else(|| ApiError::forbidden("OIDC token lacks external tenant identity."))?;
        if oidc_ext != body.external_tenant_id.trim() {
            return Err(ApiError::forbidden(
                "OIDC credential is bound to a different external tenant.",
            ));
        }
    } else if let Some(key) = header_tenant_key(&headers) {
        // Service-key caller: master key for any tenant, per-tenant key only for its bound tenant.
        match authenticate_service_key_public(&state, key, Some(body.external_tenant_id.trim()))? {
            ServiceKeyScope::Master if is_master_key_direct(&state, key) => {}
            ServiceKeyScope::Bound(bound) if bound == body.external_tenant_id.trim() => {}
            ServiceKeyScope::Master | ServiceKeyScope::Bound(_) => {
                return Err(ApiError::forbidden(
                    "Service key is not authorized to redeem an invite for this external_tenant_id.",
                ));
            }
            ServiceKeyScope::None => {
                return Err(ApiError::unauthorized("Could not validate credentials"));
            }
        }
    } else if !state.config.projection.master_key.is_empty() {
        // Master key configured -> anonymous/token-only redeem is forbidden.
        return Err(ApiError::unauthorized(
            "A valid projection credential is required to redeem an invite.",
        ));
    }
    // Otherwise: BYRAG_TENANT_PROJECTION_KEY is unset and no key header was supplied —
    // the high-entropy (256-bit) single-use invite token itself is the capability secret.

    let store = state.tenant_projection.clone();
    let row =
        blocking(move || store.redeem_invite(&body.invite_token, &body.external_tenant_id)).await?;

    Ok(binding_response(
        &row,
        "invite",
        None,
        axum::http::StatusCode::OK,
    ))
}

// --- Small shared helpers -----------------------------------------------------

fn parse_query(query: Option<&str>) -> ApiResult<UnbindQuery> {
    let mut ext = None;
    for pair in query.unwrap_or("").split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let key = percent_decode(k);
        if key == "external_tenant_id" {
            ext = Some(percent_decode(v));
        }
    }
    Ok(UnbindQuery {
        external_tenant_id: ext,
    })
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
