//! Per-request authenticated caller identity and scope policy.
//!
//! Two ways a caller reaches the adapter:
//!
//! * **Env-configured (stdio, or HTTP without identity headers)** — scope
//!   defaults come from [`Config`]. Tool-argument `actor_role` is never
//!   forwarded to `byrag-mem` (the configured `BYRAG_MCP_ACTOR_ROLE` is used);
//!   `tenant_id` / `workspace_id` / `actor_user_id` argument overrides are
//!   honored only when `Config::allow_actor_override` is true.
//! * **Per-request verified (HTTP only)** — the HTTP transport verifies a
//!   per-tenant `X-Byrag-Tenant-Key` (`BYRAG_MCP_TENANT_SERVICE_KEYS` or the
//!   master `BYRAG_MCP_RAG_PROJECTION_KEY`) or a `Authorization: Bearer` user
//!   JWT against `byrag-rag` `/api/me`. Once verified, the verified `tenant_id`
//!   and identity win over any tool argument and `actor_role` sent to
//!   `byrag-mem` is always `"user"`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::header::HeaderMap;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::Config;
use crate::upstream::{Upstream, UpstreamError};

/// Header carrying a tenant service/projection key into MCP HTTP or `byrag-rag`.
pub const TENANT_KEY_HEADER: &str = "x-byrag-tenant-key";
/// Header carrying the external tenant id.
pub const TENANT_ID_HEADER: &str = "x-tenant-id";
/// Header carrying the external workspace id.
pub const WORKSPACE_ID_HEADER: &str = "x-workspace-id";
/// Header carrying the external actor user id.
pub const ACTOR_USER_ID_HEADER: &str = "x-actor-user-id";
/// Header carrying a BY_RAG user JWT on MCP HTTP.
pub const AUTHORIZATION_HEADER: &str = "authorization";

/// TTL of cached `byrag-rag` `/api/me` lookups for Bearer callers.
const JWT_CACHE_TTL: Duration = Duration::from_secs(20);
/// Maximum cached Bearer identities.
const JWT_CACHE_CAPACITY: usize = 1024;

/// RAG upstream authentication for one call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RagAuth {
    /// Use `config.rag_jwt` (`Authorization: Bearer`), when configured.
    ConfigJwt,
    /// Per-caller `Authorization: Bearer <token>` forwarded to `byrag-rag`.
    Bearer(String),
    /// Tenant projection headers; no `Authorization` header is sent.
    Projection {
        /// `X-Byrag-Tenant-Key`.
        key: String,
        /// `X-Tenant-Id`.
        tenant_id: String,
        /// Optional `X-Workspace-Id`.
        workspace_id: Option<String>,
        /// Optional `X-Actor-User-Id`.
        actor_user_id: Option<String>,
    },
}

/// Why a per-request authentication attempt failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthFailure {
    /// HTTP status to answer (`401` or `403`).
    pub status: u16,
    /// Safe human-readable message (never contains credentials).
    pub message: String,
}

impl AuthFailure {
    fn unauthorized(message: &str) -> Self {
        Self {
            status: 401,
            message: message.to_string(),
        }
    }

    fn forbidden(message: &str) -> Self {
        Self {
            status: 403,
            message: message.to_string(),
        }
    }
}

/// How the caller's identity was established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdentitySource {
    /// No per-request identity headers: configured environment defaults apply.
    ConfigDefault,
    /// Verified `X-Byrag-Tenant-Key` (bound to `verified_tenant`).
    TenantKey {
        /// Verified external tenant id.
        tenant_id: String,
        /// Key presented by the caller (used to project to `byrag-rag` if set).
        presented_key: String,
        /// Whether `presented_key` is a key `byrag-rag` itself can verify
        /// (i.e. equals `config.rag_projection_key`), else projection uses
        /// `config.rag_projection_key` when configured.
        is_master_projection_key: bool,
    },
    /// Verified `Authorization: Bearer` token resolved via `byrag-rag` `/api/me`.
    BearerJwt {
        /// The verified bearer token.
        token: String,
        /// Tenant resolved from `byrag-rag` `/api/me`.
        tenant_id: String,
        /// Username resolved from `byrag-rag` `/api/me` (becomes `actor_user_id`).
        username: String,
    },
}

/// Resolved caller context for one MCP request.
#[derive(Debug, Clone)]
pub struct CallerContext {
    /// How identity was established.
    pub source: IdentitySource,
    /// Configured default tenant.
    pub default_tenant_id: String,
    /// Configured default workspace.
    pub default_workspace_id: String,
    /// Configured default actor user id.
    pub default_actor_user_id: Option<String>,
    /// Configured actor role (never overridden by tool arguments).
    pub configured_actor_role: String,
    /// Header `X-Workspace-Id` for verified callers, when sent.
    pub header_workspace_id: Option<String>,
    /// Header `X-Actor-User-Id` for verified callers, when sent.
    pub header_actor_user_id: Option<String>,
    /// Whether unverified callers may override scope via tool arguments.
    pub allow_scope_override: bool,
}

impl CallerContext {
    /// Context for env-configured mode (stdio, or HTTP without identity headers).
    pub fn from_config(config: &Config) -> Self {
        Self {
            source: IdentitySource::ConfigDefault,
            default_tenant_id: config.tenant_id.clone(),
            default_workspace_id: config.workspace_id.clone(),
            default_actor_user_id: config.actor_user_id.clone(),
            configured_actor_role: safe_config_role(&config.actor_role),
            header_workspace_id: None,
            header_actor_user_id: None,
            allow_scope_override: config.allow_actor_override,
        }
    }

    /// Build a context for env-configured mode, overriding the override flag
    /// (used when `Config` came from `from_env` with stdio defaults).
    pub fn with_scope_override(mut self, allow: bool) -> Self {
        self.allow_scope_override = allow;
        self
    }

    /// `true` when the caller identity was verified per HTTP request.
    pub fn is_verified(&self) -> bool {
        !matches!(self.source, IdentitySource::ConfigDefault)
    }

    /// Effective tenant for `memory_*` tools: verified tenant when present,
    /// else argument (only when `allow_scope_override`), else config default.
    pub fn tenant_id(&self, args: &Value) -> String {
        if let Some(tenant) = self.verified_tenant() {
            return tenant.to_string();
        }
        if self.allow_scope_override {
            if let Some(arg) = non_blank_arg(args, "tenant_id") {
                return arg;
            }
        }
        self.default_tenant_id.clone()
    }

    /// Effective tenant for `context_pack`: verified tenant when present, else
    /// configured `BYRAG_MCP_TENANT_ID`. Tool-arg `tenant_id` is NEVER honored
    /// by `context_pack` so a caller can never redirect memory or documents.
    pub fn context_pack_tenant_id(&self) -> String {
        self.verified_tenant()
            .map(str::to_string)
            .unwrap_or_else(|| self.default_tenant_id.clone())
    }

    /// Effective workspace for `memory_*` tools.
    pub fn workspace_id(&self, args: &Value) -> String {
        if let Some(ws) = &self.header_workspace_id {
            return ws.clone();
        }
        if self.allow_scope_override {
            if let Some(ws) = non_blank_arg(args, "workspace_id") {
                return ws;
            }
        }
        self.default_workspace_id.clone()
    }

    /// Effective workspace for `context_pack` (shared by memory and documents):
    /// header `X-Workspace-Id` first, then validated `workspace_id` argument,
    /// then configured default.
    pub fn context_pack_workspace_id(&self, args: &Value) -> Result<String, String> {
        if let Some(ws) = &self.header_workspace_id {
            return Ok(ws.clone());
        }
        if args.get("workspace_id").is_some_and(|v| !v.is_null()) {
            let ws = non_blank_arg(args, "workspace_id").ok_or_else(|| {
                "`workspace_id` must be a non-blank string when provided".to_string()
            })?;
            if ws.chars().count() > 200 || ws.chars().any(char::is_control) {
                return Err(
                    "`workspace_id` must be <= 200 characters and contain no control characters"
                        .to_string(),
                );
            }
            return Ok(ws);
        }
        Ok(self.default_workspace_id.clone())
    }

    /// Effective `actor_user_id` for `memory_*` tools.
    pub fn actor_user_id(&self, args: &Value) -> Option<String> {
        match &self.source {
            IdentitySource::BearerJwt { username, .. } => Some(username.clone()),
            IdentitySource::TenantKey { .. } => self
                .header_actor_user_id
                .clone()
                .or_else(|| self.tool_actor(args)),
            IdentitySource::ConfigDefault => self.tool_actor(args),
        }
    }

    /// Effective `actor_user_id` for `context_pack`.
    pub fn context_pack_actor_user_id(&self, args: &Value) -> Option<String> {
        self.actor_user_id(args)
    }

    fn tool_actor(&self, args: &Value) -> Option<String> {
        if self.allow_scope_override {
            non_blank_arg(args, "actor_user_id").or_else(|| self.default_actor_user_id.clone())
        } else {
            self.default_actor_user_id.clone()
        }
    }

    /// Effective `actor_role` sent to `byrag-mem`: `"user"` for every verified
    /// HTTP caller; the env-configured role for env-configured mode. Never read
    /// from tool arguments.
    pub fn actor_role(&self) -> String {
        if self.is_verified() {
            "user".to_string()
        } else {
            self.configured_actor_role.clone()
        }
    }

    /// `byrag-rag` authentication and resolved `(tenant_id, workspace_id, actor_user_id)`
    /// for `context_pack`, guaranteeing BOTH backends receive the same tenant
    /// and workspace and never mix tenants.
    pub fn resolve_context_scope(
        &self,
        args: &Value,
        config: &Config,
    ) -> Result<ContextScope, AuthFailure> {
        let tenant_id = self.context_pack_tenant_id();
        let workspace_id = self
            .context_pack_workspace_id(args)
            .map_err(|message| AuthFailure {
                status: 422,
                message,
            })?;
        let actor_user_id = self.context_pack_actor_user_id(args);
        let actor_role = self.actor_role();
        let _ = actor_role;

        let rag_auth = match &self.source {
            IdentitySource::TenantKey {
                tenant_id: verified_tenant,
                presented_key,
                is_master_projection_key,
            } => {
                let key = if *is_master_projection_key {
                    presented_key.clone()
                } else if let Some(master) = &config.rag_projection_key {
                    master.clone()
                } else {
                    presented_key.clone()
                };
                RagAuth::Projection {
                    key,
                    tenant_id: verified_tenant.clone(),
                    workspace_id: Some(workspace_id.clone()),
                    actor_user_id: actor_user_id.clone(),
                }
            }
            IdentitySource::BearerJwt { token, .. } => RagAuth::Bearer(token.clone()),
            IdentitySource::ConfigDefault => match &config.rag_projection_key {
                Some(key) => RagAuth::Projection {
                    key: key.clone(),
                    tenant_id: tenant_id.clone(),
                    workspace_id: Some(workspace_id.clone()),
                    actor_user_id: actor_user_id.clone(),
                },
                None => RagAuth::ConfigJwt,
            },
        };

        Ok(ContextScope {
            tenant_id,
            workspace_id,
            actor_user_id,
            rag_auth,
        })
    }

    fn verified_tenant(&self) -> Option<&str> {
        match &self.source {
            IdentitySource::TenantKey { tenant_id, .. }
            | IdentitySource::BearerJwt { tenant_id, .. } => Some(tenant_id.as_str()),
            IdentitySource::ConfigDefault => None,
        }
    }
}

/// Resolved `(tenant, workspace, actor)` + RAG credential for `context_pack`.
#[derive(Debug, Clone)]
pub struct ContextScope {
    /// External tenant id shared by memory and documents.
    pub tenant_id: String,
    /// External workspace id shared by memory and (projected) documents.
    pub workspace_id: String,
    /// Effective actor user id.
    pub actor_user_id: Option<String>,
    /// How the RAG `/api/retrieve` request is authenticated.
    pub rag_auth: RagAuth,
}

/// Bounded TTL cache for `/api/me` results keyed by token SHA-256 digest.
#[derive(Debug, Default)]
pub struct JwtIdentityCache {
    entries: Mutex<HashMap<[u8; 32], CachedIdentity>>,
}

#[derive(Debug, Clone)]
struct CachedIdentity {
    tenant_id: String,
    username: String,
    expires_at: Instant,
}

impl JwtIdentityCache {
    /// Create an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    fn get(&self, token: &str) -> Option<(String, String)> {
        let digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        let mut guard = self.entries.lock().ok()?;
        if let Some(entry) = guard.get(&digest) {
            if entry.expires_at > Instant::now() {
                return Some((entry.tenant_id.clone(), entry.username.clone()));
            }
            guard.remove(&digest);
        }
        None
    }

    fn put(&self, token: &str, tenant_id: &str, username: &str) {
        if let Ok(mut guard) = self.entries.lock() {
            if guard.len() >= JWT_CACHE_CAPACITY {
                let now = Instant::now();
                guard.retain(|_, entry| entry.expires_at > now);
                if guard.len() >= JWT_CACHE_CAPACITY {
                    guard.clear();
                }
            }
            let digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
            guard.insert(
                digest,
                CachedIdentity {
                    tenant_id: tenant_id.to_string(),
                    username: username.to_string(),
                    expires_at: Instant::now() + JWT_CACHE_TTL,
                },
            );
        }
    }
}

/// Constant-time equality over SHA-256 digests.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    let left = Sha256::digest(a.as_bytes());
    let right = Sha256::digest(b.as_bytes());
    let mut diff = 0u8;
    for (x, y) in left.iter().zip(right.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn header_text(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn bearer_from_headers(headers: &HeaderMap) -> Option<String> {
    let raw = header_text(headers, AUTHORIZATION_HEADER)?;
    let token = raw
        .strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))?;
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_string())
}

/// Resolve the caller of one HTTP request from its headers, verifying
/// credentials before any tool runs.
///
/// Header-free requests return `Ok(CallerContext::from_config(config))` so
/// existing unauthenticated loopback / transport-parity behavior is unchanged.
pub async fn resolve_http_caller(
    config: &Config,
    upstream: &Upstream,
    cache: &Arc<JwtIdentityCache>,
    headers: &HeaderMap,
) -> Result<CallerContext, AuthFailure> {
    let tenant_key = header_text(headers, TENANT_KEY_HEADER);
    let tenant_header = header_text(headers, TENANT_ID_HEADER);
    let bearer = bearer_from_headers(headers);
    let ws_header = header_text(headers, WORKSPACE_ID_HEADER);
    let actor_header = header_text(headers, ACTOR_USER_ID_HEADER);

    if tenant_key.is_some() || tenant_header.is_some() {
        let tenant = tenant_header.clone().ok_or_else(|| {
            AuthFailure::unauthorized("X-Tenant-Id is required with X-Byrag-Tenant-Key")
        })?;
        let key = tenant_key
            .clone()
            .ok_or_else(|| AuthFailure::unauthorized("X-Byrag-Tenant-Key is required"))?;
        let bound_match = config
            .tenant_service_keys
            .get(&tenant)
            .is_some_and(|expected| constant_time_eq(expected, &key));
        let master_match = config
            .rag_projection_key
            .as_deref()
            .is_some_and(|expected| constant_time_eq(expected, &key));
        if !bound_match && !master_match {
            // Also check whether the key belongs to a DIFFERENT tenant in the
            // per-tenant map: that is a tenant mismatch (403) vs an unknown key (401).
            let belongs_to_other_tenant =
                config
                    .tenant_service_keys
                    .iter()
                    .any(|(other_tenant, expected)| {
                        other_tenant != &tenant && constant_time_eq(expected, &key)
                    });
            return Err(if belongs_to_other_tenant {
                AuthFailure::forbidden("tenant does not match the presented key")
            } else {
                AuthFailure::unauthorized("invalid tenant key")
            });
        }
        return Ok(CallerContext {
            source: IdentitySource::TenantKey {
                tenant_id: tenant,
                presented_key: key,
                is_master_projection_key: master_match,
            },
            default_tenant_id: config.tenant_id.clone(),
            default_workspace_id: config.workspace_id.clone(),
            default_actor_user_id: config.actor_user_id.clone(),
            configured_actor_role: "user".to_string(),
            header_workspace_id: ws_header,
            header_actor_user_id: actor_header,
            allow_scope_override: config.allow_actor_override,
        });
    }

    if let Some(token) = bearer {
        if let Some((tenant_id, username)) = cache.get(&token) {
            return Ok(jwt_caller_context(
                config, token, tenant_id, username, ws_header,
            ));
        }
        let response = upstream
            .rag_get_bearer(config, "/api/me", &[], &token)
            .await
            .map_err(|error: UpstreamError| {
                tracing::warn!(error = %error, "failed to verify bearer token with byrag-rag /api/me");
                AuthFailure::unauthorized("could not verify bearer token")
            })?;
        if response.status != 200 {
            return Err(AuthFailure::unauthorized("invalid or expired bearer token"));
        }
        let tenant_id = response
            .body
            .get("tenant_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .ok_or_else(|| AuthFailure::unauthorized("bearer token response has no tenant_id"))?;
        let username = response
            .body
            .get("username")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .ok_or_else(|| AuthFailure::unauthorized("bearer token response has no username"))?;
        cache.put(&token, &tenant_id, &username);
        return Ok(jwt_caller_context(
            config, token, tenant_id, username, ws_header,
        ));
    }

    Ok(CallerContext::from_config(config))
}

fn jwt_caller_context(
    config: &Config,
    token: String,
    tenant_id: String,
    username: String,
    ws_header: Option<String>,
) -> CallerContext {
    CallerContext {
        source: IdentitySource::BearerJwt {
            token,
            tenant_id,
            username,
        },
        default_tenant_id: config.tenant_id.clone(),
        default_workspace_id: config.workspace_id.clone(),
        default_actor_user_id: config.actor_user_id.clone(),
        configured_actor_role: "user".to_string(),
        header_workspace_id: ws_header,
        header_actor_user_id: None,
        allow_scope_override: config.allow_actor_override,
    }
}

/// Keep env-configured privileged roles possible (operator set via env), but
/// never forward an empty string.
fn safe_config_role(role: &str) -> String {
    let trimmed = role.trim();
    if trimmed.is_empty() {
        "user".to_string()
    } else {
        trimmed.to_string()
    }
}

fn non_blank_arg(args: &Value, name: &str) -> Option<String> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn constant_time_eq_compares_full_strings() {
        assert!(constant_time_eq("secret-a", "secret-a"));
        assert!(!constant_time_eq("secret-a", "secret-b"));
        assert!(!constant_time_eq("short", "a-much-longer-secret"));
    }

    #[test]
    fn verified_tenant_cannot_be_overridden_by_tool_args_and_role_is_user() {
        let mut config = Config {
            tenant_id: "tenant-a".to_string(),
            workspace_id: "ws-a".to_string(),
            actor_user_id: Some("configured-alice".to_string()),
            actor_role: "admin".to_string(),
            allow_actor_override: true,
            ..Config::default()
        };
        config
            .tenant_service_keys
            .insert("tenant-b".to_string(), "kb".to_string());
        let ctx = CallerContext {
            source: IdentitySource::TenantKey {
                tenant_id: "tenant-b".to_string(),
                presented_key: "kb".to_string(),
                is_master_projection_key: false,
            },
            default_tenant_id: config.tenant_id.clone(),
            default_workspace_id: config.workspace_id.clone(),
            default_actor_user_id: None,
            configured_actor_role: "user".to_string(),
            header_workspace_id: Some("ws-header".to_string()),
            header_actor_user_id: Some("user-from-header".to_string()),
            allow_scope_override: config.allow_actor_override,
        };
        let args = json!({
            "tenant_id": "tenant-a",
            "workspace_id": "ws-arg",
            "actor_user_id": "spoofed-actor",
            "actor_role": "admin"
        });
        assert_eq!(ctx.tenant_id(&args), "tenant-b");
        assert_eq!(ctx.workspace_id(&args), "ws-header");
        assert_eq!(
            ctx.actor_user_id(&args).as_deref(),
            Some("user-from-header")
        );
        assert_eq!(ctx.actor_role(), "user");

        let scope = ctx.resolve_context_scope(&args, &config).unwrap();
        assert_eq!(scope.tenant_id, "tenant-b");
        assert_eq!(scope.workspace_id, "ws-header");
        match &scope.rag_auth {
            RagAuth::Projection {
                key,
                tenant_id,
                workspace_id,
                ..
            } => {
                assert_eq!(
                    key, "kb",
                    "presented per-tenant key forwarded when master key unset"
                );
                assert_eq!(tenant_id, "tenant-b");
                assert_eq!(workspace_id.as_deref(), Some("ws-header"));
            }
            other => panic!("expected projection auth, got {other:?}"),
        }

        // Even without a header workspace, verified tenant + tool workspace agree across both backends.
        let mut ctx2 = ctx.clone();
        ctx2.header_workspace_id = None;
        let s2 = ctx2.resolve_context_scope(&args, &config).unwrap();
        assert_eq!(s2.tenant_id, "tenant-b");
        assert_eq!(s2.workspace_id, "ws-arg");
        assert_eq!(
            ctx2.actor_user_id(&json!({})).as_deref(),
            Some("user-from-header")
        );
    }

    #[test]
    fn context_pack_never_accepts_tool_arg_tenant_id_and_handles_static_jwt_safely() {
        let mut config = Config {
            tenant_id: "tenant-a".to_string(),
            rag_projection_key: None,
            allow_actor_override: true,
            ..Config::default()
        };
        let ctx = CallerContext::from_config(&config);
        // Tool-arg tenant_id is ignored by context_pack even in permissive stdio mode.
        let scope = ctx
            .resolve_context_scope(&json!({"tenant_id": "tenant-b"}), &config)
            .unwrap();
        assert_eq!(scope.tenant_id, "tenant-a");
        assert_eq!(scope.rag_auth, RagAuth::ConfigJwt);

        // With projection key configured, RAG is projected to config.tenant_id (same tenant).
        config.rag_projection_key = Some("proj-key".to_string());
        let projected = ctx.resolve_context_scope(&json!({}), &config).unwrap();
        assert_eq!(projected.tenant_id, "tenant-a");
        match projected.rag_auth {
            RagAuth::Projection { key, tenant_id, .. } => {
                assert_eq!(key, "proj-key");
                assert_eq!(tenant_id, "tenant-a");
            }
            other => panic!("expected projection auth, got {other:?}"),
        }
    }

    #[test]
    fn invalid_workspace_id_is_rejected() {
        let ctx = CallerContext::from_config(&Config::default());
        assert!(ctx
            .context_pack_workspace_id(&json!({"workspace_id": "   "}))
            .is_err());
        assert!(ctx
            .context_pack_workspace_id(&json!({"workspace_id": 42}))
            .is_err());
        assert!(ctx
            .context_pack_workspace_id(&json!({"workspace_id": "ok-ws"}))
            .is_ok());
    }
}
