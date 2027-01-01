//! Enterprise tenant & user projection store.
//!
//! External tenant systems (AMF, enterprise IdPs, multi-tenant SaaS backends)
//! project their own `(tenant, workspace, user)` identities into BY_RAG without
//! requiring native BY_RAG passwords:
//!
//! * `(external_tenant_id, external_workspace_id)` maps to an internal
//!   `internal_tenant_id` (`1..=64` chars of `[A-Za-z0-9_-]`), stored in
//!   `tenant_projections` inside `auth.db` alongside `tenants` / `users`.
//! * `(internal_tenant_id, external_user_id)` maps to a deterministic local
//!   username `ext_<48 hex>` in `external_user_mappings`, backed by a row in
//!   `users` whose password is a random unknown 192-bit secret hashed with bcrypt.
//! * `is_active` is enforced on EVERY request (both mapping and `users` row, plus
//!   tenant `is_active`), so deactivation blocks unexpired external OIDC tokens
//!   and in-flight service-key requests immediately.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::auth::ANONYMOUS_TENANT;
use crate::config::WorkspaceIsolation;
use crate::error::{ApiError, ApiResult};
use crate::tenant_oidc::validate_external_id;

mod binding;
mod store;
#[cfg(test)]
mod tests;
mod user_sync;

pub use binding::{
    BindingInfo, CreatedInvite, InviteMetadata, DEFAULT_INVITE_EXPIRES_SECS, INVITE_TOKEN_PREFIX,
    INVITE_UNUSABLE_MESSAGE, MAX_INVITE_EXPIRES_SECS, MIN_INVITE_EXPIRES_SECS,
};
pub use store::TenantProjectionStore;

/// Maximum number of users accepted in one bulk sync request.
pub const MAX_SYNC_BATCH_USERS: usize = 500;

/// A persisted `(external_tenant, workspace) -> internal_tenant` projection row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TenantProjectionRow {
    /// External tenant identifier.
    pub external_tenant_id: String,
    /// External workspace identifier (`""` when tenant-level or shared mode).
    pub external_workspace_id: String,
    /// Internal tenant identifier used for corpora, Qdrant filters, graph and paths.
    pub internal_tenant_id: String,
    /// Optional human-readable display name.
    pub display_name: Option<String>,
    /// Workspace isolation mode for this mapping.
    pub workspace_isolation: String,
    /// Whether this projected tenant is currently allowed to authenticate.
    pub is_active: bool,
    /// Creation timestamp (RFC 3339).
    pub created_at: String,
    /// Last update timestamp (RFC 3339).
    pub updated_at: String,
    /// Explicit binding origin (`"master"` or `"invite"`); `None` for ordinary projection rows.
    pub binding_kind: Option<String>,
    /// Audit label of who created the binding (e.g. `"platform_master_key"` or native username).
    pub bound_by: Option<String>,
}

/// A persisted external user mapping row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ExternalUserMappingRow {
    /// Internal tenant id.
    pub internal_tenant_id: String,
    /// External user id (e.g. email or `user.123`).
    pub external_user_id: String,
    /// Deterministic local BY_RAG username (`ext_<48 hex>`).
    pub local_username: String,
    /// Whether the user is active.
    pub is_active: bool,
    /// Optional descriptive role label (informational only — never grants BY_RAG privileges).
    pub role: Option<String>,
    /// Creation timestamp.
    pub created_at: String,
    /// Update timestamp.
    pub updated_at: String,
}

/// Input for one user entry in a bulk user sync request.
#[derive(Debug, Clone, Deserialize)]
pub struct SyncUserInput {
    /// External user identifier (email, dotted id, etc.).
    pub external_user_id: String,
    /// Optional informational role label.
    #[serde(default)]
    pub role: Option<String>,
    /// Whether the user is active (defaults to `true`).
    #[serde(default)]
    pub is_active: Option<bool>,
    /// Optional display name (accepted for forward compatibility; not echoed).
    #[serde(default)]
    #[allow(dead_code)]
    pub name: Option<String>,
}

/// Result of a bulk user sync call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BulkSyncUsersResult {
    /// Resolved internal tenant id.
    pub internal_tenant_id: String,
    /// Newly created external user mappings.
    pub created: usize,
    /// Existing external user mappings updated.
    pub updated: usize,
    /// Mappings whose active state changed `false -> true`.
    pub activated: usize,
    /// Mappings whose active state changed `true -> false`.
    pub deactivated: usize,
    /// Synced user references (one per input item, in input order).
    pub users: Vec<SyncedUserRef>,
}

/// Reference to a synced user in bulk sync responses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SyncedUserRef {
    /// External user id.
    pub external_user_id: String,
    /// Internal tenant id.
    pub internal_tenant_id: String,
    /// Active flag after sync.
    pub is_active: bool,
}

/// SHA-256 hex digest helper.
pub fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub(super) fn is_clean_tenant_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 40
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub(super) fn clean_prefix(external_tenant_id: &str) -> String {
    let filtered: String = external_tenant_id
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '-')
        .take(48)
        .collect();
    if filtered.is_empty() {
        "ext".to_string()
    } else {
        filtered
    }
}

/// Deterministically derive a candidate internal tenant id from an external
/// `(tenant, workspace)` pair and workspace isolation mode.
///
/// * `^[A-Za-z0-9_-]{1,40}$` tenant with no workspace (or `shared` mode) maps to
///   the tenant id verbatim (except the reserved `anonymous` tenant).
/// * Otherwise `<clean_prefix>_<hash8>` where `hash8` is the first 8 hex chars
///   of SHA-256 over the length-prefixed string
///   `"{len(tenant)}:{tenant}|{len(ws)}:{ws}"`, preventing delimiter collisions.
pub fn derive_internal_tenant_id(
    external_tenant_id: &str,
    workspace_id: Option<&str>,
    mode: WorkspaceIsolation,
) -> String {
    let ws = workspace_id.map(str::trim).unwrap_or("");
    let effective_ws = if mode == WorkspaceIsolation::Shared {
        ""
    } else {
        ws
    };
    if is_clean_tenant_id(external_tenant_id)
        && effective_ws.is_empty()
        && external_tenant_id != ANONYMOUS_TENANT
    {
        return external_tenant_id.to_string();
    }
    let prefix = clean_prefix(external_tenant_id);
    format!(
        "{prefix}_{}",
        candidate_hash8(external_tenant_id, effective_ws, 0)
    )
}

pub(super) fn candidate_hash8(
    external_tenant_id: &str,
    workspace_id: &str,
    attempt: u32,
) -> String {
    let material = format!(
        "{}:{}|{}:{}",
        external_tenant_id.len(),
        external_tenant_id,
        workspace_id.len(),
        workspace_id
    );
    let material = if attempt == 0 {
        material
    } else {
        format!("{material}#retry:{attempt}")
    };
    sha256_hex(&material)[..8].to_string()
}

/// Deterministic local username for `(internal_tenant_id, external_user_id)`.
pub fn derive_local_username(internal_tenant_id: &str, external_user_id: &str) -> String {
    let material = format!(
        "{}:{}|{}",
        internal_tenant_id.len(),
        internal_tenant_id,
        external_user_id
    );
    format!("ext_{}", &sha256_hex(&material)[..48])
}

/// Deterministic per-tenant service principal username (`svc_<48 hex>`) used
/// when a service-key caller omits `X-Actor-User-Id`.
pub fn derive_service_username(internal_tenant_id: &str) -> String {
    let material = format!("svc|{}:{}", internal_tenant_id.len(), internal_tenant_id);
    format!("svc_{}", &sha256_hex(&material)[..48])
}

/// Validate an external tenant id from a header or request body.
pub fn validate_external_tenant_input(external_tenant_id: &str) -> ApiResult<String> {
    let trimmed = external_tenant_id.trim();
    validate_external_id(trimmed, "external_tenant_id")
        .map_err(|err| ApiError::bad_request(err.to_string()))?;
    Ok(trimmed.to_string())
}
