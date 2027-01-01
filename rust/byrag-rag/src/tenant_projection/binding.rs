//! Explicit corpus binding (master-key and native invite-code) on `TenantProjectionStore`.
//!
//! Auto-projection deliberately refuses to claim an internal tenant id that already
//! exists in native `tenants`. Explicit bindings are the narrow, audited exception:
//!
//! * A binding is persisted at the tenant-level row `(external_tenant_id, '')` with
//!   `binding_kind IN ('master', 'invite')` and `bound_by` recording the actor.
//! * One native corpus (`internal_tenant_id`) may be bound by **at most one**
//!   `external_tenant_id` at a time (also protected by the UNIQUE index on
//!   `tenant_projections.internal_tenant_id`). Conflicts return HTTP 409.
//! * Target `internal_tenant_id` must already exist in `tenants` (404 otherwise).
//! * Unbinding deletes ONLY the `tenant_projections` mapping row(s) carrying
//!   `binding_kind IS NOT NULL` for that `external_tenant_id`. Native `tenants`
//!   rows, corpora on disk, Qdrant vectors and graph data are NEVER deleted.
//! * Invite tokens are `byrag_inv_<64 lowercase hex>` (256 bits from the OS CSPRNG).
//!   Only the SHA-256 hex digest is stored; plaintext is returned once at creation.

use rand::Rng;
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;

use crate::auth::ANONYMOUS_TENANT;
use crate::error::{ApiError, ApiResult};
use crate::util::{now_rfc3339, validate_tenant_id};

use super::store::{
    normalize_optional_text, row_to_tenant_projection, TenantProjectionStore,
    PROJECTION_SELECT_COLS,
};
use super::{sha256_hex, validate_external_tenant_input, TenantProjectionRow};

/// Token prefix for invite codes.
pub const INVITE_TOKEN_PREFIX: &str = "byrag_inv_";
/// Default invite validity (30 minutes).
pub const DEFAULT_INVITE_EXPIRES_SECS: i64 = 1_800;
/// Minimum invite validity (1 minute).
pub const MIN_INVITE_EXPIRES_SECS: i64 = 60;
/// Maximum invite validity (24 hours).
pub const MAX_INVITE_EXPIRES_SECS: i64 = 86_400;
/// Non-enumerating error for expired / revoked / already-used invites.
pub const INVITE_UNUSABLE_MESSAGE: &str = "Invite is invalid, expired, revoked, or already used.";

/// Summary of an active explicit binding, enriched with the native tenant name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BindingInfo {
    /// External tenant id bound to the native corpus.
    pub external_tenant_id: String,
    /// Bound native internal tenant id.
    pub internal_tenant_id: String,
    /// `"master"` or `"invite"`.
    pub binding_kind: String,
    /// Who created the binding (`"platform_master_key"` or native username).
    pub bound_by: Option<String>,
    /// Whether the mapping is active.
    pub is_active: bool,
    /// Display name of `internal_tenant_id` from `tenants`.
    pub tenant_name: Option<String>,
    /// Creation timestamp (RFC 3339).
    pub created_at: String,
    /// Last update timestamp (RFC 3339).
    pub updated_at: String,
}

/// Metadata for a stored invite (never includes token or token_hash).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InviteMetadata {
    /// Primary key id (use for revocation).
    pub id: i64,
    /// Owning native tenant (`internal_tenant_id`).
    pub internal_tenant_id: String,
    /// Optional `external_tenant_id` restriction (`None` = any external tenant).
    pub external_tenant_id: Option<String>,
    /// Native username that created the invite.
    pub created_by: String,
    /// Expiry time (unix seconds).
    pub expires_at: i64,
    /// Redemption time (unix seconds) if redeemed.
    pub redeemed_at: Option<i64>,
    /// External tenant that redeemed the invite.
    pub redeemed_by_external_tenant: Option<String>,
    /// Whether the invite was revoked.
    pub revoked: bool,
    /// Creation timestamp (RFC 3339).
    pub created_at: String,
}

/// Result of creating a new invite — plaintext token returned ONLY here.
#[derive(Debug, Clone)]
pub struct CreatedInvite {
    /// Plaintext one-time token (show once to the native tenant admin, never store).
    pub invite_token: String,
    /// Expiry (unix seconds).
    pub expires_at: i64,
    /// Target native `internal_tenant_id`.
    pub internal_tenant_id: String,
    /// Optional restricted external tenant id.
    pub external_tenant_id: Option<String>,
}

fn now_unix_secs() -> i64 {
    chrono::Utc::now().timestamp()
}

fn tenant_exists(connection: &Connection, internal_tenant_id: &str) -> rusqlite::Result<bool> {
    connection
        .query_row(
            "SELECT 1 FROM tenants WHERE id = ?1",
            params![internal_tenant_id],
            |_| Ok(true),
        )
        .optional()
        .map(|found| found.unwrap_or(false))
}

fn find_bound_internal_owner(
    connection: &Connection,
    internal_tenant_id: &str,
) -> rusqlite::Result<Option<String>> {
    connection
        .query_row(
            "SELECT external_tenant_id FROM tenant_projections \
             WHERE binding_kind IS NOT NULL AND internal_tenant_id = ?1 LIMIT 1",
            params![internal_tenant_id],
            |row| row.get(0),
        )
        .optional()
}

fn generate_invite_token() -> String {
    let bytes: [u8; 32] = rand::rng().random();
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("{INVITE_TOKEN_PREFIX}{hex}")
}

fn is_valid_invite_token_format(raw: &str) -> bool {
    let Some(hex_part) = raw.trim().strip_prefix(INVITE_TOKEN_PREFIX) else {
        return false;
    };
    hex_part.len() == 64 && hex_part.bytes().all(|b| b.is_ascii_hexdigit())
}

fn read_invite_metadata(row: &rusqlite::Row<'_>) -> rusqlite::Result<InviteMetadata> {
    Ok(InviteMetadata {
        id: row.get(0)?,
        internal_tenant_id: row.get(1)?,
        external_tenant_id: row.get(2)?,
        created_by: row.get(3)?,
        expires_at: row.get(4)?,
        redeemed_at: row.get(5)?,
        redeemed_by_external_tenant: row.get(6)?,
        revoked: row.get::<_, i64>(7)? != 0,
        created_at: row.get(8)?,
    })
}

const INVITE_SELECT_COLS: &str = "id, internal_tenant_id, external_tenant_id, created_by, \
     expires_at, redeemed_at, redeemed_by_external_tenant, revoked, created_at";

impl TenantProjectionStore {
    fn find_projection_in(
        &self,
        connection: &Connection,
        ext_tenant: &str,
        canonical_ws: &str,
    ) -> rusqlite::Result<Option<TenantProjectionRow>> {
        connection
            .query_row(
                &format!(
                    "SELECT {PROJECTION_SELECT_COLS} FROM tenant_projections \
                     WHERE external_tenant_id = ?1 AND external_workspace_id = ?2"
                ),
                params![ext_tenant, canonical_ws],
                row_to_tenant_projection,
            )
            .optional()
    }

    /// Bind `external_tenant_id` to an existing native `internal_tenant_id` inside an
    /// open transaction. Idempotent when already bound to the same target.
    fn bind_in_transaction(
        &self,
        connection: &Connection,
        external_tenant_id: &str,
        internal_tenant_id: &str,
        binding_kind: &str,
        bound_by: &str,
    ) -> ApiResult<(TenantProjectionRow, bool)> {
        if internal_tenant_id == ANONYMOUS_TENANT || validate_tenant_id(internal_tenant_id).is_err()
        {
            return Err(ApiError::bad_request(
                "internal_tenant_id is not a valid tenant identifier.",
            ));
        }
        if !tenant_exists(connection, internal_tenant_id)
            .map_err(|err| ApiError::internal("check native tenant", err))?
        {
            return Err(ApiError::not_found(
                "Target internal_tenant_id does not exist in tenants.",
            ));
        }

        // One native corpus <-> at most ONE external tenant binding at a time.
        if let Some(owner) = find_bound_internal_owner(connection, internal_tenant_id)
            .map_err(|err| ApiError::internal("check existing binding", err))?
        {
            if owner != external_tenant_id {
                return Err(ApiError::conflict(format!(
                    "internal_tenant_id is already bound to external tenant '{owner}'."
                )));
            }
        }

        // No OTHER projection row may hold this internal_tenant_id (UNIQUE index).
        let conflicting_projection: Option<String> = connection
            .query_row(
                "SELECT external_tenant_id FROM tenant_projections \
                 WHERE internal_tenant_id = ?1 AND external_tenant_id != ?2 LIMIT 1",
                params![internal_tenant_id, external_tenant_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|err| ApiError::internal("check projection uniqueness", err))?;
        if let Some(other_ext) = conflicting_projection {
            return Err(ApiError::conflict(format!(
                "internal_tenant_id is already bound to external tenant '{other_ext}'."
            )));
        }

        let existing_root = self
            .find_projection_in(connection, external_tenant_id, "")
            .map_err(|err| ApiError::internal("load root mapping", err))?;
        let created_flag = existing_root.is_none();

        // Remove non-bound per-workspace rows for this external tenant so they never shadow
        // or hold stale internal ids. Their old internal corpora on disk are NEVER deleted.
        connection
            .execute(
                "DELETE FROM tenant_projections \
                 WHERE external_tenant_id = ?1 AND binding_kind IS NULL AND external_workspace_id != ''",
                params![external_tenant_id],
            )
            .map_err(|err| ApiError::internal("clear prior workspace mappings", err))?;

        // Remove any other binding rows of this external tenant (if re-binding to a new N).
        connection
            .execute(
                "DELETE FROM tenant_projections \
                 WHERE external_tenant_id = ?1 AND binding_kind IS NOT NULL AND external_workspace_id != ''",
                params![external_tenant_id],
            )
            .map_err(|err| ApiError::internal("clear prior binding rows", err))?;

        let now = now_rfc3339();
        let created_at = existing_root
            .as_ref()
            .map(|row| row.created_at.clone())
            .unwrap_or_else(|| now.clone());

        connection
            .execute(
                "INSERT INTO tenant_projections \
                 (external_tenant_id, external_workspace_id, internal_tenant_id, display_name, \
                  workspace_isolation, is_active, created_at, updated_at, binding_kind, bound_by) \
                 VALUES (?1, '', ?2, ?1, 'shared', 1, ?3, ?4, ?5, ?6) \
                 ON CONFLICT(external_tenant_id, external_workspace_id) DO UPDATE SET \
                   internal_tenant_id = excluded.internal_tenant_id, \
                   display_name = COALESCE(tenant_projections.display_name, excluded.display_name), \
                   workspace_isolation = 'shared', \
                   is_active = 1, \
                   updated_at = excluded.updated_at, \
                   binding_kind = excluded.binding_kind, \
                   bound_by = excluded.bound_by",
                params![
                    external_tenant_id,
                    internal_tenant_id,
                    created_at,
                    now,
                    binding_kind,
                    bound_by,
                ],
            )
            .map_err(map_unique_err)?;

        let row = self
            .find_projection_in(connection, external_tenant_id, "")
            .map_err(|err| ApiError::internal("reload bound mapping", err))?
            .ok_or_else(|| ApiError::internal("bind corpus", "binding row missing after upsert"))?;
        Ok((row, created_flag))
    }

    /// Create (or idempotently confirm) a master-key binding of `external_tenant_id`
    /// to an existing native tenant `internal_tenant_id`.
    pub fn create_master_binding(
        &self,
        external_tenant_id: &str,
        internal_tenant_id: &str,
    ) -> ApiResult<(TenantProjectionRow, bool)> {
        let ext = validate_external_tenant_input(external_tenant_id)?;
        let internal = internal_tenant_id.trim().to_string();
        self.auth.with_connection(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin master binding", err))?;
            let result = self.bind_in_transaction(
                &transaction,
                &ext,
                &internal,
                "master",
                "platform_master_key",
            )?;
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit master binding", err))?;
            Ok(result)
        })
    }

    /// List all explicit bindings (`binding_kind IS NOT NULL`), joined with `tenants.name`.
    pub fn list_bindings(&self) -> ApiResult<Vec<BindingInfo>> {
        self.auth.with_reader(|connection| {
            let mut stmt = connection
                .prepare(
                    "SELECT p.external_tenant_id, p.internal_tenant_id, p.binding_kind, p.bound_by, \
                            p.is_active, t.name, p.created_at, p.updated_at \
                     FROM tenant_projections p \
                     LEFT JOIN tenants t ON t.id = p.internal_tenant_id \
                     WHERE p.binding_kind IS NOT NULL \
                     ORDER BY p.external_tenant_id ASC, p.external_workspace_id ASC",
                )
                .map_err(|err| ApiError::internal("prepare list bindings", err))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(BindingInfo {
                        external_tenant_id: row.get(0)?,
                        internal_tenant_id: row.get(1)?,
                        binding_kind: row.get(2)?,
                        bound_by: row.get(3)?,
                        is_active: row.get::<_, i64>(4)? != 0,
                        tenant_name: row.get(5)?,
                        created_at: row.get(6)?,
                        updated_at: row.get(7)?,
                    })
                })
                .map_err(|err| ApiError::internal("query bindings", err))?;
            let mut items = Vec::new();
            for row in rows {
                items.push(row.map_err(|err| ApiError::internal("read binding", err))?);
            }
            Ok(items)
        })
    }

    /// Unbind `external_tenant_id` by master key (`None` native caller) or by a native
    /// member of the bound corpus (native JWT may unbind `invite` bindings only).
    ///
    /// NEVER deletes `tenants` rows or corpus data. Returns the unbound internal tenant id.
    pub fn unbind(
        &self,
        external_tenant_id: &str,
        caller_internal_tenant_id: Option<&str>,
    ) -> ApiResult<String> {
        let ext = validate_external_tenant_input(external_tenant_id)?;
        self.auth.with_connection(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin unbind", err))?;

            let mut stmt = transaction
                .prepare(
                    "SELECT internal_tenant_id, binding_kind FROM tenant_projections \
                     WHERE external_tenant_id = ?1 AND binding_kind IS NOT NULL",
                )
                .map_err(|err| ApiError::internal("prepare unbind lookup", err))?;
            let rows: Vec<(String, String)> = stmt
                .query_map(params![ext], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(|err| ApiError::internal("query unbind rows", err))?
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| ApiError::internal("read unbind rows", err))?;
            drop(stmt);

            let Some((first_internal, _)) = rows.first() else {
                return Err(ApiError::not_found(
                    "No active binding exists for this external_tenant_id.",
                ));
            };

            if let Some(native_tenant) = caller_internal_tenant_id {
                let owns = rows
                    .iter()
                    .all(|(internal, kind)| internal == native_tenant && kind == "invite");
                if !owns {
                    return Err(ApiError::forbidden(
                        "Native tenant may only unbind 'invite' bindings on its own corpus.",
                    ));
                }
            }

            transaction
                .execute(
                    "DELETE FROM tenant_projections \
                     WHERE external_tenant_id = ?1 AND binding_kind IS NOT NULL",
                    params![ext],
                )
                .map_err(|err| ApiError::internal("delete binding rows", err))?;

            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit unbind", err))?;
            Ok(first_internal.clone())
        })
    }

    /// Create a one-time invite for the caller's native `internal_tenant_id`.
    pub fn create_invite(
        &self,
        internal_tenant_id: &str,
        created_by: &str,
        expires_in_secs: Option<i64>,
        external_tenant_id: Option<&str>,
    ) -> ApiResult<CreatedInvite> {
        let restricted_ext = normalize_optional_text(external_tenant_id, "external_tenant_id")?;
        if let Some(raw) = &restricted_ext {
            validate_external_tenant_input(raw)?;
        }
        let ttl = expires_in_secs
            .unwrap_or(DEFAULT_INVITE_EXPIRES_SECS)
            .clamp(MIN_INVITE_EXPIRES_SECS, MAX_INVITE_EXPIRES_SECS);
        let expires_at = now_unix_secs() + ttl;

        let token = generate_invite_token();
        let token_hash = sha256_hex(&token);
        let now_rfc = now_rfc3339();
        let internal = internal_tenant_id.to_string();
        let creator = created_by.to_string();
        let ext_for_db = restricted_ext.clone();

        self.auth.with_connection(|connection| {
            if !tenant_exists(connection, &internal)
                .map_err(|err| ApiError::internal("check native tenant", err))?
            {
                return Err(ApiError::not_found("Caller tenant does not exist."));
            }
            connection
                .execute(
                    "INSERT INTO tenant_binding_invites \
                     (token_hash, internal_tenant_id, external_tenant_id, created_by, expires_at, created_at) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![token_hash, internal, ext_for_db, creator, expires_at, now_rfc],
                )
                .map_err(|err| ApiError::internal("insert binding invite", err))?;
            Ok(())
        })?;

        Ok(CreatedInvite {
            invite_token: token,
            expires_at,
            internal_tenant_id: internal_tenant_id.to_string(),
            external_tenant_id: restricted_ext,
        })
    }

    /// Redeem a one-time invite atomically at `now_unix` (injectable clock for tests).
    ///
    /// Runs in ONE SQLite transaction: checks token validity, `external_tenant_id`
    /// restriction, target existence, and one-corpus-one-binding uniqueness, writes
    /// the binding row, and CAS-marks `redeemed_at` before commit. Concurrent
    /// redemptions serialize on the writer lock so at most one can succeed.
    pub fn redeem_invite_at(
        &self,
        presented_token: &str,
        external_tenant_id: &str,
        now_unix: i64,
    ) -> ApiResult<TenantProjectionRow> {
        if !is_valid_invite_token_format(presented_token) {
            return Err(ApiError::not_found("Invite not found."));
        }
        let ext = validate_external_tenant_input(external_tenant_id)?;
        let token_hash = sha256_hex(presented_token.trim());

        self.auth.with_connection(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin redeem invite", err))?;

            struct InviteLookup {
                target_internal: String,
                restricted_ext: Option<String>,
                creator: String,
                expires_at: i64,
                redeemed_at: Option<i64>,
                revoked: i64,
            }

            let invite = transaction
                .query_row(
                    "SELECT internal_tenant_id, external_tenant_id, created_by, expires_at, redeemed_at, revoked \
                     FROM tenant_binding_invites WHERE token_hash = ?1",
                    params![token_hash],
                    |row| {
                        Ok(InviteLookup {
                            target_internal: row.get(0)?,
                            restricted_ext: row.get(1)?,
                            creator: row.get(2)?,
                            expires_at: row.get(3)?,
                            redeemed_at: row.get(4)?,
                            revoked: row.get(5)?,
                        })
                    },
                )
                .optional()
                .map_err(|err| ApiError::internal("lookup invite", err))?;

            let Some(InviteLookup {
                target_internal,
                restricted_ext,
                creator,
                expires_at,
                redeemed_at,
                revoked,
            }) = invite
            else {
                return Err(ApiError::not_found("Invite not found."));
            };

            // 1. Wrong-tenant attempt on a restricted invite: 403 WITHOUT consuming token.
            if let Some(wanted) = &restricted_ext {
                if wanted != &ext {
                    return Err(ApiError::forbidden(
                        "Invite is restricted to a specific external tenant.",
                    ));
                }
            }

            // 2. Revoked / already used / expired -> non-enumerating 400.
            if revoked != 0 || redeemed_at.is_some() || expires_at <= now_unix {
                return Err(ApiError::bad_request(INVITE_UNUSABLE_MESSAGE));
            }

            // 3. Bind atomically (target exists -> 404; corpus bound to another ext -> 409).
            let (row, _) = self.bind_in_transaction(
                &transaction,
                &ext,
                &target_internal,
                "invite",
                &creator,
            )?;

            // 4. Mark single-use redemption inside the same transaction with CAS guard.
            let updated = transaction
                .execute(
                    "UPDATE tenant_binding_invites \
                     SET redeemed_at = ?1, redeemed_by_external_tenant = ?2 \
                     WHERE token_hash = ?3 AND redeemed_at IS NULL AND revoked = 0 AND expires_at > ?1",
                    params![now_unix, ext, token_hash],
                )
                .map_err(|err| ApiError::internal("mark invite redeemed", err))?;
            if updated != 1 {
                return Err(ApiError::bad_request(INVITE_UNUSABLE_MESSAGE));
            }

            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit redeem invite", err))?;
            Ok(row)
        })
    }

    /// Redeem using the current wall-clock time.
    pub fn redeem_invite(
        &self,
        presented_token: &str,
        external_tenant_id: &str,
    ) -> ApiResult<TenantProjectionRow> {
        self.redeem_invite_at(presented_token, external_tenant_id, now_unix_secs())
    }

    /// List invite metadata for one native `internal_tenant_id` (never hashes/tokens).
    pub fn list_invites(&self, internal_tenant_id: &str) -> ApiResult<Vec<InviteMetadata>> {
        self.auth.with_reader(|connection| {
            let sql = format!(
                "SELECT {INVITE_SELECT_COLS} FROM tenant_binding_invites \
                 WHERE internal_tenant_id = ?1 ORDER BY id ASC"
            );
            let mut stmt = connection
                .prepare(&sql)
                .map_err(|err| ApiError::internal("prepare list invites", err))?;
            let rows = stmt
                .query_map(params![internal_tenant_id], read_invite_metadata)
                .map_err(|err| ApiError::internal("query invites", err))?;
            let mut items = Vec::new();
            for row in rows {
                items.push(row.map_err(|err| ApiError::internal("read invite", err))?);
            }
            Ok(items)
        })
    }

    /// Revoke an invite by `id`, scoped to `internal_tenant_id` so one tenant can
    /// never revoke another tenant's invite (404 on mismatch / unknown id).
    pub fn revoke_invite(&self, id: i64, internal_tenant_id: &str) -> ApiResult<InviteMetadata> {
        self.auth.with_connection(|connection| {
            let updated = connection
                .execute(
                    "UPDATE tenant_binding_invites SET revoked = 1 \
                     WHERE id = ?1 AND internal_tenant_id = ?2",
                    params![id, internal_tenant_id],
                )
                .map_err(|err| ApiError::internal("revoke invite", err))?;
            if updated == 0 {
                return Err(ApiError::not_found("Invite not found."));
            }
            let sql =
                format!("SELECT {INVITE_SELECT_COLS} FROM tenant_binding_invites WHERE id = ?1");
            connection
                .query_row(&sql, params![id], read_invite_metadata)
                .map_err(|err| ApiError::internal("load revoked invite", err))
        })
    }
}

fn map_unique_err(err: rusqlite::Error) -> ApiError {
    if err.to_string().contains("UNIQUE") {
        ApiError::conflict("internal_tenant_id is already bound to another external tenant.")
    } else {
        ApiError::internal("write binding row", err)
    }
}
