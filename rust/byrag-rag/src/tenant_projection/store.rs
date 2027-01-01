//! SQLite persistence and tenant-mapping logic for `TenantProjectionStore`.

use std::sync::Arc;

use rand::Rng;
use rusqlite::{params, Connection, OptionalExtension};

use crate::auth::{hash_password, ANONYMOUS_TENANT};
use crate::config::WorkspaceIsolation;
use crate::error::{ApiError, ApiResult};
use crate::tenant_oidc::validate_external_id;
use crate::util::{now_rfc3339, validate_tenant_id};

use super::{
    candidate_hash8, clean_prefix, derive_internal_tenant_id, validate_external_tenant_input,
    TenantProjectionRow,
};

const PROJECTION_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS tenant_projections (
  external_tenant_id     TEXT NOT NULL,
  external_workspace_id  TEXT NOT NULL DEFAULT '',
  internal_tenant_id     TEXT NOT NULL,
  display_name           TEXT,
  workspace_isolation    TEXT NOT NULL DEFAULT 'separate',
  is_active              INTEGER NOT NULL DEFAULT 1,
  created_at             TEXT NOT NULL,
  updated_at             TEXT NOT NULL,
  binding_kind           TEXT,
  bound_by               TEXT,
  PRIMARY KEY (external_tenant_id, external_workspace_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_tenant_projections_internal_id
  ON tenant_projections(internal_tenant_id);
CREATE INDEX IF NOT EXISTS idx_tenant_projections_internal_tenant
  ON tenant_projections(internal_tenant_id);

CREATE TABLE IF NOT EXISTS external_user_mappings (
  id                   INTEGER PRIMARY KEY AUTOINCREMENT,
  internal_tenant_id   TEXT NOT NULL,
  external_user_id     TEXT NOT NULL,
  local_username       TEXT NOT NULL UNIQUE,
  is_active            INTEGER NOT NULL DEFAULT 1,
  role                 TEXT,
  created_at           TEXT NOT NULL,
  updated_at           TEXT NOT NULL,
  UNIQUE (internal_tenant_id, external_user_id)
);
CREATE INDEX IF NOT EXISTS idx_external_user_mappings_tenant
  ON external_user_mappings(internal_tenant_id);

CREATE TABLE IF NOT EXISTS external_user_global_status (
  external_tenant_id TEXT NOT NULL,
  external_user_id   TEXT NOT NULL,
  is_active          INTEGER NOT NULL,
  updated_at         TEXT NOT NULL,
  PRIMARY KEY (external_tenant_id, external_user_id)
);

CREATE TABLE IF NOT EXISTS tenant_binding_invites (
  id                           INTEGER PRIMARY KEY AUTOINCREMENT,
  token_hash                   TEXT NOT NULL UNIQUE,
  internal_tenant_id           TEXT NOT NULL,
  external_tenant_id           TEXT,
  created_by                   TEXT NOT NULL,
  expires_at                   INTEGER NOT NULL,
  redeemed_at                  INTEGER,
  redeemed_by_external_tenant  TEXT,
  revoked                      INTEGER NOT NULL DEFAULT 0,
  created_at                   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tenant_binding_invites_tenant
  ON tenant_binding_invites(internal_tenant_id);
"#;

pub(super) fn generate_random_password_hash(cost: u32) -> ApiResult<String> {
    let random: [u8; 24] = rand::rng().random();
    let hex: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
    // Prefix ensures upper+lower+digit policy regardless of hex letters; <72 bytes.
    hash_password(&format!("Aa{hex}"), cost)
}

pub(super) const PROJECTION_SELECT_COLS: &str = "external_tenant_id, external_workspace_id, \
     internal_tenant_id, display_name, workspace_isolation, is_active, created_at, updated_at, \
     binding_kind, bound_by";

fn load_tenant_projection(
    connection: &Connection,
    external_tenant_id: &str,
    canonical_ws: &str,
) -> rusqlite::Result<Option<TenantProjectionRow>> {
    connection
        .query_row(
            &format!(
                "SELECT {PROJECTION_SELECT_COLS} FROM tenant_projections \
                 WHERE external_tenant_id = ?1 AND external_workspace_id = ?2"
            ),
            params![external_tenant_id, canonical_ws],
            row_to_tenant_projection,
        )
        .optional()
}

pub(super) fn row_to_tenant_projection(
    row: &rusqlite::Row<'_>,
) -> rusqlite::Result<TenantProjectionRow> {
    Ok(TenantProjectionRow {
        external_tenant_id: row.get(0)?,
        external_workspace_id: row.get(1)?,
        internal_tenant_id: row.get(2)?,
        display_name: row.get(3)?,
        workspace_isolation: row.get(4)?,
        is_active: row.get::<_, i64>(5)? != 0,
        created_at: row.get(6)?,
        updated_at: row.get(7)?,
        binding_kind: row.get(8)?,
        bound_by: row.get(9)?,
    })
}

pub(super) fn load_global_user_active(
    connection: &Connection,
    external_tenant_id: &str,
    external_user_id: &str,
) -> rusqlite::Result<Option<bool>> {
    connection
        .query_row(
            "SELECT is_active FROM external_user_global_status \
             WHERE external_tenant_id = ?1 AND external_user_id = ?2",
            params![external_tenant_id, external_user_id],
            |row| Ok(row.get::<_, i64>(0)? != 0),
        )
        .optional()
}

pub(super) fn normalize_optional_text(
    value: Option<&str>,
    label: &str,
) -> ApiResult<Option<String>> {
    let Some(raw) = value else { return Ok(None) };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    validate_external_id(trimmed, label).map_err(|err| match err {
        ApiError::Unprocessable(message) => ApiError::bad_request(message),
        other => other,
    })?;
    Ok(Some(trimmed.to_string()))
}

/// SQLite-backed projection store sharing `AuthStore`'s `auth.db` (WAL + busy_timeout).
pub struct TenantProjectionStore {
    pub(super) auth: Arc<crate::auth::AuthStore>,
    default_isolation: WorkspaceIsolation,
}

impl std::fmt::Debug for TenantProjectionStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantProjectionStore")
            .field("default_isolation", &self.default_isolation)
            .finish_non_exhaustive()
    }
}

impl TenantProjectionStore {
    /// Open the projection schema idempotently on the shared `auth.db` connection.
    pub fn open(
        auth: Arc<crate::auth::AuthStore>,
        default_isolation: WorkspaceIsolation,
    ) -> ApiResult<Self> {
        auth.with_connection(|connection| {
            connection
                .execute_batch(PROJECTION_SCHEMA_SQL)
                .map_err(|err| ApiError::internal("apply tenant projection schema", err))?;
            ensure_column(connection, "tenant_projections", "display_name", "TEXT")?;
            ensure_column(connection, "tenant_projections", "binding_kind", "TEXT")?;
            ensure_column(connection, "tenant_projections", "bound_by", "TEXT")?;
            ensure_column(connection, "external_user_mappings", "role", "TEXT")?;
            // Indexes on columns added via `ensure_column` must run AFTER the ALTER TABLE
            // statements: on pre-PR#16 databases `CREATE TABLE IF NOT EXISTS` is a no-op,
            // so `binding_kind` does not exist until `ensure_column` adds it.
            connection
                .execute(
                    "CREATE INDEX IF NOT EXISTS idx_tenant_projections_binding_kind \
                     ON tenant_projections(binding_kind)",
                    [],
                )
                .map_err(|err| ApiError::internal("ensure binding_kind index", err))?;
            Ok(())
        })?;
        Ok(Self {
            auth,
            default_isolation,
        })
    }

    /// Default workspace isolation configured on the server.
    pub fn default_isolation(&self) -> WorkspaceIsolation {
        self.default_isolation
    }

    /// Resolve `(external_tenant_id, workspace_id)` to a persisted projection row, auto-provisioning on first use.
    pub fn resolve_tenant(
        &self,
        external_tenant_id: &str,
        workspace_id: Option<&str>,
    ) -> ApiResult<TenantProjectionRow> {
        let ext_tenant = validate_external_tenant_input(external_tenant_id)?;
        let ws = normalize_optional_text(workspace_id, "workspace_id")?;
        let isolation = self.default_isolation;
        let requested_key = ws.as_deref().unwrap_or("");
        let canonical_ws = canonical_workspace(&ext_tenant, ws.as_deref(), isolation);

        self.auth.with_connection(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin projection transaction", err))?;

            // Explicit corpus binding (master-key or redeemed invite) is bound at the
            // tenant-level row and covers EVERY workspace deterministically, so prior
            // per-workspace auto rows or `separate` mode never shadow the bound corpus.
            if let Some(root) = load_tenant_projection(&transaction, &ext_tenant, "")? {
                if root.binding_kind.is_some() {
                    return Ok(root);
                }
            }

            // An explicitly deactivated tenant-level mapping blocks workspace requests
            // unless an explicitly active per-workspace mapping overrides it.
            if !requested_key.is_empty() {
                if let Some(root) = load_tenant_projection(&transaction, &ext_tenant, "")? {
                    if !root.is_active {
                        let explicit_ws =
                            load_tenant_projection(&transaction, &ext_tenant, requested_key)?;
                        if explicit_ws.is_none() {
                            return Ok(root);
                        }
                    }
                }
            }

            // Explicit per-workspace mapping always takes precedence (even when the
            // server default isolation differs).
            if !requested_key.is_empty() {
                if let Some(row) = load_tenant_projection(&transaction, &ext_tenant, requested_key)?
                {
                    return Ok(row);
                }
            }

            if let Some(row) = load_tenant_projection(&transaction, &ext_tenant, &canonical_ws)? {
                if row.workspace_isolation == "shared" || canonical_ws == row.external_workspace_id
                {
                    return Ok(row);
                }
            }

            // Check for a tenant-level shared mapping.
            if !canonical_ws.is_empty() || !requested_key.is_empty() {
                if let Some(shared) = load_tenant_projection(&transaction, &ext_tenant, "")? {
                    if shared.workspace_isolation == "shared" {
                        return Ok(shared);
                    }
                }
            }

            let internal_id = allocate_internal_tenant_id(
                &transaction,
                &ext_tenant,
                canonical_ws.as_str(),
                isolation,
            )?;
            let now = now_rfc3339();
            let display = ext_tenant.as_str();
            transaction
                .execute(
                    "INSERT INTO tenants (id, name, created_at) VALUES (?1, ?2, ?3) \
                     ON CONFLICT(id) DO NOTHING",
                    params![internal_id, display, now],
                )
                .map_err(|err| ApiError::internal("ensure internal tenant row", err))?;
            transaction
                .execute(
                    "INSERT INTO tenant_projections \
                     (external_tenant_id, external_workspace_id, internal_tenant_id, display_name, \
                      workspace_isolation, is_active, created_at, updated_at) \
                     VALUES (?1, ?2, ?3, ?4, ?5, 1, ?6, ?6)",
                    params![
                        ext_tenant,
                        canonical_ws,
                        internal_id,
                        ext_tenant,
                        isolation.as_str(),
                        now
                    ],
                )
                .map_err(|err| ApiError::internal("insert tenant projection", err))?;
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit tenant projection", err))?;

            Ok(TenantProjectionRow {
                external_tenant_id: ext_tenant.clone(),
                external_workspace_id: canonical_ws,
                internal_tenant_id: internal_id,
                display_name: Some(ext_tenant),
                workspace_isolation: isolation.as_str().to_string(),
                is_active: true,
                created_at: now.clone(),
                updated_at: now,
                binding_kind: None,
                bound_by: None,
            })
        })
    }

    /// Explicitly create or update a tenant projection (sync/admin API).
    pub fn upsert_tenant(
        &self,
        external_tenant_id: &str,
        workspace_id: Option<&str>,
        name: Option<&str>,
        isolation_override: Option<WorkspaceIsolation>,
        is_active: Option<bool>,
        explicit_internal_id: Option<&str>,
    ) -> ApiResult<(TenantProjectionRow, bool)> {
        let ext_tenant = validate_external_tenant_input(external_tenant_id)?;
        let ws = normalize_optional_text(workspace_id, "workspace_id")?;
        let display_name = match name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(value) => {
                if value.chars().count() > 200 || value.chars().any(char::is_control) {
                    return Err(ApiError::bad_request(
                        "name must be at most 200 characters without control chars.",
                    ));
                }
                Some(value.to_string())
            }
            None => None,
        };
        let isolation = isolation_override.unwrap_or(self.default_isolation);
        let canonical_ws = canonical_workspace(&ext_tenant, ws.as_deref(), isolation);

        if let Some(custom) = explicit_internal_id {
            validate_tenant_id(custom).map_err(|_| {
                ApiError::bad_request("internal_tenant_id must be 1..=64 chars of [A-Za-z0-9_-].")
            })?;
            if custom == ANONYMOUS_TENANT {
                return Err(ApiError::bad_request(
                    "internal_tenant_id 'anonymous' is reserved.",
                ));
            }
        }

        self.auth.with_connection(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin tenant upsert", err))?;

            let existing = load_tenant_projection(&transaction, &ext_tenant, &canonical_ws)?;
            let created = existing.is_none();

            let internal_id = match (explicit_internal_id, &existing) {
                (Some(custom), Some(current)) => {
                    if current.internal_tenant_id != custom {
                        return Err(ApiError::bad_request(
                            "internal_tenant_id cannot be changed for an existing projection.",
                        ));
                    }
                    custom.to_string()
                }
                (Some(custom), None) => {
                    ensure_internal_id_available_for_new(&transaction, custom, &canonical_ws)?;
                    custom.to_string()
                }
                (None, Some(current)) => current.internal_tenant_id.clone(),
                (None, None) => allocate_internal_tenant_id(&transaction, &ext_tenant, &canonical_ws, isolation)?,
            };

            let active = is_active.unwrap_or_else(|| existing.as_ref().is_none_or(|row| row.is_active));
            let now = now_rfc3339();
            let now_for_insert = now.clone();

            let tenants_name = display_name
                .clone()
                .unwrap_or_else(|| ext_tenant.clone());
            if display_name.is_some() || created {
                transaction
                    .execute(
                        "INSERT INTO tenants (id, name, created_at) VALUES (?1, ?2, ?3) \
                         ON CONFLICT(id) DO UPDATE SET name = excluded.name",
                        params![internal_id, tenants_name, now_for_insert],
                    )
                    .map_err(|err| ApiError::internal("upsert internal tenant", err))?;
            } else {
                transaction
                    .execute(
                        "INSERT INTO tenants (id, name, created_at) VALUES (?1, ?2, ?3) \
                         ON CONFLICT(id) DO NOTHING",
                        params![internal_id, tenants_name, now_for_insert],
                    )
                    .map_err(|err| ApiError::internal("ensure internal tenant", err))?;
            }

            transaction
                .execute(
                    "INSERT INTO tenant_projections \
                     (external_tenant_id, external_workspace_id, internal_tenant_id, display_name, \
                      workspace_isolation, is_active, created_at, updated_at) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7) \
                     ON CONFLICT(external_tenant_id, external_workspace_id) DO UPDATE SET \
                       display_name = COALESCE(excluded.display_name, tenant_projections.display_name), \
                       workspace_isolation = excluded.workspace_isolation, \
                       is_active = excluded.is_active, \
                       updated_at = excluded.updated_at",
                    params![
                        ext_tenant,
                        canonical_ws,
                        internal_id,
                        display_name,
                        isolation.as_str(),
                        if active { 1 } else { 0 },
                        now
                    ],
                )
                .map_err(|err| {
                    if err.to_string().contains("UNIQUE") {
                        ApiError::bad_request(
                            "internal_tenant_id is already bound to another external tenant/workspace.",
                        )
                    } else {
                        ApiError::internal("upsert tenant projection", err)
                    }
                })?;

            let row = load_tenant_projection(&transaction, &ext_tenant, &canonical_ws)
                .map_err(|err| ApiError::internal("reload tenant projection", err))?
                .ok_or_else(|| ApiError::internal("tenant projection", "missing after upsert"))?;
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit tenant upsert", err))?;
            Ok((row, created))
        })
    }

    /// List tenant projection rows (all, or filtered by `external_tenant_id`).
    pub fn list_tenants(
        &self,
        external_tenant_id: Option<&str>,
    ) -> ApiResult<Vec<TenantProjectionRow>> {
        self.auth.with_reader(|connection| {
            let sql = match external_tenant_id {
                Some(_) => format!(
                    "SELECT {PROJECTION_SELECT_COLS} FROM tenant_projections \
                     WHERE external_tenant_id = ?1 \
                     ORDER BY external_tenant_id ASC, external_workspace_id ASC"
                ),
                None => format!(
                    "SELECT {PROJECTION_SELECT_COLS} FROM tenant_projections \
                     ORDER BY external_tenant_id ASC, external_workspace_id ASC"
                ),
            };
            let sql = sql.as_str();
            let mut stmt = connection
                .prepare(sql)
                .map_err(|err| ApiError::internal("prepare list tenant projections", err))?;
            let rows = match external_tenant_id {
                Some(ext) => stmt.query_map(params![ext], row_to_tenant_projection),
                None => stmt.query_map([], row_to_tenant_projection),
            }
            .map_err(|err| ApiError::internal("query tenant projections", err))?;
            let mut items = Vec::new();
            for row in rows {
                items.push(row.map_err(|err| ApiError::internal("read tenant projection", err))?);
            }
            Ok(items)
        })
    }

    pub(super) fn canonical_workspace_key(&self, external_tenant_id: &str, ws: &str) -> String {
        canonical_workspace(external_tenant_id, Some(ws), self.default_isolation)
    }

    pub(super) fn find_tenant_row(
        &self,
        ext_tenant: &str,
        canonical_ws: &str,
    ) -> ApiResult<Option<TenantProjectionRow>> {
        self.auth.with_reader(|connection| {
            load_tenant_projection(connection, ext_tenant, canonical_ws)
                .map_err(|err| ApiError::internal("lookup tenant projection", err))
        })
    }
}

fn canonical_workspace(
    _external_tenant_id: &str,
    workspace_id: Option<&str>,
    isolation: WorkspaceIsolation,
) -> String {
    if isolation == WorkspaceIsolation::Shared {
        return String::new();
    }
    workspace_id.map(str::trim).unwrap_or("").to_string()
}

fn ensure_column(
    connection: &Connection,
    table: &str,
    column: &str,
    col_type: &str,
) -> ApiResult<()> {
    let mut stmt = connection
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|err| ApiError::internal("prepare table_info", err))?;
    let names = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|err| ApiError::internal("query table_info", err))?;
    for name in names {
        let name = name.map_err(|err| ApiError::internal("read table_info", err))?;
        if name == column {
            return Ok(());
        }
    }
    connection
        .execute_batch(&format!(
            "ALTER TABLE {table} ADD COLUMN {column} {col_type}"
        ))
        .map_err(|err| ApiError::internal("add projection column", err))?;
    Ok(())
}

pub(super) fn internal_id_taken(
    connection: &Connection,
    candidate: &str,
) -> rusqlite::Result<bool> {
    if candidate == ANONYMOUS_TENANT {
        return Ok(true);
    }
    let in_projections: bool = connection
        .query_row(
            "SELECT 1 FROM tenant_projections WHERE internal_tenant_id = ?1",
            params![candidate],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if in_projections {
        return Ok(true);
    }
    // Never auto-claim an existing native (non-projected) tenant id.
    let in_tenants: bool = connection
        .query_row(
            "SELECT 1 FROM tenants WHERE id = ?1",
            params![candidate],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    Ok(in_tenants)
}

fn allocate_internal_tenant_id(
    connection: &Connection,
    ext_tenant: &str,
    canonical_ws: &str,
    isolation: WorkspaceIsolation,
) -> ApiResult<String> {
    let base = derive_internal_tenant_id(ext_tenant, Some(canonical_ws), isolation);
    if !internal_id_taken(connection, &base)
        .map_err(|err| ApiError::internal("check tenant id", err))?
    {
        return Ok(base);
    }
    // Clean base was taken (native tenant or hash collision): derive length-prefixed hash.
    let effective_ws = if isolation == WorkspaceIsolation::Shared {
        ""
    } else {
        canonical_ws
    };
    for attempt in 0..=10_000u32 {
        let prefix = clean_prefix(ext_tenant);
        let candidate = format!(
            "{prefix}_{}",
            candidate_hash8(ext_tenant, effective_ws, attempt)
        );
        if !internal_id_taken(connection, &candidate)
            .map_err(|err| ApiError::internal("check tenant id candidate", err))?
        {
            return Ok(candidate);
        }
    }
    Err(ApiError::internal(
        "allocate internal tenant id",
        "exhausted deterministic candidates",
    ))
}

fn ensure_internal_id_available_for_new(
    connection: &Connection,
    custom: &str,
    _canonical_ws: &str,
) -> ApiResult<()> {
    if custom == ANONYMOUS_TENANT {
        return Err(ApiError::bad_request(
            "internal_tenant_id 'anonymous' is reserved.",
        ));
    }
    let in_projections: bool = connection
        .query_row(
            "SELECT 1 FROM tenant_projections WHERE internal_tenant_id = ?1",
            params![custom],
            |_| Ok(true),
        )
        .optional()
        .map_err(|err| ApiError::internal("check projection uniqueness", err))?
        .unwrap_or(false);
    if in_projections {
        return Err(ApiError::bad_request(
            "internal_tenant_id is already bound to another external tenant/workspace.",
        ));
    }
    let in_tenants: bool = connection
        .query_row(
            "SELECT 1 FROM tenants WHERE id = ?1",
            params![custom],
            |_| Ok(true),
        )
        .optional()
        .map_err(|err| ApiError::internal("check native tenant", err))?
        .unwrap_or(false);
    if in_tenants {
        return Err(ApiError::bad_request(
            "internal_tenant_id belongs to an existing non-projected tenant.",
        ));
    }
    Ok(())
}
