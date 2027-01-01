//! Regression tests for upgrading pre-PR#16 (`5844e7b`) SQLite databases in place.
//!
//! PR #16 added `tenant_projections.binding_kind` / `bound_by` and also added
//! `CREATE INDEX idx_tenant_projections_binding_kind` to `PROJECTION_SCHEMA_SQL`.
//! Because `CREATE TABLE IF NOT EXISTS` is a no-op on existing tables, running that
//! `CREATE INDEX` before `ensure_column` crashes startup with
//! `no such column: binding_kind` on every pre-PR#16 `auth.db`.
//!
//! These tests build a real SQLite file on disk using the exact verbatim DDL from
//! commit `5844e7b` (PR #14, right before PR #16 merged) with realistic existing
//! rows, then open it through `AuthStore` + `TenantProjectionStore::open`.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use byrag_rag::auth::{hash_password, AuthStore};
use byrag_rag::config::{AuthConfig, Secret, WorkspaceIsolation};
use byrag_rag::tenant_projection::{SyncUserInput, TenantProjectionStore};
use rusqlite::Connection;

/// Verbatim `tenants` + `users` DDL from `5844e7b` (`src/auth/mod.rs` `SCHEMA_SQL`).
const LEGACY_AUTH_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS tenants (
  id         TEXT PRIMARY KEY,
  name       TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  username        TEXT NOT NULL UNIQUE,
  hashed_password TEXT NOT NULL,
  tenant_id       TEXT NOT NULL,
  is_active       INTEGER NOT NULL DEFAULT 1,
  created_at      TEXT NOT NULL,
  FOREIGN KEY (tenant_id) REFERENCES tenants(id)
);
CREATE INDEX IF NOT EXISTS idx_users_tenant_id ON users(tenant_id);
"#;

/// Verbatim `PROJECTION_SCHEMA_SQL` from `5844e7b` (`src/tenant_projection/store.rs`).
/// Note: `tenant_projections` has NO `binding_kind` / `bound_by` columns.
const LEGACY_PROJECTION_SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS tenant_projections (
  external_tenant_id     TEXT NOT NULL,
  external_workspace_id  TEXT NOT NULL DEFAULT '',
  internal_tenant_id     TEXT NOT NULL,
  display_name           TEXT,
  workspace_isolation    TEXT NOT NULL DEFAULT 'separate',
  is_active              INTEGER NOT NULL DEFAULT 1,
  created_at             TEXT NOT NULL,
  updated_at             TEXT NOT NULL,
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
"#;

const NATIVE_TENANT_ID: &str = "native-tenant-01";
const AUTO_INTERNAL_TENANT_ID: &str = "ext-corp-7f3a9c1b";
const LEGACY_DISPLAY_NAME: &str = "Ext Corp Production Corpus";

fn column_names(connection: &Connection, table: &str) -> Vec<String> {
    let mut stmt = connection
        .prepare(&format!("PRAGMA table_info({table})"))
        .expect("prepare table_info");
    let names = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .expect("query table_info")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect column names");
    names
}

fn index_names(connection: &Connection, table: &str) -> Vec<String> {
    let mut stmt = connection
        .prepare(&format!("PRAGMA index_list({table})"))
        .expect("prepare index_list");
    let names = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .expect("query index_list")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect index names");
    names
}

/// Build a legacy on-disk `auth.db` at pre-PR#16 schema with existing tenants/users/projections.
fn create_legacy_db(db_path: &Path, omit_display_name: bool) {
    let connection = Connection::open(db_path).expect("open legacy sqlite file");
    connection
        .execute_batch(LEGACY_AUTH_SCHEMA_SQL)
        .expect("apply legacy auth DDL");
    connection
        .execute_batch(LEGACY_PROJECTION_SCHEMA_SQL)
        .expect("apply legacy projection DDL");
    if omit_display_name {
        // Simulate an even older deployment where `display_name` also had to be added.
        connection
            .execute_batch("ALTER TABLE tenant_projections DROP COLUMN display_name")
            .expect("drop display_name for legacy variant");
    }

    connection
        .execute(
            "INSERT INTO tenants (id, name, created_at) VALUES (?1, ?2, '2026-11-01T00:00:00Z')",
            (NATIVE_TENANT_ID, "Native Enterprise Tenant"),
        )
        .expect("insert native tenant");
    connection
        .execute(
            "INSERT INTO tenants (id, name, created_at) VALUES (?1, ?2, '2026-11-02T00:00:00Z')",
            (AUTO_INTERNAL_TENANT_ID, LEGACY_DISPLAY_NAME),
        )
        .expect("insert projected internal tenant");

    let hash = hash_password("LegacyPass123!", 4).expect("hash legacy password");
    for (username, tenant_id) in [
        ("native.admin", NATIVE_TENANT_ID),
        ("legacy.owner", NATIVE_TENANT_ID),
    ] {
        connection
            .execute(
                "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at) \
                 VALUES (?1, ?2, ?3, 1, '2026-11-03T00:00:00Z')",
                rusqlite::params![username, hash, tenant_id],
            )
            .expect("insert legacy user");
    }

    if omit_display_name {
        connection
            .execute(
                "INSERT INTO tenant_projections \
                 (external_tenant_id, external_workspace_id, internal_tenant_id, \
                  workspace_isolation, is_active, created_at, updated_at) \
                 VALUES ('ext-corp', '', ?1, 'separate', 1, \
                         '2026-11-02T00:00:00Z', '2026-11-04T00:00:00Z')",
                rusqlite::params![AUTO_INTERNAL_TENANT_ID],
            )
            .expect("insert legacy projection without display_name");
    } else {
        connection
            .execute(
                "INSERT INTO tenant_projections \
                 (external_tenant_id, external_workspace_id, internal_tenant_id, display_name, \
                  workspace_isolation, is_active, created_at, updated_at) \
                 VALUES ('ext-corp', '', ?1, ?2, 'separate', 1, \
                         '2026-11-02T00:00:00Z', '2026-11-04T00:00:00Z')",
                rusqlite::params![AUTO_INTERNAL_TENANT_ID, LEGACY_DISPLAY_NAME],
            )
            .expect("insert legacy projection");
    }

    // Sanity-check the fixture really is pre-PR#16 before the store touches it.
    let projection_cols = column_names(&connection, "tenant_projections");
    assert!(!projection_cols.iter().any(|c| c == "binding_kind"));
    assert!(!projection_cols.iter().any(|c| c == "bound_by"));
    assert!(!index_names(&connection, "tenant_projections")
        .iter()
        .any(|name| name == "idx_tenant_projections_binding_kind"));
    // Drop cleanly so WAL/journal handles are closed before AuthStore reopens.
    drop(connection);
}

fn auth_config(db_path: &Path) -> AuthConfig {
    AuthConfig {
        secret: Secret::new("migration-test-secret-key-0123456789"),
        db_path: db_path.to_path_buf(),
        allow_anonymous: false,
        token_ttl: Duration::from_secs(3600),
        bcrypt_cost: 4,
    }
}

#[test]
fn pre_pr16_database_migrates_preserving_data_and_supports_reopen_binding_and_sync() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("auth.db");
    create_legacy_db(&db_path, false);

    // 1. Open AuthStore + TenantProjectionStore on the legacy DB (RED before fix).
    let auth =
        Arc::new(AuthStore::open(auth_config(&db_path)).expect("open AuthStore on legacy DB"));
    let store = TenantProjectionStore::open(Arc::clone(&auth), WorkspaceIsolation::Separate)
        .expect("TenantProjectionStore::open must succeed on pre-PR#16 DB");

    // 2. Required columns + index exist after migration.
    let raw = Connection::open(&db_path).expect("inspect migrated DB");
    let cols = column_names(&raw, "tenant_projections");
    for required in ["display_name", "binding_kind", "bound_by"] {
        assert!(
            cols.iter().any(|c| c == required),
            "missing migrated column {required} in {cols:?}"
        );
    }
    let indexes = index_names(&raw, "tenant_projections");
    assert!(
        indexes
            .iter()
            .any(|name| name == "idx_tenant_projections_binding_kind"),
        "idx_tenant_projections_binding_kind missing from {indexes:?}"
    );
    drop(raw);

    // 3. Pre-existing tenants, users, and projection rows survive untouched.
    assert_eq!(auth.tenant_count().expect("tenant_count"), 2);
    let token = auth
        .login("native.admin", "LegacyPass123!")
        .expect("legacy password login still works");
    assert!(!token.is_empty());
    let legacy_user = auth.user_public("legacy.owner").expect("legacy user");
    assert_eq!(legacy_user.tenant_id, NATIVE_TENANT_ID);
    assert!(legacy_user.is_active);

    let rows = store
        .list_tenants(Some("ext-corp"))
        .expect("list migrated projections");
    assert_eq!(rows.len(), 1);
    let row = &rows[0];
    assert_eq!(row.external_tenant_id, "ext-corp");
    assert_eq!(row.external_workspace_id, "");
    assert_eq!(row.internal_tenant_id, AUTO_INTERNAL_TENANT_ID);
    assert!(row.is_active);
    assert_eq!(row.display_name.as_deref(), Some(LEGACY_DISPLAY_NAME));
    assert_eq!(row.binding_kind, None);
    assert_eq!(row.bound_by, None);

    // 4. Second reopen (idempotent, e.g. second process starting on migrated DB).
    drop(store);
    drop(auth);
    let auth2 =
        Arc::new(AuthStore::open(auth_config(&db_path)).expect("reopen AuthStore on migrated DB"));
    let store2 = TenantProjectionStore::open(Arc::clone(&auth2), WorkspaceIsolation::Separate)
        .expect("second TenantProjectionStore::open is idempotent");
    assert_eq!(auth2.tenant_count().expect("tenant_count after reopen"), 2);

    // 5. Binding (master key + invite), unbind, and user sync all work on migrated DB.
    let fresh_native = auth2
        .register("fresh.admin", "FreshPass123!", Some("Fresh Native Tenant"))
        .expect("register fresh native tenant on migrated DB");
    let (fresh_bound, fresh_created) = store2
        .create_master_binding("fresh-ext-corp", &fresh_native.tenant_id)
        .expect("fresh master binding on migrated DB");
    assert!(fresh_created);
    assert_eq!(fresh_bound.binding_kind.as_deref(), Some("master"));

    let (bound, created) = store2
        .create_master_binding("ext-corp", NATIVE_TENANT_ID)
        .expect("master binding on migrated DB");
    // Existing auto-projection row is rebound in place (`created == false` by API contract).
    assert!(!created);
    assert_eq!(bound.internal_tenant_id, NATIVE_TENANT_ID);
    assert_eq!(bound.binding_kind.as_deref(), Some("master"));
    assert_eq!(store2.list_bindings().expect("list bindings").len(), 2);

    let unbound_fresh = store2
        .unbind("fresh-ext-corp", None)
        .expect("unbind fresh master binding");
    assert_eq!(unbound_fresh, fresh_native.tenant_id);

    let unbound = store2
        .unbind("ext-corp", None)
        .expect("unbind master binding");
    assert_eq!(unbound, NATIVE_TENANT_ID);
    assert!(store2
        .list_bindings()
        .expect("list bindings after unbind")
        .is_empty());

    let invite = store2
        .create_invite(
            NATIVE_TENANT_ID,
            "native.admin",
            Some(3600),
            Some("invite-corp"),
        )
        .expect("create invite on migrated DB");
    let redeemed = store2
        .redeem_invite(&invite.invite_token, "invite-corp")
        .expect("redeem invite on migrated DB");
    assert_eq!(redeemed.internal_tenant_id, NATIVE_TENANT_ID);
    assert_eq!(redeemed.binding_kind.as_deref(), Some("invite"));

    // Auto-projection for a brand-new external tenant resolves cleanly.
    let resolved = store2
        .resolve_tenant("brand-new-corp", Some("ws-a"))
        .expect("resolve tenant on migrated DB");
    assert!(resolved.is_active);
    assert!(resolved.binding_kind.is_none());

    let sync = store2
        .sync_users(
            "ext-corp",
            None,
            &[
                SyncUserInput {
                    external_user_id: "alice@ext-corp.example".to_string(),
                    role: Some("editor".to_string()),
                    is_active: Some(true),
                    name: None,
                },
                SyncUserInput {
                    external_user_id: "bob@ext-corp.example".to_string(),
                    role: None,
                    is_active: Some(false),
                    name: None,
                },
            ],
        )
        .expect("sync users on migrated DB");
    assert_eq!(sync.created, 2);
    let (_ids, mapped_users) = store2
        .list_users("ext-corp", None)
        .expect("list users on migrated DB");
    assert_eq!(mapped_users.len(), 2);
}

#[test]
fn table_missing_display_name_also_migrates_and_preserves_rows() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("auth.db");
    create_legacy_db(&db_path, true);

    let auth = Arc::new(AuthStore::open(auth_config(&db_path)).expect("open AuthStore"));
    let store = TenantProjectionStore::open(auth, WorkspaceIsolation::Separate)
        .expect("migration must also add missing display_name before indexes/queries");

    let rows = store
        .list_tenants(Some("ext-corp"))
        .expect("list projections after display_name migration");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].internal_tenant_id, AUTO_INTERNAL_TENANT_ID);
    assert_eq!(rows[0].display_name, None);
    assert!(rows[0].is_active);
}
