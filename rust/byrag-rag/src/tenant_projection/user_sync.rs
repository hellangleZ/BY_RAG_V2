//! External user bulk sync and `Principal` resolution on `TenantProjectionStore`.

use rusqlite::{params, OptionalExtension};

use crate::auth::Principal;
use crate::error::{ApiError, ApiResult};
use crate::tenant_oidc::validate_external_id;
use crate::util::{now_rfc3339, validate_tenant_id};

use super::store::{generate_random_password_hash, normalize_optional_text, TenantProjectionStore};
use super::{
    derive_local_username, derive_service_username, validate_external_tenant_input,
    BulkSyncUsersResult, ExternalUserMappingRow, SyncUserInput, SyncedUserRef, TenantProjectionRow,
    MAX_SYNC_BATCH_USERS,
};

impl TenantProjectionStore {
    /// Bulk idempotent user sync into `(external_tenant_id, workspace_id)`.
    pub fn sync_users(
        &self,
        external_tenant_id: &str,
        workspace_id: Option<&str>,
        items: &[SyncUserInput],
    ) -> ApiResult<BulkSyncUsersResult> {
        if items.len() > MAX_SYNC_BATCH_USERS {
            return Err(ApiError::unprocessable(format!(
                "users batch exceeds the maximum of {MAX_SYNC_BATCH_USERS} items."
            )));
        }
        let projection = self.resolve_tenant(external_tenant_id, workspace_id)?;
        if !projection.is_active {
            return Err(ApiError::forbidden("Projected tenant is deactivated."));
        }
        let internal_tenant_id = projection.internal_tenant_id.clone();

        let mut normalized = Vec::with_capacity(items.len());
        for item in items {
            let euid = item.external_user_id.trim();
            validate_external_id(euid, "external_user_id")?;
            let role = item
                .role
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string);
            if let Some(role_text) = &role {
                if role_text.chars().count() > 100 || role_text.chars().any(char::is_control) {
                    return Err(ApiError::unprocessable(
                        "role must be at most 100 characters without control chars.",
                    ));
                }
            }
            normalized.push((euid.to_string(), role, item.is_active.unwrap_or(true)));
        }

        // Pre-hash passwords for users not yet present in `users`, outside the writer lock.
        let local_names: Vec<String> = normalized
            .iter()
            .map(|(euid, _, _)| derive_local_username(&internal_tenant_id, euid))
            .collect();
        let mut needed: Vec<usize> = Vec::new();
        for (index, local_username) in local_names.iter().enumerate() {
            let already_present =
                self.user_exists_with_tenant(local_username, &internal_tenant_id)?;
            if !already_present && !needed.contains(&index) {
                needed.push(index);
            }
        }
        let cost = self.auth.bcrypt_cost();
        let mut hashes: Vec<Option<String>> = vec![None; normalized.len()];
        for index in &needed {
            hashes[*index] = Some(generate_random_password_hash(cost)?);
        }

        self.auth.with_connection(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin user sync", err))?;
            let now = now_rfc3339();
            let mut created = 0usize;
            let mut updated = 0usize;
            let mut activated = 0usize;
            let mut deactivated = 0usize;
            let mut refs = Vec::with_capacity(normalized.len());

            for (index, (euid, role, active)) in normalized.iter().enumerate() {
                let local_username = &local_names[index];
                let active_int = if *active { 1 } else { 0 };

                let existing: Option<(String, bool)> = transaction
                    .query_row(
                        "SELECT local_username, is_active FROM external_user_mappings \
                         WHERE internal_tenant_id = ?1 AND external_user_id = ?2",
                        params![internal_tenant_id, euid],
                        |row| Ok((row.get(0)?, row.get::<_, i64>(1)? != 0)),
                    )
                    .optional()
                    .map_err(|err| ApiError::internal("lookup external user mapping", err))?;

                let effective_local = match existing {
                    Some((existing_local, was_active)) => {
                        updated += 1;
                        if !was_active && *active {
                            activated += 1;
                        } else if was_active && !*active {
                            deactivated += 1;
                        }
                        transaction
                            .execute(
                                "UPDATE external_user_mappings \
                                 SET is_active = ?1, role = COALESCE(?2, role), updated_at = ?3 \
                                 WHERE internal_tenant_id = ?4 AND external_user_id = ?5",
                                params![active_int, role, now, internal_tenant_id, euid],
                            )
                            .map_err(|err| ApiError::internal("update external user mapping", err))?;
                        existing_local
                    }
                    None => {
                        created += 1;
                        let password_hash = match hashes[index].take() {
                            Some(hash) => hash,
                            None => generate_random_password_hash(cost)?,
                        };
                        transaction
                            .execute(
                                "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at) \
                                 VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(username) DO NOTHING",
                                params![local_username, password_hash, internal_tenant_id, active_int, now],
                            )
                            .map_err(|err| ApiError::internal("insert synced user", err))?;
                        transaction
                            .execute(
                                "INSERT INTO external_user_mappings \
                                 (internal_tenant_id, external_user_id, local_username, is_active, role, created_at, updated_at) \
                                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)",
                                params![internal_tenant_id, euid, local_username, active_int, role, now],
                            )
                            .map_err(|err| ApiError::internal("insert external user mapping", err))?;
                        local_username.clone()
                    }
                };

                transaction
                    .execute(
                        "UPDATE users SET is_active = ?1 WHERE username = ?2",
                        params![active_int, effective_local],
                    )
                    .map_err(|err| ApiError::internal("update synced user active flag", err))?;

                refs.push(SyncedUserRef {
                    external_user_id: euid.clone(),
                    internal_tenant_id: internal_tenant_id.clone(),
                    is_active: *active,
                });
            }

            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit user sync", err))?;
            Ok(BulkSyncUsersResult {
                internal_tenant_id,
                created,
                updated,
                activated,
                deactivated,
                users: refs,
            })
        })
    }

    /// Resolve an external user (or tenant service principal when `None`) into a [`Principal`], enforcing `is_active`.
    pub fn principal_for_external_user(
        &self,
        projection: &TenantProjectionRow,
        external_user_id: Option<&str>,
    ) -> ApiResult<Principal> {
        if !projection.is_active {
            return Err(ApiError::forbidden("Projected tenant is deactivated"));
        }
        validate_tenant_id(&projection.internal_tenant_id)
            .map_err(|_| ApiError::internal("projection mapping", "invalid internal tenant id"))?;
        let internal_tenant_id = &projection.internal_tenant_id;

        match external_user_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            Some(euid) => {
                validate_external_id(euid, "external user id")
                    .map_err(|err| ApiError::bad_request(err.to_string()))?;
                if let Some(mapping) = self.find_user_mapping(internal_tenant_id, euid)? {
                    if !mapping.is_active {
                        return Err(ApiError::forbidden("Inactive user"));
                    }
                    let local_username = mapping.local_username;
                    return self.finish_principal(&local_username, internal_tenant_id);
                }

                // Just-in-time provisioning of a new external user on first login.
                let local_username = derive_local_username(internal_tenant_id, euid);
                let hash = generate_random_password_hash(self.auth.bcrypt_cost())?;
                let now = now_rfc3339();
                self.auth.with_connection(|connection| {
                    connection
                        .execute(
                            "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at) \
                             VALUES (?1, ?2, ?3, 1, ?4) ON CONFLICT(username) DO NOTHING",
                            params![local_username, hash, internal_tenant_id, now],
                        )
                        .map_err(|err| ApiError::internal("jit create synced user", err))?;
                    connection
                        .execute(
                            "INSERT INTO external_user_mappings \
                             (internal_tenant_id, external_user_id, local_username, is_active, created_at, updated_at) \
                             VALUES (?1, ?2, ?3, 1, ?4, ?4) ON CONFLICT(internal_tenant_id, external_user_id) DO NOTHING",
                            params![internal_tenant_id, euid, local_username, now],
                        )
                        .map_err(|err| ApiError::internal("jit create external user mapping", err))?;
                    Ok(())
                })?;

                let mapping = self
                    .find_user_mapping(internal_tenant_id, euid)?
                    .ok_or_else(|| {
                        ApiError::internal("jit provision", "mapping missing after insert")
                    })?;
                if !mapping.is_active {
                    return Err(ApiError::forbidden("Inactive user"));
                }
                self.finish_principal(&mapping.local_username, internal_tenant_id)
            }
            None => {
                let svc_username = derive_service_username(internal_tenant_id);
                let hash = generate_random_password_hash(self.auth.bcrypt_cost())?;
                let now = now_rfc3339();
                self.auth.with_connection(|connection| {
                    connection
                        .execute(
                            "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at) \
                             VALUES (?1, ?2, ?3, 1, ?4) ON CONFLICT(username) DO NOTHING",
                            params![svc_username, hash, internal_tenant_id, now],
                        )
                        .map_err(|err| ApiError::internal("jit create service principal", err))?;
                    Ok(())
                })?;
                self.finish_principal(&svc_username, internal_tenant_id)
            }
        }
    }

    /// List external user mappings for an external tenant (optionally scoped to one workspace).
    pub fn list_users(
        &self,
        external_tenant_id: &str,
        workspace_id: Option<&str>,
    ) -> ApiResult<(Vec<String>, Vec<ExternalUserMappingRow>)> {
        let ext_tenant = validate_external_tenant_input(external_tenant_id)?;
        let ws = normalize_optional_text(workspace_id, "workspace_id")?;

        let internal_ids = self.auth.with_reader(|connection| {
            let mut stmt = connection
                .prepare(
                    "SELECT internal_tenant_id FROM tenant_projections \
                     WHERE external_tenant_id = ?1 ORDER BY external_workspace_id ASC",
                )
                .map_err(|err| ApiError::internal("prepare projection lookup", err))?;
            let rows = stmt
                .query_map(params![ext_tenant], |row| row.get::<_, String>(0))
                .map_err(|err| ApiError::internal("query projection ids", err))?;
            let mut all_ids = Vec::new();
            for row in rows {
                all_ids.push(row.map_err(|err| ApiError::internal("read projection id", err))?);
            }
            Ok(all_ids)
        })?;

        let selected: Vec<String> = match ws.as_deref() {
            Some(ws_id) => {
                let mut found: Vec<String> = Vec::new();
                let mut push_id = |id: String| {
                    if !found.contains(&id) {
                        found.push(id);
                    }
                };
                if let Some(row) = self.find_tenant_row(&ext_tenant, ws_id)? {
                    push_id(row.internal_tenant_id);
                }
                let canonical = self.canonical_workspace_key(&ext_tenant, ws_id);
                if let Some(row) = self.find_tenant_row(&ext_tenant, &canonical)? {
                    push_id(row.internal_tenant_id);
                }
                if let Some(shared) = self.find_tenant_row(&ext_tenant, "")? {
                    if shared.workspace_isolation == "shared" {
                        push_id(shared.internal_tenant_id);
                    }
                }
                found
            }
            None => internal_ids,
        };

        if selected.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        self.auth.with_reader(|connection| {
            let mut mappings = Vec::new();
            for internal_id in &selected {
                let mut stmt = connection
                    .prepare(
                        "SELECT internal_tenant_id, external_user_id, local_username, is_active, role, created_at, updated_at \
                         FROM external_user_mappings WHERE internal_tenant_id = ?1 \
                         ORDER BY id ASC",
                    )
                    .map_err(|err| ApiError::internal("prepare list synced users", err))?;
                let rows = stmt
                    .query_map(params![internal_id], |row| {
                        Ok(ExternalUserMappingRow {
                            internal_tenant_id: row.get(0)?,
                            external_user_id: row.get(1)?,
                            local_username: row.get(2)?,
                            is_active: row.get::<_, i64>(3)? != 0,
                            role: row.get(4)?,
                            created_at: row.get(5)?,
                            updated_at: row.get(6)?,
                        })
                    })
                    .map_err(|err| ApiError::internal("query synced users", err))?;
                for row in rows {
                    mappings.push(row.map_err(|err| ApiError::internal("read synced user", err))?);
                }
            }
            Ok((selected, mappings))
        })
    }

    fn find_user_mapping(
        &self,
        internal_tenant_id: &str,
        euid: &str,
    ) -> ApiResult<Option<ExternalUserMappingRow>> {
        self.auth.with_reader(|connection| {
            connection
                .query_row(
                    "SELECT internal_tenant_id, external_user_id, local_username, is_active, role, created_at, updated_at \
                     FROM external_user_mappings WHERE internal_tenant_id = ?1 AND external_user_id = ?2",
                    params![internal_tenant_id, euid],
                    |row| {
                        Ok(ExternalUserMappingRow {
                            internal_tenant_id: row.get(0)?,
                            external_user_id: row.get(1)?,
                            local_username: row.get(2)?,
                            is_active: row.get::<_, i64>(3)? != 0,
                            role: row.get(4)?,
                            created_at: row.get(5)?,
                            updated_at: row.get(6)?,
                        })
                    },
                )
                .optional()
                .map_err(|err| ApiError::internal("lookup external user mapping", err))
        })
    }

    fn user_exists_with_tenant(&self, username: &str, tenant_id: &str) -> ApiResult<bool> {
        self.auth.with_reader(|connection| {
            let found: Option<i64> = connection
                .query_row(
                    "SELECT 1 FROM users WHERE username = ?1 AND tenant_id = ?2",
                    params![username, tenant_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(|err| ApiError::internal("check existing user", err))?;
            Ok(found.is_some())
        })
    }

    fn finish_principal(
        &self,
        local_username: &str,
        internal_tenant_id: &str,
    ) -> ApiResult<Principal> {
        // Reads `users` directly (fresh, non-cached) to verify the user row is still active.
        let active: Option<bool> = self.auth.with_reader(|connection| {
            connection
                .query_row(
                    "SELECT is_active FROM users WHERE username = ?1 AND tenant_id = ?2",
                    params![local_username, internal_tenant_id],
                    |row| Ok(row.get::<_, i64>(0)? != 0),
                )
                .optional()
                .map_err(|err| ApiError::internal("check synced user active", err))
        })?;
        match active {
            Some(true) => Ok(Principal {
                username: local_username.to_string(),
                tenant_id: internal_tenant_id.to_string(),
            }),
            Some(false) => Err(ApiError::forbidden("Inactive user")),
            None => Err(ApiError::unauthorized("Projected user record is missing")),
        }
    }
}
