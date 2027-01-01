//! Tenant member operations on [`crate::auth::AuthStore`] (port of `auth.create_user`,
//! `auth.list_tenant_users` and `auth.get_tenant_info` in `auth.py`).

use serde_json::{json, Value};

use crate::auth::{hash_password, is_valid_username, UserPublic};
use crate::error::{ApiError, ApiResult};
use crate::util::now_rfc3339;

impl crate::auth::AuthStore {
    /// Create a user inside an existing `tenant_id` (used by `POST /api/tenant/users`).
    ///
    /// Username and password are validated and hashed before touching the
    /// database. Client-supplied `tenant_id` never comes from the request body
    /// on that route — callers pass `principal.tenant_id`.
    pub fn create_in_tenant(
        &self,
        username: &str,
        password: &str,
        tenant_id: &str,
    ) -> ApiResult<UserPublic> {
        if !is_valid_username(username) {
            return Err(ApiError::bad_request(
                "Invalid username. Use 3-64 chars of [A-Za-z0-9_.@+-].",
            ));
        }
        let dup: bool = self.with_connection(|connection| {
            Ok(connection
                .query_row("SELECT 1 FROM users WHERE username = ?1", [username], |_| Ok(true))
                .unwrap_or(false))
        })?;
        if dup {
            return Err(ApiError::bad_request("Username already exists."));
        }
        let hashed = hash_password(password, self.bcrypt_cost())?;
        self.with_connection(|connection| {
            let tenant_exists: bool = connection
                .query_row("SELECT 1 FROM tenants WHERE id = ?1", [tenant_id], |_| {
                    Ok(true)
                })
                .or_else(|err| match err {
                    rusqlite::Error::QueryReturnedNoRows => Ok(false),
                    other => Err(other),
                })
                .map_err(|err| ApiError::internal("lookup tenant", err))?;
            if !tenant_exists {
                return Err(ApiError::bad_request("Unknown tenant_id."));
            }
            let exists: bool = connection
                .query_row(
                    "SELECT 1 FROM users WHERE username = ?1",
                    [username],
                    |_| Ok(true),
                )
                .or_else(|err| match err {
                    rusqlite::Error::QueryReturnedNoRows => Ok(false),
                    other => Err(other),
                })
                .map_err(|err| ApiError::internal("lookup user", err))?;
            if exists {
                return Err(ApiError::bad_request("Username already exists."));
            }
            let inserted = connection.execute(
                "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at)
                 VALUES (?1, ?2, ?3, 1, ?4)",
                rusqlite::params![username, hashed, tenant_id, now_rfc3339()],
            );
            match inserted {
                Ok(_) => Ok(UserPublic {
                    id: connection.last_insert_rowid(),
                    username: username.to_string(),
                    tenant_id: tenant_id.to_string(),
                    is_active: true,
                }),
                Err(err) if err.to_string().contains("UNIQUE") => {
                    Err(ApiError::bad_request("Username already exists."))
                }
                Err(err) => Err(ApiError::internal("create tenant user", err)),
            }
        })
    }

    /// Members of `tenant_id` ordered by `id ASC` (`TenantMemberPublic` fields).
    pub fn list_tenant_users(&self, tenant_id: &str) -> ApiResult<Vec<Value>> {
        self.with_connection(|connection| {
            let mut statement = connection
                .prepare(
                    "SELECT id, username, tenant_id, is_active, created_at FROM users \
                     WHERE tenant_id = ?1 ORDER BY id ASC",
                )
                .map_err(|err| ApiError::internal("prepare list tenant users", err))?;
            let rows = statement
                .query_map([tenant_id], |row| {
                    Ok(json!({
                        "id": row.get::<_, i64>(0)?,
                        "username": row.get::<_, String>(1)?,
                        "tenant_id": row.get::<_, String>(2)?,
                        "is_active": row.get::<_, i64>(3)? != 0,
                        "created_at": row.get::<_, String>(4)?,
                    }))
                })
                .map_err(|err| ApiError::internal("query tenant users", err))?;
            let mut users = Vec::new();
            for row in rows {
                users.push(row.map_err(|err| ApiError::internal("read tenant user row", err))?);
            }
            Ok(users)
        })
    }

    /// Display name of `tenant_id`, or `None` when the tenant row does not exist.
    pub fn tenant_name(&self, tenant_id: &str) -> ApiResult<Option<String>> {
        self.with_connection(|connection| {
            connection
                .query_row(
                    "SELECT name FROM tenants WHERE id = ?1",
                    [tenant_id],
                    |row| row.get::<_, String>(0),
                )
                .map(Some)
                .or_else(|err| match err {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    other => Err(ApiError::internal("lookup tenant name", other)),
                })
        })
    }
}
