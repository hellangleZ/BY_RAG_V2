//! JWT authentication and the tenant/user store (port of `auth.py`).
//!
//! * users and tenants live in SQLite (`AUTH_DB_PATH`);
//! * passwords are hashed with bcrypt (72-byte truncation, as bcrypt requires);
//! * access tokens are HS256 JWTs carrying `sub`, `tenant_id` and `exp`;
//! * the signing key comes from `BYRAG_AUTH_SECRET_KEY`. Without it a random
//!   per-process key is used, which is safe but invalidates tokens on restart.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use jsonwebtoken::{Algorithm, DecodingKey, EncodingKey, Header, Validation};
use rusqlite::{Connection, OpenFlags};
use serde::{Deserialize, Serialize};

use crate::config::{AuthConfig, Secret};
use crate::error::{ApiError, ApiResult};
use crate::util::now_rfc3339;

/// Tenant id used for unauthenticated requests when `BYRAG_ALLOW_ANON=1`.
pub const ANONYMOUS_TENANT: &str = "anonymous";
/// bcrypt only hashes the first 72 bytes of a password.
const BCRYPT_MAX_BYTES: usize = 72;

/// JWT claims.
///
/// Python `get_current_user` requires only `sub`; `tenant_id` is optional in
/// tokens and `exp` is validated only when present (PyJWT default options).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Claims {
    /// Username.
    pub sub: String,
    /// Tenant id (omitted by `auth.create_access_token({"sub": ...})`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    /// Expiry, seconds since the Unix epoch (optional in PyJWT decode).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp: Option<u64>,
}

/// A user, as returned by `/api/me` and `/api/auth/register`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UserPublic {
    /// Row id.
    pub id: i64,
    /// Username.
    pub username: String,
    /// Tenant id.
    pub tenant_id: String,
    /// Whether the account is active.
    pub is_active: bool,
}

/// The authenticated caller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Principal {
    /// Username, or `anonymous`.
    pub username: String,
    /// Tenant id.
    pub tenant_id: String,
}

impl Principal {
    /// The anonymous caller (only reachable when `BYRAG_ALLOW_ANON=1`).
    pub fn anonymous() -> Self {
        Self {
            username: ANONYMOUS_TENANT.to_string(),
            tenant_id: ANONYMOUS_TENANT.to_string(),
        }
    }
}

/// `true` for usernames of 3–64 characters from `[A-Za-z0-9_.@+-]`.
pub fn is_valid_username(username: &str) -> bool {
    let length = username.chars().count();
    (3..=64).contains(&length)
        && username
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '@' | '+' | '-'))
}

/// Validate password strength: at least 8 characters with an uppercase letter,
/// a lowercase letter and a digit.
pub fn validate_password(password: &str) -> ApiResult<()> {
    if password.is_empty() {
        return Err(ApiError::bad_request("Password must not be empty."));
    }
    if password.chars().count() < 8 {
        return Err(ApiError::bad_request(
            "Password must be at least 8 characters.",
        ));
    }
    let has_lower = password.chars().any(|ch| ch.is_ascii_lowercase());
    let has_upper = password.chars().any(|ch| ch.is_ascii_uppercase());
    let has_digit = password.chars().any(|ch| ch.is_ascii_digit());
    if !(has_lower && has_upper && has_digit) {
        return Err(ApiError::bad_request(
            "Password must contain at least one uppercase letter, one lowercase letter, and one digit.",
        ));
    }
    Ok(())
}

fn bcrypt_bytes(password: &str) -> &[u8] {
    let bytes = password.as_bytes();
    if bytes.len() <= BCRYPT_MAX_BYTES {
        return bytes;
    }
    // Truncate on a character boundary at or below the limit.
    let mut end = BCRYPT_MAX_BYTES;
    while end > 0 && !password.is_char_boundary(end) {
        end -= 1;
    }
    &bytes[..end]
}

/// Hash a password after validating its strength.
pub fn hash_password(password: &str, cost: u32) -> ApiResult<String> {
    validate_password(password)?;
    bcrypt::hash(bcrypt_bytes(password), cost)
        .map_err(|err| ApiError::internal("hash password", err))
}

/// Verify a password against a bcrypt hash. A malformed hash verifies as `false`.
pub fn verify_password(password: &str, hashed: &str) -> bool {
    bcrypt::verify(bcrypt_bytes(password), hashed).unwrap_or(false)
}

fn open_connection(path: &Path, create: bool) -> rusqlite::Result<Connection> {
    let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    if create {
        flags |= OpenFlags::SQLITE_OPEN_CREATE;
    }
    let connection = Connection::open_with_flags(path, flags)?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "busy_timeout", 15_000)?;
    connection.pragma_update(None, "foreign_keys", "ON")?;
    Ok(connection)
}

/// Open a read-only pooled connection: WAL snapshot reads never block the writer,
/// `query_only` prevents accidental writes, and `busy_timeout` absorbs brief
/// checkpoint locks.
fn open_reader_connection(path: &Path) -> rusqlite::Result<Connection> {
    let connection = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "busy_timeout", 5_000)?;
    connection.pragma_update(None, "foreign_keys", "ON")?;
    connection.pragma_update(None, "query_only", "ON")?;
    Ok(connection)
}

const SCHEMA_SQL: &str = r#"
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

/// Maximum idle reader connections kept for read-only auth lookups.
const MAX_READER_CONNECTIONS: usize = 8;

/// The tenant/user store and token authority.
pub struct AuthStore {
    config: AuthConfig,
    connection: Mutex<Connection>,
    readers: Mutex<Vec<Connection>>,
    max_readers: usize,
    encoding_key: EncodingKey,
    decoding_key: DecodingKey,
}

impl std::fmt::Debug for AuthStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthStore")
            .field("db_path", &self.config.db_path)
            .field("allow_anonymous", &self.config.allow_anonymous)
            .finish_non_exhaustive()
    }
}

impl AuthStore {
    /// Open (creating if needed) the auth database and apply the schema.
    pub fn open(config: AuthConfig) -> ApiResult<Self> {
        if let Some(parent) = config.db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|err| ApiError::internal("create auth directory", err))?;
            }
        }
        let connection = open_connection(&config.db_path, true)
            .map_err(|err| ApiError::internal("open auth database", err))?;
        connection
            .execute_batch(SCHEMA_SQL)
            .map_err(|err| ApiError::internal("apply auth schema", err))?;
        let encoding_key = EncodingKey::from_secret(config.secret.expose().as_bytes());
        let decoding_key = DecodingKey::from_secret(config.secret.expose().as_bytes());
        Ok(Self {
            config,
            connection: Mutex::new(connection),
            readers: Mutex::new(Vec::new()),
            max_readers: MAX_READER_CONNECTIONS,
            encoding_key,
            decoding_key,
        })
    }

    /// The configured signing secret (never logged).
    pub fn secret(&self) -> &Secret {
        &self.config.secret
    }

    /// Whether unauthenticated requests are accepted (dev only).
    pub fn allows_anonymous(&self) -> bool {
        self.config.allow_anonymous
    }

    pub(crate) fn with_connection<T, F>(&self, f: F) -> ApiResult<T>
    where
        F: FnOnce(&Connection) -> ApiResult<T>,
    {
        let guard = self
            .connection
            .lock()
            .map_err(|_| ApiError::internal("auth database", "poisoned"))?;
        f(&guard)
    }

    /// Run a read-only query on a pooled reader connection.
    ///
    /// The pool mutex is held only for `pop()` / `push()`, never across SQL, so
    /// concurrent `authenticate` / `user_public` calls execute in parallel on
    /// separate SQLite connections in WAL mode.
    pub(crate) fn with_reader<T, F>(&self, f: F) -> ApiResult<T>
    where
        F: FnOnce(&Connection) -> ApiResult<T>,
    {
        let pooled = self
            .readers
            .lock()
            .map_err(|_| ApiError::internal("auth database", "reader pool poisoned"))?
            .pop();
        let connection = match pooled {
            Some(connection) => connection,
            None => open_reader_connection(&self.config.db_path)
                .map_err(|err| ApiError::internal("open auth reader", err))?,
        };
        let result = f(&connection);
        {
            let mut pool = self
                .readers
                .lock()
                .map_err(|_| ApiError::internal("auth database", "reader pool poisoned"))?;
            if pool.len() < self.max_readers {
                pool.push(connection);
            }
        }
        result
    }

    /// Create a tenant. Returns its id.
    fn create_tenant(connection: &Connection, name: &str) -> ApiResult<String> {
        let tenant_id = uuid::Uuid::new_v4().simple().to_string();
        connection
            .execute(
                "INSERT INTO tenants (id, name, created_at) VALUES (?1, ?2, ?3)",
                rusqlite::params![tenant_id, name, now_rfc3339()],
            )
            .map_err(|err| ApiError::internal("create tenant", err))?;
        Ok(tenant_id)
    }

    /// Register a user in a brand-new tenant (client-supplied tenant ids are ignored).
    ///
    /// The password is validated and hashed before anything is written, so a
    /// rejected registration never leaves an orphan tenant behind.
    pub fn register(
        &self,
        username: &str,
        password: &str,
        tenant_name: Option<&str>,
    ) -> ApiResult<UserPublic> {
        if !is_valid_username(username) {
            return Err(ApiError::bad_request(
                "Invalid username. Use 3-64 chars of [A-Za-z0-9_.@+-].",
            ));
        }
        // Python `auth.create_user` checks duplicate username BEFORE hashing/validating
        // password strength, so duplicate accounts report "already exists" first.
        let dup: bool = self.with_connection(|connection| {
            Ok(connection
                .query_row("SELECT 1 FROM users WHERE username = ?1", [username], |_| Ok(true))
                .unwrap_or(false))
        })?;
        if dup {
            return Err(ApiError::bad_request("Username already exists."));
        }
        let hashed = hash_password(password, self.config.bcrypt_cost)?;
        self.with_connection(|connection| {
            let exists: Option<i64> = connection
                .query_row(
                    "SELECT 1 FROM users WHERE username = ?1",
                    [username],
                    |row| row.get(0),
                )
                .ok();
            if exists.is_some() {
                return Err(ApiError::bad_request("Username already exists."));
            }
            let display_name = tenant_name
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .unwrap_or(username);
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin transaction", err))?;
            let tenant_id = Self::create_tenant(&transaction, display_name)?;
            let inserted = transaction.execute(
                "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at)
                 VALUES (?1, ?2, ?3, 1, ?4)",
                rusqlite::params![username, hashed, tenant_id, now_rfc3339()],
            );
            let id = match inserted {
                Ok(_) => transaction.last_insert_rowid(),
                Err(err) => {
                    let _ = transaction.rollback();
                    if err.to_string().contains("UNIQUE") {
                        return Err(ApiError::bad_request("Username already exists."));
                    }
                    return Err(ApiError::internal("create user", err));
                }
            };
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit registration", err))?;
            Ok(UserPublic {
                id,
                username: username.to_string(),
                tenant_id,
                is_active: true,
            })
        })
    }

    /// Check credentials and issue an access token.
    pub fn login(&self, username: &str, password: &str) -> ApiResult<String> {
        let user = self
            .find_user(username)?
            .ok_or_else(|| ApiError::unauthorized("Incorrect username or password"))?;
        if !user.is_active || !verify_password(password, &user.hashed_password) {
            return Err(ApiError::unauthorized("Incorrect username or password"));
        }
        self.issue_token(&user.username, &user.tenant_id)
    }

    /// Issue an HS256 access token for `(username, tenant_id)`.
    pub fn issue_token(&self, username: &str, tenant_id: &str) -> ApiResult<String> {
        let expires = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|err| ApiError::internal("system clock", err))?
            + self.config.token_ttl;
        let claims = Claims {
            sub: username.to_string(),
            tenant_id: Some(tenant_id.to_string()),
            exp: Some(expires.as_secs()),
        };
        jsonwebtoken::encode(&Header::new(Algorithm::HS256), &claims, &self.encoding_key)
            .map_err(|err| ApiError::internal("sign token", err))
    }

    /// bcrypt work factor configured for this store.
    pub(crate) fn bcrypt_cost(&self) -> u32 {
        self.config.bcrypt_cost
    }

    /// Decode and verify a token, then confirm the user still exists and is active.
    ///
    /// Matches Python `get_current_user`: only `sub` is required in claims;
    /// `exp` is validated when present (PyJWT default allows tokens without `exp`);
    /// `tenant_id` always comes from the database row (a `tenant_id` claim in the
    /// token is ignored, matching Python `get_current_user`).
    pub fn authenticate(&self, token: &str) -> ApiResult<Principal> {
        let mut validation = Validation::new(Algorithm::HS256);
        validation.validate_exp = true;
        validation.validate_nbf = true;
        validation.leeway = 0;
        // PyJWT allows tokens without `exp` (validated only when present); `sub`
        // is required and checked against `payload.get("sub")` like Python.
        validation.set_required_spec_claims(&["sub"]);
        let token_data = jsonwebtoken::decode::<Claims>(token, &self.decoding_key, &validation)
            .map_err(|_| ApiError::unauthorized("Could not validate credentials"))?;
        let claims = token_data.claims;
        if claims.sub.trim().is_empty() {
            return Err(ApiError::unauthorized("Could not validate credentials"));
        }
        if let Some(exp) = claims.exp {
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|elapsed| elapsed.as_secs())
                .unwrap_or(0);
            if exp <= now {
                return Err(ApiError::unauthorized("Could not validate credentials"));
            }
        }
        let user = self
            .find_user(&claims.sub)?
            .ok_or_else(|| ApiError::unauthorized("Could not validate credentials"))?;
        if !user.is_active {
            return Err(ApiError::forbidden("Inactive user"));
        }
        // Python `get_current_user` (`auth.py`) resolves `tenant_id` from the DB row
        // looked up by `sub`; any `tenant_id` in the signed JWT payload is ignored
        // (it cannot change which tenant the caller belongs to).
        Ok(Principal {
            username: user.username,
            tenant_id: user.tenant_id,
        })
    }

    fn find_user(&self, username: &str) -> ApiResult<Option<UserRow>> {
        self.with_reader(|connection| {
            connection
                .query_row(
                    "SELECT id, username, hashed_password, tenant_id, is_active FROM users WHERE username = ?1",
                    [username],
                    |row| {
                        Ok(UserRow {
                            id: row.get(0)?,
                            username: row.get(1)?,
                            hashed_password: row.get(2)?,
                            tenant_id: row.get(3)?,
                            is_active: row.get::<_, i64>(4)? != 0,
                        })
                    },
                )
                .map(Some)
                .or_else(|err| match err {
                    rusqlite::Error::QueryReturnedNoRows => Ok(None),
                    other => Err(ApiError::internal("lookup user", other)),
                })
        })
    }

    /// The stored profile of a user, by username.
    pub fn user_public(&self, username: &str) -> ApiResult<UserPublic> {
        let user = self
            .find_user(username)?
            .ok_or_else(|| ApiError::unauthorized("Could not validate credentials"))?;
        Ok(UserPublic {
            id: user.id,
            username: user.username,
            tenant_id: user.tenant_id,
            is_active: user.is_active,
        })
    }

    /// Number of tenants (used for diagnostics).
    pub fn tenant_count(&self) -> ApiResult<i64> {
        self.with_reader(|connection| {
            connection
                .query_row("SELECT COUNT(*) FROM tenants", [], |row| row.get(0))
                .map_err(|err| ApiError::internal("count tenants", err))
        })
    }
}

#[derive(Debug)]
struct UserRow {
    id: i64,
    username: String,
    hashed_password: String,
    tenant_id: String,
    is_active: bool,
}

/// Extract the bearer token from an `Authorization` header value.
pub fn bearer_token(header: &str) -> Option<&str> {
    let (scheme, token) = header.split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") && !token.trim().is_empty() {
        Some(token.trim())
    } else {
        None
    }
}

/// Convenience alias for sharing the store.
pub type SharedAuthStore = Arc<AuthStore>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn store() -> (tempfile::TempDir, AuthStore) {
        let dir = tempfile::tempdir().unwrap();
        let config = AuthConfig {
            secret: Secret::new("test-signing-secret"),
            db_path: dir.path().join("auth.db"),
            allow_anonymous: false,
            token_ttl: Duration::from_secs(3600),
            bcrypt_cost: 4,
        };
        (dir, AuthStore::open(config).unwrap())
    }

    #[test]
    fn username_rules() {
        for good in ["abc", "user.name", "a+b@c", "A_1-z", &"u".repeat(64)] {
            assert!(is_valid_username(good), "{good}");
        }
        for bad in ["", "ab", "a b", "a/b", "üser", &"u".repeat(65)] {
            assert!(!is_valid_username(bad), "{bad}");
        }
    }

    #[test]
    fn password_rules() {
        assert!(validate_password("Passw0rd").is_ok());
        for bad in [
            "",
            "short1A",
            "alllowercase1",
            "ALLUPPERCASE1",
            "NoDigitsHere",
        ] {
            assert!(validate_password(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn hashing_round_trips_and_rejects_wrong_passwords() {
        let hashed = hash_password("Passw0rd", 4).unwrap();
        assert!(hashed.starts_with("$2"));
        assert!(verify_password("Passw0rd", &hashed));
        assert!(!verify_password("Passw0rd!", &hashed));
        assert!(!verify_password("Passw0rd", "not-a-hash"));
    }

    #[test]
    fn long_passwords_are_truncated_at_72_bytes() {
        let long = format!("{}1A", "a".repeat(80));
        let hashed = hash_password(&long, 4).unwrap();
        // Anything that differs only after the 72nd byte hashes the same.
        assert!(verify_password(&format!("{}1B", "a".repeat(80)), &hashed));
        // A difference inside the first 72 bytes does not.
        assert!(!verify_password(&format!("{}1A", "b".repeat(80)), &hashed));
        assert!(!verify_password(&long[..71], &hashed));
    }

    #[test]
    fn register_login_and_authenticate() {
        let (_dir, store) = store();
        let user = store.register("alice", "Passw0rd", Some("Acme")).unwrap();
        assert!(user.is_active);
        assert_eq!(user.tenant_id.len(), 32);
        let token = store.login("alice", "Passw0rd").unwrap();
        let principal = store.authenticate(&token).unwrap();
        assert_eq!(principal.username, "alice");
        assert_eq!(principal.tenant_id, user.tenant_id);
        assert_eq!(store.tenant_count().unwrap(), 1);
    }

    #[test]
    fn duplicate_usernames_and_bad_credentials_are_rejected() {
        let (_dir, store) = store();
        store.register("alice", "Passw0rd", None).unwrap();
        assert!(store.register("alice", "Passw0rd", None).is_err());
        assert_eq!(store.tenant_count().unwrap(), 1, "no orphan tenant");
        assert!(matches!(
            store.login("alice", "wrong"),
            Err(ApiError::Unauthorized(_))
        ));
        assert!(matches!(
            store.login("nobody", "Passw0rd"),
            Err(ApiError::Unauthorized(_))
        ));
    }

    #[test]
    fn invalid_registration_writes_nothing() {
        let (_dir, store) = store();
        assert!(store.register("alice", "weak", None).is_err());
        assert!(store.register("a", "Passw0rd", None).is_err());
        assert_eq!(store.tenant_count().unwrap(), 0);
    }

    #[test]
    fn tokens_from_another_secret_are_rejected() {
        let (_dir, store) = store();
        store.register("alice", "Passw0rd", None).unwrap();
        let other = AuthStore::open(AuthConfig {
            secret: Secret::new("another-secret"),
            db_path: store.config.db_path.clone(),
            allow_anonymous: false,
            token_ttl: Duration::from_secs(3600),
            bcrypt_cost: 4,
        })
        .unwrap();
        let foreign = other.issue_token("alice", "any").unwrap();
        assert!(matches!(
            store.authenticate(&foreign),
            Err(ApiError::Unauthorized(_))
        ));
    }

    #[test]
    fn expired_tokens_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let store = AuthStore::open(AuthConfig {
            secret: Secret::new("s"),
            db_path: dir.path().join("auth.db"),
            allow_anonymous: false,
            token_ttl: Duration::from_secs(1),
            bcrypt_cost: 4,
        })
        .unwrap();
        store.register("alice", "Passw0rd", None).unwrap();
        let token = store.issue_token("alice", "tenant").unwrap();
        std::thread::sleep(Duration::from_millis(1100));
        assert!(matches!(
            store.authenticate(&token),
            Err(ApiError::Unauthorized(_))
        ));
    }

    #[test]
    fn tokens_for_unknown_users_are_rejected() {
        let (_dir, store) = store();
        let token = store.issue_token("ghost", "tenant").unwrap();
        assert!(matches!(
            store.authenticate(&token),
            Err(ApiError::Unauthorized(_))
        ));
    }

    #[test]
    fn bearer_parsing() {
        assert_eq!(bearer_token("Bearer abc"), Some("abc"));
        assert_eq!(bearer_token("bearer abc "), Some("abc"));
        assert_eq!(bearer_token("Basic abc"), None);
        assert_eq!(bearer_token("Bearer"), None);
        assert_eq!(bearer_token("Bearer  "), None);
        assert_eq!(bearer_token(""), None);
    }

    #[test]
    fn concurrent_authenticate_uses_pool_and_sees_deactivation_immediately() {
        let (dir, store) = store();
        let db_path = dir.path().join("auth.db");
        store.register("alice", "Passw0rd", Some("Acme")).unwrap();
        let token = store.issue_token("alice", "ignored-claim-tenant").unwrap();

        // Populate the reader pool deterministically: hold 8 reader connections
        // checked out simultaneously until all 8 threads reach a barrier, which
        // forces 8 distinct connections out of the pool regardless of core count.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let barrier = std::sync::Arc::clone(&barrier);
                let store = &store;
                scope.spawn(move || {
                    store
                        .with_reader(|conn| {
                            let count: i64 = conn
                                .query_row("SELECT COUNT(*) FROM users", [], |row| row.get(0))
                                .map_err(|err| ApiError::internal("count", err))?;
                            assert_eq!(count, 1);
                            barrier.wait();
                            Ok(())
                        })
                        .unwrap();
                });
            }
        });
        {
            let pooled = store.readers.lock().unwrap().len();
            assert_eq!(pooled, 8, "all 8 concurrent readers retained distinct pooled connections");
        }

        // Now hammer `authenticate` from 8 threads sharing those pooled readers.
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let barrier = std::sync::Arc::clone(&barrier);
                let token = &token;
                let store = &store;
                scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..50 {
                        let principal = store.authenticate(token).expect("authenticate");
                        assert_eq!(principal.username, "alice");
                    }
                });
            }
        });
        assert!(store.readers.lock().unwrap().len() <= MAX_READER_CONNECTIONS);

        // Deactivate from a separate connection (as an external admin would) and
        // verify the next authenticate on a reused pooled reader sees it immediately.
        let external = Connection::open(&db_path).unwrap();
        external
            .execute("UPDATE users SET is_active = 0 WHERE username = 'alice'", [])
            .unwrap();
        assert!(matches!(
            store.authenticate(&token),
            Err(ApiError::Forbidden(_))
        ));
        assert!(
            !store.user_public("alice").unwrap().is_active,
            "user_public must also bypass any stale cache"
        );

        // Concurrent write lock acquisition while readers run never deadlocks.
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let token = &token;
                scope.spawn(|| {
                    for _ in 0..20 {
                        let _ = store.authenticate(token);
                    }
                });
            }
            scope.spawn(|| {
                for _ in 0..10 {
                    store.tenant_count().unwrap();
                }
            });
        });
        assert_eq!(store.tenant_count().unwrap(), 1);
    }
}
