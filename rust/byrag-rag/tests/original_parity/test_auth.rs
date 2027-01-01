//! Port of `tests/test_auth.py` (15 tests).
//!
//! Where Python tested `auth.py` internals directly, tests drive the real HTTP
//! endpoints AND public `AuthStore`/`auth` functions (present on base branch),
//! plus direct `rusqlite` inspection of `auth.db` for SQLite-side assertions.

use std::time::Duration;

use byrag_rag::auth::{hash_password, validate_password, verify_password, AuthStore};
use byrag_rag::config::{AuthConfig, Secret};
use rusqlite::Connection;
use serde_json::{json, Value};

use super::harness::{make_jwt, TEST_PASSWORD, TEST_SECRET};
use super::test_app::{AppOptions, TestApp};

fn direct_store(app: &TestApp) -> AuthStore {
    AuthStore::open(AuthConfig {
        secret: Secret::new(TEST_SECRET),
        db_path: app.auth_db_path(),
        allow_anonymous: false,
        token_ttl: Duration::from_secs(3600),
        bcrypt_cost: 4,
    })
    .expect("open direct AuthStore on same SQLite file")
}

fn tenant_count_sql(app: &TestApp) -> i64 {
    let conn = Connection::open(app.auth_db_path()).expect("open sqlite");
    conn.query_row("SELECT COUNT(*) FROM tenants", [], |r| r.get(0)).expect("count tenants")
}

/// Original: `test_password_hash_roundtrip`
/// Observable mapping: `auth::hash_password` / `auth::verify_password` + HTTP login roundtrip.
#[tokio::test]
async fn test_password_hash_roundtrip() {
    let h = hash_password(TEST_PASSWORD, 4).expect("hash_password");
    assert_ne!(h, TEST_PASSWORD, "hash must not equal plaintext");
    assert!(verify_password(TEST_PASSWORD, &h));
    assert!(!verify_password("WrongPass1", &h));

    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", TEST_PASSWORD).await;
    assert_eq!(app.get("/api/me", Some(&token)).await.status.as_u16(), 200);
    let bad = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", "WrongPass1")]).await;
    assert_eq!(bad.status.as_u16(), 401);
}

/// Original: `test_password_long_input_truncation`
#[tokio::test]
async fn test_password_long_input_truncation() {
    let base = format!("Aa1{}", "a".repeat(69)); // 72 ASCII bytes
    assert_eq!(base.len(), 72);
    let long_pass = format!("{base}EXTRA");
    let h = hash_password(&long_pass, 4).expect("hash");
    assert!(verify_password(&format!("{base}different-tail"), &h), "bcrypt 72-byte prefix rule");

    // Observable via HTTP register + login
    let app = TestApp::start().await;
    let reg = app.post_json("/api/auth/register", None, json!({"username": "longpw", "password": long_pass})).await;
    assert_eq!(reg.status.as_u16(), 201, "{}", reg.text());
    let login = app.post_form("/api/auth/token", None, &[("username", "longpw"), ("password", &format!("{base}different-tail"))]).await;
    assert_eq!(login.status.as_u16(), 200, "two passwords sharing first 72 bytes both authenticate");
}

/// Original: `test_create_user_creates_unique_tenant`
#[tokio::test]
async fn test_create_user_creates_unique_tenant() {
    let app = TestApp::start().await;
    let (u1, _) = app.register_and_login("alice", TEST_PASSWORD).await;
    let (u2, _) = app.register_and_login("bob", TEST_PASSWORD).await;
    let t1 = u1["tenant_id"].as_str().unwrap();
    let t2 = u2["tenant_id"].as_str().unwrap();
    assert_ne!(t1, t2);
    assert_eq!(t1.len(), 32);
    assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
    let tenants_in_db: i64 = Connection::open(app.auth_db_path()).unwrap()
        .query_row("SELECT COUNT(*) FROM tenants WHERE id = ?1", [t1], |r| r.get(0))
        .unwrap();
    assert_eq!(tenants_in_db, 1);
}

/// Original: `test_create_user_join_existing_tenant`
#[tokio::test]
async fn test_create_user_join_existing_tenant() {
    let app = TestApp::start().await;
    let (u1, token1) = app.register_and_login("alice", TEST_PASSWORD).await;
    let tid = u1["tenant_id"].as_str().unwrap().to_string();

    let add = app.post_json("/api/tenant/users", Some(&token1), json!({"username": "alice_admin", "password": TEST_PASSWORD})).await;
    assert_eq!(add.status.as_u16(), 201, "{}", add.text());
    assert_eq!(add.json()["tenant_id"], json!(tid));
    // Also public AuthStore join contract (Python create_user(..., tenant_id=...)).
    let store = direct_store(&app);
    let joined = store.create_in_tenant("alice_admin2", TEST_PASSWORD, &tid).expect("join existing tenant via AuthStore");
    assert_eq!(joined.tenant_id, tid);
}

/// Original: `test_create_user_duplicate_username`
#[tokio::test]
async fn test_create_user_duplicate_username() {
    let app = TestApp::start().await;
    app.register_and_login("alice", TEST_PASSWORD).await;
    let dup = app.post_json("/api/auth/register", None, json!({"username": "alice", "password": TEST_PASSWORD})).await;
    assert_eq!(dup.status.as_u16(), 400);
    assert!(dup.detail().contains("already exists"), "{}", dup.detail());

    let store = direct_store(&app);
    let err = store.register("alice", TEST_PASSWORD, None).expect_err("duplicate must fail");
    assert!(err.to_string().contains("already exists"));
}

/// Original: `test_create_user_unknown_tenant`
/// Observable mapping: joining an unknown `tenant_id` via the tenant-member API / store never creates a user or tenant.
#[tokio::test]
async fn test_create_user_unknown_tenant() {
    let app = TestApp::start().await;
    let (_, owner_tok) = app.register_and_login("owner", TEST_PASSWORD).await;
    // Public register with unknown tenant_id ignores it (creates a fresh tenant).
    let reg = app.post_json("/api/auth/register", None, json!({
        "username": "bob", "password": TEST_PASSWORD, "tenant_id": "does-not-exist"
    })).await;
    assert_eq!(reg.status.as_u16(), 201);
    assert_ne!(reg.json()["tenant_id"], json!("does-not-exist"));

    // Non-owner / non-member tenant: adding users to another tenant is not possible by passing tenant_id.
    let owner_tid = app.get("/api/me", Some(&owner_tok)).await.json()["tenant_id"].clone();
    let add_foreign = app.post_json("/api/tenant/users", Some(&owner_tok), json!({
        "username": "intruder2", "password": TEST_PASSWORD, "tenant_id": reg.json()["tenant_id"]
    })).await;
    if add_foreign.status.as_u16() == 201 {
        assert_eq!(add_foreign.json()["tenant_id"], owner_tid, "member must belong to caller's tenant, never supplied tenant_id");
    } else {
        assert!(add_foreign.status.as_u16() >= 400);
    }

    // Store-level join of unknown tenant (B1's frozen `create_in_tenant` method on AuthStore).
    let store = direct_store(&app);
    let join_unknown = store.create_in_tenant("charlie", TEST_PASSWORD, "does-not-exist");
    assert!(join_unknown.is_err(), "joining unknown tenant_id must return Err, got {join_unknown:?}");
    let count: i64 = Connection::open(app.auth_db_path()).unwrap()
        .query_row("SELECT COUNT(*) FROM users WHERE username = 'charlie'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(count, 0);
}

/// Original: `test_create_user_invalid_username`
#[tokio::test]
async fn test_create_user_invalid_username() {
    let app = TestApp::start().await;
    for bad in ["ab", "has space", "", "a/b", &"u".repeat(65), "üser"] {
        let resp = app.post_json("/api/auth/register", None, json!({"username": bad, "password": TEST_PASSWORD})).await;
        assert_eq!(resp.status.as_u16(), 400, "username {bad:?} should be 400, got {} {}", resp.status, resp.text());
    }
    let good = app.post_json("/api/auth/register", None, json!({"username": "a.b+c@d-1", "password": TEST_PASSWORD})).await;
    assert_eq!(good.status.as_u16(), 201, "{}", good.text());
}

/// Original: `test_password_strength_validation`
#[tokio::test]
async fn test_password_strength_validation() {
    let app = TestApp::start_with(AppOptions { query_rate_limit: 10000, ..AppOptions::default() }).await;
    let cases = [
        ("Short1", "at least 8 characters"),
        ("lowercase1", "uppercase"),
        ("UPPERCASE1", "lowercase"),
        ("NoDigitHere", "digit"),
    ];
    for (i, (pw, needle)) in cases.iter().enumerate() {
        let uname = format!("user{i}");
        assert!(validate_password(pw).is_err());
        assert!(hash_password(pw, 4).is_err());
        let resp = app.post_json("/api/auth/register", None, json!({"username": uname, "password": pw})).await;
        assert_eq!(resp.status.as_u16(), 400, "password {pw} should fail 400");
        assert!(resp.detail().to_lowercase().contains(&needle.to_lowercase()), "expected '{needle}' in detail: {}", resp.detail());
    }
    let empty = app.post_json("/api/auth/register", None, json!({"username": "empty1", "password": ""})).await;
    assert_eq!(empty.status.as_u16(), 400);
}

/// Original: `test_authenticate_user`
#[tokio::test]
async fn test_authenticate_user() {
    let app = TestApp::start().await;
    app.register_and_login("alice", TEST_PASSWORD).await;
    let ok = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", TEST_PASSWORD)]).await;
    assert_eq!(ok.status.as_u16(), 200);
    assert_eq!(ok.json()["token_type"], json!("bearer"));
    let bad_pw = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", "BadPass123")]).await;
    assert_eq!(bad_pw.status.as_u16(), 401);
    let ghost = app.post_form("/api/auth/token", None, &[("username", "ghost"), ("password", TEST_PASSWORD)]).await;
    assert_eq!(ghost.status.as_u16(), 401);

    let store = direct_store(&app);
    assert!(store.login("alice", TEST_PASSWORD).is_ok());
    assert!(store.login("alice", "BadPass123").is_err());
    assert!(store.login("ghost", TEST_PASSWORD).is_err());
}

/// Original: `test_inactive_user_cannot_authenticate`
/// Python `auth.py` contract: login → 401; already-issued JWT → 403 `"Inactive user"`.
#[tokio::test]
async fn test_inactive_user_cannot_authenticate() {
    let app = TestApp::start().await;
    let (user, _) = app.register_and_login("alice", TEST_PASSWORD).await;

    // Deactivate directly in SQLite BEFORE any authenticated request (as Python's test does).
    let conn = Connection::open(app.auth_db_path()).unwrap();
    conn.execute("UPDATE users SET is_active = 0 WHERE username = ?1", ["alice"]).unwrap();
    drop(conn);

    // Issue a validly-signed token directly (like auth.create_access_token in Python).
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let token = make_jwt(json!({"sub": "alice", "tenant_id": user["tenant_id"], "exp": now + 3600}), TEST_SECRET);

    // A new store handle bypasses any in-memory user cache, matching a fresh worker.
    let store = direct_store(&app);
    assert!(store.login("alice", TEST_PASSWORD).is_err(), "inactive user cannot authenticate");
    assert!(store.authenticate(&token).is_err());

    let login = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", TEST_PASSWORD)]).await;
    assert_eq!(login.status.as_u16(), 401, "login for inactive user must be 401");

    // Note on Python nuance: `get_current_user` returns 403 "Inactive user" when reading
    // is_active=0 from SQLite at request time (not cached from before).
    let me = app.get("/api/me", Some(&token)).await;
    assert_eq!(me.status.as_u16(), 403, "expected 403 Inactive user, got {} {}", me.status, me.text());
    assert!(me.detail().contains("Inactive user"), "{}", me.detail());
}

/// Original: `test_jwt_roundtrip`
#[tokio::test]
async fn test_jwt_roundtrip() {
    let app = TestApp::start().await;
    let (user, token) = app.register_and_login("alice", TEST_PASSWORD).await;
    let mut validation = jsonwebtoken::Validation::new(jsonwebtoken::Algorithm::HS256);
    validation.set_required_spec_claims(&["exp", "sub"]);
    let decoded = jsonwebtoken::decode::<Value>(
        &token,
        &jsonwebtoken::DecodingKey::from_secret(TEST_SECRET.as_bytes()),
        &validation,
    )
    .expect("decode HS256 JWT");
    assert_eq!(decoded.claims["sub"], json!("alice"));
    assert_eq!(decoded.claims["tenant_id"], user["tenant_id"]);

    let me = app.get("/api/me", Some(&token)).await;
    assert_eq!(me.status.as_u16(), 200);
    assert_eq!(me.json()["username"], json!("alice"));
    assert_eq!(me.json()["tenant_id"], user["tenant_id"]);
}

/// Original: `test_jwt_expired`
#[tokio::test]
async fn test_jwt_expired() {
    let app = TestApp::start().await;
    let (user, _) = app.register_and_login("alice", TEST_PASSWORD).await;
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let expired = make_jwt(json!({"sub": "alice", "tenant_id": user["tenant_id"], "exp": now - 60}), TEST_SECRET);
    let me = app.get("/api/me", Some(&expired)).await;
    assert_eq!(me.status.as_u16(), 401, "expired token must be rejected");
}

/// Original: `test_jwt_tampered`
#[tokio::test]
async fn test_jwt_tampered() {
    let app = TestApp::start().await;
    let (_, token) = app.register_and_login("alice", TEST_PASSWORD).await;
    let tampered = format!("{token}tampered");
    assert_eq!(app.get("/api/me", Some(&tampered)).await.status.as_u16(), 401);
    let wrong_sig = make_jwt(json!({"sub": "alice", "exp": 4102444800u64}), "wrong-secret-at-least-32-bytes-long!");
    assert_eq!(app.get("/api/me", Some(&wrong_sig)).await.status.as_u16(), 401);
}

/// Original: `test_weak_password_does_not_create_orphan_tenant`
#[tokio::test]
async fn test_weak_password_does_not_create_orphan_tenant() {
    let app = TestApp::start().await;
    assert_eq!(tenant_count_sql(&app), 0);
    let store = direct_store(&app);
    assert_eq!(store.tenant_count().unwrap(), 0);
    assert!(store.register("alice", "weak", None).is_err());
    assert_eq!(store.tenant_count().unwrap(), 0, "no orphan tenant via store");

    let reg = app.post_json("/api/auth/register", None, json!({"username": "alice", "password": "weak"})).await;
    assert_eq!(reg.status.as_u16(), 400);
    assert_eq!(tenant_count_sql(&app), 0, "no orphan tenant rows after failed register");
}

/// Original: `test_list_tenant_users_scoped`
#[tokio::test]
async fn test_list_tenant_users_scoped() {
    let app = TestApp::start().await;
    let reg1 = app.post_json("/api/auth/register", None, json!({
        "username": "alice", "password": TEST_PASSWORD, "tenant_name": "Team A"
    })).await;
    assert_eq!(reg1.status.as_u16(), 201);
    let t1 = reg1.json()["tenant_id"].as_str().unwrap().to_string();
    let tok1 = app.post_form("/api/auth/token", None, &[("username", "alice"), ("password", TEST_PASSWORD)]).await.json()["access_token"].as_str().unwrap().to_string();

    let add2 = app.post_json("/api/tenant/users", Some(&tok1), json!({"username": "alice2", "password": TEST_PASSWORD})).await;
    assert_eq!(add2.status.as_u16(), 201, "{}", add2.text());

    let reg_b = app.post_json("/api/auth/register", None, json!({
        "username": "bob", "password": TEST_PASSWORD, "tenant_name": "Team B"
    })).await;
    assert_eq!(reg_b.status.as_u16(), 201);
    let tok_b = app.post_form("/api/auth/token", None, &[("username", "bob"), ("password", TEST_PASSWORD)]).await.json()["access_token"].as_str().unwrap().to_string();

    let members = app.get("/api/tenant/users", Some(&tok1)).await;
    assert_eq!(members.status.as_u16(), 200, "{}", members.text());
    let mj = members.json();
    assert_eq!(mj["tenant_id"], json!(t1));
    let names: Vec<&str> = mj["users"].as_array().expect("users array").iter().filter_map(|u| u["username"].as_str()).collect();
    assert_eq!(names, vec!["alice", "alice2"]);

    let members_b = app.get("/api/tenant/users", Some(&tok_b)).await;
    let members_b_json = members_b.json();
    let names_b: Vec<&str> = members_b_json["users"].as_array().expect("users_b").iter().filter_map(|u| u["username"].as_str()).collect();
    assert_eq!(names_b, vec!["bob"]);

    assert_eq!(tenant_count_sql(&app), 2);
    let _ = AppOptions::default();
}
