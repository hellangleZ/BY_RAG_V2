//! Python parity tests for auth, JWT handling, and `/api/tenant/users` (Worker B1).

mod common;

use axum::body::{Body, Bytes};
use axum::http::{header, Request, StatusCode};
use axum::Router;
use byrag_rag::{http, AppState, Config};
use common::{Options, Reply, TestApp};
use http_body_util::BodyExt;
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use serde_json::{json, Value};
use std::sync::Arc;
use tower::ServiceExt;

struct CustomApp {
    router: Router,
    state: Arc<AppState>,
    _dir: tempfile::TempDir,
    _mock: common::Mock,
}

async fn start_custom(extra: &[(&str, &str)]) -> CustomApp {
    let mock = common::Mock::start().await;
    let dir = tempfile::tempdir().expect("temp dir");
    let mut pairs: Vec<(String, String)> = vec![
        ("BYRAG_AUTH_SECRET_KEY".into(), "mock-signing-secret".into()),
        (
            "AUTH_DB_PATH".into(),
            dir.path().join("auth.db").to_string_lossy().into_owned(),
        ),
        (
            "TENANT_DATA_ROOT".into(),
            dir.path()
                .join("tenant_data")
                .to_string_lossy()
                .into_owned(),
        ),
        ("BYRAG_BCRYPT_COST".into(), "4".into()),
        ("LLM_BASE_URL".into(), mock.url("/v1")),
        ("LLM_MODEL".into(), "mock-model".into()),
        ("EMBEDDING_BASE_URL".into(), mock.url("/v1")),
        ("QDRANT_URL".into(), mock.url("/qdrant")),
    ];
    for (key, value) in extra {
        pairs.retain(|(existing, _)| existing != key);
        pairs.push(((*key).to_string(), (*value).to_string()));
    }
    let config = Config::from_lookup(|key| {
        pairs
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, v)| v.clone())
    });
    let state = AppState::new(config).expect("app state");
    byrag_rag::http_compat::bootstrap_background(&state);
    let router = http::router(state.clone());
    mock.always(
        "qdrant.documents.delete",
        Reply::ok(json!({"result": {"status": "completed"}})),
    );
    mock.always(
        "qdrant.questions.delete",
        Reply::ok(json!({"result": {"status": "completed"}})),
    );
    CustomApp {
        router,
        state,
        _dir: dir,
        _mock: mock,
    }
}

async fn raw_request(
    router: &Router,
    method: &str,
    path: &str,
    content_type: Option<&str>,
    body: impl Into<Bytes>,
    token: Option<&str>,
) -> (StatusCode, axum::http::HeaderMap, Bytes) {
    let mut builder = Request::builder().method(method).uri(path);
    if let Some(ct) = content_type {
        builder = builder.header(header::CONTENT_TYPE, ct);
    }
    if let Some(tok) = token {
        builder = builder.header(header::AUTHORIZATION, format!("Bearer {tok}"));
    }
    let response = router
        .clone()
        .oneshot(builder.body(Body::from(body.into())).expect("request"))
        .await
        .expect("response");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    (status, headers, bytes)
}

async fn post_form(
    app_router: &Router,
    path: &str,
    form: &str,
) -> (StatusCode, axum::http::HeaderMap, Value) {
    let (status, headers, bytes) = raw_request(
        app_router,
        "POST",
        path,
        Some("application/x-www-form-urlencoded"),
        form.as_bytes().to_vec(),
        None,
    )
    .await;
    (
        status,
        headers,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

// --- Registration -----------------------------------------------------------

#[tokio::test]
async fn register_ignores_supplied_tenant_id_and_extra_fields() {
    let app = TestApp::start(Options::default()).await;
    let (status, body) = app
        .post(
            "/api/auth/register",
            None,
            json!({
                "username": "alice",
                "password": "Secret123",
                "tenant_id": null,
                "role": "admin",
                "is_active": false
            }),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_ne!(body["tenant_id"], Value::Null);
    let tid = body["tenant_id"].as_str().unwrap();
    assert_eq!(tid.len(), 32);
    assert!(tid
        .chars()
        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    assert_eq!(body["is_active"], true);
    assert!(body.get("role").is_none());
    assert!(body.get("password").is_none());
    // Response has exactly the UserPublic keys.
    assert_eq!(body.as_object().unwrap().len(), 4);

    let (status, bob) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "bob", "password": "Secret123", "tenant_id": tid}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_ne!(
        bob["tenant_id"], tid,
        "client-supplied tenant_id is ignored"
    );
}

#[tokio::test]
async fn register_tenant_name_defaults_to_username_trimmed() {
    let app = TestApp::start(Options::default()).await;
    let (_, user) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "alice", "password": "Secret123", "tenant_name": "   "}),
        )
        .await;
    let tid = user["tenant_id"].as_str().unwrap();
    let token = app.state.auth.login("alice", "Secret123").unwrap();
    let (_, listed) = app.get("/api/tenant/users", Some(&token)).await;
    assert_eq!(listed["tenant_id"], tid);
    assert_eq!(listed["tenant_name"], "alice");
}

#[tokio::test]
async fn register_rejects_bad_usernames_and_passwords_without_orphan_tenants() {
    let app = TestApp::start(Options::default()).await;
    let long_name = "u".repeat(65);
    for bad in [
        "ab",
        "has space",
        long_name.as_str(),
        "üsername",
        "bad/slash",
    ] {
        let (status, body) = app
            .post(
                "/api/auth/register",
                None,
                json!({"username": bad, "password": "Secret123"}),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad}: {body}");
        assert_eq!(
            body["detail"],
            "Invalid username. Use 3-64 chars of [A-Za-z0-9_.@+-]."
        );
    }
    assert_eq!(
        app.state.auth.tenant_count().unwrap(),
        0,
        "no orphan tenants after bad usernames"
    );

    for (bad_pw, needle) in [
        ("", "empty"),
        ("short1A", "at least 8"),
        ("alllowercase1", "uppercase"),
        ("ALLUPPERCASE1", "lowercase"),
        ("NoDigitsHere", "digit"),
    ] {
        let (status, body) = app
            .post(
                "/api/auth/register",
                None,
                json!({"username": "validuser", "password": bad_pw}),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{bad_pw}: {body}");
        let detail = body["detail"].as_str().unwrap().to_lowercase();
        assert!(detail.contains(needle), "expected {needle:?} in {detail}");
    }
    assert_eq!(
        app.state.auth.tenant_count().unwrap(),
        0,
        "no orphan tenants after bad passwords"
    );
}

#[tokio::test]
async fn register_duplicate_and_media_type_errors() {
    let app = TestApp::start(Options::default()).await;
    let (status, _) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "alice", "password": "Secret123"}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, body) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "alice", "password": "Secret123"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["detail"], "Username already exists.");
    assert_eq!(
        app.state.auth.tenant_count().unwrap(),
        1,
        "duplicate registration leaves no orphan tenant"
    );

    let (status, _, _) = raw_request(
        &app.router,
        "POST",
        "/api/auth/register",
        Some("text/plain"),
        br#"{"username":"bob","password":"Secret123"}"#.to_vec(),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    let (status, _, _) = raw_request(
        &app.router,
        "POST",
        "/api/auth/register",
        None,
        br#"{"username":"bob","password":"Secret123"}"#.to_vec(),
        None,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "missing content-type on register is 415"
    );

    let (status, _, _) = raw_request(
        &app.router,
        "POST",
        "/api/auth/register",
        Some("application/json; charset=utf-8"),
        b"{broken".to_vec(),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

// --- Login ------------------------------------------------------------------

#[tokio::test]
async fn oauth2_form_login_and_url_encoded_special_chars() {
    let app = TestApp::start(Options::default()).await;
    let (status, user) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "alice+tag@example.com", "password": "Pass@word+1"}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{user}");

    let (status, headers, body) = post_form(
        &app.router,
        "/api/auth/token",
        "username=alice%2Btag%40example.com&password=Pass%40word%2B1",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["token_type"], "bearer");
    assert_eq!(
        headers.get(header::CONTENT_TYPE).unwrap(),
        "application/json"
    );
    let token = body["access_token"].as_str().expect("access_token");

    let (status, me) = app.get("/api/me", Some(token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(me["username"], "alice+tag@example.com");
    assert_eq!(me["tenant_id"], user["tenant_id"]);

    // Spaces via `+` and `%20`.
    let (status, _) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "bob", "password": "Secret 12"}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, _, _) = post_form(
        &app.router,
        "/api/auth/token",
        "username=bob&password=Secret+12",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, _) = post_form(
        &app.router,
        "/api/auth/token",
        "password=Secret%2012&username=bob",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn json_login_works_and_wrong_credentials_have_bearer_header() {
    let app = TestApp::start(Options::default()).await;
    app.register("alice").await;

    let (status, tok) = app
        .post(
            "/api/auth/token",
            None,
            json!({"username": "alice", "password": "Passw0rd"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tok["token_type"], "bearer");

    for body in [
        json!({"username": "alice", "password": "WrongPass1"}),
        json!({"username": "nobody", "password": "Passw0rd"}),
    ] {
        let (status, headers, raw) = raw_request(
            &app.router,
            "POST",
            "/api/auth/token",
            Some("application/json"),
            body.to_string(),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(headers.get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");
        let json_body: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(json_body["detail"], "Incorrect username or password");
    }

    // Missing fields on form body → 401 with Bearer header, not 500.
    let (status, headers, body) = post_form(&app.router, "/api/auth/token", "username=alice").await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers.get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");
    assert_eq!(body["detail"], "Incorrect username or password");

    // text/plain on token → 415.
    let (status, _, _) = raw_request(
        &app.router,
        "POST",
        "/api/auth/token",
        Some("text/plain"),
        b"username=alice&password=Passw0rd".to_vec(),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
}

#[tokio::test]
async fn inactive_user_gets_401_on_login_and_403_on_me() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let db_path = app.state.config.auth.db_path.clone();
    {
        let conn = rusqlite::Connection::open(&db_path).expect("open auth db");
        conn.execute(
            "UPDATE users SET is_active = 0 WHERE username = 'alice'",
            [],
        )
        .expect("deactivate user");
    }

    let (status, headers, body) = post_form(
        &app.router,
        "/api/auth/token",
        "username=alice&password=Passw0rd",
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers.get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");
    assert_eq!(body["detail"], "Incorrect username or password");

    let (status, body) = app.get("/api/me", Some(&token)).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(body["detail"], "Inactive user");

    let tid = user["tenant_id"].as_str().unwrap();
    let (status, _) = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "inactive user is rejected on protected routes too (tenant {tid})"
    );
}

// --- JWT claims & secret alias ----------------------------------------------

fn sign(secret: &str, claims: &Value) -> String {
    encode(
        &Header::new(Algorithm::HS256),
        claims,
        &EncodingKey::from_secret(secret.as_bytes()),
    )
    .expect("sign jwt")
}

#[tokio::test]
async fn auth_secret_key_alias_is_honored_when_byrag_key_unset() {
    let app = start_custom(&[
        ("BYRAG_AUTH_SECRET_KEY", ""),
        ("AUTH_SECRET_KEY", "alias-only-secret-value"),
    ])
    .await;
    // Confirm the store actually uses the AUTH_SECRET_KEY alias (BYRAG_AUTH_SECRET_KEY empty).
    assert_eq!(app.state.auth.secret().expose(), "alias-only-secret-value");
    assert!(app.state.config.compat.auth_secret_key_set);

    let (_, user) = {
        let (status, _, bytes) = raw_request(
            &app.router,
            "POST",
            "/api/auth/register",
            Some("application/json"),
            json!({"username": "alice", "password": "Secret123"}).to_string(),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        (v.clone(), v)
    };
    let token = sign("alias-only-secret-value", &json!({"sub": "alice"}));
    let (status, _, bytes) = raw_request(
        &app.router,
        "GET",
        "/api/me",
        None,
        Vec::new(),
        Some(&token),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let me: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(me["tenant_id"], user["tenant_id"]);

    let foreign = sign("wrong-secret", &json!({"sub": "alice"}));
    let (status, _, _) = raw_request(
        &app.router,
        "GET",
        "/api/me",
        None,
        Vec::new(),
        Some(&foreign),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn jwt_with_only_sub_resolves_db_tenant_id() {
    let app = TestApp::start(Options::default()).await;
    let (user, _) = app.register("alice").await;

    // No `tenant_id`, no `exp` — PyJWT decode allows both absent.
    let token = sign("mock-signing-secret", &json!({"sub": "alice"}));
    let (status, me) = app.get("/api/me", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{me}");
    assert_eq!(me["tenant_id"], user["tenant_id"]);

    // With matching tenant_id and far-future exp.
    let token = sign(
        "mock-signing-secret",
        &json!({"sub": "alice", "tenant_id": user["tenant_id"], "exp": 4_102_444_800u64}),
    );
    assert_eq!(app.get("/api/me", Some(&token)).await.0, StatusCode::OK);
}

#[tokio::test]
async fn jwt_edge_cases_rejected_like_python() {
    let app = TestApp::start(Options::default()).await;
    let (user, _) = app.register("alice").await;
    let tid = user["tenant_id"].as_str().unwrap();

    // Python `get_current_user` ignores `tenant_id` claim and uses DB row's tenant_id.
    let ignored_claim = sign("mock-signing-secret", &json!({"sub": "alice", "tenant_id": "0123456789abcdef0123456789abcdef", "exp": 4_102_444_800u64}));
    let (st_ok, _, body_ok) = raw_request(&app.router, "GET", "/api/me", None, Vec::new(), Some(&ignored_claim)).await;
    assert_eq!(st_ok, StatusCode::OK, "tenant_id claim mismatch must be ignored like Python: {}", String::from_utf8_lossy(&body_ok));
    assert!(String::from_utf8_lossy(&body_ok).contains(tid), "DB tenant_id must win: {}", String::from_utf8_lossy(&body_ok));

    for bad_claims in [
        json!({"tenant_id": tid, "exp": 4_102_444_800u64}), // missing sub
        json!({"sub": "", "exp": 4_102_444_800u64}),        // empty sub
        json!({"sub": "ghost-user", "exp": 4_102_444_800u64}), // unknown user
        json!({"sub": "alice", "exp": 1_000_000_000u64}), // expired
    ] {
        let token = sign("mock-signing-secret", &bad_claims);
        let (status, headers, _) = raw_request(
            &app.router,
            "GET",
            "/api/me",
            None,
            Vec::new(),
            Some(&token),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{bad_claims}");
        assert_eq!(headers.get(header::WWW_AUTHENTICATE).unwrap(), "Bearer");
    }
}

#[tokio::test]
async fn deleted_user_token_is_rejected() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    {
        let conn = rusqlite::Connection::open(&app.state.config.auth.db_path).unwrap();
        conn.execute("DELETE FROM users WHERE username = 'alice'", [])
            .unwrap();
    }
    assert_eq!(
        app.get("/api/me", Some(&token)).await.0,
        StatusCode::UNAUTHORIZED
    );
}

// --- Tenant users ------------------------------------------------------------

#[tokio::test]
async fn tenant_users_require_auth_and_stay_in_callers_tenant() {
    let app = TestApp::start(Options::default()).await;
    assert_eq!(
        app.get("/api/tenant/users", None).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        app.post(
            "/api/tenant/users",
            None,
            json!({"username": "m", "password": "Secret123"})
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );

    let (owner, owner_token) = app.register("owner").await;
    let owner_tid = TestApp::tenant_of(&owner);
    let (status, member) = app
        .post(
            "/api/tenant/users",
            Some(&owner_token),
            json!({"username": "teammate", "password": "Secret123", "tenant_id": "evil", "role": "admin"}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED, "{member}");
    assert_eq!(member["tenant_id"], owner_tid);
    assert_eq!(member["is_active"], true);
    assert!(member.get("role").is_none());
    assert_eq!(member.as_object().unwrap().len(), 4);

    // Member logs in via OAuth2 form and lands in owner's tenant.
    let (status, _, tok) = post_form(
        &app.router,
        "/api/auth/token",
        "username=teammate&password=Secret123",
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, me) = app
        .get("/api/me", Some(tok["access_token"].as_str().unwrap()))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(me["tenant_id"], owner_tid);

    // Add a second member and verify ORDER BY id ASC and fields.
    let (status, third) = app
        .post(
            "/api/tenant/users",
            Some(&owner_token),
            json!({"username": "thirduser", "password": "Secret123"}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, listed) = app.get("/api/tenant/users", Some(&owner_token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["tenant_id"], owner_tid);
    assert_eq!(listed["tenant_name"], "Test Tenant");
    let users = listed["users"].as_array().expect("users array");
    assert_eq!(users.len(), 3);
    assert_eq!(users[0]["username"], "owner");
    assert_eq!(users[1]["username"], "teammate");
    assert_eq!(users[2]["username"], "thirduser");
    let id0 = users[0]["id"].as_i64().unwrap();
    let id1 = users[1]["id"].as_i64().unwrap();
    let id2 = users[2]["id"].as_i64().unwrap();
    assert!(id0 < id1 && id1 < id2);
    assert!(id0 == owner["id"].as_i64().unwrap());
    for entry in users {
        assert_eq!(entry.as_object().unwrap().len(), 5);
        assert!(entry["created_at"].as_str().unwrap().contains('T'));
        assert_eq!(entry["tenant_id"], owner_tid);
    }
    assert!(third["id"].as_i64().unwrap() > member["id"].as_i64().unwrap());
}

#[tokio::test]
async fn tenant_users_duplicate_and_cross_tenant_isolation() {
    let app = TestApp::start(Options::default()).await;
    let (_, alice_token) = app.register("alice").await;
    let (_, bob_token) = app.register("bob").await;

    let (status, body) = app
        .post(
            "/api/tenant/users",
            Some(&alice_token),
            json!({"username": "alice", "password": "Secret123"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(body["detail"].as_str().unwrap().contains("already exists"));

    // Bob cannot be added to alice's tenant with the same username (global UNIQUE, as Python).
    let (status, _) = app
        .post(
            "/api/tenant/users",
            Some(&bob_token),
            json!({"username": "alice", "password": "Secret123"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    app.post(
        "/api/tenant/users",
        Some(&bob_token),
        json!({"username": "bobby", "password": "Secret123"}),
    )
    .await;
    let (_, bob_list) = app.get("/api/tenant/users", Some(&bob_token)).await;
    let bob_users = bob_list["users"].as_array().unwrap();
    assert_eq!(bob_users.len(), 2);
    assert!(bob_users.iter().all(|u| u["username"] != "teammate"));
    assert_eq!(bob_list["tenant_name"], "Test Tenant");

    let (status, _) = app
        .post(
            "/api/tenant/users",
            Some(&alice_token),
            json!({"username": "bad", "password": "weak"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let (status, _) = app
        .post(
            "/api/tenant/users",
            Some(&alice_token),
            json!({"username": "ab", "password": "Secret123"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn form_login_with_charset_parameter_and_bcrypt_72_byte_truncation() {
    let app = TestApp::start(Options::default()).await;
    // Python bcrypt truncates raw bytes at 72: ASCII prefix shared up to byte 72 verifies.
    let prefix = "A".repeat(40);
    let suffix_a = format!("{}b{}", "a".repeat(30), "1"); // len = 40 + 30 + 1 + 1 = 72? adjust
    let pw1 = format!("{prefix}{}{suffix_a}", "x".repeat(10)); // 40+10+32 = 82 bytes -> first 72 = prefix + 10 x + 22 a
    let pw2 = format!("{prefix}{}{suffix_a}", "x".repeat(10) + &"z".repeat(20)); // differs after byte 72
                                                                                 // Build clean pair differing only after byte 72.
    let common_72 = format!("{}1A", "p".repeat(70)); // 72 bytes with upper, lower, digit
    assert_eq!(common_72.len(), 72);
    let pw_short = format!("{common_72}-one");
    let pw_long = format!("{common_72}-two-different-tail");
    let _ = (pw1, pw2);
    let (status, _) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "longpw", "password": pw_short}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);

    let form = format!("username=longpw&password={}", pw_long);
    let (status, _, body) = {
        let (s, _, b) = raw_request(
            &app.router,
            "POST",
            "/api/auth/token",
            Some("application/x-www-form-urlencoded; charset=UTF-8"),
            form.into_bytes(),
            None,
        )
        .await;
        (
            s,
            (),
            serde_json::from_slice::<Value>(&b).unwrap_or(Value::Null),
        )
    };
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn tenant_name_preserved_and_custom_value_returned_in_list() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("charlie").await; // tenant_name = "Test Tenant"
    let (_, listed) = app.get("/api/tenant/users", Some(&token)).await;
    assert_eq!(listed["tenant_name"], "Test Tenant");

    // Explicit non-empty tenant_name.
    let (status, _) = app
        .post(
            "/api/auth/register",
            None,
            json!({"username": "dana", "password": "Secret123", "tenant_name": "  R&D Lab  "}),
        )
        .await;
    assert_eq!(status, StatusCode::CREATED);
    let dana_tok = app.state.auth.login("dana", "Secret123").unwrap();
    let (_, listed) = app.get("/api/tenant/users", Some(&dana_tok)).await;
    assert_eq!(listed["tenant_name"], "R&D Lab");
}

#[tokio::test]
async fn sub_only_jwt_can_access_tenant_users_and_consistency() {
    let app = TestApp::start(Options::default()).await;
    let (user, _) = app.register("alice").await;
    let token = sign("mock-signing-secret", &json!({"sub": "alice"}));

    let (status, listed) = app.get("/api/tenant/users", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(listed["tenant_id"], user["tenant_id"]);
    assert_eq!(listed["users"].as_array().unwrap().len(), 1);

    let (status, consistency) = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(consistency["status"], "ok");
}
