//! Integration tests for explicit corpus binding (Feature A master-key binding,
//! Feature B native one-time invite-code self-service binding, and unbinding).
//!
//! Everything runs in-process (`tower::ServiceExt::oneshot`) against a real
//! `auth.db` and temporary tenant data root, with scripted mock upstreams.

mod common;

use common::{Options, TestApp};
use serde_json::{json, Value};

const MASTER_KEY: &str = "test-binding-master-key-4f8a9c";
const ACME_KEY: &str = "test-binding-service-key-acme-1122";
const OTHER_KEY: &str = "test-binding-service-key-other-3344";

async fn binding_app(extra: &[(&str, &str)]) -> TestApp {
    let service_keys = json!({
        "acme-corp": ACME_KEY,
        "other-corp": OTHER_KEY,
    })
    .to_string();
    let mut envs = vec![
        ("BYRAG_TENANT_PROJECTION_KEY", MASTER_KEY),
        ("BYRAG_TENANT_SERVICE_KEYS", service_keys.as_str()),
        ("BYRAG_TENANT_WORKSPACE_ISOLATION", "separate"),
    ];
    envs.extend_from_slice(extra);
    TestApp::start_with_extra_env(Options::default(), &envs).await
}

fn bearer(token: &str) -> (String, String) {
    ("Authorization".to_string(), format!("Bearer {token}"))
}

fn hdr_refs(pairs: &[(String, String)]) -> Vec<(&str, &str)> {
    pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

fn master_headers(ext_tenant: Option<&str>, ws: Option<&str>) -> Vec<(&'static str, String)> {
    let mut headers = vec![("X-Byrag-Tenant-Key", MASTER_KEY.to_string())];
    if let Some(ext) = ext_tenant {
        headers.push(("X-Tenant-Id", ext.to_string()));
    }
    if let Some(ws) = ws {
        headers.push(("X-Workspace-Id", ws.to_string()));
    }
    headers
}

fn service_headers(
    key: &str,
    ext_tenant: &str,
    ws: Option<&str>,
    actor: Option<&str>,
) -> Vec<(&'static str, String)> {
    let mut headers = vec![
        ("X-Byrag-Tenant-Key", key.to_string()),
        ("X-Tenant-Id", ext_tenant.to_string()),
    ];
    if let Some(ws) = ws {
        headers.push(("X-Workspace-Id", ws.to_string()));
    }
    if let Some(actor) = actor {
        headers.push(("X-Actor-User-Id", actor.to_string()));
    }
    headers
}

async fn send_owned(
    app: &TestApp,
    method: &str,
    path: &str,
    headers: &[(&str, String)],
    body: Option<Value>,
) -> (u16, Value) {
    let refs: Vec<(&str, &str)> = headers.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let (status, value) = app.send_headers(method, path, &refs, body).await;
    (status.as_u16(), value)
}

async fn post_master(app: &TestApp, path: &str, body: Value) -> (u16, Value) {
    let headers: Vec<(&str, String)> = master_headers(None, None);
    send_owned(app, "POST", path, &headers, Some(body)).await
}

async fn get_master(app: &TestApp, path: &str) -> (u16, Value) {
    let headers: Vec<(&str, String)> = master_headers(None, None);
    send_owned(app, "GET", path, &headers, None).await
}

fn retrieve_body(question: &str) -> Value {
    json!({
        "question": question,
        "top_k": 5,
        "use_bm25": true,
        "use_graph": false,
        "use_rerank": false,
        "auto_route": false
    })
}

fn response_texts(response: &Value) -> String {
    response["source_documents"]
        .as_array()
        .map(|docs| {
            docs.iter()
                .map(|d| d["text"].as_str().unwrap_or("").to_string())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default()
}

async fn bind_master(app: &TestApp, ext_tenant: &str, internal_id: &str) -> (u16, Value) {
    post_master(
        app,
        "/api/tenant/bindings",
        json!({ "external_tenant_id": ext_tenant, "internal_tenant_id": internal_id }),
    )
    .await
}

// ---------------------------------------------------------------------------
// Feature A — master-key explicit binding
// ---------------------------------------------------------------------------

#[tokio::test]
async fn master_binding_authorization_and_corpus_resolution() {
    let app = binding_app(&[]).await;
    let (native_user, native_token) = app.register("nativeboss").await;
    let n = TestApp::tenant_of(&native_user);
    app.seed_chunks(
        &n,
        &[("seed1", "CORPUS_MARKER_ALPHA native knowledge base")],
    );

    // Auth matrix on POST /api/tenant/bindings.
    let (status, _) = app
        .post(
            "/api/tenant/bindings",
            None,
            json!({ "external_tenant_id": "acme-corp", "internal_tenant_id": n }),
        )
        .await;
    assert_eq!(status.as_u16(), 401, "no credentials -> 401");

    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/bindings",
            &hdr_refs(&[bearer(&native_token)]),
            Some(json!({ "external_tenant_id": "acme-corp", "internal_tenant_id": n })),
        )
        .await;
    assert_eq!(
        status.as_u16(),
        403,
        "native JWT cannot create master binding"
    );

    let acme_headers = service_headers(ACME_KEY, "acme-corp", None, None);
    let (status, _) = send_owned(
        &app,
        "POST",
        "/api/tenant/bindings",
        &acme_headers,
        Some(json!({ "external_tenant_id": "acme-corp", "internal_tenant_id": n })),
    )
    .await;
    assert_eq!(status, 403, "per-tenant service key cannot create binding");

    // Wrong key -> 401.
    let (status, _) = send_owned(
        &app,
        "POST",
        "/api/tenant/bindings",
        &[("X-Byrag-Tenant-Key", "wrong-key".to_string())],
        Some(json!({ "external_tenant_id": "acme-corp", "internal_tenant_id": n })),
    )
    .await;
    assert_eq!(status, 401, "wrong key -> 401");

    // Nonexistent target internal_tenant_id -> 404 (does not create a fake native tenant).
    let (status, body) = bind_master(&app, "acme-corp", "deadbeefdeadbeefdeadbeefdeadbeef").await;
    assert_eq!(status, 404, "{body}");
    assert_eq!(app.state.auth.tenant_count().unwrap(), 1);

    // Master key binds acme-corp -> N (even without X-Tenant-Id header).
    let (status, created) = bind_master(&app, "acme-corp", &n).await;
    assert!(status == 200 || status == 201, "{status}: {created}");
    assert_eq!(created["binding_kind"], "master");
    assert_eq!(created["bound"], true);
    assert_eq!(created["created"], true);
    assert_eq!(created["is_active"], true);
    assert_eq!(created["internal_tenant_id"], n);
    assert_eq!(created["external_tenant_id"], "acme-corp");

    // Idempotent re-bind of the same pair -> 200, created=false.
    let (status, again) = bind_master(&app, "acme-corp", &n).await;
    assert_eq!(status, 200, "{again}");
    assert_eq!(again["created"], false);

    // Projected calls resolve to N with and without workspace, master or per-tenant key.
    for (key, ws, actor) in [
        (MASTER_KEY, None, Some("alice@acme.example")),
        (MASTER_KEY, Some("engineering"), Some("alice@acme.example")),
        (ACME_KEY, Some("ws_default"), None),
        (ACME_KEY, None, None),
    ] {
        let headers = service_headers(key, "acme-corp", ws, actor);
        let (status, me) = send_owned(&app, "GET", "/api/me", &headers, None).await;
        assert_eq!(status, 200, "{me}");
        assert_eq!(me["tenant_id"], n, "ws={ws:?}");

        let (status, found) = send_owned(
            &app,
            "POST",
            "/api/retrieve",
            &headers,
            Some(retrieve_body("CORPUS_MARKER_ALPHA")),
        )
        .await;
        assert_eq!(status, 200, "{found}");
        assert!(
            response_texts(&found).contains("CORPUS_MARKER_ALPHA"),
            "bound tenant must read N's corpus (ws={ws:?}): {found}"
        );
    }

    // GET /api/tenant/bindings lists binding with tenant display name; master-only.
    let (status, listed) = get_master(&app, "/api/tenant/bindings").await;
    assert_eq!(status, 200, "{listed}");
    let items = listed["bindings"].as_array().expect("bindings array");
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["external_tenant_id"], "acme-corp");
    assert_eq!(items[0]["internal_tenant_id"], n);
    assert_eq!(items[0]["binding_kind"], "master");
    assert!(items[0].get("tenant_name").is_some() || items[0].get("name").is_some());

    let (status, _) = send_owned(
        &app,
        "GET",
        "/api/tenant/bindings",
        &service_headers(ACME_KEY, "acme-corp", None, None),
        None,
    )
    .await;
    assert_eq!(status, 403);
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/tenant/bindings",
            &hdr_refs(&[bearer(&native_token)]),
            None,
        )
        .await;
    assert_eq!(status.as_u16(), 403);

    // Auto-projection of an UNBOUND tenant still cannot claim N.
    let (status, other_me) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(MASTER_KEY, "random-unbound-tenant", Some("eng"), None),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_ne!(other_me["tenant_id"], n);

    // With BYRAG_TENANT_WORKSPACE_ISOLATION=shared, unbound auto projection still cannot claim N.
    let shared_app = binding_app(&[("BYRAG_TENANT_WORKSPACE_ISOLATION", "shared")]).await;
    let (u2, _) = shared_app.register("sharedboss").await;
    let n2 = TestApp::tenant_of(&u2);
    let (status, shared_me) = send_owned(
        &shared_app,
        "GET",
        "/api/me",
        &service_headers(MASTER_KEY, &n2, None, None),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_ne!(
        shared_me["tenant_id"], n2,
        "shared mode must never auto-claim native N"
    );
}

#[tokio::test]
async fn critical_regression_prior_workspace_mappings_do_not_shadow_binding() {
    let app = binding_app(&[]).await;
    let (native_user, _token) = app.register("corpusowner").await;
    let n = TestApp::tenant_of(&native_user);
    app.seed_chunks(
        &n,
        &[("bound_seed", "SHARED_CORPUS_SECRET_MARKER in native corpus")],
    );

    // BEFORE binding: external tenant queries workspace "eng" in default `separate` mode,
    // creating an auto empty mapping for (shadow-corp, eng).
    let (status, pre_me) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(
            MASTER_KEY,
            "shadow-corp",
            Some("eng"),
            Some("dev@shadow.example"),
        ),
        None,
    )
    .await;
    assert_eq!(status, 200, "{pre_me}");
    let auto_eng_id = pre_me["tenant_id"].as_str().unwrap().to_string();
    assert_ne!(auto_eng_id, n);

    // Also create an explicit per-workspace mapping for "sales" via sync/tenants.
    let (status, sales_row) = post_master(
        &app,
        "/api/tenant/sync/tenants",
        json!({ "external_tenant_id": "shadow-corp", "workspace_id": "sales" }),
    )
    .await;
    assert_eq!(status, 200, "{sales_row}");
    let auto_sales_id = sales_row["internal_tenant_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(auto_sales_id, n);

    // Bind shadow-corp -> N via master key.
    let (status, _) = bind_master(&app, "shadow-corp", &n).await;
    assert!(status == 200 || status == 201);

    // NOW workspace "eng", "sales", brand-new "ops", and no workspace ALL resolve to N.
    for ws in [None, Some("eng"), Some("sales"), Some("ops")] {
        let headers = service_headers(MASTER_KEY, "shadow-corp", ws, Some("dev@shadow.example"));
        let (status, me) = send_owned(&app, "GET", "/api/me", &headers, None).await;
        assert_eq!(status, 200, "{me}");
        assert_eq!(
            me["tenant_id"], n,
            "workspace {ws:?} must resolve to bound N"
        );

        let (status, found) = send_owned(
            &app,
            "POST",
            "/api/retrieve",
            &headers,
            Some(retrieve_body("SHARED_CORPUS_SECRET_MARKER")),
        )
        .await;
        assert_eq!(status, 200, "ws={ws:?}: {found}");
        assert!(
            response_texts(&found).contains("SHARED_CORPUS_SECRET_MARKER"),
            "ws={ws:?} must retrieve N's docs: {found}"
        );
    }

    // Deactivation of bound tenant blocks every workspace immediately; reactivation restores.
    let (status, deact) = post_master(
        &app,
        "/api/tenant/sync/tenants",
        json!({ "external_tenant_id": "shadow-corp", "is_active": false }),
    )
    .await;
    assert_eq!(status, 200, "{deact}");
    for ws in [None, Some("eng")] {
        let headers = service_headers(MASTER_KEY, "shadow-corp", ws, Some("dev@shadow.example"));
        let (status, body) = send_owned(
            &app,
            "POST",
            "/api/retrieve",
            &headers,
            Some(retrieve_body("MARKER")),
        )
        .await;
        assert_eq!(
            status, 403,
            "deactivated bound tenant must be 403 (ws={ws:?}): {body}"
        );
        assert_eq!(body["detail"], "Projected tenant is deactivated");
    }

    let (status, _) = post_master(
        &app,
        "/api/tenant/sync/tenants",
        json!({ "external_tenant_id": "shadow-corp", "is_active": true }),
    )
    .await;
    assert_eq!(status, 200);
    let (status, _) = send_owned(
        &app,
        "POST",
        "/api/retrieve",
        &service_headers(MASTER_KEY, "shadow-corp", Some("eng"), None),
        Some(retrieve_body("SHARED_CORPUS_SECRET_MARKER")),
    )
    .await;
    assert_eq!(status, 200);
}

#[tokio::test]
async fn one_native_corpus_allows_only_one_external_binding() {
    let app = binding_app(&[]).await;
    let (u1, _) = app.register("ownerone").await;
    let n = TestApp::tenant_of(&u1);

    let (status, _) = bind_master(&app, "corp-A", &n).await;
    assert!(status == 200 || status == 201);

    let (status, body) = bind_master(&app, "corp-B", &n).await;
    assert_eq!(status, 409, "{body}");
    assert!(
        body["detail"].as_str().unwrap().contains("already bound"),
        "{body}"
    );

    // Unbind corp-A then corp-B succeeds; binding N to two different workspaces via body.workspace_id
    // still stores ONE tenant-level binding (no UNIQUE violation).
    let (status, unbind) = post_master(
        &app,
        "/api/tenant/bindings/unbind",
        json!({ "external_tenant_id": "corp-A" }),
    )
    .await;
    assert_eq!(status, 200, "{unbind}");
    assert_eq!(unbind["bound"], false);

    let (status, b1) = post_master(
        &app,
        "/api/tenant/bindings",
        json!({ "external_tenant_id": "corp-B", "internal_tenant_id": n, "workspace_id": "ws-one" }),
    )
    .await;
    assert_eq!(status, 201, "{b1}");
    assert_eq!(b1["internal_tenant_id"], n);

    let (_s, listed) = get_master(&app, "/api/tenant/bindings").await;
    let items = listed["bindings"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["external_tenant_id"], "corp-B");
}

#[tokio::test]
async fn unbind_preserves_native_corpus_and_restores_isolation() {
    let app = binding_app(&[]).await;
    let (native_user, native_token) = app.register("keepdata").await;
    let n = TestApp::tenant_of(&native_user);
    app.seed_chunks(&n, &[("keep_chunk", "KEEP_ME_NATIVE_CORPUS_CHUNK")]);

    let (status, _) = bind_master(&app, "acme-corp", &n).await;
    assert!(status == 200 || status == 201);

    // Native JWT cannot unbind a master binding -> 403.
    let (status, _) = app
        .post(
            "/api/tenant/bindings/unbind",
            Some(&native_token),
            json!({ "external_tenant_id": "acme-corp" }),
        )
        .await;
    assert_eq!(status.as_u16(), 403);

    // Master unbinds via POST /api/tenant/bindings/unbind.
    let (status, unbound) = post_master(
        &app,
        "/api/tenant/bindings/unbind",
        json!({ "external_tenant_id": "acme-corp" }),
    )
    .await;
    assert_eq!(status, 200, "{unbound}");
    assert_eq!(unbound["bound"], false);

    // Unbinding again -> 404 (nothing bound).
    let (status, _) = post_master(
        &app,
        "/api/tenant/bindings/unbind",
        json!({ "external_tenant_id": "acme-corp" }),
    )
    .await;
    assert_eq!(status, 404);

    // Native tenant row and its documents are intact.
    let (status, me) = app.get("/api/me", Some(&native_token)).await;
    assert_eq!(status, 200);
    assert_eq!(me["tenant_id"], n);
    let (status, found) = app
        .post(
            "/api/retrieve",
            Some(&native_token),
            retrieve_body("KEEP_ME_NATIVE_CORPUS_CHUNK"),
        )
        .await;
    assert_eq!(status, 200, "{found}");
    assert!(response_texts(&found).contains("KEEP_ME_NATIVE_CORPUS_CHUNK"));

    // External tenant no longer resolves to N and no longer reads N's corpus.
    let (status, ext_me) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(ACME_KEY, "acme-corp", None, None),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_ne!(ext_me["tenant_id"], n);
    let (status, ext_found) = send_owned(
        &app,
        "POST",
        "/api/retrieve",
        &service_headers(ACME_KEY, "acme-corp", None, None),
        Some(retrieve_body("KEEP_ME_NATIVE_CORPUS_CHUNK")),
    )
    .await;
    assert!(
        status != 200 || !response_texts(&ext_found).contains("KEEP_ME_NATIVE_CORPUS_CHUNK"),
        "unbound external tenant must NOT read N: {ext_found}"
    );

    // DELETE /api/tenant/bindings?external_tenant_id=... also works (master only).
    let (status, _) = bind_master(&app, "acme-corp", &n).await;
    assert!(status == 200 || status == 201);
    let (status, _) = send_owned(
        &app,
        "DELETE",
        "/api/tenant/bindings?external_tenant_id=acme-corp",
        &master_headers(None, None),
        None,
    )
    .await;
    assert_eq!(status, 200);
    let (_s, listed) = get_master(&app, "/api/tenant/bindings").await;
    assert_eq!(listed["bindings"].as_array().unwrap().len(), 0);
}

// ---------------------------------------------------------------------------
// Feature B — native one-time invite-code self-service binding
// ---------------------------------------------------------------------------

#[tokio::test]
async fn invite_create_redeem_single_use_and_hash_only_storage() {
    let app = binding_app(&[]).await;
    let (native_user, native_token) = app.register("issuerboss").await;
    let n = TestApp::tenant_of(&native_user);
    app.seed_chunks(&n, &[("inv_seed", "INVITE_FLOW_SECRET_MARKER inside N")]);

    // Projection callers (service keys) cannot create invites -> 403.
    let (status, _) = send_owned(
        &app,
        "POST",
        "/api/tenant/bindings/invites",
        &master_headers(None, None),
        Some(json!({})),
    )
    .await;
    assert_eq!(status, 403);
    // Even per-tenant key with X-Tenant-Id -> 403.
    let (status, _) = send_owned(
        &app,
        "POST",
        "/api/tenant/bindings/invites",
        &service_headers(ACME_KEY, "acme-corp", None, None),
        Some(json!({})),
    )
    .await;
    assert_eq!(status, 403);
    // Unauthenticated -> 401.
    let (status, _) = app
        .post("/api/tenant/bindings/invites", None, json!({}))
        .await;
    assert_eq!(status.as_u16(), 401);

    // Native member creates invite (default TTL 1800s).
    let (status, invite) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&native_token),
            json!({}),
        )
        .await;
    assert_eq!(status, 201, "{invite}");
    let token = invite["invite_token"]
        .as_str()
        .expect("invite_token")
        .to_string();
    assert!(token.starts_with("byrag_inv_"), "{token}");
    assert_eq!(token.len(), "byrag_inv_".len() + 64, "{token}");
    assert!(token["byrag_inv_".len()..]
        .chars()
        .all(|c| c.is_ascii_hexdigit()));
    assert_eq!(invite["internal_tenant_id"], n);
    assert!(invite["external_tenant_id"].is_null());
    let expires_at = invite["expires_at"].as_i64().unwrap();
    let now = chrono::Utc::now().timestamp();
    assert!(
        (expires_at - now - 1800).abs() <= 5,
        "default TTL 1800s: {invite}"
    );

    // Below-min clamp 10 -> 60; above-max clamp -> 86400.
    let (status, short_inv) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&native_token),
            json!({ "expires_in_secs": 10 }),
        )
        .await;
    assert_eq!(status, 201);
    let short_exp = short_inv["expires_at"].as_i64().unwrap() - now;
    assert!(
        (58..=62).contains(&short_exp),
        "clamp to 60s got {short_exp}"
    );

    let (status, long_inv) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&native_token),
            json!({ "expires_in_secs": 999_999 }),
        )
        .await;
    assert_eq!(status, 201);
    let long_exp = long_inv["expires_at"].as_i64().unwrap() - now;
    assert!(
        (86_395..=86_405).contains(&long_exp),
        "clamp to 86400s got {long_exp}"
    );

    // Database stores ONLY the SHA-256 hash, never plaintext token or hash in list API.
    {
        let conn = rusqlite::Connection::open(app.dir.path().join("auth.db")).unwrap();
        let hashes: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT token_hash FROM tenant_binding_invites")
                .unwrap();
            stmt.query_map([], |r| r.get::<_, String>(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };
        assert!(hashes.contains(&byrag_rag::tenant_projection::sha256_hex(&token)));
        for h in &hashes {
            assert_eq!(h.len(), 64);
            assert!(!token.contains(h.as_str()));
        }
        let raw_dump: String = conn
            .query_row(
                "SELECT group_concat(id || ':' || token_hash || ':' || internal_tenant_id || ':' || created_by, '|') FROM tenant_binding_invites",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            !raw_dump.contains(&token),
            "plaintext token must never appear in DB"
        );
    }

    // List invites metadata (no token_hash / invite_token fields).
    let (status, listed) = app
        .get("/api/tenant/bindings/invites", Some(&native_token))
        .await;
    assert_eq!(status, 200, "{listed}");
    let arr = listed["invites"].as_array().unwrap();
    assert!(arr.len() >= 3);
    let item = arr
        .iter()
        .find(|it| it["created_by"] == "issuerboss")
        .unwrap();
    assert_eq!(item["revoked"], false);
    assert!(item["redeemed_at"].is_null());
    assert!(item.get("token_hash").is_none());
    assert!(item.get("invite_token").is_none());

    // Native BY_RAG JWT cannot redeem an invite -> 403.
    let (status, _) = app
        .post(
            "/api/tenant/bindings/redeem",
            Some(&native_token),
            json!({ "invite_token": token, "external_tenant_id": "partner-corp" }),
        )
        .await;
    assert_eq!(status.as_u16(), 403);

    // Redeem with master projection key -> 200, partner-corp now resolves to N.
    let (status, redeemed) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": token, "external_tenant_id": "partner-corp" }),
    )
    .await;
    assert_eq!(status, 200, "{redeemed}");
    assert_eq!(redeemed["binding_kind"], "invite");
    assert_eq!(redeemed["internal_tenant_id"], n);
    assert_eq!(redeemed["external_tenant_id"], "partner-corp");
    assert_eq!(redeemed["bound"], true);

    // partner-corp reads N's marker across arbitrary workspaces.
    let (status, found) = send_owned(
        &app,
        "POST",
        "/api/retrieve",
        &service_headers(
            MASTER_KEY,
            "partner-corp",
            Some("whatever-ws"),
            Some("user@partner.example"),
        ),
        Some(retrieve_body("INVITE_FLOW_SECRET_MARKER")),
    )
    .await;
    assert_eq!(status, 200, "{found}");
    assert!(response_texts(&found).contains("INVITE_FLOW_SECRET_MARKER"));

    // Single-use: second redeem of exact same token (for another tenant) fails 400 and does NOT bind.
    let (status, second) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": token, "external_tenant_id": "partner-corp-2" }),
    )
    .await;
    assert_eq!(status, 400, "{second}");
    assert_eq!(
        second["detail"],
        "Invite is invalid, expired, revoked, or already used."
    );

    // partner-corp-2 does NOT resolve to N.
    let (status, me2) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(MASTER_KEY, "partner-corp-2", None, None),
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_ne!(me2["tenant_id"], n);

    // Unknown token -> 404.
    let (status, _) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({
            "invite_token": format!("byrag_inv_{}", "0".repeat(64)),
            "external_tenant_id": "partner-corp-3"
        }),
    )
    .await;
    assert_eq!(status, 404);

    // Revoke flow: native creates -> another native tenant CANNOT revoke (404) -> owner revokes -> redeem 400.
    let (status, inv2) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&native_token),
            json!({}),
        )
        .await;
    assert_eq!(status, 201);
    let token2 = inv2["invite_token"].as_str().unwrap().to_string();
    let invite_id = app
        .get("/api/tenant/bindings/invites", Some(&native_token))
        .await
        .1["invites"]
        .as_array()
        .unwrap()
        .iter()
        .max_by_key(|it| it["id"].as_i64().unwrap())
        .unwrap()["id"]
        .as_i64()
        .unwrap();

    let (_u_other, token_other) = app.register("otherboss").await;
    let (status, _) = app
        .post(
            "/api/tenant/bindings/invites/revoke",
            Some(&token_other),
            json!({ "id": invite_id }),
        )
        .await;
    assert_eq!(status.as_u16(), 404, "cross-tenant revoke must be 404");

    // Other tenant's invites not visible in list.
    let (_, other_list) = app
        .get("/api/tenant/bindings/invites", Some(&token_other))
        .await;
    assert_eq!(other_list["invites"].as_array().unwrap().len(), 0);

    let (status, revoked) = app
        .post(
            "/api/tenant/bindings/invites/revoke",
            Some(&native_token),
            json!({ "id": invite_id }),
        )
        .await;
    assert_eq!(status, 200, "{revoked}");
    assert_eq!(revoked["revoked"], true);

    let (status, _) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": token2, "external_tenant_id": "partner-x" }),
    )
    .await;
    assert_eq!(status, 400);

    // Native member of N CAN unbind invite-bound external tenant from N, and cannot unbind master one.
    let (status, unbound) = app
        .post(
            "/api/tenant/bindings/unbind",
            Some(&native_token),
            json!({ "external_tenant_id": "partner-corp" }),
        )
        .await;
    assert_eq!(status, 200, "{unbound}");

    let (status, _) = bind_master(&app, "master-bound-corp", &n).await;
    assert!(status == 200 || status == 201);
    let (status, _) = app
        .post(
            "/api/tenant/bindings/unbind",
            Some(&native_token),
            json!({ "external_tenant_id": "master-bound-corp" }),
        )
        .await;
    assert_eq!(status.as_u16(), 403);
}

#[tokio::test]
async fn invite_tenant_restriction_and_redeem_auth_rules() {
    let app = binding_app(&[]).await;
    let (_u, native_token) = app.register("restrictboss").await;

    // Create invite restricted to only-this-corp.
    let (status, invite) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&native_token),
            json!({ "expires_in_secs": 1800, "external_tenant_id": "only-this-corp" }),
        )
        .await;
    assert_eq!(status, 201, "{invite}");
    let token = invite["invite_token"].as_str().unwrap().to_string();
    assert_eq!(invite["external_tenant_id"], "only-this-corp");

    // Wrong tenant attempt -> 403 and does NOT consume token.
    let (status, body) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": token, "external_tenant_id": "other-corp" }),
    )
    .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(
        body["detail"],
        "Invite is restricted to a specific external tenant."
    );

    // Right tenant succeeds (proving token was not consumed).
    let (status, redeemed) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": token, "external_tenant_id": "only-this-corp" }),
    )
    .await;
    assert_eq!(status, 200, "{redeemed}");

    // Per-tenant service key CAN redeem for its OWN bound external_tenant_id, NOT for others.
    let (_u2, tok2) = app.register("pertenantboss").await;
    let (status, inv3) = app
        .post("/api/tenant/bindings/invites", Some(&tok2), json!({}))
        .await;
    assert_eq!(status, 201);
    let token3 = inv3["invite_token"].as_str().unwrap().to_string();

    let wrong_key_hdrs = service_headers(ACME_KEY, "acme-corp", None, None);
    let (status, _) = send_owned(
        &app,
        "POST",
        "/api/tenant/bindings/redeem",
        &wrong_key_hdrs,
        Some(json!({ "invite_token": token3, "external_tenant_id": "other-corp" })),
    )
    .await;
    assert_eq!(
        status, 403,
        "per-tenant key cannot redeem for a different tenant"
    );

    // Master key configured + NO credential at all -> 401 (never anonymous redeem when master key set).
    let (status, _) = app
        .post(
            "/api/tenant/bindings/redeem",
            None,
            json!({ "invite_token": token3, "external_tenant_id": "acme-corp" }),
        )
        .await;
    assert_eq!(
        status.as_u16(),
        401,
        "anonymous redeem forbidden when master key configured"
    );

    let (status, ok) = send_owned(
        &app,
        "POST",
        "/api/tenant/bindings/redeem",
        &wrong_key_hdrs,
        Some(json!({ "invite_token": token3, "external_tenant_id": "acme-corp" })),
    )
    .await;
    assert_eq!(status, 200, "{ok}");

    // When BYRAG_TENANT_PROJECTION_KEY is UNSET, bearer of 256-bit invite_token can redeem without any key.
    let no_key_app = TestApp::start_with_extra_env(
        Options::default(),
        &[
            ("BYRAG_TENANT_PROJECTION_KEY", ""),
            ("BYRAG_TENANT_SERVICE_KEYS", ""),
            ("BYRAG_TENANT_WORKSPACE_ISOLATION", "separate"),
        ],
    )
    .await;
    let (_nu, ntok) = no_key_app.register("nokeyboss").await;
    let (status, ninv) = no_key_app
        .post("/api/tenant/bindings/invites", Some(&ntok), json!({}))
        .await;
    assert_eq!(status, 201, "{ninv}");
    let ntoken = ninv["invite_token"].as_str().unwrap();
    let (status, nred) = no_key_app
        .post(
            "/api/tenant/bindings/redeem",
            None,
            json!({ "invite_token": ntoken, "external_tenant_id": "keyless-ext-corp" }),
        )
        .await;
    assert_eq!(status, 200, "{nred}");
    // Single-use still enforced in keyless mode.
    let (status, _) = no_key_app
        .post(
            "/api/tenant/bindings/redeem",
            None,
            json!({ "invite_token": ntoken, "external_tenant_id": "keyless-ext-corp-2" }),
        )
        .await;
    assert_eq!(status, 400);
}

// ---------------------------------------------------------------------------
// Store-level clock override: deterministic expiry + concurrency safety
// ---------------------------------------------------------------------------

#[test]
fn invite_expiry_uses_strict_deadline_and_wrong_tenant_does_not_consume() {
    use byrag_rag::config::WorkspaceIsolation;
    use byrag_rag::tenant_projection::TenantProjectionStore;
    use std::sync::Arc;

    let dir = tempfile::tempdir().unwrap();
    let auth_cfg = byrag_rag::config::AuthConfig {
        secret: byrag_rag::config::Secret::new("binding-test-secret"),
        db_path: dir.path().join("auth.db"),
        allow_anonymous: false,
        token_ttl: std::time::Duration::from_secs(3600),
        bcrypt_cost: 4,
    };
    let auth = Arc::new(byrag_rag::auth::AuthStore::open(auth_cfg).unwrap());
    let native = auth
        .register("expiryboss", "Passw0rd", Some("Expiry Corp"))
        .unwrap();
    let store = TenantProjectionStore::open(auth, WorkspaceIsolation::Separate).unwrap();

    let invite = store
        .create_invite(&native.tenant_id, "expiryboss", Some(60), Some("only-corp"))
        .unwrap();
    let now = chrono::Utc::now().timestamp();
    assert!(invite.expires_at >= now + 60 && invite.expires_at <= now + 62);

    // Wrong tenant -> Err(Forbidden) at store level and does not consume.
    let wrong = store.redeem_invite_at(&invite.invite_token, "wrong-corp", now + 10);
    assert!(matches!(
        wrong,
        Err(byrag_rag::error::ApiError::Forbidden(_))
    ));

    // At exactly `expires_at` -> expired (expires_at <= now), non-enumerating 400.
    let expired = store.redeem_invite_at(&invite.invite_token, "only-corp", invite.expires_at);
    match expired {
        Err(byrag_rag::error::ApiError::BadRequest(msg)) => {
            assert_eq!(msg, byrag_rag::tenant_projection::INVITE_UNUSABLE_MESSAGE);
        }
        other => panic!("expected BadRequest on expiry, got {other:?}"),
    }

    // Fresh invite (TTL 60s -> expires at now+60), redeem at now+59 -> succeeds; replay -> 400.
    let inv2 = store
        .create_invite(&native.tenant_id, "expiryboss", Some(60), None)
        .unwrap();
    let before_deadline = inv2.expires_at - 1;
    let ok = store.redeem_invite_at(&inv2.invite_token, "replay-corp", before_deadline);
    assert!(ok.is_ok(), "{ok:?}");
    let replay = store.redeem_invite_at(&inv2.invite_token, "replay-corp", before_deadline);
    assert!(matches!(
        replay,
        Err(byrag_rag::error::ApiError::BadRequest(_))
    ));

    // A different external tenant CANNOT redeem after redemption (also 400, non-enumerating).
    let replay_other = store.redeem_invite_at(&inv2.invite_token, "attacker-corp", before_deadline);
    assert!(matches!(
        replay_other,
        Err(byrag_rag::error::ApiError::BadRequest(_))
    ));

    // One corpus one binding also holds for invites: another external tenant holding a
    // fresh invite to the SAME native corpus cannot redeem -> 409 (Conflict), and that
    // invite is NOT consumed (so once the first binding is unbound, the invite can redeem).
    store.unbind("replay-corp", None).unwrap();
    let inv_corp1 = store
        .create_invite(&native.tenant_id, "expiryboss", Some(600), Some("corp-one"))
        .unwrap();
    let r1 = store.redeem_invite_at(&inv_corp1.invite_token, "corp-one", now + 20);
    assert!(r1.is_ok(), "{r1:?}");

    let inv_corp2 = store
        .create_invite(&native.tenant_id, "expiryboss", Some(600), Some("corp-two"))
        .unwrap();
    let r2 = store.redeem_invite_at(&inv_corp2.invite_token, "corp-two", now + 21);
    assert!(
        matches!(r2, Err(byrag_rag::error::ApiError::Conflict(_))),
        "{r2:?}"
    );

    // Unbind corp-one -> now corp-two's unredeemed invite can succeed!
    let unbound = store.unbind("corp-one", None).unwrap();
    assert_eq!(unbound, native.tenant_id);
    let r2_retry = store.redeem_invite_at(&inv_corp2.invite_token, "corp-two", now + 22);
    assert!(r2_retry.is_ok(), "{r2_retry:?}");
}

#[tokio::test]
async fn redeem_conflict_returns_409_and_anon_fallback_never_applies_to_bindings() {
    let app = binding_app(&[]).await;
    let (_u, ntok) = app.register("conflictboss").await;

    // Native corpus A and B, with an invite for corpus A redeemed by corp-X.
    let (_u2, ntok2) = app.register("secondboss").await;
    let (s1, i1) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&ntok),
            json!({ "external_tenant_id": "corp-X" }),
        )
        .await;
    assert_eq!(s1, 201);
    let (s2, i2) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&ntok2),
            json!({ "external_tenant_id": "corp-X" }),
        )
        .await;
    assert_eq!(s2, 201);

    // corp-X redeems invite from corpus A -> bound to A.
    let t1 = i1["invite_token"].as_str().unwrap();
    let (status, _) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": t1, "external_tenant_id": "corp-X" }),
    )
    .await;
    assert_eq!(status, 200);

    // corp-X redeems invite from corpus B via HTTP -> rebinds corp-X to corpus B is allowed
    // (corp-X moves from A to B, corpus A is freed). To test the 409 path over HTTP,
    // corp-Y tries to redeem corpus B's invite while corp-X holds B.
    let (_u3, ntok3) = app.register("thirdboss").await;
    let (s3, i3) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&ntok3),
            json!({ "external_tenant_id": "corp-Y" }),
        )
        .await;
    assert_eq!(s3, 201);
    let t3 = i3["invite_token"].as_str().unwrap();
    // Master directly binds corp-Y to corpus B's internal tenant? We get corpus B id via invite response.
    let n_b = i2["internal_tenant_id"].as_str().unwrap().to_string();
    let (s_b, _) = bind_master(&app, "corp-owner-of-B", &n_b).await;
    assert!(s_b == 200 || s_b == 201);

    // Now corp-Y redeems an invite whose target corpus is corpus B? i3 points to ntok3's tenant,
    // which is free — so instead create an invite on ntok2 (corpus B) for corp-Y:
    let (s4, i4) = app
        .post(
            "/api/tenant/bindings/invites",
            Some(&ntok2),
            json!({ "external_tenant_id": "corp-Y" }),
        )
        .await;
    assert_eq!(s4, 201);
    let _ = t3;
    let t4 = i4["invite_token"].as_str().unwrap();
    let (status, conflict) = post_master(
        &app,
        "/api/tenant/bindings/redeem",
        json!({ "invite_token": t4, "external_tenant_id": "corp-Y" }),
    )
    .await;
    assert_eq!(status, 409, "{conflict}");

    // Anonymous fallback: even with BYRAG_ALLOW_ANON=1, binding endpoints require explicit creds.
    let anon_app = binding_app(&[("BYRAG_ALLOW_ANON", "1")]).await;
    for (method, path, body) in [
        ("GET", "/api/tenant/bindings", None),
        (
            "POST",
            "/api/tenant/bindings",
            Some(json!({ "external_tenant_id": "x", "internal_tenant_id": "y" })),
        ),
        (
            "POST",
            "/api/tenant/bindings/unbind",
            Some(json!({ "external_tenant_id": "x" })),
        ),
        ("GET", "/api/tenant/bindings/invites", None),
        ("POST", "/api/tenant/bindings/invites", Some(json!({}))),
        (
            "POST",
            "/api/tenant/bindings/invites/revoke",
            Some(json!({ "id": 1 })),
        ),
        (
            "POST",
            "/api/tenant/bindings/redeem",
            Some(json!({ "invite_token": "byrag_inv_", "external_tenant_id": "x" })),
        ),
    ] {
        let (status, _) = anon_app.send(method, path, None, body).await;
        assert_eq!(
            status, 401,
            "{method} {path} must not allow anonymous access"
        );
    }
}

// ---------------------------------------------------------------------------
// Tenant-wide deactivation propagation (cross-workspace offboarding hole)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn tenant_wide_user_deactivation_covers_all_existing_and_future_workspaces() {
    let app = binding_app(&[("BYRAG_TENANT_WORKSPACE_ISOLATION", "separate")]).await;

    // External user u_leave@corp.com makes authenticated requests in "eng" and "finance" first.
    for ws in ["eng", "finance"] {
        let (status, me) = send_owned(
            &app,
            "GET",
            "/api/me",
            &service_headers(MASTER_KEY, "leave-corp", Some(ws), Some("u_leave@corp.com")),
            None,
        )
        .await;
        assert_eq!(status, 200, "{me}");
        assert_ne!(me["tenant_id"], "");
    }
    // Also for per-tenant key test: sync initial users in "eng" for tenant-a.
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &[("X-Byrag-Tenant-Key", ACME_KEY), ("X-Workspace-Id", "eng")],
            Some(json!({
                "external_tenant_id": "acme-corp",
                "workspace_id": "eng",
                "users": [{"external_user_id": "perkey-leave@acme.example", "is_active": true}]
            })),
        )
        .await;
    assert_eq!(status, 200);

    // Master disables u_leave@corp.com WITHOUT workspace_id -> tenant-wide offboarding.
    let (status, resp) = post_master(
        &app,
        "/api/tenant/sync/users",
        json!({
            "external_tenant_id": "leave-corp",
            "users": [{"external_user_id": "u_leave@corp.com", "is_active": false}]
        }),
    )
    .await;
    assert_eq!(status, 200, "{resp}");
    assert_eq!(resp["propagated_tenant_wide"], true);

    // Blocked in "eng", "finance" AND brand-new workspace "brand_new_workspace".
    for ws in ["eng", "finance", "brand_new_workspace"] {
        let (status, body) = send_owned(
            &app,
            "POST",
            "/api/retrieve",
            &service_headers(MASTER_KEY, "leave-corp", Some(ws), Some("u_leave@corp.com")),
            Some(retrieve_body("anything")),
        )
        .await;
        assert_eq!(
            status, 403,
            "ws={ws} must be blocked after tenant-wide offboard: {body}"
        );
        assert_eq!(body["detail"], "Inactive user");
    }
    // Also blocked when no workspace header is sent (root workspace).
    let (status, _) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(MASTER_KEY, "leave-corp", None, Some("u_leave@corp.com")),
        None,
    )
    .await;
    assert_eq!(status, 403);

    // Admin listing GET /api/tenant/sync/users reflects effective is_active=false in every ws.
    for ws in ["eng", "finance"] {
        let (status, list) = send_owned(
            &app,
            "GET",
            &format!("/api/tenant/sync/users?external_tenant_id=leave-corp&workspace_id={ws}"),
            &master_headers(None, None),
            None,
        )
        .await;
        assert_eq!(status, 200, "{list}");
        let users = list["users"].as_array().unwrap();
        assert_eq!(users.len(), 1, "ws={ws}: {list}");
        assert_eq!(
            users[0]["is_active"], false,
            "listing must show effective is_active=false (ws={ws})"
        );
    }

    // Reactivate tenant-wide without workspace_id -> works in eng, finance, and brand_new_workspace.
    let (status, react) = post_master(
        &app,
        "/api/tenant/sync/users",
        json!({
            "external_tenant_id": "leave-corp",
            "users": [{"external_user_id": "u_leave@corp.com", "is_active": true}]
        }),
    )
    .await;
    assert_eq!(status, 200, "{react}");
    assert_eq!(react["propagated_tenant_wide"], true);
    for ws in ["eng", "finance", "brand_new_workspace"] {
        let (status, body) = send_owned(
            &app,
            "GET",
            "/api/me",
            &service_headers(MASTER_KEY, "leave-corp", Some(ws), Some("u_leave@corp.com")),
            None,
        )
        .await;
        assert_eq!(
            status, 200,
            "ws={ws} should work after tenant-wide reactivation: {body}"
        );
    }

    // Explicit workspace_id sync only touches that workspace (backward compatible, no global status write).
    let (status, scoped) = post_master(
        &app,
        "/api/tenant/sync/users",
        json!({
            "external_tenant_id": "leave-corp",
            "workspace_id": "eng",
            "users": [{"external_user_id": "u_leave@corp.com", "is_active": false}]
        }),
    )
    .await;
    assert_eq!(status, 200, "{scoped}");
    assert_eq!(scoped["propagated_tenant_wide"], false);
    let (s_eng, _) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(
            MASTER_KEY,
            "leave-corp",
            Some("eng"),
            Some("u_leave@corp.com"),
        ),
        None,
    )
    .await;
    let (s_fin, _) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(
            MASTER_KEY,
            "leave-corp",
            Some("finance"),
            Some("u_leave@corp.com"),
        ),
        None,
    )
    .await;
    assert_eq!(s_eng, 403, "explicit eng disable blocks eng");
    assert_eq!(s_fin, 200, "explicit eng disable must NOT disable finance");

    // Re-enable eng for cleanup
    let _ = post_master(
        &app,
        "/api/tenant/sync/users",
        json!({
            "external_tenant_id": "leave-corp",
            "workspace_id": "eng",
            "users": [{"external_user_id": "u_leave@corp.com", "is_active": true}]
        }),
    )
    .await;

    // Per-tenant key for acme-corp CAN do tenant-wide sync on acme-corp (200) and gets 403 for other-corp.
    let per_key_tenant_wide = [
        ("X-Byrag-Tenant-Key", ACME_KEY),
        ("Content-Type", "application/json"),
    ];
    let (status, pk_resp) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &per_key_tenant_wide,
            Some(json!({
                "external_tenant_id": "acme-corp",
                "users": [{"external_user_id": "perkey-leave@acme.example", "is_active": false}]
            })),
        )
        .await;
    assert_eq!(status, 200, "{pk_resp}");
    assert_eq!(pk_resp["propagated_tenant_wide"], true);
    // Existing per-key user in "eng" is deactivated across workspaces:
    let (status, _) = send_owned(
        &app,
        "GET",
        "/api/me",
        &service_headers(
            MASTER_KEY,
            "acme-corp",
            Some("eng"),
            Some("perkey-leave@acme.example"),
        ),
        None,
    )
    .await;
    assert_eq!(status, 403);

    // Cross-tenant per-key sync -> 403.
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &per_key_tenant_wide,
            Some(json!({
                "external_tenant_id": "other-corp",
                "users": [{"external_user_id": "victim@other.example", "is_active": false}]
            })),
        )
        .await;
    assert_eq!(status, 403);
}

#[tokio::test]
async fn tenant_wide_deactivation_also_blocks_external_oidc_jwt_across_workspaces() {
    use axum::routing::get;
    use axum::{Json, Router};
    use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
    use tokio::net::TcpListener;

    const RSA1_PRIVATE: &[u8] = include_bytes!("fixtures/oidc_test_rsa1_private_pkcs8.pem");
    const KEY1_N: &str = "rqT84wRUwFPhissiWbXlfMgOkv18TkBQS-DtW1qaOwAAXbevyHiyVTx9-xvLbTHHQn9o0mLHf0IpBLJzGAbiIgB-k-4Dqk3HBEBUTBLCwq7QXgMEdcnVSVlAlYwSKfx7cPfeq5NGXjRs7qWEl0-Y35LKOFF5SdmGjxeujA3xfi2bQKpGgFsdLQ1B9aGqWOuDyHldt5hHyjHsGf9boUyIRkqSa98ewMIKn9tgSJ4-ajAdvuQpHp5s9TBvzZiIU2ML-S1JNliciiM-b0JizRIuFNWmuHoZ4UoThGUkcFYDqVVOcPeqLai_LGP-MpX0smeqQMjQ0PDqMypxQpx-fTSenQ";

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let issuer = format!("http://{addr}/realm");
    let jwks_url = format!("http://{addr}/realm/protocol/openid-connect/certs");
    let app_router = Router::new().route(
        "/realm/protocol/openid-connect/certs",
        get(|| async move {
            Json(json!({ "keys": [{"kty":"RSA","kid":"k1","use":"sig","alg":"RS256","n": KEY1_N,"e":"AQAB"}] }))
        }),
    );
    tokio::spawn(async move {
        let _ = axum::serve(listener, app_router).await;
    });

    let providers = json!([{
        "issuer": issuer,
        "audience": "byrag-api",
        "jwks_url": jwks_url,
        "tenant_claim": "tenant_id",
        "workspace_claim": "workspace_id"
    }])
    .to_string();

    let svc_keys_str = format!("{{\"acme-corp\":\"{ACME_KEY}\"}}");
    let app = TestApp::start_with_extra_env(
        Options::default(),
        &[
            ("BYRAG_TENANT_PROJECTION_KEY", MASTER_KEY),
            ("BYRAG_TENANT_SERVICE_KEYS", svc_keys_str.as_str()),
            ("BYRAG_TENANT_WORKSPACE_ISOLATION", "separate"),
            ("BYRAG_OIDC_PROVIDERS", &providers),
        ],
    )
    .await;

    let sign_for_ws = |ws: &str| {
        let mut header = Header::new(Algorithm::RS256);
        header.kid = Some("k1".to_string());
        let key = EncodingKey::from_rsa_pem(RSA1_PRIVATE).unwrap();
        encode(
            &header,
            &json!({
                "iss": issuer,
                "aud": "byrag-api",
                "exp": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() + 3600,
                "sub": "oidc-leaver@corp.example",
                "tenant_id": "oidc-leave-corp",
                "workspace_id": ws
            }),
            &key,
        )
        .unwrap()
    };

    // First establish JIT mappings in eng and finance via OIDC.
    for ws in ["eng", "finance"] {
        let tok = sign_for_ws(ws);
        let (status, _) = app
            .send_headers("GET", "/api/me", &hdr_refs(&[bearer(&tok)]), None)
            .await;
        assert_eq!(status, 200);
    }

    let (status, _) = post_master(
        &app,
        "/api/tenant/sync/users",
        json!({
            "external_tenant_id": "oidc-leave-corp",
            "users": [{"external_user_id": "oidc-leaver@corp.example", "is_active": false}]
        }),
    )
    .await;
    assert_eq!(status, 200);

    for ws in ["eng", "finance", "brand_new_oidc_ws"] {
        let tok = sign_for_ws(ws);
        let (status, body) = app
            .send_headers(
                "POST",
                "/api/retrieve",
                &hdr_refs(&[bearer(&tok)]),
                Some(retrieve_body("secret")),
            )
            .await;
        assert_eq!(status, 403, "OIDC workspace {ws} must be 403: {body}");
    }
}
