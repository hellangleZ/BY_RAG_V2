//! Integration tests for enterprise tenant projection & user sync.
//!
//! Every test runs in-process (`tower::ServiceExt::oneshot`) against a real
//! `auth.db` and tenant data root, with scripted mocks for external services and
//! a loopback `127.0.0.1:0` JWKS server for OIDC tests. Only embedded test-only
//! RSA keys (under `tests/fixtures/`) are used.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::routing::get;
use axum::{Json, Router};
use byrag_rag::tenant_projection::derive_internal_tenant_id;
use byrag_rag::Config as ByragConfig;
use common::{Options, TestApp};
use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
use serde_json::{json, Value};
use tokio::net::TcpListener;

const MASTER_KEY: &str = "test-master-projection-key-9f2c";
const TENANT_A_KEY: &str = "test-service-key-tenant-a-71ab";
const TENANT_B_KEY: &str = "test-service-key-tenant-b-42de";

const RSA1_PRIVATE_PKCS8: &[u8] = include_bytes!("fixtures/oidc_test_rsa1_private_pkcs8.pem");
const RSA2_PRIVATE_PKCS8: &[u8] = include_bytes!("fixtures/oidc_test_rsa2_private_pkcs8.pem");
const RSA1_PUBLIC_PEM: &[u8] = include_bytes!("fixtures/oidc_test_rsa1_public.pem");

const KEY1_N: &str = "rqT84wRUwFPhissiWbXlfMgOkv18TkBQS-DtW1qaOwAAXbevyHiyVTx9-xvLbTHHQn9o0mLHf0IpBLJzGAbiIgB-k-4Dqk3HBEBUTBLCwq7QXgMEdcnVSVlAlYwSKfx7cPfeq5NGXjRs7qWEl0-Y35LKOFF5SdmGjxeujA3xfi2bQKpGgFsdLQ1B9aGqWOuDyHldt5hHyjHsGf9boUyIRkqSa98ewMIKn9tgSJ4-ajAdvuQpHp5s9TBvzZiIU2ML-S1JNliciiM-b0JizRIuFNWmuHoZ4UoThGUkcFYDqVVOcPeqLai_LGP-MpX0smeqQMjQ0PDqMypxQpx-fTSenQ";
const KEY2_N: &str = "3RMs8irZag2uyTRLU648J5J9HDWXpAs68ElVGWnO0PhLuF-flVe2KWFnbTuy0j39qpsjWo6O3THilLXKmPMP1n3nbl2fQiYsPXP36DlnEfjGo9afNadILHU2YuE1TkqJrB5mEHG7jBROGTpIz6pQDq5iFYmIYFMiN3ZdwRIw0u0fJwWYJCh5JyK0uDHcNz9-WgUkwCPQaN-ZgmuELQuXWVP9fmRbL4zJ6Nx2073-q7SzG1GEG9bjiu7C9MxdpNlqQM2MVgElcaWM0enTgv-5dJILlg9AyUZIkvzzDeHT4hfWSf68H8E4ZhY3GkIbO2Yzp-oqHWexBLGRCARGjkIf5Q";

fn service_keys_json() -> String {
    json!({
        "tenant-a": TENANT_A_KEY,
        "tenant-b": TENANT_B_KEY,
    })
    .to_string()
}

async fn start_projection_app(options: Options, extra: &[(&str, &str)]) -> TestApp {
    let keys = service_keys_json();
    let mut all = vec![
        ("BYRAG_TENANT_PROJECTION_KEY", MASTER_KEY),
        ("BYRAG_TENANT_SERVICE_KEYS", keys.as_str()),
    ];
    all.extend_from_slice(extra);
    TestApp::start_with_extra_env(options, &all).await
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

fn projection_headers<'a>(
    key: &'a str,
    tenant: &'a str,
    workspace: Option<&'a str>,
    actor: Option<&'a str>,
) -> Vec<(&'a str, &'a str)> {
    let mut headers = vec![("X-Byrag-Tenant-Key", key), ("X-Tenant-Id", tenant)];
    if let Some(ws) = workspace {
        headers.push(("X-Workspace-Id", ws));
    }
    if let Some(user) = actor {
        headers.push(("X-Actor-User-Id", user));
    }
    headers
}

// ---------------------------------------------------------------------------
// 1. Master key & per-tenant key header authentication on protected routes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn master_key_projects_tenant_and_actor_into_principal() {
    let app = start_projection_app(Options::default(), &[]).await;

    let (status, me) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(
                MASTER_KEY,
                "corp-alpha",
                Some("eng"),
                Some("alice.chen@corp-alpha.com"),
            ),
            None,
        )
        .await;
    assert_eq!(status, 200, "{me}");
    let internal_tenant = me["tenant_id"].as_str().expect("tenant_id").to_string();
    assert_ne!(internal_tenant, "corp-alpha");
    assert_eq!(me["username"].as_str().unwrap().len(), 52); // "ext_" + 48 hex
    assert!(me["username"].as_str().unwrap().starts_with("ext_"));
    assert_eq!(me["is_active"], true);

    // Without X-Actor-User-Id, a service principal `svc_...` is used for that tenant.
    let (status, svc_me) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp-alpha", Some("eng"), None),
            None,
        )
        .await;
    assert_eq!(status, 200, "{svc_me}");
    assert_eq!(svc_me["tenant_id"], internal_tenant);
    assert!(svc_me["username"].as_str().unwrap().starts_with("svc_"));

    // `/api/tenant/users` and `/api/corpus/stats` are also scoped to the projected tenant.
    let (status, tenant_users) = app
        .send_headers(
            "GET",
            "/api/tenant/users",
            &projection_headers(
                MASTER_KEY,
                "corp-alpha",
                Some("eng"),
                Some("alice.chen@corp-alpha.com"),
            ),
            None,
        )
        .await;
    assert_eq!(status, 200, "{tenant_users}");
    assert_eq!(tenant_users["tenant_id"], internal_tenant);

    let (status, stats) = app
        .send_headers(
            "GET",
            "/api/corpus/stats",
            &projection_headers(MASTER_KEY, "corp-alpha", Some("eng"), None),
            None,
        )
        .await;
    assert_eq!(status, 200, "{stats}");
    assert_eq!(stats["tenant_id"], internal_tenant);
    assert_eq!(stats["total_chunks"], 0);
}

#[tokio::test]
async fn per_tenant_key_scope_wrong_key_and_bare_tenant_header_fail_closed() {
    let app = start_projection_app(
        Options {
            allow_anonymous: true,
            ..Options::default()
        },
        &[],
    )
    .await;

    // Per-tenant key for tenant-a works on tenant-a.
    let (status, me) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(TENANT_A_KEY, "tenant-a", None, None),
            None,
        )
        .await;
    assert_eq!(status, 200, "{me}");
    assert_eq!(me["tenant_id"], "tenant-a");

    // Per-tenant key for tenant-a CANNOT project tenant-b -> 403.
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(TENANT_A_KEY, "tenant-b", None, None),
            None,
        )
        .await;
    assert_eq!(status, 403);

    // Wrong key -> 401 (even when BYRAG_ALLOW_ANON=1).
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers("wrong-key", "tenant-a", None, None),
            None,
        )
        .await;
    assert_eq!(status, 401);

    // Bare X-Tenant-Id without key or JWT -> 401 (never anonymous access to another tenant).
    let (status, _) = app
        .send_headers("GET", "/api/me", &[("X-Tenant-Id", "tenant-a")], None)
        .await;
    assert_eq!(status, 401);

    // Bare X-Tenant-Id on /api/retrieve and /api/tenant/users -> 401 too.
    for path in [
        "/api/retrieve",
        "/api/tenant/users",
        "/api/jobs",
        "/graph/stats",
    ] {
        let method = if path == "/api/retrieve" {
            "POST"
        } else {
            "GET"
        };
        let body = if method == "POST" {
            Some(json!({"question": "q"}))
        } else {
            None
        };
        let (status, _) = app
            .send_headers(method, path, &[("X-Tenant-Id", "tenant-a")], body)
            .await;
        assert_eq!(status, 401, "{method} {path}");
    }

    // Authorization header present but garbage must fail (401), never fall back to anonymous or key.
    let mixed = vec![
        ("Authorization".to_string(), "Bearer not-a-jwt".to_string()),
        ("X-Byrag-Tenant-Key".to_string(), TENANT_A_KEY.to_string()),
        ("X-Tenant-Id".to_string(), "tenant-a".to_string()),
    ];
    let (status, _) = app
        .send_headers("GET", "/api/me", &hdr_refs(&mixed), None)
        .await;
    assert_eq!(status, 401);

    // Clean anonymous access with NO credential headers still works when BYRAG_ALLOW_ANON=1.
    let (status, me) = app.send_headers("GET", "/api/me", &[], None).await;
    assert_eq!(status, 200);
    assert_eq!(me["username"], "anonymous");

    // Missing X-Tenant-Id with a valid service key on a non-sync route -> 401.
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &[("X-Byrag-Tenant-Key", TENANT_A_KEY)],
            None,
        )
        .await;
    assert_eq!(status, 401);
}

// ---------------------------------------------------------------------------
// 2. Real storage isolation across tenants (corpus, jobs, Qdrant tenant_id)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn cross_tenant_storage_corpus_and_jobs_are_strictly_isolated() {
    let app = start_projection_app(Options::default(), &[]).await;

    // Seed distinct corpus content into corp-alpha (ws=eng) and corp-beta (ws=eng).
    let alpha_headers = projection_headers(
        MASTER_KEY,
        "corp-alpha",
        Some("eng"),
        Some("alice@alpha.com"),
    );
    let beta_headers =
        projection_headers(MASTER_KEY, "corp-beta", Some("eng"), Some("bob@beta.com"));

    let (status, alpha_build) = app
        .send_headers(
            "POST",
            "/api/build",
            &alpha_headers,
            Some(json!({
                "documents": [{"name": "alpha.md", "text": "Alpha secret CEDAR quorum is seven nodes on port 19443."}],
                "chunk_sizes": "500",
                "generate_questions": false,
                "use_bm25": true
            })),
        )
        .await;
    assert_eq!(status, 200, "alpha build failed: {alpha_build}");

    let (status, beta_build) = app
        .send_headers(
            "POST",
            "/api/build",
            &beta_headers,
            Some(json!({
                "documents": [{"name": "beta.md", "text": "Beta confidential ORBIT retention window is forty five days."}],
                "chunk_sizes": "500",
                "generate_questions": false,
                "use_bm25": true
            })),
        )
        .await;
    assert_eq!(status, 200, "beta build failed: {beta_build}");

    let (_, alpha_stats) = app
        .send_headers("GET", "/api/corpus/stats", &alpha_headers, None)
        .await;
    let (_, beta_stats) = app
        .send_headers("GET", "/api/corpus/stats", &beta_headers, None)
        .await;
    assert_ne!(alpha_stats["tenant_id"], beta_stats["tenant_id"]);
    assert!(alpha_stats["total_chunks"].as_u64().unwrap() >= 1);
    assert!(beta_stats["total_chunks"].as_u64().unwrap() >= 1);

    // Marker text lookup through real SQLite corpus FTS/chunks is tenant-scoped.
    let alpha_internal = alpha_stats["tenant_id"].as_str().unwrap();
    let beta_internal = beta_stats["tenant_id"].as_str().unwrap();
    assert_ne!(alpha_internal, beta_internal);
    assert!(alpha_internal
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'));
    assert!(byrag_rag::util::validate_tenant_id(alpha_internal).is_ok());

    let alpha_corpus = app
        .state
        .corpus
        .get(alpha_internal, false)
        .unwrap()
        .unwrap();
    let beta_corpus = app.state.corpus.get(beta_internal, false).unwrap().unwrap();
    let alpha_texts = alpha_corpus.lexical_search("CEDAR", 10).unwrap();
    let alpha_leak = alpha_corpus.lexical_search("ORBIT", 10).unwrap();
    let beta_texts = beta_corpus.lexical_search("ORBIT", 10).unwrap();
    let beta_leak = beta_corpus.lexical_search("CEDAR", 10).unwrap();
    assert!(
        !alpha_texts.is_empty(),
        "alpha must find its own CEDAR chunk via FTS"
    );
    assert!(
        alpha_leak.is_empty(),
        "alpha must NOT find beta's ORBIT chunk"
    );
    assert!(
        !beta_texts.is_empty(),
        "beta must find its own ORBIT chunk via FTS"
    );
    assert!(
        beta_leak.is_empty(),
        "beta must NOT find alpha's CEDAR chunk"
    );

    // `/api/retrieve` with BM25 against real per-tenant corpora returns tenant-scoped markers.
    // (Mock embeddings return 4-dim vectors so we query via lexical-only BM25 channel when available,
    // or verify /api/retrieve responds 200 and never leaks cross-tenant documents.)
    let (status, alpha_retrieve) = app
        .send_headers(
            "POST",
            "/api/retrieve",
            &alpha_headers,
            Some(json!({"question": "ORBIT retention window", "use_bm25": true, "use_graph": false, "use_rerank": false, "auto_route": false, "top_k": 10})),
        )
        .await;
    assert_eq!(
        status, 200,
        "retrieve on built corpus must succeed: {alpha_retrieve}"
    );
    if let Some(docs) = alpha_retrieve["source_documents"].as_array() {
        assert!(
            !docs
                .iter()
                .any(|d| d["text"].as_str().unwrap_or("").contains("ORBIT retention")),
            "alpha must never retrieve beta's ORBIT marker: {alpha_retrieve}"
        );
    }

    // Jobs list is scoped to the projected internal tenant.
    let (_, alpha_jobs) = app
        .send_headers("GET", "/api/jobs", &alpha_headers, None)
        .await;
    let (_, beta_jobs) = app
        .send_headers("GET", "/api/jobs", &beta_headers, None)
        .await;
    assert_eq!(alpha_jobs["jobs"].as_array().map(Vec::len), Some(0));
    assert_eq!(beta_jobs["jobs"].as_array().map(Vec::len), Some(0));
}

// ---------------------------------------------------------------------------
// 3. Same external username in two tenants + delimiter & unicode mapping
// ---------------------------------------------------------------------------

#[tokio::test]
async fn identical_external_usernames_in_two_tenants_map_to_distinct_users() {
    let app = start_projection_app(Options::default(), &[]).await;

    let users_payload = |t: &str| {
        json!({
            "external_tenant_id": t,
            "users": [
                { "external_user_id": "alice.chen@corp.com" },
                { "external_user_id": "alice" },
                { "external_user_id": "user.123" }
            ]
        })
    };
    let headers_a = [("X-Byrag-Tenant-Key", MASTER_KEY)];
    let (status, res_a) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &headers_a,
            Some(users_payload("tenant-a")),
        )
        .await;
    assert_eq!(status, 200, "{res_a}");
    assert_eq!(res_a["created"], 3);

    let (status, res_b) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &headers_a,
            Some(users_payload("tenant-b")),
        )
        .await;
    assert_eq!(status, 200, "{res_b}");
    assert_eq!(res_b["created"], 3);
    assert_ne!(res_a["internal_tenant_id"], res_b["internal_tenant_id"]);

    for user in ["alice.chen@corp.com", "alice", "user.123"] {
        let (_, me_a) = app
            .send_headers(
                "GET",
                "/api/me",
                &projection_headers(TENANT_A_KEY, "tenant-a", None, Some(user)),
                None,
            )
            .await;
        let (_, me_b) = app
            .send_headers(
                "GET",
                "/api/me",
                &projection_headers(TENANT_B_KEY, "tenant-b", None, Some(user)),
                None,
            )
            .await;
        assert_eq!(me_a["tenant_id"], "tenant-a");
        assert_eq!(me_b["tenant_id"], "tenant-b");
        assert_ne!(me_a["username"], me_b["username"]);
    }
}

#[test]
fn delimiter_and_long_unicode_ids_derive_valid_unique_tenant_ids() {
    let ws_mode = byrag_rag::config::WorkspaceIsolation::Separate;
    let left = derive_internal_tenant_id("a_b", Some("c"), ws_mode);
    let right = derive_internal_tenant_id("a", Some("b_c"), ws_mode);
    assert_ne!(left, right);
    assert!(byrag_rag::util::validate_tenant_id(&left).is_ok());
    assert!(byrag_rag::util::validate_tenant_id(&right).is_ok());

    for raw in [
        "企业甲",
        &"超長外部租戶識別碼".repeat(30),
        "tenant/with spaces.and:@symbols",
    ] {
        let derived = derive_internal_tenant_id(raw, Some("研发/一部"), ws_mode);
        assert!(
            byrag_rag::util::validate_tenant_id(&derived).is_ok(),
            "{derived}"
        );
        assert!(derived.len() <= 64);
        assert_eq!(
            derived,
            derive_internal_tenant_id(raw, Some("研发/一部"), ws_mode)
        );
    }
}

#[tokio::test]
async fn unicode_and_over_64_char_tenant_ids_work_end_to_end() {
    use axum::http::HeaderValue;
    use tower::ServiceExt;

    let app = start_projection_app(Options::default(), &[]).await;
    let long_tenant = format!("enterprise-{}", "x".repeat(120));
    for tenant in ["企业甲", long_tenant.as_str()] {
        let request = axum::http::Request::builder()
            .method("GET")
            .uri("/api/me")
            .header("X-Byrag-Tenant-Key", MASTER_KEY)
            .header(
                "X-Tenant-Id",
                HeaderValue::from_bytes(tenant.as_bytes()).unwrap(),
            )
            .header(
                "X-Workspace-Id",
                HeaderValue::from_bytes("研发/一部".as_bytes()).unwrap(),
            )
            .header("X-Actor-User-Id", "zhang.san@corp.com")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = app.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = http_body_util::BodyExt::collect(response.into_body())
            .await
            .unwrap()
            .to_bytes();
        let me: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(status, 200, "{me}");
        let internal = me["tenant_id"].as_str().unwrap();
        assert!(byrag_rag::util::validate_tenant_id(internal).is_ok());
    }

    // Also via OIDC JWT claim `tenant_id: "企业甲"` (Unicode JSON claim).
    let jwks = JwksServer::start().await;
    let oidc_app = start_oidc_app(&jwks, &[]).await;
    let token = sign_rs256(
        RSA1_PRIVATE_PKCS8,
        "test-key-1",
        json!({
            "iss": jwks.issuer, "aud": "byrag-api", "exp": future_exp(),
            "sub": "zhang.san@corp.com", "tenant_id": "企业甲", "workspace_id": "研发/一部"
        }),
    );
    let auth = bearer(&token);
    let (status, me) = oidc_app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth.0.as_str(), auth.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 200, "{me}");
    assert!(byrag_rag::util::validate_tenant_id(me["tenant_id"].as_str().unwrap()).is_ok());
}

// ---------------------------------------------------------------------------
// 4. Workspace isolation modes (`separate` vs `shared`)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn workspace_separate_isolates_workspaces_while_shared_unifies_them() {
    let separate_app = start_projection_app(Options::default(), &[]).await;
    let (_, w1_me) = separate_app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp", Some("w1"), Some("u1")),
            None,
        )
        .await;
    let (_, w2_me) = separate_app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp", Some("w2"), Some("u1")),
            None,
        )
        .await;
    assert_ne!(
        w1_me["tenant_id"], w2_me["tenant_id"],
        "separate mode must isolate workspaces"
    );

    let shared_app = start_projection_app(
        Options::default(),
        &[("BYRAG_TENANT_WORKSPACE_ISOLATION", "shared")],
    )
    .await;
    let (_, s1_me) = shared_app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp", Some("w1"), Some("u1")),
            None,
        )
        .await;
    let (_, s2_me) = shared_app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp", Some("w2"), Some("u1")),
            None,
        )
        .await;
    assert_eq!(s1_me["tenant_id"], "corp");
    assert_eq!(s1_me["tenant_id"], s2_me["tenant_id"]);
    assert_eq!(s1_me["username"], s2_me["username"]);
}

// ---------------------------------------------------------------------------
// 5. Bulk user sync: create/update/deactivate/reactivate, RBAC & batch bounds
// ---------------------------------------------------------------------------

#[tokio::test]
async fn bulk_user_sync_deactivates_and_reactivates_immediately() {
    let app = start_projection_app(
        Options {
            allow_anonymous: true,
            ..Options::default()
        },
        &[],
    )
    .await;

    let master_headers = [("X-Byrag-Tenant-Key", MASTER_KEY)];
    // Sync 3 users: email with dots, dotted ID, and a very long external id.
    let long_id = format!("user-{}", "7".repeat(150));
    let payload = json!({
        "external_tenant_id": "tenant-a",
        "workspace_id": "eng",
        "users": [
            { "external_user_id": "zhang.san@corp.com", "role": "member", "name": "张三" },
            { "external_user_id": "user.123", "is_active": true },
            { "external_user_id": long_id, "is_active": true }
        ]
    });
    let (status, first) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(payload.clone()),
        )
        .await;
    assert_eq!(status, 200, "{first}");
    assert_eq!(first["created"], 3);
    assert_eq!(first["updated"], 0);

    // Idempotent re-run updates instead of duplicating.
    let (status, second) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(payload),
        )
        .await;
    assert_eq!(status, 200, "{second}");
    assert_eq!(second["created"], 0);
    assert_eq!(second["updated"], 3);

    // Other synced user works via X-Actor-User-Id projection.
    let active_headers =
        projection_headers(TENANT_A_KEY, "tenant-a", Some("eng"), Some("user.123"));
    let (status, me_active) = app
        .send_headers("GET", "/api/me", &active_headers, None)
        .await;
    assert_eq!(status, 200, "{me_active}");

    // Deactivate zhang.san@corp.com.
    let deact = json!({
        "external_tenant_id": "tenant-a",
        "workspace_id": "eng",
        "users": [ { "external_user_id": "zhang.san@corp.com", "is_active": false } ]
    });
    let (status, deact_res) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(deact),
        )
        .await;
    assert_eq!(status, 200, "{deact_res}");
    assert_eq!(deact_res["deactivated"], 1);

    // Deactivated user is blocked (403) via service-key actor header even though tenant key is valid.
    let deactivated_headers = projection_headers(
        TENANT_A_KEY,
        "tenant-a",
        Some("eng"),
        Some("zhang.san@corp.com"),
    );
    let (status, body) = app
        .send_headers("GET", "/api/me", &deactivated_headers, None)
        .await;
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["detail"], "Inactive user");

    // Another user in the same workspace is still 200.
    let (status, _) = app
        .send_headers("GET", "/api/me", &active_headers, None)
        .await;
    assert_eq!(status, 200);

    // List users reflects is_active and never leaks password hashes.
    let (status, listed) = app
        .send_headers(
            "GET",
            "/api/tenant/sync/users?external_tenant_id=tenant-a&workspace_id=eng",
            &master_headers,
            None,
        )
        .await;
    assert_eq!(status, 200, "{listed}");
    let users = listed["users"].as_array().unwrap();
    assert_eq!(users.len(), 3);
    assert!(!listed.to_string().contains("hashed_password"));
    assert!(!listed.to_string().contains("$2"));

    // Per-tenant key for tenant-a defaults external_tenant_id to tenant-a.
    let per_tenant_headers = [("X-Byrag-Tenant-Key", TENANT_A_KEY)];
    let (status, via_per_tenant) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &per_tenant_headers,
            Some(json!({ "users": [ { "external_user_id": "local-user" } ] })),
        )
        .await;
    assert_eq!(status, 200, "{via_per_tenant}");
    assert_eq!(via_per_tenant["internal_tenant_id"], "tenant-a");

    // Per-tenant key for tenant-a CANNOT sync into tenant-b -> 403.
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &per_tenant_headers,
            Some(json!({
                "external_tenant_id": "tenant-b",
                "users": [ { "external_user_id": "intruder" } ]
            })),
        )
        .await;
    assert_eq!(status, 403);

    // Per-tenant key listing tenants sees only its own bound tenant.
    let (status, listed_tenants) = app
        .send_headers("GET", "/api/tenant/sync/tenants", &per_tenant_headers, None)
        .await;
    assert_eq!(status, 200, "{listed_tenants}");
    for item in listed_tenants["tenants"].as_array().unwrap() {
        assert_eq!(item["external_tenant_id"], "tenant-a");
    }

    // Unauthenticated calls to sync endpoints -> 401 even with BYRAG_ALLOW_ANON=1.
    for (method, path) in [
        ("POST", "/api/tenant/sync/tenants"),
        ("POST", "/api/tenant/sync/users"),
        ("GET", "/api/tenant/sync/users?external_tenant_id=tenant-a"),
        ("GET", "/api/tenant/sync/tenants"),
    ] {
        let body = if method == "POST" {
            Some(json!({"external_tenant_id":"tenant-a","users":[{"external_user_id":"x"}]}))
        } else {
            None
        };
        let (status, _) = app.send_headers(method, path, &[], body).await;
        assert_eq!(status, 401, "anonymous {method} {path} must be 401");
    }

    // Wrong master key on sync endpoint -> 401.
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/tenant/sync/tenants",
            &[("X-Byrag-Tenant-Key", "wrong")],
            None,
        )
        .await;
    assert_eq!(status, 401);

    // Batch > 500 items -> 422.
    let big_batch: Vec<Value> = (0..501)
        .map(|i| json!({ "external_user_id": format!("bulk-{i}") }))
        .collect();
    let (status, body) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(json!({ "external_tenant_id": "tenant-a", "users": big_batch })),
        )
        .await;
    assert_eq!(status, 422, "{body}");

    // Invalid entries: NUL character, empty string -> 4xx.
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(json!({ "external_tenant_id": "tenant-a", "users": [ {"external_user_id": "bad\u{0}id"} ] })),
        )
        .await;
    assert_eq!(status, 422);
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(
                json!({ "external_tenant_id": "tenant-a", "users": [ {"external_user_id": ""} ] }),
            ),
        )
        .await;
    assert_eq!(status, 422);

    // Reactivate zhang.san@corp.com -> access restored.
    let react = json!({
        "external_tenant_id": "tenant-a",
        "workspace_id": "eng",
        "users": [ { "external_user_id": "zhang.san@corp.com", "is_active": true } ]
    });
    let (status, react_res) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(react),
        )
        .await;
    assert_eq!(status, 200, "{react_res}");
    assert_eq!(react_res["activated"], 1);
    let (status, _) = app
        .send_headers("GET", "/api/me", &deactivated_headers, None)
        .await;
    assert_eq!(status, 200);
}

#[tokio::test]
async fn jwt_caller_can_manage_only_own_tenant_and_native_auth_still_works() {
    let app = start_projection_app(Options::default(), &[]).await;
    let (native_user, native_token) = app.register("nativeowner").await;
    let native_tenant = native_user["tenant_id"].as_str().unwrap().to_string();

    // Native JWT principal can list its own projections and sync users into a projected tenant
    // only if that projection maps to the principal's internal tenant.
    let (status, listed) = app
        .send_headers(
            "GET",
            "/api/tenant/sync/tenants",
            &[("Authorization", &format!("Bearer {native_token}"))],
            None,
        )
        .await;
    assert_eq!(status, 200, "{listed}");
    assert_eq!(listed["tenants"], json!([]));

    // Native JWT principal cannot sync into another external tenant (e.g. corp-foreign).
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &[("Authorization", &format!("Bearer {native_token}"))],
            Some(json!({
                "external_tenant_id": "corp-foreign",
                "users": [{ "external_user_id": "mallory" }]
            })),
        )
        .await;
    assert_eq!(status, 403);

    // Native JWT `/api/me` unchanged.
    let (status, me) = app.get("/api/me", Some(&native_token)).await;
    assert_eq!(status, 200);
    assert_eq!(me["tenant_id"], native_tenant);
}

// ---------------------------------------------------------------------------
// 6. External OIDC JWKS verification (mock in-process JWKS server)
// ---------------------------------------------------------------------------

struct JwksServer {
    issuer: String,
    jwks_url: String,
    state: Arc<JwksServerState>,
}

struct JwksServerState {
    keys: Mutex<Vec<Value>>,
    fetch_count: AtomicUsize,
}

impl JwksServer {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind jwks listener");
        let addr = listener.local_addr().expect("local addr");
        let issuer = format!("http://{addr}/realm");
        let jwks_url = format!("http://{addr}/realm/protocol/openid-connect/certs");
        let state = Arc::new(JwksServerState {
            keys: Mutex::new(vec![rsa1_jwk()]),
            fetch_count: AtomicUsize::new(0),
        });
        let route_state = state.clone();
        let app = Router::new().route(
            "/realm/protocol/openid-connect/certs",
            get(move || {
                let route_state = route_state.clone();
                async move {
                    route_state.fetch_count.fetch_add(1, Ordering::SeqCst);
                    let keys = route_state.keys.lock().unwrap().clone();
                    Json(json!({ "keys": keys }))
                }
            }),
        );
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            issuer,
            jwks_url,
            state,
        }
    }

    fn add_key2(&self) {
        self.state.keys.lock().unwrap().push(rsa2_jwk());
    }

    fn fetch_count(&self) -> usize {
        self.state.fetch_count.load(Ordering::SeqCst)
    }
}

fn rsa1_jwk() -> Value {
    json!({ "kty": "RSA", "kid": "test-key-1", "use": "sig", "alg": "RS256", "n": KEY1_N, "e": "AQAB" })
}

fn rsa2_jwk() -> Value {
    json!({ "kty": "RSA", "kid": "test-key-2", "use": "sig", "alg": "RS256", "n": KEY2_N, "e": "AQAB" })
}

fn sign_rs256(pem: &[u8], kid: &str, claims: Value) -> String {
    let mut header = Header::new(Algorithm::RS256);
    header.kid = Some(kid.to_string());
    let key = EncodingKey::from_rsa_pem(pem).expect("RSA encoding key");
    encode(&header, &claims, &key).expect("sign RS256")
}

fn future_exp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 3600
}

async fn start_oidc_app(jwks: &JwksServer, extra: &[(&str, &str)]) -> TestApp {
    let providers = json!([{
        "issuer": jwks.issuer,
        "audience": "byrag-api",
        "jwks_url": jwks.jwks_url,
        "tenant_claim": "tenant_id",
        "workspace_claim": "workspace_id",
        "jwks_cache_ttl_secs": 300
    }])
    .to_string();
    let keys = service_keys_json();
    let mut pairs = vec![
        ("BYRAG_OIDC_PROVIDERS", providers.as_str()),
        ("BYRAG_TENANT_PROJECTION_KEY", MASTER_KEY),
        ("BYRAG_TENANT_SERVICE_KEYS", keys.as_str()),
    ];
    pairs.extend_from_slice(extra);
    TestApp::start_with_extra_env(Options::default(), &pairs).await
}

#[tokio::test]
async fn oidc_rs256_validates_claims_and_matches_service_key_identity() {
    let jwks = JwksServer::start().await;
    let app = start_oidc_app(&jwks, &[]).await;

    let token = sign_rs256(
        RSA1_PRIVATE_PKCS8,
        "test-key-1",
        json!({
            "iss": jwks.issuer,
            "aud": "byrag-api",
            "exp": future_exp(),
            "sub": "alice.chen@corp-alpha.com",
            "tenant_id": "corp-alpha",
            "workspace_id": "eng"
        }),
    );
    let auth = bearer(&token);
    let (status, me) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth.0.as_str(), auth.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 200, "{me}");
    assert_eq!(
        me["tenant_id"],
        derive_internal_tenant_id(
            "corp-alpha",
            Some("eng"),
            byrag_rag::config::WorkspaceIsolation::Separate
        )
    );
    let oidc_username = me["username"].as_str().unwrap().to_string();
    assert!(oidc_username.starts_with("ext_"));

    // Same `(external tenant, sub)` via `X-Byrag-Tenant-Key` service-key headers lands on the
    // exact same internal tenant and local username!
    let (status, svc_me) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(
                MASTER_KEY,
                "corp-alpha",
                Some("eng"),
                Some("alice.chen@corp-alpha.com"),
            ),
            None,
        )
        .await;
    assert_eq!(status, 200, "{svc_me}");
    assert_eq!(svc_me["tenant_id"], me["tenant_id"]);
    assert_eq!(svc_me["username"], oidc_username);

    // Fallback claims: `tid` when `tenant_id` is absent (default claim `tenant_id`).
    let providers_tid = json!([{
        "issuer": jwks.issuer,
        "audience": ["byrag-api"],
        "jwks_url": jwks.jwks_url,
        "tenant_claim": "tenant_id"
    }])
    .to_string();
    let tid_app = TestApp::start_with_extra_env(
        Options::default(),
        &[("BYRAG_OIDC_PROVIDERS", providers_tid.as_str())],
    )
    .await;
    let tid_token = sign_rs256(
        RSA1_PRIVATE_PKCS8,
        "test-key-1",
        json!({
            "iss": jwks.issuer,
            "aud": ["byrag-api"],
            "exp": future_exp(),
            "sub": "user.42",
            "tid": "corp-from-tid"
        }),
    );
    let auth_tid = bearer(&tid_token);
    let (status, tid_me) = tid_app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth_tid.0.as_str(), auth_tid.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 200, "{tid_me}");
    assert_eq!(tid_me["tenant_id"], "corp-from-tid");

    // Negative cases — all MUST return 401:
    let now_exp = future_exp();
    let bad_cases = vec![
        // Expired token
        sign_rs256(
            RSA1_PRIVATE_PKCS8,
            "test-key-1",
            json!({
                "iss": jwks.issuer, "aud": "byrag-api", "exp": now_exp - 7200, "sub": "u1", "tenant_id": "t-exp"
            }),
        ),
        // Wrong audience
        sign_rs256(
            RSA1_PRIVATE_PKCS8,
            "test-key-1",
            json!({
                "iss": jwks.issuer, "aud": "someone-else", "exp": now_exp, "sub": "u1", "tenant_id": "t-aud"
            }),
        ),
        // Unknown issuer
        sign_rs256(
            RSA1_PRIVATE_PKCS8,
            "test-key-1",
            json!({
                "iss": "https://evil.example.com/realm", "aud": "byrag-api", "exp": now_exp, "sub": "u1", "tenant_id": "t-iss"
            }),
        ),
        // Signed with the wrong key (key2 while claiming kid test-key-1)
        sign_rs256(
            RSA2_PRIVATE_PKCS8,
            "test-key-1",
            json!({
                "iss": jwks.issuer, "aud": "byrag-api", "exp": now_exp, "sub": "u1", "tenant_id": "t-sig"
            }),
        ),
    ];
    for bad_token in bad_cases {
        let auth = bearer(&bad_token);
        let (status, body) = app
            .send_headers(
                "GET",
                "/api/me",
                &[(auth.0.as_str(), auth.1.as_str())],
                None,
            )
            .await;
        assert_eq!(status, 401, "expected 401, got {status}: {body}");
    }

    // Tampered payload signature: flip last character of signature segment.
    let mut tampered = token.clone();
    let last = tampered.pop().unwrap();
    tampered.push(if last == 'A' { 'B' } else { 'A' });
    let auth_t = bearer(&tampered);
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth_t.0.as_str(), auth_t.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 401);
}

#[tokio::test]
async fn oidc_kid_rotation_refreshes_jwks_and_unexpired_token_is_blocked_when_user_deactivated() {
    let jwks = JwksServer::start().await;
    let app = start_oidc_app(&jwks, &[]).await;

    // 1. Sign with key1 -> fetches JWKS once (key1 cached).
    let token1 = sign_rs256(
        RSA1_PRIVATE_PKCS8,
        "test-key-1",
        json!({
            "iss": jwks.issuer, "aud": "byrag-api", "exp": future_exp(),
            "sub": "zhang.san@corp-alpha.com", "tenant_id": "corp-alpha", "workspace_id": "eng"
        }),
    );
    let auth1 = bearer(&token1);
    let headers1 = [(auth1.0.as_str(), auth1.1.as_str())];
    assert_eq!(
        app.send_headers("GET", "/api/me", &headers1, None).await.0,
        200
    );
    assert_eq!(
        jwks.fetch_count(),
        1,
        "JWKS should be fetched once and cached"
    );

    // 2. Rotate in key2 on the JWKS server -> unknown kid forces one refresh -> succeeds.
    jwks.add_key2();
    let token2 = sign_rs256(
        RSA2_PRIVATE_PKCS8,
        "test-key-2",
        json!({
            "iss": jwks.issuer, "aud": "byrag-api", "exp": future_exp(),
            "sub": "li.si@corp-alpha.com", "tenant_id": "corp-alpha", "workspace_id": "eng"
        }),
    );
    let auth2 = bearer(&token2);
    let headers2 = [(auth2.0.as_str(), auth2.1.as_str())];
    assert_eq!(
        app.send_headers("GET", "/api/me", &headers2, None).await.0,
        200
    );
    assert_eq!(
        jwks.fetch_count(),
        2,
        "unknown kid must trigger exactly one JWKS refetch"
    );

    // Another call with token2 uses cache (no third fetch).
    assert_eq!(
        app.send_headers("GET", "/api/me", &headers2, None).await.0,
        200
    );
    assert_eq!(jwks.fetch_count(), 2);

    // 3. Deactivate zhang.san@corp-alpha.com via /api/tenant/sync/users while token1 is STILL UNEXPIRED.
    let master_headers = [("X-Byrag-Tenant-Key", MASTER_KEY)];
    let (status, deact) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(json!({
                "external_tenant_id": "corp-alpha",
                "workspace_id": "eng",
                "users": [{ "external_user_id": "zhang.san@corp-alpha.com", "is_active": false }]
            })),
        )
        .await;
    assert_eq!(status, 200, "{deact}");

    // Unexpired, validly signed OIDC JWT is now rejected with 403!
    let (status, body) = app.send_headers("GET", "/api/me", &headers1, None).await;
    assert_eq!(
        status, 403,
        "deactivated user's unexpired OIDC token must get 403: {body}"
    );
    assert_eq!(body["detail"], "Inactive user");

    // Other user (li.si) still works with unexpired token2.
    assert_eq!(
        app.send_headers("GET", "/api/me", &headers2, None).await.0,
        200
    );
}

#[tokio::test]
async fn oidc_rejects_hs256_algorithm_confusion_with_rsa_public_key() {
    let jwks = JwksServer::start().await;
    // Also place a malicious symmetric `oct` JWK into the served JWKS to prove it is never used.
    {
        let mut keys = jwks.state.keys.lock().unwrap();
        use base64_helper::encode_url_safe;
        keys.push(json!({
            "kty": "oct",
            "kid": "hmac-confusion",
            "alg": "HS256",
            "k": encode_url_safe(RSA1_PUBLIC_PEM)
        }));
    }

    let app = start_oidc_app(&jwks, &[]).await;

    // Forged HS256 token signed with the RSA *public* key material (classical RS256->HS256 confusion).
    let mut header = Header::new(Algorithm::HS256);
    header.kid = Some("test-key-1".to_string());
    let forged = encode(
        &header,
        &json!({
            "iss": jwks.issuer,
            "aud": "byrag-api",
            "exp": future_exp(),
            "sub": "attacker",
            "tenant_id": "corp-alpha"
        }),
        &EncodingKey::from_secret(RSA1_PUBLIC_PEM),
    )
    .unwrap();

    let auth = bearer(&forged);
    let (status, body) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth.0.as_str(), auth.1.as_str())],
            None,
        )
        .await;
    assert_eq!(
        status, 401,
        "HS256 confusion attack MUST return 401, got {status}: {body}"
    );

    // Also with `kid: hmac-confusion` referencing the malicious `oct` JWK in JWKS:
    let mut header2 = Header::new(Algorithm::HS256);
    header2.kid = Some("hmac-confusion".to_string());
    let forged_oct = encode(
        &header2,
        &json!({
            "iss": jwks.issuer, "aud": "byrag-api", "exp": future_exp(),
            "sub": "attacker2", "tenant_id": "corp-alpha"
        }),
        &EncodingKey::from_secret(RSA1_PUBLIC_PEM),
    )
    .unwrap();
    let auth2 = bearer(&forged_oct);
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth2.0.as_str(), auth2.1.as_str())],
            None,
        )
        .await;
    assert_eq!(
        status, 401,
        "HS256 with oct JWK in JWKS must also be rejected"
    );

    // And ensure the JWKS server was never even fetched for HS256 tokens (rejected pre-network).
    assert_eq!(jwks.fetch_count(), 0);
}

mod base64_helper {
    pub fn encode_url_safe(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
            let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
            let triple = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
            out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
            }
            if chunk.len() > 2 {
                out.push(TABLE[(triple & 0x3f) as usize] as char);
            }
        }
        out
    }
}

#[tokio::test]
async fn single_provider_oidc_env_and_tenant_deactivation_work() {
    let jwks = JwksServer::start().await;
    // Use BYRAG_OIDC_ISSUER / BYRAG_OIDC_JWKS_URL / BYRAG_OIDC_AUDIENCE env style.
    let app = TestApp::start_with_extra_env(
        Options {
            allow_anonymous: true,
            ..Options::default()
        },
        &[
            ("BYRAG_TENANT_PROJECTION_KEY", MASTER_KEY),
            ("BYRAG_OIDC_ISSUER", jwks.issuer.as_str()),
            ("BYRAG_OIDC_JWKS_URL", jwks.jwks_url.as_str()),
            ("BYRAG_OIDC_AUDIENCE", "byrag-api"),
        ],
    )
    .await;

    let token = sign_rs256(
        RSA1_PRIVATE_PKCS8,
        "test-key-1",
        json!({
            "iss": jwks.issuer, "aud": "byrag-api", "exp": future_exp(),
            "sub": "admin@corp-x.com", "tenant_id": "corp-x"
        }),
    );
    let auth = bearer(&token);
    let (status, me) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth.0.as_str(), auth.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 200, "{me}");
    assert_eq!(me["tenant_id"], "corp-x");

    // Deactivate the entire tenant projection -> 403 for all users of that tenant.
    let master_headers = [("X-Byrag-Tenant-Key", MASTER_KEY)];
    let (status, upsert) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/tenants",
            &master_headers,
            Some(json!({ "external_tenant_id": "corp-x", "is_active": false })),
        )
        .await;
    assert_eq!(status, 200, "{upsert}");
    assert_eq!(upsert["is_active"], false);
    assert_eq!(upsert["created"], false);

    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth.0.as_str(), auth.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 403);

    // Sync key headers for corp-x are also rejected when tenant is deactivated.
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp-x", None, Some("other")),
            None,
        )
        .await;
    assert_eq!(status, 403);

    // Workspace-scoped requests under a deactivated tenant are also blocked (403),
    // and do NOT get implicitly auto-provisioned as active workspaces.
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &projection_headers(MASTER_KEY, "corp-x", Some("eng"), Some("other")),
            None,
        )
        .await;
    assert_eq!(status, 403);

    // Master key CAN reactivate a deactivated tenant via sync API even when X-Tenant-Id
    // header is present and target users are deactivated.
    let (status, react) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/tenants",
            &[
                ("X-Byrag-Tenant-Key", MASTER_KEY),
                ("X-Tenant-Id", "corp-x"),
                ("X-Actor-User-Id", "other"),
            ],
            Some(json!({ "external_tenant_id": "corp-x", "is_active": true })),
        )
        .await;
    assert_eq!(status, 200, "reactivation via sync API failed: {react}");
    assert_eq!(react["is_active"], true);
    let (status, _) = app
        .send_headers(
            "GET",
            "/api/me",
            &[(auth.0.as_str(), auth.1.as_str())],
            None,
        )
        .await;
    assert_eq!(status, 200);
}

#[test]
fn projection_config_debug_never_leaks_secret_values() {
    let config = ByragConfig::from_lookup(|key| match key {
        "BYRAG_TENANT_PROJECTION_KEY" => Some(MASTER_KEY.to_string()),
        "BYRAG_TENANT_SERVICE_KEYS" => Some(service_keys_json()),
        _ => None,
    });
    let rendered = format!("{:?}", config.projection);
    assert!(!rendered.contains(MASTER_KEY));
    assert!(!rendered.contains(TENANT_A_KEY));
    assert!(!rendered.contains(TENANT_B_KEY));
    assert!(rendered.contains("<redacted>"));
}

// ---------------------------------------------------------------------------
// 7. Projected credentials cannot create standalone local password users
//    (`POST /api/tenant/users` -> 403 for ProjectionAuth; native JWT keeps 201)
// ---------------------------------------------------------------------------

fn users_table_rows(app: &TestApp, username: &str) -> Vec<(String, i64)> {
    let conn = rusqlite::Connection::open(&app.state.config.auth.db_path).expect("open auth.db");
    let mut stmt = conn
        .prepare("SELECT tenant_id, is_active FROM users WHERE username = ?1")
        .expect("prepare users query");
    stmt.query_map([username], |row| Ok((row.get(0)?, row.get(1)?)))
        .expect("query users")
        .collect::<Result<Vec<_>, _>>()
        .expect("collect users")
}

fn mapping_count_for_username(app: &TestApp, username: &str) -> i64 {
    let conn = rusqlite::Connection::open(&app.state.config.auth.db_path).expect("open auth.db");
    conn.query_row(
        "SELECT COUNT(*) FROM external_user_mappings WHERE local_username = ?1",
        [username],
        |row| row.get(0),
    )
    .expect("query external_user_mappings")
}

async fn assert_login_fails(app: &TestApp, username: &str, password: &str) {
    let (status, body) = app
        .post(
            "/api/auth/token",
            None,
            json!({ "username": username, "password": password }),
        )
        .await;
    assert_eq!(
        status, 401,
        "standalone password login must fail for {username}: {body}"
    );
}

async fn assert_projected_create_forbidden(
    app: &TestApp,
    headers: &[(&str, &str)],
    attempted_username: &str,
    attempted_password: &str,
) {
    // Plain JSON body with an unused username is rejected before touching `users`.
    let (status, body) = app
        .send_headers(
            "POST",
            "/api/tenant/users",
            headers,
            Some(json!({ "username": attempted_username, "password": attempted_password })),
        )
        .await;
    assert_eq!(
        status, 403,
        "projected POST /api/tenant/users must be 403: {body}"
    );
    assert_eq!(
        body["detail"], "Projected identities must manage users via POST /api/tenant/sync/users",
        "unexpected error detail: {body}"
    );
    assert!(
        users_table_rows(app, attempted_username).is_empty(),
        "no native users row may be created for {attempted_username}"
    );
    assert_login_fails(app, attempted_username, attempted_password).await;

    // Even malformed/non-JSON bodies are rejected with 403 for projected credentials
    // (the ProjectionAuth check runs before body media-type / JSON validation).
    let mut request = axum::http::Request::builder()
        .method("POST")
        .uri("/api/tenant/users")
        .header("Content-Type", "text/plain");
    for (key, value) in headers {
        request = request.header(*key, *value);
    }
    let response = tower::ServiceExt::oneshot(
        app.router.clone(),
        request.body(axum::body::Body::from("not-json")).unwrap(),
    )
    .await
    .expect("response");
    assert_eq!(
        response.status(),
        axum::http::StatusCode::FORBIDDEN,
        "ProjectionAuth check must run before body media-type validation"
    );
}

#[tokio::test]
async fn native_jwt_can_still_create_local_password_users_201() {
    let app = start_projection_app(Options::default(), &[]).await;
    let (owner, native_token) = app.register("nativeowner7").await;
    let native_tenant = owner["tenant_id"].as_str().unwrap().to_string();

    let auth = format!("Bearer {native_token}");
    let (status, created) = app
        .send_headers(
            "POST",
            "/api/tenant/users",
            &[("Authorization", auth.as_str())],
            Some(json!({ "username": "nativeteam7", "password": "TeamPassw0rd" })),
        )
        .await;
    assert_eq!(status, 201, "{created}");
    assert_eq!(created["tenant_id"], native_tenant);
    assert_eq!(created["username"], "nativeteam7");

    // Login with the newly created native password works and yields a native JWT,
    // which itself can still add users to that native tenant.
    let (login_status, login) = app
        .post(
            "/api/auth/token",
            None,
            json!({ "username": "nativeteam7", "password": "TeamPassw0rd" }),
        )
        .await;
    assert_eq!(login_status, 200, "{login}");
    let member_token = login["access_token"].as_str().unwrap().to_string();
    assert_eq!(
        app.post(
            "/api/tenant/users",
            Some(&member_token),
            json!({ "username": "nativemember7", "password": "TeamPassw0rd" }),
        )
        .await
        .0,
        201
    );

    // Public `/api/auth/register` remains unchanged for native users (and for
    // projected callers it only ever creates a brand-new random UUID tenant).
    let (reg_status, reg_user) = app
        .post(
            "/api/auth/register",
            None,
            json!({ "username": "reguser7", "password": "RegPassw0rd" }),
        )
        .await;
    assert_eq!(reg_status, 201, "{reg_user}");
    assert_ne!(reg_user["tenant_id"], native_tenant);
}

#[tokio::test]
async fn master_and_per_tenant_service_keys_get_403_on_add_tenant_user() {
    let app = start_projection_app(
        Options {
            allow_anonymous: true,
            ..Options::default()
        },
        &[],
    )
    .await;

    let master_headers = projection_headers(
        MASTER_KEY,
        "corp-master-bk",
        None,
        Some("svc.actor@corp.com"),
    );
    assert_projected_create_forbidden(&app, &master_headers, "masterbackdoor1", "BackdoorPassw0rd")
        .await;

    // Service-key principal without X-Actor-User-Id (`svc_...` service account).
    let master_no_actor = projection_headers(MASTER_KEY, "corp-master-bk", None, None);
    assert_projected_create_forbidden(
        &app,
        &master_no_actor,
        "mastersvcbackdoor",
        "BackdoorPassw0rd",
    )
    .await;

    let tenant_key_headers = projection_headers(
        TENANT_A_KEY,
        "tenant-a",
        None,
        Some("jit.actor@tenant-a.com"),
    );
    assert_projected_create_forbidden(
        &app,
        &tenant_key_headers,
        "tenantkeybackdoor",
        "BackdoorPassw0rd",
    )
    .await;

    // Per-tenant key without X-Tenant-Id on non-sync route fails closed (401, never 201).
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/users",
            &[("X-Byrag-Tenant-Key", TENANT_A_KEY)],
            Some(json!({ "username": "noheaderbackdoor", "password": "BackdoorPassw0rd" })),
        )
        .await;
    assert_eq!(status, 401);
    assert!(users_table_rows(&app, "noheaderbackdoor").is_empty());

    // GET /api/tenant/users remains available to projected identities (200).
    let (status, listed) = app
        .send_headers("GET", "/api/tenant/users", &master_headers, None)
        .await;
    assert_eq!(status, 200, "{listed}");
}

#[tokio::test]
async fn external_oidc_member_gets_403_and_backdoor_never_survives_deactivation() {
    let jwks = JwksServer::start().await;
    let app = start_oidc_app(&jwks, &[]).await;

    // Ordinary external member (`role: "member"`) — JIT-provisioned on first request.
    let token = sign_rs256(
        RSA1_PRIVATE_PKCS8,
        "test-key-1",
        json!({
            "iss": jwks.issuer, "aud": "byrag-api", "exp": future_exp(),
            "sub": "member.mallory@corp-oidc-bk.com", "tenant_id": "corp-oidc-bk",
            "role": "member"
        }),
    );
    let auth = bearer(&token);
    let auth_header = [(auth.0.as_str(), auth.1.as_str())];

    let (status, me) = app.send_headers("GET", "/api/me", &auth_header, None).await;
    assert_eq!(status, 200, "{me}");
    assert!(me["username"].as_str().unwrap().starts_with("ext_"));
    let internal_tenant = me["tenant_id"].as_str().unwrap().to_string();

    assert_projected_create_forbidden(&app, &auth_header, "oidcmemberbackdoor", "BackdoorPassw0rd")
        .await;

    // End-to-end backdoor regression scenario:
    // 1. Attacker attempts `POST /api/tenant/users` (blocked 403 above).
    // 2. Enterprise admin deactivates the external user (`is_active: false`).
    let master_headers = [("X-Byrag-Tenant-Key", MASTER_KEY)];
    let (deact_user_status, deact_user) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/users",
            &master_headers,
            Some(json!({
                "external_tenant_id": "corp-oidc-bk",
                "users": [{ "external_user_id": "member.mallory@corp-oidc-bk.com", "is_active": false }]
            })),
        )
        .await;
    assert_eq!(deact_user_status, 200, "{deact_user}");
    assert_eq!(deact_user["deactivated"], 1);

    // 3. Deactivated external user can no longer use the original OIDC token...
    let (status, _) = app.send_headers("GET", "/api/me", &auth_header, None).await;
    assert_eq!(status, 403);

    // ...nor `POST /api/tenant/users`, and no standalone password login works.
    let (status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/users",
            &auth_header,
            Some(json!({ "username": "postdeactbackdoor", "password": "BackdoorPassw0rd" })),
        )
        .await;
    assert_eq!(status, 403);
    assert_login_fails(&app, "postdeactbackdoor", "BackdoorPassw0rd").await;
    assert_login_fails(&app, "oidcmemberbackdoor", "BackdoorPassw0rd").await;
    assert_eq!(mapping_count_for_username(&app, "oidcmemberbackdoor"), 0);

    // 4. Tenant-level deactivation (`tenant_projections.is_active = 0`) also
    //    leaves zero surviving standalone accounts in the internal tenant.
    let (tenant_deact_status, _) = app
        .send_headers(
            "POST",
            "/api/tenant/sync/tenants",
            &master_headers,
            Some(json!({ "external_tenant_id": "corp-oidc-bk", "is_active": false })),
        )
        .await;
    assert_eq!(tenant_deact_status, 200);

    let rows = users_table_rows(&app, "oidcmemberbackdoor");
    assert!(rows.iter().all(|(tid, _)| tid != &internal_tenant));
    for candidate in ["oidcmemberbackdoor", "postdeactbackdoor", "masterbackdoor1"] {
        assert_login_fails(&app, candidate, "BackdoorPassw0rd").await;
    }

    // A native user in an entirely separate native tenant cannot write into the
    // projected internal tenant either (unchanged isolation).
    let (_, native_tok) = app.register("nativeisolated7").await;
    let (status, _) = app
        .post(
            "/api/tenant/users",
            Some(&native_tok),
            json!({ "username": "nativepeercheck7", "password": "TeamPassw0rd" }),
        )
        .await;
    assert_eq!(status, 201);
    let peer_rows = users_table_rows(&app, "nativepeercheck7");
    assert_eq!(peer_rows.len(), 1);
    assert_ne!(&peer_rows[0].0, &internal_tenant);
}

#[tokio::test]
async fn approved_fact_requires_a_pinned_closed_tenant_ontology() {
    let app = start_projection_app(
        Options {
            neo4j: true,
            ..Options::default()
        },
        &[],
    )
    .await;
    let headers = projection_headers(TENANT_A_KEY, "tenant-a", Some("ops"), Some("reviewer"));
    let schema = "/graph/facts/schema";
    let publish = "/graph/facts/publish";
    let (status, body) = app.send_headers("GET", schema, &headers, None).await;
    assert_eq!(status, 409, "no implicit preset: {body}");
    let mut ontology = json!({"name":"production","version":"1.0","strict_mode":false,
        "entity_types":[{"name":"Service","properties":["owner"]},{"name":"Cluster"}],
        "relation_types":[{"name":"DEPLOYED_IN","source_types":["Service"],"target_types":["Cluster"]},
            {"name":"RELATED"}]});
    let (status, body) = app
        .send_headers("PUT", "/graph/ontology", &headers, Some(ontology.clone()))
        .await;
    assert_eq!(status, 200, "{body}");
    let (status, definition) = app.send_headers("GET", schema, &headers, None).await;
    assert_eq!(status, 200, "{definition}");
    assert_eq!(definition["strict_mode"], true);
    assert_eq!(definition["relation_types"].as_array().unwrap().len(), 1);
    let revision = &definition["schema_revision"];
    assert_eq!(revision.as_str().unwrap().len(), 64);
    let b_headers = projection_headers(TENANT_B_KEY, "tenant-b", Some("ops"), None);
    assert_eq!(
        app.send_headers("GET", schema, &b_headers, None).await.0,
        409
    );
    // Publication is a preview unless the service explicitly confirms it.
    let mut fact = json!({"entry_id":"m-1","schema_revision":revision,
        "subject":{"type":"Service","name":"orders","attributes":{"owner":"ops"}},
        "relation":"DEPLOYED_IN","object":{"type":"Cluster","name":"east"}});
    let (status, preview) = app
        .send_headers("POST", publish, &headers, Some(fact.clone()))
        .await;
    assert_eq!(status, 200, "{preview}");
    assert_eq!(preview["validated"], true);
    assert_eq!(preview["published"], false);
    let second = projection_headers(TENANT_A_KEY, "tenant-a", Some("support"), None);
    let (_, other) = app
        .send_headers("POST", publish, &second, Some(fact.clone()))
        .await;
    assert_ne!(preview["source"], other["source"]);
    let (_, token) = app.register("no_projection").await;
    assert_eq!(app.post(publish, Some(&token), fact.clone()).await.0, 403);
    for (ptr, value) in [
        ("/relation", json!("RELATED")),
        ("/relation", json!("deployed_in")),
        ("/subject/type", json!("Company")),
        ("/subject/type", json!("Cluster")),
        ("/object/type", json!("Service")),
        ("/object/name", json!("orders")),
        ("/subject/attributes", json!({"region":"east"})),
        ("/entry_id", json!("../m1")),
    ] {
        let mut bad = fact.clone();
        *bad.pointer_mut(ptr).unwrap() = value;
        bad["dry_run"] = json!(false);
        let (status, body) = app.send_headers("POST", publish, &headers, Some(bad)).await;
        assert_eq!(status, 422, "{ptr}: {body}");
    }
    assert_eq!(app.mock.count("neo4j.upsert_entities"), 0);
    fact["dry_run"] = json!(false);
    let submit = || app.send_headers("POST", publish, &headers, Some(fact.clone()));
    // The default mock returns a single snapshot for this four-statement request.
    assert_eq!(submit().await.0, 502);
    let snapshots = |nodes: Vec<Vec<Value>>, sources: Vec<Vec<Value>>| {
        common::neo4j_results(&[
            (&["version"], vec![]),
            (&["p"], nodes),
            (&["p"], vec![]),
            (&["a", "kind", "b"], sources),
        ])
    };
    app.mock.on(
        "neo4j.search",
        snapshots(
            vec![vec![json!({"name":"orders","type":"Cluster"})]],
            vec![],
        ),
    );
    assert_eq!(submit().await.0, 409);
    app.mock.on(
        "neo4j.search",
        snapshots(
            vec![],
            vec![vec![json!("orders"), json!("DEPLOYED_IN"), json!("west")]],
        ),
    );
    assert_eq!(submit().await.0, 409);
    assert_eq!(app.mock.count("neo4j.upsert_entities"), 0);
    app.mock.on("neo4j.search", snapshots(vec![], vec![]));
    app.mock.on(
        "neo4j.upsert_entities",
        common::neo4j_results(&[
            (&["_n"], vec![vec![json!(2)]]),
            (&["_n"], vec![vec![json!(1)]]),
        ]),
    );
    let (status, published) = app
        .send_headers("POST", publish, &headers, Some(fact.clone()))
        .await;
    assert_eq!(status, 200, "{published}");
    assert_eq!(published["source"], preview["source"]);
    assert_eq!(published["published"], true);
    let write = app.mock.last("neo4j.upsert_entities").unwrap();
    assert_eq!(write.body["statements"].as_array().unwrap().len(), 2);
    assert!(write
        .body
        .to_string()
        .contains(preview["source"].as_str().unwrap()));
    ontology["entity_types"][0]["properties"] = json!(["owner", "priority"]);
    assert_eq!(
        app.send_headers("PUT", "/graph/ontology", &headers, Some(ontology))
            .await
            .0,
        200
    );
    assert_eq!(
        app.send_headers("POST", publish, &headers, Some(fact))
            .await
            .0,
        409
    );
    assert_eq!(app.mock.count("neo4j.upsert_entities"), 1);
    for _ in 0..3 {
        app.mock.on("neo4j.search", common::neo4j_empty());
    }
    app.mock.on(
        "neo4j.search",
        common::neo4j_results(&[
            (&["version"], vec![]),
            (&["deleted_relations"], vec![vec![json!(1)]]),
            (&["deleted_entities"], vec![vec![json!(2)]]),
        ]),
    );
    let (status, retracted) = app
        .send_headers(
            "POST",
            "/graph/facts/retract",
            &headers,
            Some(json!({"entry_id":"m-1"})),
        )
        .await;
    assert_eq!(status, 200, "{retracted}");
    assert_eq!(retracted["source"], published["source"]);
    assert_eq!(retracted["retracted"], true);
}
