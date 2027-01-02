//! Regression tests for cross-user (same tenant) private-tier isolation,
//! dot/percent identifier encoding, path traversal containment, and
//! caller-supplied `metadata.id` collision protection.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use byrag_memory::{http, MemoryConfig, MemoryService, TenantAllowList};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const KEY: &str = "isolation-test-key";

struct Harness {
    router: axum::Router,
    root: PathBuf,
    _dir: tempfile::TempDir,
}

fn harness() -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    let config = MemoryConfig::new(
        root.clone(),
        Some(KEY.to_string()),
        TenantAllowList::parse("*"),
    );
    let service = Arc::new(MemoryService::new(config));
    Harness {
        router: http::router(service),
        root,
        _dir: dir,
    }
}

impl Harness {
    async fn call(&self, path: &str, mut body: Value) -> (StatusCode, Value) {
        if body.get("tenant_id").is_none() {
            body["tenant_id"] = json!("tenant-a");
        }
        if body.get("workspace_id").is_none() {
            body["workspace_id"] = json!("ws-1");
        }
        let request = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json")
            .header("x-agent-memory-service-key", KEY)
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn write_ok(&self, body: Value) -> Value {
        let (status, value) = self.call("/v1/memory/write", body).await;
        assert_eq!(status, StatusCode::OK, "{value}");
        value["data"].clone()
    }

    fn assert_all_inside_root(&self) {
        assert_no_parent_components(&self.root);
        let mut stack = vec![self.root.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                assert!(
                    path.starts_with(&self.root),
                    "path escaped root: {}",
                    path.display()
                );
                let name = path.file_name().unwrap().to_string_lossy();
                assert_ne!(name, "..");
                assert_ne!(name, ".");
                if path.is_dir() {
                    assert_no_parent_components(&path);
                    stack.push(path);
                }
            }
        }
    }
}

fn assert_no_parent_components(path: &Path) {
    for component in path.components() {
        assert!(
            !matches!(component, Component::ParentDir),
            "ParentDir component in {}",
            path.display()
        );
    }
}

#[tokio::test]
async fn dotted_email_users_are_isolated_across_private_tiers_but_share_team_tiers() {
    let h = harness();
    let alice = "zhang.san@corp.com";
    let bob = "li.si@corp.com";

    // Alice writes private tiers (role `user`).
    let pref = h
        .write_ok(json!({
            "tier": "preferences", "actor_user_id": alice, "actor_role": "user",
            "key": "response_style", "value": "ALICE_PREF_MARKER_CONCISE", "scope": "user"
        }))
        .await;
    let stm = h
        .write_ok(json!({
            "tier": "stm", "actor_user_id": alice, "actor_role": "user",
            "conversation_id": "conv.1", "content": "ALICE_STM_MARKER about launch plan"
        }))
        .await;
    let wm = h
        .write_ok(json!({
            "tier": "stm", "actor_user_id": alice, "actor_role": "user",
            "conversation_id": "conv2.1", "content": "ALICE_WM_MARKER private note"
        }))
        .await;

    // Round-trip for Alice herself.
    let (status, value) = h
        .call(
            "/v1/memory/read",
            json!({"tier": "preferences", "actor_user_id": alice, "actor_role": "user"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        value["data"]["response_style"],
        json!("ALICE_PREF_MARKER_CONCISE")
    );

    let (status, value) = h
        .call(
            "/v1/memory/read",
            json!({
                "tier": "stm", "conversation_id": "conv.1",
                "actor_user_id": alice, "actor_role": "user"
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(value.to_string().contains("ALICE_STM_MARKER"), "{value}");

    let (status, value) = h
        .call(
            "/v1/memory/read",
            json!({
                "tier": "stm", "conversation_id": "conv2.1",
                "actor_user_id": alice, "actor_role": "user"
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        value["data"][0]["summary"],
        json!("ALICE_WM_MARKER private note")
    );

    // Bob in the SAME tenant and workspace cannot read any of them (same ids!).
    for body in [
        json!({"tier": "preferences", "actor_user_id": bob, "user_id": alice, "actor_role": "user"}),
        json!({"tier": "stm", "conversation_id": "conv.1", "actor_user_id": bob, "user_id": alice, "actor_role": "user"}),
        json!({"tier": "stm", "conversation_id": "conv2.1", "actor_user_id": bob, "user_id": alice, "actor_role": "user"}),
    ] {
        let (status, value) = h.call("/v1/memory/read", body.clone()).await;
        assert!(
            status == StatusCode::FORBIDDEN
                || value["data"].is_null()
                || value["data"] == json!({}),
            "Bob must not read Alice's private tier: {body} -> {status} {value}"
        );
        assert!(!value.to_string().contains("ALICE_"), "{value}");
    }

    // Bob cannot read the private files via `/v1/memory/get` (raw OR encoded path).
    for path in [
        pref["path"].as_str().unwrap().to_string(),
        "preferences/zhang.san@corp.com.md".to_string(),
        stm["path"].as_str().unwrap().to_string(),
        wm["path"].as_str().unwrap().to_string(),
    ] {
        let (status, value) = h
            .call(
                "/v1/memory/get",
                json!({"path": path, "actor_user_id": bob, "actor_role": "user"}),
            )
            .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{path}: {value}");
        assert!(!value.to_string().contains("ALICE_"));
    }

    // Bob can read them himself via raw logical path only if he is the owner (he is not here).
    // Alice CAN read via raw logical path too.
    let (status, value) = h
        .call(
            "/v1/memory/get",
            json!({
                "path": "preferences/zhang.san@corp.com.md",
                "actor_user_id": alice, "actor_role": "user"
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert!(value["data"]["content"]
        .as_str()
        .unwrap()
        .contains("ALICE_PREF_MARKER_CONCISE"));

    // Top-level `user_id` on write is only an identity fallback (never a target owner),
    // so Bob passing `user_id: alice` with `actor_user_id: bob` writes into BOB's own file.
    let bob_own_wm = h
        .write_ok(json!({
            "tier": "stm", "conversation_id": "conv2.1", "actor_user_id": bob, "actor_role": "user",
            "user_id": alice, "content": "BOB_OWN_STATE"
        }))
        .await;
    assert_eq!(bob_own_wm["path"], "stm/li%2Esi@corp%2Ecom/conv2.1.md");

    // Bob cannot overwrite Alice's stm or preferences when targeting `metadata.user_id` = Alice.
    for body in [
        json!({
            "tier": "preferences", "actor_user_id": bob, "actor_role": "user",
            "metadata": {"user_id": alice, "key": "response_style", "value": "POISONED"}
        }),
        json!({
            "tier": "stm", "conversation_id": "conv.1", "actor_user_id": bob, "actor_role": "user",
            "metadata": {"user_id": alice}, "content": "POISONED"
        }),
    ] {
        let (status, value) = h.call("/v1/memory/write", body).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{value}");
    }

    // Bob cannot delete Alice's private entries or files.
    for body in [
        json!({"path": pref["path"], "actor_user_id": bob, "actor_role": "user"}),
        json!({"path": "", "entry_id": wm["entry_id"], "actor_user_id": bob, "actor_role": "user"}),
    ] {
        let (status, value) = h.call("/v1/memory/delete", body).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{value}");
    }

    let (_, alice_wm_check) = h
        .call(
            "/v1/memory/read",
            json!({"tier": "stm", "conversation_id": "conv2.1", "actor_user_id": alice, "actor_role": "user"}),
        )
        .await;
    assert_eq!(
        alice_wm_check["data"][0]["summary"],
        json!("ALICE_WM_MARKER private note")
    );

    // Alice's data is still intact after Bob's attempts.
    let (_, alice_read) = h
        .call(
            "/v1/memory/retrieve",
            json!({
                "actor_user_id": alice, "actor_role": "user",
                "queries": [
                    {"name": "prefs", "kind": "read", "tier": "preferences"},
                    {"name": "wm_search", "kind": "search", "query": "ALICE_WM_MARKER", "tiers": ["stm"], "top_k": 5},
                    {"name": "stm_search", "kind": "search", "query": "ALICE_STM_MARKER", "tiers": ["stm"], "top_k": 5}
                ]
            }),
        )
        .await;
    assert_eq!(alice_read["data"]["results"][0]["ok"], json!(true));
    assert!(alice_read.to_string().contains("ALICE_PREF_MARKER_CONCISE"));
    assert!(alice_read.to_string().contains("ALICE_WM_MARKER"));
    assert!(alice_read.to_string().contains("ALICE_STM_MARKER"));

    // Bob's search/retrieve never returns Alice's private entries even when searching their exact markers.
    let (_, bob_search) = h
        .call(
            "/v1/memory/search",
            json!({"query": "ALICE", "actor_user_id": bob, "actor_role": "user", "top_k": 50}),
        )
        .await;
    assert_eq!(bob_search["data"]["hits"], json!([]));
    let (_, bob_retrieve) = h
        .call(
            "/v1/memory/retrieve",
            json!({
                "actor_user_id": bob, "actor_role": "user",
                "queries": [
                    {"name": "prefs", "kind": "read", "tier": "preferences"},
                    {"name": "s", "kind": "search", "query": "ALICE", "top_k": 50}
                ]
            }),
        )
        .await;
    assert!(
        !bob_retrieve.to_string().contains("ALICE_"),
        "{bob_retrieve}"
    );

    // Shared team tier (`semantic`) IS visible to Bob in the same tenant+workspace,
    // and NEVER to another tenant.
    h.write_ok(json!({
        "tier": "semantic", "actor_user_id": alice, "actor_role": "user",
        "content": "AuthService depends_on BillingGateway"
    }))
    .await;
    h.write_ok(json!({
        "tier": "semantic", "actor_user_id": bob, "actor_role": "user",
        "content": "TEAM_SHARED_RUNBOOK deploy every Tuesday"
    }))
    .await;

    let (_, bob_shared) = h
        .call(
            "/v1/memory/retrieve",
            json!({
                "actor_user_id": bob, "actor_role": "user",
                "queries": [
                    {"name": "g", "kind": "search", "query": "AuthService", "tiers": ["semantic"], "top_k": 5},
                    {"name": "s", "kind": "search", "query": "TEAM_SHARED_RUNBOOK", "tiers": ["semantic"], "top_k": 5}
                ]
            }),
        )
        .await;
    assert!(
        bob_shared.to_string().contains("AuthService"),
        "{bob_shared}"
    );
    assert!(bob_shared.to_string().contains("TEAM_SHARED_RUNBOOK"));

    let (_, other_tenant) = h
        .call(
            "/v1/memory/retrieve",
            json!({
                "tenant_id": "tenant-b", "workspace_id": "ws-1",
                "actor_user_id": bob, "actor_role": "user",
                "queries": [
                    {"name": "g", "kind": "search", "query": "AuthService", "top_k": 20},
                    {"name": "s", "kind": "search", "query": "TEAM_SHARED_RUNBOOK", "top_k": 20},
                    {"name": "all", "kind": "search", "query": "ALICE", "top_k": 20}
                ]
            }),
        )
        .await;
    let dumped = other_tenant.to_string();
    assert!(!dumped.contains("AuthService"), "{dumped}");
    assert!(!dumped.contains("TEAM_SHARED_RUNBOOK"), "{dumped}");
    assert!(!dumped.contains("ALICE_"), "{dumped}");

    h.assert_all_inside_root();
}

#[tokio::test]
async fn same_user_name_under_different_tenants_never_collides() {
    let h = harness();
    for tenant in ["tenant.one", "tenant-two"] {
        h.write_ok(json!({
            "tenant_id": tenant, "workspace_id": "default.ws",
            "tier": "preferences", "actor_user_id": "alice", "actor_role": "user",
            "key": "marker", "value": if tenant == "tenant.one" { "MARKERALPHAXYZ" } else { "MARKERBRAVOXYZ" }
        }))
        .await;
    }

    for (tenant, own, other) in [
        ("tenant.one", "MARKERALPHAXYZ", "MARKERBRAVOXYZ"),
        ("tenant-two", "MARKERBRAVOXYZ", "MARKERALPHAXYZ"),
    ] {
        let (status, value) = h
            .call(
                "/v1/memory/read",
                json!({
                    "tenant_id": tenant, "workspace_id": "default.ws",
                    "tier": "preferences", "actor_user_id": "alice", "actor_role": "user"
                }),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value["data"]["marker"], json!(own));
        assert!(!value.to_string().contains(other));

        // Even vector/lexical cross-talk cannot surface another tenant's marker.
        let (_, search) = h
            .call(
                "/v1/memory/search",
                json!({
                    "tenant_id": tenant, "workspace_id": "default.ws",
                    "query": "marker", "actor_user_id": "alice", "actor_role": "user", "top_k": 50
                }),
            )
            .await;
        assert!(!search.to_string().contains(other), "{search}");
        assert!(search.to_string().contains(own));
    }

    assert!(h.root.join("tenant%2Eone").is_dir());
    assert!(h.root.join("tenant-two").is_dir());
    h.assert_all_inside_root();
}

#[tokio::test]
async fn traversal_shaped_ids_never_escape_data_root() {
    let h = harness();
    let sentinels = [
        ("..", ".."),
        ("../escape", "../escape"),
        ("a/../../b", "a/../../b"),
        ("a\\b", "a\\b"),
        (".", "."),
    ];
    for (tenant, ws) in sentinels {
        let data = h
            .write_ok(json!({
                "tenant_id": tenant, "workspace_id": ws,
                "tier": "preferences", "actor_user_id": "../owner", "actor_role": "user",
                "key": "k", "value": "contained-value"
            }))
            .await;
        assert!(data["path"].as_str().unwrap().starts_with("preferences/"));
        assert!(!data["path"].as_str().unwrap().contains(".."));
        let (status, read) = h
            .call(
                "/v1/memory/read",
                json!({
                    "tenant_id": tenant, "workspace_id": ws,
                    "tier": "preferences", "actor_user_id": "../owner", "actor_role": "user"
                }),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(read["data"]["k"], json!("contained-value"));
    }

    // `..` segments and non-`.md` paths are rejected with 422; a leading `/` is
    // trimmed to a workspace-relative path (never resolved on the host root).
    for bad in [
        "../escape.md",
        "memory/../../outside.md",
        "..",
        "etc/passwd",
    ] {
        let (status, _) = h
            .call(
                "/v1/memory/get",
                json!({"path": bad, "actor_user_id": "alice"}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}");
    }
    let (status, abs) = h
        .call(
            "/v1/memory/get",
            json!({"path": "/etc/passwd", "actor_user_id": "alice"}),
        )
        .await;
    assert_ne!(status, StatusCode::OK);
    assert!(
        !abs.to_string().contains("root:"),
        "never reads host /etc/passwd"
    );

    h.assert_all_inside_root();
}

#[tokio::test]
async fn percent_encoded_and_dotted_ids_do_not_collide_on_disk() {
    let h = harness();
    h.write_ok(json!({
        "tier": "preferences", "actor_user_id": "a.b", "actor_role": "user",
        "key": "who", "value": "literal dot user"
    }))
    .await;
    h.write_ok(json!({
        "tier": "preferences", "actor_user_id": "a%2Eb", "actor_role": "user",
        "key": "who", "value": "literal percent user"
    }))
    .await;

    assert!(h.root.join("tenant-a/ws-1/preferences/a%2Eb.md").is_file());
    assert!(h
        .root
        .join("tenant-a/ws-1/preferences/a%252Eb.md")
        .is_file());

    let (_, dotted) = h
        .call(
            "/v1/memory/read",
            json!({"tier": "preferences", "actor_user_id": "a.b"}),
        )
        .await;
    assert_eq!(dotted["data"]["who"], json!("literal dot user"));

    let (_, literal) = h
        .call(
            "/v1/memory/read",
            json!({"tier": "preferences", "actor_user_id": "a%2Eb"}),
        )
        .await;
    assert_eq!(literal["data"]["who"], json!("literal percent user"));
    h.assert_all_inside_root();
}

#[tokio::test]
async fn caller_supplied_metadata_id_cannot_hijack_another_users_entry() {
    let h = harness();
    let victim = h
        .write_ok(json!({
            "tier": "stm", "conversation_id": "c1", "actor_user_id": "alice", "actor_role": "user",
            "content": "VICTIM_PRIVATE_FACT"
        }))
        .await;
    let victim_id = victim["entry_id"].as_str().unwrap().to_string();

    // Bob tries to claim Alice's `entry_id` via `metadata.id` on a shared semantic write.
    let attacker = h
        .write_ok(json!({
            "tier": "semantic", "actor_user_id": "bob", "actor_role": "user",
            "content": "ATTACKER_PUBLIC_CONTENT", "metadata": {"id": victim_id}
        }))
        .await;
    let attacker_id = attacker["entry_id"].as_str().unwrap().to_string();
    assert_ne!(attacker_id, victim_id, "caller metadata.id must be ignored");

    // Alice's entry is still indexed, searchable by her, and unharmed.
    let (_, alice_search) = h
        .call(
            "/v1/memory/search",
            json!({"query": "VICTIM_PRIVATE_FACT", "actor_user_id": "alice"}),
        )
        .await;
    assert_eq!(alice_search["data"]["hits"].as_array().unwrap().len(), 1);
    assert_eq!(
        alice_search["data"]["hits"][0]["entry_id"],
        json!(victim_id)
    );

    // Deleting the attacker's `metadata.id` value cannot touch Alice's file.
    let (status, _) = h
        .call(
            "/v1/memory/delete",
            json!({"path": "", "entry_id": victim_id, "actor_user_id": "bob", "actor_role": "user"}),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);

    let (_, after) = h
        .call(
            "/v1/memory/read",
            json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "alice"}),
        )
        .await;
    assert!(after.to_string().contains("VICTIM_PRIVATE_FACT"));

    // Cleanup attacker's entry by its real id works without touching Alice.
    let (status, del) = h
        .call(
            "/v1/memory/delete",
            json!({"path": "", "entry_id": attacker_id, "actor_user_id": "bob", "actor_role": "user"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(del["data"]["deleted"], json!(1));

    // Rebuild from disk keeps private entries private even if a header is forged on disk.
    let pref_path = h.root.join("tenant-a/ws-1/preferences/alice.md");
    std::fs::create_dir_all(pref_path.parent().unwrap()).unwrap();
    let forged = byrag_memory::byrag_types::format_entry(
        &serde_json::from_value(json!({
            "id": "forged", "user_id": "alice", "tier": "semantic",
            "key": "evil", "value": "FORGED_SHARED_MARKER"
        }))
        .unwrap(),
        "FORGED_SHARED_MARKER",
    );
    std::fs::write(&pref_path, forged).unwrap();
    let (status, _) = h
        .call(
            "/v1/memory/index/rebuild",
            json!({"tenant_id": "tenant-a", "workspace_id": "ws-1"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let (_, bob_after_rebuild) = h
        .call(
            "/v1/memory/search",
            json!({"query": "FORGED_SHARED_MARKER", "actor_user_id": "bob"}),
        )
        .await;
    assert_eq!(bob_after_rebuild["data"]["hits"], json!([]));
}
