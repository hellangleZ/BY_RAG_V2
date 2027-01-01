use std::sync::Arc;

use crate::auth::{AuthStore, ANONYMOUS_TENANT};
use crate::config::WorkspaceIsolation;
use crate::error::ApiError;
use crate::util::validate_tenant_id;

use super::*;

fn test_auth_config(dir: &std::path::Path, secret: &str) -> crate::config::AuthConfig {
    crate::config::AuthConfig {
        secret: crate::config::Secret::new(secret),
        db_path: dir.join("auth.db"),
        allow_anonymous: false,
        token_ttl: std::time::Duration::from_secs(3600),
        bcrypt_cost: 4,
    }
}

fn store() -> (tempfile::TempDir, TenantProjectionStore) {
    let dir = tempfile::tempdir().unwrap();
    let auth =
        Arc::new(AuthStore::open(test_auth_config(dir.path(), "projection-test-secret")).unwrap());
    let store = TenantProjectionStore::open(auth, WorkspaceIsolation::Separate).unwrap();
    (dir, store)
}

#[test]
fn clean_ids_map_directly_and_delimiter_pairs_never_collide() {
    assert_eq!(
        derive_internal_tenant_id("acme-corp", None, WorkspaceIsolation::Separate),
        "acme-corp"
    );
    assert_eq!(
        derive_internal_tenant_id("acme-corp", Some("ignored"), WorkspaceIsolation::Shared),
        "acme-corp"
    );
    let a = derive_internal_tenant_id("a_b", Some("c"), WorkspaceIsolation::Separate);
    let b = derive_internal_tenant_id("a", Some("b_c"), WorkspaceIsolation::Separate);
    assert_ne!(
        a, b,
        "('a_b','c') and ('a','b_c') must produce distinct internal tenant ids"
    );
    assert_eq!(a, "a_b_7e0e155e");
    assert_eq!(b, "a_406ccac0");
}

#[test]
fn unicode_long_and_anonymous_ids_are_safe_and_deterministic() {
    for raw in [
        "企业甲",
        "anonymous",
        &"x".repeat(150),
        "corp.com:subsidiary/1",
    ] {
        let id = derive_internal_tenant_id(raw, Some("研发一部"), WorkspaceIsolation::Separate);
        assert!(
            validate_tenant_id(&id).is_ok(),
            "{id} must pass validate_tenant_id"
        );
        assert_ne!(id, ANONYMOUS_TENANT);
        assert_eq!(
            id,
            derive_internal_tenant_id(raw, Some("研发一部"), WorkspaceIsolation::Separate)
        );
    }
}

#[test]
fn workspace_modes_produce_expected_internal_tenants() {
    let (_dir, store) = store();
    let w1 = store.resolve_tenant("acme", Some("w1")).unwrap();
    let w2 = store.resolve_tenant("acme", Some("w2")).unwrap();
    assert_ne!(w1.internal_tenant_id, w2.internal_tenant_id);
    assert_eq!(
        w1.internal_tenant_id,
        derive_internal_tenant_id("acme", Some("w1"), WorkspaceIsolation::Separate)
    );

    let dir = tempfile::tempdir().unwrap();
    let auth = Arc::new(AuthStore::open(test_auth_config(dir.path(), "s2")).unwrap());
    let shared_store = TenantProjectionStore::open(auth, WorkspaceIsolation::Shared).unwrap();
    let s1 = shared_store.resolve_tenant("acme", Some("w1")).unwrap();
    let s2 = shared_store.resolve_tenant("acme", Some("w2")).unwrap();
    assert_eq!(s1.internal_tenant_id, "acme");
    assert_eq!(s1.internal_tenant_id, s2.internal_tenant_id);
}

#[test]
fn same_external_username_in_two_tenants_gets_distinct_local_usernames() {
    let (_dir, store) = store();
    for ext_tenant in ["tenant-a", "tenant-b"] {
        for ext_user in ["alice.chen@corp.com", "alice", "user.123"] {
            let result = store
                .sync_users(
                    ext_tenant,
                    None,
                    &[SyncUserInput {
                        external_user_id: ext_user.to_string(),
                        role: None,
                        is_active: None,
                        name: None,
                    }],
                )
                .unwrap();
            assert_eq!(result.created, 1);
        }
    }
    let (ids_a, users_a) = store.list_users("tenant-a", None).unwrap();
    let (ids_b, users_b) = store.list_users("tenant-b", None).unwrap();
    assert_eq!(ids_a.len(), 1);
    assert_eq!(ids_b.len(), 1);
    assert_ne!(ids_a[0], ids_b[0]);
    for u_a in &users_a {
        for u_b in &users_b {
            assert_ne!(u_a.local_username, u_b.local_username);
        }
    }
}

#[test]
fn bulk_sync_deactivation_blocks_immediately_and_reactivation_restores() {
    let (_dir, store) = store();
    store
        .sync_users(
            "acme",
            None,
            &[SyncUserInput {
                external_user_id: "alice@corp.com".into(),
                role: Some("member".into()),
                is_active: None,
                name: None,
            }],
        )
        .unwrap();
    let projection = store.resolve_tenant("acme", None).unwrap();
    let principal = store
        .principal_for_external_user(&projection, Some("alice@corp.com"))
        .unwrap();
    assert!(principal.username.starts_with("ext_"));
    assert_eq!(principal.tenant_id, projection.internal_tenant_id);

    let deact = store
        .sync_users(
            "acme",
            None,
            &[SyncUserInput {
                external_user_id: "alice@corp.com".into(),
                role: None,
                is_active: Some(false),
                name: None,
            }],
        )
        .unwrap();
    assert_eq!(deact.deactivated, 1);
    assert!(matches!(
        store.principal_for_external_user(&projection, Some("alice@corp.com")),
        Err(ApiError::Forbidden(_))
    ));
    // Native HS256 JWT for the local username is also blocked because users.is_active = 0.
    let token = store
        .auth
        .issue_token(&principal.username, &principal.tenant_id)
        .unwrap();
    assert!(matches!(
        store.auth.authenticate(&token),
        Err(ApiError::Forbidden(_))
    ));

    let react = store
        .sync_users(
            "acme",
            None,
            &[SyncUserInput {
                external_user_id: "alice@corp.com".into(),
                role: None,
                is_active: Some(true),
                name: None,
            }],
        )
        .unwrap();
    assert_eq!(react.activated, 1);
    assert!(store
        .principal_for_external_user(&projection, Some("alice@corp.com"))
        .is_ok());
}

#[test]
fn tenant_deactivation_and_explicit_internal_id_guards_hold() {
    let (_dir, store) = store();
    let (row, _) = store
        .upsert_tenant("acme", None, Some("Acme"), None, Some(false), None)
        .unwrap();
    assert!(!row.is_active);
    assert!(matches!(
        store.principal_for_external_user(&row, Some("bob")),
        Err(ApiError::Forbidden(_))
    ));

    let native = store
        .auth
        .register("nativeadmin", "Passw0rd", Some("Native"))
        .unwrap();
    assert!(store
        .upsert_tenant("evil", None, None, None, None, Some(&native.tenant_id))
        .is_err());
    assert!(store
        .upsert_tenant("evil", None, None, None, None, Some("anonymous"))
        .is_err());
}

#[test]
fn concurrent_invite_redeem_is_atomic_single_winner() {
    let (_dir, store) = store();
    let store = std::sync::Arc::new(store);
    let native = store
        .auth
        .register("raceboss", "Passw0rd", Some("Race Tenant"))
        .unwrap();
    let invite = store
        .create_invite(&native.tenant_id, "raceboss", Some(600), None)
        .unwrap();

    let handles: Vec<_> = (0..8)
        .map(|index| {
            let store = std::sync::Arc::clone(&store);
            let token = invite.invite_token.clone();
            std::thread::spawn(move || {
                let ext = format!("racer-{index}");
                (ext.clone(), store.redeem_invite(&token, &ext))
            })
        })
        .collect();

    let mut winners = Vec::new();
    for handle in handles {
        let (ext, result) = handle.join().expect("thread join");
        match result {
            Ok(row) => {
                assert_eq!(row.internal_tenant_id, native.tenant_id);
                assert_eq!(row.binding_kind.as_deref(), Some("invite"));
                assert_eq!(row.workspace_isolation, "shared");
                winners.push(ext);
            }
            Err(ApiError::BadRequest(msg)) => {
                assert_eq!(msg, super::binding::INVITE_UNUSABLE_MESSAGE);
            }
            Err(other) => panic!("unexpected error for {ext}: {other:?}"),
        }
    }
    assert_eq!(winners.len(), 1, "exactly one concurrent redeem must win");

    let bindings = store.list_bindings().unwrap();
    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].external_tenant_id, winners[0]);
    assert_eq!(bindings[0].tenant_name.as_deref(), Some("Race Tenant"));
}

#[test]
fn master_binding_rebind_and_unbind_keep_native_tenants_intact() {
    let (_dir, store) = store();
    let n1 = store
        .auth
        .register("owner_a", "Passw0rd", Some("Corpus A"))
        .unwrap()
        .tenant_id;
    let n2 = store
        .auth
        .register("owner_b", "Passw0rd", Some("Corpus B"))
        .unwrap()
        .tenant_id;

    // Pre-existing auto-projection rows for ext-tenant in separate mode.
    let pre_ws = store.resolve_tenant("ext-tenant", Some("eng")).unwrap();
    assert_ne!(pre_ws.internal_tenant_id, n1);

    let (row1, created1) = store.create_master_binding("ext-tenant", &n1).unwrap();
    assert!(created1);
    assert_eq!(row1.internal_tenant_id, n1);
    assert_eq!(row1.binding_kind.as_deref(), Some("master"));

    // Re-binding same external tenant to a different native corpus moves the binding.
    let (row2, _) = store.create_master_binding("ext-tenant", &n2).unwrap();
    assert_eq!(row2.internal_tenant_id, n2);
    assert_eq!(
        row2.created_at, row1.created_at,
        "preserves original row created_at"
    );

    // Both N1 and N2 are still present in `tenants`.
    assert_eq!(store.auth.tenant_count().unwrap(), 3);

    // Only master key path can unbind a master binding; native owner cannot.
    let err = store.unbind("ext-tenant", Some(&n2)).unwrap_err();
    assert!(matches!(err, ApiError::Forbidden(_)));
    let unbound = store.unbind("ext-tenant", None).unwrap();
    assert_eq!(unbound, n2);
    assert!(store.list_bindings().unwrap().is_empty());
    assert_eq!(
        store.auth.tenant_count().unwrap(),
        3,
        "unbind never deletes tenants"
    );

    // After unbind, all workspaces resolve via ordinary auto-projection (never to N1/N2).
    for ws in [None, Some("eng"), Some("ops")] {
        let resolved = store.resolve_tenant("ext-tenant", ws).unwrap();
        assert_ne!(resolved.internal_tenant_id, n1);
        assert_ne!(resolved.internal_tenant_id, n2);
        assert!(resolved.binding_kind.is_none());
    }
}
