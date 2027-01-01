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
