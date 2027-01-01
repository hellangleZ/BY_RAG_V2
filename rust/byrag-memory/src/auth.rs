//! Service-key authentication and tenant authorization.
//!
//! Order of checks (fail closed):
//!
//! 1. service key configured?      no  -> `503`
//! 2. header present and equal?    no  -> `401`
//! 3. tenant allow-listed?         no  -> `403`
//!
//! Steps 1–2 run before the body is parsed ([`authorize_key`]); step 3 needs the
//! body's `tenant_id` and therefore runs in the request pipeline
//! ([`authorize_tenant`]). [`MemoryService`](crate::MemoryService) repeats step 3
//! so the rule also holds for embedded callers.
//!
//! The key comparison is constant time over the SHA-256 digests of both sides, so
//! neither the key length nor its prefix leaks through timing.

use byrag_types::ApiError;
use sha2::{Digest, Sha256};

use crate::config::MemoryConfig;

/// Header carrying the service key.
pub const SERVICE_KEY_HEADER: &str = "x-agent-memory-service-key";

/// Outcome of the service-key check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthDecision {
    /// Key valid.
    Allowed,
    /// Service key is not configured (`503`).
    NotConfigured,
    /// Header missing or wrong (`401`).
    Unauthorized,
}

impl AuthDecision {
    /// Convert a non-`Allowed` decision into its error.
    pub fn into_error(self) -> Option<ApiError> {
        match self {
            AuthDecision::Allowed => None,
            AuthDecision::NotConfigured => Some(ApiError::unavailable(
                "BYRAG_MEMORY_SERVICE_API_KEY must be configured",
            )),
            AuthDecision::Unauthorized => Some(ApiError::unauthorized("Unauthorized")),
        }
    }
}

/// Check the service key only (steps 1–2).
pub fn authorize_key(config: &MemoryConfig, supplied_key: Option<&str>) -> AuthDecision {
    let Some(expected) = config.api_key.as_deref() else {
        return AuthDecision::NotConfigured;
    };
    let Some(supplied) = supplied_key else {
        return AuthDecision::Unauthorized;
    };
    if constant_time_eq(supplied.as_bytes(), expected.as_bytes()) {
        AuthDecision::Allowed
    } else {
        AuthDecision::Unauthorized
    }
}

/// Check the tenant allow-list (step 3).
pub fn authorize_tenant(config: &MemoryConfig, tenant_id: &str) -> Result<(), ApiError> {
    if config.allowed_tenants.allows(tenant_id) {
        Ok(())
    } else {
        Err(ApiError::forbidden(
            "tenant is not allowed to use this service",
        ))
    }
}

/// Check the service key **and** the tenant allow-list (all three steps).
pub fn authorize(
    config: &MemoryConfig,
    supplied_key: Option<&str>,
    tenant_id: &str,
) -> Result<(), ApiError> {
    authorize_key(config, supplied_key)
        .into_error()
        .map_or_else(|| authorize_tenant(config, tenant_id), Err)
}

/// Constant-time equality of two byte slices.
///
/// Both sides are hashed first so that the comparison loop runs over a fixed
/// number of bytes regardless of the inputs' lengths.
pub fn constant_time_eq(left: &[u8], right: &[u8]) -> bool {
    let left_digest = Sha256::digest(left);
    let right_digest = Sha256::digest(right);
    let mut difference = 0u8;
    for (a, b) in left_digest.iter().zip(right_digest.iter()) {
        difference |= a ^ b;
    }
    difference == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TenantAllowList;
    use std::path::PathBuf;

    fn config(key: Option<&str>, tenants: &str) -> MemoryConfig {
        MemoryConfig::new(
            PathBuf::from("/tmp/byrag-auth-test"),
            key.map(str::to_string),
            TenantAllowList::parse(tenants),
        )
    }

    #[test]
    fn unset_key_fails_closed_with_503() {
        let cfg = config(None, "*");
        let decision = authorize_key(&cfg, Some("anything"));
        assert_eq!(decision, AuthDecision::NotConfigured);
        assert_eq!(decision.into_error().unwrap().code, 503);
        assert_eq!(
            authorize(&cfg, Some("anything"), "tenant-a")
                .unwrap_err()
                .code,
            503
        );
    }

    #[test]
    fn missing_or_wrong_header_is_401() {
        let cfg = config(Some("k"), "*");
        assert_eq!(authorize_key(&cfg, None).into_error().unwrap().code, 401);
        assert_eq!(
            authorize_key(&cfg, Some("wrong"))
                .into_error()
                .unwrap()
                .code,
            401
        );
        assert_eq!(authorize_key(&cfg, Some("k")), AuthDecision::Allowed);
        assert!(authorize(&cfg, Some("k"), "tenant-a").is_ok());
    }

    #[test]
    fn tenant_not_allowed_is_403_after_valid_key() {
        let cfg = config(Some("k"), "tenant-a,tenant-b");
        assert_eq!(authorize_tenant(&cfg, "tenant-c").unwrap_err().code, 403);
        assert!(authorize_tenant(&cfg, "tenant-b").is_ok());
        assert_eq!(
            authorize(&cfg, Some("k"), "tenant-c").unwrap_err().code,
            403
        );
    }

    #[test]
    fn wrong_key_is_reported_before_tenant_membership() {
        let cfg = config(Some("k"), "tenant-a");
        assert_eq!(
            authorize(&cfg, Some("bad"), "tenant-z").unwrap_err().code,
            401
        );
    }

    #[test]
    fn constant_time_eq_matches_semantics() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"abcd"));
        assert!(constant_time_eq(b"", b""));
    }
}
