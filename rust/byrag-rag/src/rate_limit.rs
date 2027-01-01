//! Per-tenant fixed-window rate limiting (mirrors the Python `_rate_limit`).
//!
//! Limits are per route class and per tenant, counted in one-minute windows.
//! The state is in-process: a multi-worker deployment gets one bucket per
//! worker, which is the same behaviour as the Python service.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::error::{ApiError, ApiResult};

/// Whether `DISABLE_RATE_LIMIT` is set in the process environment.
pub fn env_disable_rate_limit() -> bool {
    std::env::var("DISABLE_RATE_LIMIT")
        .ok()
        .is_some_and(|value| {
            let trimmed = value.trim();
            trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
        })
}

/// Which limit applies to a route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LimitClass {
    /// `/api/query` and `/api/query/stream`.
    Query,
    /// `/api/build`.
    Build,
}

#[derive(Debug)]
struct Window {
    started: Instant,
    count: u32,
}

/// Rate limiter state.
#[derive(Debug)]
pub struct RateLimiter {
    windows: DashMap<(LimitClass, String), Window>,
    extra_windows: DashMap<(String, String), Window>,
    query_per_minute: u32,
    build_per_minute: u32,
    disabled: AtomicBool,
}

impl RateLimiter {
    /// A limiter with the given per-minute quotas.
    pub fn new(query_per_minute: u32, build_per_minute: u32) -> Self {
        Self {
            windows: DashMap::new(),
            extra_windows: DashMap::new(),
            query_per_minute: query_per_minute.max(1),
            build_per_minute: build_per_minute.max(1),
            disabled: AtomicBool::new(false),
        }
    }

    /// Enable or disable all rate limits (mirrors `DISABLE_RATE_LIMIT=1`).
    pub fn set_disabled(&self, disabled: bool) {
        self.disabled.store(disabled, Ordering::Relaxed);
    }

    /// `true` when limits are currently disabled by flag or `DISABLE_RATE_LIMIT=1`.
    pub fn is_disabled(&self) -> bool {
        self.disabled.load(Ordering::Relaxed) || env_disable_rate_limit()
    }

    /// Count one request for `(class, tenant)`; `Err` (429) once the quota is spent.
    pub fn check(&self, class: LimitClass, tenant_id: &str) -> ApiResult<()> {
        if self.is_disabled() {
            return Ok(());
        }
        let limit = match class {
            LimitClass::Query => self.query_per_minute,
            LimitClass::Build => self.build_per_minute,
        };
        Self::enforce(&self.windows, (class, tenant_id.to_string()), limit)
    }

    /// Count one request in an arbitrary scope/bucket (e.g. per client IP for
    /// public auth endpoints); `Err` (429) once `limit_per_minute` is spent.
    pub fn check_key(&self, scope: &str, key: &str, limit_per_minute: u32) -> ApiResult<()> {
        if self.is_disabled() {
            return Ok(());
        }
        Self::enforce(
            &self.extra_windows,
            (scope.to_string(), key.to_string()),
            limit_per_minute.max(1),
        )
    }

    fn enforce<K>(map: &DashMap<K, Window>, key: K, limit: u32) -> ApiResult<()>
    where
        K: Eq + std::hash::Hash,
    {
        let mut window = map.entry(key).or_insert(Window {
            started: Instant::now(),
            count: 0,
        });
        if window.started.elapsed() >= Duration::from_secs(60) {
            window.started = Instant::now();
            window.count = 0;
        }
        if window.count >= limit {
            let retry_after = Duration::from_secs(60)
                .saturating_sub(window.started.elapsed())
                .as_secs()
                .max(1);
            return Err(ApiError::too_many_requests(format!(
                "Rate limit exceeded ({limit}/minute). Retry in {retry_after}s."
            )));
        }
        window.count += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quota_is_enforced_per_tenant_and_class() {
        let limiter = RateLimiter::new(2, 1);
        assert!(limiter.check(LimitClass::Query, "t1").is_ok());
        assert!(limiter.check(LimitClass::Query, "t1").is_ok());
        let error = limiter.check(LimitClass::Query, "t1").unwrap_err();
        assert!(error.to_string().contains("Rate limit exceeded"));
        assert!(
            limiter.check(LimitClass::Query, "t2").is_ok(),
            "other tenants are unaffected"
        );
        assert!(
            limiter.check(LimitClass::Build, "t1").is_ok(),
            "other classes are unaffected"
        );
        assert!(limiter.check(LimitClass::Build, "t1").is_err());
    }

    #[test]
    fn keyed_buckets_are_independent_and_switchable() {
        let limiter = RateLimiter::new(5, 5);
        assert!(limiter.check_key("login", "1.2.3.4", 2).is_ok());
        assert!(limiter.check_key("login", "1.2.3.4", 2).is_ok());
        assert!(limiter.check_key("login", "1.2.3.4", 2).is_err());
        assert!(
            limiter.check_key("register", "1.2.3.4", 2).is_ok(),
            "scope separates buckets"
        );
        assert!(
            limiter.check_key("login", "5.6.7.8", 2).is_ok(),
            "IP separates buckets"
        );
        limiter.set_disabled(true);
        assert!(limiter.check_key("login", "1.2.3.4", 2).is_ok());
    }
}
