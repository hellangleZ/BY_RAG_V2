//! Per-tenant fixed-window rate limiting (mirrors the Python `_rate_limit`).
//!
//! Limits are per route class and per tenant, counted in one-minute windows.
//! The state is in-process: a multi-worker deployment gets one bucket per
//! worker, which is the same behaviour as the Python service.

use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::error::{ApiError, ApiResult};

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
    query_per_minute: u32,
    build_per_minute: u32,
}

impl RateLimiter {
    /// A limiter with the given per-minute quotas.
    pub fn new(query_per_minute: u32, build_per_minute: u32) -> Self {
        Self {
            windows: DashMap::new(),
            query_per_minute: query_per_minute.max(1),
            build_per_minute: build_per_minute.max(1),
        }
    }

    /// Count one request for `(class, tenant)`; `Err` (429) once the quota is spent.
    pub fn check(&self, class: LimitClass, tenant_id: &str) -> ApiResult<()> {
        let limit = match class {
            LimitClass::Query => self.query_per_minute,
            LimitClass::Build => self.build_per_minute,
        };
        let key = (class, tenant_id.to_string());
        let mut window = self.windows.entry(key).or_insert(Window {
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
        assert!(limiter.check(LimitClass::Query, "t2").is_ok(), "other tenants are unaffected");
        assert!(limiter.check(LimitClass::Build, "t1").is_ok(), "other classes are unaffected");
        assert!(limiter.check(LimitClass::Build, "t1").is_err());
    }
}
