//! Per-tenant fixed-window rate limiting (mirrors the Python `_rate_limit`).
//!
//! Limits are per route class and per tenant, counted in one-minute windows.
//! The state is in-process: a multi-worker deployment gets one bucket per
//! worker, which is the same behaviour as the Python service.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dashmap::DashMap;

use crate::error::{ApiError, ApiResult};

/// Fixed-window length (mirrors Python one-minute windows).
const WINDOW_DURATION: Duration = Duration::from_secs(60);
/// Windows older than this are stale and safe to delete (`2 * WINDOW_DURATION`).
const WINDOW_STALE_AFTER: Duration = Duration::from_secs(120);
/// Run opportunistic pruning every N-th rate-limit check.
const PRUNE_CHECK_INTERVAL: usize = 256;
/// Soft size threshold above which every check also triggers a pruning pass.
const PRUNE_LEN_TRIGGER: usize = 50_000;
/// Hard ceiling of entries per rate-limit map. Only already-expired entries are
/// removed to stay under this cap — active windows are never evicted early.
const MAX_MAP_ENTRIES: usize = 100_000;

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
    checks_since_prune: AtomicUsize,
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
            checks_since_prune: AtomicUsize::new(0),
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
        self.enforce(&self.windows, (class, tenant_id.to_string()), limit)
    }

    /// Count one request in an arbitrary scope/bucket (e.g. per client IP for
    /// public auth endpoints); `Err` (429) once `limit_per_minute` is spent.
    pub fn check_key(&self, scope: &str, key: &str, limit_per_minute: u32) -> ApiResult<()> {
        if self.is_disabled() {
            return Ok(());
        }
        self.enforce(
            &self.extra_windows,
            (scope.to_string(), key.to_string()),
            limit_per_minute.max(1),
        )
    }

    fn enforce<K>(&self, map: &DashMap<K, Window>, key: K, limit: u32) -> ApiResult<()>
    where
        K: Eq + std::hash::Hash + Clone,
    {
        let now = Instant::now();
        let tick = self.checks_since_prune.fetch_add(1, Ordering::Relaxed);
        let map_len = map.len();
        if tick % PRUNE_CHECK_INTERVAL == 0 || map_len > PRUNE_LEN_TRIGGER {
            self.prune_expired(now);
        }

        let mut window = map.entry(key).or_insert(Window {
            started: now,
            count: 0,
        });
        if now.saturating_duration_since(window.started) >= WINDOW_DURATION {
            window.started = now;
            window.count = 0;
        }
        if window.count >= limit {
            let retry_after = WINDOW_DURATION
                .saturating_sub(now.saturating_duration_since(window.started))
                .as_secs()
                .max(1);
            return Err(ApiError::too_many_requests(format!(
                "Rate limit exceeded ({limit}/minute). Retry in {retry_after}s."
            )));
        }
        window.count += 1;
        Ok(())
    }

    /// Remove stale windows (`age >= 2 * window_duration`) from all maps and trim
    /// any map over `MAX_MAP_ENTRIES` by dropping its oldest *already-expired* windows.
    ///
    /// Windows still inside their current 60-second window are never evicted, so
    /// active rate limiting is never weakened by pruning. Returns removed count.
    pub(crate) fn prune_expired(&self, now: Instant) -> usize {
        prune_window_map(&self.windows, now) + prune_window_map(&self.extra_windows, now)
    }
}

fn prune_window_map<K>(map: &DashMap<K, Window>, now: Instant) -> usize
where
    K: Eq + std::hash::Hash + Clone,
{
    let mut removed = 0;
    map.retain(|_, window| {
        let keep = now
            .checked_duration_since(window.started)
            .map(|age| age < WINDOW_STALE_AFTER)
            .unwrap_or(true);
        if !keep {
            removed += 1;
        }
        keep
    });

    if map.len() > MAX_MAP_ENTRIES {
        let overflow = map.len() - MAX_MAP_ENTRIES;
        let mut expired_candidates: Vec<(Instant, K)> = Vec::new();
        for entry in map.iter() {
            let age = now
                .checked_duration_since(entry.value().started)
                .unwrap_or(Duration::ZERO);
            if age >= WINDOW_DURATION {
                expired_candidates.push((entry.value().started, entry.key().clone()));
            }
        }
        expired_candidates.sort_by_key(|(started, _)| *started);
        for (_, key) in expired_candidates.into_iter().take(overflow) {
            // Re-check age under the shard lock before removing so a concurrently
            // refreshed window is never deleted.
            if map
                .remove_if(&key, |_, window| {
                    now.checked_duration_since(window.started)
                        .map(|age| age >= WINDOW_DURATION)
                        .unwrap_or(false)
                })
                .is_some()
            {
                removed += 1;
            }
        }
    }
    removed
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

    #[test]
    fn prune_expired_removes_stale_windows_and_keeps_active_ones() {
        let limiter = RateLimiter::new(5, 5);
        let now = Instant::now();
        limiter.check(LimitClass::Query, "active").unwrap();
        limiter.check_key("login", "active-ip", 5).unwrap();

        // Backdate a second key per map to 5 minutes ago (well past 2 * window_duration).
        limiter.windows.insert(
            (LimitClass::Query, "stale".to_string()),
            Window {
                started: now - Duration::from_secs(300),
                count: 4,
            },
        );
        limiter.extra_windows.insert(
            ("login".to_string(), "stale-ip".to_string()),
            Window {
                started: now - Duration::from_secs(300),
                count: 2,
            },
        );

        let removed = limiter.prune_expired(now);
        assert_eq!(removed, 2);
        assert!(!limiter.windows.contains_key(&(LimitClass::Query, "stale".to_string())));
        assert!(!limiter.extra_windows.contains_key(&("login".to_string(), "stale-ip".to_string())));
        assert!(limiter.windows.contains_key(&(LimitClass::Query, "active".to_string())));
        assert!(limiter.extra_windows.contains_key(&("login".to_string(), "active-ip".to_string())));
        // Active quota counter still intact (2nd call ok, not reset to 0 then 1 then allowed again).
        assert_eq!(limiter.windows.get(&(LimitClass::Query, "active".to_string())).unwrap().count, 1);
    }

    #[test]
    fn hard_cap_trims_only_expired_entries_never_active_ones() {
        let map: DashMap<u32, Window> = DashMap::new();
        let now = Instant::now();
        // Fill with active entries (> MAX_MAP_ENTRIES) plus a batch of expired ones.
        for i in 0..(MAX_MAP_ENTRIES as u32) {
            map.insert(
                i,
                Window {
                    started: now,
                    count: 1,
                },
            );
        }
        for i in MAX_MAP_ENTRIES as u32..MAX_MAP_ENTRIES as u32 + 50 {
            map.insert(
                i,
                Window {
                    started: now - Duration::from_secs(75), // expired window (< 120s stale)
                    count: 1,
                },
            );
        }
        prune_window_map(&map, now);
        assert!(map.len() <= MAX_MAP_ENTRIES, "len = {}", map.len());
        // Every active key must still be present — pruning only removed expired overflow.
        for i in 0..MAX_MAP_ENTRIES as u32 {
            assert!(map.contains_key(&i), "active key {i} was wrongly evicted");
        }
    }
}
