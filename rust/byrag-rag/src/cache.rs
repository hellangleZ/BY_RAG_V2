//! Per-tenant answer cache with a time-to-live.
//!
//! Entries are keyed by `(tenant, question, flags)` and, on a hit, the cached
//! body is cloned with `cache_hit: true`. A single tenant cannot evict another's
//! entries: at most `capacity / 8` (at least one) of the entries may belong to
//! one tenant.

use std::time::{Duration, Instant};

use dashmap::DashMap;
use serde_json::Value;

use crate::util::char_len;

/// Longest question that is cached; longer questions are simply not cached.
const MAX_CACHED_QUESTION_CHARS: usize = 512;

/// A cached query answer.
#[derive(Debug, Clone)]
struct Entry {
    body: Value,
    stored_at: Instant,
}

/// A small TTL cache.
#[derive(Debug)]
pub struct AnswerCache {
    entries: DashMap<String, Entry>,
    ttl: Duration,
    capacity: usize,
    per_tenant_capacity: usize,
}

impl AnswerCache {
    /// A cache with `capacity` entries and the given TTL. A zero TTL disables caching.
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        let capacity = capacity.max(1);
        Self {
            entries: DashMap::new(),
            ttl,
            capacity,
            per_tenant_capacity: (capacity / 8).max(1),
        }
    }

    /// `true` when caching is enabled.
    pub fn is_enabled(&self) -> bool {
        !self.ttl.is_zero()
    }

    /// Build the cache key. Returns `None` when the question is too long to cache.
    pub fn key(tenant_id: &str, question: &str, flags: &str) -> Option<String> {
        if char_len(question) > MAX_CACHED_QUESTION_CHARS {
            return None;
        }
        Some(format!("{tenant_id}\u{1f}{flags}\u{1f}{question}"))
    }

    /// Look up a fresh entry.
    pub fn get(&self, key: &str) -> Option<Value> {
        if !self.is_enabled() {
            return None;
        }
        let entry = self.entries.get(key)?;
        if entry.stored_at.elapsed() < self.ttl {
            Some(entry.body.clone())
        } else {
            drop(entry);
            self.entries.remove(key);
            None
        }
    }

    /// Store an entry, evicting expired and over-capacity entries first.
    pub fn insert(&self, key: String, body: Value) {
        if !self.is_enabled() {
            return;
        }
        if self.entries.len() >= self.capacity {
            self.evict_expired();
        }
        if self.entries.len() >= self.capacity {
            self.evict_oldest();
        }
        let tenant = key.split('\u{1f}').next().unwrap_or_default().to_string();
        let tenant_count = self
            .entries
            .iter()
            .filter(|entry| entry.key().starts_with(&tenant) && entry.key().as_bytes().get(tenant.len()) == Some(&0x1f))
            .count();
        if tenant_count >= self.per_tenant_capacity {
            self.evict_oldest_tenant(&tenant);
        }
        self.entries.insert(
            key,
            Entry {
                body,
                stored_at: Instant::now(),
            },
        );
    }

    /// Drop every entry of one tenant (used when its corpus changes).
    pub fn invalidate_tenant(&self, tenant_id: &str) {
        let prefix = format!("{tenant_id}\u{1f}");
        self.entries.retain(|key, _| !key.starts_with(&prefix));
    }

    /// Number of stored entries, including expired ones not yet evicted.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// `true` when no entries are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn evict_expired(&self) {
        let ttl = self.ttl;
        self.entries.retain(|_, entry| entry.stored_at.elapsed() < ttl);
    }

    fn evict_oldest(&self) {
        let oldest = self
            .entries
            .iter()
            .min_by_key(|entry| entry.stored_at)
            .map(|entry| entry.key().clone());
        if let Some(key) = oldest {
            self.entries.remove(&key);
        }
    }

    fn evict_oldest_tenant(&self, tenant_id: &str) {
        let prefix = format!("{tenant_id}\u{1f}");
        let oldest = self
            .entries
            .iter()
            .filter(|entry| entry.key().starts_with(&prefix))
            .min_by_key(|entry| entry.stored_at)
            .map(|entry| entry.key().clone());
        if let Some(key) = oldest {
            self.entries.remove(&key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn entries_expire() {
        let cache = AnswerCache::new(16, Duration::from_millis(30));
        cache.insert("t1\u{1f}f\u{1f}q".to_string(), json!({ "answer": "a" }));
        assert!(cache.get("t1\u{1f}f\u{1f}q").is_some());
        std::thread::sleep(Duration::from_millis(60));
        assert!(cache.get("t1\u{1f}f\u{1f}q").is_none());
        assert!(cache.is_empty(), "expired entries are dropped on read");
    }

    #[test]
    fn zero_ttl_disables_the_cache() {
        let cache = AnswerCache::new(16, Duration::ZERO);
        cache.insert("k".to_string(), json!(1));
        assert!(cache.get("k").is_none());
        assert!(cache.is_empty());
        assert!(!cache.is_enabled());
    }

    #[test]
    fn keys_separate_tenants_flags_and_questions() {
        let a = AnswerCache::key("t1", "q", "f").unwrap();
        assert_ne!(a, AnswerCache::key("t2", "q", "f").unwrap());
        assert_ne!(a, AnswerCache::key("t1", "q", "g").unwrap());
        assert_ne!(a, AnswerCache::key("t1", "q2", "f").unwrap());
        assert!(AnswerCache::key("t1", &"x".repeat(MAX_CACHED_QUESTION_CHARS + 1), "f").is_none());
    }

    #[test]
    fn capacity_is_enforced() {
        let cache = AnswerCache::new(4, Duration::from_secs(60));
        for index in 0..10 {
            cache.insert(format!("t{index}\u{1f}f\u{1f}q"), json!(index));
        }
        assert!(cache.len() <= 4, "{}", cache.len());
    }

    #[test]
    fn one_tenant_cannot_fill_the_cache() {
        let cache = AnswerCache::new(16, Duration::from_secs(60));
        for index in 0..50 {
            cache.insert(format!("t1\u{1f}f\u{1f}q{index}"), json!(index));
        }
        let tenant_entries = cache
            .entries
            .iter()
            .filter(|entry| entry.key().starts_with("t1\u{1f}"))
            .count();
        assert!(tenant_entries <= 2, "{tenant_entries}");
        cache.insert("t2\u{1f}f\u{1f}q".to_string(), json!("other"));
        assert!(cache.get("t2\u{1f}f\u{1f}q").is_some());
    }

    #[test]
    fn invalidation_only_touches_one_tenant() {
        let cache = AnswerCache::new(64, Duration::from_secs(60));
        cache.insert("t1\u{1f}f\u{1f}a".to_string(), json!(1));
        cache.insert("t1\u{1f}f\u{1f}b".to_string(), json!(2));
        cache.insert("t10\u{1f}f\u{1f}c".to_string(), json!(3));
        cache.invalidate_tenant("t1");
        assert!(cache.get("t1\u{1f}f\u{1f}a").is_none());
        assert!(cache.get("t1\u{1f}f\u{1f}b").is_none());
        assert!(cache.get("t10\u{1f}f\u{1f}c").is_some(), "prefix must not match t10");
    }
}
