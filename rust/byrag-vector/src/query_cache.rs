//! Query-vector cache: bounded LRU with a TTL and single-flight embedding.
//!
//! Only *query* embeddings are cached — never entry embeddings, hits or
//! results. The key is a SHA-256 over the embedding model, the query prefix and
//! the normalized query text, so no tenant, user or workspace identifier ever
//! enters the key and two tenants asking the same question share one vector.
//!
//! Concurrent misses for the same key await one in-flight embedding
//! (single-flight) instead of each calling the embedding service. A failed
//! embedding is never cached: the slot is dropped, so the next lookup retries.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use sha2::{Digest, Sha256};
use tokio::sync::OnceCell;
use tokio::time::Instant;

use crate::config::QueryVectorCacheConfig;
use crate::error::VectorError;

/// Normalize a query text: trim, then collapse every run of whitespace into one
/// space. Mirrors [`byrag_types::normalize_query_text`], which keys the
/// per-request vector memo; the two must stay identical.
pub fn normalize_query_text(query: &str) -> String {
    query.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Cache key: lower-case hex SHA-256 of `model`, the query prefix and the
/// normalized query text, separated by NUL so no two inputs can collide by
/// concatenation.
///
/// The key holds no tenant, workspace or user identifier: the same question
/// from two tenants shares one vector.
pub fn query_vector_cache_key(model: &str, prefix: &str, normalized_query: &str) -> String {
    let mut hasher = Sha256::new();
    for part in ["byrag-query-vector-v1", model, prefix, normalized_query] {
        hasher.update(part.as_bytes());
        hasher.update([0]);
    }
    hex::encode(hasher.finalize())
}

/// Counters of one cache (never keys or text).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QueryVectorCacheStats {
    /// Maximum number of cached vectors (`0` when disabled).
    pub capacity: usize,
    /// Lifetime of a cached vector in seconds (`0` when disabled).
    pub ttl_s: f64,
    /// Vectors currently held.
    pub entries: usize,
    /// Lookups answered from a cached vector.
    pub hits: u64,
    /// Lookups that started an embedding.
    pub misses: u64,
    /// Lookups that joined an embedding already in flight.
    pub coalesced: u64,
    /// Embeddings currently in flight.
    pub inflight: usize,
}

/// What a slot holds once filled: the vector behind an `Arc` (several waiters
/// read it), or the error every waiter gets unchanged.
type Shared = Result<Arc<Vec<f32>>, VectorError>;

#[derive(Debug)]
struct Slot {
    cell: Arc<OnceCell<Shared>>,
    created: Instant,
    last_used: Instant,
}

/// Decrements the in-flight counter when the initializing future ends, whether
/// it completes, fails or is dropped (a cancelled request).
struct InflightGuard<'a>(&'a AtomicUsize);

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// A bounded, TTL'd cache of query embeddings with single-flight misses.
#[derive(Debug)]
pub(crate) struct QueryVectorCache {
    config: QueryVectorCacheConfig,
    slots: Mutex<HashMap<String, Slot>>,
    hits: AtomicU64,
    misses: AtomicU64,
    coalesced: AtomicU64,
    inflight: AtomicUsize,
}

impl QueryVectorCache {
    pub(crate) fn new(config: QueryVectorCacheConfig) -> Self {
        Self {
            config,
            slots: Mutex::new(HashMap::new()),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            coalesced: AtomicU64::new(0),
            inflight: AtomicUsize::new(0),
        }
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.config.is_enabled()
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, Slot>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Return the cached vector for `key`, or embed it once for every caller.
    ///
    /// The cache must be enabled (see [`is_enabled`](Self::is_enabled));
    /// otherwise `embed` is called directly and nothing is stored.
    pub(crate) async fn get_or_embed<F, Fut>(
        &self,
        key: &str,
        embed: F,
    ) -> Result<Vec<f32>, VectorError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Vec<f32>, VectorError>>,
    {
        if !self.is_enabled() {
            return embed().await;
        }
        let now = Instant::now();
        let (cell, was_ready) = {
            let mut slots = self.lock();
            let mut was_ready = false;
            let existing = match slots.get_mut(key) {
                Some(slot) if now.duration_since(slot.created) < self.config.ttl => {
                    slot.last_used = now;
                    was_ready = slot.cell.initialized();
                    Some(Arc::clone(&slot.cell))
                }
                _ => None,
            };
            let cell = match existing {
                Some(cell) => cell,
                None => {
                    if slots.contains_key(key) {
                        // Expired: drop it before deciding what to evict.
                        slots.remove(key);
                    }
                    make_room(&mut slots, &self.config, now);
                    let cell = Arc::new(OnceCell::new());
                    slots.insert(
                        key.to_string(),
                        Slot {
                            cell: Arc::clone(&cell),
                            created: now,
                            last_used: now,
                        },
                    );
                    cell
                }
            };
            (cell, was_ready)
        };

        let mut started = false;
        let result = cell
            .get_or_init(|| {
                started = true;
                self.inflight.fetch_add(1, Ordering::Relaxed);
                let guard = InflightGuard(&self.inflight);
                async move {
                    let _guard = guard;
                    embed().await.map(Arc::new)
                }
            })
            .await;

        match (was_ready, started) {
            (true, _) => self.hits.fetch_add(1, Ordering::Relaxed),
            (false, true) => self.misses.fetch_add(1, Ordering::Relaxed),
            (false, false) => self.coalesced.fetch_add(1, Ordering::Relaxed),
        };

        if result.is_err() {
            // Never cache a failure: drop the slot so the next lookup retries.
            let mut slots = self.lock();
            if slots
                .get(key)
                .is_some_and(|slot| Arc::ptr_eq(&slot.cell, &cell))
            {
                slots.remove(key);
            }
        }
        match result {
            Ok(vector) => Ok(vector.as_ref().clone()),
            Err(error) => Err(error.clone()),
        }
    }

    pub(crate) fn stats(&self) -> QueryVectorCacheStats {
        let entries = self.lock().len();
        let enabled = self.is_enabled();
        QueryVectorCacheStats {
            capacity: if enabled { self.config.capacity } else { 0 },
            ttl_s: if enabled {
                self.config.ttl.as_secs_f64()
            } else {
                0.0
            },
            entries: if enabled { entries } else { 0 },
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            coalesced: self.coalesced.load(Ordering::Relaxed),
            inflight: self.inflight.load(Ordering::Relaxed),
        }
    }
}

/// Make room for one more slot: drop expired entries first, then evict the
/// least recently used ones, preferring entries that are already filled so an
/// embedding in flight is not disturbed. The map never grows past `capacity`.
fn make_room(slots: &mut HashMap<String, Slot>, config: &QueryVectorCacheConfig, now: Instant) {
    if slots.len() < config.capacity {
        return;
    }
    slots.retain(|_, slot| now.duration_since(slot.created) < config.ttl);
    while slots.len() >= config.capacity {
        let victim = slots
            .iter()
            .min_by_key(|(_, slot)| (!slot.cell.initialized(), slot.last_used))
            .map(|(key, _)| key.clone());
        match victim {
            Some(key) => {
                slots.remove(&key);
            }
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn cache(capacity: usize, ttl_s: f64) -> QueryVectorCache {
        QueryVectorCache::new(QueryVectorCacheConfig {
            capacity,
            ttl: Duration::from_secs_f64(ttl_s),
        })
    }

    fn ok(vector: f32) -> Result<Vec<f32>, VectorError> {
        Ok(vec![vector, vector])
    }

    #[test]
    fn normalization_is_idempotent() {
        assert_eq!(normalize_query_text("  a\tb\n c  "), "a b c");
        let once = normalize_query_text(" 中文  回答 ");
        assert_eq!(normalize_query_text(&once), once);
    }

    #[test]
    fn keys_depend_on_model_prefix_and_text_only() {
        let base = query_vector_cache_key("m", "Query: ", "hello");
        assert_eq!(base.len(), 64);
        assert_eq!(base, query_vector_cache_key("m", "Query: ", "hello"));
        assert_ne!(base, query_vector_cache_key("m2", "Query: ", "hello"));
        assert_ne!(base, query_vector_cache_key("m", "", "hello"));
        assert_ne!(base, query_vector_cache_key("m", "Query: ", "hello!"));
        // No concatenation collision: ("ab", "c") differs from ("a", "bc").
        assert_ne!(
            query_vector_cache_key("ab", "", "c"),
            query_vector_cache_key("a", "", "bc")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_hit_avoids_a_second_embed() {
        let cache = cache(4, 60.0);
        let calls = AtomicUsize::new(0);
        let mut embed = || {
            calls.fetch_add(1, Ordering::SeqCst);
            async { ok(0.5) }
        };
        assert_eq!(
            cache.get_or_embed("k", &mut embed).await.unwrap(),
            vec![0.5; 2]
        );
        assert_eq!(
            cache.get_or_embed("k", &mut embed).await.unwrap(),
            vec![0.5; 2]
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let stats = cache.stats();
        assert_eq!((stats.hits, stats.misses, stats.entries), (1, 1, 1));
    }

    #[tokio::test(start_paused = true)]
    async fn different_keys_are_separate_entries() {
        let cache = cache(4, 60.0);
        let calls = AtomicUsize::new(0);
        let mut embed = || {
            calls.fetch_add(1, Ordering::SeqCst);
            async { ok(0.5) }
        };
        cache.get_or_embed("a", &mut embed).await.unwrap();
        cache.get_or_embed("b", &mut embed).await.unwrap();
        cache.get_or_embed("a", &mut embed).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(cache.stats().entries, 2);
    }

    #[tokio::test(start_paused = true)]
    async fn an_expired_entry_is_embedded_again() {
        let cache = cache(4, 60.0);
        let calls = AtomicUsize::new(0);
        let mut embed = || {
            calls.fetch_add(1, Ordering::SeqCst);
            async { ok(0.5) }
        };
        cache.get_or_embed("k", &mut embed).await.unwrap();
        tokio::time::advance(Duration::from_secs(59)).await;
        cache.get_or_embed("k", &mut embed).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "still fresh");
        tokio::time::advance(Duration::from_secs(2)).await;
        cache.get_or_embed("k", &mut embed).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2, "expired");
        assert_eq!(cache.stats().entries, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn the_least_recently_used_entry_is_evicted_at_capacity() {
        let cache = cache(2, 60.0);
        let calls = AtomicUsize::new(0);
        let mut embed = || {
            calls.fetch_add(1, Ordering::SeqCst);
            async { ok(0.5) }
        };
        // The paused clock only moves when told to, so each use is one tick apart:
        // recency is otherwise indistinguishable.
        for key in ["a", "b", "a"] {
            cache.get_or_embed(key, &mut embed).await.unwrap();
            tokio::time::advance(Duration::from_millis(1)).await;
        }
        cache.get_or_embed("c", &mut embed).await.unwrap(); // evicts "b"
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(cache.stats().entries, 2);
        cache.get_or_embed("a", &mut embed).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 3, "a survived");
        cache.get_or_embed("b", &mut embed).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 4, "b was evicted");
    }

    #[tokio::test(start_paused = true)]
    async fn a_disabled_cache_embeds_every_time() {
        for cache in [cache(0, 60.0), cache(4, 0.0)] {
            let calls = AtomicUsize::new(0);
            let mut embed = || {
                calls.fetch_add(1, Ordering::SeqCst);
                async { ok(0.5) }
            };
            cache.get_or_embed("k", &mut embed).await.unwrap();
            cache.get_or_embed("k", &mut embed).await.unwrap();
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            let stats = cache.stats();
            assert_eq!((stats.capacity, stats.entries, stats.hits), (0, 0, 0));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_misses_share_one_embed() {
        let cache = Arc::new(cache(4, 60.0));
        let calls = Arc::new(AtomicUsize::new(0));
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let cache = Arc::clone(&cache);
            let calls = Arc::clone(&calls);
            tasks.push(tokio::spawn(async move {
                cache
                    .get_or_embed("k", || {
                        calls.fetch_add(1, Ordering::SeqCst);
                        async {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            ok(0.25)
                        }
                    })
                    .await
                    .unwrap()
            }));
        }
        for task in tasks {
            assert_eq!(task.await.unwrap(), vec![0.25; 2]);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let stats = cache.stats();
        assert_eq!((stats.misses, stats.coalesced, stats.inflight), (1, 7, 0));
    }

    #[tokio::test(start_paused = true)]
    async fn a_failure_is_shared_but_never_cached() {
        let cache = Arc::new(cache(4, 60.0));
        let calls = Arc::new(AtomicUsize::new(0));
        // The embed sleeps, so the three callers really overlap in flight.
        let mut tasks = Vec::new();
        for _ in 0..3 {
            let cache = Arc::clone(&cache);
            let calls = Arc::clone(&calls);
            tasks.push(tokio::spawn(async move {
                cache
                    .get_or_embed("k", || {
                        calls.fetch_add(1, Ordering::SeqCst);
                        async {
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            Err(VectorError::NotConfigured("EMBEDDING_BASE_URL"))
                        }
                    })
                    .await
            }));
        }
        for task in tasks {
            assert!(task.await.unwrap().is_err());
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1, "one call for all waiters");
        assert_eq!(cache.stats().entries, 0, "the failure is not stored");
        assert_eq!(cache.stats().inflight, 0);

        // The next lookup retries.
        let retried = cache
            .get_or_embed("k", || {
                calls.fetch_add(1, Ordering::SeqCst);
                async { ok(0.75) }
            })
            .await;
        assert_eq!(retried.unwrap(), vec![0.75; 2]);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn a_cancelled_initializer_does_not_leak_an_inflight_count() {
        let cache = Arc::new(cache(4, 60.0));
        let started = Arc::new(tokio::sync::Notify::new());
        let task = {
            let cache = Arc::clone(&cache);
            let started = Arc::clone(&started);
            tokio::spawn(async move {
                cache
                    .get_or_embed("k", || async move {
                        started.notify_one();
                        tokio::time::sleep(Duration::from_secs(30)).await;
                        ok(1.0)
                    })
                    .await
            })
        };
        started.notified().await;
        task.abort();
        let _ = task.await;
        assert_eq!(cache.stats().inflight, 0);

        // The slot is still empty, so the next caller embeds again.
        let calls = AtomicUsize::new(0);
        cache
            .get_or_embed("k", || {
                calls.fetch_add(1, Ordering::SeqCst);
                async { ok(1.0) }
            })
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
