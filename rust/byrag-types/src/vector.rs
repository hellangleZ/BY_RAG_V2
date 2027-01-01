//! Vector-recall extension point.
//!
//! The memory service is lexical-only by default. A sibling crate can register a
//! [`VectorRecall`] backend (Qdrant, Jina, …) and the service will fuse its hits
//! with the FTS5 hits using reciprocal rank fusion (`k = 60`).
//!
//! Isolation is never delegated to the vector backend: the service resolves every
//! returned [`VectorHit`] against its own per-workspace SQLite index by
//! `entry_id`, then applies tenant/workspace/actor visibility filters and only
//! then fuses. A vector hit whose entry is unknown or invisible is dropped.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::contract::Metadata;
use crate::tier::{MemoryKind, Scope, Tier};

/// Reciprocal-rank-fusion constant used when merging lexical and vector ranks.
pub const RRF_K: f64 = 60.0;

/// Filters handed to a vector backend. All fields are optional; `None` means "no restriction".
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RecallFilters {
    /// Restrict to these tiers.
    pub tiers: Option<Vec<Tier>>,
    /// Restrict to these scopes.
    pub scopes: Option<Vec<Scope>>,
    /// Restrict to these memory kinds.
    pub memory_kinds: Option<Vec<MemoryKind>>,
    /// Restrict to workspace-relative path prefixes (normalized, always ending in `/`).
    pub path_prefixes: Option<Vec<String>>,
}

/// A recall query for a vector backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecallQuery {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Raw query text; the backend is responsible for embedding it.
    pub query: String,
    /// Maximum number of hits requested.
    pub top_k: usize,
    /// Server-side filters (advisory for the backend; re-checked by the service).
    pub filters: RecallFilters,
    /// Caller identity, for backends that pre-filter by owner.
    pub viewer_user_id: Option<String>,
    /// `true` when the caller may see every actor's private entries.
    pub viewer_privileged: bool,
}

/// A document handed to [`VectorRecall::upsert`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorDoc {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Entry id (primary key in the vector store).
    pub entry_id: String,
    /// Text to embed.
    pub content: String,
    /// Workspace-relative Markdown path.
    pub path: String,
    /// 1-based header line.
    pub line: u64,
    /// Entry tier.
    pub tier: Tier,
    /// Entry scope.
    pub scope: Scope,
    /// Fixed memory kind.
    pub memory_kind: MemoryKind,
    /// Owner of the entry (private tiers only).
    pub owner_user_id: Option<String>,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: String,
    /// Full entry metadata.
    pub metadata: Metadata,
}

/// A hit returned by a vector backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorHit {
    /// Entry id; the service resolves all other fields from its own index.
    pub entry_id: String,
    /// Backend-specific similarity (higher is better).
    pub score: f64,
}

/// Normalize a query text for de-duplication and caching: trim, then collapse
/// every run of whitespace into one space.
///
/// The function is idempotent, so normalizing an already normalized text
/// returns it unchanged.
pub fn normalize_query_text(query: &str) -> String {
    query.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Query embeddings computed once and shared by the lanes of one request.
///
/// Keys are [`normalize_query_text`] forms of the query, so two lanes whose
/// texts differ only in whitespace share one vector. Only vectors are shared:
/// never hits, entries or any tenant/user data. A failed embedding is recorded
/// as failed instead of being retried by every lane.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QueryVectors {
    vectors: std::collections::HashMap<String, Vec<f32>>,
    failed: std::collections::HashSet<String>,
}

impl QueryVectors {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the embedding of `query`.
    pub fn insert(&mut self, query: &str, vector: Vec<f32>) {
        self.vectors.insert(normalize_query_text(query), vector);
    }

    /// Record that embedding `query` failed; lanes fail open without retrying.
    pub fn mark_failed(&mut self, query: &str) {
        self.failed.insert(normalize_query_text(query));
    }

    /// The embedding of `query`, when it was computed.
    pub fn get(&self, query: &str) -> Option<&[f32]> {
        self.vectors
            .get(&normalize_query_text(query))
            .map(Vec::as_slice)
    }

    /// `true` when embedding `query` was attempted and failed.
    pub fn is_failed(&self, query: &str) -> bool {
        self.failed.contains(&normalize_query_text(query))
    }

    /// Number of vectors held.
    pub fn len(&self) -> usize {
        self.vectors.len()
    }

    /// `true` when no vector and no failure is recorded.
    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty() && self.failed.is_empty()
    }
}

/// Counters of a backend's query-vector cache (no keys, no text).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct QueryVectorCacheStats {
    /// Maximum number of cached vectors (`0` when the cache is disabled).
    pub capacity: usize,
    /// Time to live in seconds (`0` when the cache is disabled).
    pub ttl_s: f64,
    /// Vectors currently cached.
    pub entries: usize,
    /// Lookups answered from the cache.
    pub hits: u64,
    /// Lookups that started an embedding.
    pub misses: u64,
    /// Lookups that joined an embedding already in flight instead of starting
    /// their own.
    pub coalesced: u64,
    /// Embeddings currently in flight.
    pub inflight: usize,
}

/// Pluggable vector recall backend.
#[async_trait]
pub trait VectorRecall: Send + Sync + 'static {
    /// Return up to `query.top_k` nearest entries. Must not fail the request:
    /// on any backend error return an empty vector.
    async fn search(&self, query: &RecallQuery) -> Vec<VectorHit>;

    /// Insert or replace one document.
    async fn upsert(&self, doc: &VectorDoc);

    /// Delete documents by entry id. Ids that are unknown must be ignored.
    async fn delete(&self, ids: &[String]);

    /// Delete documents by entry id inside one tenant/workspace.
    ///
    /// Backends that store several tenants must scope the delete; the default
    /// implementation ignores the scope and delegates to [`delete`](Self::delete).
    async fn delete_scoped(&self, tenant_id: &str, workspace_id: &str, ids: &[String]) {
        let _ = (tenant_id, workspace_id);
        self.delete(ids).await;
    }

    /// Embed the distinct query texts of one request, once each.
    ///
    /// Called by the bulk retrieve endpoint before its lanes run, so that
    /// lanes sharing a query text embed it once instead of once per lane.
    /// Returns `None` when the backend cannot pre-embed (the default), in
    /// which case every lane falls back to [`search`](Self::search).
    async fn prime_query_vectors(&self, _queries: &[String]) -> Option<QueryVectors> {
        None
    }

    /// [`search`](Self::search) using the vectors of [`prime_query_vectors`](Self::prime_query_vectors).
    ///
    /// With `primed = None` this is exactly `search`. With `Some`, a query
    /// whose embedding failed is answered with no hits (fail open, no retry);
    /// a query the set does not know is searched normally.
    async fn search_primed(
        &self,
        query: &RecallQuery,
        _primed: Option<&QueryVectors>,
    ) -> Vec<VectorHit> {
        self.search(query).await
    }

    /// Delete the points of one tenant/workspace whose entry id is not in `keep_ids`.
    ///
    /// Used by an index rebuild to drop orphans left by replaced entries.
    /// Returns the number of removed points when the backend can report it.
    /// The default implementation does nothing and reports `0`.
    async fn prune_workspace(
        &self,
        tenant_id: &str,
        workspace_id: &str,
        keep_ids: &[String],
    ) -> Result<usize, String> {
        let _ = (tenant_id, workspace_id, keep_ids);
        Ok(0)
    }

    /// Counters of the backend's query-vector cache, when it has one.
    fn query_vector_cache_stats(&self) -> Option<QueryVectorCacheStats> {
        None
    }

    /// Insert or replace several documents. Must not fail the request.
    ///
    /// The default implementation calls [`upsert`](Self::upsert) per document;
    /// backends that can batch should override it.
    async fn upsert_many(&self, docs: &[VectorDoc]) {
        for doc in docs {
            self.upsert(doc).await;
        }
    }

    /// Insert or replace several documents and report the outcome.
    ///
    /// Used by callers that want to *know* whether the backend accepted the
    /// batch (an index rebuild) rather than silently continuing (a write).
    /// Backends that cannot tell keep the default, which reports success.
    async fn try_upsert_many(&self, docs: &[VectorDoc]) -> Result<usize, String> {
        self.upsert_many(docs).await;
        Ok(docs.len())
    }

    /// Backend name, used for logging and `/metrics`.
    fn name(&self) -> &'static str {
        "unnamed"
    }

    /// `false` makes the service skip this backend entirely (no query, no upsert,
    /// no delete). Lets a backend be wired in but switched off per deployment.
    fn is_enabled(&self) -> bool {
        true
    }

    /// Prepare remote state (for example create the collection) at start-up.
    ///
    /// Must not fail: an implementation logs the problem and returns, so a
    /// missing or unreachable backend never prevents the service from starting.
    async fn prepare(&self) {}
}

/// The default backend: stores nothing and recalls nothing.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopVector;

#[async_trait]
impl VectorRecall for NoopVector {
    async fn search(&self, _query: &RecallQuery) -> Vec<VectorHit> {
        Vec::new()
    }

    async fn upsert(&self, _doc: &VectorDoc) {}

    async fn delete(&self, _ids: &[String]) {}

    fn name(&self) -> &'static str {
        "noop"
    }

    fn is_enabled(&self) -> bool {
        false
    }
}

/// One element of a ranked list fed into [`rrf_fuse`].
#[derive(Debug, Clone, PartialEq)]
pub struct Ranked<T> {
    /// Identity used to merge the lists.
    pub key: String,
    /// Payload; the first list that contains a key supplies the payload.
    pub value: T,
    /// Zero-based rank inside its own list.
    pub rank: usize,
}

/// Reciprocal rank fusion of two ranked lists.
///
/// `score(key) = Σ 1 / (k + rank + 1)`; ties keep the order in which keys were
/// first seen. `limit` truncates after fusion.
pub fn rrf_fuse<T: Clone>(lists: &[Vec<Ranked<T>>], limit: usize) -> Vec<(T, f64)> {
    let mut order: Vec<String> = Vec::new();
    let mut scores: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    let mut payloads: std::collections::HashMap<String, T> = std::collections::HashMap::new();

    for list in lists {
        for item in list {
            let contribution = 1.0 / (RRF_K + item.rank as f64 + 1.0);
            if !payloads.contains_key(&item.key) {
                order.push(item.key.clone());
                payloads.insert(item.key.clone(), item.value.clone());
            }
            *scores.entry(item.key.clone()).or_insert(0.0) += contribution;
        }
    }

    let mut fused: Vec<(String, f64)> = order
        .into_iter()
        .map(|key| {
            let score = scores.get(&key).copied().unwrap_or(0.0);
            (key, score)
        })
        .collect();
    fused.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    fused
        .into_iter()
        .take(limit)
        .filter_map(|(key, score)| payloads.remove(&key).map(|value| (value, score)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranked(keys: &[&str]) -> Vec<Ranked<String>> {
        keys.iter()
            .enumerate()
            .map(|(rank, key)| Ranked {
                key: (*key).to_string(),
                value: (*key).to_string(),
                rank,
            })
            .collect()
    }

    #[tokio::test]
    async fn noop_returns_nothing() {
        let query = RecallQuery {
            tenant_id: "t".into(),
            workspace_id: "w".into(),
            query: "q".into(),
            top_k: 5,
            filters: RecallFilters::default(),
            viewer_user_id: None,
            viewer_privileged: false,
        };
        assert!(NoopVector.search(&query).await.is_empty());
        NoopVector
            .upsert(&VectorDoc {
                tenant_id: "t".into(),
                workspace_id: "w".into(),
                entry_id: "e".into(),
                content: "c".into(),
                path: "memory/2026-01-01.md".into(),
                line: 1,
                tier: Tier::Semantic,
                scope: Scope::Project,
                memory_kind: MemoryKind::SemanticFact,
                owner_user_id: None,
                created_at: "2026-01-01T00:00:00+00:00".into(),
                metadata: Metadata::new(),
            })
            .await;
        NoopVector.delete(&["e".to_string()]).await;
        assert_eq!(NoopVector.name(), "noop");
        assert!(!NoopVector.is_enabled());
    }

    #[test]
    fn query_text_normalization_is_idempotent() {
        assert_eq!(normalize_query_text("  a\t b\n c  "), "a b c");
        assert_eq!(normalize_query_text("中文  回答"), "中文 回答");
        assert_eq!(normalize_query_text("   "), "");
        let once = normalize_query_text(" a  b ");
        assert_eq!(normalize_query_text(&once), once);
    }

    #[test]
    fn primed_vectors_are_keyed_by_normalized_text() {
        let mut primed = QueryVectors::new();
        assert!(primed.is_empty());
        primed.insert("  hello   world ", vec![0.5, 0.25]);
        primed.mark_failed("boom");
        assert_eq!(primed.len(), 1);
        assert_eq!(primed.get("hello world"), Some([0.5, 0.25].as_slice()));
        assert!(!primed.is_failed("hello world"));
        assert!(primed.is_failed(" boom "));
        assert_eq!(primed.get("boom"), None);
        assert_eq!(primed.get("other"), None);
        assert!(!primed.is_failed("other"));
        assert!(!primed.is_empty());
    }

    #[tokio::test]
    async fn default_priming_pruning_and_stats_are_inert() {
        use std::sync::Arc;

        #[derive(Default)]
        struct Recorder;
        #[async_trait]
        impl VectorRecall for Recorder {
            async fn search(&self, _query: &RecallQuery) -> Vec<VectorHit> {
                vec![VectorHit {
                    entry_id: "e".into(),
                    score: 1.0,
                }]
            }
            async fn upsert(&self, _doc: &VectorDoc) {}
            async fn delete(&self, _ids: &[String]) {}
        }

        let backend: Arc<dyn VectorRecall> = Arc::new(Recorder);
        assert!(backend
            .prime_query_vectors(&["q".to_string()])
            .await
            .is_none());
        let query = RecallQuery {
            tenant_id: "t".into(),
            workspace_id: "w".into(),
            query: "q".into(),
            top_k: 5,
            filters: RecallFilters::default(),
            viewer_user_id: None,
            viewer_privileged: false,
        };
        let primed = QueryVectors::new();
        assert_eq!(backend.search_primed(&query, None).await.len(), 1);
        assert_eq!(backend.search_primed(&query, Some(&primed)).await.len(), 1);
        assert_eq!(
            backend.prune_workspace("t", "w", &["e".to_string()]).await,
            Ok(0)
        );
        assert_eq!(backend.query_vector_cache_stats(), None);
    }

    #[test]
    fn rrf_rewards_keys_present_in_both_lists() {
        let lexical = ranked(&["a", "b", "c"]);
        let vector = ranked(&["c", "d"]);
        let fused = rrf_fuse(&[lexical, vector], 10);
        let keys: Vec<&str> = fused.iter().map(|(v, _)| v.as_str()).collect();
        assert_eq!(keys[0], "c");
        assert_eq!(keys.len(), 4);
        assert!((fused[0].1 - (1.0 / 63.0 + 1.0 / 61.0)).abs() < 1e-12);
    }

    #[test]
    fn rrf_respects_limit_and_keeps_first_payload() {
        let mut lexical = ranked(&["a", "b"]);
        let mut vector = ranked(&["a"]);
        vector[0].value = "vector-a".into();
        lexical[0].value = "lexical-a".into();
        let fused = rrf_fuse(&[lexical, vector], 1);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].0, "lexical-a");
    }

    #[tokio::test]
    async fn default_scoped_delete_and_batch_upsert_delegate() {
        use std::sync::{Arc, Mutex};

        #[derive(Default)]
        struct Recorder {
            deleted: Mutex<Vec<String>>,
            upserted: Mutex<Vec<String>>,
        }
        #[async_trait]
        impl VectorRecall for Recorder {
            async fn search(&self, _query: &RecallQuery) -> Vec<VectorHit> {
                Vec::new()
            }
            async fn upsert(&self, doc: &VectorDoc) {
                self.upserted.lock().unwrap().push(doc.entry_id.clone());
            }
            async fn delete(&self, ids: &[String]) {
                self.deleted.lock().unwrap().extend(ids.iter().cloned());
            }
        }

        let recorder = Arc::new(Recorder::default());
        let backend: Arc<dyn VectorRecall> = recorder.clone();
        backend
            .delete_scoped("t", "w", &["a".into(), "b".into()])
            .await;
        assert_eq!(*recorder.deleted.lock().unwrap(), vec!["a", "b"]);

        let doc = |entry_id: &str| VectorDoc {
            tenant_id: "t".into(),
            workspace_id: "w".into(),
            entry_id: entry_id.into(),
            content: "c".into(),
            path: "memory/x.md".into(),
            line: 1,
            tier: Tier::Semantic,
            scope: Scope::Project,
            memory_kind: MemoryKind::SemanticFact,
            owner_user_id: None,
            created_at: "2026-01-01T00:00:00+00:00".into(),
            metadata: Metadata::new(),
        };
        backend.upsert_many(&[doc("x"), doc("y")]).await;
        assert_eq!(*recorder.upserted.lock().unwrap(), vec!["x", "y"]);
        assert_eq!(backend.try_upsert_many(&[doc("z")]).await, Ok(1));
        assert_eq!(*recorder.upserted.lock().unwrap(), vec!["x", "y", "z"]);
    }
}
