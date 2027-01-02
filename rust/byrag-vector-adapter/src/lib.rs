//! [`VectorRecall`](byrag_types::VectorRecall) backend backed by the Qdrant + Jina
//! vector index ([`byrag_vector::MemoryVectorIndex`]).
//!
//! The memory service owns isolation: every hit this backend returns is resolved
//! again against the service's own per-workspace index and re-filtered there. The
//! backend is therefore *advisory* and never fails a request — any upstream
//! error is logged and answered with "no hits" / "nothing written".
//!
//! Nothing in this crate fuses rankings: the service applies its own reciprocal
//! rank fusion to the lexical and vector lists. Reranking (when a reranker is
//! configured) only re-orders the vector list before it is handed back, and
//! only for the lanes where a cross-encoder pays for its latency
//! (see [`should_rerank`]).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use async_trait::async_trait;
use byrag_types::{
    QueryVectorCacheStats, QueryVectors, RecallQuery, Tier, VectorDoc, VectorHit, VectorRecall,
};
use byrag_vector::{MemoryPoint, MemoryVectorIndex, VectorConfig, VectorError, VectorQuery};

/// Backend name reported to the service (`/v1/memory/status`, `/metrics`).
pub const BACKEND_NAME: &str = "qdrant";

/// Environment variable selecting the rerank policy.
pub const ENV_RERANK_POLICY: &str = "VECTOR_RERANK_POLICY";

/// Fewer hits than this are never reranked: a cross-encoder cannot reorder a
/// result set that is almost already the answer.
pub const MIN_RERANK_HITS: usize = 3;

/// A lane asking for more than this many hits is reranked whatever its tier,
/// because the caller wants a long list and its order matters.
pub const RERANK_LARGE_TOP_K: usize = 5;

impl RerankPolicy {
    /// Every policy, in declaration order.
    pub const ALL: [RerankPolicy; 3] = [Self::All, Self::SemanticOrLarge, Self::Off];
}

/// When a lane's vector list is reranked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RerankPolicy {
    /// Every lane, whatever its tier or size (the behaviour before the policy
    /// existed).
    All,
    /// A lane that can return semantic entries (no tier filter, or a filter
    /// containing `semantic`), or a lane asking for more than
    /// [`RERANK_LARGE_TOP_K`] hits; never a set of fewer than [`MIN_RERANK_HITS`]
    /// hits. An `stm`/`preferences`-only lane with a small `top_k` is not reranked.
    #[default]
    SemanticOrLarge,
    /// Never.
    Off,
}

impl RerankPolicy {
    /// Parse a policy name; `None` for anything else (including blank).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => Some(Self::All),
            "semantic_or_large" => Some(Self::SemanticOrLarge),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    /// Read the policy through an environment lookup; an unknown value falls
    /// back to the default with a warning.
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let Some(raw) = lookup(ENV_RERANK_POLICY) else {
            return Self::default();
        };
        match Self::parse(&raw) {
            Some(policy) => policy,
            None => {
                tracing::warn!(
                    key = ENV_RERANK_POLICY,
                    "ignoring {}: expected all, semantic_or_large or off",
                    ENV_RERANK_POLICY
                );
                Self::default()
            }
        }
    }

    /// The name [`parse`](Self::parse) accepts.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::SemanticOrLarge => "semantic_or_large",
            Self::Off => "off",
        }
    }
}

/// Whether the vector list of one lane should be reranked.
///
/// Pure: it only looks at the policy, the lane's tier filter and `top_k`, and
/// the number of hits the lane got back. A reranker that is not configured is
/// handled by the caller (the index returns its input unchanged).
pub fn should_rerank(policy: RerankPolicy, query: &RecallQuery, hit_count: usize) -> bool {
    match policy {
        RerankPolicy::Off => false,
        RerankPolicy::All => true,
        RerankPolicy::SemanticOrLarge => {
            if hit_count < MIN_RERANK_HITS {
                return false;
            }
            let semantic = match &query.filters.tiers {
                None => true,
                Some(tiers) => tiers.contains(&Tier::Semantic),
            };
            semantic || query.top_k > RERANK_LARGE_TOP_K
        }
    }
}

/// A [`VectorRecall`] backend over one Qdrant collection.
#[derive(Debug, Clone)]
pub struct QdrantVectorBackend {
    index: MemoryVectorIndex,
    rerank_policy: RerankPolicy,
}

impl QdrantVectorBackend {
    /// Wrap an already configured index, with the default rerank policy.
    pub fn new(index: MemoryVectorIndex) -> Self {
        Self {
            index,
            rerank_policy: RerankPolicy::default(),
        }
    }

    /// The rerank policy in use.
    pub fn rerank_policy(&self) -> RerankPolicy {
        self.rerank_policy
    }

    /// Replace the rerank policy.
    pub fn with_rerank_policy(mut self, policy: RerankPolicy) -> Self {
        self.rerank_policy = policy;
        self
    }

    /// Search and, when the policy allows it, rerank; map onto service hits.
    async fn finish(
        &self,
        query: &RecallQuery,
        hits: Vec<byrag_vector::VectorHit>,
    ) -> Vec<VectorHit> {
        let hits = if self.index.rerank_enabled()
            && should_rerank(self.rerank_policy, query, hits.len())
        {
            self.index.rerank(&query.query, hits, None).await
        } else {
            hits
        };
        hits.into_iter()
            .filter(|hit| !hit.entry_id.trim().is_empty())
            .map(|hit| VectorHit {
                entry_id: hit.entry_id,
                score: f64::from(hit.score),
            })
            .collect()
    }

    /// Build the backend from the process environment
    /// (`QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`, `EMBEDDING_*`,
    /// `RERANK_*`, `VECTOR_DIM`, `VECTOR_RERANK_POLICY`).
    ///
    /// Fails only when `QDRANT_COLLECTION` is not a memory collection.
    pub fn from_env() -> Result<Self, VectorError> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Build the backend from an arbitrary environment lookup (used by tests).
    pub fn from_lookup<F>(lookup: F) -> Result<Self, VectorError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let policy = RerankPolicy::from_lookup(&lookup);
        Ok(
            Self::new(MemoryVectorIndex::new(VectorConfig::from_lookup(lookup))?)
                .with_rerank_policy(policy),
        )
    }

    /// The wrapped index.
    pub fn index(&self) -> &MemoryVectorIndex {
        &self.index
    }

    /// Create the collection when it does not exist yet. Never modifies an
    /// existing collection.
    pub async fn ensure_collection(&self) -> Result<(), VectorError> {
        self.index.ensure_collection().await
    }

    /// Map a service document onto a Qdrant point.
    ///
    /// `content_hash` covers the full text and the payload text is clipped by
    /// the index on write, so the returned point keeps `text` un-clipped: the
    /// embedding is computed from the whole entry.
    pub fn to_point(doc: &VectorDoc) -> MemoryPoint {
        MemoryPoint::new(
            doc.entry_id.clone(),
            doc.tenant_id.clone(),
            doc.workspace_id.clone(),
            doc.content.clone(),
        )
        .with_owner(doc.owner_user_id.clone().unwrap_or_default())
        .with_tier(doc.tier.as_str(), doc.scope.as_str())
        .with_location(doc.path.clone(), doc.line as i64)
        .with_kind(doc.memory_kind.as_str())
        .with_created_at(doc.created_at.clone())
    }

    /// Map a service recall query onto a vector query.
    pub fn to_query(query: &RecallQuery) -> VectorQuery {
        VectorQuery {
            query_text: query.query.clone(),
            tenant_id: query.tenant_id.clone(),
            workspace_id: query.workspace_id.clone(),
            top_k: query.top_k,
            tiers: query
                .filters
                .tiers
                .as_ref()
                .map(|tiers| tiers.iter().map(|tier| tier.as_str().to_string()).collect()),
            scopes: query.filters.scopes.as_ref().map(|scopes| {
                scopes
                    .iter()
                    .map(|scope| scope.as_str().to_string())
                    .collect()
            }),
            memory_kinds: query
                .filters
                .memory_kinds
                .as_ref()
                .map(|kinds| kinds.iter().map(|kind| kind.as_str().to_string()).collect()),
            path_prefixes: query.filters.path_prefixes.clone(),
            actor_user_id: query.viewer_user_id.clone(),
            actor_role: query.viewer_privileged.then(|| "admin".to_string()),
        }
    }
}

#[async_trait]
impl VectorRecall for QdrantVectorBackend {
    async fn search(&self, query: &RecallQuery) -> Vec<VectorHit> {
        self.search_primed(query, None).await
    }

    async fn prime_query_vectors(&self, queries: &[String]) -> Option<QueryVectors> {
        if !self.index.enabled() {
            return None;
        }
        let mut primed = QueryVectors::new();
        for (query, result) in self.index.embed_queries(queries).await {
            match result {
                Ok(vector) => primed.insert(&query, vector),
                Err(error) => {
                    tracing::warn!(error = %error, "priming a query embedding failed; lanes fail open");
                    primed.mark_failed(&query);
                }
            }
        }
        Some(primed)
    }

    async fn search_primed(
        &self,
        query: &RecallQuery,
        primed: Option<&QueryVectors>,
    ) -> Vec<VectorHit> {
        if !self.index.enabled() {
            return Vec::new();
        }
        // `search`, `search_with_vector` and `rerank` already fail open; this
        // only re-orders the vector list and never changes which entries it
        // contains.
        let hits = match primed.and_then(|primed| primed.get(&query.query)) {
            Some(vector) => {
                self.index
                    .search_with_vector(Self::to_query(query), vector)
                    .await
            }
            // Primed, but this lane's embedding failed: fail open without a
            // second embedding call.
            None if primed.is_some_and(|primed| primed.is_failed(&query.query)) => Vec::new(),
            None => self.index.search(Self::to_query(query)).await,
        };
        self.finish(query, hits).await
    }

    async fn prune_workspace(
        &self,
        tenant_id: &str,
        workspace_id: &str,
        keep_ids: &[String],
    ) -> Result<usize, String> {
        self.index
            .prune_workspace(tenant_id, workspace_id, keep_ids)
            .await
            .map_err(|error| error.to_string())
    }

    fn query_vector_cache_stats(&self) -> Option<QueryVectorCacheStats> {
        let stats = self.index.query_vector_cache_stats();
        Some(QueryVectorCacheStats {
            capacity: stats.capacity,
            ttl_s: stats.ttl_s,
            entries: stats.entries,
            hits: stats.hits,
            misses: stats.misses,
            coalesced: stats.coalesced,
            inflight: stats.inflight,
        })
    }

    async fn upsert(&self, doc: &VectorDoc) {
        self.upsert_many(std::slice::from_ref(doc)).await;
    }

    async fn upsert_many(&self, docs: &[VectorDoc]) {
        if docs.is_empty() || !self.index.enabled() {
            return;
        }
        let points: Vec<MemoryPoint> = docs.iter().map(Self::to_point).collect();
        match self.index.upsert(points).await {
            Ok(_) => {}
            Err(error) => tracing::warn!(error = %error, "vector upsert failed; continuing"),
        }
    }

    async fn try_upsert_many(&self, docs: &[VectorDoc]) -> Result<usize, String> {
        if docs.is_empty() || !self.index.enabled() {
            return Ok(0);
        }
        let points: Vec<MemoryPoint> = docs.iter().map(Self::to_point).collect();
        self.index
            .upsert(points)
            .await
            .map_err(|error| error.to_string())
    }

    async fn delete(&self, ids: &[String]) {
        // The trait's unscoped delete cannot be made tenant-safe here: this
        // backend stores several tenants in one collection. Callers must use
        // `delete_scoped`. A leftover point is harmless because the service
        // drops every hit it cannot resolve in its own workspace index.
        if !ids.is_empty() {
            tracing::warn!(
                ids = ids.len(),
                "ignoring unscoped vector delete; use delete_scoped(tenant, workspace, ids)"
            );
        }
    }

    async fn delete_scoped(&self, tenant_id: &str, workspace_id: &str, ids: &[String]) {
        if ids.is_empty() {
            return;
        }
        if let Err(error) = self.index.delete_many(tenant_id, workspace_id, ids).await {
            tracing::warn!(error = %error, "vector delete failed; continuing");
        }
    }

    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn is_enabled(&self) -> bool {
        self.index.enabled()
    }

    async fn prepare(&self) {
        if !self.index.enabled() {
            return;
        }
        if let Err(error) = self.index.ensure_collection().await {
            tracing::warn!(error = %error, "vector collection check failed; continuing");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use byrag_types::{MemoryKind, Metadata, Scope, Tier};
    use byrag_vector::content_hash;

    fn doc() -> VectorDoc {
        VectorDoc {
            tenant_id: "tenant-1".into(),
            workspace_id: "workspace-1".into(),
            entry_id: "entry-1".into(),
            content: "用户偏好使用中文回答".into(),
            path: "stm/alice/c1.md".into(),
            line: 7,
            tier: Tier::Stm,
            scope: Scope::User,
            memory_kind: MemoryKind::StmSummary,
            owner_user_id: Some("alice".into()),
            created_at: "2026-01-01T00:00:00+00:00".into(),
            metadata: Metadata::new(),
        }
    }

    #[test]
    fn point_carries_every_contract_field() {
        let point = QdrantVectorBackend::to_point(&doc());
        assert_eq!(point.entry_id, "entry-1");
        assert_eq!(point.amf_tenant_id, "tenant-1");
        assert_eq!(point.amf_workspace_id, "workspace-1");
        assert_eq!(point.owner_user_id, "alice");
        assert_eq!(point.tier, "stm");
        assert_eq!(point.scope, "user");
        assert_eq!(point.memory_kind, "stm_summary");
        assert_eq!(point.path, "stm/alice/c1.md");
        assert_eq!(point.line, 7);
        assert_eq!(point.created_at, "2026-01-01T00:00:00+00:00");
        assert_eq!(point.text, "用户偏好使用中文回答");
        assert_eq!(point.content_hash, content_hash("用户偏好使用中文回答"));
    }

    #[test]
    fn point_owner_defaults_to_empty_and_normalization_clips_text() {
        let long = "记".repeat(byrag_vector::MAX_PAYLOAD_TEXT_CHARS + 25);
        let doc = VectorDoc {
            owner_user_id: None,
            content: long.clone(),
            ..doc()
        };
        let point = QdrantVectorBackend::to_point(&doc);
        assert_eq!(point.owner_user_id, "");
        let normalized = point.normalized();
        assert_eq!(
            normalized.text.chars().count(),
            byrag_vector::MAX_PAYLOAD_TEXT_CHARS
        );
        assert_eq!(normalized.content_hash, content_hash(&long));
    }

    #[test]
    fn query_maps_filters_actor_and_top_k() {
        let query = RecallQuery {
            tenant_id: "tenant-1".into(),
            workspace_id: "workspace-1".into(),
            query: "中文回答".into(),
            top_k: 12,
            filters: byrag_types::RecallFilters {
                tiers: Some(vec![Tier::Semantic, Tier::Stm]),
                scopes: Some(vec![Scope::Project]),
                memory_kinds: Some(vec![MemoryKind::SemanticFact]),
                path_prefixes: Some(vec!["memory/".into()]),
            },
            viewer_user_id: Some("alice".into()),
            viewer_privileged: false,
        };
        let mapped = QdrantVectorBackend::to_query(&query);
        assert_eq!(mapped.query_text, "中文回答");
        assert_eq!(mapped.tenant_id, "tenant-1");
        assert_eq!(mapped.workspace_id, "workspace-1");
        assert_eq!(mapped.top_k, 12);
        assert_eq!(
            mapped.tiers.as_deref(),
            Some(["semantic".to_string(), "stm".to_string()].as_slice())
        );
        assert_eq!(
            mapped.scopes.as_deref(),
            Some(["project".to_string()].as_slice())
        );
        assert_eq!(
            mapped.memory_kinds.as_deref(),
            Some(["semantic_fact".to_string()].as_slice())
        );
        assert_eq!(
            mapped.path_prefixes.as_deref(),
            Some(["memory/".to_string()].as_slice())
        );
        assert_eq!(mapped.actor_user_id.as_deref(), Some("alice"));
        assert_eq!(mapped.actor_role, None);

        let admin = RecallQuery {
            viewer_privileged: true,
            ..query
        };
        assert_eq!(
            QdrantVectorBackend::to_query(&admin).actor_role.as_deref(),
            Some("admin")
        );
    }

    #[test]
    fn absent_filters_stay_absent() {
        let query = RecallQuery {
            tenant_id: "t".into(),
            workspace_id: "w".into(),
            query: "q".into(),
            top_k: 5,
            filters: byrag_types::RecallFilters::default(),
            viewer_user_id: None,
            viewer_privileged: false,
        };
        let mapped = QdrantVectorBackend::to_query(&query);
        assert!(mapped.tiers.is_none());
        assert!(mapped.scopes.is_none());
        assert!(mapped.memory_kinds.is_none());
        assert!(mapped.path_prefixes.is_none());
    }

    fn lane(tiers: Option<Vec<Tier>>, top_k: usize) -> RecallQuery {
        RecallQuery {
            tenant_id: "t".into(),
            workspace_id: "w".into(),
            query: "q".into(),
            top_k,
            filters: byrag_types::RecallFilters {
                tiers,
                ..byrag_types::RecallFilters::default()
            },
            viewer_user_id: None,
            viewer_privileged: false,
        }
    }

    #[test]
    fn policy_names_parse_and_fall_back() {
        assert_eq!(RerankPolicy::parse("all"), Some(RerankPolicy::All));
        assert_eq!(
            RerankPolicy::parse(" Semantic_Or_Large "),
            Some(RerankPolicy::SemanticOrLarge)
        );
        assert_eq!(RerankPolicy::parse("OFF"), Some(RerankPolicy::Off));
        assert_eq!(RerankPolicy::parse(""), None);
        assert_eq!(RerankPolicy::parse("sometimes"), None);
        assert_eq!(RerankPolicy::default(), RerankPolicy::SemanticOrLarge);
        for policy in RerankPolicy::ALL {
            assert_eq!(RerankPolicy::parse(policy.as_str()), Some(policy));
        }

        assert_eq!(
            RerankPolicy::from_lookup(|_| None),
            RerankPolicy::SemanticOrLarge
        );
        assert_eq!(
            RerankPolicy::from_lookup(|key| (key == ENV_RERANK_POLICY).then(|| "off".to_string())),
            RerankPolicy::Off
        );
        assert_eq!(
            RerankPolicy::from_lookup(|key| (key == ENV_RERANK_POLICY).then(|| "nope".to_string())),
            RerankPolicy::SemanticOrLarge
        );
    }

    #[test]
    fn semantic_or_large_reranks_semantic_and_large_lanes_only() {
        let policy = RerankPolicy::SemanticOrLarge;
        // No tier filter: semantic entries can be returned.
        assert!(should_rerank(policy, &lane(None, 5), 5));
        assert!(should_rerank(
            policy,
            &lane(Some(vec![Tier::Semantic]), 5),
            5
        ));
        assert!(should_rerank(
            policy,
            &lane(Some(vec![Tier::Stm, Tier::Semantic]), 5),
            5
        ));
        // A graph-only lane with a small top_k is not worth a cross-encoder.
        assert!(!should_rerank(
            policy,
            &lane(Some(vec![Tier::Preferences]), 5),
            5
        ));
        assert!(!should_rerank(policy, &lane(Some(vec![Tier::Stm]), 5), 5));
        // A large request is reranked whatever the tier.
        assert!(should_rerank(
            policy,
            &lane(Some(vec![Tier::Preferences]), 6),
            5
        ));
        assert!(should_rerank(policy, &lane(Some(vec![Tier::Stm]), 100), 5));
        // Tiny result sets never are.
        for hits in 0..MIN_RERANK_HITS {
            assert!(!should_rerank(policy, &lane(None, 50), hits), "{hits}");
        }
    }

    #[test]
    fn all_and_off_ignore_tier_size_and_hit_count() {
        for (policy, expected) in [(RerankPolicy::All, true), (RerankPolicy::Off, false)] {
            for tiers in [
                None,
                Some(vec![Tier::Semantic]),
                Some(vec![Tier::Preferences]),
                Some(vec![Tier::Stm]),
            ] {
                for top_k in [1, 5, 50] {
                    for hits in [0, 1, 2, 10] {
                        assert_eq!(
                            should_rerank(policy, &lane(tiers.clone(), top_k), hits),
                            expected,
                            "{policy:?} {tiers:?} {top_k} {hits}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_lookup_reads_the_policy_variable() {
        let backend = QdrantVectorBackend::from_lookup(|key| {
            (key == ENV_RERANK_POLICY).then(|| "all".to_string())
        })
        .expect("default collection");
        assert_eq!(backend.rerank_policy(), RerankPolicy::All);
        assert_eq!(
            QdrantVectorBackend::from_lookup(|_| None)
                .expect("default collection")
                .rerank_policy(),
            RerankPolicy::SemanticOrLarge
        );
    }

    #[test]
    fn an_unconfigured_backend_is_disabled() {
        let backend = QdrantVectorBackend::from_lookup(|_| None).expect("default collection");
        assert!(!backend.is_enabled());
        assert_eq!(backend.name(), BACKEND_NAME);
    }

    #[test]
    fn a_foreign_collection_is_rejected() {
        let error = QdrantVectorBackend::from_lookup(|key| {
            (key == "QDRANT_COLLECTION").then(|| "byrag_documents".to_string())
        })
        .expect_err("reserved collection");
        assert!(
            matches!(error, VectorError::InvalidCollection { .. }),
            "{error}"
        );
    }
}
