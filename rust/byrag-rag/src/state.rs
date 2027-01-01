//! Shared application state: one instance per process, cheap to clone behind `Arc`.

use std::sync::Arc;

use crate::auth::AuthStore;
use crate::clients::decision::DecisionClient;
use crate::clients::embedding::EmbeddingClient;
use crate::clients::llm::LlmClient;
use crate::clients::qdrant::QdrantClient;
use crate::clients::rerank::RerankClient;
use crate::config::Config;
use crate::corpus::CorpusRegistry;
use crate::error::ApiResult;
use crate::graph::neo4j::Neo4jClient;
use crate::metrics::Metrics;
use crate::rate_limit::RateLimiter;
use crate::cache_tiered::{CorpusVersions, TieredCache};
use crate::jobs::JobQueue;
use crate::tenant_corpus::TenantDataRegistry;

/// Everything a request handler needs.
pub struct AppState {
    /// Effective configuration.
    pub config: Config,
    /// Process counters.
    pub metrics: Arc<Metrics>,
    /// Tenants and users.
    pub auth: Arc<AuthStore>,
    /// Per-tenant SQLite corpora.
    pub corpus: CorpusRegistry,
    /// Answer cache.
    pub cache: TieredCache,
    /// Per-tenant rate limits.
    pub rate_limiter: RateLimiter,
    /// LLM client.
    pub llm: LlmClient,
    /// Embedding client.
    pub embedding: EmbeddingClient,
    /// Rerank client.
    pub rerank: RerankClient,
    /// Decision client.
    pub decision: DecisionClient,
    /// Vector store client.
    pub qdrant: QdrantClient,
    /// Graph client.
    pub neo4j: Neo4jClient,
    /// Shared per-tenant monotonic corpus versions (L1 + optional Redis).
    pub corpus_versions: CorpusVersions,
    /// Async job queue (local thread pool or Redis list/state hashes).
    pub jobs: JobQueue,
    /// Per-tenant data registry (per-tenant locks, file hash registry, persisted BM25 flag, files manifest).
    pub tenant_data: TenantDataRegistry,
    /// Enterprise tenant projection store (external tenants/users -> internal `Principal`).
    pub tenant_projection: Arc<crate::tenant_projection::TenantProjectionStore>,
    /// External OIDC JWT verifier (JWKS cache, asymmetric algorithms only).
    pub tenant_oidc: crate::tenant_oidc::TenantOidcVerifier,
}

impl AppState {
    /// Build the state from configuration. Opens the auth database and creates
    /// the tenant data root; no network call is made.
    pub fn new(config: Config) -> ApiResult<Arc<Self>> {
        let metrics = Metrics::shared();
        let auth = Arc::new(AuthStore::open(config.auth.clone())?);
        std::fs::create_dir_all(&config.tenant_data_root)
            .map_err(|err| crate::error::ApiError::internal("create tenant data root", err))?;
        let tenant_data = TenantDataRegistry::new(config.tenant_data_root.clone());
        let tenant_projection = Arc::new(crate::tenant_projection::TenantProjectionStore::open(
            auth.clone(),
            config.projection.workspace_isolation,
        )?);
        let tenant_oidc = crate::tenant_oidc::TenantOidcVerifier::new(config.projection.oidc_providers.clone())?;
        let cache_root = config.tenant_data_root.clone();
        Ok(Arc::new(Self {
            corpus_versions: CorpusVersions::new(cache_root),
            jobs: JobQueue::from_env(),
            cache: TieredCache::new(config.cache.ttl, config.cache.capacity, config.tenant_data_root.join("cache")),
            rate_limiter: RateLimiter::new(
                config.rate_limit.query_per_minute,
                config.rate_limit.build_per_minute,
            ),
            corpus: CorpusRegistry::new(config.tenant_data_root.clone()),
            llm: LlmClient::new(config.llm.clone(), metrics.clone())?,
            embedding: EmbeddingClient::new(config.embedding.clone())?,
            rerank: RerankClient::new(config.rerank.clone())?,
            decision: DecisionClient::new(config.decision.clone())?,
            qdrant: QdrantClient::new(config.qdrant.clone())?,
            neo4j: Neo4jClient::new(config.neo4j.clone())?,
            config,
            metrics,
            auth,
            tenant_data,
            tenant_projection,
            tenant_oidc,
        }))
    }
}

impl std::fmt::Debug for AppState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppState")
            .field("tenant_data_root", &self.config.tenant_data_root)
            .field("open_tenants", &self.corpus.open_tenants())
            .finish_non_exhaustive()
    }
}
