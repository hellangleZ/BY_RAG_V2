//! Runtime configuration of the memory service.
//!
//! Everything is explicit in [`MemoryConfig`]; [`MemoryConfig::from_env`] is the
//! only place that reads the environment. Secrets are never logged: the manual
//! `Debug` impl redacts the API key.

use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use byrag_types::{NoopVector, VectorRecall};

/// Environment variables consulted for the service key, in priority order.
pub const ENV_API_KEYS: [&str; 3] = [
    "BYRAG_MEMORY_SERVICE_API_KEY",
    "MEMORY_SERVICE_API_KEY",
    "AGENT_MEMORY_SERVICE_API_KEY",
];
/// Comma separated tenant allow-list, or `*`.
pub const ENV_ALLOWED_TENANTS: &str = "BYRAG_MEMORY_ALLOWED_TENANTS";
/// Root of the per-tenant/workspace storage layout.
pub const ENV_DATA_ROOT: &str = "TENANT_DATA_ROOT";
/// `host:port` the binary binds to.
pub const ENV_BIND: &str = "BYRAG_MEMORY_BIND";
/// Number of SQLite connections kept per workspace.
pub const ENV_POOL_SIZE: &str = "BYRAG_MEMORY_INDEX_POOL_SIZE";
/// Default storage root when [`ENV_DATA_ROOT`] is unset.
pub const DEFAULT_DATA_ROOT: &str = "./tenant_data";
/// Default bind address when [`ENV_BIND`] is unset.
pub const DEFAULT_BIND: &str = "127.0.0.1:8080";
/// Default number of SQLite connections per workspace.
pub const DEFAULT_POOL_SIZE: usize = 4;
/// Default snippet width in characters.
pub const DEFAULT_SNIPPET_CHARS: usize = 200;

/// Which tenants may use this service instance.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum TenantAllowList {
    /// Every tenant is allowed (`BYRAG_MEMORY_ALLOWED_TENANTS=*`).
    All,
    /// Only these tenant ids (exact match, case sensitive).
    Only(BTreeSet<String>),
    /// Nothing is allowed (unset / empty configuration). Fails closed.
    #[default]
    None,
}

impl TenantAllowList {
    /// Parse the raw environment value.
    ///
    /// `*` allows everything; an empty or whitespace-only value allows nothing;
    /// otherwise the value is split on commas and each entry trimmed.
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed == "*" {
            return TenantAllowList::All;
        }
        let tenants: BTreeSet<String> = trimmed
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect();
        if tenants.is_empty() {
            TenantAllowList::None
        } else {
            TenantAllowList::Only(tenants)
        }
    }

    /// `true` when `tenant_id` may use the service.
    pub fn allows(&self, tenant_id: &str) -> bool {
        match self {
            TenantAllowList::All => true,
            TenantAllowList::Only(tenants) => tenants.contains(tenant_id),
            TenantAllowList::None => false,
        }
    }

    /// `true` when at least one tenant can use the service.
    pub fn is_configured(&self) -> bool {
        !matches!(self, TenantAllowList::None)
    }
}

/// Configuration of one [`crate::MemoryService`] instance.
#[derive(Clone)]
pub struct MemoryConfig {
    /// Root of `<tenant>/<workspace>/…` storage.
    pub data_root: PathBuf,
    /// Service key expected in `x-agent-memory-service-key`. `None` disables all
    /// memory endpoints with `503`.
    pub api_key: Option<String>,
    /// Tenant allow-list.
    pub allowed_tenants: TenantAllowList,
    /// SQLite connections kept open per workspace (readers + writer).
    pub index_pool_size: usize,
    /// Optional vector recall backend; defaults to [`NoopVector`].
    pub vector: Arc<dyn VectorRecall>,
    /// Snippet width in characters.
    pub snippet_chars: usize,
}

impl MemoryConfig {
    /// Configuration for tests and embedded use: explicit root, key and allow-list.
    pub fn new(
        data_root: impl Into<PathBuf>,
        api_key: Option<String>,
        allowed_tenants: TenantAllowList,
    ) -> Self {
        Self {
            data_root: data_root.into(),
            api_key: api_key.filter(|key| !key.trim().is_empty()),
            allowed_tenants,
            index_pool_size: DEFAULT_POOL_SIZE,
            vector: Arc::new(NoopVector),
            snippet_chars: DEFAULT_SNIPPET_CHARS,
        }
    }

    /// Read the configuration from the process environment.
    pub fn from_env() -> Self {
        let api_key = ENV_API_KEYS
            .iter()
            .find_map(|name| std::env::var(name).ok())
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        let allowed_tenants =
            TenantAllowList::parse(&std::env::var(ENV_ALLOWED_TENANTS).unwrap_or_default());
        let data_root = std::env::var(ENV_DATA_ROOT)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_DATA_ROOT));
        let index_pool_size = std::env::var(ENV_POOL_SIZE)
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .map(|size| size.clamp(1, 32))
            .unwrap_or(DEFAULT_POOL_SIZE);

        Self {
            data_root,
            api_key,
            allowed_tenants,
            index_pool_size,
            vector: Arc::new(NoopVector),
            snippet_chars: DEFAULT_SNIPPET_CHARS,
        }
    }

    /// Replace the vector recall backend.
    pub fn with_vector(mut self, backend: Arc<dyn VectorRecall>) -> Self {
        self.vector = backend;
        self
    }

    /// Install the Qdrant/Jina vector backend described by the environment
    /// (`QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`, `EMBEDDING_*`,
    /// `RERANK_*`, `VECTOR_DIM`, `QUERY_VECTOR_CACHE_*`, `VECTOR_RERANK_POLICY`),
    /// replacing any backend set before.
    ///
    /// The backend is installed only when Qdrant **and** the embedding endpoint
    /// are configured; otherwise (or when the collection name is rejected) the
    /// configuration keeps its current backend, which is [`NoopVector`] unless
    /// one was set explicitly. Secrets are never logged.
    pub fn with_env_vector(self) -> Self {
        match byrag_vector_adapter::QdrantVectorBackend::from_env() {
            Ok(backend) if backend.is_enabled() => {
                tracing::info!(
                    collection = backend.index().collection(),
                    rerank = backend.index().rerank_enabled(),
                    "vector backend enabled"
                );
                self.with_vector(Arc::new(backend))
            }
            Ok(_) => {
                tracing::info!(
                    "vector backend not configured (QDRANT_URL / EMBEDDING_BASE_URL); using {}",
                    self.vector.name()
                );
                self
            }
            Err(error) => {
                tracing::warn!(error = %error, "vector backend rejected; using {}", self.vector.name());
                self
            }
        }
    }

    /// [`from_env`](Self::from_env) + [`with_env_vector`](Self::with_env_vector),
    /// followed by a best-effort `prepare` of the backend (creating the
    /// collection when it does not exist). A failure is logged, never fatal.
    pub async fn from_env_with_vector() -> Self {
        let config = Self::from_env().with_env_vector();
        config.vector.prepare().await;
        config
    }

    /// Bind address for the binary.
    pub fn bind_addr() -> String {
        std::env::var(ENV_BIND)
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| DEFAULT_BIND.to_string())
    }
}

impl fmt::Debug for MemoryConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryConfig")
            .field("data_root", &self.data_root)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("allowed_tenants", &self.allowed_tenants)
            .field("index_pool_size", &self.index_pool_size)
            .field("vector", &self.vector.name())
            .field("snippet_chars", &self.snippet_chars)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allow_list_parses_star_list_and_empty() {
        assert_eq!(TenantAllowList::parse("*"), TenantAllowList::All);
        assert!(TenantAllowList::parse("*").allows("anything"));

        let list = TenantAllowList::parse(" tenant-a , tenant-b ,, ");
        assert!(list.allows("tenant-a"));
        assert!(list.allows("tenant-b"));
        assert!(!list.allows("tenant-c"));
        assert!(!list.allows("Tenant-A"));
        assert!(list.is_configured());

        let none = TenantAllowList::parse("   ");
        assert_eq!(none, TenantAllowList::None);
        assert!(!none.allows("tenant-a"));
        assert!(!none.is_configured());
        assert_eq!(TenantAllowList::default(), TenantAllowList::None);
    }

    #[test]
    fn blank_api_key_is_treated_as_unset() {
        let config = MemoryConfig::new(
            "/tmp/x",
            Some("   ".to_string()),
            TenantAllowList::parse("*"),
        );
        assert!(config.api_key.is_none());
    }

    #[test]
    fn debug_never_prints_the_key() {
        let config = MemoryConfig::new(
            "/tmp/x",
            Some("super-secret-value".to_string()),
            TenantAllowList::parse("*"),
        );
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("super-secret-value"));
        assert!(rendered.contains("<redacted>"));
    }
}
