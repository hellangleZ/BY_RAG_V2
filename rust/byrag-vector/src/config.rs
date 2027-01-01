//! Environment-derived configuration.
//!
//! Every variable is optional. [`VectorConfig::from_env`] never fails: invalid
//! values fall back to defaults with a `tracing::warn`, and a service without a
//! base URL is simply "not configured" (see
//! [`MemoryVectorIndex::enabled`](crate::MemoryVectorIndex::enabled)).
//!
//! ## Timeouts
//!
//! The recall path is bounded for a sub-second budget; the write path keeps a
//! generous budget. `EMBEDDING_TIMEOUT` and `QDRANT_TIMEOUT` are the legacy
//! single knobs: when set they apply to both paths, so an existing deployment
//! keeps its behaviour until it sets the path-specific variables.
//!
//! | Variable | Default | Applies to |
//! |---|---|---|
//! | `EMBEDDING_QUERY_TIMEOUT` | 2.4 s | embedding a search query |
//! | `EMBEDDING_WRITE_TIMEOUT` | 45 s | embedding entries on write / rebuild |
//! | `EMBEDDING_TIMEOUT` | — | legacy: both of the above |
//! | `QDRANT_TIMEOUT` | 2.4 s | the Qdrant search request |
//! | `QDRANT_WRITE_TIMEOUT` | 30 s | collection check, upsert, delete |
//!
//! ## Query-vector cache
//!
//! | Variable | Default | Meaning |
//! |---|---|---|
//! | `QUERY_VECTOR_CACHE_CAPACITY` | 256 | cached query vectors (`0` disables) |
//! | `QUERY_VECTOR_CACHE_TTL_S` | 60 | seconds a vector stays valid (`0` disables) |

use std::fmt;
use std::time::Duration;

use crate::error::VectorError;

/// Default embedding model.
pub const DEFAULT_EMBEDDING_MODEL: &str = "jinaai/jina-embeddings-v5-omni-small";
/// Default reranker model.
pub const DEFAULT_RERANK_MODEL: &str = "jinaai/jina-reranker-v3.5";
/// Default Qdrant collection for AMF memory entries.
pub const DEFAULT_COLLECTION: &str = "byrag_amf_memory";
/// Default embedding dimension.
pub const DEFAULT_VECTOR_DIM: usize = 1024;
/// Default embedding request timeout for entry writes, in seconds.
pub const DEFAULT_EMBEDDING_WRITE_TIMEOUT_SECS: f64 = 45.0;
/// Default embedding request timeout for search queries, in seconds.
pub const DEFAULT_EMBEDDING_QUERY_TIMEOUT_SECS: f64 = 2.4;
/// Default rerank request timeout, in seconds.
pub const DEFAULT_RERANK_TIMEOUT_SECS: f64 = 15.0;
/// Default Qdrant search request timeout, in seconds.
pub const DEFAULT_QDRANT_TIMEOUT_SECS: f64 = 2.4;
/// Default Qdrant write request timeout (collection, upsert, delete), in seconds.
pub const DEFAULT_QDRANT_WRITE_TIMEOUT_SECS: f64 = 30.0;
/// Default number of cached query vectors.
pub const DEFAULT_QUERY_VECTOR_CACHE_CAPACITY: usize = 256;
/// Default lifetime of a cached query vector, in seconds (`0` disables the cache).
pub const DEFAULT_QUERY_VECTOR_CACHE_TTL_SECS: f64 = 60.0;
/// Default number of texts sent per embedding request.
pub const DEFAULT_EMBEDDING_BATCH_SIZE: usize = 64;
/// Default cap on concurrent `/embeddings` requests in flight to the embedding
/// service (per `MemoryVectorIndex` instance). The upstream Jina service serializes
/// calls behind one lock, so 4 avoids unbounded queueing; overridable via
/// `EMBEDDING_MAX_WORKERS` / `EMBEDDING_MAX_CONCURRENCY` or `with_max_concurrency`.
pub const DEFAULT_EMBEDDING_MAX_CONCURRENCY: usize = 4;
/// Default coalescing window (ms) that merges concurrent single-query embedding
/// misses into ONE batched `/embeddings` request (`EMBEDDING_COALESCE_WINDOW_MS`,
/// `0` disables coalescing).
pub const DEFAULT_EMBEDDING_COALESCE_WINDOW_MS: u64 = 8;
/// Default maximum number of query texts merged into one batched request
/// (`EMBEDDING_COALESCE_MAX_BATCH`). Matches the upstream server's 16-text GPU batch.
pub const DEFAULT_EMBEDDING_COALESCE_MAX_BATCH: usize = 16;
/// Required prefix of every memory collection name.
pub const COLLECTION_PREFIX: &str = "byrag_";
/// Collections owned by other subsystems; the memory index must never touch them.
pub const RESERVED_COLLECTIONS: [&str; 5] = [
    "byrag_documents",
    "byrag_questions",
    "byrag_cicd_code",
    "byrag_cicd_failures",
    "byrag_cicd_incidents",
];

const MAX_COLLECTION_NAME_CHARS: usize = 128;
const MAX_VECTOR_DIM: usize = 65_536;
const MAX_BATCH_SIZE: usize = 2_048;
const MAX_QUERY_VECTOR_CACHE_CAPACITY: usize = 65_536;
const MAX_QUERY_VECTOR_CACHE_TTL_SECS: f64 = 86_400.0;

/// Reject collection names that are not memory collections.
///
/// A name must start with `byrag_`, contain only `[A-Za-z0-9_-]`, and must not
/// be one of [`RESERVED_COLLECTIONS`]. The character rule also keeps the name
/// safe to interpolate into a URL path.
pub fn validate_collection(name: &str) -> Result<(), VectorError> {
    let reject = |reason| {
        Err(VectorError::InvalidCollection {
            name: name.to_string(),
            reason,
        })
    };
    if !name.starts_with(COLLECTION_PREFIX) {
        return reject("memory collections must start with `byrag_`");
    }
    if RESERVED_COLLECTIONS.contains(&name) {
        return reject("this collection belongs to another subsystem");
    }
    if name.len() > MAX_COLLECTION_NAME_CHARS
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return reject("only ASCII letters, digits, `_` and `-` are allowed");
    }
    Ok(())
}

/// OpenAI-compatible embedding endpoint settings.
#[derive(Clone)]
pub struct EmbeddingConfig {
    /// Base URL; the client posts to `<base>/embeddings`.
    pub base_url: Option<String>,
    /// Bearer token, sent only when set.
    pub api_key: Option<String>,
    /// Model name sent with every request.
    pub model: String,
    /// Per-request timeout when embedding a search query.
    pub query_timeout: Duration,
    /// Per-request timeout when embedding entries for a write or rebuild.
    pub write_timeout: Duration,
    /// Prefix prepended to query texts (not already carrying it).
    pub query_prefix: String,
    /// Maximum number of texts per embedding request.
    pub batch_size: usize,
    /// Maximum concurrent `/embeddings` requests in flight across ALL callers
    /// of one index instance (default `4`, overridable via `EMBEDDING_MAX_WORKERS`
    /// or `EMBEDDING_MAX_CONCURRENCY`).
    pub max_concurrency: usize,
    /// Window in milliseconds used to merge concurrent query-miss requests into
    /// one batched `/embeddings` call (default `8` ms; `0` disables batching).
    pub coalesce_window: std::time::Duration,
    /// Maximum number of texts merged into one coalesced batch (default `16`).
    pub coalesce_max_batch: usize,
}

impl EmbeddingConfig {
    /// Whether an embedding endpoint is available.
    pub fn is_configured(&self) -> bool {
        self.base_url.is_some()
    }
}

impl fmt::Debug for EmbeddingConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &Redacted(&self.api_key))
            .field("model", &self.model)
            .field("query_timeout", &self.query_timeout)
            .field("write_timeout", &self.write_timeout)
            .field("query_prefix", &self.query_prefix)
            .field("batch_size", &self.batch_size)
            .field("max_concurrency", &self.max_concurrency)
            .field("coalesce_window", &self.coalesce_window)
            .field("coalesce_max_batch", &self.coalesce_max_batch)
            .finish()
    }
}

/// Cross-encoder reranker settings.
#[derive(Clone)]
pub struct RerankConfig {
    /// Base URL; the client posts to `<base>/rerank`.
    pub base_url: Option<String>,
    /// Bearer token, sent only when set.
    pub api_key: Option<String>,
    /// Model name sent with every request.
    pub model: String,
    /// Per-request timeout.
    pub timeout: Duration,
}

impl RerankConfig {
    /// Whether a reranker endpoint is available.
    pub fn is_configured(&self) -> bool {
        self.base_url.is_some()
    }
}

impl fmt::Debug for RerankConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RerankConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &Redacted(&self.api_key))
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Qdrant connection settings.
#[derive(Clone)]
pub struct QdrantConfig {
    /// Base URL, either a direct Qdrant root or a proxy path containing `/qdrant`.
    pub base_url: Option<String>,
    /// API key, sent only when set.
    pub api_key: Option<String>,
    /// Memory collection name; see [`validate_collection`].
    pub collection: String,
    /// Per-request timeout of the search request.
    pub timeout: Duration,
    /// Per-request timeout of collection checks, upserts and deletes.
    pub write_timeout: Duration,
    /// Expected embedding dimension.
    pub vector_dim: usize,
}

impl QdrantConfig {
    /// Whether a Qdrant endpoint is available.
    pub fn is_configured(&self) -> bool {
        self.base_url.is_some()
    }

    /// Whether the URL routes through the `/qdrant` proxy path.
    ///
    /// The proxy expects `Authorization: Bearer <key>`; a direct Qdrant server
    /// expects `api-key: <key>`. Only the path is inspected, so a host named
    /// `qdrant.example.com` is still treated as a direct server.
    pub fn uses_proxy_path(&self) -> bool {
        self.base_url
            .as_deref()
            .and_then(|url| reqwest::Url::parse(url).ok())
            .and_then(|url| {
                url.path_segments()
                    .map(|segs| segs.into_iter().any(|s| s == "qdrant"))
            })
            .unwrap_or(false)
    }

    /// The auth header for this endpoint, or `None` when no key is configured.
    pub fn auth_header(&self) -> Option<(&'static str, String)> {
        let key = self.api_key.as_deref()?;
        if self.uses_proxy_path() {
            Some(("authorization", format!("Bearer {key}")))
        } else {
            Some(("api-key", key.to_string()))
        }
    }
}

impl fmt::Debug for QdrantConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QdrantConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &Redacted(&self.api_key))
            .field("collection", &self.collection)
            .field("timeout", &self.timeout)
            .field("write_timeout", &self.write_timeout)
            .field("vector_dim", &self.vector_dim)
            .finish()
    }
}

/// Bounds of the query-vector cache. A capacity or TTL of zero disables it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryVectorCacheConfig {
    /// Maximum number of cached vectors.
    pub capacity: usize,
    /// How long a cached vector stays valid.
    pub ttl: Duration,
}

impl QueryVectorCacheConfig {
    /// Whether vectors are cached at all.
    pub fn is_enabled(&self) -> bool {
        self.capacity > 0 && !self.ttl.is_zero()
    }
}

impl Default for QueryVectorCacheConfig {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_QUERY_VECTOR_CACHE_CAPACITY,
            ttl: Duration::from_secs_f64(DEFAULT_QUERY_VECTOR_CACHE_TTL_SECS),
        }
    }
}

/// Full configuration of the vector recall slice.
#[derive(Clone, Debug)]
pub struct VectorConfig {
    /// Embedding endpoint.
    pub embedding: EmbeddingConfig,
    /// Reranker endpoint.
    pub rerank: RerankConfig,
    /// Qdrant endpoint.
    pub qdrant: QdrantConfig,
    /// Query-vector cache bounds.
    pub query_cache: QueryVectorCacheConfig,
}

impl VectorConfig {
    /// Read configuration from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Read configuration through an arbitrary lookup (used by tests).
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        Self {
            embedding: EmbeddingConfig {
                base_url: base_url(&lookup, "EMBEDDING_BASE_URL"),
                api_key: secret(&lookup, "EMBEDDING_API_KEY"),
                model: text(&lookup, "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
                query_timeout: seconds_with_legacy(
                    &lookup,
                    "EMBEDDING_QUERY_TIMEOUT",
                    "EMBEDDING_TIMEOUT",
                    DEFAULT_EMBEDDING_QUERY_TIMEOUT_SECS,
                ),
                write_timeout: seconds_with_legacy(
                    &lookup,
                    "EMBEDDING_WRITE_TIMEOUT",
                    "EMBEDDING_TIMEOUT",
                    DEFAULT_EMBEDDING_WRITE_TIMEOUT_SECS,
                ),
                query_prefix: lookup("EMBEDDING_QUERY_PREFIX").unwrap_or_default(),
                batch_size: number(
                    &lookup,
                    "EMBEDDING_BATCH_SIZE",
                    DEFAULT_EMBEDDING_BATCH_SIZE,
                    1,
                    MAX_BATCH_SIZE,
                ),
                max_concurrency: lookup("EMBEDDING_MAX_WORKERS")
                    .or_else(|| lookup("EMBEDDING_MAX_CONCURRENCY"))
                    .and_then(|raw| raw.trim().parse::<usize>().ok())
                    .unwrap_or(DEFAULT_EMBEDDING_MAX_CONCURRENCY)
                    .clamp(1, 64),
                coalesce_window: std::time::Duration::from_millis(
                    lookup("EMBEDDING_COALESCE_WINDOW_MS")
                        .and_then(|raw| raw.trim().parse::<u64>().ok())
                        .unwrap_or(DEFAULT_EMBEDDING_COALESCE_WINDOW_MS)
                        .min(1_000),
                ),
                coalesce_max_batch: lookup("EMBEDDING_COALESCE_MAX_BATCH")
                    .and_then(|raw| raw.trim().parse::<usize>().ok())
                    .unwrap_or(DEFAULT_EMBEDDING_COALESCE_MAX_BATCH)
                    .clamp(1, MAX_BATCH_SIZE),
            },
            rerank: RerankConfig {
                base_url: base_url(&lookup, "RERANK_BASE_URL"),
                api_key: secret(&lookup, "RERANK_API_KEY"),
                model: text(&lookup, "RERANK_MODEL", DEFAULT_RERANK_MODEL),
                timeout: seconds(&lookup, "RERANK_TIMEOUT", DEFAULT_RERANK_TIMEOUT_SECS),
            },
            qdrant: QdrantConfig {
                base_url: base_url(&lookup, "QDRANT_URL"),
                api_key: secret(&lookup, "QDRANT_API_KEY"),
                collection: collection_name(&lookup),
                timeout: seconds(&lookup, "QDRANT_TIMEOUT", DEFAULT_QDRANT_TIMEOUT_SECS),
                write_timeout: seconds(
                    &lookup,
                    "QDRANT_WRITE_TIMEOUT",
                    DEFAULT_QDRANT_WRITE_TIMEOUT_SECS,
                ),
                vector_dim: number(&lookup, "VECTOR_DIM", DEFAULT_VECTOR_DIM, 1, MAX_VECTOR_DIM),
            },
            query_cache: QueryVectorCacheConfig {
                capacity: number(
                    &lookup,
                    "QUERY_VECTOR_CACHE_CAPACITY",
                    DEFAULT_QUERY_VECTOR_CACHE_CAPACITY,
                    0,
                    MAX_QUERY_VECTOR_CACHE_CAPACITY,
                ),
                ttl: seconds_or_zero(
                    &lookup,
                    "QUERY_VECTOR_CACHE_TTL_S",
                    DEFAULT_QUERY_VECTOR_CACHE_TTL_SECS,
                ),
            },
        }
    }

    /// Validate the collection name.
    pub fn validate(&self) -> Result<(), VectorError> {
        validate_collection(&self.qdrant.collection)
    }
}

struct Redacted<'a>(&'a Option<String>);

impl fmt::Debug for Redacted<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(_) => f.write_str("Some(\"<redacted>\")"),
            None => f.write_str("None"),
        }
    }
}

fn text<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: &str) -> String {
    // A blank value is "unset". `QDRANT_COLLECTION` is the one setting whose
    // default is a legal value, so an explicitly blank collection name must
    // still be reported by `validate` instead of being silently replaced.
    match lookup(key).map(|v| v.trim().to_string()) {
        Some(value) if !value.is_empty() => value,
        _ => default.to_string(),
    }
}

fn collection_name<F: Fn(&str) -> Option<String>>(lookup: &F) -> String {
    match lookup("QDRANT_COLLECTION") {
        Some(value) => value.trim().to_string(),
        None => DEFAULT_COLLECTION.to_string(),
    }
}

fn secret<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str) -> Option<String> {
    lookup(key)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn base_url<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str) -> Option<String> {
    let raw = secret(lookup, key)?;
    match normalize_base_url(&raw) {
        Some(url) => Some(url),
        None => {
            tracing::warn!(key = key, "ignoring {}: not a valid http(s) URL", key);
            None
        }
    }
}

fn normalize_base_url(raw: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(raw).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return None;
    }
    // Credentials belong in the dedicated *_API_KEY variables, never in a URL.
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return None;
    }
    Some(raw.trim_end_matches('/').to_string())
}

fn seconds<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: f64) -> Duration {
    let Some(raw) = secret(lookup, key) else {
        return Duration::from_secs_f64(default);
    };
    match raw.parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Duration::from_secs_f64(value),
        _ => {
            tracing::warn!(
                key = key,
                "ignoring {}: expected a positive number of seconds",
                key
            );
            Duration::from_secs_f64(default)
        }
    }
}

/// [`seconds`] for a path-specific timeout: `key` wins, else `legacy_key`, else
/// the default. The legacy key is never logged or reported.
fn seconds_with_legacy<F: Fn(&str) -> Option<String>>(
    lookup: &F,
    key: &str,
    legacy_key: &str,
    default: f64,
) -> Duration {
    let legacy = lookup(legacy_key)
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .and_then(|raw| raw.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(default);
    seconds(lookup, key, legacy)
}

/// Like [`seconds`], but `0` is a legal value and disables the feature.
fn seconds_or_zero<F: Fn(&str) -> Option<String>>(lookup: &F, key: &str, default: f64) -> Duration {
    let Some(raw) = secret(lookup, key) else {
        return Duration::from_secs_f64(default);
    };
    match raw.parse::<f64>() {
        Ok(value)
            if value.is_finite() && (0.0..=MAX_QUERY_VECTOR_CACHE_TTL_SECS).contains(&value) =>
        {
            Duration::from_secs_f64(value)
        }
        _ => {
            tracing::warn!(
                key = key,
                "ignoring {}: expected a number of seconds between 0 and {}",
                key,
                MAX_QUERY_VECTOR_CACHE_TTL_SECS
            );
            Duration::from_secs_f64(default)
        }
    }
}

fn number<F: Fn(&str) -> Option<String>>(
    lookup: &F,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> usize {
    let Some(raw) = secret(lookup, key) else {
        return default;
    };
    match raw.parse::<usize>() {
        Ok(value) if (min..=max).contains(&value) => value,
        _ => {
            tracing::warn!(
                key = key,
                "ignoring {}: expected an integer in {}..={}",
                key,
                min,
                max
            );
            default
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        let map: HashMap<&str, &str> = pairs.iter().copied().collect();
        move |key| map.get(key).map(|v| (*v).to_string())
    }

    #[test]
    fn empty_environment_yields_defaults_and_nothing_configured() {
        let config = VectorConfig::from_lookup(lookup(&[]));
        assert!(!config.embedding.is_configured());
        assert!(!config.rerank.is_configured());
        assert!(!config.qdrant.is_configured());
        assert_eq!(config.embedding.model, DEFAULT_EMBEDDING_MODEL);
        assert_eq!(config.rerank.model, DEFAULT_RERANK_MODEL);
        assert_eq!(config.qdrant.collection, DEFAULT_COLLECTION);
        assert_eq!(config.qdrant.vector_dim, DEFAULT_VECTOR_DIM);
        assert_eq!(config.embedding.batch_size, DEFAULT_EMBEDDING_BATCH_SIZE);
        assert_eq!(
            config.embedding.write_timeout,
            Duration::from_secs_f64(DEFAULT_EMBEDDING_WRITE_TIMEOUT_SECS)
        );
        assert_eq!(
            config.embedding.query_timeout,
            Duration::from_secs_f64(DEFAULT_EMBEDDING_QUERY_TIMEOUT_SECS)
        );
        assert_eq!(
            config.rerank.timeout,
            Duration::from_secs_f64(DEFAULT_RERANK_TIMEOUT_SECS)
        );
        assert_eq!(
            config.qdrant.timeout,
            Duration::from_secs_f64(DEFAULT_QDRANT_TIMEOUT_SECS)
        );
        assert_eq!(
            config.qdrant.write_timeout,
            Duration::from_secs_f64(DEFAULT_QDRANT_WRITE_TIMEOUT_SECS)
        );
        assert!(config.embedding.query_prefix.is_empty());
        assert_eq!(config.query_cache, QueryVectorCacheConfig::default());
        assert!(config.query_cache.is_enabled());
    }

    #[test]
    fn recall_timeouts_have_network_tolerant_defaults() {
        let config = VectorConfig::from_lookup(lookup(&[]));
        assert_eq!(config.embedding.query_timeout, Duration::from_millis(2400));
        assert_eq!(config.embedding.write_timeout, Duration::from_secs(45));
        assert_eq!(config.qdrant.timeout, Duration::from_millis(2400));
        assert_eq!(config.qdrant.write_timeout, Duration::from_secs(30));
    }

    #[test]
    fn path_specific_timeouts_win_over_the_legacy_ones() {
        let config = VectorConfig::from_lookup(lookup(&[
            ("EMBEDDING_TIMEOUT", "5"),
            ("QDRANT_TIMEOUT", "5"),
            ("EMBEDDING_QUERY_TIMEOUT", "0.4"),
            ("EMBEDDING_WRITE_TIMEOUT", "20"),
            ("QDRANT_WRITE_TIMEOUT", "30"),
        ]));
        assert_eq!(config.embedding.query_timeout, Duration::from_millis(400));
        assert_eq!(config.embedding.write_timeout, Duration::from_secs(20));
        assert_eq!(config.qdrant.timeout, Duration::from_secs(5));
        assert_eq!(config.qdrant.write_timeout, Duration::from_secs(30));

        let legacy = VectorConfig::from_lookup(lookup(&[
            ("EMBEDDING_TIMEOUT", "2.5"),
            ("QDRANT_TIMEOUT", "0.5"),
        ]));
        assert_eq!(legacy.embedding.query_timeout, Duration::from_millis(2500));
        assert_eq!(legacy.embedding.write_timeout, Duration::from_millis(2500));
        assert_eq!(legacy.qdrant.timeout, Duration::from_millis(500));
        assert_eq!(legacy.qdrant.write_timeout, Duration::from_secs(30));
    }

    #[test]
    fn query_vector_cache_bounds_are_read_and_zero_disables() {
        let config = VectorConfig::from_lookup(lookup(&[
            ("QUERY_VECTOR_CACHE_CAPACITY", "8"),
            ("QUERY_VECTOR_CACHE_TTL_S", "2.5"),
        ]));
        assert_eq!(config.query_cache.capacity, 8);
        assert_eq!(config.query_cache.ttl, Duration::from_millis(2500));

        for disabled in [
            [
                ("QUERY_VECTOR_CACHE_CAPACITY", "0"),
                ("QUERY_VECTOR_CACHE_TTL_S", "60"),
            ],
            [
                ("QUERY_VECTOR_CACHE_CAPACITY", "256"),
                ("QUERY_VECTOR_CACHE_TTL_S", "0"),
            ],
        ] {
            let config = VectorConfig::from_lookup(lookup(&disabled));
            assert!(!config.query_cache.is_enabled(), "{disabled:?}");
        }

        let invalid = VectorConfig::from_lookup(lookup(&[
            ("QUERY_VECTOR_CACHE_CAPACITY", "abc"),
            ("QUERY_VECTOR_CACHE_TTL_S", "-1"),
        ]));
        assert_eq!(invalid.query_cache, QueryVectorCacheConfig::default());
    }

    #[test]
    fn values_are_read_and_urls_normalized() {
        let config = VectorConfig::from_lookup(lookup(&[
            ("EMBEDDING_BASE_URL", " http://host:8000/v1/ "),
            ("EMBEDDING_API_KEY", "k1"),
            ("EMBEDDING_MODEL", "custom-model"),
            ("EMBEDDING_TIMEOUT", "2.5"),
            ("EMBEDDING_QUERY_PREFIX", "Query: "),
            ("EMBEDDING_BATCH_SIZE", "8"),
            ("RERANK_BASE_URL", "http://host:8000/v1"),
            ("RERANK_TIMEOUT", "1"),
            ("QDRANT_URL", "http://host:8000/qdrant/"),
            ("QDRANT_COLLECTION", "byrag_custom"),
            ("QDRANT_TIMEOUT", "0.5"),
            ("VECTOR_DIM", "768"),
        ]));
        assert_eq!(
            config.embedding.base_url.as_deref(),
            Some("http://host:8000/v1")
        );
        assert_eq!(config.embedding.api_key.as_deref(), Some("k1"));
        assert_eq!(config.embedding.model, "custom-model");
        assert_eq!(config.embedding.query_timeout, Duration::from_millis(2500));
        assert_eq!(config.embedding.write_timeout, Duration::from_millis(2500));
        assert_eq!(config.embedding.query_prefix, "Query: ");
        assert_eq!(config.embedding.batch_size, 8);
        assert_eq!(config.rerank.timeout, Duration::from_secs(1));
        assert_eq!(
            config.qdrant.base_url.as_deref(),
            Some("http://host:8000/qdrant")
        );
        assert_eq!(config.qdrant.collection, "byrag_custom");
        assert_eq!(config.qdrant.timeout, Duration::from_millis(500));
        assert_eq!(config.qdrant.vector_dim, 768);
        assert!(config.qdrant.uses_proxy_path());
    }

    #[test]
    fn invalid_values_fall_back_to_defaults() {
        let config = VectorConfig::from_lookup(lookup(&[
            ("EMBEDDING_BASE_URL", "http://user:secret@host/v1"),
            ("RERANK_BASE_URL", "ftp://host/v1"),
            ("EMBEDDING_TIMEOUT", "-1"),
            ("EMBEDDING_BATCH_SIZE", "0"),
            ("RERANK_TIMEOUT", "abc"),
            ("QDRANT_TIMEOUT", "0"),
            ("VECTOR_DIM", "0"),
        ]));
        assert!(!config.embedding.is_configured());
        assert!(!config.rerank.is_configured());
        assert_eq!(
            config.embedding.query_timeout,
            Duration::from_secs_f64(DEFAULT_EMBEDDING_QUERY_TIMEOUT_SECS)
        );
        assert_eq!(
            config.embedding.write_timeout,
            Duration::from_secs_f64(DEFAULT_EMBEDDING_WRITE_TIMEOUT_SECS)
        );
        assert_eq!(config.embedding.batch_size, DEFAULT_EMBEDDING_BATCH_SIZE);
        assert_eq!(
            config.rerank.timeout,
            Duration::from_secs_f64(DEFAULT_RERANK_TIMEOUT_SECS)
        );
        assert_eq!(
            config.qdrant.timeout,
            Duration::from_secs_f64(DEFAULT_QDRANT_TIMEOUT_SECS)
        );
        assert_eq!(
            config.qdrant.write_timeout,
            Duration::from_secs_f64(DEFAULT_QDRANT_WRITE_TIMEOUT_SECS)
        );
        assert_eq!(config.qdrant.vector_dim, DEFAULT_VECTOR_DIM);
        assert_eq!(config.qdrant.collection, DEFAULT_COLLECTION);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn a_blank_collection_name_is_kept_for_validation() {
        let config = VectorConfig::from_lookup(lookup(&[("QDRANT_COLLECTION", "  ")]));
        assert_eq!(config.qdrant.collection, "");
        assert!(config.validate().is_err());

        let unset = VectorConfig::from_lookup(lookup(&[]));
        assert_eq!(unset.qdrant.collection, DEFAULT_COLLECTION);
        assert!(unset.validate().is_ok());
    }

    #[test]
    fn auth_header_depends_on_proxy_path() {
        let direct = QdrantConfig {
            base_url: Some("https://qdrant.example.com".to_string()),
            api_key: Some("secret".to_string()),
            collection: DEFAULT_COLLECTION.to_string(),
            timeout: Duration::from_secs(1),
            write_timeout: Duration::from_secs(10),
            vector_dim: DEFAULT_VECTOR_DIM,
        };
        assert!(!direct.uses_proxy_path());
        assert_eq!(
            direct.auth_header(),
            Some(("api-key", "secret".to_string()))
        );

        let proxy = QdrantConfig {
            base_url: Some("http://host:8000/qdrant".to_string()),
            ..direct.clone()
        };
        assert!(proxy.uses_proxy_path());
        assert_eq!(
            proxy.auth_header(),
            Some(("authorization", "Bearer secret".to_string()))
        );

        let anonymous = QdrantConfig {
            api_key: None,
            ..direct
        };
        assert_eq!(anonymous.auth_header(), None);
    }

    #[test]
    fn debug_output_never_contains_keys() {
        let config = VectorConfig::from_lookup(lookup(&[
            ("EMBEDDING_API_KEY", "embed-secret"),
            ("RERANK_API_KEY", "rerank-secret"),
            ("QDRANT_API_KEY", "qdrant-secret"),
        ]));
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("embed-secret"));
        assert!(!rendered.contains("rerank-secret"));
        assert!(!rendered.contains("qdrant-secret"));
        assert_eq!(rendered.matches("<redacted>").count(), 3);
    }

    #[test]
    fn collection_guard_rejects_reserved_and_foreign_names() {
        for reserved in RESERVED_COLLECTIONS {
            assert!(matches!(
                validate_collection(reserved),
                Err(VectorError::InvalidCollection { .. })
            ));
        }
        for name in [
            "documents",
            "byrag",
            "byrag_amf memory",
            "byrag_a/b",
            "",
            "byrag_文档",
        ] {
            assert!(
                validate_collection(name).is_err(),
                "expected `{name}` to be rejected"
            );
        }
        for name in [
            "byrag_amf_memory",
            "byrag_amf_memory_v2",
            "byrag_memory-test",
        ] {
            assert!(
                validate_collection(name).is_ok(),
                "expected `{name}` to pass"
            );
        }
    }
}
