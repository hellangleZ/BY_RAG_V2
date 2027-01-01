//! Environment-driven configuration for every model client.
//!
//! All settings come from environment variables; nothing is hardcoded. Build
//! one [`Config`] at start-up with [`Config::from_env`] and hand the relevant
//! sub-config to each client.

use std::fmt;
use std::time::Duration;

use crate::error::ModelError;

/// Upper bound for any timeout read from the environment (24 hours).
const MAX_TIMEOUT_SECS: f64 = 86_400.0;
/// Upper bound for `LLM_MAX_RETRIES` / `DECISION_MAX_RETRIES`.
const MAX_RETRIES: u32 = 10;

/// A credential read from the environment.
///
/// `Debug` and `Display` render a fixed mask, so keys cannot leak through
/// logs, `unwrap()` messages or test output.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    /// Wrap a secret value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Borrow the raw value for use in a request header.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// True when no value was provided.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            f.write_str("Secret(empty)")
        } else {
            f.write_str("Secret(***)")
        }
    }
}

impl fmt::Display for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Which LLM wire protocol to speak.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LlmProvider {
    /// Native OpenAI Responses API (`POST <base>/responses`).
    #[default]
    OpenAiResponses,
    /// OpenAI-compatible Chat Completions (`POST <base>/chat/completions`).
    OpenAiCompatible,
}

impl LlmProvider {
    /// Parse the `LLM_PROVIDER` value. Unknown values fall back to the default
    /// and are logged at warn level.
    fn parse(raw: Option<String>) -> Self {
        let normalised = raw
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match normalised.as_str() {
            "" | "openai_responses" | "responses" => Self::OpenAiResponses,
            "openai_compatible" | "openai" | "chat" => Self::OpenAiCompatible,
            other => {
                tracing::warn!(
                    value = %other,
                    "unknown LLM_PROVIDER; falling back to openai_responses"
                );
                Self::OpenAiResponses
            }
        }
    }

    /// Stable name, matching the `LLM_PROVIDER` value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiResponses => "openai_responses",
            Self::OpenAiCompatible => "openai_compatible",
        }
    }
}

/// LLM settings (`LLM_*`).
#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// Wire protocol.
    pub provider: LlmProvider,
    /// Base URL including the API version, e.g. `http://host:8000/v1`.
    pub base_url: Option<String>,
    /// Bearer token; may be empty for unauthenticated internal endpoints.
    pub api_key: Secret,
    /// Model / deployment name.
    pub model: Option<String>,
    /// Per-request timeout (`LLM_TIMEOUT`, default 120s).
    pub timeout: Duration,
    /// `reasoning.effort` for reasoning models (`LLM_REASONING_EFFORT`, default `low`).
    pub reasoning_effort: String,
    /// Retries for transient failures (`LLM_MAX_RETRIES`, default 2).
    pub max_retries: u32,
    /// Sampling temperature for non-reasoning models (`LLM_TEMPERATURE`,
    /// default 0.7, clamped to 0.0..=2.0).
    pub temperature: f64,
}

/// Embedding settings (`EMBEDDING_*`).
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Base URL ending in `/v1`; requests go to `<base>/embeddings`.
    pub base_url: Option<String>,
    /// Bearer token.
    pub api_key: Secret,
    /// Model name (default `jinaai/jina-embeddings-v5-omni-small`).
    pub model: String,
    /// Per-request timeout (default 60s).
    pub timeout: Duration,
    /// Texts per request (default 64).
    pub batch_size: usize,
    /// Prefix prepended to query texts (default empty).
    pub query_prefix: String,
}

/// Rerank settings (`RERANK_*`).
#[derive(Debug, Clone)]
pub struct RerankConfig {
    /// Base URL ending in `/v1`; requests go to `<base>/rerank`.
    pub base_url: Option<String>,
    /// Bearer token.
    pub api_key: Secret,
    /// Model name (default `jinaai/jina-reranker-v3.5`).
    pub model: String,
    /// Per-request timeout (default 15s).
    pub timeout: Duration,
}

/// Decision router settings (`DECISION_*`).
#[derive(Debug, Clone)]
pub struct DecisionConfig {
    /// Full decision endpoint URL.
    pub url: Option<String>,
    /// Bearer token.
    pub api_key: Secret,
    /// Total budget for all attempts including backoff (default 4.5s).
    pub timeout: Duration,
    /// Retries after the first attempt (default 2).
    pub max_retries: u32,
}

/// Qdrant settings (`QDRANT_*`).
#[derive(Debug, Clone)]
pub struct QdrantConfig {
    /// Base URL; either an edge URL containing `/qdrant` or a direct Qdrant URL.
    pub url: Option<String>,
    /// API key, sent as `Authorization: Bearer` through the edge or `api-key` directly.
    pub api_key: Secret,
    /// The one collection this client may create or modify (default `byrag_amf_memory`).
    pub collection: String,
    /// Per-request timeout (default 3s).
    pub timeout: Duration,
}

/// Neo4j settings (`NEO4J_*`).
#[derive(Debug, Clone)]
pub struct Neo4jConfig {
    /// Transactional HTTP endpoint, e.g. `http://host:8000/neo4j/db/neo4j/tx/commit`.
    pub http_url: Option<String>,
    /// Pre-encoded `Basic` credential value; never logged.
    pub http_auth: Secret,
    /// Bolt URL, used only for the TCP reachability probe.
    pub uri: Option<String>,
    /// Per-request timeout (default 5s).
    pub timeout: Duration,
}

/// Aggregate configuration for all model clients.
///
/// `Default` is intentionally *not* implemented: use [`Config::from_env`] so
/// every setting comes from the environment.
#[derive(Debug, Clone)]
pub struct Config {
    /// LLM settings.
    pub llm: LlmConfig,
    /// Embedding settings.
    pub embedding: EmbeddingConfig,
    /// Rerank settings.
    pub rerank: RerankConfig,
    /// Decision router settings.
    pub decision: DecisionConfig,
    /// Qdrant settings.
    pub qdrant: QdrantConfig,
    /// Neo4j settings.
    pub neo4j: Neo4jConfig,
}

impl Config {
    /// Read every setting from the process environment.
    ///
    /// Missing variables fall back to the documented defaults; the only hard
    /// requirement is that URL variables stay optional here and are checked by
    /// the client that needs them.
    pub fn from_env() -> Self {
        Self {
            llm: LlmConfig::from_env(),
            embedding: EmbeddingConfig::from_env(),
            rerank: RerankConfig::from_env(),
            decision: DecisionConfig::from_env(),
            qdrant: QdrantConfig::from_env(),
            neo4j: Neo4jConfig::from_env(),
        }
    }
}

impl LlmConfig {
    /// Read `LLM_*` from the environment.
    pub fn from_env() -> Self {
        Self {
            provider: LlmProvider::parse(env_str("LLM_PROVIDER")),
            base_url: env_str("LLM_BASE_URL"),
            api_key: Secret::new(env_raw("LLM_API_KEY")),
            model: env_str("LLM_MODEL").or_else(|| env_str("DEPLOYMENT_NAME")),
            timeout: env_seconds("LLM_TIMEOUT", 120.0),
            reasoning_effort: env_str("LLM_REASONING_EFFORT")
                .map(|v| v.to_ascii_lowercase())
                .unwrap_or_else(|| "low".to_string()),
            max_retries: env_retries("LLM_MAX_RETRIES", 2),
            temperature: env_f64("LLM_TEMPERATURE", 0.7).clamp(0.0, 2.0),
        }
    }
}

impl EmbeddingConfig {
    /// Read `EMBEDDING_*` from the environment.
    pub fn from_env() -> Self {
        Self {
            base_url: env_str("EMBEDDING_BASE_URL"),
            api_key: Secret::new(env_raw("EMBEDDING_API_KEY")),
            model: env_str("EMBEDDING_MODEL")
                .unwrap_or_else(|| "jinaai/jina-embeddings-v5-omni-small".to_string()),
            timeout: env_seconds("EMBEDDING_TIMEOUT", 60.0),
            batch_size: env_usize("EMBEDDING_BATCH_SIZE", 64).max(1),
            query_prefix: env_raw("EMBEDDING_QUERY_PREFIX"),
        }
    }
}

impl RerankConfig {
    /// Read `RERANK_*` from the environment.
    pub fn from_env() -> Self {
        Self {
            base_url: env_str("RERANK_BASE_URL"),
            api_key: Secret::new(env_raw("RERANK_API_KEY")),
            model: env_str("RERANK_MODEL")
                .unwrap_or_else(|| "jinaai/jina-reranker-v3.5".to_string()),
            timeout: env_seconds("RERANK_TIMEOUT", 15.0),
        }
    }
}

impl DecisionConfig {
    /// Read `DECISION_*` from the environment.
    pub fn from_env() -> Self {
        Self {
            url: env_str("DECISION_API_URL"),
            api_key: Secret::new(env_raw("DECISION_API_KEY")),
            timeout: env_seconds("DECISION_TIMEOUT", 4.5),
            max_retries: env_retries("DECISION_MAX_RETRIES", 2),
        }
    }
}

impl QdrantConfig {
    /// Read `QDRANT_*` from the environment.
    pub fn from_env() -> Self {
        Self {
            url: env_str("QDRANT_URL"),
            api_key: Secret::new(env_raw("QDRANT_API_KEY")),
            collection: env_str("QDRANT_COLLECTION")
                .unwrap_or_else(|| "byrag_amf_memory".to_string()),
            timeout: env_seconds("QDRANT_TIMEOUT", 3.0),
        }
    }
}

impl Neo4jConfig {
    /// Read `NEO4J_*` from the environment.
    pub fn from_env() -> Self {
        Self {
            http_url: env_str("NEO4J_HTTP_URL"),
            http_auth: Secret::new(env_raw("NEO4J_HTTP_AUTH")),
            uri: env_str("NEO4J_URI"),
            timeout: env_seconds("NEO4J_TIMEOUT", 5.0),
        }
    }
}

impl QdrantConfig {
    /// True when the URL points at the A102 edge proxy (`/qdrant` in the path),
    /// which expects `Authorization: Bearer` instead of Qdrant's `api-key`.
    pub fn is_edge(&self) -> bool {
        self.url.as_deref().is_some_and(|u| u.contains("/qdrant"))
    }

    /// Base URL with any trailing slash removed.
    pub fn base(&self) -> Result<&str, ModelError> {
        non_empty("qdrant", "QDRANT_URL", self.url.as_deref())
    }
}

fn non_empty<'a>(
    service: &'static str,
    var: &'static str,
    value: Option<&'a str>,
) -> Result<&'a str, ModelError> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => Ok(v),
        None => Err(ModelError::NotConfigured {
            service,
            reason: format!("{var} is not set"),
        }),
    }
}

fn env_raw(name: &str) -> String {
    std::env::var(name).unwrap_or_default()
}

fn env_str(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn env_f64(name: &str, default: f64) -> f64 {
    match env_str(name).and_then(|v| v.parse::<f64>().ok()) {
        Some(v) if v.is_finite() => v,
        _ => default,
    }
}

/// Timeouts are clamped to 1ms..=24h; `Duration::from_secs_f64` panics on
/// overflow and on NaN, and a timeout of "forever" is never what an operator
/// means. A non-finite value (only possible through a bad `default`) falls
/// back to the 1ms floor so the function cannot panic.
fn env_seconds(name: &str, default: f64) -> Duration {
    let raw = env_f64(name, default);
    let secs = if raw.is_finite() {
        raw.clamp(0.001, MAX_TIMEOUT_SECS)
    } else {
        0.001
    };
    Duration::from_secs_f64(secs)
}

/// Retry counts are capped so a typo cannot turn a client into a busy loop.
fn env_retries(name: &str, default: u32) -> u32 {
    env_str(name)
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(default)
        .min(MAX_RETRIES)
}

fn env_usize(name: &str, default: usize) -> usize {
    env_str(name)
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_debug_is_masked() {
        let secret = Secret::new("sk-do-not-print");
        let rendered = format!("{secret:?} {secret}");
        assert!(!rendered.contains("sk-do-not-print"));
        assert!(rendered.contains("***"));
        assert!(Secret::default().is_empty());
    }

    #[test]
    fn provider_parsing() {
        assert_eq!(
            LlmProvider::parse(Some("openai_compatible".into())),
            LlmProvider::OpenAiCompatible
        );
        assert_eq!(
            LlmProvider::parse(Some(" OpenAI ".into())),
            LlmProvider::OpenAiCompatible
        );
        assert_eq!(
            LlmProvider::parse(Some("responses".into())),
            LlmProvider::OpenAiResponses
        );
        assert_eq!(
            LlmProvider::parse(Some("nonsense".into())),
            LlmProvider::OpenAiResponses
        );
        assert_eq!(LlmProvider::parse(None), LlmProvider::OpenAiResponses);
    }

    #[test]
    fn huge_timeouts_are_clamped_instead_of_panicking() {
        // `Duration::from_secs_f64` panics on overflow; the clamp must prevent it.
        let secs = env_seconds("BYRAG_TEST_UNSET_TIMEOUT", f64::MAX);
        assert_eq!(secs, Duration::from_secs(86_400));
        let secs = env_seconds("BYRAG_TEST_UNSET_TIMEOUT", -5.0);
        assert_eq!(secs, Duration::from_millis(1));
        let secs = env_seconds("BYRAG_TEST_UNSET_TIMEOUT", f64::NAN);
        assert_eq!(secs, Duration::from_secs_f64(0.001));
    }

    #[test]
    fn edge_detection_follows_url_path() {
        let mut cfg = QdrantConfig::from_env();
        cfg.url = Some("http://edge:8000/qdrant".into());
        assert!(cfg.is_edge());
        cfg.url = Some("http://127.0.0.1:6333".into());
        assert!(!cfg.is_edge());
        cfg.url = None;
        assert!(cfg.base().is_err());
    }
}
