//! Configuration: every setting is read from the environment, nothing is hardcoded.
//!
//! [`Config::from_env`] reads the process environment; [`Config::from_lookup`]
//! takes any key → value lookup, which keeps tests hermetic (no `setenv` races).
//! Secrets are wrapped in [`Secret`], which never prints its contents.

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

/// A string that must never appear in logs, errors or health output.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    /// Wrap a secret value.
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The raw value, for building an `Authorization` header.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// `true` when no value was configured.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(if self.0.is_empty() { "<unset>" } else { "<redacted>" })
    }
}

impl fmt::Display for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// Which LLM wire protocol to speak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmProvider {
    /// Native OpenAI Responses API (`POST /v1/responses`).
    OpenAiResponses,
    /// OpenAI-compatible Chat Completions (`POST /v1/chat/completions`).
    OpenAiCompatible,
    /// Azure OpenAI Chat Completions (`POST <endpoint>/openai/deployments/<model>/chat/completions?api-version=...`, `api-key` header).
    AzureOpenAi,
}

impl LlmProvider {
    /// Parse `LLM_PROVIDER`; unknown values fall back to the Responses API.
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai_compatible" | "openai" | "chat" | "chat_completions" => Self::OpenAiCompatible,
            "azure_openai" | "azure" => Self::AzureOpenAi,
            _ => Self::OpenAiResponses,
        }
    }

    /// Stable name used in health output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiResponses => "openai_responses",
            Self::OpenAiCompatible => "openai_compatible",
            Self::AzureOpenAi => "azure_openai",
        }
    }
}

/// How the Qdrant API key is presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QdrantAuthMode {
    /// `Authorization: Bearer <key>` (reverse-proxy / edge gateway).
    Bearer,
    /// `api-key: <key>` (Qdrant native).
    ApiKey,
}

/// Authentication settings.
#[derive(Debug, Clone)]
pub struct AuthConfig {
    /// JWT signing secret (`BYRAG_AUTH_SECRET_KEY`); random per process when unset.
    pub secret: Secret,
    /// SQLite database with tenants and users (`AUTH_DB_PATH`).
    pub db_path: PathBuf,
    /// Allow unauthenticated access as the `anonymous` tenant (`BYRAG_ALLOW_ANON=1`).
    pub allow_anonymous: bool,
    /// Access-token lifetime (`ACCESS_TOKEN_EXPIRE_MINUTES`).
    pub token_ttl: Duration,
    /// bcrypt cost (`BYRAG_BCRYPT_COST`).
    pub bcrypt_cost: u32,
}

/// LLM settings.
#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// `LLM_PROVIDER`.
    pub provider: LlmProvider,
    /// `LLM_BASE_URL` (ends with `/v1`).
    pub base_url: Option<String>,
    /// `LLM_API_KEY`.
    pub api_key: Secret,
    /// `LLM_MODEL`.
    pub model: Option<String>,
    /// `LLM_TIMEOUT`.
    pub timeout: Duration,
    /// `LLM_REASONING_EFFORT`.
    pub reasoning_effort: Option<String>,
    /// `LLM_MAX_RETRIES` (additional attempts after the first).
    pub max_retries: u32,
    /// `AZURE_OPENAI_API_VERSION` (default `2024-10-21`, used by `azure_openai`).
    pub azure_api_version: String,
    /// `ANSWER_MAX_TOKENS`.
    pub answer_max_tokens: u32,
}

impl LlmConfig {
    /// The LLM can be called when a base URL and a model are known.
    pub fn is_configured(&self) -> bool {
        if self.provider == LlmProvider::AzureOpenAi {
            self.base_url.is_some() && self.model.is_some() && !self.api_key.is_empty()
        } else {
            self.base_url.is_some() && self.model.is_some()
        }
    }
}

/// Embedding settings.
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// `EMBEDDING_BASE_URL`.
    pub base_url: Option<String>,
    /// `EMBEDDING_API_KEY`.
    pub api_key: Secret,
    /// `EMBEDDING_MODEL`.
    pub model: String,
    /// `EMBEDDING_TIMEOUT`.
    pub timeout: Duration,
    /// `EMBEDDING_BATCH_SIZE`.
    pub batch_size: usize,
    /// `EMBEDDING_QUERY_PREFIX` (prepended to queries, not to documents).
    pub query_prefix: String,
    /// `EMBEDDING_MAX_WORKERS` (concurrent batches).
    pub max_workers: usize,
}

impl EmbeddingConfig {
    /// Embeddings can be requested when a base URL is known.
    pub fn is_configured(&self) -> bool {
        self.base_url.is_some()
    }
}

/// Reranker settings.
#[derive(Debug, Clone)]
pub struct RerankConfig {
    /// `RERANK_BASE_URL`.
    pub base_url: Option<String>,
    /// `RERANK_API_KEY`.
    pub api_key: Secret,
    /// `RERANK_MODEL`.
    pub model: String,
    /// `RERANK_TIMEOUT`.
    pub timeout: Duration,
}

impl RerankConfig {
    /// Reranking is available when a base URL is known.
    pub fn is_configured(&self) -> bool {
        self.base_url.is_some()
    }
}

/// Decision-model settings.
#[derive(Debug, Clone)]
pub struct DecisionConfig {
    /// `DECISION_API_URL`.
    pub url: Option<String>,
    /// `DECISION_API_KEY`.
    pub api_key: Secret,
    /// `DECISION_TIMEOUT` — total budget for all attempts, not per attempt.
    pub timeout: Duration,
    /// `DECISION_MAX_RETRIES` (additional attempts after the first).
    pub max_retries: u32,
}

impl DecisionConfig {
    /// Routing and groundedness checks are available when a URL is known.
    pub fn is_configured(&self) -> bool {
        self.url.is_some()
    }
}

/// Vector store settings.
#[derive(Debug, Clone)]
pub struct QdrantConfig {
    /// `QDRANT_URL`.
    pub url: Option<String>,
    /// `QDRANT_API_KEY`.
    pub api_key: Secret,
    /// `QDRANT_TIMEOUT`.
    pub timeout: Duration,
    /// `QDRANT_AUTH_MODE` (`auto` | `bearer` | `api-key`).
    pub auth_mode: Option<QdrantAuthMode>,
    /// `QDRANT_DOCUMENTS_COLLECTION`.
    pub documents_collection: String,
    /// `QDRANT_QUESTIONS_COLLECTION`.
    pub questions_collection: String,
    /// `QDRANT_VECTOR_SIZE`.
    pub vector_size: u32,
}

impl QdrantConfig {
    /// Vector search is available when a URL is known.
    pub fn is_configured(&self) -> bool {
        self.url.is_some()
    }
}

/// Neo4j settings. The HTTP transaction endpoint is used for all queries; the
/// bolt URI is only used for a cheap TCP reachability probe.
#[derive(Debug, Clone)]
pub struct Neo4jConfig {
    /// `NEO4J_HTTP_URL` (`…/db/<database>/tx/commit`).
    pub http_url: Option<String>,
    /// `NEO4J_HTTP_AUTH` — a pre-encoded `Basic` value, never logged.
    pub http_auth: Secret,
    /// `NEO4J_URI` (`bolt://host:port`).
    pub bolt_uri: Option<String>,
    /// `NEO4J_TIMEOUT`.
    pub timeout: Duration,
}

impl Neo4jConfig {
    /// Graph queries are possible when the HTTP endpoint is known.
    pub fn is_configured(&self) -> bool {
        self.http_url.is_some()
    }
}

/// Bounds applied to knowledge-graph context and extraction.
#[derive(Debug, Clone)]
pub struct GraphConfig {
    /// `GRAPH_CONTEXT_MAX_RELATIONS`.
    pub max_relations: usize,
    /// `GRAPH_CONTEXT_MAX_CHARS`.
    pub max_chars: usize,
    /// `GRAPH_CONTEXT_MAX_SEEDS` — entities whose neighbourhood is traversed.
    pub max_seeds: usize,
    /// `GRAPH_BUILD_CHUNK_SIZE` — characters per extraction call.
    pub build_chunk_size: usize,
    /// `GRAPH_BUILD_MAX_CHUNKS` (cap per single build; also bounded by `MAX_GRAPH_CHUNKS`).
    pub build_max_chunks: usize,
    /// `MAX_GRAPH_CHUNKS` (default 500 — original PR #2 graph extraction fan-out limit).
    pub max_graph_chunks: usize,
    /// `GRAPH_BUILD_CONCURRENCY`.
    pub build_concurrency: usize,
}

/// Ingestion bounds.
#[derive(Debug, Clone)]
pub struct BuildConfig {
    /// `QUESTION_GEN_MAX_PER_CHUNK`.
    pub questions_per_chunk: usize,
    /// `QUESTION_GEN_CONCURRENCY`.
    pub question_concurrency: usize,
    /// `MAX_CHUNKS_PER_BUILD`.
    pub max_chunks: usize,
    /// `MAX_DOCUMENT_CHARS` — per uploaded document.
    pub max_document_chars: usize,
    /// `MAX_UPLOAD_BYTES` — per uploaded file.
    pub max_upload_bytes: usize,
}

/// Answer-cache settings.
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// `QUERY_CACHE_TTL_SECS`; `0` disables caching.
    pub ttl: Duration,
    /// `QUERY_CACHE_CAPACITY` (entries, across tenants).
    pub capacity: usize,
}

/// Per-tenant request limits.
#[derive(Debug, Clone)]
pub struct RateLimitConfig {
    /// `RATE_LIMIT_QUERY_PER_MINUTE`.
    pub query_per_minute: u32,
    /// `RATE_LIMIT_BUILD_PER_MINUTE`.
    pub build_per_minute: u32,
}

/// Complete service configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// `BYRAG_BIND`.
    pub bind: String,
    /// Authentication.
    pub auth: AuthConfig,
    /// LLM.
    pub llm: LlmConfig,
    /// Embeddings.
    pub embedding: EmbeddingConfig,
    /// Reranker.
    pub rerank: RerankConfig,
    /// Decision model.
    pub decision: DecisionConfig,
    /// Vector store.
    pub qdrant: QdrantConfig,
    /// Knowledge graph.
    pub neo4j: Neo4jConfig,
    /// Graph bounds.
    pub graph: GraphConfig,
    /// `TENANT_DATA_ROOT`.
    pub tenant_data_root: PathBuf,
    /// Ingestion bounds.
    pub build: BuildConfig,
    /// Answer cache.
    pub cache: CacheConfig,
    /// Rate limits.
    pub rate_limit: RateLimitConfig,
    /// Original Python env compatibility extras (AUTH_SECRET_KEY, CORS, rate-limit switch, local model defaults).
    pub compat: CompatConfig,
}

/// Extra environment settings matching original `api.py`/`runtime_cache.py`/`core_logic.py` env names.
#[derive(Debug, Clone)]
pub struct CompatConfig {
    /// `AUTH_SECRET_KEY` (alias of `BYRAG_AUTH_SECRET_KEY`).
    pub auth_secret_key_set: bool,
    /// `ALLOWED_ORIGINS` comma-separated list (empty = CORS off).
    pub allowed_origins: Vec<String>,
    /// `DISABLE_RATE_LIMIT=1` disables rate limits.
    pub disable_rate_limit: bool,
    /// `DISABLE_QUERY_CACHE` (`1` disables query caching).
    pub disable_query_cache: bool,
    /// `MAX_FILE_SIZE_MB` (default 30).
    pub max_file_size_mb: usize,
    /// `DEFAULT_LOCAL_MODEL_NAME` / `DEFAULT_LOCAL_DEVICE`.
    /// `DEFAULT_LOCAL_MODEL_NAME`.
    pub default_local_model_name: String,
    /// `DEFAULT_LOCAL_DEVICE`.
    pub default_local_device: String,
    /// `BYRAG_ADMIN_USERS` (comma-separated usernames, `"*"` for any authenticated user).
    pub admin_users: String,
    /// `BYRAG_ALLOW_LEGACY_MIGRATION` (opt-in flag allowing any authenticated user to migrate legacy graphs).
    pub allow_legacy_migration: bool,
    /// `LOCAL_JOB_MAX_INFLIGHT_PER_TENANT` (default 50; exceeding returns HTTP 429).
    pub local_job_max_inflight_per_tenant: usize,
    /// `LOCAL_JOB_HISTORY_PER_TENANT` (default 200; never evicts queued/running jobs).
    pub local_job_history_per_tenant: usize,
}

impl Config {
    /// Read the configuration from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Read the configuration from an arbitrary key → value lookup.
    ///
    /// Missing variables take documented defaults; malformed numbers fall back
    /// to the default and are logged, never fatal.
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let env = Env { lookup: &lookup };
        let secret = |key: &str| Secret::new(env.text(key).unwrap_or_default());
        let bool_flag = |key: &str| env.text(key).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));

        let auth_secret = match env.text("BYRAG_AUTH_SECRET_KEY").or_else(|| env.text("AUTH_SECRET_KEY")) {
            Some(value) => Secret::new(value),
            None => {
                tracing::warn!(
                    "BYRAG_AUTH_SECRET_KEY is not set; using a random per-process secret. \
                     Tokens will not survive a restart or work across workers."
                );
                Secret::new(random_secret())
            }
        };

        Self {
            bind: env
                .text("BYRAG_BIND")
                .or_else(|| {
                    env.text("PORT")
                        .and_then(|port| port.parse::<u16>().ok())
                        .map(|port| format!("0.0.0.0:{port}"))
                })
                .unwrap_or_else(|| "0.0.0.0:8000".to_string()),
            auth: AuthConfig {
                secret: auth_secret,
                db_path: PathBuf::from(
                    env.text("AUTH_DB_PATH").unwrap_or_else(|| "./auth.db".to_string()),
                ),
                allow_anonymous: bool_flag("BYRAG_ALLOW_ANON"),
                token_ttl: Duration::from_secs(
                    env.number("ACCESS_TOKEN_EXPIRE_MINUTES", 60.0).max(1.0) as u64 * 60,
                ),
                bcrypt_cost: env.number("BYRAG_BCRYPT_COST", 12.0).clamp(4.0, 15.0) as u32,
            },
            llm: {
                // Python `azure_client._resolve_provider`:
                // explicit LLM_PROVIDER wins; else LLM_BASE_URL selects openai_responses (or openai_compatible
                // when LLM_USE_RESPONSES_API != "1"); else azure_openai when AZURE_OPENAI_ENDPOINT is set;
                // else openai_responses (default unchanged from prior Rust default).
                let explicit = env.text("LLM_PROVIDER");
                let provider = if let Some(raw) = explicit {
                    LlmProvider::parse(&raw)
                } else if env.text("LLM_BASE_URL").is_some() {
                    if env.text("LLM_USE_RESPONSES_API").as_deref() == Some("0") {
                        LlmProvider::OpenAiCompatible
                    } else {
                        LlmProvider::OpenAiResponses
                    }
                } else if env.text("AZURE_OPENAI_ENDPOINT").is_some() {
                    LlmProvider::AzureOpenAi
                } else {
                    LlmProvider::OpenAiResponses
                };
                let azure = provider == LlmProvider::AzureOpenAi;
                let api_key = if azure {
                    let k = env.text("AZURE_OPENAI_API_KEY").unwrap_or_default();
                    Secret::new(k)
                } else {
                    secret("LLM_API_KEY")
                };
                LlmConfig {
                provider,
                base_url: if azure {
                    env.text("AZURE_OPENAI_ENDPOINT").or_else(|| env.text("LLM_BASE_URL"))
                } else {
                    env.text("LLM_BASE_URL")
                },
                api_key,
                model: env.text("LLM_MODEL").or_else(|| env.text("DEPLOYMENT_NAME")),
                    azure_api_version: env.text("AZURE_OPENAI_API_VERSION").unwrap_or_else(|| "2024-10-21".to_string()),
                timeout: env.seconds("LLM_TIMEOUT", 1200.0),
                reasoning_effort: env.text("LLM_REASONING_EFFORT").or(Some("low".to_string())),
                max_retries: env.number("LLM_MAX_RETRIES", 2.0).clamp(0.0, 5.0) as u32,
                answer_max_tokens: env.number("ANSWER_MAX_TOKENS", 1024.0).clamp(64.0, 32768.0) as u32,
            }
            },
            embedding: EmbeddingConfig {
                base_url: env.text("EMBEDDING_BASE_URL"),
                api_key: secret("EMBEDDING_API_KEY"),
                model: env.text("EMBEDDING_MODEL")
                    .unwrap_or_else(|| "jinaai/jina-embeddings-v5-omni-small".to_string()),
                timeout: env.seconds("EMBEDDING_TIMEOUT", 180.0),
                batch_size: env.number("EMBEDDING_BATCH_SIZE", 64.0).clamp(1.0, 512.0) as usize,
                // Not trimmed: a trailing space is part of the prefix ("Query: ").
                query_prefix: lookup("EMBEDDING_QUERY_PREFIX").unwrap_or_default(),
                max_workers: env.number("EMBEDDING_MAX_WORKERS", 4.0).clamp(1.0, 32.0) as usize,
            },
            rerank: RerankConfig {
                base_url: env.text("RERANK_BASE_URL"),
                api_key: secret("RERANK_API_KEY"),
                model: env.text("RERANK_MODEL")
                    .unwrap_or_else(|| "jinaai/jina-reranker-v3.5".to_string()),
                timeout: env.seconds("RERANK_TIMEOUT", 45.0),
            },
            decision: DecisionConfig {
                url: env.text("DECISION_API_URL"),
                api_key: secret("DECISION_API_KEY"),
                timeout: env.seconds("DECISION_TIMEOUT", 13.5),
                max_retries: env.number("DECISION_MAX_RETRIES", 2.0).clamp(0.0, 5.0) as u32,
            },
            qdrant: QdrantConfig {
                url: env.text("QDRANT_URL"),
                api_key: secret("QDRANT_API_KEY"),
                timeout: env.seconds("QDRANT_TIMEOUT", 9.0),
                auth_mode: env.text("QDRANT_AUTH_MODE").and_then(|raw| match raw.to_ascii_lowercase().as_str() {
                    "bearer" => Some(QdrantAuthMode::Bearer),
                    "api-key" | "api_key" => Some(QdrantAuthMode::ApiKey),
                    _ => None,
                }),
                documents_collection: env
                    .text("QDRANT_DOCUMENTS_COLLECTION")
                    .unwrap_or_else(|| "byrag_documents".to_string()),
                questions_collection: env
                    .text("QDRANT_QUESTIONS_COLLECTION")
                    .unwrap_or_else(|| "byrag_questions".to_string()),
                vector_size: env.number("QDRANT_VECTOR_SIZE", 1024.0).clamp(1.0, 65536.0) as u32,
            },
            neo4j: Neo4jConfig {
                http_url: env.text("NEO4J_HTTP_URL"),
                http_auth: secret("NEO4J_HTTP_AUTH"),
                bolt_uri: env.text("NEO4J_URI"),
                timeout: env.seconds("NEO4J_TIMEOUT", 15.0),
            },
            graph: GraphConfig {
                max_relations: env.number("GRAPH_CONTEXT_MAX_RELATIONS", 50.0).clamp(1.0, 500.0) as usize,
                max_chars: env.number("GRAPH_CONTEXT_MAX_CHARS", 4000.0).clamp(200.0, 20000.0) as usize,
                max_seeds: env.number("GRAPH_CONTEXT_MAX_SEEDS", 4.0).clamp(1.0, 20.0) as usize,
                build_chunk_size: env.number("GRAPH_BUILD_CHUNK_SIZE", 4000.0).clamp(200.0, 50000.0) as usize,
                build_max_chunks: env.number("GRAPH_BUILD_MAX_CHUNKS", 500.0).clamp(1.0, 500.0) as usize,
                max_graph_chunks: env.number("MAX_GRAPH_CHUNKS", 500.0).clamp(1.0, 100_000.0) as usize,
                build_concurrency: env.number("GRAPH_BUILD_CONCURRENCY", 4.0).clamp(1.0, 16.0) as usize,
            },
            tenant_data_root: PathBuf::from(
                env.text("TENANT_DATA_ROOT").unwrap_or_else(|| "./tenant_data".to_string()),
            ),
            build: BuildConfig {
                questions_per_chunk: env.number("QUESTION_GEN_MAX_PER_CHUNK", 3.0).clamp(0.0, 10.0) as usize,
                question_concurrency: env.number("QUESTION_GEN_CONCURRENCY", 4.0).clamp(1.0, 16.0) as usize,
                max_chunks: env.number("MAX_CHUNKS_PER_BUILD", 5000.0).clamp(1.0, 100000.0) as usize,
                max_document_chars: env.number("MAX_DOCUMENT_CHARS", 2_000_000.0).clamp(1.0, 50_000_000.0) as usize,
                max_upload_bytes: env.number("MAX_UPLOAD_BYTES", env.number("MAX_FILE_SIZE_MB", 30.0) * 1024.0 * 1024.0).clamp(1.0, 1e9) as usize,
            },
            cache: CacheConfig {
                ttl: Duration::from_secs(if bool_flag("DISABLE_QUERY_CACHE") { 0 } else { env.number("QUERY_CACHE_TTL_SECS", env.number("QUERY_CACHE_TTL_SECONDS", 300.0)).max(0.0) as u64 }),
                capacity: env.number("QUERY_CACHE_CAPACITY", env.number("QUERY_CACHE_SIZE", 512.0)).clamp(1.0, 1e6) as usize,
            },
            compat: CompatConfig {
                auth_secret_key_set: env.text("AUTH_SECRET_KEY").is_some(),
                allowed_origins: env
                    .text("ALLOWED_ORIGINS")
                    .map(|raw| raw.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect())
                    .unwrap_or_default(),
                disable_rate_limit: bool_flag("DISABLE_RATE_LIMIT"),
                disable_query_cache: bool_flag("DISABLE_QUERY_CACHE"),
                max_file_size_mb: env.number("MAX_FILE_SIZE_MB", 30.0).clamp(1.0, 4096.0) as usize,
                default_local_model_name: env.text("DEFAULT_LOCAL_MODEL_NAME").unwrap_or_else(|| "all-MiniLM-L6-v2".to_string()),
                default_local_device: env.text("DEFAULT_LOCAL_DEVICE").unwrap_or_else(|| "cpu".to_string()),
                admin_users: env.text("BYRAG_ADMIN_USERS").unwrap_or_default(),
                allow_legacy_migration: env.text("BYRAG_ALLOW_LEGACY_MIGRATION").map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")).unwrap_or(false),
                local_job_max_inflight_per_tenant: env.number("LOCAL_JOB_MAX_INFLIGHT_PER_TENANT", 50.0).clamp(1.0, 1_000_000.0) as usize,
                local_job_history_per_tenant: env.number("LOCAL_JOB_HISTORY_PER_TENANT", 200.0).clamp(1.0, 1_000_000.0) as usize,
            },
            rate_limit: RateLimitConfig {
                query_per_minute: env.number("RATE_LIMIT_QUERY_PER_MINUTE", 60.0).clamp(1.0, 100000.0) as u32,
                build_per_minute: env.number("RATE_LIMIT_BUILD_PER_MINUTE", 15.0).clamp(1.0, 100000.0) as u32,
            },
        }
    }
}

/// A 64-byte URL-safe random secret, used when no signing key is configured.
fn random_secret() -> String {
    use rand::Rng;
    let bytes: [u8; 64] = rand::rng().random();
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

struct Env<'a> {
    lookup: &'a dyn Fn(&str) -> Option<String>,
}

impl Env<'_> {
    /// A trimmed, non-empty environment value.
    fn text(&self, key: &str) -> Option<String> {
        (self.lookup)(key)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    }

    /// A numeric value, falling back to `default` when unset or malformed.
    fn number(&self, key: &str, default: f64) -> f64 {
        match self.text(key) {
            None => default,
            Some(raw) => match raw.parse::<f64>() {
                Ok(value) if value.is_finite() => value,
                _ => {
                    tracing::warn!(key, value = %raw, "invalid numeric setting; using default");
                    default
                }
            },
        }
    }

    /// A duration in seconds.
    fn seconds(&self, key: &str, default: f64) -> Duration {
        Duration::from_secs_f64(self.number(key, default).max(0.05))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config(pairs: &[(&str, &str)]) -> Config {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    #[test]
    fn secrets_never_print() {
        let secret = Secret::new("super-secret-value");
        assert_eq!(format!("{secret:?}"), "<redacted>");
        assert_eq!(format!("{secret}"), "<redacted>");
        assert_eq!(Secret::default().to_string(), "<unset>");
        assert_eq!(secret.expose(), "super-secret-value");
    }

    #[test]
    fn defaults_match_the_documented_values() {
        let config = config(&[]);
        assert_eq!(config.llm.provider, LlmProvider::OpenAiResponses);
        assert_eq!(config.llm.timeout, Duration::from_secs(1200));
        assert_eq!(config.llm.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(config.embedding.model, "jinaai/jina-embeddings-v5-omni-small");
        assert_eq!(config.embedding.batch_size, 64);
        assert_eq!(config.embedding.query_prefix, "");
        assert_eq!(config.rerank.model, "jinaai/jina-reranker-v3.5");
        assert_eq!(config.rerank.timeout, Duration::from_secs(45));
        assert_eq!(config.decision.timeout, Duration::from_millis(13500));
        assert_eq!(config.qdrant.timeout, Duration::from_secs(9));
        assert_eq!(config.qdrant.documents_collection, "byrag_documents");
        assert_eq!(config.qdrant.questions_collection, "byrag_questions");
        assert_eq!(config.qdrant.vector_size, 1024);
        assert_eq!(config.tenant_data_root, PathBuf::from("./tenant_data"));
        assert_eq!(config.bind, "0.0.0.0:8000");
        assert_eq!(config.auth.db_path, PathBuf::from("./auth.db"));
        assert!(!config.auth.allow_anonymous);
        assert!(!config.llm.is_configured());
        assert!(!config.embedding.is_configured());
        assert!(!config.rerank.is_configured());
        assert!(!config.decision.is_configured());
        assert!(!config.qdrant.is_configured());
        assert!(!config.neo4j.is_configured());
    }

    #[test]
    fn environment_overrides_are_applied() {
        let config = config(&[
            ("LLM_PROVIDER", "openai_compatible"),
            ("LLM_BASE_URL", " http://llm.invalid/v1 "),
            ("LLM_MODEL", "muse-glimmer"),
            ("LLM_REASONING_EFFORT", "high"),
            ("EMBEDDING_QUERY_PREFIX", "Query: "),
            ("DECISION_TIMEOUT", "1.5"),
            ("QDRANT_DOCUMENTS_COLLECTION", "tenant_docs"),
            ("BYRAG_ALLOW_ANON", "1"),
            ("TENANT_DATA_ROOT", "/tmp/data"),
        ]);
        assert_eq!(config.llm.provider, LlmProvider::OpenAiCompatible);
        assert_eq!(config.llm.base_url.as_deref(), Some("http://llm.invalid/v1"));
        assert!(config.llm.is_configured());
        assert_eq!(config.llm.reasoning_effort.as_deref(), Some("high"));
        assert_eq!(config.embedding.query_prefix, "Query: ");
        assert_eq!(config.decision.timeout, Duration::from_millis(1500));
        assert_eq!(config.qdrant.documents_collection, "tenant_docs");
        assert!(config.auth.allow_anonymous);
        assert_eq!(config.tenant_data_root, PathBuf::from("/tmp/data"));
    }

    #[test]
    fn bind_address_precedence() {
        assert_eq!(config(&[("PORT", "9001")]).bind, "0.0.0.0:9001");
        assert_eq!(config(&[("PORT", "9001"), ("BYRAG_BIND", "127.0.0.1:7000")]).bind, "127.0.0.1:7000");
        assert_eq!(config(&[("PORT", "not-a-port")]).bind, "0.0.0.0:8000");
    }

    #[test]
    fn malformed_numbers_fall_back_to_defaults() {
        let config = config(&[("LLM_TIMEOUT", "soon"), ("EMBEDDING_BATCH_SIZE", "-3")]);
        assert_eq!(config.llm.timeout, Duration::from_secs(1200));
        assert_eq!(config.embedding.batch_size, 1);
    }

    #[test]
    fn missing_signing_key_is_random_per_process() {
        let first = config(&[]).auth.secret;
        let second = config(&[]).auth.secret;
        assert_ne!(first, second);
        assert!(first.expose().len() >= 64);
    }

    #[test]
    fn provider_parsing_is_case_insensitive() {
        assert_eq!(LlmProvider::parse(" OpenAI_Compatible "), LlmProvider::OpenAiCompatible);
        assert_eq!(LlmProvider::parse("responses"), LlmProvider::OpenAiResponses);
        assert_eq!(LlmProvider::parse("something-else"), LlmProvider::OpenAiResponses);
    }

    #[test]
    fn azure_and_model_env_aliases_resolve() {
        let cfg = config(&[
            ("LLM_PROVIDER", "azure_openai"),
            ("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com"),
            ("AZURE_OPENAI_API_KEY", "az-key"),
            ("DEPLOYMENT_NAME", "gpt-4o"),
            ("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        ]);
        assert_eq!(cfg.llm.provider, LlmProvider::AzureOpenAi);
        assert_eq!(cfg.llm.model.as_deref(), Some("gpt-4o"));
        assert!(cfg.llm.is_configured());

        // LLM_USE_RESPONSES_API=0 selects chat completions like Python.
        let cfg2 = config(&[("LLM_BASE_URL", "http://127.0.0.1:1/v1"), ("LLM_USE_RESPONSES_API", "0")]);
        assert_eq!(cfg2.llm.provider, LlmProvider::OpenAiCompatible);
        let cfg3 = config(&[("LLM_BASE_URL", "http://127.0.0.1:1/v1"), ("LLM_USE_RESPONSES_API", "1")]);
        assert_eq!(cfg3.llm.provider, LlmProvider::OpenAiResponses);
        assert_eq!(LlmProvider::parse("azure"), LlmProvider::AzureOpenAi);
        assert_eq!(LlmProvider::parse("openai"), LlmProvider::OpenAiCompatible);
    }
}
