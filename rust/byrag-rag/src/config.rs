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

/// Which LLM wire protocol to speak (`model_config.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmProvider {
    /// Native OpenAI Responses API (`POST <base>/responses`).
    OpenAiResponses,
    /// OpenAI-compatible Chat Completions (`POST <base>/chat/completions`).
    OpenAiCompatible,
    /// Anthropic Claude Messages (`POST <base>/messages`, `x-api-key` + `anthropic-version`).
    Anthropic,
    /// Azure OpenAI Chat Completions (`POST <endpoint>/openai/deployments/<model>/chat/completions?api-version=...`, `api-key` header).
    AzureOpenAi,
}

impl LlmProvider {
    /// Parse `LLM_PROVIDER`; unknown values fall back to `openai_responses` for
    /// callers that only want a display enum. Use [`LlmProvider::parse_strict`]
    /// for configuration validation (Python never silently falls back).
    pub fn parse(raw: &str) -> Self {
        Self::parse_strict(raw).unwrap_or(Self::OpenAiResponses)
    }

    /// Parse explicit `LLM_PROVIDER` aliases from `model_config._provider`.
    pub fn parse_strict(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "responses" | "response" | "openai_responses" => Ok(Self::OpenAiResponses),
            "chat" | "chat_completions" | "openai_chat" | "openai_compatible" | "openai" => {
                Ok(Self::OpenAiCompatible)
            }
            "claude" | "anthropic" | "anthropic_messages" | "claude_messages" => Ok(Self::Anthropic),
            "azure" | "azure_openai" => Ok(Self::AzureOpenAi),
            _ => Err(
                "Invalid LLM_PROVIDER. Choose responses, chat, claude or azure_openai.".to_string(),
            ),
        }
    }

    /// Stable name used in health output (`LLMConfig.provider`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenAiResponses => "openai_responses",
            Self::OpenAiCompatible => "openai_compatible",
            Self::Anthropic => "anthropic",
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

/// LLM settings (port of `model_config.LLMConfig` plus transport knobs).
#[derive(Debug, Clone)]
pub struct LlmConfig {
    /// Resolved provider (`LLM_PROVIDER` and fallbacks).
    pub provider: LlmProvider,
    /// Normalized API root (`model_config._api_root` result for responses/chat/anthropic;
    /// `AZURE_OPENAI_ENDPOINT` for Azure).
    pub base_url: Option<String>,
    /// `LLM_API_KEY` (or `ANTHROPIC_API_KEY` / `AZURE_OPENAI_API_KEY` / `OPENAI_API_KEY` fallback).
    pub api_key: Secret,
    /// `LLM_MODEL` (or `ANTHROPIC_MODEL` / `DEPLOYMENT_NAME` fallback).
    pub model: Option<String>,
    /// `LLM_TIMEOUT` (default 1200s — PR #7/#8 timeout default preserved; `AZURE_OPENAI_TIMEOUT` overrides for Azure).
    pub timeout: Duration,
    /// `LLM_REASONING_EFFORT` (`openai_responses` only; `"off"`/`"disabled"`/empty -> `None`).
    pub reasoning_effort: Option<String>,
    /// `LLM_MAX_RETRIES` (additional attempts after the first).
    pub max_retries: u32,
    /// `AZURE_OPENAI_API_VERSION` (default `2024-10-21`, used by `azure_openai`).
    pub azure_api_version: String,
    /// `ANSWER_MAX_TOKENS` (`0` means no application output budget, like Python `None`).
    pub answer_max_tokens: u32,
    /// `ANTHROPIC_VERSION` (default `2023-06-01`).
    pub anthropic_version: String,
    /// `ANTHROPIC_MAX_TOKENS` (default 4096 — Messages API always requires `max_tokens`).
    pub anthropic_max_tokens: u32,
    /// `LLM_CHAT_TOKEN_FIELD` (`max_tokens` or `max_completion_tokens`).
    pub chat_token_field: String,
    /// Raw `LLM_SEND_TEMPERATURE` override (trimmed lowercase; `None` = protocol default).
    pub send_temperature: Option<String>,
    /// `LLM_MIN_OUTPUT_TOKENS` (default 1; Responses reasoning requests floor at max(1024, this) when set, else 1024).
    pub min_output_tokens: Option<u32>,
    /// Safe configuration error when `LLM_PROVIDER` or `LLM_BASE_URL` is invalid (no silent fallback).
    pub config_error: Option<String>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            provider: LlmProvider::OpenAiResponses,
            base_url: None,
            api_key: Secret::default(),
            model: None,
            timeout: Duration::from_secs(1200),
            reasoning_effort: None,
            max_retries: 2,
            azure_api_version: "2024-10-21".to_string(),
            answer_max_tokens: 0,
            anthropic_version: "2023-06-01".to_string(),
            anthropic_max_tokens: 4096,
            chat_token_field: "max_tokens".to_string(),
            send_temperature: None,
            min_output_tokens: None,
            config_error: None,
        }
    }
}

/// Port of `model_config._api_root(raw, endpoint)`.
///
/// Accepts a host, a versioned gateway prefix, or the full operation URL, and
/// rejects non-HTTP(S) URLs, credentials, query strings, fragments, or a URL
/// pointing at a different operation.
pub fn normalize_api_root(raw: &str, endpoint: &str) -> Result<String, String> {
    let raw = raw.trim_end_matches('/');
    let parsed = reqwest::Url::parse(raw).map_err(|_| {
        "LLM_BASE_URL requires an HTTP(S) API root without credentials, query or fragment.".to_string()
    })?;
    let host_ok = parsed.host_str().is_some_and(|h| !h.is_empty());
    if (parsed.scheme() != "http" && parsed.scheme() != "https")
        || !host_ok
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(
            "LLM_BASE_URL requires an HTTP(S) API root without credentials, query or fragment."
                .to_string(),
        );
    }
    // Compute Python `urlsplit(raw).path` (raw string suffix after `scheme://authority`,
    // excluding query/fragment — both already rejected above — and BEFORE stripping
    // trailing '/', which we already trimmed above; bare-host input has path `""`).
    let after_scheme = raw.split_once("://").map(|(_, rest)| rest).unwrap_or(raw);
    let path: &str = after_scheme
        .find('/')
        .map(|idx| &after_scheme[idx..])
        .unwrap_or("");
    if !endpoint.is_empty() && raw.ends_with(endpoint) {
        return Ok(raw[..raw.len() - endpoint.len()].to_string());
    }
    if path.ends_with("/responses")
        || path.ends_with("/messages")
        || path.ends_with("/chat/completions")
    {
        return Err("LLM_BASE_URL points to a different operation than LLM_PROVIDER.".to_string());
    }
    if path.is_empty() {
        Ok(format!("{raw}/v1"))
    } else {
        Ok(raw.to_string())
    }
}

impl LlmConfig {
    /// `model_config.LLMConfig.configured`: base URL and model present, and an
    /// API key present when required (`azure_openai`, `api.openai.com`,
    /// `api.anthropic.com`). Configuration errors make it unconfigured.
    pub fn is_configured(&self) -> bool {
        if self.config_error.is_some() {
            return false;
        }
        let Some(base) = self.base_url.as_deref().filter(|b| !b.is_empty()) else {
            return false;
        };
        if self.model.as_deref().is_none_or(|m| m.is_empty()) {
            return false;
        }
        let host = reqwest::Url::parse(base)
            .ok()
            .and_then(|u| u.host_str().map(str::to_ascii_lowercase));
        let requires_key = self.provider == LlmProvider::AzureOpenAi
            || matches!(host.as_deref(), Some("api.openai.com" | "api.anthropic.com"));
        !self.api_key.is_empty() || !requires_key
    }

    /// Public model info (`LLMConfig.public_info()`): never includes URLs or keys.
    pub fn public_info(&self) -> serde_json::Value {
        serde_json::json!({
            "provider": self.provider.as_str(),
            "model": self.model.as_deref().filter(|m| !m.is_empty()),
            "configured": self.is_configured(),
            "reasoning_effort": self.reasoning_effort.as_deref().filter(|e| !e.is_empty()),
        })
    }

    /// Whether to send `temperature` for a request (`azure_client._temperature_enabled`).
    pub fn temperature_enabled(&self, default: bool) -> bool {
        match self.send_temperature.as_deref() {
            Some(raw) => matches!(raw, "true" | "1" | "yes"),
            None => default,
        }
    }

    /// Minimum output budget `_budget(max_tokens, minimum)`.
    pub fn budget(&self, max_tokens: u32, default_minimum: u32) -> u32 {
        max_tokens.max(self.min_output_tokens.unwrap_or(default_minimum))
    }
}

/// Resolve `LlmConfig` from environment lookup following `model_config.llm_config()`
/// and `model_config._provider`.
pub fn resolve_llm_config<F>(lookup: &F) -> LlmConfig
where
    F: Fn(&str) -> Option<String>,
{
    let text = |key: &str| {
        lookup(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let number = |key: &str, default: f64| -> f64 {
        text(key)
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    };

    let explicit = text("LLM_PROVIDER");
    let mut config_error = None;
    let provider = match explicit.as_deref() {
        Some(raw) => match LlmProvider::parse_strict(raw) {
            Ok(p) => p,
            Err(msg) => {
                config_error = Some(msg);
                LlmProvider::OpenAiResponses
            }
        },
        None => {
            if text("LLM_BASE_URL").is_some() {
                let use_responses = lookup("LLM_USE_RESPONSES_API")
                    .map(|v| v.trim().to_string())
                    .unwrap_or_else(|| "1".to_string())
                    == "1";
                if use_responses {
                    LlmProvider::OpenAiResponses
                } else {
                    LlmProvider::OpenAiCompatible
                }
            } else if text("ANTHROPIC_API_KEY").is_some() {
                LlmProvider::Anthropic
            } else if text("AZURE_OPENAI_ENDPOINT").is_some() {
                LlmProvider::AzureOpenAi
            } else {
                LlmProvider::OpenAiResponses
            }
        }
    };

    let timeout_secs = if provider == LlmProvider::AzureOpenAi {
        number("AZURE_OPENAI_TIMEOUT", number("LLM_TIMEOUT", 1200.0))
    } else {
        number("LLM_TIMEOUT", 1200.0)
    }
    .max(0.05);

    let llm_base = text("LLM_BASE_URL");
    let llm_model = text("LLM_MODEL");
    let llm_key = text("LLM_API_KEY");
    let anthropic_version = text("ANTHROPIC_VERSION").unwrap_or_else(|| "2023-06-01".to_string());
    let azure_api_version = text("AZURE_OPENAI_API_VERSION").unwrap_or_else(|| "2024-10-21".to_string());
    let base_url;
    let model;
    let api_key;
    let mut reasoning_effort = None;

    match provider {
        LlmProvider::Anthropic => {
            let raw_base = llm_base
                .or_else(|| text("ANTHROPIC_BASE_URL"))
                .unwrap_or_else(|| "https://api.anthropic.com".to_string());
            base_url = match normalize_api_root(&raw_base, "/messages") {
                Ok(b) => Some(b),
                Err(msg) => {
                    config_error.get_or_insert(msg);
                    None
                }
            };
            model = llm_model.or_else(|| text("ANTHROPIC_MODEL"));
            api_key = Secret::new(llm_key.or_else(|| text("ANTHROPIC_API_KEY")).unwrap_or_default());
        }
        LlmProvider::AzureOpenAi => {
            base_url = text("AZURE_OPENAI_ENDPOINT").or_else(|| llm_base.clone());
            model = llm_model.or_else(|| text("DEPLOYMENT_NAME"));
            api_key = Secret::new(
                text("AZURE_OPENAI_API_KEY")
                    .or_else(|| text("LLM_API_KEY"))
                    .unwrap_or_default(),
            );
        }
        LlmProvider::OpenAiResponses | LlmProvider::OpenAiCompatible => {
            let endpoint = if provider == LlmProvider::OpenAiResponses {
                "/responses"
            } else {
                "/chat/completions"
            };
            let raw_base = llm_base.unwrap_or_else(|| "https://api.openai.com".to_string());
            base_url = match normalize_api_root(&raw_base, endpoint) {
                Ok(b) => Some(b),
                Err(msg) => {
                    config_error.get_or_insert(msg);
                    None
                }
            };
            model = llm_model;
            api_key = Secret::new(
                llm_key
                    .or_else(|| text("OPENAI_API_KEY"))
                    .unwrap_or_default(),
            );
            if provider == LlmProvider::OpenAiResponses {
                if let Some(effort) = text("LLM_REASONING_EFFORT").map(|e| e.to_ascii_lowercase()) {
                    if effort != "off" && effort != "disabled" {
                        reasoning_effort = Some(effort);
                    }
                }
            }
        }
    }

    let chat_token_field = text("LLM_CHAT_TOKEN_FIELD").unwrap_or_else(|| "max_tokens".to_string());
    let min_output_tokens = text("LLM_MIN_OUTPUT_TOKENS")
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|v| *v >= 0)
        .map(|v| v.min(u32::MAX as i64) as u32);
    let anthropic_max_tokens = text("ANTHROPIC_MAX_TOKENS")
        .and_then(|v| v.parse::<i64>().ok())
        .filter(|v| *v >= 1)
        .map(|v| v.min(u32::MAX as i64) as u32)
        .unwrap_or(4096);
    // `answer_generator._answer_limit`: empty/unset -> None (0 here = no budget sent).
    let answer_max_tokens = match text("ANSWER_MAX_TOKENS") {
        None => 0,
        Some(raw) if raw.bytes().all(|b| b.is_ascii_digit()) => {
            let parsed = raw.parse::<u64>().unwrap_or(0);
            if parsed < 1 {
                config_error.get_or_insert_with(|| {
                    "ANSWER_MAX_TOKENS must be empty or a positive integer.".to_string()
                });
                1024
            } else {
                parsed.min(u32::MAX as u64) as u32
            }
        }
        Some(_) => {
            config_error.get_or_insert_with(|| {
                "ANSWER_MAX_TOKENS must be empty or a positive integer.".to_string()
            });
            1024
        }
    };
    let send_temperature = text("LLM_SEND_TEMPERATURE").map(|v| v.to_ascii_lowercase());

    LlmConfig {
        provider,
        base_url,
        api_key,
        model,
        timeout: Duration::from_secs_f64(timeout_secs),
        reasoning_effort,
        max_retries: number("LLM_MAX_RETRIES", 2.0).clamp(0.0, 10.0) as u32,
        azure_api_version,
        answer_max_tokens,
        anthropic_version,
        anthropic_max_tokens,
        chat_token_field,
        send_temperature,
        min_output_tokens,
        config_error,
    }
}

/// Embedding settings.
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// `EMBEDDING_BASE_URL` (or `AZURE_OPENAI_ENDPOINT` for `azure_openai`).
    pub base_url: Option<String>,
    /// `EMBEDDING_API_KEY` (or `AZURE_OPENAI_API_KEY` for `azure_openai`).
    pub api_key: Secret,
    /// `EMBEDDING_MODEL` (or `AZURE_OPENAI_EMBEDDING_MODEL` for `azure_openai`).
    pub model: String,
    /// `EMBEDDING_TIMEOUT` (default 180s — PR #7/#8 timeout default preserved; `AZURE_OPENAI_TIMEOUT` for Azure).
    pub timeout: Duration,
    /// `EMBEDDING_BATCH_SIZE`.
    pub batch_size: usize,
    /// `EMBEDDING_QUERY_PREFIX` (prepended to queries, not to documents).
    pub query_prefix: String,
    /// `EMBEDDING_MAX_WORKERS` (concurrent batches).
    pub max_workers: usize,
    /// Resolved `model_type`: `"openai_compatible"`, `"azure_openai"` or `"local"` (`model_config.embedding_params`).
    pub provider: String,
    /// `AZURE_OPENAI_API_VERSION` (default `2024-10-21`, used by `azure_openai` embeddings).
    pub api_version: String,
    /// Safe configuration error when `EMBEDDING_PROVIDER` is invalid.
    pub config_error: Option<String>,
}

impl EmbeddingConfig {
    /// Embeddings can be requested remotely when a base URL is known and configured.
    pub fn is_configured(&self) -> bool {
        self.config_error.is_none() && self.provider != "local" && self.base_url.is_some()
    }

    /// `model_config.embedding_info()`.
    pub fn public_info(&self) -> serde_json::Value {
        let model = if self.model.is_empty() { None } else { Some(self.model.as_str()) };
        let ready = match self.provider.as_str() {
            "local" => model.is_some(),
            "azure_openai" => model.is_some() && self.base_url.is_some() && !self.api_key.is_empty(),
            _ => model.is_some() && self.base_url.is_some(),
        } && self.config_error.is_none();
        serde_json::json!({
            "provider": self.provider,
            "model": model,
            "configured": ready,
        })
    }

    /// `model_config.embedding_params()` (`api_key` wrapped in `Secret`).
    pub fn params_json(&self) -> serde_json::Value {
        match self.provider.as_str() {
            "azure_openai" => serde_json::json!({
                "model_type": "azure_openai",
                "api_key": self.api_key.expose(),
                "api_base": self.base_url,
                "api_version": self.api_version,
                "embedding_model": if self.model.is_empty() { None } else { Some(&self.model) },
            }),
            "local" => serde_json::json!({
                "model_type": "local",
                "model_name": if self.model.is_empty() { None } else { Some(&self.model) },
                "device": "cpu",
            }),
            _ => serde_json::json!({
                "model_type": "openai_compatible",
                "api_base": self.base_url,
                "api_key": self.api_key.expose(),
                "embedding_model": if self.model.is_empty() { None } else { Some(&self.model) },
                "query_prefix": self.query_prefix,
            }),
        }
    }
}

/// Port of `model_config.embedding_params` provider resolution into [`EmbeddingConfig`].
pub fn resolve_embedding_config<F>(lookup: &F, max_workers: usize) -> EmbeddingConfig
where
    F: Fn(&str) -> Option<String>,
{
    let text = |key: &str| {
        lookup(key)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let raw_provider = text("EMBEDDING_PROVIDER").unwrap_or_default().to_ascii_lowercase();
    let provider = if raw_provider.is_empty() {
        if text("EMBEDDING_BASE_URL").is_some() {
            "openai_compatible".to_string()
        } else if text("AZURE_OPENAI_ENDPOINT").is_some() && text("AZURE_OPENAI_API_KEY").is_some() {
            "azure_openai".to_string()
        } else {
            "local".to_string()
        }
    } else {
        match raw_provider.as_str() {
            "openai_compatible" | "openai" => "openai_compatible".to_string(),
            "azure_openai" | "azure" => "azure_openai".to_string(),
            "local" => "local".to_string(),
            _ => raw_provider,
        }
    };
    let mut config_error = None;
    if !matches!(provider.as_str(), "openai_compatible" | "azure_openai" | "local") {
        config_error = Some(
            "Invalid EMBEDDING_PROVIDER. Choose openai_compatible, azure_openai or local.".to_string(),
        );
    }
    let timeout_secs = match provider.as_str() {
        "azure_openai" => text("AZURE_OPENAI_TIMEOUT")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(180.0),
        _ => text("EMBEDDING_TIMEOUT")
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(180.0),
    };
    let api_version = text("AZURE_OPENAI_API_VERSION").unwrap_or_else(|| "2024-10-21".to_string());
    let (base_url, api_key, model) = match provider.as_str() {
        "azure_openai" => (
            text("AZURE_OPENAI_ENDPOINT"),
            Secret::new(text("AZURE_OPENAI_API_KEY").unwrap_or_default()),
            text("AZURE_OPENAI_EMBEDDING_MODEL").unwrap_or_else(|| "text-embedding-ada-002".to_string()),
        ),
        "local" => (
            None,
            Secret::default(),
            text("DEFAULT_LOCAL_MODEL_NAME").unwrap_or_else(|| "all-MiniLM-L6-v2".to_string()),
        ),
        _ => (
            text("EMBEDDING_BASE_URL"),
            Secret::new(text("EMBEDDING_API_KEY").unwrap_or_default()),
            text("EMBEDDING_MODEL").unwrap_or_else(|| "jinaai/jina-embeddings-v5-omni-small".to_string()),
        ),
    };
    EmbeddingConfig {
        base_url,
        api_key,
        model,
        timeout: Duration::from_secs_f64(timeout_secs.max(0.05)),
        batch_size: text("EMBEDDING_BATCH_SIZE")
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(64.0)
            .clamp(1.0, 512.0) as usize,
        query_prefix: lookup("EMBEDDING_QUERY_PREFIX").unwrap_or_default(),
        max_workers,
        provider,
        api_version,
        config_error,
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


fn write_python_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()));
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                write_python_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 { out.push_str(", "); }
                out.push_str(&serde_json::to_string(key).unwrap_or_default());
                out.push_str(": ");
                write_python_json(&map[key], out);
            }
            out.push('}');
        }
    }
}

/// Port of `model_config.model_profile()`: 16-hex SHA-256 over the model/cache
/// configuration without API keys or credential-bearing URLs. API and worker
/// processes with identical model settings produce the same profile.
pub fn model_profile<F>(lookup: &F) -> String
where
    F: Fn(&str) -> Option<String>,
{
    use sha2::{Digest, Sha256};
    let value = |key: &str| {
        lookup(key)
            .map(|v| v.trim().to_string())
            .unwrap_or_default()
    };
    let llm = resolve_llm_config(lookup);
    // Build `embedding_params()` dict directly like Python `model_config.embedding_params`.
    let raw_ep = value("EMBEDDING_PROVIDER").to_ascii_lowercase();
    let ep = if raw_ep.is_empty() {
        if !value("EMBEDDING_BASE_URL").is_empty() {
            "openai_compatible".to_string()
        } else if !value("AZURE_OPENAI_ENDPOINT").is_empty() && !value("AZURE_OPENAI_API_KEY").is_empty() {
            "azure_openai".to_string()
        } else {
            "local".to_string()
        }
    } else {
        raw_ep
    };
    let emb_model_default = {
        let m = value("EMBEDDING_MODEL");
        if m.is_empty() { "jinaai/jina-embeddings-v5-omni-small".to_string() } else { m }
    };
    let azure_emb_model = {
        let m = value("AZURE_OPENAI_EMBEDDING_MODEL");
        if m.is_empty() { "text-embedding-ada-002".to_string() } else { m }
    };
    let emb_map = match ep.as_str() {
        "openai_compatible" | "openai" => serde_json::json!({
            "model_type": "openai_compatible",
            "api_base": value("EMBEDDING_BASE_URL"),
            "embedding_model": emb_model_default,
            "query_prefix": lookup("EMBEDDING_QUERY_PREFIX").unwrap_or_default(),
        }),
        "azure_openai" | "azure" => {
            let ver = {
                let v = value("AZURE_OPENAI_API_VERSION");
                if v.is_empty() { "2024-10-21".to_string() } else { v }
            };
            serde_json::json!({
                "model_type": "azure_openai",
                "api_base": value("AZURE_OPENAI_ENDPOINT"),
                "api_version": ver,
                "embedding_model": azure_emb_model,
            })
        }
        "local" => {
            let device = {
                let d = value("DEFAULT_LOCAL_DEVICE");
                if d.is_empty() { "cpu".to_string() } else { d }
            };
            serde_json::json!({
                "model_type": "local",
                "model_name": value("DEFAULT_LOCAL_MODEL_NAME"),
                "device": device,
            })
        }
        _ => serde_json::json!({ "model_type": ep }),
    };

    let version = match llm.provider {
        LlmProvider::Anthropic => llm.anthropic_version.clone(),
        _ => String::new(),
    };
    let cache_tag = serde_json::json!([
        "routed-evidence-v2",
        llm.provider.as_str(),
        llm.model.clone().unwrap_or_default(),
        llm.base_url.clone().unwrap_or_default(),
        version,
        llm.reasoning_effort.clone().unwrap_or_default(),
        value("ANSWER_MAX_TOKENS"),
        value("ANTHROPIC_MAX_TOKENS"),
        value("LLM_MIN_OUTPUT_TOKENS"),
        value("LLM_SEND_TEMPERATURE"),
        value("LLM_CHAT_TOKEN_FIELD"),
        value("RERANK_MODEL"),
        value("RERANK_BASE_URL"),
        value("DECISION_MODEL"),
        value("DECISION_API_URL"),
        value("QDRANT_URL"),
        value("GROUNDING_MAX_CALLS"),
        value("RERANK_BATCH_SIZE"),
    ]);
    let prefix = {
        let p = value("QDRANT_COLLECTION_PREFIX");
        if p.is_empty() { "byrag".to_string() } else { p }
    };
    let values = serde_json::json!([
        cache_tag,
        emb_map,
        prefix,
        value("GRAPH_MAX_TOKENS"),
        value("QUESTION_GEN_MAX_TOKENS"),
    ]);
    let mut canonical = String::new();
    write_python_json(&values, &mut canonical);
    let digest = Sha256::digest(canonical.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    hex[..16].to_string()
}

impl Config {
    /// Current process `model_profile()` from the environment.
    pub fn model_profile_from_env(&self) -> String {
        model_profile(&|k| std::env::var(k).ok())
    }
}

/// How external workspaces map onto internal document/graph tenants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceIsolation {
    /// Each `(external_tenant_id, workspace_id)` pair gets its own isolated
    /// internal tenant (`internal_tenant_id` derived from both). Default.
    Separate,
    /// Every workspace of an external tenant shares the tenant's internal
    /// corpus and graph (`external_workspace_id = ''` in the mapping store).
    Shared,
}

impl WorkspaceIsolation {
    /// Parse `separate` | `shared` (case-insensitive). Unknown values fall back
    /// to `separate` (the stricter isolation default) and log a warning.
    pub fn parse_or_default(raw: Option<&str>) -> Self {
        match raw.map(|value| value.trim().to_ascii_lowercase()) {
            None => Self::Separate,
            Some(value) if value == "separate" || value.is_empty() => Self::Separate,
            Some(value) if value == "shared" => Self::Shared,
            Some(other) => {
                tracing::warn!(
                    value = %other,
                    "invalid BYRAG_TENANT_WORKSPACE_ISOLATION; defaulting to 'separate'"
                );
                Self::Separate
            }
        }
    }

    /// Stable lowercase label.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Separate => "separate",
            Self::Shared => "shared",
        }
    }
}

/// One external OIDC issuer configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OidcProviderConfig {
    /// Expected `iss` claim (exact match).
    pub issuer: String,
    /// Accepted `aud` values (token must contain at least one).
    pub audiences: Vec<String>,
    /// JWKS endpoint URL (defaults to `<issuer>/.well-known/jwks.json`).
    pub jwks_url: String,
    /// Primary claim carrying the external tenant id (default `tenant_id`).
    pub tenant_claim: String,
    /// Optional claim carrying the external workspace id.
    pub workspace_claim: Option<String>,
    /// Claim carrying the external user id (default `sub`).
    pub user_claim: String,
    /// Clock-skew leeway in seconds for `exp` / `nbf` (default 30).
    pub leeway_secs: u64,
    /// JWKS cache lifetime in seconds (default 300).
    pub jwks_cache_ttl_secs: u64,
}

impl OidcProviderConfig {
    /// Normalize issuer trailing slashes consistently for matching.
    pub fn normalized_issuer(raw: &str) -> String {
        raw.trim().trim_end_matches('/').to_string()
    }

    /// Whether a token's `iss` claim belongs to this provider.
    pub fn matches_issuer(&self, iss: &str) -> bool {
        !self.issuer.is_empty() && Self::normalized_issuer(iss) == self.issuer
    }
}

/// Tenant projection & external OIDC configuration (all secrets redacted).
#[derive(Debug, Clone)]
pub struct TenantProjectionConfig {
    /// Platform master key (`BYRAG_TENANT_PROJECTION_KEY`), valid for any `X-Tenant-Id`.
    pub master_key: Secret,
    /// Per-tenant service keys (`BYRAG_TENANT_SERVICE_KEYS` JSON map); each key
    /// is bound to one `external_tenant_id`.
    pub service_keys: std::collections::BTreeMap<String, Secret>,
    /// Default workspace isolation mode (`BYRAG_TENANT_WORKSPACE_ISOLATION`).
    pub workspace_isolation: WorkspaceIsolation,
    /// Configured external OIDC providers (`BYRAG_OIDC_PROVIDERS` and/or the
    /// single-provider `BYRAG_OIDC_*` variables).
    pub oidc_providers: Vec<OidcProviderConfig>,
}

impl TenantProjectionConfig {
    fn from_env(env: &Env<'_>) -> Self {
        let workspace_isolation =
            WorkspaceIsolation::parse_or_default(env.text("BYRAG_TENANT_WORKSPACE_ISOLATION").as_deref());
        let service_keys = env
            .text("BYRAG_TENANT_SERVICE_KEYS")
            .and_then(|raw| parse_service_keys(&raw))
            .unwrap_or_default();

        let mut oidc_providers = env
            .text("BYRAG_OIDC_PROVIDERS")
            .and_then(|raw| parse_oidc_providers(&raw))
            .unwrap_or_default();

        if let Some(issuer) = env.text("BYRAG_OIDC_ISSUER") {
            let normalized = OidcProviderConfig::normalized_issuer(&issuer);
            if !normalized.is_empty() && !oidc_providers.iter().any(|p| p.issuer == normalized) {
                let audiences = env
                    .text("BYRAG_OIDC_AUDIENCE")
                    .map(|raw| split_list(&raw))
                    .unwrap_or_default();
                if audiences.is_empty() {
                    tracing::warn!(
                        "BYRAG_OIDC_ISSUER is set without BYRAG_OIDC_AUDIENCE; ignoring single-provider OIDC settings"
                    );
                } else {
                    oidc_providers.push(OidcProviderConfig {
                        issuer: normalized.clone(),
                        audiences,
                        jwks_url: env.text("BYRAG_OIDC_JWKS_URL").unwrap_or_else(|| {
                            format!("{normalized}/.well-known/jwks.json")
                        }),
                        tenant_claim: env
                            .text("BYRAG_OIDC_TENANT_CLAIM")
                            .unwrap_or_else(|| "tenant_id".to_string()),
                        workspace_claim: env.text("BYRAG_OIDC_WORKSPACE_CLAIM"),
                        user_claim: "sub".to_string(),
                        leeway_secs: 30,
                        jwks_cache_ttl_secs: 300,
                    });
                }
            }
        }

        Self {
            master_key: Secret::new(env.text("BYRAG_TENANT_PROJECTION_KEY").unwrap_or_default()),
            service_keys,
            workspace_isolation,
            oidc_providers,
        }
    }

    /// `true` when service-key header projection is enabled (at least one key set).
    pub fn service_key_projection_enabled(&self) -> bool {
        !self.master_key.is_empty() || !self.service_keys.is_empty()
    }

    /// `true` when external OIDC token verification is configured.
    pub fn oidc_enabled(&self) -> bool {
        !self.oidc_providers.is_empty()
    }
}

fn split_list(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(str::to_string)
        .collect()
}

fn parse_service_keys(raw: &str) -> Option<std::collections::BTreeMap<String, Secret>> {
    match serde_json::from_str::<std::collections::BTreeMap<String, String>>(raw) {
        Ok(map) => {
            let clean = map
                .into_iter()
                .filter(|(tenant, key)| {
                    !tenant.trim().is_empty()
                        && tenant.chars().count() <= 200
                        && !key.trim().is_empty()
                })
                .map(|(tenant, key)| (tenant, Secret::new(key)))
                .collect();
            Some(clean)
        }
        Err(error) => {
            tracing::warn!(error = %error, "BYRAG_TENANT_SERVICE_KEYS must be a JSON object of tenant -> key");
            None
        }
    }
}

fn parse_oidc_providers(raw: &str) -> Option<Vec<OidcProviderConfig>> {
    #[derive(serde::Deserialize)]
    struct RawProvider {
        issuer: String,
        #[serde(default)]
        audience: serde_json::Value,
        #[serde(default)]
        audiences: Vec<String>,
        #[serde(default)]
        jwks_url: Option<String>,
        #[serde(default)]
        tenant_claim: Option<String>,
        #[serde(default)]
        workspace_claim: Option<String>,
        #[serde(default)]
        user_claim: Option<String>,
        #[serde(default)]
        leeway_secs: Option<u64>,
        #[serde(default)]
        jwks_cache_ttl_secs: Option<u64>,
    }

    let items: Vec<RawProvider> = match serde_json::from_str(raw) {
        Ok(items) => items,
        Err(error) => {
            tracing::warn!(error = %error, "BYRAG_OIDC_PROVIDERS must be a JSON array of provider objects");
            return None;
        }
    };

    let mut providers = Vec::new();
    for item in items {
        let issuer = OidcProviderConfig::normalized_issuer(&item.issuer);
        if issuer.is_empty() {
            continue;
        }
        let mut audiences = item.audiences;
        match &item.audience {
            serde_json::Value::String(value) => {
                audiences.extend(split_list(value));
            }
            serde_json::Value::Array(values) => {
                for value in values {
                    if let Some(text) = value.as_str() {
                        audiences.extend(split_list(text));
                    }
                }
            }
            _ => {}
        }
        audiences.retain(|aud| !aud.trim().is_empty());
        audiences.sort();
        audiences.dedup();
        if audiences.is_empty() {
            tracing::warn!(issuer = %issuer, "OIDC provider has no audience configured; skipping");
            continue;
        }
        let jwks_url = item
            .jwks_url
            .filter(|url| !url.trim().is_empty())
            .unwrap_or_else(|| format!("{issuer}/.well-known/jwks.json"));
        let workspace_claim = item
            .workspace_claim
            .map(|claim| claim.trim().to_string())
            .filter(|claim| !claim.is_empty());
        providers.push(OidcProviderConfig {
            issuer,
            audiences,
            jwks_url,
            tenant_claim: item
                .tenant_claim
                .map(|claim| claim.trim().to_string())
                .filter(|claim| !claim.is_empty())
                .unwrap_or_else(|| "tenant_id".to_string()),
            workspace_claim,
            user_claim: item
                .user_claim
                .map(|claim| claim.trim().to_string())
                .filter(|claim| !claim.is_empty())
                .unwrap_or_else(|| "sub".to_string()),
            leeway_secs: item.leeway_secs.unwrap_or(30),
            jwks_cache_ttl_secs: item.jwks_cache_ttl_secs.unwrap_or(300).max(1),
        });
    }
    Some(providers)
}

/// Complete service configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// `BYRAG_BIND`.
    pub bind: String,
    /// Authentication.
    pub auth: AuthConfig,
    /// Enterprise tenant projection & external OIDC settings.
    pub projection: TenantProjectionConfig,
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
    /// `VECTOR_BACKEND` / `BYRAG_VECTOR_BACKEND` (`"qdrant"` default — Rust's vector store — or `"faiss"` / `"rust"`).
    pub vector_backend: String,
    /// `QDRANT_COLLECTION_PREFIX` (default `"byrag"`).
    pub qdrant_collection_prefix: String,
    /// `JOB_LEASE_SECONDS` (default 60, minimum 2).
    pub job_lease_seconds: u64,
    /// `JOB_HEARTBEAT_TTL` (default 20, minimum 2).
    pub job_heartbeat_ttl: u64,
    /// `JOB_MAX_ATTEMPTS` (default 3, minimum 1).
    pub job_max_attempts: u32,
    /// `JOB_STALE_AFTER_SECONDS` (stale `running` record age threshold when heartbeat missing; default `2 * JOB_LEASE_SECONDS`).
    pub job_stale_after_seconds: u64,
    /// `JOB_RECOVERY_INTERVAL_SECS` (periodic stale-job recovery scan interval; default 30, `0` disables periodic scan).
    pub job_recovery_interval_secs: u64,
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
            projection: TenantProjectionConfig::from_env(&env),
            llm: resolve_llm_config(&lookup),
            embedding: resolve_embedding_config(
                &lookup,
                env.number("EMBEDDING_MAX_WORKERS", 4.0).clamp(1.0, 32.0) as usize,
            ),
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
                    .unwrap_or_else(|| {
                        let prefix = env.text("QDRANT_COLLECTION_PREFIX").unwrap_or_else(|| "byrag".to_string());
                        format!("{prefix}_documents")
                    }),
                questions_collection: env
                    .text("QDRANT_QUESTIONS_COLLECTION")
                    .unwrap_or_else(|| {
                        let prefix = env.text("QDRANT_COLLECTION_PREFIX").unwrap_or_else(|| "byrag".to_string());
                        format!("{prefix}_questions")
                    }),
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
                vector_backend: {
                    let raw = env.text("BYRAG_VECTOR_BACKEND").or_else(|| env.text("VECTOR_BACKEND")).unwrap_or_else(|| "qdrant".to_string());
                    match raw.to_ascii_lowercase().as_str() {
                        "faiss" | "local" => "faiss".to_string(),
                        "rust" => "rust".to_string(),
                        _ => "qdrant".to_string(),
                    }
                },
                qdrant_collection_prefix: env.text("QDRANT_COLLECTION_PREFIX").unwrap_or_else(|| "byrag".to_string()),
                job_lease_seconds: env.number("JOB_LEASE_SECONDS", 60.0).max(2.0) as u64,
                job_heartbeat_ttl: env.number("JOB_HEARTBEAT_TTL", 20.0).max(2.0) as u64,
                job_max_attempts: env.number("JOB_MAX_ATTEMPTS", 3.0).max(1.0) as u32,
                job_stale_after_seconds: env.number(
                    "JOB_STALE_AFTER_SECONDS",
                    2.0 * env.number("JOB_LEASE_SECONDS", 60.0).max(2.0),
                ).max(1.0) as u64,
                job_recovery_interval_secs: env.number("JOB_RECOVERY_INTERVAL_SECS", 30.0).max(0.0) as u64,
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
        assert_eq!(config.llm.reasoning_effort, None);
        assert_eq!(config.embedding.model, "all-MiniLM-L6-v2");
        assert_eq!(config.embedding.provider, "local");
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
        // model_config.py only reads LLM_REASONING_EFFORT for `openai_responses`.
        assert_eq!(config.llm.reasoning_effort, None);
        let resp_cfg = Config::from_lookup(|k| [("LLM_PROVIDER", "responses"), ("LLM_BASE_URL", "http://llm.invalid/v1"), ("LLM_REASONING_EFFORT", "HIGH")].iter().find(|(key, _)| *key == k).map(|(_, v)| (*v).to_string()));
        assert_eq!(resp_cfg.llm.reasoning_effort.as_deref(), Some("high"));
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
        assert!(LlmProvider::parse_strict("something-else").is_err());
        assert_eq!(LlmProvider::parse_strict("claude").unwrap(), LlmProvider::Anthropic);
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
        // Invalid provider is a config error, never silent fallback.
        let bad = config(&[("LLM_PROVIDER", "custom-typo"), ("LLM_BASE_URL", "https://gateway.test/v1"), ("LLM_MODEL", "m")]);
        assert!(bad.llm.config_error.is_some());
        assert!(!bad.llm.is_configured());
        assert_eq!(LlmProvider::parse("azure"), LlmProvider::AzureOpenAi);
        assert_eq!(LlmProvider::parse("openai"), LlmProvider::OpenAiCompatible);
    }
}
