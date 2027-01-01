//! LLM client for the OpenAI Responses API and OpenAI-compatible Chat
//! Completions.
//!
//! Payload rules follow the Python `azure_client.py`:
//! - Responses API: system messages are joined into `instructions`, the rest
//!   become `input`; reasoning models get `reasoning.effort`, a 1024-token
//!   output floor and **no** `temperature`; other models get `temperature`
//!   and no `reasoning` object.
//! - Chat Completions: reasoning models get `max_completion_tokens`, all
//!   others get `max_tokens` plus `temperature`.
//!
//! Submodules: [`payload`] builds request bodies, [`extract`] reads final text
//! out of responses, [`sse`] turns a server-sent-events body into a stream.

use std::sync::Arc;
use std::time::Duration;

use futures_util::Stream;
use serde_json::Value;

use crate::config::{LlmConfig, LlmProvider, Secret};
use crate::error::ModelError;
use crate::http;

mod extract;
mod payload;
mod sse;

/// Logical service name used in errors.
const SERVICE: &str = "llm";

/// First retry delay; each retry doubles it up to [`RETRY_CAP`].
const RETRY_BASE: Duration = Duration::from_millis(500);
/// Upper bound for one LLM retry delay.
const RETRY_CAP: Duration = Duration::from_secs(5);
/// Growth factor between LLM retries.
const RETRY_FACTOR: f64 = 2.0;
/// Fraction of a retry delay that jitter may add or remove.
const RETRY_JITTER: f64 = 0.25;

/// Message author.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LlmRole {
    /// System / developer instructions.
    System,
    /// End-user turn.
    User,
    /// Assistant turn.
    Assistant,
}

impl LlmRole {
    /// Wire name (`"system"`, `"user"`, `"assistant"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One chat message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LlmMessage {
    /// Author.
    pub role: LlmRole,
    /// Plain-text content.
    pub content: String,
}

impl LlmMessage {
    /// Build a message.
    pub fn new(role: LlmRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// System message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(LlmRole::System, content)
    }

    /// User message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(LlmRole::User, content)
    }

    /// Assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(LlmRole::Assistant, content)
    }
}

/// True for OpenAI-style reasoning deployments (`gpt-5*`, `o1*`, `o3*`,
/// `o4*`, and anything containing `muse`).
pub fn is_reasoning_model(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.starts_with("gpt-5")
        || name.starts_with("o1")
        || name.starts_with("o3")
        || name.starts_with("o4")
        || name.contains("muse")
}

/// Client for the configured LLM provider.
///
/// Clone is cheap: the inner state is shared.
#[derive(Debug, Clone)]
pub struct LlmClient {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    http: reqwest::Client,
    provider: LlmProvider,
    base_url: Option<String>,
    api_key: Secret,
    model: Option<String>,
    effort: String,
    temperature: f64,
    max_retries: u32,
}

impl LlmClient {
    /// Build the client from environment variables.
    pub fn from_env() -> Result<Self, ModelError> {
        Self::new(LlmConfig::from_env())
    }

    /// Build the client from an explicit configuration.
    pub fn new(cfg: LlmConfig) -> Result<Self, ModelError> {
        let inner = Inner {
            http: http::build_client(SERVICE, cfg.timeout)?,
            provider: cfg.provider,
            base_url: cfg
                .base_url
                .map(|b| b.trim().trim_end_matches('/').to_string())
                .filter(|b| !b.is_empty()),
            api_key: cfg.api_key,
            model: cfg
                .model
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty()),
            effort: cfg.reasoning_effort.trim().to_ascii_lowercase(),
            temperature: cfg.temperature,
            max_retries: cfg.max_retries,
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// True when `name` is a reasoning deployment; see
    /// [`is_reasoning_model`]. Provided as an associated function too, so
    /// callers holding a client do not need to import the free function.
    pub fn is_reasoning_model(name: &str) -> bool {
        is_reasoning_model(name)
    }

    /// Active wire protocol.
    pub fn provider(&self) -> LlmProvider {
        self.inner.provider
    }

    /// Model / deployment name.
    pub fn model(&self) -> Option<&str> {
        self.inner.model.as_deref()
    }

    /// True when both base URL and model are set.
    pub fn is_configured(&self) -> bool {
        self.inner.base_url.is_some() && self.inner.model.is_some()
    }

    /// Run one completion and return the final assistant text.
    ///
    /// `max_output_tokens` is a floor request: it is raised to 1024 for
    /// reasoning models and 256 for others, and `0` means "use the default"
    /// (1024). Transient failures (transport errors, 408, 429, 5xx) are
    /// retried up to `LLM_MAX_RETRIES` times with jittered backoff.
    pub async fn complete(
        &self,
        messages: &[LlmMessage],
        max_output_tokens: u32,
    ) -> Result<String, ModelError> {
        let (url, body) = self.request(messages, max_output_tokens, false)?;
        let body = self.send_with_retry(&url, &body).await?;
        match self.inner.provider {
            LlmProvider::OpenAiResponses => extract::extract_responses_text(&body),
            LlmProvider::OpenAiCompatible => extract::extract_chat_text(&body),
        }
    }

    /// Stream text deltas as they are produced.
    ///
    /// Must be called from within a Tokio runtime. The stream yields `Err`
    /// once and ends if the request fails, the server reports an error, or a
    /// single unterminated SSE line exceeds 1 MiB. Dropping the stream
    /// cancels the underlying request.
    pub fn stream(
        &self,
        messages: &[LlmMessage],
        max_output_tokens: u32,
    ) -> impl Stream<Item = Result<String, ModelError>> + Send + 'static {
        let prepared = self.request(messages, max_output_tokens, true);
        sse::spawn_stream(Arc::clone(&self.inner), prepared)
    }

    /// Endpoint URL and JSON body for a request.
    fn request(
        &self,
        messages: &[LlmMessage],
        max_output_tokens: u32,
        stream: bool,
    ) -> Result<(String, Value), ModelError> {
        let base = self
            .inner
            .base_url
            .as_deref()
            .ok_or_else(|| ModelError::NotConfigured {
                service: SERVICE,
                reason: "LLM_BASE_URL is not set".to_string(),
            })?;
        let model = self
            .inner
            .model
            .as_deref()
            .ok_or_else(|| ModelError::NotConfigured {
                service: SERVICE,
                reason: "LLM_MODEL is not set".to_string(),
            })?;
        let payload = match self.inner.provider {
            LlmProvider::OpenAiResponses => payload::responses_payload(
                model,
                &self.inner.effort,
                self.inner.temperature,
                messages,
                max_output_tokens,
                stream,
            ),
            LlmProvider::OpenAiCompatible => payload::chat_payload(
                model,
                self.inner.temperature,
                messages,
                max_output_tokens,
                stream,
            ),
        };
        let path = match self.inner.provider {
            LlmProvider::OpenAiResponses => "responses",
            LlmProvider::OpenAiCompatible => "chat/completions",
        };
        Ok((http::join(base, path), payload))
    }

    async fn send_with_retry(&self, url: &str, payload: &Value) -> Result<Value, ModelError> {
        let attempts = self.inner.max_retries.saturating_add(1);
        let mut last: Option<ModelError> = None;
        for attempt in 1..=attempts {
            let req = http::bearer(self.inner.http.post(url), &self.inner.api_key).json(payload);
            match req.send().await {
                Ok(resp) if resp.status().is_success() => {
                    return http::read_json::<Value>(SERVICE, resp).await;
                }
                Ok(resp) => {
                    let status = resp.status().as_u16();
                    let err = http::http_error(SERVICE, resp).await;
                    if !is_retryable_status(status) || attempt == attempts {
                        return Err(err);
                    }
                    tracing::warn!(attempt, status, "LLM request failed; retrying");
                    last = Some(err);
                }
                Err(err) => {
                    let err = http::transport(SERVICE, err);
                    if attempt == attempts {
                        return Err(err);
                    }
                    tracing::warn!(attempt, error = %err, "LLM request failed; retrying");
                    last = Some(err);
                }
            }
            tokio::time::sleep(http::backoff_delay(
                attempt,
                RETRY_BASE,
                RETRY_CAP,
                RETRY_FACTOR,
                RETRY_JITTER,
            ))
            .await;
        }
        Err(last.unwrap_or_else(|| http::invalid(SERVICE, "no attempt was made")))
    }
}

/// Statuses worth another attempt: request timeout, rate limit, server errors.
fn is_retryable_status(status: u16) -> bool {
    status == 408 || status == 429 || status >= 500
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reasoning_model_detection() {
        for name in [
            "gpt-5",
            "GPT-5-mini",
            "o1",
            "o3-pro",
            "o4-mini",
            "Muse-Glimmer-1.5",
        ] {
            assert!(is_reasoning_model(name), "{name}");
        }
        for name in ["gpt-4o", "qwen3-32b", "llama-3", "o2", ""] {
            assert!(!is_reasoning_model(name), "{name}");
        }
    }

    #[test]
    fn associated_reasoning_detection_matches_the_free_function() {
        for name in ["gpt-5", "o3", "Muse-Glimmer-1.5", "gpt-4o", "qwen3-32b"] {
            assert_eq!(
                LlmClient::is_reasoning_model(name),
                is_reasoning_model(name),
                "{name}"
            );
        }
    }

    #[test]
    fn retryable_statuses() {
        for status in [408, 429, 500, 502, 503] {
            assert!(is_retryable_status(status), "{status}");
        }
        for status in [200, 400, 401, 404, 409, 422] {
            assert!(!is_retryable_status(status), "{status}");
        }
    }

    #[test]
    fn roles_serialise_in_lower_case() {
        assert_eq!(
            serde_json::to_value(LlmRole::Assistant).expect("json"),
            Value::String("assistant".into())
        );
        assert_eq!(LlmRole::System.as_str(), "system");
        assert_eq!(LlmRole::User.as_str(), "user");
    }
}
