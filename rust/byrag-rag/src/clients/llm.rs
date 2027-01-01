//! LLM client: OpenAI Responses API (default) or Chat Completions.
//!
//! Reasoning deployments (gpt-5*, o1*, o3*, o4*, anything containing "muse")
//! reject `temperature` and spend part of the output budget on hidden reasoning,
//! so they are sent `reasoning: {effort}` and at least 1024 output tokens.

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};

use super::{body_snippet, build_client, json_headers};
use crate::config::{LlmConfig, LlmProvider};
use crate::error::{ApiError, ApiResult};
use crate::metrics::{Counter, Metrics};
use crate::util::{backoff_with_jitter, is_retryable_status, join_url};

/// Minimum output budget for reasoning models.
pub const REASONING_MIN_TOKENS: u32 = 1024;
/// Minimum output budget for non-reasoning models on the Responses API.
pub const MIN_OUTPUT_TOKENS: u32 = 256;
/// Reasoning efforts accepted by the Responses API.
pub const REASONING_EFFORTS: [&str; 4] = ["minimal", "low", "medium", "high"];

/// `true` for reasoning deployments: `gpt-5*`, `o1*`, `o3*`, `o4*`, or a name containing `muse`.
pub fn is_reasoning_model(model: &str) -> bool {
    let name = model.to_ascii_lowercase();
    name.starts_with("gpt-5")
        || name.starts_with("o1")
        || name.starts_with("o3")
        || name.starts_with("o4")
        || name.contains("muse")
}

/// Message author.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// System instructions.
    System,
    /// End user.
    User,
    /// Model turn (used for few-shot style prompts).
    Assistant,
}

/// One chat message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Author.
    pub role: Role,
    /// Text content.
    pub content: String,
}

impl Message {
    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
        }
    }

    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
        }
    }

    /// An assistant message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
        }
    }
}

/// Generation knobs.
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionOptions {
    /// Output token budget.
    pub max_tokens: u32,
    /// Sampling temperature (ignored for reasoning models).
    pub temperature: f64,
    /// Ask the model for a JSON object (Responses API: appended to the instructions).
    pub json_object: bool,
}

impl Default for CompletionOptions {
    fn default() -> Self {
        Self {
            max_tokens: 1024,
            temperature: 0.3,
            json_object: false,
        }
    }
}

/// A finished completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// Assistant text.
    pub text: String,
    /// `usage.total_tokens`, when reported.
    pub total_tokens: u64,
}

/// Build the Responses API payload.
///
/// System messages are joined into `instructions`; everything else becomes
/// `input`. Reasoning models get `reasoning` and never `temperature`.
pub fn responses_payload(
    model: &str,
    messages: &[Message],
    options: &CompletionOptions,
    reasoning_effort: Option<&str>,
    stream: bool,
) -> Value {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut input: Vec<Value> = Vec::new();
    for message in messages {
        match message.role {
            Role::System => {
                if !message.content.is_empty() {
                    system_parts.push(&message.content);
                }
            }
            Role::User | Role::Assistant => {
                input.push(json!({ "role": message.role, "content": message.content }));
            }
        }
    }
    if options.json_object {
        system_parts.push("IMPORTANT: Return ONLY a valid JSON object with no markdown fences or extra text.");
    }
    if input.is_empty() {
        input.push(json!({ "role": "user", "content": "" }));
    }

    let reasoning = is_reasoning_model(model);
    let min_budget = if reasoning { REASONING_MIN_TOKENS } else { MIN_OUTPUT_TOKENS };
    let mut payload = json!({
        "model": model,
        "input": input,
        "max_output_tokens": options.max_tokens.max(min_budget),
        "stream": stream,
    });
    if !system_parts.is_empty() {
        payload["instructions"] = Value::String(system_parts.join("\n\n"));
    }
    if reasoning {
        if let Some(effort) = reasoning_effort {
            if REASONING_EFFORTS.contains(&effort) {
                payload["reasoning"] = json!({ "effort": effort });
            }
        }
    } else {
        payload["temperature"] = json!(options.temperature);
    }
    payload
}

/// Build the Chat Completions payload.
pub fn chat_payload(model: &str, messages: &[Message], options: &CompletionOptions, stream: bool) -> Value {
    let reasoning = is_reasoning_model(model);
    let rendered: Vec<Value> = messages
        .iter()
        .map(|message| json!({ "role": message.role, "content": message.content }))
        .collect();
    let mut payload = json!({ "model": model, "messages": rendered, "n": 1, "stream": stream });
    if reasoning {
        payload["max_completion_tokens"] = json!(options.max_tokens.max(REASONING_MIN_TOKENS));
    } else {
        payload["max_tokens"] = json!(options.max_tokens);
        payload["temperature"] = json!(options.temperature);
    }
    if options.json_object {
        payload["response_format"] = json!({ "type": "json_object" });
    }
    payload
}

/// Extract the final assistant text from a Responses API body.
///
/// Prefers `output_text`; otherwise concatenates `output[].content[].text` of
/// `message` items. A body that only contains reasoning output is an error.
pub fn extract_responses_text(body: &Value) -> ApiResult<String> {
    if let Some(text) = body.get("output_text").and_then(Value::as_str) {
        if !text.trim().is_empty() {
            return Ok(text.trim().to_string());
        }
    }

    let mut texts: Vec<&str> = Vec::new();
    let mut saw_reasoning = false;
    for item in body.get("output").and_then(Value::as_array).into_iter().flatten() {
        match item.get("type").and_then(Value::as_str) {
            Some("message") | None => {
                for part in item.get("content").and_then(Value::as_array).into_iter().flatten() {
                    let kind = part.get("type").and_then(Value::as_str);
                    if matches!(kind, Some("output_text") | Some("text")) {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                texts.push(text);
                            }
                        }
                    }
                }
            }
            Some("reasoning") => saw_reasoning = true,
            Some(_) => {}
        }
    }
    let joined = texts.concat();
    if !joined.trim().is_empty() {
        return Ok(joined.trim().to_string());
    }
    let hint = if saw_reasoning {
        "only reasoning output was returned"
    } else {
        "no message output was returned"
    };
    Err(ApiError::upstream(
        "llm",
        format!("Responses API returned no final message text ({hint}; increase max_output_tokens or lower reasoning effort)"),
    ))
}

/// Extract the assistant text from a Chat Completions body.
pub fn extract_chat_text(body: &Value) -> ApiResult<String> {
    let content = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str);
    match content {
        Some(text) if !text.trim().is_empty() => Ok(text.trim().to_string()),
        _ => Err(ApiError::upstream("llm", "chat completion returned no message content")),
    }
}

fn total_tokens(body: &Value) -> u64 {
    body.get("usage")
        .and_then(|usage| usage.get("total_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}

/// A stream of text deltas from the LLM.
pub type DeltaStream = Pin<Box<dyn Stream<Item = ApiResult<String>> + Send>>;

/// Which wire protocol a stream speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    /// Responses API (`response.output_text.delta`).
    Responses,
    /// Chat Completions (`choices[0].delta.content`).
    Chat,
}

/// Turn a byte stream of SSE frames into text deltas.
///
/// Handles frames split across chunks, `event:` lines, keep-alive comments and
/// `[DONE]`. A stream that ends without any text yields one error item.
pub fn sse_deltas<S>(byte_stream: S, wire: Wire) -> impl Stream<Item = ApiResult<String>>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
{
    struct State<S> {
        stream: Pin<Box<S>>,
        wire: Wire,
        buffer: Vec<u8>,
        event: Option<String>,
        emitted: bool,
    }

    fn take_line(buffer: &mut Vec<u8>) -> Option<Vec<u8>> {
        let position = buffer.iter().position(|byte| *byte == b'\n')?;
        let mut line: Vec<u8> = buffer.drain(..=position).collect();
        line.pop();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        Some(line)
    }

    /// Returns `Some(delta)` for a text delta, `None` to keep reading.
    fn handle_line(line: &[u8], event: &mut Option<String>, wire: Wire) -> ApiResult<Option<String>> {
        let line = String::from_utf8_lossy(line);
        let line = line.trim();
        if line.is_empty() || line.starts_with(':') {
            return Ok(None);
        }
        if let Some(rest) = line.strip_prefix("event:") {
            *event = Some(rest.trim().to_string());
            return Ok(None);
        }
        let Some(data) = line.strip_prefix("data:") else {
            return Ok(None);
        };
        let data = data.trim();
        if data == "[DONE]" {
            return Ok(None);
        }
        let Ok(payload) = serde_json::from_str::<Value>(data) else {
            return Ok(None);
        };
        let kind = payload
            .get("type")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| event.clone())
            .unwrap_or_default();
        if kind == "error" || kind == "response.failed" || kind == "response.error" {
            let message = payload
                .get("error")
                .and_then(|error| error.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("stream error");
            return Err(ApiError::upstream("llm", format!("stream failed: {message}")));
        }
        match wire {
            Wire::Responses => {
                if kind == "response.output_text.delta" {
                    if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                        if !delta.is_empty() {
                            return Ok(Some(delta.to_string()));
                        }
                    }
                }
            }
            Wire::Chat => {
                let delta = payload
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|choices| choices.first())
                    .and_then(|choice| choice.get("delta"))
                    .and_then(|delta| delta.get("content"))
                    .and_then(Value::as_str);
                if let Some(delta) = delta {
                    if !delta.is_empty() {
                        return Ok(Some(delta.to_string()));
                    }
                }
            }
        }
        Ok(None)
    }

    let state = State {
        stream: Box::pin(byte_stream),
        wire,
        buffer: Vec::new(),
        event: None,
        emitted: false,
    };

    futures_util::stream::unfold(state, |mut state| async move {
        loop {
            if let Some(line) = take_line(&mut state.buffer) {
                match handle_line(&line, &mut state.event, state.wire) {
                    Ok(Some(delta)) => {
                        state.emitted = true;
                        return Some((Ok(delta), state));
                    }
                    Ok(None) => continue,
                    Err(error) => {
                        state.emitted = true;
                        return Some((Err(error), state));
                    }
                }
            }
            match state.stream.next().await {
                Some(Ok(bytes)) => state.buffer.extend_from_slice(&bytes),
                Some(Err(error)) => {
                    state.emitted = true;
                    return Some((Err(ApiError::upstream("llm", error)), state));
                }
                None => {
                    if state.emitted {
                        return None;
                    }
                    state.emitted = true;
                    return Some((
                        Err(ApiError::upstream("llm", "stream ended without any text output")),
                        state,
                    ));
                }
            }
        }
    })
}

/// Client for the configured LLM.
pub struct LlmClient {
    config: LlmConfig,
    http: reqwest::Client,
    metrics: Arc<Metrics>,
}

impl LlmClient {
    /// Build the client from configuration.
    pub fn new(config: LlmConfig, metrics: Arc<Metrics>) -> ApiResult<Self> {
        let http = build_client(config.timeout)?;
        Ok(Self {
            config,
            http,
            metrics,
        })
    }

    /// `true` when a base URL and a model are configured.
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    /// The configured model name.
    pub fn model(&self) -> Option<&str> {
        self.config.model.as_deref()
    }

    /// The configured provider.
    pub fn provider(&self) -> LlmProvider {
        self.config.provider
    }

    fn endpoint(&self) -> ApiResult<(String, String)> {
        let base = self.config.base_url.as_deref().ok_or_else(|| {
            ApiError::unavailable("LLM is not configured (set LLM_BASE_URL and LLM_MODEL)")
        })?;
        let model = self
            .config
            .model
            .clone()
            .ok_or_else(|| ApiError::unavailable("LLM is not configured (set LLM_MODEL)"))?;
        if self.config.provider == LlmProvider::AzureOpenAi {
            let clean = base.trim_end_matches('/');
            // Support either an already-deployment-scoped base URL or a bare Azure endpoint.
            let url = if clean.contains("/openai/deployments/") {
                if clean.ends_with("/chat/completions") {
                    format!("{clean}?api-version={}", self.config.azure_api_version)
                } else {
                    format!("{clean}/chat/completions?api-version={}", self.config.azure_api_version)
                }
            } else {
                format!(
                    "{clean}/openai/deployments/{model}/chat/completions?api-version={}",
                    self.config.azure_api_version
                )
            };
            return Ok((url, model));
        }
        let path = match self.config.provider {
            LlmProvider::OpenAiResponses => "responses",
            LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi => "chat/completions",
        };
        Ok((join_url(base, path), model))
    }

    fn payload(&self, model: &str, messages: &[Message], options: &CompletionOptions, stream: bool) -> Value {
        match self.config.provider {
            LlmProvider::OpenAiResponses => responses_payload(
                model,
                messages,
                options,
                self.config.reasoning_effort.as_deref(),
                stream,
            ),
            LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi => chat_payload(model, messages, options, stream),
        }
    }

    fn auth_headers(&self) -> ApiResult<reqwest::header::HeaderMap> {
        if self.config.provider == LlmProvider::AzureOpenAi {
            let mut headers = reqwest::header::HeaderMap::new();
            headers.insert(
                reqwest::header::CONTENT_TYPE,
                reqwest::header::HeaderValue::from_static("application/json"),
            );
            if !self.config.api_key.is_empty() {
                let value = reqwest::header::HeaderValue::from_str(self.config.api_key.expose())
                    .map_err(|_| ApiError::internal("api-key header", "invalid characters"))?;
                headers.insert("api-key", value);
            }
            return Ok(headers);
        }
        json_headers(&self.config.api_key)
    }

    /// One completion, retried on 429 / 5xx / transport errors.
    pub async fn complete(&self, messages: &[Message], options: &CompletionOptions) -> ApiResult<Completion> {
        let (url, model) = self.endpoint()?;
        let payload = self.payload(&model, messages, options, false);
        let headers = self.auth_headers()?;
        self.metrics.llm_calls_total.inc();
        let body = self.send(&url, &headers, &payload).await?;
        let text = match self.config.provider {
            LlmProvider::OpenAiResponses => extract_responses_text(&body)?,
            LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi => extract_chat_text(&body)?,
        };
        let tokens = total_tokens(&body);
        self.metrics.llm_tokens_total.add(tokens);
        Ok(Completion {
            text,
            total_tokens: tokens,
        })
    }

    async fn send(&self, url: &str, headers: &reqwest::header::HeaderMap, payload: &Value) -> ApiResult<Value> {
        let mut last_error: Option<ApiError> = None;
        for attempt in 0..=self.config.max_retries {
            let response = self.http.post(url).headers(headers.clone()).json(payload).send().await;
            match response {
                Ok(response) if response.status().is_success() => {
                    return response
                        .json::<Value>()
                        .await
                        .map_err(|err| ApiError::upstream("llm", format!("invalid JSON body: {err}")));
                }
                Ok(response) => {
                    let status = response.status();
                    let snippet = body_snippet(&response.text().await.unwrap_or_default());
                    let error = ApiError::upstream("llm", format!("HTTP {status}: {snippet}"));
                    if is_retryable_status(status) && attempt < self.config.max_retries {
                        tracing::warn!(status = %status, attempt, "llm call failed; retrying");
                        tokio::time::sleep(backoff_with_jitter(attempt, 200, 2000)).await;
                        last_error = Some(error);
                    } else {
                        self.metrics.llm_errors_total.inc();
                        return Err(error);
                    }
                }
                Err(err) => {
                    let error = ApiError::upstream("llm", err);
                    if attempt < self.config.max_retries {
                        tracing::warn!(attempt, "llm request failed; retrying");
                        tokio::time::sleep(backoff_with_jitter(attempt, 200, 2000)).await;
                        last_error = Some(error);
                    } else {
                        self.metrics.llm_errors_total.inc();
                        return Err(error);
                    }
                }
            }
        }
        self.metrics.llm_errors_total.inc();
        Err(last_error.unwrap_or_else(|| ApiError::upstream("llm", "request failed")))
    }

    /// A stream of text deltas. Connection errors are returned before the first delta.
    pub async fn stream(
        &self,
        messages: &[Message],
        options: &CompletionOptions,
    ) -> ApiResult<DeltaStream> {
        let (url, model) = self.endpoint()?;
        let payload = self.payload(&model, messages, options, true);
        let headers = self.auth_headers()?;
        self.metrics.llm_calls_total.inc();

        let mut last_error: Option<ApiError> = None;
        for attempt in 0..=self.config.max_retries {
            let response = self.http.post(&url).headers(headers.clone()).json(&payload).send().await;
            match response {
                Ok(response) if response.status().is_success() => {
                    let wire = match self.config.provider {
                        LlmProvider::OpenAiResponses => Wire::Responses,
                        LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi => Wire::Chat,
                    };
                    return Ok(Box::pin(sse_deltas(response.bytes_stream(), wire)));
                }
                Ok(response) => {
                    let status = response.status();
                    let snippet = body_snippet(&response.text().await.unwrap_or_default());
                    let error = ApiError::upstream("llm", format!("HTTP {status}: {snippet}"));
                    if is_retryable_status(status) && attempt < self.config.max_retries {
                        tokio::time::sleep(backoff_with_jitter(attempt, 200, 2000)).await;
                        last_error = Some(error);
                    } else {
                        self.metrics.llm_errors_total.inc();
                        return Err(error);
                    }
                }
                Err(err) => {
                    let error = ApiError::upstream("llm", err);
                    if attempt < self.config.max_retries {
                        tokio::time::sleep(backoff_with_jitter(attempt, 200, 2000)).await;
                        last_error = Some(error);
                    } else {
                        self.metrics.llm_errors_total.inc();
                        return Err(error);
                    }
                }
            }
        }
        self.metrics.llm_errors_total.inc();
        Err(last_error.unwrap_or_else(|| ApiError::upstream("llm", "request failed")))
    }

    /// Total timeout configured for one LLM call.
    pub fn timeout(&self) -> Duration {
        self.config.timeout
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> CompletionOptions {
        CompletionOptions {
            max_tokens: 512,
            temperature: 0.3,
            json_object: false,
        }
    }

    #[test]
    fn reasoning_models_are_detected_case_insensitively() {
        for name in [
            "gpt-5",
            "GPT-5-mini",
            "o1",
            "o3-mini",
            "O4",
            "meta-models/Muse-Glimmer-1.5-30B",
            "muse",
        ] {
            assert!(is_reasoning_model(name), "{name}");
        }
        for name in ["gpt-4o", "qwen-72b", "llama-3", "o2", "nemotron"] {
            assert!(!is_reasoning_model(name), "{name}");
        }
    }

    #[test]
    fn muse_responses_payload_shape() {
        let messages = [
            Message::system("system one"),
            Message::system("system two"),
            Message::user("hello"),
            Message::assistant("hi"),
        ];
        let payload = responses_payload("meta-models/Muse-Glimmer-1.5-30B", &messages, &options(), Some("low"), false);
        assert_eq!(payload["model"], "meta-models/Muse-Glimmer-1.5-30B");
        assert_eq!(payload["instructions"], "system one\n\nsystem two");
        assert_eq!(payload["input"][0]["role"], "user");
        assert_eq!(payload["input"][0]["content"], "hello");
        assert_eq!(payload["input"][1]["role"], "assistant");
        assert_eq!(payload["input"].as_array().unwrap().len(), 2);
        assert_eq!(payload["max_output_tokens"], 1024, "reasoning budget floor");
        assert_eq!(payload["reasoning"]["effort"], "low");
        assert_eq!(payload["stream"], false);
        assert!(payload.get("temperature").is_none(), "reasoning models must not get temperature");
    }

    #[test]
    fn non_reasoning_responses_payload_keeps_temperature() {
        let payload = responses_payload("gpt-4o", &[Message::user("hi")], &options(), Some("low"), false);
        assert_eq!(payload["temperature"], 0.3);
        assert_eq!(payload["max_output_tokens"], 512);
        assert!(payload.get("reasoning").is_none());
        assert!(payload.get("instructions").is_none());
        assert_eq!(payload["input"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn invalid_reasoning_effort_is_omitted() {
        let payload = responses_payload("muse", &[Message::user("hi")], &options(), Some("extreme"), false);
        assert!(payload.get("reasoning").is_none());
    }

    #[test]
    fn json_object_mode_appends_an_instruction() {
        let payload = responses_payload(
            "gpt-4o",
            &[Message::system("be brief"), Message::user("hi")],
            &CompletionOptions {
                json_object: true,
                ..options()
            },
            None,
            false,
        );
        let instructions = payload["instructions"].as_str().unwrap();
        assert!(instructions.starts_with("be brief\n\n"));
        assert!(instructions.contains("valid JSON object"));
    }

    #[test]
    fn empty_input_gets_a_placeholder() {
        let payload = responses_payload("gpt-4o", &[Message::system("only system")], &options(), None, false);
        assert_eq!(payload["input"][0]["content"], "");
    }

    #[test]
    fn chat_payload_shape() {
        let messages = [Message::system("s"), Message::user("u")];
        let reasoning = chat_payload("muse", &messages, &options(), true);
        assert_eq!(reasoning["max_completion_tokens"], 1024);
        assert!(reasoning.get("temperature").is_none());
        assert!(reasoning.get("max_tokens").is_none());
        assert_eq!(reasoning["stream"], true);
        assert_eq!(reasoning["messages"][0]["role"], "system");
        assert_eq!(reasoning["n"], 1);

        let plain = chat_payload("gpt-4o", &messages, &options(), false);
        assert_eq!(plain["max_tokens"], 512);
        assert_eq!(plain["temperature"], 0.3);
        assert!(plain.get("max_completion_tokens").is_none());
    }

    #[test]
    fn responses_text_extraction() {
        let direct = json!({ "output_text": "  hello  " });
        assert_eq!(extract_responses_text(&direct).unwrap(), "hello");

        let nested = json!({
            "output": [
                { "type": "reasoning", "summary": [] },
                { "type": "message", "content": [
                    { "type": "output_text", "text": "part one " },
                    { "type": "refusal", "refusal": "no" },
                    { "type": "output_text", "text": "part two" }
                ]}
            ]
        });
        assert_eq!(extract_responses_text(&nested).unwrap(), "part one part two");
    }

    #[test]
    fn reasoning_only_output_is_a_clear_error() {
        let body = json!({ "output": [{ "type": "reasoning", "summary": [] }] });
        let error = extract_responses_text(&body).unwrap_err();
        assert!(error.to_string().contains("only reasoning output"), "{error}");
        let empty = json!({ "output": [] });
        assert!(extract_responses_text(&empty).is_err());
    }

    #[test]
    fn chat_text_extraction() {
        let body = json!({ "choices": [{ "message": { "content": " answer " } }] });
        assert_eq!(extract_chat_text(&body).unwrap(), "answer");
        assert!(extract_chat_text(&json!({ "choices": [] })).is_err());
        assert!(extract_chat_text(&json!({ "choices": [{ "message": { "content": null } }] })).is_err());
    }

    async fn collect(chunks: Vec<&'static str>, wire: Wire) -> Vec<ApiResult<String>> {
        let stream = futures_util::stream::iter(
            chunks
                .into_iter()
                .map(|chunk| Ok::<_, reqwest::Error>(Bytes::from_static(chunk.as_bytes()))),
        );
        sse_deltas(stream, wire).collect::<Vec<_>>().await
    }

    #[tokio::test]
    async fn responses_stream_deltas_are_extracted_across_chunk_boundaries() {
        let items = collect(
            vec![
                "event: response.output_text.delta\ndata: {\"type\":\"response.out",
                "put_text.delta\",\"delta\":\"你\"}\n\n",
                ": keep-alive\n\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"好\"}\r\n\r\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"total_tokens\":9}}}\n\n",
                "data: [DONE]\n\n",
            ],
            Wire::Responses,
        )
        .await;
        let texts: Vec<String> = items.into_iter().map(|item| item.unwrap()).collect();
        assert_eq!(texts, ["你", "好"]);
    }

    #[tokio::test]
    async fn chat_stream_deltas_are_extracted() {
        let items = collect(
            vec![
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
                "data: [DONE]\n\n",
            ],
            Wire::Chat,
        )
        .await;
        let texts: Vec<String> = items.into_iter().map(|item| item.unwrap()).collect();
        assert_eq!(texts, ["a", "b"]);
    }

    #[tokio::test]
    async fn empty_stream_reports_an_error_once() {
        let items = collect(vec!["data: [DONE]\n\n"], Wire::Responses).await;
        assert_eq!(items.len(), 1);
        assert!(items[0].is_err());
    }

    #[tokio::test]
    async fn stream_error_frames_surface_as_errors() {
        let items = collect(
            vec!["event: error\ndata: {\"error\":{\"message\":\"boom\"}}\n\n"],
            Wire::Responses,
        )
        .await;
        assert_eq!(items.len(), 1);
        assert!(items[0].as_ref().unwrap_err().to_string().contains("boom"));
    }
}

#[cfg(test)]
mod azure_tests {
    use super::*;
    use crate::config::Secret;
    use std::time::Duration;

    #[test]
    fn azure_endpoint_and_api_key_header_are_used() {
        let cfg = LlmConfig {
            provider: LlmProvider::AzureOpenAi,
            base_url: Some("https://example.openai.azure.com".to_string()),
            api_key: Secret::new("az-secret"),
            model: Some("gpt-4o".to_string()),
            timeout: Duration::from_secs(5),
            reasoning_effort: None,
            max_retries: 0,
            answer_max_tokens: 256,
            azure_api_version: "2024-10-21".to_string(),
        };
        let client = LlmClient::new(cfg, crate::metrics::Metrics::shared()).unwrap();
        let (url, model) = client.endpoint().unwrap();
        assert_eq!(url, "https://example.openai.azure.com/openai/deployments/gpt-4o/chat/completions?api-version=2024-10-21");
        assert_eq!(model, "gpt-4o");
        let headers = client.auth_headers().unwrap();
        assert_eq!(headers.get("api-key").unwrap(), "az-secret");
        assert!(headers.get("authorization").is_none());
        let payload = client.payload(&model, &[Message::user("hi")], &CompletionOptions { max_tokens: 64, temperature: 0.2, json_object: true }, false);
        assert_eq!(payload["max_tokens"], 64);
        assert_eq!(payload["response_format"]["type"], "json_object");
    }
}

