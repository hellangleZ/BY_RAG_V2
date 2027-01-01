//! Multi-provider generation client (`model_config.py` + `azure_client.py`).
//!
//! Protocol and model selection live exclusively in server configuration
//! (`LlmConfig`), never in a model-name heuristic or browser input. Supported
//! wire protocols:
//! * `openai_responses` — `POST <base>/responses`, `instructions` + `input`,
//!   `max_output_tokens`, optional `reasoning: {effort}`, Bearer auth.
//! * `openai_compatible` — `POST <base>/chat/completions`, full `messages`,
//!   `LLM_CHAT_TOKEN_FIELD` (`max_tokens` or `max_completion_tokens`), `response_format`,
//!   Bearer auth.
//! * `azure_openai` — `POST <endpoint>/openai/deployments/<deployment>/chat/completions?api-version=...`,
//!   `api-key` header, Chat payload.
//! * `anthropic` — `POST <base>/messages`, `system` + `messages`, required `max_tokens`,
//!   `x-api-key` and `anthropic-version` headers (no `Authorization`).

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
use crate::util::{backoff_with_jitter, join_url};

/// Minimum output budget applied to reasoning Responses requests when
/// `LLM_MIN_OUTPUT_TOKENS` is unset (`azure_client._messages_to_responses_payload`).
pub const REASONING_MIN_TOKENS: u32 = 1024;
/// Minimum output budget for non-reasoning Responses requests (`LLM_MIN_OUTPUT_TOKENS` overrides).
pub const MIN_OUTPUT_TOKENS: u32 = 1;
/// Reasoning efforts accepted by the Responses API.
pub const REASONING_EFFORTS: [&str; 4] = ["minimal", "low", "medium", "high"];

/// Exact JSON-object rule appended to `system`/`instructions` (`azure_client._JSON_RULE`).
pub const JSON_RULE: &str = "Return one valid JSON object, without Markdown fences or commentary.";

/// Internal detail marker for `azure_client._require_text` failures (empty final text).
pub(crate) const EMPTY_MODEL_OUTPUT_DETAIL: &str = "The generation service returned no final text.";

/// `true` when `err` is a validated completion that contained no final text
/// (as opposed to a transport/truncation/config failure).
pub(crate) fn is_empty_output_error(err: &ApiError) -> bool {
    matches!(err, ApiError::BadGateway { detail, .. } if detail == EMPTY_MODEL_OUTPUT_DETAIL)
}

/// `true` for model names commonly used for reasoning deployments (kept for
/// display/compat helpers; payload construction never branches on model name).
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
    /// Model turn.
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

    fn role_str(&self) -> &'static str {
        match self.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// Generation knobs (`max_tokens = 0` means no application output budget, like Python `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionOptions {
    /// Optional per-request reasoning effort override (`minimal`/`low`/`medium`/`high`).
    pub reasoning_effort: Option<String>,
    /// Output token budget (`0` = omit budget on Responses/Chat/Azure).
    pub max_tokens: u32,
    /// Sampling temperature.
    pub temperature: f64,
    /// Ask the model for a JSON object (`response_format` on Chat, instruction on Responses/Claude).
    pub json_object: bool,
}

impl Default for CompletionOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            max_tokens: 1024,
            temperature: 0.3,
            json_object: false,
        }
    }
}

/// A finished completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// Assistant text (trimmed, non-empty).
    pub text: String,
    /// Total tokens reported by `usage` (`total_tokens` or `input_tokens + output_tokens`).
    pub total_tokens: u64,
}

/// Port of `azure_client._split_messages`.
fn split_messages(messages: &[Message], json_object: bool) -> (String, Vec<Value>) {
    let mut system_parts: Vec<&str> = Vec::new();
    let mut turns: Vec<Value> = Vec::new();
    for message in messages {
        if message.role == Role::System {
            if !message.content.is_empty() {
                system_parts.push(&message.content);
            }
        } else {
            turns.push(json!({ "role": message.role_str(), "content": message.content }));
        }
    }
    if json_object {
        system_parts.push(JSON_RULE);
    }
    (system_parts.join("\n\n"), turns)
}

fn budget(max_tokens: u32, min_tokens: Option<u32>, default_min: u32) -> u32 {
    max_tokens.max(min_tokens.unwrap_or(default_min))
}

/// Like [`operation_payload`], applying a per-request reasoning effort override on Responses payloads.
pub(crate) fn operation_payload_with_effort(
    cfg: &LlmConfig,
    messages: &[Message],
    max_tokens: Option<u32>,
    temperature: f64,
    json_object: bool,
    stream: bool,
    reasoning_effort: Option<&str>,
) -> ApiResult<(String, Value)> {
    let (path, mut payload) = operation_payload(cfg, messages, max_tokens, temperature, json_object, stream)?;
    if cfg.provider == LlmProvider::OpenAiResponses {
        if let Some(eff) = reasoning_effort.filter(|e| !e.trim().is_empty()) {
            if matches!(eff, "off" | "disabled") {
                payload.as_object_mut().map(|m| m.remove("reasoning"));
            } else {
                payload["reasoning"] = json!({ "effort": eff });
            }
        }
    }
    Ok((path, payload))
}

/// Build the exact `_operation` payload + path suffix for `cfg` (`azure_client._operation`).
/// Build the exact `_operation` payload + path suffix for `cfg` (`azure_client._operation`).
pub fn operation_payload(
    cfg: &LlmConfig,
    messages: &[Message],
    max_tokens: Option<u32>,
    temperature: f64,
    json_object: bool,
    stream: bool,
) -> ApiResult<(String, Value)> {
    if let Some(err) = &cfg.config_error {
        return Err(ApiError::unavailable(err.clone()));
    }
    match cfg.provider {
        LlmProvider::OpenAiResponses => {
            let (instructions, turns) = split_messages(messages, json_object);
            let effort = cfg.reasoning_effort.as_deref().filter(|e| !e.is_empty());
            let mut payload = json!({
                "model": cfg.model.clone().unwrap_or_default(),
                "input": turns,
                "stream": stream,
            });
            if let Some(max_tokens) = max_tokens {
                let floor = if effort.is_some() { 1024 } else { 1 };
                payload["max_output_tokens"] = json!(budget(max_tokens, cfg.min_output_tokens, floor));
            }
            if !instructions.is_empty() {
                payload["instructions"] = Value::String(instructions);
            }
            if let Some(effort) = effort {
                payload["reasoning"] = json!({ "effort": effort });
            }
            if cfg.temperature_enabled(effort.is_none()) {
                payload["temperature"] = json!(temperature);
            }
            Ok(("/responses".to_string(), payload))
        }
        LlmProvider::Anthropic => {
            let (system, turns) = split_messages(messages, json_object);
            let max_tokens = max_tokens.unwrap_or(cfg.anthropic_max_tokens);
            let mut payload = json!({
                "model": cfg.model.clone().unwrap_or_default(),
                "messages": turns,
                "max_tokens": budget(max_tokens, cfg.min_output_tokens, 1),
                "stream": stream,
            });
            if !system.is_empty() {
                payload["system"] = Value::String(system);
            }
            if cfg.temperature_enabled(false) {
                payload["temperature"] = json!(temperature);
            }
            Ok(("/messages".to_string(), payload))
        }
        LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi => {
            let token_field = cfg.chat_token_field.trim();
            if !matches!(token_field, "max_tokens" | "max_completion_tokens") {
                return Err(ApiError::unavailable(
                    "LLM_CHAT_TOKEN_FIELD must be max_tokens or max_completion_tokens.",
                ));
            }
            let rendered: Vec<Value> = messages
                .iter()
                .map(|m| json!({ "role": m.role_str(), "content": m.content }))
                .collect();
            let mut payload = json!({
                "model": cfg.model.clone().unwrap_or_default(),
                "messages": rendered,
                "stream": stream,
            });
            if let Some(max_tokens) = max_tokens {
                payload[token_field] = json!(budget(max_tokens, cfg.min_output_tokens, 1));
            }
            if cfg.temperature_enabled(token_field == "max_tokens") {
                payload["temperature"] = json!(temperature);
            }
            if json_object {
                payload["response_format"] = json!({ "type": "json_object" });
            }
            Ok(("/chat/completions".to_string(), payload))
        }
    }
}

/// Build the Responses API payload (public helper retained for callers/tests).
pub fn responses_payload(
    model: &str,
    messages: &[Message],
    options: &CompletionOptions,
    reasoning_effort: Option<&str>,
    stream: bool,
) -> Value {
    let cfg = LlmConfig {
        provider: LlmProvider::OpenAiResponses,
        model: Some(model.to_string()),
        reasoning_effort: reasoning_effort.map(str::to_string),
        ..LlmConfig::default()
    };
    let max_tokens = (options.max_tokens > 0).then_some(options.max_tokens);
    operation_payload(&cfg, messages, max_tokens, options.temperature, options.json_object, stream)
        .map(|(_, v)| v)
        .unwrap_or(Value::Null)
}

/// Build the Chat Completions payload (`max_tokens` field, no `n` — `azure_client._operation`).
pub fn chat_payload(model: &str, messages: &[Message], options: &CompletionOptions, stream: bool) -> Value {
    let cfg = LlmConfig {
        provider: LlmProvider::OpenAiCompatible,
        model: Some(model.to_string()),
        ..LlmConfig::default()
    };
    let max_tokens = (options.max_tokens > 0).then_some(options.max_tokens);
    operation_payload(&cfg, messages, max_tokens, options.temperature, options.json_object, stream)
        .map(|(_, v)| v)
        .unwrap_or(Value::Null)
}

/// Port of `azure_client._check_stop`.
fn check_stop(reason: Option<&str>) -> ApiResult<()> {
    let Some(reason) = reason else {
        return Ok(());
    };
    match reason {
        "length" | "max_tokens" | "max_output_tokens" | "max_completion_tokens" => {
            Err(ApiError::upstream("llm", "The answer reached the configured output limit."))
        }
        "model_context_window_exceeded" | "content_filter" | "refusal" | "incomplete" => {
            Err(ApiError::upstream("llm", "The generation service stopped before finishing the answer."))
        }
        _ => Ok(()),
    }
}

fn require_text(text: Option<&str>) -> ApiResult<String> {
    match text.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => Ok(t.to_string()),
        None => Err(ApiError::upstream("llm", EMPTY_MODEL_OUTPUT_DETAIL)),
    }
}

fn total_tokens_from_usage(usage: Option<&Value>) -> u64 {
    let Some(usage) = usage else {
        return 0;
    };
    if let Some(total) = usage.get("total_tokens").and_then(Value::as_u64) {
        if total > 0 {
            return total;
        }
    }
    let input = usage.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let output = usage.get("output_tokens").and_then(Value::as_u64).unwrap_or(0);
    input + output
}

/// Raw assistant text from a Responses body (`azure_client._response_text`, without trimming).
fn response_text_raw(body: &Value) -> String {
    if let Some(text) = body.get("output_text").and_then(Value::as_str) {
        if !text.trim().is_empty() {
            return text.to_string();
        }
    }
    let mut out = String::new();
    for item in body.get("output").and_then(Value::as_array).into_iter().flatten() {
        if item.get("type").and_then(Value::as_str) != Some("message") {
            continue;
        }
        for part in item.get("content").and_then(Value::as_array).into_iter().flatten() {
            let kind = part.get("type").and_then(Value::as_str);
            if matches!(kind, Some("output_text") | Some("text")) {
                if let Some(t) = part.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
        }
    }
    out
}

fn is_positive_int(v: Option<&Value>) -> Option<u64> {
    let n = v?.as_u64()?;
    (n > 0).then_some(n)
}

/// Port of `azure_client._validate_response` (raises on truncated / incomplete / failed Responses).
fn validate_responses_body(body: &Value, limit: Option<u64>) -> ApiResult<()> {
    let details = body.get("incomplete_details").filter(|v| !v.is_null() && *v != &json!({}));
    let tokens = body.get("usage").and_then(|u| u.get("output_tokens")).and_then(Value::as_u64);
    let effective_limit = match (limit, is_positive_int(body.get("max_output_tokens"))) {
        (Some(l), Some(u)) => Some(l.min(u)),
        (Some(l), None) => Some(l),
        (None, Some(u)) => Some(u),
        (None, None) => None,
    };

    check_stop(
        details
            .and_then(|d| d.get("reason"))
            .and_then(Value::as_str),
    )?;
    check_stop(body.get("finish_reason").and_then(Value::as_str))?;

    let status = body.get("status").and_then(Value::as_str).unwrap_or("");
    let has_error = body.get("error").is_some_and(|e| !e.is_null());
    if has_error || matches!(status, "failed" | "cancelled") {
        return Err(ApiError::upstream("llm", "Responses API failed."));
    }
    if let (Some(limit), Some(tokens)) = (effective_limit, tokens) {
        if tokens >= limit {
            return Err(ApiError::upstream(
                "llm",
                format!("Responses output limit reached (used={tokens}, limit={limit})"),
            ));
        }
    }

    let item_incomplete = body
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .any(|item| {
            matches!(
                item.get("status").and_then(Value::as_str),
                Some("incomplete" | "failed" | "cancelled" | "in_progress")
            )
        });
    if details.is_some()
        || matches!(status, "incomplete" | "in_progress" | "queued")
        || item_incomplete
    {
        return Err(ApiError::upstream("llm", "Responses API did not complete the answer."));
    }
    Ok(())
}

/// Port of `azure_client._extract_responses_text`.
pub fn extract_responses_text_checked(body: &Value, limit: Option<u64>) -> ApiResult<String> {
    validate_responses_body(body, limit)?;
    require_text(Some(&response_text_raw(body)))
}

/// Extract the final assistant text from a Responses API body.
pub fn extract_responses_text(body: &Value) -> ApiResult<String> {
    extract_responses_text_checked(body, None)
}

/// Extract the assistant text from a Chat Completions body (`finish_reason` checked).
pub fn extract_chat_text(body: &Value) -> ApiResult<String> {
    let choices = body.get("choices").and_then(Value::as_array);
    let Some(first) = choices.and_then(|c| c.first()) else {
        return Err(ApiError::upstream("llm", "Chat Completions returned no choices."));
    };
    check_stop(first.get("finish_reason").and_then(Value::as_str))?;
    let content = first
        .get("message")
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str);
    require_text(content)
}

fn extract_anthropic_text(body: &Value) -> ApiResult<String> {
    let is_err = body.get("type").and_then(Value::as_str) == Some("error")
        || body.get("error").is_some_and(|e| !e.is_null());
    if is_err {
        return Err(ApiError::upstream("llm", "Claude Messages returned an error."));
    }
    check_stop(body.get("stop_reason").and_then(Value::as_str))?;
    let mut text = String::new();
    for block in body.get("content").and_then(Value::as_array).into_iter().flatten() {
        if block.get("type").and_then(Value::as_str) == Some("text") {
            if let Some(t) = block.get("text").and_then(Value::as_str) {
                text.push_str(t);
            }
        }
    }
    require_text(Some(&text))
}

/// Percent-encode a path segment (`/openai/deployments/<deployment>/...`).
fn encode_path_segment(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for byte in raw.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(*byte, b'-' | b'_' | b'.' | b'~') {
            out.push(*byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// A stream of text deltas from the LLM.
pub type DeltaStream = Pin<Box<dyn Stream<Item = ApiResult<String>> + Send>>;

/// Which wire protocol a stream speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wire {
    /// Responses API (`response.output_text.delta`, `response.completed`).
    Responses,
    /// Chat Completions (`choices[0].delta.content`, `finish_reason`).
    Chat,
    /// Claude Messages (`content_block_delta`, `message_stop`).
    Anthropic,
}

#[derive(Default)]
struct SseParser {
    buffer: Vec<u8>,
    event: String,
    data_lines: Vec<String>,
}

impl SseParser {
    fn push(&mut self, bytes: &[u8]) {
        self.buffer.extend_from_slice(bytes);
    }

    fn take_line(&mut self) -> Option<Vec<u8>> {
        let position = self.buffer.iter().position(|byte| *byte == b'\n')?;
        let mut line: Vec<u8> = self.buffer.drain(..=position).collect();
        line.pop();
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        Some(line)
    }

    /// Feed one complete line; when a frame boundary is reached returns `(event, data)`.
    fn feed_line(&mut self, raw_line: &[u8]) -> Option<(String, String)> {
        let line = String::from_utf8_lossy(raw_line).into_owned();
        if let Some(rest) = line.strip_prefix("event:") {
            self.event = rest.trim().to_string();
            return None;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            self.data_lines.push(rest.trim_start().to_string());
            return None;
        }
        if line.is_empty() {
            if self.data_lines.is_empty() {
                self.event.clear();
                return None;
            }
            let data = self.data_lines.join("\n");
            self.data_lines.clear();
            let event = std::mem::take(&mut self.event);
            return Some((event, data));
        }
        None
    }

    fn finish(&mut self) -> Option<(String, String)> {
        if self.buffer.is_empty() {
            if self.data_lines.is_empty() {
                return None;
            }
            let data = self.data_lines.join("\n");
            self.data_lines.clear();
            let event = std::mem::take(&mut self.event);
            return Some((event, data));
        }
        // Flush an unterminated final line first; caller loops until None.
        let mut line = std::mem::take(&mut self.buffer);
        while line.last() == Some(&b'\r') || line.last() == Some(&b'\n') {
            line.pop();
        }
        self.feed_line(&line)
    }
}

/// Incremental state machine for one SSE stream (ports `_stream_http`, `_stream_chat`).
struct StreamMachine {
    wire: Wire,
    max_output_tokens: Option<u64>,
    received: Vec<String>,
    streamed_len: usize,
    complete: bool,
    emitted_any: bool,
    stream_failed: bool,
    anthropic_usage: Value,
}

impl StreamMachine {
    fn new(wire: Wire, max_output_tokens: Option<u64>) -> Self {
        Self {
            wire,
            max_output_tokens,
            received: Vec::new(),
            streamed_len: 0,
            complete: false,
            emitted_any: false,
            stream_failed: false,
            anthropic_usage: json!({}),
        }
    }

    fn fail(&mut self, message: &str) -> Option<ApiResult<String>> {
        self.stream_failed = true;
        Some(Err(ApiError::upstream("llm", message.to_string())))
    }

    /// Process one SSE `(event, raw_data)` pair, returning `Some(delta_or_err)` if something to emit.
    fn process_frame(&mut self, name: &str, raw: &str) -> Option<ApiResult<String>> {
        if self.stream_failed {
            return None;
        }
        if self.complete {
            // Keep consuming HTTP chunks so the connection can be reused, but emit nothing.
            return None;
        }
        if raw.trim() == "[DONE]" {
            if self.wire == Wire::Responses {
                // A bare `[DONE]` cannot certify a completed Responses answer.
                return self.fail("Missing Responses completion status.");
            }
            return None;
        }
        let Ok(evt) = serde_json::from_str::<Value>(raw) else {
            return self.fail("Invalid SSE event JSON.");
        };
        let kind = evt
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or(name)
            .to_string();
        let has_error = evt.get("error").is_some_and(|e| !e.is_null())
            || kind == "error"
            || kind == "response.failed"
            || kind == "response.cancelled";
        if has_error {
            // Classify truncation locally WITHOUT forwarding any upstream text to the client:
            // inspect only structured `code` or generic reason keywords to distinguish
            // max-output-token cutoff (Python `output_limit`) from a generic interruption.
            let err_val = evt.get("error").or_else(|| evt.get("response").and_then(|r| r.get("error")));
            let code_str = err_val
                .and_then(|e| e.get("code"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let msg_hint = err_val
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let truncated = matches!(code_str.as_str(), "max_tokens" | "max_output_tokens" | "length" | "max_completion_tokens")
                || msg_hint.contains("max_tokens")
                || msg_hint.contains("max_output_tokens")
                || msg_hint.contains("token limit");
            return self.fail(if truncated {
                "LLM output limit reached"
            } else {
                "Generation failed during streaming."
            });
        }

        match self.wire {
            Wire::Responses => {
                if kind == "response.output_text.delta" {
                    if let Some(delta) = evt.get("delta").and_then(Value::as_str) {
                        if !delta.is_empty() {
                            self.emitted_any = true;
                            self.streamed_len += delta.len();
                            self.received.push(delta.to_string());
                            return Some(Ok(delta.to_string()));
                        }
                    }
                } else if kind == "response.completed" || kind == "response.incomplete" {
                    let empty = Value::Null;
                    let final_body = evt.get("response").filter(|v| v.is_object()).unwrap_or(&empty);
                    let text = response_text_raw(final_body);
                    let streamed: String = self.received.concat();
                    if !text.is_empty() && text.starts_with(&streamed) && text.len() > streamed.len() {
                        let tail = &text[streamed.len()..];
                        self.emitted_any = true;
                        self.streamed_len = text.len();
                        self.received.push(tail.to_string());
                        if let Err(e) = validate_responses_body(final_body, self.max_output_tokens) {
                            return Some(Err(e));
                        }
                        self.complete = true;
                        return Some(Ok(tail.to_string()));
                    }
                    if let Err(e) = validate_responses_body(final_body, self.max_output_tokens) {
                        return Some(Err(e));
                    }
                    if kind == "response.incomplete" || (!text.is_empty() && !text.starts_with(&streamed)) {
                        return self.fail("The final text did not match a completed answer.");
                    }
                    self.complete = true;
                }
            }
            Wire::Anthropic => match kind.as_str() {
                "message_start" => {
                    if let Some(u) = evt.get("message").and_then(|m| m.get("usage")).and_then(Value::as_object) {
                        let mut base = self.anthropic_usage.as_object().cloned().unwrap_or_default();
                        for (k, v) in u {
                            base.insert(k.clone(), v.clone());
                        }
                        self.anthropic_usage = Value::Object(base);
                    }
                }
                "content_block_start" => {
                    if let Some(block) = evt.get("content_block") {
                        if block.get("type").and_then(Value::as_str) == Some("text") {
                            if let Some(t) = block.get("text").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                                self.emitted_any = true;
                                self.received.push(t.to_string());
                                return Some(Ok(t.to_string()));
                            }
                        }
                    }
                }
                "content_block_delta" => {
                    if let Some(d) = evt.get("delta") {
                        if d.get("type").and_then(Value::as_str) == Some("text_delta") {
                            if let Some(t) = d.get("text").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                                self.emitted_any = true;
                                self.received.push(t.to_string());
                                return Some(Ok(t.to_string()));
                            }
                        }
                    }
                }
                "message_delta" => {
                    if let Some(reason) = evt.get("delta").and_then(|d| d.get("stop_reason")).and_then(Value::as_str) {
                        if let Err(e) = check_stop(Some(reason)) {
                            self.stream_failed = true;
                            return Some(Err(e));
                        }
                    }
                    if let Some(u) = evt.get("usage").and_then(Value::as_object) {
                        let mut base = self.anthropic_usage.as_object().cloned().unwrap_or_default();
                        for (k, v) in u {
                            base.insert(k.clone(), v.clone());
                        }
                        self.anthropic_usage = Value::Object(base);
                    }
                }
                "message_stop" => {
                    self.complete = true;
                }
                _ => {}
            },
            Wire::Chat => {
                let choices = evt.get("choices").and_then(Value::as_array);
                let choice = choices.and_then(|c| c.first())?;
                if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                    if let Err(e) = check_stop(Some(reason)) {
                        self.stream_failed = true;
                        return Some(Err(e));
                    }
                    self.complete = true;
                }
                if let Some(delta) = choice
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
                {
                    if !delta.is_empty() {
                        self.emitted_any = true;
                        return Some(Ok(delta.to_string()));
                    }
                }
            }
        }
        None
    }

    fn finish_stream(&self) -> Option<ApiResult<String>> {
        if self.stream_failed {
            return None;
        }
        if !self.complete {
            return Some(Err(ApiError::upstream("llm", "The model stream ended without a completion event.")));
        }
        if !self.emitted_any {
            return Some(Err(ApiError::upstream("llm", "The model stream contained no answer text.")));
        }
        None
    }
}

/// Turn a byte stream of SSE frames into text deltas (`test_model_protocols.py` contract).
pub fn sse_deltas<S>(byte_stream: S, wire: Wire, max_output_tokens: Option<u64>) -> impl Stream<Item = ApiResult<String>>
where
    S: Stream<Item = reqwest::Result<Bytes>> + Send + 'static,
{
    struct State<S> {
        stream: Pin<Box<S>>,
        parser: SseParser,
        machine: StreamMachine,
        eof: bool,
        done: bool,
    }

    let state = State {
        stream: Box::pin(byte_stream),
        parser: SseParser::default(),
        machine: StreamMachine::new(wire, max_output_tokens),
        eof: false,
        done: false,
    };

    futures_util::stream::unfold(state, |mut state| async move {
        if state.done {
            return None;
        }
        loop {
            // 1. Drain complete lines from the parser buffer.
            while let Some(line) = state.parser.take_line() {
                if let Some((event, raw)) = state.parser.feed_line(&line) {
                    if let Some(item) = state.machine.process_frame(&event, &raw) {
                        return Some((item, state));
                    }
                    if state.machine.stream_failed {
                        state.done = true;
                        continue;
                    }
                }
            }
            if state.eof {
                if let Some((event, raw)) = state.parser.finish() {
                    if let Some(item) = state.machine.process_frame(&event, &raw) {
                        return Some((item, state));
                    }
                    continue;
                }
                state.done = true;
                if let Some(err_item) = state.machine.finish_stream() {
                    return Some((err_item, state));
                }
                return None;
            }
            // 2. Pull more bytes from upstream.
            match state.stream.next().await {
                Some(Ok(bytes)) => state.parser.push(&bytes),
                Some(Err(error)) => {
                    state.done = true;
                    return Some((Err(ApiError::upstream("llm", error)), state));
                }
                None => {
                    state.eof = true;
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

    /// `true` when the model configuration is valid and complete (`model_config.LLMConfig.configured`).
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    /// The configured model name.
    pub fn model(&self) -> Option<&str> {
        self.config.model.as_deref()
    }

    /// Model identifier configured for this client.
    pub fn model_name(&self) -> Option<&str> { self.config.model.as_deref() }

    /// Server-configured reasoning effort (`LLM_REASONING_EFFORT`), if any.
    pub fn server_reasoning_effort(&self) -> Option<&str> { self.config.reasoning_effort.as_deref() }

    /// The configured provider.
    pub fn provider(&self) -> LlmProvider {
        self.config.provider
    }

    fn endpoint(&self, path_suffix: &str) -> ApiResult<String> {
        if let Some(err) = &self.config.config_error {
            return Err(ApiError::unavailable(err.clone()));
        }
        if !self.config.is_configured() {
            return Err(ApiError::unavailable(
                "Generation model is unavailable. Check server model settings.",
            ));
        }
        let base = self.config.base_url.as_deref().ok_or_else(|| {
            ApiError::unavailable("LLM is not configured (set LLM_BASE_URL and LLM_MODEL)")
        })?;
        if self.config.provider == LlmProvider::AzureOpenAi {
            let model = self.config.model.as_deref().unwrap_or_default();
            let clean = base.trim_end_matches('/');
            let version = &self.config.azure_api_version;
            // Support already deployment-scoped base URLs and bare Azure endpoints.
            let url = if clean.contains("/openai/deployments/") {
                let clean = clean.trim_end_matches("/chat/completions");
                format!("{clean}/chat/completions?api-version={version}")
            } else {
                format!(
                    "{clean}/openai/deployments/{}/chat/completions?api-version={version}",
                    encode_path_segment(model)
                )
            };
            return Ok(url);
        }
        Ok(join_url(base, path_suffix))
    }

    fn auth_headers(&self) -> ApiResult<reqwest::header::HeaderMap> {
        match self.config.provider {
            LlmProvider::AzureOpenAi => {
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
                Ok(headers)
            }
            LlmProvider::Anthropic => {
                let mut headers = reqwest::header::HeaderMap::new();
                headers.insert(
                    reqwest::header::CONTENT_TYPE,
                    reqwest::header::HeaderValue::from_static("application/json"),
                );
                let ver = reqwest::header::HeaderValue::from_str(&self.config.anthropic_version)
                    .map_err(|_| ApiError::internal("anthropic-version header", "invalid characters"))?;
                headers.insert("anthropic-version", ver);
                if !self.config.api_key.is_empty() {
                    let key = reqwest::header::HeaderValue::from_str(self.config.api_key.expose())
                        .map_err(|_| ApiError::internal("x-api-key header", "invalid characters"))?;
                    headers.insert("x-api-key", key);
                }
                Ok(headers)
            }
            LlmProvider::OpenAiResponses | LlmProvider::OpenAiCompatible => {
                json_headers(&self.config.api_key)
            }
        }
    }

    /// Parse a non-streaming HTTP 200 JSON body for the given operation `path`.
    fn parse_completion(&self, path: &str, body: &Value, max_output_tokens: Option<u64>) -> ApiResult<Completion> {
        match path {
            "/chat/completions" => {
                let text = extract_chat_text(body)?;
                Ok(Completion { text, total_tokens: total_tokens_from_usage(body.get("usage")) })
            }
            "/responses" => {
                let text = extract_responses_text_checked(body, max_output_tokens)?;
                Ok(Completion { text, total_tokens: total_tokens_from_usage(body.get("usage")) })
            }
            _ => {
                let text = extract_anthropic_text(body)?;
                Ok(Completion { text, total_tokens: total_tokens_from_usage(body.get("usage")) })
            }
        }
    }

    /// One completion, retried on connection setup errors (like `service_http.ServiceTransport`:
    /// never replay a submitted generation that failed mid-response or with an HTTP error status).
    pub async fn complete(&self, messages: &[Message], options: &CompletionOptions) -> ApiResult<Completion> {
        if let Err(err) = self.operation_check() {
            self.metrics.llm_errors_total.inc();
            return Err(err);
        }
        let max_tokens = (options.max_tokens > 0).then_some(options.max_tokens);
        let (suffix, payload) =
            operation_payload_with_effort(&self.config, messages, max_tokens, options.temperature, options.json_object, false, options.reasoning_effort.as_deref())?;
        let url = self.endpoint(&suffix)?;
        let headers = self.auth_headers()?;
        let max_output_tokens = payload.get("max_output_tokens").and_then(Value::as_u64);
        self.metrics.llm_calls_total.inc();

        let sdk_retries = matches!(
            self.config.provider,
            LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi
        );
        let mut last_error: Option<ApiError> = None;
        for attempt in 0..=self.config.max_retries {
            let response = self.http.post(&url).headers(headers.clone()).json(&payload).send().await;
            match response {
                Ok(response) if response.status().is_success() => {
                    let body = response
                        .json::<Value>()
                        .await
                        .map_err(|err| ApiError::upstream("llm", format!("invalid JSON body: {err}")))?;
                    let completion = self.parse_completion(&suffix, &body, max_output_tokens);
                    match &completion {
                        Ok(c) => self.metrics.llm_tokens_total.add(c.total_tokens),
                        Err(_) => self.metrics.llm_errors_total.inc(),
                    }
                    return completion;
                }
                Ok(response) => {
                    let status = response.status();
                    let retry_status = sdk_retries
                        && (matches!(status.as_u16(), 408 | 409 | 429) || status.as_u16() >= 500);
                    let snippet = body_snippet(&response.text().await.unwrap_or_default());
                    if retry_status && attempt < self.config.max_retries {
                        tokio::time::sleep(backoff_with_jitter(attempt, 200, 2000)).await;
                        last_error = Some(ApiError::upstream("llm", format!("HTTP {status}: {snippet}")));
                        continue;
                    }
                    self.metrics.llm_errors_total.inc();
                    return Err(ApiError::upstream("llm", format!("HTTP {status}: {snippet}")));
                }
                Err(err) => {
                    // OpenAI SDK clients retry connect/read/timeout transport errors;
                    // raw httpx + ServiceTransport retries connection setup failures only.
                    let retry_transport = if sdk_retries { err.is_connect() || err.is_timeout() } else { err.is_connect() };
                    let error = ApiError::upstream("llm", err);
                    if retry_transport && attempt < self.config.max_retries {
                        tokio::time::sleep(backoff_with_jitter(attempt, 200, 2000)).await;
                        last_error = Some(error);
                        continue;
                    }
                    self.metrics.llm_errors_total.inc();
                    return Err(error);
                }
            }
        }
        self.metrics.llm_errors_total.inc();
        Err(last_error.unwrap_or_else(|| ApiError::upstream("llm", "request failed")))
    }

    fn operation_check(&self) -> ApiResult<()> {
        if let Some(err) = &self.config.config_error {
            return Err(ApiError::unavailable(err.clone()));
        }
        if matches!(self.config.provider, LlmProvider::OpenAiCompatible | LlmProvider::AzureOpenAi)
            && !matches!(self.config.chat_token_field.trim(), "max_tokens" | "max_completion_tokens")
        {
            return Err(ApiError::unavailable(
                "LLM_CHAT_TOKEN_FIELD must be max_tokens or max_completion_tokens.",
            ));
        }
        Ok(())
    }

    /// A stream of text deltas. Connection errors are returned before the first delta.
    pub async fn stream(
        &self,
        messages: &[Message],
        options: &CompletionOptions,
    ) -> ApiResult<DeltaStream> {
        self.operation_check()?;
        let max_tokens = (options.max_tokens > 0).then_some(options.max_tokens);
        let (suffix, payload) =
            operation_payload_with_effort(&self.config, messages, max_tokens, options.temperature, false, true, options.reasoning_effort.as_deref())?;
        let url = self.endpoint(&suffix)?;
        let headers = self.auth_headers()?;
        let max_output_tokens = payload.get("max_output_tokens").and_then(Value::as_u64);
        self.metrics.llm_calls_total.inc();

        let mut last_error: Option<ApiError> = None;
        for attempt in 0..=self.config.max_retries {
            let response = self.http.post(&url).headers(headers.clone()).json(&payload).send().await;
            match response {
                Ok(response) if response.status().is_success() => {
                    let wire = match suffix.as_str() {
                        "/responses" => Wire::Responses,
                        "/messages" => Wire::Anthropic,
                        _ => Wire::Chat,
                    };
                    return Ok(Box::pin(sse_deltas(response.bytes_stream(), wire, max_output_tokens)));
                }
                Ok(response) => {
                    let status = response.status();
                    let snippet = body_snippet(&response.text().await.unwrap_or_default());
                    self.metrics.llm_errors_total.inc();
                    return Err(ApiError::upstream("llm", format!("HTTP {status}: {snippet}")));
                }
                Err(err) => {
                    let connect_only = err.is_connect();
                    let error = ApiError::upstream("llm", err);
                    if connect_only && attempt < self.config.max_retries {
                        if attempt > 0 {
                            tokio::time::sleep(backoff_with_jitter(attempt - 1, 500, 2000)).await;
                        }
                        last_error = Some(error);
                        continue;
                    }
                    self.metrics.llm_errors_total.inc();
                    return Err(error);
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
    use crate::config::Secret;

    fn options() -> CompletionOptions {
        CompletionOptions {
            reasoning_effort: None,
            max_tokens: 512,
            temperature: 0.3,
            json_object: false,
        }
    }

    #[test]
    fn responses_payload_uses_config_effort_not_model_name() {
        let messages = [
            Message::system("system one"),
            Message::system("system two"),
            Message::user("hello"),
            Message::assistant("hi"),
        ];
        let payload = responses_payload("meta-models/Muse-Glimmer-1.5-30B", &messages, &options(), Some("low"), false);
        assert_eq!(payload["instructions"], "system one\n\nsystem two");
        assert_eq!(payload["input"].as_array().unwrap().len(), 2);
        assert_eq!(payload["max_output_tokens"], 1024, "effort floor");
        assert_eq!(payload["reasoning"]["effort"], "low");
        assert!(payload.get("temperature").is_none(), "effort disables temperature by default");

        // Without effort, reasoning-looking model names still get temperature and no reasoning object.
        let no_effort = responses_payload("gpt-5", &messages, &options(), None, false);
        assert_eq!(no_effort["max_output_tokens"], 512);
        assert_eq!(no_effort["temperature"], 0.3);
        assert!(no_effort.get("reasoning").is_none());
    }

    #[test]
    fn json_rule_and_chat_fields_match_python() {
        let payload = responses_payload("gpt-4o", &[Message::system("be brief"), Message::user("hi")],
            &CompletionOptions {
            reasoning_effort: None, json_object: true, ..options() }, None, false);
        assert_eq!(
            payload["instructions"].as_str().unwrap(),
            format!("be brief\n\n{JSON_RULE}")
        );

        let messages = [Message::system("s"), Message::user("u")];
        let chat = chat_payload("muse", &messages, &options(), true);
        assert_eq!(chat["max_tokens"], 512);
        assert!(chat.get("max_completion_tokens").is_none());
        assert!(chat.get("n").is_none());
        assert_eq!(chat["messages"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn anthropic_payload_requires_max_tokens_and_splits_system() {
        let cfg = LlmConfig {
            provider: LlmProvider::Anthropic,
            model: Some("claude-test".into()),
            ..LlmConfig::default()
        };
        let (_, body) = operation_payload(&cfg, &[Message::system("Be precise"), Message::user("Hello")], None, 0.7, true, false).unwrap();
        assert_eq!(body["max_tokens"], 4096);
        assert_eq!(body["messages"], json!([{"role": "user", "content": "Hello"}]));
        assert!(body["system"].as_str().unwrap().starts_with("Be precise"));
        assert!(body["system"].as_str().unwrap().contains("JSON"));
        assert!(body.get("response_format").is_none());
    }

    async fn collect(chunks: Vec<&'static str>, wire: Wire) -> Vec<ApiResult<String>> {
        let stream = futures_util::stream::iter(
            chunks.into_iter().map(|chunk| Ok::<_, reqwest::Error>(Bytes::from_static(chunk.as_bytes()))),
        );
        sse_deltas(stream, wire, None).collect::<Vec<_>>().await
    }

    #[tokio::test]
    async fn responses_stream_requires_completion_and_reconciles() {
        // Bare [DONE] fails.
        let items = collect(
            vec!["data: {\"type\":\"response.output_text.delta\",\"delta\":\"abc\"}\n\ndata: [DONE]\n\n"],
            Wire::Responses,
        ).await;
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap(), "abc");
        assert!(items[1].is_err());

        // response.completed reconciles suffix.
        let items = collect(
            vec![
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ab\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"output_text\":\"abc\"}}\n\n",
            ],
            Wire::Responses,
        ).await;
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap(), "ab");
        assert_eq!(items[1].as_ref().unwrap(), "c");

        // Multiline SSE data + CRLF.
        let items = collect(
            vec!["event: response.output_text.delta\r\ndata: {\"type\":\"response.out\r\ndata: put_text.delta\",\"delta\":\"x\"}\r\n\r\n"],
            Wire::Responses,
        ).await;
        assert!(items.is_empty() || items.iter().all(|i| i.is_err()), "{items:?}");

        // Cross-chunk single-line data with completion.
        let items = collect(
            vec![
                "data: {\"type\":\"response.out",
                "put_text.delta\",\"delta\":\"你\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
            ],
            Wire::Responses,
        ).await;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].as_ref().unwrap(), "你");
    }

    #[tokio::test]
    async fn chat_stream_requires_finish_reason_and_anthropic_requires_message_stop() {
        let items = collect(
            vec![
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"b\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n",
            ],
            Wire::Chat,
        ).await;
        assert_eq!(items.len(), 2);
        assert_eq!(items[0].as_ref().unwrap(), "a");
        assert_eq!(items[1].as_ref().unwrap(), "b");

        let items = collect(
            vec!["data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":\"length\"}]}\n\n"],
            Wire::Chat,
        ).await;
        assert_eq!(items.len(), 1);
        assert!(items[0].is_err());

        let items = collect(
            vec![
                "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7}}}\n\n",
                "data: {\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"答\"}}\n\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"}}\n\n",
                "data: {\"type\":\"message_stop\"}\n\n",
            ],
            Wire::Anthropic,
        ).await;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].as_ref().unwrap(), "答");
    }

    #[test]
    fn responses_truncation_is_rejected() {
        for body in [
            json!({"status": "completed", "usage": {"output_tokens": 1024}}),
            json!({"status": "completed", "max_output_tokens": 90, "usage": {"output_tokens": 90}}),
            json!({"incomplete_details": {"reason": "max_output_tokens"}}),
            json!({"output": [{"type": "message", "status": "incomplete"}]}),
        ] {
            assert!(extract_responses_text_checked(&body, Some(1024)).is_err(), "{body}");
        }
    }

    #[test]
    fn anthropic_headers_and_azure_url() {
        let cfg = LlmConfig {
            provider: LlmProvider::Anthropic,
            base_url: Some("https://gateway.test/v1".into()),
            api_key: Secret::new("ak"),
            model: Some("claude".into()),
            ..LlmConfig::default()
        };
        let client = LlmClient::new(cfg, crate::metrics::Metrics::shared()).unwrap();
        let h = client.auth_headers().unwrap();
        assert_eq!(h.get("x-api-key").unwrap(), "ak");
        assert_eq!(h.get("anthropic-version").unwrap(), "2023-06-01");
        assert!(h.get("authorization").is_none());

        let az = LlmConfig {
            provider: LlmProvider::AzureOpenAi,
            base_url: Some("https://azure.test/".into()),
            api_key: Secret::new("az"),
            model: Some("dep name".into()),
            ..LlmConfig::default()
        };
        let client = LlmClient::new(az, crate::metrics::Metrics::shared()).unwrap();
        assert_eq!(
            client.endpoint("/chat/completions").unwrap(),
            "https://azure.test/openai/deployments/dep%20name/chat/completions?api-version=2024-10-21"
        );
        let h = client.auth_headers().unwrap();
        assert_eq!(h.get("api-key").unwrap(), "az");
        assert!(h.get("authorization").is_none());
    }
}
