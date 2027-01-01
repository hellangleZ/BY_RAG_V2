//! Server-sent-events parsing and the background task behind
//! [`LlmClient::stream`](super::LlmClient::stream).

use std::sync::Arc;

use futures_util::{Stream, StreamExt};
use serde_json::Value;

use super::{Inner, SERVICE};
use crate::config::LlmProvider;
use crate::error::ModelError;
use crate::http;

/// Longest unterminated SSE line buffered before the stream is abandoned.
const MAX_SSE_LINE_BYTES: usize = 1 << 20;
/// Deltas buffered between the reader task and the consumer.
const STREAM_CHANNEL_DEPTH: usize = 64;

/// One item of a server-sent-events stream.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SseItem {
    /// Text to yield to the caller.
    Delta(String),
    /// Nothing to yield.
    Skip,
    /// The stream is finished.
    Done,
    /// The server reported an error.
    Failed(String),
}

/// Start the request and return a stream of text deltas.
///
/// The request runs in a spawned task that feeds a bounded channel, so the
/// caller is never blocked on the socket and dropping the stream stops the
/// reader. `prepared` is the endpoint and body from
/// [`LlmClient::request`](super::LlmClient::request).
pub(super) fn spawn_stream(
    inner: Arc<Inner>,
    prepared: Result<(String, Value), ModelError>,
) -> impl Stream<Item = Result<String, ModelError>> + Send + 'static {
    let (tx, rx) = tokio::sync::mpsc::channel(STREAM_CHANNEL_DEPTH);

    tokio::spawn(async move {
        let (url, payload) = match prepared {
            Ok(v) => v,
            Err(err) => {
                let _ = tx.send(Err(err)).await;
                return;
            }
        };
        let req = http::bearer(inner.http.post(&url), &inner.api_key).json(&payload);
        let resp = match req.send().await {
            Ok(resp) => resp,
            Err(err) => {
                let _ = tx.send(Err(http::transport(SERVICE, err))).await;
                return;
            }
        };
        if !resp.status().is_success() {
            let _ = tx.send(Err(http::http_error(SERVICE, resp).await)).await;
            return;
        }

        let mut body = resp.bytes_stream();
        let mut buffer: Vec<u8> = Vec::new();
        let mut event = String::new();
        while let Some(chunk) = body.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(err) => {
                    let _ = tx.send(Err(http::transport(SERVICE, err))).await;
                    return;
                }
            };
            buffer.extend_from_slice(&chunk);
            while let Some(pos) = buffer.iter().position(|b| *b == b'\n') {
                let line: Vec<u8> = buffer.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                match handle_sse_line(inner.provider, &mut event, line.trim()) {
                    SseItem::Delta(text) => {
                        if tx.send(Ok(text)).await.is_err() {
                            return;
                        }
                    }
                    SseItem::Skip => {}
                    SseItem::Done => return,
                    SseItem::Failed(reason) => {
                        let _ = tx.send(Err(http::invalid(SERVICE, reason))).await;
                        return;
                    }
                }
            }
            // What is left is an unterminated line: cap how much we hold.
            if buffer.len() > MAX_SSE_LINE_BYTES {
                let _ = tx
                    .send(Err(http::invalid(
                        SERVICE,
                        "SSE line exceeded 1 MiB; abandoning stream",
                    )))
                    .await;
                return;
            }
        }
    });

    futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    })
}

/// Process one trimmed SSE line, updating the remembered `event:` name.
fn handle_sse_line(provider: LlmProvider, event: &mut String, line: &str) -> SseItem {
    if line.is_empty() {
        return SseItem::Skip;
    }
    if let Some(rest) = line.strip_prefix("event:") {
        event.clear();
        event.push_str(rest.trim());
        return SseItem::Skip;
    }
    let Some(data) = line.strip_prefix("data:") else {
        return SseItem::Skip;
    };
    let data = data.trim();
    if data == "[DONE]" {
        return SseItem::Done;
    }
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return SseItem::Skip;
    };
    match provider {
        LlmProvider::OpenAiResponses => responses_sse_item(event, &value),
        LlmProvider::OpenAiCompatible => chat_sse_item(&value),
    }
}

/// Responses API events: only `response.output_text.delta` carries text.
fn responses_sse_item(event: &str, value: &Value) -> SseItem {
    let kind = value.get("type").and_then(Value::as_str).unwrap_or(event);
    match kind {
        "response.output_text.delta" => match value.get("delta").and_then(Value::as_str) {
            Some(delta) if !delta.is_empty() => SseItem::Delta(delta.to_string()),
            _ => SseItem::Skip,
        },
        "response.completed" => SseItem::Done,
        "response.failed" | "error" | "response.error" => {
            let message = value
                .pointer("/error/message")
                .or_else(|| value.pointer("/response/error/message"))
                .and_then(Value::as_str)
                .unwrap_or("stream reported an error");
            SseItem::Failed(message.to_string())
        }
        _ => SseItem::Skip,
    }
}

/// Chat Completions chunks: text arrives in `choices[0].delta.content`.
fn chat_sse_item(value: &Value) -> SseItem {
    let piece = value
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.pointer("/delta/content"))
        .and_then(Value::as_str);
    match piece {
        Some(text) if !text.is_empty() => SseItem::Delta(text.to_string()),
        _ => SseItem::Skip,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_lines_for_responses() {
        let mut event = String::new();
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiResponses,
                &mut event,
                "event: response.output_text.delta"
            ),
            SseItem::Skip
        );
        // The remembered event name supplies the type when the payload omits it.
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiResponses,
                &mut event,
                r#"data: {"delta": "abc"}"#
            ),
            SseItem::Delta("abc".into())
        );
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiResponses,
                &mut event,
                r#"data: {"type": "response.output_text.delta", "delta": "xyz"}"#
            ),
            SseItem::Delta("xyz".into())
        );
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiResponses,
                &mut event,
                r#"data: {"type": "response.completed"}"#
            ),
            SseItem::Done
        );
        assert_eq!(
            handle_sse_line(LlmProvider::OpenAiResponses, &mut event, "data: [DONE]"),
            SseItem::Done
        );
        assert_eq!(
            handle_sse_line(LlmProvider::OpenAiResponses, &mut event, ": keep-alive"),
            SseItem::Skip
        );
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiResponses,
                &mut event,
                r#"data: {"type": "response.failed", "error": {"message": "boom"}}"#
            ),
            SseItem::Failed("boom".into())
        );
    }

    #[test]
    fn latest_event_name_replaces_the_previous_one() {
        let mut event = String::new();
        handle_sse_line(
            LlmProvider::OpenAiResponses,
            &mut event,
            "event: response.output_text.delta",
        );
        handle_sse_line(
            LlmProvider::OpenAiResponses,
            &mut event,
            "event: response.completed",
        );
        // A typeless payload resolves against the most recent `event:` name,
        // so the earlier delta name is no longer in effect.
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiResponses,
                &mut event,
                r#"data: {"delta": "late"}"#
            ),
            SseItem::Done
        );
    }

    #[test]
    fn sse_lines_for_chat() {
        let mut event = String::new();
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiCompatible,
                &mut event,
                r#"data: {"choices": [{"delta": {"content": "tok"}}]}"#
            ),
            SseItem::Delta("tok".into())
        );
        assert_eq!(
            handle_sse_line(
                LlmProvider::OpenAiCompatible,
                &mut event,
                r#"data: {"choices": [{"delta": {"role": "assistant"}}]}"#
            ),
            SseItem::Skip
        );
        assert_eq!(
            handle_sse_line(LlmProvider::OpenAiCompatible, &mut event, "data: not-json"),
            SseItem::Skip
        );
        assert_eq!(
            handle_sse_line(LlmProvider::OpenAiCompatible, &mut event, ""),
            SseItem::Skip
        );
    }
}
