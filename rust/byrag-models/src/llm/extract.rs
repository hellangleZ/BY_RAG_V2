//! Extraction of the final assistant text from LLM responses.

use serde_json::Value;

use super::SERVICE;
use crate::error::ModelError;

/// Extract the final assistant text from a Responses API body.
///
/// `output_text` wins when present; otherwise message content parts of type
/// `output_text` or `text` are concatenated and reasoning items are ignored.
/// A response that produced reasoning but no message text yields
/// [`ModelError::EmptyOutput`] naming the two knobs that fix it.
pub(super) fn extract_responses_text(body: &Value) -> Result<String, ModelError> {
    if let Some(text) = body.get("output_text").and_then(Value::as_str) {
        if !text.trim().is_empty() {
            return Ok(text.trim().to_string());
        }
    }

    let mut texts: Vec<&str> = Vec::new();
    let mut saw_reasoning = false;
    for item in body
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => collect_message_text(item, &mut texts),
            Some("reasoning") => saw_reasoning = true,
            _ => {}
        }
    }
    if !texts.is_empty() {
        return Ok(texts.concat().trim().to_string());
    }

    Err(ModelError::EmptyOutput {
        service: SERVICE,
        reason: empty_reason(body, saw_reasoning),
    })
}

/// Push every `output_text` / `text` part of a message item onto `texts`.
fn collect_message_text<'a>(item: &'a Value, texts: &mut Vec<&'a str>) {
    for part in item
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let kind = part.get("type").and_then(Value::as_str);
        if matches!(kind, Some("output_text" | "text")) {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                if !text.is_empty() {
                    texts.push(text);
                }
            }
        }
    }
}

/// Explain why a Responses API body carried no message text.
fn empty_reason(body: &Value, saw_reasoning: bool) -> String {
    let reasoning_tokens = body
        .pointer("/usage/output_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64);
    let output_tokens = body.pointer("/usage/output_tokens").and_then(Value::as_u64);
    let all_reasoning =
        reasoning_tokens.is_some_and(|r| r > 0) && reasoning_tokens == output_tokens;

    let mut reason = if all_reasoning || saw_reasoning {
        format!(
            "the model produced reasoning output but no final message text \
             (output_tokens={output_tokens:?}, reasoning_tokens={reasoning_tokens:?}); \
             raise max_output_tokens or lower LLM_REASONING_EFFORT"
        )
    } else {
        "the response contained no message text; raise max_output_tokens or lower LLM_REASONING_EFFORT"
            .to_string()
    };
    if body.get("status").and_then(Value::as_str) == Some("incomplete") {
        reason.push_str(" (response status: incomplete)");
    }
    reason
}

/// Extract the assistant text from a Chat Completions body.
pub(super) fn extract_chat_text(body: &Value) -> Result<String, ModelError> {
    let content = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str);
    match content {
        Some(text) if !text.trim().is_empty() => Ok(text.trim().to_string()),
        Some(_) => Err(ModelError::EmptyOutput {
            service: SERVICE,
            reason: "the assistant message content was empty".to_string(),
        }),
        None => Err(ModelError::EmptyOutput {
            service: SERVICE,
            reason: "the response contained no choices[0].message.content".to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extraction_prefers_output_text() {
        let body = json!({"output_text": "  answer  ", "output": []});
        assert_eq!(extract_responses_text(&body).expect("text"), "answer");
    }

    #[test]
    fn extraction_ignores_reasoning_items() {
        let body = json!({
            "output": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "content": [
                    {"type": "refusal", "refusal": "no"},
                    {"type": "output_text", "text": "part1 "},
                    {"type": "text", "text": "part2"}
                ]}
            ]
        });
        assert_eq!(extract_responses_text(&body).expect("text"), "part1 part2");
    }

    #[test]
    fn reasoning_only_output_is_a_clear_error() {
        let body = json!({
            "status": "incomplete",
            "output": [{"type": "reasoning", "summary": []}],
            "usage": {"output_tokens": 1024, "output_tokens_details": {"reasoning_tokens": 1024}}
        });
        let err = extract_responses_text(&body).expect_err("must fail");
        let message = err.to_string();
        assert!(message.contains("max_output_tokens"), "{message}");
        assert!(message.contains("LLM_REASONING_EFFORT"), "{message}");
        assert!(message.contains("reasoning_tokens=Some(1024)"), "{message}");
        assert!(message.contains("incomplete"), "{message}");
        assert!(matches!(err, ModelError::EmptyOutput { .. }));
    }

    #[test]
    fn empty_message_output_is_an_error() {
        let body = json!({"output": [{"type": "message", "content": []}]});
        assert!(extract_responses_text(&body).is_err());
        assert!(extract_responses_text(&json!({})).is_err());
    }

    #[test]
    fn blank_output_text_falls_through_to_items() {
        let body = json!({
            "output_text": "   ",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "real"}]}]
        });
        assert_eq!(extract_responses_text(&body).expect("text"), "real");
    }

    #[test]
    fn chat_extraction() {
        let ok = json!({"choices": [{"message": {"content": " hi "}}]});
        assert_eq!(extract_chat_text(&ok).expect("text"), "hi");
        let none = json!({"choices": [{"message": {"content": null}}]});
        assert!(extract_chat_text(&none).is_err());
        assert!(extract_chat_text(&json!({"choices": []})).is_err());
    }
}
