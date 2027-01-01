//! Request bodies for the two LLM wire protocols.

use serde_json::{json, Value};

use super::{is_reasoning_model, LlmMessage, LlmRole};

/// Output-token floor for reasoning models, which spend tokens on internal
/// reasoning before any message text.
const REASONING_MIN_TOKENS: u32 = 1024;
/// Output-token floor for ordinary models.
const PLAIN_MIN_TOKENS: u32 = 256;
/// Budget used when the caller passes `0`.
const DEFAULT_TOKENS: u32 = 1024;

/// Output-token budget: `0` means the default, then apply the model floor.
fn output_budget(model: &str, max_output_tokens: u32) -> u32 {
    let requested = if max_output_tokens == 0 {
        DEFAULT_TOKENS
    } else {
        max_output_tokens
    };
    let floor = if is_reasoning_model(model) {
        REASONING_MIN_TOKENS
    } else {
        PLAIN_MIN_TOKENS
    };
    requested.max(floor)
}

/// `reasoning.effort` values accepted by the Responses API.
fn is_valid_effort(effort: &str) -> bool {
    matches!(effort, "minimal" | "low" | "medium" | "high")
}

/// Build the OpenAI Responses API body.
///
/// System messages are joined into `instructions`; every other message
/// becomes an `input` item. Reasoning models get `reasoning.effort` (when the
/// effort is one of the accepted values) and no `temperature`; other models
/// get `temperature` and no `reasoning` object.
pub(super) fn responses_payload(
    model: &str,
    effort: &str,
    temperature: f64,
    messages: &[LlmMessage],
    max_output_tokens: u32,
    stream: bool,
) -> Value {
    let mut instructions: Vec<&str> = Vec::new();
    let mut input: Vec<Value> = Vec::new();
    for msg in messages {
        if msg.role == LlmRole::System {
            if !msg.content.is_empty() {
                instructions.push(&msg.content);
            }
        } else {
            input.push(json!({ "role": msg.role.as_str(), "content": msg.content }));
        }
    }
    if input.is_empty() {
        input.push(json!({ "role": "user", "content": "" }));
    }

    let mut payload = json!({
        "model": model,
        "input": input,
        "max_output_tokens": output_budget(model, max_output_tokens),
        "stream": stream,
    });
    if !instructions.is_empty() {
        payload["instructions"] = json!(instructions.join("\n\n"));
    }
    if is_reasoning_model(model) {
        if is_valid_effort(effort) {
            payload["reasoning"] = json!({ "effort": effort });
        }
    } else {
        payload["temperature"] = json!(temperature);
    }
    payload
}

/// Build the OpenAI-compatible Chat Completions body.
///
/// Reasoning models get `max_completion_tokens` and no `temperature`; all
/// others get `max_tokens` plus `temperature`.
pub(super) fn chat_payload(
    model: &str,
    temperature: f64,
    messages: &[LlmMessage],
    max_output_tokens: u32,
    stream: bool,
) -> Value {
    let msgs: Vec<Value> = messages
        .iter()
        .map(|m| json!({ "role": m.role.as_str(), "content": m.content }))
        .collect();
    let mut payload = json!({
        "model": model,
        "messages": msgs,
        "n": 1,
        "stream": stream,
    });
    if is_reasoning_model(model) {
        payload["max_completion_tokens"] = json!(output_budget(model, max_output_tokens));
    } else {
        payload["max_tokens"] = json!(output_budget(model, max_output_tokens));
        payload["temperature"] = json!(temperature);
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages() -> Vec<LlmMessage> {
        vec![
            LlmMessage::system("You are terse."),
            LlmMessage::system("Answer in English."),
            LlmMessage::user("hello"),
            LlmMessage::assistant("hi"),
            LlmMessage::user("bye"),
        ]
    }

    #[test]
    fn reasoning_responses_payload_shape() {
        let payload = responses_payload("Muse-Glimmer-1.5", "low", 0.7, &messages(), 100, false);
        assert!(payload.get("temperature").is_none());
        assert_eq!(payload["reasoning"], json!({"effort": "low"}));
        assert_eq!(payload["max_output_tokens"], 1024);
        assert_eq!(payload["stream"], json!(false));
        assert_eq!(
            payload["instructions"],
            "You are terse.\n\nAnswer in English."
        );
        assert_eq!(payload["input"].as_array().expect("input").len(), 3);
        assert_eq!(
            payload["input"][0],
            json!({"role": "user", "content": "hello"})
        );
        assert_eq!(payload["input"][1]["role"], "assistant");
    }

    #[test]
    fn plain_responses_payload_has_temperature() {
        let payload = responses_payload("gpt-4o", "low", 0.3, &messages(), 800, false);
        assert_eq!(payload["temperature"], json!(0.3));
        assert_eq!(payload["max_output_tokens"], 800);
        assert!(payload.get("reasoning").is_none());
    }

    #[test]
    fn invalid_effort_is_omitted() {
        let payload = responses_payload("gpt-5", "extreme", 0.7, &messages(), 0, false);
        assert!(payload.get("reasoning").is_none());
        assert_eq!(payload["max_output_tokens"], 1024);
    }

    #[test]
    fn empty_input_gets_placeholder() {
        let payload = responses_payload("gpt-5", "low", 0.7, &[], 0, false);
        assert_eq!(payload["input"], json!([{"role": "user", "content": ""}]));
        assert!(payload.get("instructions").is_none());
    }

    #[test]
    fn output_budget_floors() {
        assert_eq!(output_budget("gpt-5", 1), 1024);
        assert_eq!(output_budget("gpt-5", 4096), 4096);
        assert_eq!(output_budget("gpt-4o", 1), 256);
        assert_eq!(output_budget("gpt-4o", 0), 1024);
    }

    #[test]
    fn chat_payload_branches_on_reasoning() {
        let plain = chat_payload("gpt-4o", 0.2, &messages(), 300, true);
        assert_eq!(plain["max_tokens"], 300);
        assert_eq!(plain["temperature"], json!(0.2));
        assert_eq!(plain["stream"], json!(true));
        assert!(plain.get("max_completion_tokens").is_none());
        assert_eq!(plain["messages"].as_array().expect("messages").len(), 5);

        let reasoning = chat_payload("o3", 0.2, &messages(), 10, false);
        assert_eq!(reasoning["max_completion_tokens"], 1024);
        assert!(reasoning.get("max_tokens").is_none());
        assert!(reasoning.get("temperature").is_none());
    }
}
