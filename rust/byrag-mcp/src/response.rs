//! Turning an upstream response into a tool result.
//!
//! The rule is the same for every tool: an upstream failure is a *tool* error
//! (`isError: true`, carrying the status and the server's message), never a
//! JSON-RPC error. Protocol-level problems stay in [`crate::jsonrpc`].

use serde_json::Value;

use crate::text::truncate_chars;
use crate::upstream::UpstreamResponse;

/// Longest upstream error message kept, in characters.
const MAX_ERROR_CHARS: usize = 2_000;

/// The result of one tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolOutcome {
    /// The text of the single content block.
    pub text: String,
    /// `true` when the call failed.
    pub is_error: bool,
    /// Optional MCP `structuredContent` payload.
    pub structured_content: Option<Value>,
}

impl ToolOutcome {
    /// A successful result.
    pub fn ok(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            structured_content: None,
        }
    }

    /// A failed result.
    pub fn error(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            is_error: true,
            structured_content: None,
        }
    }

    /// A successful result with structured content.
    pub fn ok_with_structured(text: impl Into<String>, structured: Value) -> Self {
        Self {
            text: text.into(),
            is_error: false,
            structured_content: Some(structured),
        }
    }

    /// A failed result with structured content.
    pub fn error_with_data(text: impl Into<String>, structured: Value) -> Self {
        Self {
            text: text.into(),
            is_error: true,
            structured_content: Some(structured),
        }
    }
}

/// Split an upstream response into the payload or the error text.
///
/// * a JSON-RPC error object is an error, whatever the status;
/// * a status of 400 or more is an error with the server's message;
/// * a `{"status":"error"}` envelope is an error with its `code`;
/// * anything else is a success, and the payload is the `data` of a
///   `{"status":"success","data":…}` envelope when there is one.
pub fn classify(response: UpstreamResponse) -> Result<Value, String> {
    let UpstreamResponse { status, body } = response;
    if let Some((code, message)) = json_rpc_error(&body) {
        return Err(format!("upstream JSON-RPC error {code}: {message}"));
    }
    if status >= 400 {
        return Err(format!("upstream error {status}: {}", error_message(&body)));
    }
    if body.get("status").and_then(Value::as_str) == Some("error") {
        let code = body
            .get("code")
            .map_or_else(|| status.to_string(), Value::to_string);
        return Err(format!("upstream error {code}: {}", error_message(&body)));
    }
    Ok(unwrap_envelope(&body))
}

/// Interpret an upstream response as a tool result: the payload as pretty JSON,
/// or the error text with `isError: true`.
pub fn interpret(response: UpstreamResponse) -> ToolOutcome {
    match classify(response) {
        Ok(data) => ToolOutcome::ok(pretty(&data)),
        Err(text) => ToolOutcome::error(text),
    }
}

/// The `code` and `message` of a JSON-RPC error object, if `body` is one.
fn json_rpc_error(body: &Value) -> Option<(String, String)> {
    let error = body.get("error")?.as_object()?;
    let message = error.get("message")?.as_str()?;
    let code = error
        .get("code")
        .map_or_else(|| "unknown".to_string(), Value::to_string);
    Some((code, truncate_chars(message, MAX_ERROR_CHARS).to_string()))
}

/// The message an upstream error carries.
fn error_message(body: &Value) -> String {
    let message = ["message", "detail", "error"]
        .into_iter()
        .find_map(|key| body.get(key).and_then(Value::as_str))
        .map(str::to_string)
        .unwrap_or_else(|| match body {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        });
    truncate_chars(&message, MAX_ERROR_CHARS).to_string()
}

/// The payload inside a success envelope, or the body itself.
fn unwrap_envelope(body: &Value) -> Value {
    if body.get("status").and_then(Value::as_str) == Some("success") {
        if let Some(data) = body.get("data") {
            return data.clone();
        }
    }
    body.clone()
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn response(status: u16, body: Value) -> UpstreamResponse {
        UpstreamResponse { status, body }
    }

    #[test]
    fn success_envelopes_are_unwrapped_and_pretty_printed() {
        let outcome = interpret(response(
            200,
            json!({ "status": "success", "data": { "hits": [] } }),
        ));
        assert!(!outcome.is_error);
        assert_eq!(outcome.text, "{\n  \"hits\": []\n}");
    }

    #[test]
    fn plain_bodies_are_pretty_printed_as_they_are() {
        let outcome = interpret(response(200, json!({ "answer": "hi" })));
        assert!(!outcome.is_error);
        assert_eq!(outcome.text, "{\n  \"answer\": \"hi\"\n}");
        let scalar = interpret(response(200, json!("pong")));
        assert_eq!(scalar.text, "\"pong\"");
    }

    #[test]
    fn http_errors_carry_the_status_and_the_server_message() {
        let outcome = interpret(response(
            403,
            json!({ "status": "error", "message": "tenant is not allowed", "code": 403 }),
        ));
        assert!(outcome.is_error);
        assert_eq!(outcome.text, "upstream error 403: tenant is not allowed");

        let rag = interpret(response(
            422,
            json!({ "detail": "top_k must be between 1 and 20." }),
        ));
        assert!(rag.is_error);
        assert_eq!(
            rag.text,
            "upstream error 422: top_k must be between 1 and 20."
        );

        let plain = interpret(response(502, json!("bad gateway")));
        assert_eq!(plain.text, "upstream error 502: bad gateway");

        let opaque = interpret(response(500, json!({ "oops": true })));
        assert_eq!(opaque.text, "upstream error 500: {\"oops\":true}");
    }

    #[test]
    fn error_envelopes_with_a_success_status_are_still_errors() {
        let outcome = interpret(response(
            200,
            json!({ "status": "error", "message": "nope", "code": 409 }),
        ));
        assert!(outcome.is_error);
        assert_eq!(outcome.text, "upstream error 409: nope");

        let no_code = interpret(response(
            200,
            json!({ "status": "error", "message": "nope" }),
        ));
        assert_eq!(no_code.text, "upstream error 200: nope");
    }

    #[test]
    fn json_rpc_errors_are_errors_whatever_the_status() {
        let outcome = interpret(response(
            200,
            json!({ "jsonrpc": "2.0", "id": 1, "error": { "code": -32602, "message": "bad params" } }),
        ));
        assert!(outcome.is_error);
        assert_eq!(outcome.text, "upstream JSON-RPC error -32602: bad params");

        let no_code = interpret(response(500, json!({ "error": { "message": "boom" } })));
        assert_eq!(no_code.text, "upstream JSON-RPC error unknown: boom");
    }

    #[test]
    fn long_error_messages_are_bounded() {
        let message = "x".repeat(MAX_ERROR_CHARS + 100);
        let outcome = interpret(response(400, json!({ "message": message })));
        assert_eq!(
            outcome.text.chars().count(),
            "upstream error 400: ".len() + MAX_ERROR_CHARS
        );
    }

    #[test]
    fn constructors() {
        assert_eq!(
            ToolOutcome::ok("a"),
            ToolOutcome {
                text: "a".into(),
                is_error: false,
                structured_content: None,
            }
        );
        assert_eq!(
            ToolOutcome::error("b"),
            ToolOutcome {
                text: "b".into(),
                is_error: true,
                structured_content: None,
            }
        );
    }
}
