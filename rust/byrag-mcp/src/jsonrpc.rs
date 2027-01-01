//! JSON-RPC 2.0 envelopes and the MCP tool-result shape.
//!
//! Only the pieces the adapter needs: a success envelope, an error envelope and
//! the `tools/call` result. Every function returns a plain [`Value`]; nothing in
//! this module knows about transports.

use serde_json::{json, Value};

/// The request was not valid JSON.
pub const PARSE_ERROR: i64 = -32700;
/// The request is not a JSON-RPC 2.0 request object.
pub const INVALID_REQUEST: i64 = -32600;
/// The method does not exist.
pub const METHOD_NOT_FOUND: i64 = -32601;
/// The method exists but the params are unusable.
pub const INVALID_PARAMS: i64 = -32602;
/// An unexpected failure inside the adapter.
pub const INTERNAL_ERROR: i64 = -32603;

/// A successful response for `id`.
pub fn success(id: &Value, result: Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

/// An error response for `id`.
pub fn error(id: &Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message.into() }
    })
}

/// An MCP tool result: one text content block plus the error flag.
pub fn tool_result(text: impl Into<String>, is_error: bool) -> Value {
    json!({
        "content": [ { "type": "text", "text": text.into() } ],
        "isError": is_error
    })
}

/// An MCP tool result with an optional `structuredContent` field.
pub fn tool_result_with_structured(
    text: impl Into<String>,
    is_error: bool,
    structured: Option<Value>,
) -> Value {
    match structured {
        Some(value) => json!({
            "content": [ { "type": "text", "text": text.into() } ],
            "structuredContent": value,
            "isError": is_error
        }),
        None => tool_result(text, is_error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn success_and_error_envelopes() {
        assert_eq!(
            success(&json!(7), json!({ "ok": true })),
            json!({ "jsonrpc": "2.0", "id": 7, "result": { "ok": true } })
        );
        assert_eq!(
            error(&json!("abc"), METHOD_NOT_FOUND, "no such method"),
            json!({
                "jsonrpc": "2.0",
                "id": "abc",
                "error": { "code": -32601, "message": "no such method" }
            })
        );
    }

    #[test]
    fn tool_result_shape() {
        assert_eq!(
            tool_result("hello", false),
            json!({ "content": [ { "type": "text", "text": "hello" } ], "isError": false })
        );
        assert_eq!(tool_result("timeout", true)["isError"], json!(true));
    }

    #[test]
    fn error_codes_follow_json_rpc() {
        assert_eq!(PARSE_ERROR, -32700);
        assert_eq!(INVALID_REQUEST, -32600);
        assert_eq!(METHOD_NOT_FOUND, -32601);
        assert_eq!(INVALID_PARAMS, -32602);
        assert_eq!(INTERNAL_ERROR, -32603);
    }
}
