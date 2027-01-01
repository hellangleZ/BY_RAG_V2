//! The MCP request handler shared by both transports.
//!
//! [`Server::handle`] takes one JSON-RPC message and returns the response, or
//! `None` when the message is a notification and must not be answered. The
//! stdio and the HTTP transport both call it and differ only in how the bytes
//! travel, so the two can never disagree.
//!
//! Protocol errors are JSON-RPC errors; a tool that fails (upstream status,
//! timeout, unknown tool) is a tool result with `isError: true`.

use std::sync::Arc;

use serde_json::{json, Value};

use crate::caller::{CallerContext, JwtIdentityCache};
use crate::config::Config;
use crate::context_pack;
use crate::jsonrpc::{self, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR};
use crate::redact;
use crate::response::ToolOutcome;
use crate::schema;
use crate::tools;
use crate::upstream::Upstream;
use crate::validate;

/// The MCP protocol revision this adapter speaks.
pub const PROTOCOL_VERSION: &str = "2024-11-05";
/// The server name reported by `initialize`.
pub const SERVER_NAME: &str = "byrag-mcp";
/// The server version reported by `initialize`.
pub const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

/// The MCP handler: one tool table, one upstream client.
#[derive(Debug, Clone)]
pub struct Server {
    config: Config,
    upstream: Upstream,
    pub(crate) jwt_cache: Arc<JwtIdentityCache>,
}

impl Server {
    /// Build a server for `config`.
    pub fn new(config: Config) -> Self {
        Self {
            config,
            upstream: Upstream::new(),
            jwt_cache: Arc::new(JwtIdentityCache::new()),
        }
    }

    /// The upstream client shared by all tools.
    pub fn upstream(&self) -> &Upstream {
        &self.upstream
    }

    /// JWT identity cache used by HTTP per-request auth.
    pub fn jwt_cache(&self) -> &Arc<JwtIdentityCache> {
        &self.jwt_cache
    }

    /// Handle one JSON-RPC message with an explicit per-request [`CallerContext`].
    pub async fn handle_with_caller(
        &self,
        message: Value,
        caller: &CallerContext,
    ) -> Option<Value> {
        match message {
            Value::Array(items) => {
                if items.is_empty() {
                    return Some(jsonrpc::error(
                        &Value::Null,
                        INVALID_REQUEST,
                        "Invalid Request: an empty batch",
                    ));
                }
                let mut responses = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(response) = self.dispatch_with_caller(&item, caller).await {
                        responses.push(response);
                    }
                }
                (!responses.is_empty()).then_some(Value::Array(responses))
            }
            other => self.dispatch_with_caller(&other, caller).await,
        }
    }

    /// The configuration this server runs with.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Handle one line of JSON (one stdio message).
    ///
    /// Returns the response as a single line of JSON, or `None` when nothing
    /// must be written (a notification, or a batch of notifications).
    pub async fn handle_line(&self, line: &str) -> Option<String> {
        let message = match serde_json::from_str::<Value>(line) {
            Ok(message) => message,
            Err(error) => {
                let response =
                    jsonrpc::error(&Value::Null, PARSE_ERROR, format!("Parse error: {error}"));
                return Some(encode(&response));
            }
        };
        self.handle(message).await.map(|response| encode(&response))
    }

    /// Handle one JSON-RPC message: a request object or a batch array.
    pub async fn handle(&self, message: Value) -> Option<Value> {
        match message {
            Value::Array(items) => {
                if items.is_empty() {
                    return Some(jsonrpc::error(
                        &Value::Null,
                        INVALID_REQUEST,
                        "Invalid Request: an empty batch",
                    ));
                }
                let mut responses = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(response) = self.dispatch(&item).await {
                        responses.push(response);
                    }
                }
                (!responses.is_empty()).then_some(Value::Array(responses))
            }
            other => self.dispatch(&other).await,
        }
    }

    /// Answer one request object.
    ///
    /// `None` when the message is a notification: a valid method with no `id`.
    /// A message that is not a valid request (no method, wrong version, an `id`
    /// that is not a string, number or null) is answered with an
    /// `Invalid Request` error whose `id` is the request's or `null`.
    async fn dispatch(&self, request: &Value) -> Option<Value> {
        let caller = CallerContext::from_config(&self.config);
        self.dispatch_with_caller(request, &caller).await
    }

    async fn dispatch_with_caller(&self, request: &Value, caller: &CallerContext) -> Option<Value> {
        let id = request.get("id").cloned().unwrap_or(Value::Null);
        let valid_id = match &id {
            Value::Null | Value::String(_) | Value::Number(_) => true,
            Value::Bool(_) | Value::Array(_) | Value::Object(_) => false,
        };
        let version_ok = request
            .get("jsonrpc")
            .is_none_or(|version| version.as_str() == Some("2.0"));
        let Some(method) = request.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc::error(
                &id,
                INVALID_REQUEST,
                "Invalid Request: `method` must be a string",
            ));
        };
        if !valid_id || !version_ok {
            return Some(jsonrpc::error(
                &Value::Null,
                INVALID_REQUEST,
                "Invalid Request: `id` must be a string, number or null and `jsonrpc` must be \"2.0\"",
            ));
        }
        request.get("id")?;

        let params = request.get("params").unwrap_or(&Value::Null);
        Some(match method {
            "initialize" => jsonrpc::success(&id, self.initialize()),
            "ping" => jsonrpc::success(&id, json!({})),
            "tools/list" => jsonrpc::success(&id, self.tools_list()),
            "tools/call" => match self.call_tool(params, caller).await {
                Ok(result) => jsonrpc::success(&id, result),
                Err((code, message)) => jsonrpc::error(&id, code, message),
            },
            unknown => jsonrpc::error(
                &id,
                METHOD_NOT_FOUND,
                format!("Method not found: {unknown}"),
            ),
        })
    }

    fn initialize(&self) -> Value {
        json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": { "tools": {} },
            "serverInfo": { "name": SERVER_NAME, "version": SERVER_VERSION }
        })
    }

    fn tools_list(&self) -> Value {
        json!({ "tools": schema::TOOLS.iter().map(schema::ToolSpec::descriptor).collect::<Vec<_>>() })
    }

    /// Run `tools/call`. `Err` is a protocol error (`-32602`); a failing tool
    /// is `Ok` with `isError: true`.
    async fn call_tool(
        &self,
        params: &Value,
        caller: &CallerContext,
    ) -> Result<Value, (i64, String)> {
        let invalid = |message: &str| (INVALID_PARAMS, message.to_string());
        let object = params.as_object().ok_or_else(|| {
            invalid("tools/call params must be an object with `name` and `arguments`")
        })?;
        let name = object
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("tools/call params need a string `name`"))?;
        let Some(tool) = schema::find(name) else {
            tracing::warn!(tool = name, "unknown tool");
            return Ok(jsonrpc::tool_result(format!("Unknown tool: {name}"), true));
        };
        let arguments = object.get("arguments").unwrap_or(&Value::Null);
        validate::validate(tool, arguments).map_err(|message| (INVALID_PARAMS, message))?;

        let outcome = self.run(tool.name, caller, arguments).await;
        let text = redact::redact(&outcome.text, &self.config);
        let structured = outcome
            .structured_content
            .map(|value| redact_value(&value, &self.config));
        if outcome.is_error {
            tracing::warn!(tool = name, "tool call failed");
        } else {
            tracing::debug!(tool = name, "tool call succeeded");
        }
        Ok(jsonrpc::tool_result_with_structured(
            text,
            outcome.is_error,
            structured,
        ))
    }

    async fn run(&self, name: &str, ctx: &CallerContext, args: &Value) -> ToolOutcome {
        let config = &self.config;
        let upstream = &self.upstream;
        match name {
            "context_pack" => context_pack::run_context_pack(config, ctx, upstream, args).await,
            "memory_context" => tools::memory_context(config, ctx, upstream, args).await,
            "memory_write" => tools::memory_write(config, ctx, upstream, args).await,
            "memory_search" => tools::memory_search(config, ctx, upstream, args).await,
            "memory_read" => tools::memory_read(config, ctx, upstream, args).await,
            "memory_get" => tools::memory_get(config, ctx, upstream, args).await,
            "memory_delete" => tools::memory_delete(config, ctx, upstream, args).await,
            "memory_stats" => tools::memory_stats(config, ctx, upstream, args).await,
            "memory_status" => tools::memory_status(config, ctx, upstream, args).await,
            "rag_query" => tools::rag_query(config, ctx, upstream, args).await,
            "rag_build" => tools::rag_build(config, ctx, upstream, args).await,
            "graph_search" => tools::graph_search(config, ctx, upstream, args).await,
            "graph_neighbors" => tools::graph_neighbors(config, ctx, upstream, args).await,
            "graph_path" => tools::graph_path(config, ctx, upstream, args).await,
            other => ToolOutcome::error(format!("Unknown tool: {other}")),
        }
    }
}

fn redact_value(value: &Value, config: &Config) -> Value {
    match value {
        Value::String(text) => Value::String(redact::redact(text, config)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|v| redact_value(v, config)).collect())
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), redact_value(v, config)))
                .collect(),
        ),
        other => other.clone(),
    }
}

// A shared server, as both transports hold it.
/// A shared server, as both transports hold it.
pub type SharedServer = Arc<Server>;

/// Serialize a response as one line of JSON.
fn encode(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| {
        // A `Value` always serializes; keep a valid line even if that ever changes.
        json!({
            "jsonrpc": "2.0",
            "id": Value::Null,
            "error": { "code": jsonrpc::INTERNAL_ERROR, "message": "response could not be serialized" }
        })
        .to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> Server {
        Server::new(Config::default())
    }

    #[tokio::test]
    async fn a_malformed_line_is_a_parse_error() {
        let response = server().handle_line("{not json").await.expect("response");
        let value: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(value["jsonrpc"], json!("2.0"));
        assert_eq!(value["id"], Value::Null);
        assert_eq!(value["error"]["code"], json!(PARSE_ERROR));
        assert!(!response.contains('\n'));
    }

    #[tokio::test]
    async fn a_message_without_an_id_is_a_notification() {
        assert_eq!(
            server()
                .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
                .await,
            None
        );
        assert_eq!(
            server()
                .handle_line(r#"{"jsonrpc":"2.0","method":"no/such/method"}"#)
                .await,
            None
        );
    }

    #[tokio::test]
    async fn a_request_without_a_method_is_invalid() {
        let response = server()
            .handle_line(r#"{"jsonrpc":"2.0","id":1}"#)
            .await
            .unwrap();
        let value: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(value["error"]["code"], json!(INVALID_REQUEST));
        assert_eq!(value["id"], json!(1));

        for message in [json!(7), json!("text"), json!({ "jsonrpc": "2.0" })] {
            let response = server().handle(message.clone()).await.expect("response");
            assert_eq!(
                response["error"]["code"],
                json!(INVALID_REQUEST),
                "{message}"
            );
            assert_eq!(response["id"], Value::Null, "{message}");
        }
    }

    #[tokio::test]
    async fn a_wrong_version_or_a_structured_id_is_invalid() {
        let old = server()
            .handle(json!({ "jsonrpc": "1.0", "id": 1, "method": "ping" }))
            .await
            .unwrap();
        assert_eq!(old["error"]["code"], json!(INVALID_REQUEST));
        assert_eq!(old["id"], Value::Null);

        let structured = server()
            .handle(json!({ "jsonrpc": "2.0", "id": { "a": 1 }, "method": "ping" }))
            .await
            .unwrap();
        assert_eq!(structured["error"]["code"], json!(INVALID_REQUEST));

        let null_id = server()
            .handle(json!({ "jsonrpc": "2.0", "id": null, "method": "ping" }))
            .await
            .unwrap();
        assert_eq!(null_id["result"], json!({}));
        assert_eq!(null_id["id"], Value::Null);

        let no_version = server()
            .handle(json!({ "id": 3, "method": "ping" }))
            .await
            .unwrap();
        assert_eq!(no_version["result"], json!({}));
    }

    #[tokio::test]
    async fn batches_answer_in_order_and_drop_notifications() {
        let response = server()
            .handle_line(
                r#"[{"jsonrpc":"2.0","id":1,"method":"ping"},
                    {"jsonrpc":"2.0","method":"notifications/initialized"},
                    {"jsonrpc":"2.0","id":"two","method":"nope"}]"#,
            )
            .await
            .expect("response");
        let value: Value = serde_json::from_str(&response).unwrap();
        let items = value.as_array().expect("batch");
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["id"], json!(1));
        assert_eq!(items[0]["result"], json!({}));
        assert_eq!(items[1]["id"], json!("two"));
        assert_eq!(items[1]["error"]["code"], json!(METHOD_NOT_FOUND));

        assert_eq!(
            server()
                .handle_line(r#"[{"jsonrpc":"2.0","method":"ping"}]"#)
                .await,
            None
        );
        let empty = server().handle(json!([])).await.unwrap();
        assert_eq!(empty["error"]["code"], json!(INVALID_REQUEST));
    }

    #[tokio::test]
    async fn tools_call_params_must_name_a_tool() {
        for params in [json!("x"), json!({}), json!({ "name": 1 })] {
            let response = server()
                .handle(
                    json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params }),
                )
                .await
                .unwrap();
            assert_eq!(response["error"]["code"], json!(INVALID_PARAMS), "{params}");
        }
    }
}
