//! The MCP tool implementations.
//!
//! Every tool is a pure mapping from validated arguments to one upstream call:
//! no state, no policy, no LLM on the memory path. Scope comes from the
//! arguments or the configured defaults and is always passed to the server,
//! which is the only place authorization happens.

use serde_json::{json, Map, Value};

use crate::config::Config;
use crate::context;
use crate::response::{self, ToolOutcome};
use crate::upstream::{Upstream, UpstreamError};

/// Arguments forwarded to `BYRAG_MCP_CONTEXT_URL` in `memory_context`.
const CONTEXT_GATEWAY_FIELDS: [&str; 11] = [
    "query",
    "conversation_id",
    "user_id",
    "max_chars",
    "top_k",
    "tiers",
    "scopes",
    "memory_kinds",
    "path_prefixes",
    "actor_user_id",
    "actor_role",
];

/// The `memory_write` arguments the server also reads from `metadata`.
const FOLDED_INTO_METADATA: [&str; 7] = [
    "key",
    "value",
    "subject",
    "relation",
    "obj",
    "conversation_id",
    "task_id",
];

/// Body of a memory call: the declared arguments plus scope and actor.
fn memory_body(config: &Config, args: &Value, fields: &[&str]) -> Value {
    let mut body = Map::new();
    for field in fields {
        if let Some(value) = args.get(*field) {
            body.insert((*field).to_string(), value.clone());
        }
    }
    body.insert(
        "tenant_id".to_string(),
        json!(scope(args, "tenant_id", &config.tenant_id)),
    );
    body.insert(
        "workspace_id".to_string(),
        json!(scope(args, "workspace_id", &config.workspace_id)),
    );
    body.insert(
        "actor_user_id".to_string(),
        json!(actor_user_id(config, args)),
    );
    body.insert("actor_role".to_string(), json!(actor_role(config, args)));
    Value::Object(body)
}

/// The actor user of a call: the argument, else the configured actor.
fn actor_user_id(config: &Config, args: &Value) -> Option<String> {
    optional_text(args, "actor_user_id").or_else(|| config.actor_user_id.clone())
}

/// The actor role of a call: the argument, else the configured role (`user` if blank).
fn actor_role(config: &Config, args: &Value) -> String {
    optional_text(args, "actor_role")
        .or_else(|| non_blank(&config.actor_role))
        .unwrap_or_else(|| "user".to_string())
}

/// A non-blank string argument, trimmed.
fn optional_text(args: &Value, name: &str) -> Option<String> {
    args.get(name).and_then(Value::as_str).and_then(non_blank)
}

/// A string trimmed, or `None` when it is blank.
fn non_blank(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// A scope argument, or the configured default.
fn scope(args: &Value, name: &str, default: &str) -> String {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(default)
        .to_string()
}

/// The outcome of an upstream call that produced no status.
fn failed(error: UpstreamError) -> ToolOutcome {
    ToolOutcome::error(error.to_string())
}

/// `memory_context`
pub async fn memory_context(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let max_chars = context::max_chars(args);
    let outcome = match &config.context_url {
        Some(url) => {
            upstream
                .context_post(config, url, gateway_body(config, args))
                .await
        }
        None => {
            let body = context::retrieve_body(
                config,
                args,
                &scope(args, "tenant_id", &config.tenant_id),
                &scope(args, "workspace_id", &config.workspace_id),
            );
            upstream
                .memory_post(config, "/v1/memory/retrieve", body)
                .await
        }
    };
    let response = match outcome {
        Ok(response) => response,
        Err(error) => return failed(error),
    };
    match response::classify(response) {
        Ok(data) => {
            let text = if config.context_url.is_some() {
                context::render_gateway(&data, max_chars)
            } else {
                context::render(&data, max_chars)
            };
            ToolOutcome::ok(text)
        }
        Err(text) => ToolOutcome::error(text),
    }
}

/// The request body sent to `BYRAG_MCP_CONTEXT_URL`.
fn gateway_body(config: &Config, args: &Value) -> Value {
    let mut body = Map::new();
    for field in CONTEXT_GATEWAY_FIELDS {
        if let Some(value) = args.get(field) {
            body.insert(field.to_string(), value.clone());
        }
    }
    body.insert(
        "tenant_id".to_string(),
        json!(scope(args, "tenant_id", &config.tenant_id)),
    );
    body.insert(
        "workspace_id".to_string(),
        json!(scope(args, "workspace_id", &config.workspace_id)),
    );
    body.insert(
        "actor_user_id".to_string(),
        json!(actor_user_id(config, args)),
    );
    body.insert("actor_role".to_string(), json!(actor_role(config, args)));
    Value::Object(body)
}

/// `memory_write`
pub async fn memory_write(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let fields = [
        "tier",
        "content",
        "key",
        "value",
        "subject",
        "relation",
        "obj",
        "conversation_id",
        "task_id",
        "scope",
        "metadata",
        "user_id",
    ];
    let mut body = memory_body(config, args, &fields);

    // The upstream contract knows `key`/`value`/`subject`/`relation`/`obj` at the
    // top level and `conversation_id`/`task_id` in metadata; give the server both.
    if let Some(object) = body.as_object_mut() {
        let folded: Vec<(&str, Value)> = FOLDED_INTO_METADATA
            .iter()
            .filter_map(|field| object.get(*field).map(|value| (*field, value.clone())))
            .collect();
        let metadata = object.entry("metadata").or_insert_with(|| json!({}));
        if let Some(metadata) = metadata.as_object_mut() {
            for (field, value) in folded {
                metadata.entry(field.to_string()).or_insert(value);
            }
        }
    }

    match upstream.memory_post(config, "/v1/memory/write", body).await {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `memory_search`
pub async fn memory_search(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let fields = [
        "query",
        "top_k",
        "tiers",
        "scopes",
        "memory_kinds",
        "path_prefixes",
        "conversation_id",
        "task_id",
        "user_id",
    ];
    memory_call(config, upstream, args, "/v1/memory/search", &fields).await
}

/// `memory_read`
pub async fn memory_read(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let fields = [
        "tier",
        "key",
        "conversation_id",
        "task_id",
        "user_id",
        "query",
        "limit",
        "top_k",
    ];
    memory_call(config, upstream, args, "/v1/memory/read", &fields).await
}

/// `memory_get`
pub async fn memory_get(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let fields = ["path", "start_line", "max_lines", "user_id"];
    memory_call(config, upstream, args, "/v1/memory/get", &fields).await
}

/// `memory_delete`: `path` defaults to `""` (AMF's convention when deleting by
/// `entry_id` or without a path).
pub async fn memory_delete(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let fields = ["key", "entry_id", "user_id"];
    let mut body = memory_body(config, args, &fields);
    body["path"] = json!(args.get("path").and_then(Value::as_str).unwrap_or_default());
    match upstream
        .memory_post(config, "/v1/memory/delete", body)
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `memory_stats`
pub async fn memory_stats(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    memory_call(config, upstream, args, "/v1/memory/stats", &[]).await
}

/// `memory_status`: a `GET` with the service key; the resolved scope and actor
/// travel as query parameters (AMF's `/status` ignores them, byrag-mem too).
pub async fn memory_status(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let tenant_id = scope(args, "tenant_id", &config.tenant_id);
    let workspace_id = scope(args, "workspace_id", &config.workspace_id);
    let actor_id = actor_user_id(config, args);
    let role = actor_role(config, args);
    let mut query = vec![
        ("tenant_id", tenant_id.as_str()),
        ("workspace_id", workspace_id.as_str()),
        ("actor_role", role.as_str()),
    ];
    if let Some(actor) = actor_id.as_deref() {
        query.push(("actor_user_id", actor));
    }
    match upstream
        .memory_get(config, "/v1/memory/status", &query)
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `rag_query`: the only tool whose answer is written by an LLM.
pub async fn rag_query(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let mut body = Map::new();
    body.insert("question".to_string(), args["question"].clone());
    for field in [
        "top_k",
        "use_bm25",
        "use_graph",
        "use_rerank",
        "auto_route",
        "check_groundedness",
    ] {
        if let Some(value) = args.get(field) {
            body.insert(field.to_string(), value.clone());
        }
    }
    match upstream
        .rag_post(config, "/api/query", Value::Object(body))
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `rag_build`
pub async fn rag_build(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let mut body = Map::new();
    let documents = match args.get("documents") {
        Some(documents) => documents.clone(),
        None => json!([{ "name": args["name"], "text": args["text"] }]),
    };
    body.insert("documents".to_string(), documents);
    if let Some(chunk_sizes) = args.get("chunk_sizes") {
        let joined = match chunk_sizes {
            Value::Array(items) => items
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(","),
            other => other.as_str().unwrap_or_default().to_string(),
        };
        body.insert("chunk_sizes".to_string(), json!(joined));
    }
    if let Some(generate_questions) = args.get("generate_questions") {
        body.insert("generate_questions".to_string(), generate_questions.clone());
    }
    match upstream
        .rag_post(config, "/api/build", Value::Object(body))
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `graph_search`: keyword search, or the relations of one entity when `name`
/// is given.
pub async fn graph_search(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    match string_arg(args, "name") {
        Some(name) => {
            rag_get(
                config,
                upstream,
                &["graph", "entity", &name, "relations"],
                &[],
            )
            .await
        }
        None => {
            let query = string_arg(args, "query").unwrap_or_default();
            rag_get(config, upstream, &["graph", "search"], &[("q", &query)]).await
        }
    }
}

/// `graph_neighbors`
pub async fn graph_neighbors(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let name = string_arg(args, "name").unwrap_or_default();
    let depth = args.get("depth").map(|depth| depth.to_string());
    let query: Vec<(&str, &str)> = depth
        .as_deref()
        .map(|depth| vec![("depth", depth)])
        .unwrap_or_default();
    rag_get(
        config,
        upstream,
        &["graph", "entity", &name, "neighbors"],
        &query,
    )
    .await
}

/// `graph_path`
pub async fn graph_path(config: &Config, upstream: &Upstream, args: &Value) -> ToolOutcome {
    let from = string_arg(args, "from").unwrap_or_default();
    let to = string_arg(args, "to").unwrap_or_default();
    let max_depth = args.get("max_depth").map(|depth| depth.to_string());
    let mut query = vec![("from", from.as_str()), ("to", to.as_str())];
    if let Some(max_depth) = max_depth.as_deref() {
        query.push(("max_depth", max_depth));
    }
    rag_get(config, upstream, &["graph", "path"], &query).await
}

/// A non-blank string argument.
fn string_arg(args: &Value, name: &str) -> Option<String> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

async fn memory_call(
    config: &Config,
    upstream: &Upstream,
    args: &Value,
    path: &str,
    fields: &[&str],
) -> ToolOutcome {
    let body = memory_body(config, args, fields);
    match upstream.memory_post(config, path, body).await {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

async fn rag_get(
    config: &Config,
    upstream: &Upstream,
    segments: &[&str],
    query: &[(&str, &str)],
) -> ToolOutcome {
    match upstream.rag_get(config, segments, query).await {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            tenant_id: "tenant-a".to_string(),
            workspace_id: "workspace-a".to_string(),
            actor_user_id: Some("alice".to_string()),
            actor_role: "user".to_string(),
            ..Config::default()
        }
    }

    #[test]
    fn memory_bodies_carry_arguments_scope_and_actor() {
        let body = memory_body(
            &config(),
            &json!({ "query": "q", "top_k": 3, "tiers": ["semantic"] }),
            &["query", "top_k", "tiers", "memory_kinds"],
        );
        assert_eq!(
            body,
            json!({
                "query": "q",
                "top_k": 3,
                "tiers": ["semantic"],
                "tenant_id": "tenant-a",
                "workspace_id": "workspace-a",
                "actor_user_id": "alice",
                "actor_role": "user"
            })
        );
    }

    #[test]
    fn scope_arguments_override_the_defaults_and_blank_ones_do_not() {
        let body = memory_body(
            &config(),
            &json!({ "query": "q", "tenant_id": " tenant-b ", "workspace_id": "  " }),
            &["query"],
        );
        assert_eq!(body["tenant_id"], json!("tenant-b"));
        assert_eq!(body["workspace_id"], json!("workspace-a"));
    }

    #[test]
    fn actor_arguments_override_the_configured_actor() {
        let body = memory_body(
            &config(),
            &json!({ "query": "q", "actor_user_id": " bob ", "actor_role": " admin " }),
            &["query"],
        );
        assert_eq!(body["actor_user_id"], json!("bob"));
        assert_eq!(body["actor_role"], json!("admin"));

        let blank = memory_body(
            &config(),
            &json!({ "query": "q", "actor_user_id": "  ", "actor_role": "" }),
            &["query"],
        );
        assert_eq!(blank["actor_user_id"], json!("alice"));
        assert_eq!(blank["actor_role"], json!("user"));

        let mut empty_role = config();
        empty_role.actor_role = String::new();
        assert_eq!(
            memory_body(&empty_role, &json!({ "query": "q" }), &["query"])["actor_role"],
            json!("user")
        );
    }

    #[test]
    fn a_memory_body_never_carries_an_argument_outside_its_field_list() {
        let body = memory_body(
            &config(),
            &json!({ "query": "q", "path": "x.md" }),
            &["query"],
        );
        assert!(body.get("path").is_none());
        assert!(body.get("key").is_none());
    }

    #[test]
    fn an_unset_actor_is_sent_as_null() {
        let body = memory_body(&Config::default(), &json!({ "query": "q" }), &["query"]);
        assert_eq!(body["actor_user_id"], Value::Null);
        assert_eq!(body["actor_role"], json!("user"));
    }

    #[test]
    fn graph_names_are_trimmed_and_blank_ones_fall_back() {
        assert_eq!(
            string_arg(&json!({ "name": " Alice " }), "name").as_deref(),
            Some("Alice")
        );
        assert_eq!(string_arg(&json!({ "name": "  " }), "name"), None);
        assert_eq!(string_arg(&json!({}), "name"), None);
    }

    #[test]
    fn chunk_sizes_are_joined_into_the_upstream_string() {
        let joined = |value: &Value| match value {
            Value::Array(items) => items
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(","),
            other => other.as_str().unwrap_or_default().to_string(),
        };
        assert_eq!(joined(&json!([500, 1000])), "500,1000");
        assert_eq!(joined(&json!("500,1000")), "500,1000");
    }
}
