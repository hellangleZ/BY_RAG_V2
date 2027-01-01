//! The MCP tool implementations.
//!
//! Scope and actor identity come from the [`CallerContext`] (verified per HTTP
//! request when identity headers were presented, otherwise from `Config`).
//! Tool arguments never set `actor_role` toward `byrag-mem`.

use serde_json::{json, Map, Value};

use crate::caller::CallerContext;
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
const FOLDED_INTO_METADATA: [&str; 3] = ["key", "value", "conversation_id"];

/// Body of a memory call: the declared arguments plus scope and actor from `ctx`.
fn memory_body(ctx: &CallerContext, args: &Value, fields: &[&str]) -> Value {
    let mut body = Map::new();
    for field in fields {
        if *field == "actor_role"
            || *field == "actor_user_id"
            || *field == "tenant_id"
            || *field == "workspace_id"
        {
            continue;
        }
        if let Some(value) = args.get(*field) {
            body.insert((*field).to_string(), value.clone());
        }
    }
    body.insert("tenant_id".to_string(), json!(ctx.tenant_id(args)));
    body.insert("workspace_id".to_string(), json!(ctx.workspace_id(args)));
    body.insert("actor_user_id".to_string(), json!(ctx.actor_user_id(args)));
    body.insert("actor_role".to_string(), json!(ctx.actor_role()));
    // Tool args never set actor_role; keep body clean of any smuggled role.
    Value::Object(body)
}

/// The outcome of an upstream call that produced no status.
fn failed(error: UpstreamError) -> ToolOutcome {
    ToolOutcome::error(error.to_string())
}

/// `memory_context`
pub async fn memory_context(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    if let Some(outcome) = reject_removed_tiers(args) {
        return outcome;
    }
    let max_chars = context::max_chars(args);
    let outcome = match &config.context_url {
        Some(url) => {
            upstream
                .context_post(config, url, gateway_body(ctx, args))
                .await
        }
        None => {
            let body = context::retrieve_body_with(
                args,
                &ctx.tenant_id(args),
                &ctx.workspace_id(args),
                ctx.actor_user_id(args),
                &ctx.actor_role(),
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
fn gateway_body(ctx: &CallerContext, args: &Value) -> Value {
    let mut body = Map::new();
    for field in CONTEXT_GATEWAY_FIELDS {
        if field == "actor_user_id" || field == "actor_role" {
            continue;
        }
        if let Some(value) = args.get(field) {
            body.insert(field.to_string(), value.clone());
        }
    }
    body.insert("tenant_id".to_string(), json!(ctx.tenant_id(args)));
    body.insert("workspace_id".to_string(), json!(ctx.workspace_id(args)));
    body.insert("actor_user_id".to_string(), json!(ctx.actor_user_id(args)));
    body.insert("actor_role".to_string(), json!(ctx.actor_role()));
    Value::Object(body)
}

/// `memory_write`
pub async fn memory_write(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    // Reject removed memory tiers up front with a clear message (never forward
    // a request to a `wm`/`graph` tier).
    if let Some(tier) = args.get("tier").and_then(Value::as_str) {
        let lower = tier.trim().to_ascii_lowercase();
        if lower == "wm" || lower == "graph" {
            return ToolOutcome::error(format!(
                "Unsupported memory tier '{tier}'; supported tiers: preferences, semantic, stm"
            ));
        }
    }
    let fields = [
        "tier",
        "content",
        "data",
        "key",
        "value",
        "conversation_id",
        "scope",
        "metadata",
        "user_id",
        "occurred_at",
        "occurred_from",
        "occurred_to",
        "valid_from",
        "valid_until",
        "expires_at",
        "ttl_s",
        "auto_supersede",
        "supersedes",
    ];
    let mut body = memory_body(ctx, args, &fields);

    // Fold `key`/`value`/`conversation_id` into metadata as well (metadata wins).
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

/// Reject explicit `wm`/`graph` entries in a `tiers` array before upstream fanout.
fn reject_removed_tiers(args: &Value) -> Option<ToolOutcome> {
    let list = args.get("tiers").and_then(Value::as_array)?;
    for item in list {
        if let Some(t) = item.as_str() {
            let lower = t.trim().to_ascii_lowercase();
            if lower == "wm" || lower == "graph" {
                return Some(ToolOutcome::error(format!(
                    "Unsupported memory tier '{t}'; supported tiers: preferences, semantic, stm"
                )));
            }
        }
    }
    None
}

/// `memory_search`
pub async fn memory_search(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    if let Some(outcome) = reject_removed_tiers(args) {
        return outcome;
    }
    let fields = [
        "query",
        "top_k",
        "tiers",
        "scopes",
        "memory_kinds",
        "path_prefixes",
        "entity",
        "relation",
        "as_of",
        "valid_at",
        "include_superseded",
        "user_id",
    ];
    memory_call(config, ctx, upstream, args, "/v1/memory/search", &fields).await
}

/// `memory_read`
pub async fn memory_read(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    if let Some(tier) = args.get("tier").and_then(Value::as_str) {
        let lower = tier.trim().to_ascii_lowercase();
        if lower == "wm" || lower == "graph" {
            return ToolOutcome::error(format!(
                "Unsupported memory tier '{tier}'; supported tiers: preferences, semantic, stm"
            ));
        }
    }
    let fields = [
        "tier",
        "key",
        "conversation_id",
        "exclude_recent_turns",
        "include_superseded",
        "as_of",
        "valid_at",
        "user_id",
        "limit",
        "top_k",
    ];
    memory_call(config, ctx, upstream, args, "/v1/memory/read", &fields).await
}

/// `memory_get`
pub async fn memory_get(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    let fields = ["path", "start_line", "max_lines", "user_id"];
    memory_call(config, ctx, upstream, args, "/v1/memory/get", &fields).await
}

/// `memory_delete`: `path` defaults to `""` (AMF's convention when deleting by
/// `entry_id` or without a path).
pub async fn memory_delete(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    let fields = ["key", "entry_id", "user_id"];
    let mut body = memory_body(ctx, args, &fields);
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
pub async fn memory_stats(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    memory_call(config, ctx, upstream, args, "/v1/memory/stats", &[]).await
}

/// `memory_status`: a `GET` with the service key; the resolved scope and actor
/// travel as query parameters (AMF's `/status` ignores them, byrag-mem too).
pub async fn memory_status(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    let tenant_id = ctx.tenant_id(args);
    let workspace_id = ctx.workspace_id(args);
    let actor_id = ctx.actor_user_id(args);
    let role = ctx.actor_role();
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
pub async fn rag_query(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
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
        .rag_post_auth(
            config,
            "/api/query",
            Value::Object(body),
            &rag_auth_for(ctx, config),
            config.rag_timeout,
        )
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `rag_build`
pub async fn rag_build(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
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
        .rag_post_auth(
            config,
            "/api/build",
            Value::Object(body),
            &rag_auth_for(ctx, config),
            config.rag_timeout,
        )
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

/// `graph_search`: keyword search, or the relations of one entity when `name`
/// is given.
pub async fn graph_search(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    match string_arg(args, "name") {
        Some(name) => {
            rag_get_scoped(
                config,
                ctx,
                upstream,
                &["graph", "entity", &name, "relations"],
                &[],
            )
            .await
        }
        None => {
            let query = string_arg(args, "query").unwrap_or_default();
            rag_get_scoped(
                config,
                ctx,
                upstream,
                &["graph", "search"],
                &[("q", &query)],
            )
            .await
        }
    }
}

/// `graph_neighbors`
pub async fn graph_neighbors(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    let name = string_arg(args, "name").unwrap_or_default();
    let depth = args.get("depth").map(|depth| depth.to_string());
    let query: Vec<(&str, &str)> = depth
        .as_deref()
        .map(|depth| vec![("depth", depth)])
        .unwrap_or_default();
    rag_get_scoped(
        config,
        ctx,
        upstream,
        &["graph", "entity", &name, "neighbors"],
        &query,
    )
    .await
}

/// `graph_path`
pub async fn graph_path(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    let from = string_arg(args, "from").unwrap_or_default();
    let to = string_arg(args, "to").unwrap_or_default();
    let max_depth = args.get("max_depth").map(|depth| depth.to_string());
    let mut query = vec![("from", from.as_str()), ("to", to.as_str())];
    if let Some(max_depth) = max_depth.as_deref() {
        query.push(("max_depth", max_depth));
    }
    rag_get_scoped(config, ctx, upstream, &["graph", "path"], &query).await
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
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
    path: &str,
    fields: &[&str],
) -> ToolOutcome {
    let body = memory_body(ctx, args, fields);
    match upstream.memory_post(config, path, body).await {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

fn rag_auth_for(ctx: &CallerContext, config: &Config) -> crate::caller::RagAuth {
    if !ctx.is_verified() {
        return crate::caller::RagAuth::ConfigJwt;
    }
    ctx.resolve_context_scope(&Value::Null, config)
        .map(|scope| scope.rag_auth)
        .unwrap_or(crate::caller::RagAuth::ConfigJwt)
}

async fn rag_get_scoped(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    segments: &[&str],
    query: &[(&str, &str)],
) -> ToolOutcome {
    let auth = rag_auth_for(ctx, config);
    match upstream
        .rag_get_auth(config, segments, query, &auth, config.rag_timeout)
        .await
    {
        Ok(response) => response::interpret(response),
        Err(error) => failed(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caller::IdentitySource;

    fn ctx() -> CallerContext {
        CallerContext::from_config(&Config {
            tenant_id: "tenant-a".to_string(),
            workspace_id: "workspace-a".to_string(),
            actor_user_id: Some("alice".to_string()),
            actor_role: "user".to_string(),
            allow_actor_override: false,
            ..Config::default()
        })
    }

    #[test]
    fn memory_bodies_carry_arguments_scope_and_actor() {
        let body = memory_body(
            &ctx(),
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
    fn actor_role_arguments_never_reach_the_memory_body() {
        let body = memory_body(
            &ctx(),
            &json!({
                "query": "q", "tenant_id": "tenant-b", "workspace_id": "workspace-b",
                "actor_user_id": "victim", "actor_role": "admin"
            }),
            &["query", "tenant_id", "actor_role", "actor_user_id"],
        );
        assert_eq!(body["tenant_id"], json!("tenant-a"));
        assert_eq!(body["actor_user_id"], json!("alice"));
        assert_eq!(body["actor_role"], json!("user"));
        assert!(body.get("tenant_id").is_some());
        // actor_role arg ignored even when allow_actor_override is true.
        let open_ctx = ctx().with_scope_override(true);
        let body2 = memory_body(
            &open_ctx,
            &json!({ "query": "q", "actor_user_id": "bob", "actor_role": "admin" }),
            &["query", "actor_user_id", "actor_role"],
        );
        assert_eq!(body2["actor_user_id"], json!("bob"));
        assert_eq!(body2["actor_role"], json!("user"));
    }

    #[test]
    fn verified_context_overrides_all_tool_scope_args() {
        let verified = CallerContext {
            source: IdentitySource::TenantKey {
                tenant_id: "tenant-b".to_string(),
                presented_key: "kb".to_string(),
                is_master_projection_key: false,
            },
            default_tenant_id: "tenant-a".to_string(),
            default_workspace_id: "ws-a".to_string(),
            default_actor_user_id: None,
            configured_actor_role: "user".to_string(),
            header_workspace_id: Some("ws-b".to_string()),
            header_actor_user_id: Some("user-b".to_string()),
            allow_scope_override: true,
        };
        let body = memory_body(
            &verified,
            &json!({
                "query": "q", "tenant_id": "tenant-a", "workspace_id": "evil",
                "actor_user_id": "spoofed", "actor_role": "service"
            }),
            &["query"],
        );
        assert_eq!(body["tenant_id"], json!("tenant-b"));
        assert_eq!(body["workspace_id"], json!("ws-b"));
        assert_eq!(body["actor_user_id"], json!("user-b"));
        assert_eq!(body["actor_role"], json!("user"));
    }

    #[test]
    fn an_unset_actor_is_sent_as_null() {
        let ctx = CallerContext::from_config(&Config::default());
        let body = memory_body(&ctx, &json!({ "query": "q" }), &["query"]);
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
