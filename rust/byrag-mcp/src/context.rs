//! `memory_context`: the composed retrieval and its text rendering.
//!
//! The default mode posts the standard lanes to `POST /v1/memory/retrieve` and
//! renders the per-lane results as one text block. Nothing here calls an LLM:
//! the lanes are reads and lexical/vector searches.
//!
//! When `BYRAG_MCP_CONTEXT_URL` is set the tool posts to that URL verbatim
//! instead (an AMF gateway `POST /v1/memory/context`) and renders its answer.

use serde_json::{json, Value};

use crate::config::Config;
use crate::text::{char_len, truncate_chars};

/// Length of the rendered context when the call omits `max_chars`.
pub const DEFAULT_MAX_CHARS: usize = 6_000;
/// Appended when the rendered context had to be cut.
const TRUNCATION_MARK: &str = "\n…[truncated]";
/// Shown for a lane that answered with nothing.
const EMPTY: &str = "(empty)";
/// Shown for a search lane without hits.
const NO_HITS: &str = "(no hits)";

/// The `POST /v1/memory/retrieve` body for one `memory_context` call.
///
/// The four standard lanes are `preferences`, `stm`, `semantic` and `graph`, in
/// that order. The `stm` lane needs a conversation id, so it is left out when
/// the call has none. `actor_user_id` / `actor_role` on the call override the
/// configured actor.
pub fn retrieve_body(config: &Config, args: &Value, tenant_id: &str, workspace_id: &str) -> Value {
    retrieve_body_with(
        args,
        tenant_id,
        workspace_id,
        text(args, "actor_user_id").or_else(|| config.actor_user_id.clone()),
        &text(args, "actor_role")
            .or_else(|| non_blank(&config.actor_role))
            .unwrap_or_else(|| "user".to_string()),
    )
}

/// The `POST /v1/memory/retrieve` body for explicit, already-authorized scope
/// and actor values (never reads scope or role from `args`).
pub fn retrieve_body_with(
    args: &Value,
    tenant_id: &str,
    workspace_id: &str,
    actor: Option<String>,
    role: &str,
) -> Value {
    let query = text(args, "query").unwrap_or_default();
    let mut preferences = json!({
        "name": "preferences", "kind": "read", "tier": "preferences", "limit": 50
    });
    if let Some(user_id) = text(args, "user_id").or_else(|| actor.clone()) {
        preferences["user_id"] = json!(user_id);
    }
    let mut queries = vec![preferences];
    if let Some(conversation_id) = text(args, "conversation_id") {
        queries.push(json!({
            "name": "stm", "kind": "read", "tier": "stm",
            "conversation_id": conversation_id, "limit": 2
        }));
    }
    queries.push(json!({
        "name": "semantic", "kind": "search", "query": query, "top_k": 5, "tiers": ["semantic"]
    }));
    queries.push(json!({
        "name": "graph", "kind": "search", "query": query, "top_k": 5, "tiers": ["graph"]
    }));

    let mut body = json!({
        "tenant_id": tenant_id,
        "workspace_id": workspace_id,
        "queries": queries,
        "actor_role": role,
    });
    if let Some(actor) = actor {
        body["actor_user_id"] = json!(actor);
    }
    body
}

fn non_blank(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

/// The `max_chars` of a call: the argument when it is a positive integer, else
/// [`DEFAULT_MAX_CHARS`].
pub fn max_chars(args: &Value) -> usize {
    args.get("max_chars")
        .and_then(Value::as_i64)
        .filter(|value| *value > 0)
        .map_or(DEFAULT_MAX_CHARS, |value| {
            usize::try_from(value).unwrap_or(DEFAULT_MAX_CHARS)
        })
}

/// Render the `data` of a retrieve response as a context block of at most
/// `max_chars` characters.
pub fn render(data: &Value, max_chars: usize) -> String {
    let lanes = data.get("results").and_then(Value::as_array);
    let mut out = String::from("# Memory context\n");
    match lanes {
        Some(lanes) if !lanes.is_empty() => {
            for lane in lanes {
                render_lane(lane, &mut out);
            }
        }
        _ => out.push_str("(nothing to show)"),
    }
    clamp(out, max_chars)
}

/// Render the payload an AMF context gateway answered with.
///
/// Precedence: `data.content` (string) first, then `data.messages[0].content`,
/// then (for gateways that send one) a top-level `context` string, and otherwise
/// the whole payload as pretty JSON. The result is clamped to `max_chars`
/// characters.
pub fn render_gateway(data: &Value, max_chars: usize) -> String {
    let text = gateway_text(data).unwrap_or_else(|| pretty(data));
    clamp(text, max_chars)
}

/// The context text inside an AMF context payload, if any.
fn gateway_text(data: &Value) -> Option<String> {
    if let Value::String(text) = data {
        return Some(text.clone());
    }
    if let Some(content) = data.get("content").and_then(Value::as_str) {
        return Some(content.to_string());
    }
    if let Some(first) = data
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| messages.first())
        .and_then(|message| message.get("content"))
        .and_then(Value::as_str)
    {
        return Some(first.to_string());
    }
    data.get("context")
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Cut `text` to at most `max_chars` characters, marking the cut when there is
/// room for the mark.
pub fn clamp(text: String, max_chars: usize) -> String {
    if char_len(&text) <= max_chars {
        return text;
    }
    let mark = char_len(TRUNCATION_MARK);
    if max_chars > mark {
        let head = truncate_chars(&text, max_chars - mark);
        format!("{head}{TRUNCATION_MARK}")
    } else {
        truncate_chars(&text, max_chars).to_string()
    }
}

fn render_lane(lane: &Value, out: &mut String) {
    let name = lane.get("name").and_then(Value::as_str).unwrap_or("lane");
    // Exactly one blank line separates lanes.
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&format!("\n## {name}\n"));
    if lane.get("ok").and_then(Value::as_bool) != Some(true) {
        let error = lane.get("error");
        let message = error
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        let code = error
            .and_then(|error| error.get("code"))
            .map_or_else(|| "?".to_string(), plain);
        out.push_str(&format!("(unavailable: {message} [{code}])\n"));
        return;
    }
    let data = lane.get("data").unwrap_or(&Value::Null);
    match lane.get("kind").and_then(Value::as_str) {
        Some("search") => render_hits(data.get("hits"), out),
        _ => render_value(data, out),
    }
    // Every lane block ends with exactly one newline.
    while out.ends_with("\n\n") {
        out.pop();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
}

fn render_hits(hits: Option<&Value>, out: &mut String) {
    let hits = hits
        .and_then(Value::as_array)
        .filter(|hits| !hits.is_empty());
    let Some(hits) = hits else {
        out.push_str(NO_HITS);
        out.push('\n');
        return;
    };
    for hit in hits {
        let snippet = hit.get("snippet").and_then(Value::as_str).unwrap_or("");
        let path = hit.get("path").and_then(Value::as_str).unwrap_or("");
        let line = hit
            .get("line")
            .map_or_else(|| "?".to_string(), Value::to_string);
        out.push_str(&format!("- {snippet} ({path}:{line})\n"));
    }
}

fn render_value(data: &Value, out: &mut String) {
    match data {
        Value::Null => out.push_str(EMPTY),
        Value::Array(items) if items.is_empty() => out.push_str(EMPTY),
        Value::Object(map) if map.is_empty() => out.push_str(EMPTY),
        Value::Array(items) => {
            for item in items {
                out.push_str(&format!("- {}\n", compact(item)));
            }
        }
        Value::Object(map) => {
            for (key, value) in map {
                out.push_str(&format!("- {key}: {}\n", compact(value)));
            }
        }
        Value::String(text) => out.push_str(text),
        other => out.push_str(&other.to_string()),
    }
    out.push('\n');
}

/// A value as text: a string as it is, anything else as compact JSON.
fn compact(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
}

/// A scalar as text: a string as it is, anything else as JSON.
fn plain(value: &Value) -> String {
    compact(value)
}

/// A non-blank string argument.
fn text(args: &Value, name: &str) -> Option<String> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            actor_user_id: Some("alice".to_string()),
            ..Config::default()
        }
    }

    #[test]
    fn the_standard_lanes_are_sent_in_order() {
        let body = retrieve_body(
            &config(),
            &json!({ "query": "rust", "conversation_id": "c1" }),
            "t1",
            "w1",
        );
        assert_eq!(body["tenant_id"], json!("t1"));
        assert_eq!(body["workspace_id"], json!("w1"));
        assert_eq!(body["actor_user_id"], json!("alice"));
        assert_eq!(body["actor_role"], json!("user"));
        assert_eq!(
            body["queries"],
            json!([
                { "name": "preferences", "kind": "read", "tier": "preferences", "limit": 50, "user_id": "alice" },
                { "name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1", "limit": 2 },
                { "name": "semantic", "kind": "search", "query": "rust", "top_k": 5, "tiers": ["semantic"] },
                { "name": "graph", "kind": "search", "query": "rust", "top_k": 5, "tiers": ["graph"] }
            ])
        );
    }

    #[test]
    fn the_stm_lane_needs_a_conversation_and_the_user_falls_back_to_the_actor() {
        let body = retrieve_body(&config(), &json!({ "query": "rust" }), "t", "w");
        let names: Vec<&str> = body["queries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|lane| lane["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["preferences", "semantic", "graph"]);

        let explicit = retrieve_body(
            &config(),
            &json!({ "query": "rust", "user_id": "bob" }),
            "t",
            "w",
        );
        assert_eq!(explicit["queries"][0]["user_id"], json!("bob"));

        let anonymous = retrieve_body(&Config::default(), &json!({ "query": "q" }), "t", "w");
        assert!(anonymous["queries"][0].get("user_id").is_none());
        assert!(anonymous.get("actor_user_id").is_none());
        assert_eq!(anonymous["actor_role"], json!("user"));

        // Explicit scope helper uses the passed actor & role; actor_role arg is never read.
        let overridden = retrieve_body_with(
            &json!({ "query": "rust", "actor_role": "admin" }),
            "t",
            "w",
            Some("bob".to_string()),
            "user",
        );
        assert_eq!(overridden["actor_user_id"], json!("bob"));
        assert_eq!(overridden["actor_role"], json!("user"));
    }

    #[test]
    fn max_chars_defaults_and_rejects_nonsense() {
        assert_eq!(max_chars(&json!({})), DEFAULT_MAX_CHARS);
        assert_eq!(max_chars(&json!({ "max_chars": 10 })), 10);
        assert_eq!(max_chars(&json!({ "max_chars": 0 })), DEFAULT_MAX_CHARS);
        assert_eq!(max_chars(&json!({ "max_chars": -5 })), DEFAULT_MAX_CHARS);
    }

    #[test]
    fn lanes_are_rendered_as_text() {
        let data = json!({ "results": [
            { "name": "preferences", "kind": "read", "ok": true, "data": { "lang": "zh" } },
            { "name": "stm", "kind": "read", "ok": true, "data": [{ "content": "hi" }] },
            { "name": "semantic", "kind": "search", "ok": true,
              "data": { "hits": [{ "snippet": "a fact", "path": "memory/x.md", "line": 3 }] } },
            { "name": "graph", "kind": "search", "ok": true, "data": { "hits": [] } },
            { "name": "wm", "kind": "read", "ok": false,
              "error": { "message": "wm read requires task_id", "code": "422" } }
        ]});
        let text = render(&data, DEFAULT_MAX_CHARS);
        assert_eq!(
            text,
            "# Memory context\n\
             \n## preferences\n- lang: zh\n\
             \n## stm\n- {\"content\":\"hi\"}\n\
             \n## semantic\n- a fact (memory/x.md:3)\n\
             \n## graph\n(no hits)\n\
             \n## wm\n(unavailable: wm read requires task_id [422])\n"
        );
    }

    #[test]
    fn empty_lanes_and_empty_batches() {
        let data = json!({ "results": [
            { "name": "preferences", "kind": "read", "ok": true, "data": {} },
            { "name": "stm", "kind": "read", "ok": true, "data": [] },
            { "name": "wm", "kind": "read", "ok": true, "data": null },
            { "name": "semantic", "kind": "read", "ok": true, "data": "plain" }
        ]});
        let text = render(&data, DEFAULT_MAX_CHARS);
        assert!(text.contains("## preferences\n(empty)\n"));
        assert!(text.contains("## stm\n(empty)\n"));
        assert!(text.contains("## wm\n(empty)\n"));
        assert!(text.contains("## semantic\nplain\n"));
        assert_eq!(
            render(&json!({ "results": [] }), 100),
            "# Memory context\n(nothing to show)"
        );
        assert_eq!(
            render(&json!({}), 100),
            "# Memory context\n(nothing to show)"
        );
        assert!(render(&json!({ "results": [{ "name": "x" }] }), 100)
            .contains("(unavailable: unknown error [?])"));
    }

    #[test]
    fn clamping_never_exceeds_the_budget() {
        assert_eq!(clamp("short".to_string(), 10), "short");
        assert_eq!(clamp("记忆很长".to_string(), 2), "记忆");
        let long = "x".repeat(100);
        let cut = clamp(long.clone(), 40);
        assert_eq!(char_len(&cut), 40);
        assert!(cut.ends_with(TRUNCATION_MARK));
        assert_eq!(clamp(long.clone(), 1), "x");
        assert_eq!(char_len(&clamp(long, 15)), 15);
        let over_budget = "x".repeat(DEFAULT_MAX_CHARS + 100);
        assert_eq!(
            char_len(&clamp(over_budget, DEFAULT_MAX_CHARS)),
            DEFAULT_MAX_CHARS
        );
    }

    #[test]
    fn gateway_answers_prefer_content_then_first_message_then_json() {
        // The real AMF shape.
        let amf = json!({
            "messages": [{ "role": "system", "content": "from messages" }],
            "content": "from content",
            "backend_calls": 4,
            "prefix_stable": true,
            "prompt_chars": 12,
            "degraded": false
        });
        assert_eq!(render_gateway(&amf, 100), "from content");

        // Without `content`, `messages[0].content` wins.
        let messages_only = json!({
            "messages": [{ "role": "system", "content": "from messages" }, { "role": "system", "content": "second" }]
        });
        assert_eq!(render_gateway(&messages_only, 100), "from messages");

        // Without both, the whole payload as pretty JSON.
        assert_eq!(
            render_gateway(&json!({ "content": 42, "messages": [] }), 100),
            "{\n  \"content\": 42,\n  \"messages\": []\n}"
        );
        assert_eq!(render_gateway(&json!({ "a": 1 }), 100), "{\n  \"a\": 1\n}");
        assert_eq!(render_gateway(&json!([1, 2]), 100), "[\n  1,\n  2\n]");

        // A plain string body is used as is; an empty `content` is respected.
        assert_eq!(render_gateway(&json!("plain"), 100), "plain");
        assert_eq!(
            render_gateway(
                &json!({ "content": "", "messages": [{ "content": "m" }] }),
                100
            ),
            ""
        );
    }

    #[test]
    fn gateway_answers_are_clamped_in_characters() {
        let amf = json!({ "content": "记忆很长".repeat(50), "messages": [] });
        let text = render_gateway(&amf, 25);
        assert_eq!(text.chars().count(), 25);
        assert!(text.ends_with(TRUNCATION_MARK));
        assert_eq!(render_gateway(&json!({ "content": "记忆很长" }), 2), "记忆");
        assert_eq!(char_len(&render_gateway(&amf, 2)), 2);
    }
}
