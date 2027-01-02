//! Argument validation driven by the tool table.
//!
//! [`validate`] walks [`crate::schema::ToolSpec::params`] and nothing else, so a
//! `tools/call` is rejected with the same rules `tools/list` advertises. Every
//! violation is a JSON-RPC `-32602` message naming the argument. A `null` on an
//! optional argument counts as "not given".

use serde_json::{Map, Value};

use crate::schema::{Constraint, Kind, ToolSpec};

/// Check `args` against `tool`.
///
/// `args` must be a JSON object (or `null`, which counts as `{}`). The result is
/// the message of the first violation.
pub fn validate(tool: &ToolSpec, args: &Value) -> Result<(), String> {
    let empty = Map::new();
    let args = match args {
        Value::Null => &empty,
        Value::Object(map) => map,
        other => {
            return Err(format!(
                "arguments must be an object, got {}",
                type_name(other)
            ))
        }
    };

    for (name, _) in args {
        if tool.param(name).is_none() {
            return Err(format!("unknown argument `{name}` for {}", tool.name));
        }
    }
    for name in tool.required {
        if !args.contains_key(*name) {
            return Err(format!("missing required argument `{name}`"));
        }
    }
    for param in tool.params {
        if let Some(value) = args.get(param.name) {
            // A client may spell "not given" as `null` on an optional argument;
            // on a required one it is a type error like any other.
            if value.is_null() && !tool.required.contains(&param.name) {
                continue;
            }
            check(param.name, param.kind, param.min, param.max, value)?;
        }
    }
    match tool.constraint {
        Some(Constraint::RagBuildSource) => {
            let single = args.contains_key("name") && args.contains_key("text");
            if !args.contains_key("documents") && !single {
                return Err("rag_build needs `documents`, or both `name` and `text`".to_string());
            }
        }
        Some(Constraint::GraphSearchTarget)
            if !args.contains_key("query") && !args.contains_key("name") =>
        {
            return Err("graph_search needs `query` or `name`".to_string());
        }
        Some(Constraint::ContextPackNonEmptyQuery) => {
            crate::context_pack::ContextPackInput::validate_args(&Value::Object(args.clone()))?;
        }
        Some(Constraint::MemoryWriteBody) => {
            let has_data = args.get("data").is_some_and(|v| !v.is_null());
            let has_content = args
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            let meta_key = args
                .get("metadata")
                .and_then(|m| m.get("key"))
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            let has_value = args.get("value").is_some()
                || args.get("metadata").and_then(|m| m.get("value")).is_some();
            if !(has_data || has_content || (meta_key && has_value)) {
                return Err("memory_write needs `content` or `data`".to_string());
            }
        }
        _ => {}
    }
    Ok(())
}

/// Check one value against one parameter row.
fn check(
    name: &str,
    kind: Kind,
    min: Option<i64>,
    max: Option<i64>,
    value: &Value,
) -> Result<(), String> {
    let mismatch = || format!("`{name}` must be {}", kind.expectation());
    match kind {
        Kind::String => {
            if !value.is_string() {
                return Err(mismatch());
            }
        }
        Kind::Integer => check_integer(name, min, max, value, &mismatch)?,
        Kind::Boolean => {
            if !value.is_boolean() {
                return Err(mismatch());
            }
        }
        Kind::StringArray => {
            let items = value.as_array().ok_or_else(mismatch)?;
            if !items.iter().all(Value::is_string) {
                return Err(mismatch());
            }
        }
        Kind::Object => {
            if !value.is_object() {
                return Err(mismatch());
            }
        }
        Kind::Any => {}
        Kind::Documents => check_documents(value, &mismatch)?,
        Kind::ChunkSizes => check_chunk_sizes(value, &mismatch)?,
    }
    Ok(())
}

/// An integer within its bounds.
fn check_integer(
    name: &str,
    min: Option<i64>,
    max: Option<i64>,
    value: &Value,
    mismatch: &impl Fn() -> String,
) -> Result<(), String> {
    let Some(number) = value.as_i64() else {
        return Err(mismatch());
    };
    if min.is_some_and(|min| number < min) || max.is_some_and(|max| number > max) {
        let low = min.map_or_else(|| "-inf".to_string(), |min| min.to_string());
        let high = max.map_or_else(|| "+inf".to_string(), |max| max.to_string());
        return Err(format!(
            "`{name}` must be between {low} and {high}, got {number}"
        ));
    }
    Ok(())
}

/// A non-empty array of `{name, text}` objects and nothing else.
fn check_documents(value: &Value, mismatch: &impl Fn() -> String) -> Result<(), String> {
    let items = value
        .as_array()
        .filter(|items| !items.is_empty())
        .ok_or_else(mismatch)?;
    for (index, item) in items.iter().enumerate() {
        let object = item.as_object().ok_or_else(mismatch)?;
        for key in object.keys() {
            if key != "name" && key != "text" {
                return Err(format!(
                    "`documents[{index}]` has unknown field `{key}` (only `name` and `text`)"
                ));
            }
        }
        if !object.get("name").is_some_and(Value::is_string)
            || !object.get("text").is_some_and(Value::is_string)
        {
            return Err(format!(
                "`documents[{index}]` needs string `name` and string `text`"
            ));
        }
    }
    Ok(())
}

/// A comma-separated string, or an array of positive integers.
fn check_chunk_sizes(value: &Value, mismatch: &impl Fn() -> String) -> Result<(), String> {
    match value {
        Value::String(_) => Ok(()),
        Value::Array(items) => {
            if items
                .iter()
                .all(|item| item.as_i64().is_some_and(|size| size > 0))
            {
                Ok(())
            } else {
                Err(mismatch())
            }
        }
        _ => Err(mismatch()),
    }
}

/// The JSON type name of `value`, for messages.
fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::find;
    use serde_json::json;

    fn check_tool(name: &str, args: Value) -> Result<(), String> {
        validate(find(name).expect("tool"), &args)
    }

    #[test]
    fn missing_required_arguments_are_rejected() {
        assert_eq!(
            check_tool("memory_search", json!({})).unwrap_err(),
            "missing required argument `query`"
        );
        assert_eq!(
            check_tool("memory_write", json!({ "tier": "semantic" })).unwrap_err(),
            "memory_write needs `content` or `data`"
        );
        assert_eq!(
            check_tool("graph_path", json!({ "from": "a" })).unwrap_err(),
            "missing required argument `to`"
        );
        assert!(check_tool("memory_stats", json!({})).is_ok());
        assert!(check_tool("memory_status", Value::Null).is_ok());
    }

    #[test]
    fn arguments_must_be_an_object() {
        let error = check_tool("memory_search", json!("query")).unwrap_err();
        assert_eq!(error, "arguments must be an object, got a string");
        assert_eq!(
            check_tool("memory_search", json!([1])).unwrap_err(),
            "arguments must be an object, got an array"
        );
    }

    #[test]
    fn unknown_arguments_are_rejected() {
        assert_eq!(
            check_tool("memory_status", json!({ "nope": 1 })).unwrap_err(),
            "unknown argument `nope` for memory_status"
        );
    }

    #[test]
    fn types_are_checked_against_the_table() {
        assert_eq!(
            check_tool("memory_search", json!({ "query": 5 })).unwrap_err(),
            "`query` must be a string"
        );
        assert_eq!(
            check_tool("memory_search", json!({ "query": "q", "top_k": "5" })).unwrap_err(),
            "`top_k` must be an integer"
        );
        assert_eq!(
            check_tool("memory_search", json!({ "query": "q", "top_k": 1.5 })).unwrap_err(),
            "`top_k` must be an integer"
        );
        assert_eq!(
            check_tool(
                "memory_search",
                json!({ "query": "q", "tiers": ["semantic", 1] })
            )
            .unwrap_err(),
            "`tiers` must be an array of strings"
        );
        assert_eq!(
            check_tool("rag_query", json!({ "question": "q", "use_bm25": "yes" })).unwrap_err(),
            "`use_bm25` must be a boolean"
        );
        assert_eq!(
            check_tool(
                "memory_write",
                json!({ "tier": "stm", "content": "c", "metadata": [] })
            )
            .unwrap_err(),
            "`metadata` must be an object"
        );
        assert!(check_tool(
            "memory_write",
            json!({ "tier": "stm", "content": "c", "value": null })
        )
        .is_ok());
    }

    #[test]
    fn integer_bounds_are_enforced() {
        assert_eq!(
            check_tool("rag_query", json!({ "question": "q", "top_k": 0 })).unwrap_err(),
            "`top_k` must be between 1 and 20, got 0"
        );
        assert_eq!(
            check_tool("rag_query", json!({ "question": "q", "top_k": 21 })).unwrap_err(),
            "`top_k` must be between 1 and 20, got 21"
        );
        assert!(check_tool("rag_query", json!({ "question": "q", "top_k": 20 })).is_ok());
        assert_eq!(
            check_tool("memory_context", json!({ "query": "q", "max_chars": 0 })).unwrap_err(),
            "`max_chars` must be between 1 and +inf, got 0"
        );
        assert!(check_tool("memory_search", json!({ "query": "q", "top_k": -3 })).is_ok());
    }

    #[test]
    fn documents_are_checked_item_by_item() {
        assert_eq!(
            check_tool("rag_build", json!({ "documents": [] })).unwrap_err(),
            "`documents` must be a non-empty array of objects with string `name` and `text`"
        );
        assert_eq!(
            check_tool("rag_build", json!({ "documents": [{ "name": "a" }] })).unwrap_err(),
            "`documents[0]` needs string `name` and string `text`"
        );
        assert_eq!(
            check_tool(
                "rag_build",
                json!({ "documents": [{ "name": "a", "text": "t", "x": 1 }] })
            )
            .unwrap_err(),
            "`documents[0]` has unknown field `x` (only `name` and `text`)"
        );
        assert!(check_tool(
            "rag_build",
            json!({ "documents": [{ "name": "a", "text": "t" }] })
        )
        .is_ok());
    }

    #[test]
    fn chunk_sizes_accept_a_string_or_positive_integers() {
        assert!(check_tool(
            "rag_build",
            json!({ "name": "a", "text": "t", "chunk_sizes": "500,1000" })
        )
        .is_ok());
        assert!(check_tool(
            "rag_build",
            json!({ "name": "a", "text": "t", "chunk_sizes": [500, 1000] })
        )
        .is_ok());
        assert_eq!(
            check_tool(
                "rag_build",
                json!({ "name": "a", "text": "t", "chunk_sizes": [0] })
            )
            .unwrap_err(),
            "`chunk_sizes` must be a comma-separated string or an array of positive integers"
        );
        assert_eq!(
            check_tool(
                "rag_build",
                json!({ "name": "a", "text": "t", "chunk_sizes": 500 })
            )
            .unwrap_err(),
            "`chunk_sizes` must be a comma-separated string or an array of positive integers"
        );
    }

    #[test]
    fn cross_argument_rules() {
        assert_eq!(
            check_tool("rag_build", json!({})).unwrap_err(),
            "rag_build needs `documents`, or both `name` and `text`"
        );
        assert_eq!(
            check_tool("rag_build", json!({ "name": "a" })).unwrap_err(),
            "rag_build needs `documents`, or both `name` and `text`"
        );
        assert!(check_tool("rag_build", json!({ "name": "a", "text": "t" })).is_ok());
        assert_eq!(
            check_tool("graph_search", json!({})).unwrap_err(),
            "graph_search needs `query` or `name`"
        );
        assert!(check_tool("graph_search", json!({ "query": "k" })).is_ok());
        assert!(check_tool("graph_search", json!({ "name": "n" })).is_ok());
    }

    #[test]
    fn null_means_absent_on_optional_arguments_and_is_an_error_on_required_ones() {
        assert!(check_tool("memory_search", json!({ "query": "q", "top_k": null })).is_ok());
        assert!(check_tool("memory_search", json!({ "query": "q", "tiers": null })).is_ok());
        assert_eq!(
            check_tool("memory_search", json!({ "query": null })).unwrap_err(),
            "`query` must be a string"
        );
    }

    #[test]
    fn every_tool_accepts_its_own_minimal_call() {
        for tool in crate::schema::TOOLS {
            let mut args = Map::new();
            for name in tool.required {
                let param = tool.param(name).expect("declared");
                args.insert(
                    name.to_string(),
                    match param.kind {
                        Kind::String => json!("x"),
                        Kind::Integer => json!(1),
                        Kind::Boolean => json!(false),
                        Kind::StringArray => json!([]),
                        Kind::Object => json!({}),
                        Kind::Any => Value::Null,
                        Kind::Documents => json!([{ "name": "a", "text": "t" }]),
                        Kind::ChunkSizes => json!("1000"),
                    },
                );
            }
            if tool.constraint == Some(Constraint::RagBuildSource) && args.is_empty() {
                args.insert("name".to_string(), json!("a"));
                args.insert("text".to_string(), json!("t"));
            }
            if tool.constraint == Some(Constraint::GraphSearchTarget) && args.is_empty() {
                args.insert("query".to_string(), json!("k"));
            }
            if tool.constraint == Some(Constraint::MemoryWriteBody) {
                args.insert("content".to_string(), json!("body"));
            }
            if tool.constraint == Some(Constraint::ContextPackNonEmptyQuery) {
                args.insert("query".to_string(), json!("context query"));
            }
            assert!(
                validate(tool, &Value::Object(args)).is_ok(),
                "{} rejects its own minimal call",
                tool.name
            );
        }
    }
}
