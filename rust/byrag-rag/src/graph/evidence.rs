// Source-level evidence projections (`graph_store.py` pure functions).
//
use std::collections::HashMap;

use serde_json::{json, Map, Value};


/// Maximum number of merge snapshots retained on `(:ByragGraph {tenant_id}).undo`.
pub const UNDO_HISTORY_LIMIT: usize = 20;
/// Maximum merge audit entries retained on `g.merge_audit` (Python `[-200..]`).
pub const MERGE_AUDIT_LIMIT: usize = 200;

/// Marker embedded in Cypher to abort & roll back the transaction on evidence conflicts.
pub const GUARD_EVIDENCE_CONFLICT: &str = "__graph_evidence_conflict__";
/// Marker embedded in Cypher to abort & roll back on revision mismatch.
#[allow(dead_code)]
pub const GUARD_REVISION_CONFLICT: &str = "__graph_revision_conflict__";
/// Marker for automatic-merge guard violations (direct edge, hub degree, type mismatch).
pub const GUARD_AUTOMATIC_BLOCKED: &str = "__graph_auto_merge_blocked__";
/// Marker for "entity not found" inside a write transaction.
pub const GUARD_ENTITY_NOT_FOUND: &str = "__merge_guard_deleted__";
/// Marker for rename collision inside a write transaction.
pub const GUARD_RENAME_CONFLICT: &str = "__merge_rename_guard_failed__";

/// Internal error kind so HTTP handlers can map conflicts to 409/422/404.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreErrorKind {
    /// `EvidenceConflict` -> HTTP 409.
    EvidenceConflict,
    /// `AutomaticMergeBlocked` (subclass of EvidenceConflict) -> HTTP 409.
    AutomaticMergeBlocked,
    /// `ValueError` -> HTTP 422.
    InvalidArgument,
}

impl StoreErrorKind {
    /// Convert to a 409-capable `GraphHttpError`.
    pub fn into_graph_error(self, message: impl Into<String>) -> crate::graph::graph_store::GraphHttpError {
        let text = message.into();
        match self {
            Self::EvidenceConflict | Self::AutomaticMergeBlocked => {
                crate::graph::graph_store::GraphHttpError::conflict(text)
            }
            Self::InvalidArgument => {
                crate::graph::graph_store::GraphHttpError::Api(crate::error::ApiError::unprocessable(text))
            }
        }
    }
}


/// Result of a Python-style `(result, kind)` store operation.
pub type ProjectedMerge = (Value, Vec<(String, String, String, Value)>, usize, usize, Vec<String>);
/// Result type carrying a `StoreErrorKind` and client-safe domain message.
pub type StoreResult<T> = std::result::Result<T, (StoreErrorKind, String)>;

fn evidence_conflict<T>(message: impl Into<String>) -> StoreResult<T> {
    Err((StoreErrorKind::EvidenceConflict, message.into()))
}

/// Deterministic JSON string with sorted keys and compact separators (Python `_json`).
pub fn canonical_json(value: &Value) -> String {
    fn write_sorted(value: &Value, out: &mut String) {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (i, key) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(key).unwrap_or_default());
                    out.push(':');
                    write_sorted(&map[*key], out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_sorted(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&serde_json::to_string(other).unwrap_or_default()),
        }
    }
    let mut out = String::new();
    write_sorted(value, &mut out);
    out
}

/// Deduplicate non-empty strings preserving first-seen order (Python `_unique`).
pub fn unique_strings(values: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for value in values {
        if !value.is_empty() && !out.contains(&value) {
            out.push(value);
        }
    }
    out
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

fn str_field(props: &Value, key: &str) -> String {
    props
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Python `_sources(props)` = `unique([props.source, *(props.sources or [])])`.
pub fn sources_of(props: &Value) -> Vec<String> {
    let mut raw = Vec::new();
    if let Some(s) = props.get("source").and_then(Value::as_str) {
        raw.push(s.to_string());
    }
    if let Some(list) = props.get("sources").and_then(Value::as_array) {
        for item in list {
            if let Some(s) = item.as_str() {
                raw.push(s.to_string());
            }
        }
    }
    unique_strings(raw)
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect()
}

pub(crate) fn parse_object(raw: Option<&Value>) -> Map<String, Value> {
    match raw {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(text)) if !text.trim().is_empty() => {
            serde_json::from_str::<Value>(text)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default()
        }
        _ => Map::new(),
    }
}

fn py_json_val(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn py_value_eq(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => false,
    }
}

/// Parse `evidence_json` or synthesize legacy evidence rows from display properties.
pub fn evidence_rows(props: &Value, edge: bool) -> StoreResult<Vec<Value>> {
    if props.is_null() || props.as_object().is_some_and(Map::is_empty) {
        return Ok(Vec::new());
    }
    if let Some(raw) = props.get("evidence_json") {
        if !raw.is_null() {
            let parsed: Option<Value> = match raw {
                Value::String(s) => serde_json::from_str(s).ok(),
                other => Some(other.clone()),
            };
            if let Some(Value::Array(rows)) = &parsed {
                if !rows.is_empty()
                    && rows.iter().all(|r| {
                        r.is_object() && truthy(r.get("source"))
                    })
                {
                    return Ok(rows.clone());
                }
            }
            return evidence_conflict("Invalid evidence. Restore the source data before editing.");
        }
    }

    let sources = {
        let s = sources_of(props);
        if s.is_empty() {
            vec!["unknown".to_string()]
        } else {
            s
        }
    };
    let mut rows = Vec::with_capacity(sources.len());
    for source in sources {
        let mut row = json!({
            "source": source,
            "chunk": -1,
            "description": props.get("description").cloned().unwrap_or_else(|| json!("")),
            "ontology": props.get("ontology").cloned().unwrap_or_else(|| json!("")),
            "legacy": true,
        });
        if edge {
            row["confidence"] = props
                .get("confidence")
                .cloned()
                .filter(|v| v.is_number())
                .unwrap_or_else(|| json!(0.85));
        } else {
            row["name"] = props.get("name").cloned().unwrap_or_else(|| json!(""));
            row["type"] = props
                .get("type")
                .cloned()
                .filter(|v| truthy(Some(v)))
                .unwrap_or_else(|| json!("Concept"));
            row["aliases"] = Value::Array(
                string_list(props.get("aliases"))
                    .into_iter()
                    .map(Value::String)
                    .collect(),
            );
            row["attributes"] = Value::Object(parse_object(props.get("attributes_json")));
        }
        rows.push(row);
    }
    Ok(rows)
}

fn row_key(row: &Value) -> (String, i64, String, String) {
    let source = row
        .get("source")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let chunk = row.get("chunk").and_then(Value::as_i64).unwrap_or(-1);
    let name = row
        .get("name")
        .map(py_json_val)
        .unwrap_or_default();
    let origin = row
        .get("origin")
        .map(py_json_val)
        .unwrap_or_default();
    (source, chunk, name, origin)
}

/// Python `_combine(rows, additions)` with key `(source, chunk, name, origin)`.
pub fn combine_evidence(rows: &[Value], additions: &[Value]) -> Vec<Value> {
    let mut order: Vec<(String, i64, String, String)> = Vec::new();
    let mut table: HashMap<(String, i64, String, String), Value> = HashMap::new();
    for row in rows {
        let key = row_key(row);
        if !table.contains_key(&key) {
            order.push(key.clone());
        }
        table.insert(key, row.clone());
    }
    for row in additions {
        let key = row_key(row);
        if !truthy(row.get("legacy")) {
            let row_source = row.get("source").cloned().unwrap_or(Value::Null);
            let row_name = row.get("name").cloned().unwrap_or(Value::Null);
            let row_origin = row.get("origin").cloned().unwrap_or(Value::Null);
            let drop_keys: Vec<(String, i64, String, String)> = order
                .iter()
                .filter(|k| {
                    let v = &table[*k];
                    truthy(v.get("legacy"))
                        && v.get("source").unwrap_or(&Value::Null) == &row_source
                        && v.get("name").unwrap_or(&Value::Null) == &row_name
                        && match v.get("origin") {
                            None | Some(Value::Null) => true,
                            other => other == Some(&row_origin),
                        }
                })
                .cloned()
                .collect();
            for dk in drop_keys {
                table.remove(&dk);
                order.retain(|k| k != &dk);
            }
        }
        if !table.contains_key(&key) {
            order.push(key.clone());
        }
        table.insert(key, row.clone());
    }
    order
        .into_iter()
        .filter_map(|k| table.get(&k).cloned())
        .collect()
}

/// Python `_projection(rows, name=...)`: derive display properties from evidence rows.
pub fn project(rows: &[Value], name: Option<&str>) -> Value {
    let sources = unique_strings(
        rows.iter()
            .filter_map(|r| r.get("source").and_then(Value::as_str))
            .map(str::to_string),
    );
    let primary = sources.first().cloned().unwrap_or_default();
    let ontology = rows
        .iter()
        .map(|r| str_field(r, "ontology"))
        .find(|s| !s.is_empty())
        .unwrap_or_default();
    let descriptions = unique_strings(rows.iter().filter(|r| !truthy(r.get("hide_description"))).map(
        |r| str_field(r, "description"),
    ));
    let mut out = json!({
        "sources": sources,
        "source": primary,
        "evidence_json": canonical_json(&Value::Array(rows.to_vec())),
        "ontology": ontology,
        "description": descriptions.join("。"),
    });
    if name.is_none() {
        let max_conf = rows
            .iter()
            .filter_map(|r| r.get("confidence").and_then(Value::as_f64))
            .fold(f64::MIN, f64::max);
        let max_conf = if max_conf == f64::MIN { 0.85 } else { max_conf };
        out["confidence"] = json!(max_conf);
    } else {
        let final_name = name.unwrap_or_default();
        let etype = rows
            .iter()
            .filter(|r| !truthy(r.get("implicit")))
            .map(|r| str_field(r, "type"))
            .find(|t| !t.is_empty())
            .unwrap_or_else(|| "Concept".to_string());
        let mut alias_candidates = Vec::new();
        for r in rows {
            let mut vals = vec![r.get("name").cloned().unwrap_or(Value::Null)];
            vals.extend(string_list(r.get("aliases")).into_iter().map(Value::String));
            for v in vals {
                if let Value::String(s) = v {
                    if s != final_name {
                        alias_candidates.push(s);
                    }
                }
            }
        }
        out["type"] = json!(etype);
        out["aliases"] = json!(unique_strings(alias_candidates));

        let mut keys: Vec<String> = Vec::new();
        let mut values: HashMap<String, Vec<Value>> = HashMap::new();
        for r in rows {
            if let Some(attrs) = r.get("attributes").and_then(Value::as_object) {
                for (k, v) in attrs {
                    if !values.contains_key(k) {
                        keys.push(k.clone());
                    }
                    let entry = values.entry(k.clone()).or_default();
                    if !entry.iter().any(|existing| py_value_eq(existing, v)) {
                        entry.push(v.clone());
                    }
                }
            }
        }
        let mut attrs_obj = Map::new();
        for k in keys {
            let vs = values.get(&k).cloned().unwrap_or_default();
            let val = if vs.len() == 1 {
                vs[0].clone()
            } else {
                Value::Array(vs)
            };
            attrs_obj.insert(k, val);
        }
        out["attributes_json"] = json!(canonical_json(&Value::Object(attrs_obj)));
    }
    out
}

/// Python `public_evidence(item, source, edge=...)`: scope displayed fields to `source` if given.
pub fn public_evidence(mut item: Value, source: Option<&str>, edge: bool) -> StoreResult<Value> {
    let evidence = item
        .as_object_mut()
        .and_then(|m| m.remove("evidence_json"))
        .unwrap_or(Value::Null);
    if !truthy(Some(&evidence)) {
        return Ok(item);
    }
    let rows = evidence_rows(&json!({ "evidence_json": evidence }), edge)?;
    let mut selected = rows.clone();
    if let Some(src) = source.filter(|s| !s.is_empty()) {
        selected.retain(|r| r.get("source").and_then(Value::as_str) == Some(src));
        if selected.is_empty() {
            return evidence_conflict("The source attribution is inconsistent.");
        }
        let name = str_field(&item, "name");
        let view = project(&selected, if edge { None } else { Some(name.as_str()) });
        if let Some(obj) = item.as_object_mut() {
            obj.insert("sources".to_string(), view["sources"].clone());
            obj.insert("description".to_string(), view["description"].clone());
            if edge {
                obj.insert("confidence".to_string(), view["confidence"].clone());
            } else {
                obj.insert("source".to_string(), json!(src));
                obj.insert("aliases".to_string(), view["aliases"].clone());
                obj.insert("type".to_string(), view["type"].clone());
                obj.insert(
                    "attributes".to_string(),
                    Value::Object(parse_object(Some(&view["attributes_json"]))),
                );
            }
        }
    }
    let summary: Vec<Value> = selected
        .iter()
        .map(|r| {
            json!({
                "source": r.get("source").cloned().unwrap_or(Value::Null),
                "chunk": r.get("chunk").cloned().unwrap_or(Value::Null),
                "version": r.get("version").cloned().unwrap_or(Value::Null),
                "ontology": r.get("ontology").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    if let Some(obj) = item.as_object_mut() {
        obj.insert("evidence".to_string(), Value::Array(summary));
    }
    Ok(item)
}

/// Build an audit entry string and Cypher to append it to `g.merge_audit` (capped at 200).
pub fn merge_audit_statement(
    action: &str,
    actor_id: Option<i64>,
    undo_id: Option<&str>,
    names: &[String],
) -> crate::graph::neo4j::Statement {
    let entry = canonical_json(&json!({
        "at": crate::util::now_rfc3339(),
        "action": action,
        "actor_id": actor_id,
        "id": undo_id,
        "names": names,
    }));
    crate::graph::neo4j::Statement::new(
        "MATCH (g:ByragGraph {tenant_id: $tenant_id})
         SET g.merge_audit = (coalesce(g.merge_audit, []) + [$entry])[-200..]
         RETURN size(g.merge_audit) AS n",
        json!({ "entry": entry }),
    )
}

/// Build edge plan and stats for a merge from pre-merge node & incident edge snapshots.
///
/// Returns `(merged_nodes_props_map, merged_edges_list, moved_count, collapsed_count)`.
pub fn plan_merged_projection(
    keep: &str,
    drop: &str,
    final_name: &str,
    keep_props: &Value,
    drop_props: &Value,
    incident_edges: &[(String, String, String, Value)],
    combine_description: bool,
) -> StoreResult<ProjectedMerge> {
    let mut keep_rows = evidence_rows(keep_props, false)?;
    let mut removed_rows = evidence_rows(drop_props, false)?;
    if !combine_description {
        for row in &mut removed_rows {
            if let Some(obj) = row.as_object_mut() {
                obj.insert("hide_description".to_string(), Value::Bool(true));
            }
        }
    }
    let mut rows = combine_evidence(&keep_rows, &removed_rows);
    let mut attrs = project(&rows, Some(final_name));
    let mut merged_aliases = string_list(attrs.get("aliases"));
    for n in [keep, drop] {
        if n != final_name && !merged_aliases.iter().any(|a| a == n) {
            merged_aliases.push(n.to_string());
        }
    }
    attrs["aliases"] = json!(merged_aliases);
    keep_rows.clear();

    let mut moved = 0usize;
    let mut collapsed = 0usize;
    let mut edge_order: Vec<(String, String, String)> = Vec::new();
    let mut edge_map: HashMap<(String, String, String), Vec<Value>> = HashMap::new();
    for (a, b, kind, props) in incident_edges {
        let source = if a == keep || a == drop { final_name } else { a.as_str() };
        let target = if b == keep || b == drop { final_name } else { b.as_str() };
        if source == target && a != b {
            collapsed += 1;
            continue;
        }
        if a == drop || b == drop {
            moved += 1;
        }
        let key = (source.to_string(), target.to_string(), kind.clone());
        let mut evidence = evidence_rows(props, true)?;
        for row in &mut evidence {
            if let Some(obj) = row.as_object_mut() {
                obj.entry("origin".to_string())
                    .or_insert_with(|| json!(canonical_json(&json!([a, b, kind]))));
            }
        }
        if !edge_map.contains_key(&key) {
            edge_order.push(key.clone());
        }
        let prev = edge_map.get(&key).cloned().unwrap_or_default();
        edge_map.insert(key, combine_evidence(&prev, &evidence));
    }

    let merged_edges: Vec<(String, String, String, Value)> = edge_order
        .into_iter()
        .map(|(a, b, kind)| {
            let rs = edge_map
                .get(&(a.clone(), b.clone(), kind.clone()))
                .cloned()
                .unwrap_or_default();
            let proj = project(&rs, None);
            (a, b, kind, proj)
        })
        .collect();
    let sources = string_list(attrs.get("sources"));
    rows.clear();
    Ok((attrs, merged_edges, moved, collapsed, sources))
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_sorts_keys() {
        let v = json!({"b": 1, "a": {"z": 2, "y": [1, 2]}});
        assert_eq!(canonical_json(&v), r#"{"a":{"y":[1,2],"z":2},"b":1}"#);
    }

    #[test]
    fn evidence_projection_keeps_sources_and_conflicts() {
        let old = json!({
            "name": "Alice", "type": "Person", "description": "author",
            "source": "A", "sources": ["A"], "aliases": ["Al"],
            "attributes_json": "{\"role\":\"author\"}"
        });
        let mut ev_old = evidence_rows(&old, false).unwrap();
        ev_old[0]["name"] = json!("Keep");
        let add = json!({
            "source": "B", "chunk": 0, "ontology": "general:2.0", "name": "Alias",
            "type": "Person", "description": "editor", "attributes": {"role": "editor"},
            "aliases": ["Alias"], "version": "v1"
        });
        let combined = combine_evidence(&ev_old, &[add]);
        let proj = project(&combined, Some("Survivor"));
        assert_eq!(proj["sources"], json!(["A", "B"]));
        assert_eq!(proj["type"], "Person");
        assert!(proj["description"].as_str().unwrap().contains("author"));
        assert!(proj["description"].as_str().unwrap().contains("editor"));
        let attrs: Value = serde_json::from_str(proj["attributes_json"].as_str().unwrap()).unwrap();
        assert_eq!(attrs["role"], json!(["author", "editor"]));
        assert_eq!(
            attrs["Survivor"],
            Value::Null,
            "Survivor was not a prior name"
        );
    }

    #[test]
    fn invalid_evidence_json_is_rejected() {
        let bad = json!({"name": "A", "evidence_json": "not json"});
        assert!(evidence_rows(&bad, false).is_err());
        let non_source = json!({"name": "A", "evidence_json": "[{\"name\":\"x\"}]"});
        assert!(evidence_rows(&non_source, false).is_err());
    }

    #[test]
    fn public_evidence_scopes_to_requested_source() {
        let rows = vec![
            json!({"source": "A", "chunk": 0, "name": "Alice", "type": "Person", "description": "a", "aliases": ["AlA"], "attributes": {"role": "author"}, "confidence": 0.5, "ontology": "o"}),
            json!({"source": "B", "chunk": 1, "name": "Alice", "type": "Person", "description": "b", "aliases": ["AlB"], "attributes": {"role": "editor"}, "confidence": 0.9, "ontology": "o"}),
        ];
        let proj = project(&rows, Some("Alice"));
        let item = json!({
            "name": "Alice", "type": "Person", "description": proj["description"],
            "aliases": proj["aliases"], "source": "A", "sources": proj["sources"],
            "attributes": parse_object(Some(&proj["attributes_json"])),
            "evidence_json": proj["evidence_json"]
        });
        let out = public_evidence(item, Some("A"), false).unwrap();
        assert_eq!(out["aliases"], json!(["AlA"]));
        assert_eq!(out["attributes"]["role"], json!("author"));
        assert_eq!(out["evidence"].as_array().unwrap().len(), 1);
    }
}

