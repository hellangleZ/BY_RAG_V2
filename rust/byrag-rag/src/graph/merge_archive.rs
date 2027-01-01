//! Merge projection planning and undo archive helpers for `graph_store` / `merge`.

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

use crate::graph::evidence::{plan_merged_projection, StoreErrorKind};
use super::graph_store::{created_at_iso, canonical_json, MERGE_AUDIT_LIMIT, UNDO_HISTORY_LIMIT};
const UNDO_KEEP_PREVIOUS: usize = UNDO_HISTORY_LIMIT - 1;

/// Compute merge projection without touching Neo4j.
#[allow(clippy::too_many_arguments)]
pub fn compute_merge_projection(
    keep: &str,
    drop: &str,
    final_name: &str,
    keep_props: &Value,
    drop_props: &Value,
    edges: &[(String, String, String, Value)],
    combine_description: bool,
) -> Result<MergeComputed, (StoreErrorKind, String)> {
    let (attrs, merged_edges, moved, collapsed, sources) = plan_merged_projection(
        keep,
        drop,
        final_name,
        keep_props,
        drop_props,
        edges,
        combine_description,
    )?;
    let mut conflicts = Map::new();
    if let Some(attrs_json) = attrs.get("attributes_json").and_then(Value::as_str) {
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(attrs_json) {
            for (k, v) in map {
                if let Value::Array(items) = v {
                    conflicts.insert(
                        k,
                        Value::Array(
                            items
                                .into_iter()
                                .map(|item| {
                                    json!(item
                                        .as_str()
                                        .map(str::to_string)
                                        .unwrap_or_else(|| item.to_string()))
                                })
                                .collect(),
                        ),
                    );
                }
            }
        }
    }
    Ok(MergeComputed {
        final_props: attrs,
        merged_edges,
        moved,
        collapsed,
        sources,
        conflicts,
    })
}


/// Archive node/edge snapshot for undo (`graph_store.py` `_archive`).
pub fn build_archive(
    undo_id: &str,
    final_name: &str,
    nodes: &BTreeMap<String, Value>,
    edges: &[(String, String, String, Value)],
) -> Value {
    let mut archived_nodes = Map::new();
    for (name, p) in nodes {
        let mut cp = p.clone();
        if let Some(obj) = cp.as_object_mut() {
            obj.remove("created_at");
            if let Some(iso) = created_at_iso(p) {
                obj.insert("created_at_iso".to_string(), json!(iso));
            }
        }
        archived_nodes.insert(name.clone(), cp);
    }
    let archived_edges: Vec<Value> = edges
        .iter()
        .map(|(a, b, k, p)| {
            let mut cp = p.clone();
            if let Some(obj) = cp.as_object_mut() {
                obj.remove("created_at");
            }
            json!([a, b, k, cp])
        })
        .collect();
    json!({
        "id": undo_id,
        "final": final_name,
        "nodes": archived_nodes,
        "edges": archived_edges,
    })
}


/// Keep the last `UNDO_HISTORY_LIMIT - 1` entries and push a new archive string.
pub fn push_history(history: &[String], archive: &Value) -> Vec<String> {
    let keep = UNDO_KEEP_PREVIOUS.min(history.len());
    let mut out: Vec<String> = history[history.len() - keep..].to_vec();
    out.push(canonical_json(archive));
    out
}


/// Append entries to existing audit list (bounded to 200).
pub fn extend_audit(existing: &[String], new_entries: &[Value]) -> Vec<String> {
    let mut out = existing.to_vec();
    for entry in new_entries {
        out.push(canonical_json(entry));
    }
    let start = out.len().saturating_sub(MERGE_AUDIT_LIMIT);
    out[start..].to_vec()
}

/// Result of computing a merge projection.
pub struct MergeComputed {
    /// Projected survivor properties.
    pub final_props: Value,
    /// Re-projected outgoing/incoming edges with survivor endpoints substituted.
    pub merged_edges: Vec<(String, String, String, Value)>,
    /// Number of edges touching `drop` that moved.
    pub moved: usize,
    /// Number of edges collapsed into self-loops.
    pub collapsed: usize,
    /// Combined sources list.
    pub sources: Vec<String>,
    /// Attribute conflicts map `attr -> [v1, v2]`.
    pub conflicts: Map<String, Value>,
}





