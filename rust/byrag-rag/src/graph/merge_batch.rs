//! Reviewed batch apply (`apply_reviewed`) and LIFO undo (`undo_merge`).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde_json::{json, Value};
use uuid::Uuid;


use crate::graph::graph_store as gs;
use super::merge::{check_automatic_guards, map_merge_write_error, push_history};
use crate::graph::graph_store::{GraphApiResult, GraphHttpError};
use crate::graph::neo4j::Statement;
use crate::state::AppState;
use crate::util::validate_tenant_id;

/// Maximum reviewed actions per `POST /graph/dedup/apply` batch.
pub const MAX_REVIEWED_ACTIONS: usize = 20;

/// One reviewed action (`{"action": "merge"|"dismiss", "keep": ..., "drop": ...}`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReviewedAction {
    /// `"merge"` or `"dismiss"`.
    pub action: String,
    /// Entity to keep.
    pub keep: String,
    /// Entity to drop (or second entity for dismiss).
    pub drop: String,
}

/// Validate reviewed action consistency before opening any write transaction.
pub fn validate_reviewed_actions(actions: &[ReviewedAction]) -> Result<(), String> {
    if actions.is_empty() || actions.len() > MAX_REVIEWED_ACTIONS {
        return Err("请选择本次预览中的 1 到 20 项。".to_string());
    }
    let merges: Vec<(&str, &str)> = actions
        .iter()
        .filter(|a| a.action == "merge")
        .map(|a| (a.keep.as_str(), a.drop.as_str()))
        .collect();
    let dismissals: Vec<(&str, &str)> = actions
        .iter()
        .filter(|a| a.action == "dismiss")
        .map(|a| (a.keep.as_str(), a.drop.as_str()))
        .collect();
    if merges.len() + dismissals.len() != actions.len() {
        return Err("选中项有冲突。请取消重复、连锁或涉及被移除实体的操作。".to_string());
    }
    let removed: HashSet<&str> = merges.iter().map(|(_, d)| *d).collect();
    let keep_set: HashSet<&str> = merges.iter().map(|(k, _)| *k).collect();
    let dismiss_pairs_overlap = dismissals
        .iter()
        .any(|(k, d)| removed.contains(k) || removed.contains(d));
    if removed.len() != merges.len()
        || removed.iter().any(|r| keep_set.contains(r))
        || dismiss_pairs_overlap
        || actions
            .iter()
            .any(|a| a.keep.is_empty() || a.drop.is_empty() || a.keep == a.drop)
    {
        return Err("选中项有冲突。请取消重复、连锁或涉及被移除实体的操作。".to_string());
    }
    Ok(())
}


/// Apply reviewed merge/dismiss actions atomically with revision CAS (`graph_store.apply_reviewed`).
pub async fn apply_reviewed(
    state: &AppState,
    tenant_id: &str,
    actor_id: Option<i64>,
    revision_id: &str,
    actions: &[ReviewedAction],
) -> GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    if revision_id.is_empty() {
        return Err(GraphHttpError::conflict("请选择本次预览中的 1 到 20 项。"));
    }
    validate_reviewed_actions(actions).map_err(GraphHttpError::conflict)?;

    for _attempt in 0..6 {
        let expected_rev = gs::neo4j_revision(&state.neo4j, tenant_id).await?;
        let full_rev = gs::revision(&state.neo4j, tenant_id).await?;
        if expected_rev != revision_id && full_rev != revision_id {
            return Err(GraphHttpError::conflict(
                "图谱已变化，本次未写入。请重新预览并审核。",
            ));
        }

        // Simulate the batch on in-memory snapshots (in exact order: dismissals first, then merges).
        let mut sim_nodes: BTreeMap<String, Value> = BTreeMap::new();
        let ns_stmt = gs::fetch_nodes_statement(&[]);
        let all_rows = state
            .neo4j
            .query_for_tenant(tenant_id, &ns_stmt.cypher, ns_stmt.parameters)
            .await?;
        for r in &all_rows {
            if let Some(p) = gs::props_from_row(r) {
                sim_nodes.insert(gs::str_field(&p, "name"), p);
            }
        }
        let all_edge_rows = state
            .neo4j
            .query_for_tenant(
                tenant_id,
                "MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) RETURN startNode(r).name AS a, endNode(r).name AS b, properties(r) AS p",
                json!({}),
            )
            .await?;
        let mut sim_edges: Vec<(String, String, String, Value)> = Vec::new();
        for r in &all_edge_rows {
            let a = gs::str_field(r, "a");
            let b = gs::str_field(r, "b");
            if a.is_empty() || b.is_empty() {
                continue;
            }
            let p = r.get("p").cloned().unwrap_or(Value::Null);
            let kind = {
                let k = gs::str_field(&p, "type");
                if k.is_empty() {
                    "RELATED_TO".to_string()
                } else {
                    k
                }
            };
            sim_edges.push((a, b, kind, p));
        }

        let mut history = gs::read_undo_history(&state.neo4j, tenant_id).await?;
        let mut audit_new: Vec<Value> = Vec::new();
        let mut last_undo: Option<String> = None;
        let mut merged_count = 0usize;
        let mut dismiss_count = 0usize;

        for act in actions.iter().filter(|a| a.action == "dismiss") {
            let updates = crate::graph::graph_ops::dismiss_pair_updates(&sim_nodes, &act.keep, &act.drop)
                .map_err(|(k, m)| k.into_graph_error(m))?;
            for (k, v) in updates {
                sim_nodes.insert(k, v);
            }
            audit_new.push(gs::audit_json(
                "dismiss",
                actor_id,
                None,
                &[act.keep.clone(), act.drop.clone()],
            ));
            dismiss_count += 1;
        }

        let mut affected_names: BTreeSet<String> = BTreeSet::new();
        for act in actions.iter().filter(|a| a.action == "dismiss") {
            affected_names.insert(act.keep.clone());
            affected_names.insert(act.drop.clone());
        }

        for act in actions.iter().filter(|a| a.action == "merge") {
            let keep = &act.keep;
            let drop = &act.drop;
            let (Some(kp), Some(dp)) = (sim_nodes.get(keep), sim_nodes.get(drop)) else {
                return Err(GraphHttpError::conflict("候选实体已变化，请重新预览。"));
            };
            let (kp, dp) = (kp.clone(), dp.clone());
            let incident: Vec<(String, String, String, Value)> = sim_edges
                .iter()
                .filter(|(a, b, _, _)| a == keep || b == keep || a == drop || b == drop)
                .cloned()
                .collect();
            check_automatic_guards(keep, drop, &sim_nodes, &incident)?;
            let computed = gs::compute_merge_projection(
                keep, drop, keep, &kp, &dp, &incident, true,
            )
            .map_err(|_| GraphHttpError::conflict("候选实体已变化，请重新预览。"))?;

            sim_nodes.remove(drop);
            sim_edges.retain(|(a, b, _, _)| a != keep && b != keep && a != drop && b != drop);
            for (a, b, kind, props) in &computed.merged_edges {
                sim_edges.push((a.clone(), b.clone(), kind.clone(), props.clone()));
            }
            sim_nodes.insert(keep.clone(), computed.final_props.clone());

            let undo_id = Uuid::new_v4().simple().to_string();
            let mut affected_nodes = BTreeMap::new();
            affected_nodes.insert(keep.clone(), kp);
            affected_nodes.insert(drop.clone(), dp);
            let archive = gs::build_archive(&undo_id, keep, &affected_nodes, &incident);
            history = push_history(&history, &archive);
            last_undo = Some(undo_id.clone());
            audit_new.push(gs::audit_json(
                "auto",
                actor_id,
                Some(&undo_id),
                &[keep.clone(), drop.clone()],
            ));
            affected_names.insert(keep.clone());
            affected_names.insert(drop.clone());
            merged_count += 1;
        }

        // Delete ONLY edges incident to affected endpoints and re-create their simulated projections,
        // plus remove nodes dropped by merges and update survivor/dismissed nodes.
        let names_vec: Vec<String> = affected_names.into_iter().collect();
        let invalidate_undo = dismiss_count > 0;
        let lock_undo = if invalidate_undo {
            None
        } else {
            Some(history.as_slice())
        };
        let mut stmts = vec![gs::lock_statement(
            invalidate_undo,
            Some(&expected_rev),
            lock_undo,
        )];
        // Concurrency guard: all dropped names must still exist inside the write transaction.
        let dropped: Vec<String> = actions
            .iter()
            .filter(|a| a.action == "merge")
            .map(|a| a.drop.clone())
            .collect();
        if !dropped.is_empty() {
            stmts.push(Statement::new(
                "MATCH (e:Entity {tenant_id: $tenant_id}) WHERE e.name IN $guard_names WITH count(e) AS found RETURN CASE WHEN found = size($guard_names) THEN found ELSE date('__merge_guard_deleted__') END AS found",
                json!({ "guard_names": dropped }),
            ));
        }
        if !names_vec.is_empty() {
            stmts.push(Statement::new(
                "MATCH (e:Entity {tenant_id: $tenant_id})-[r:RELATES]-(o:Entity {tenant_id: $tenant_id}) WHERE e.name IN $names WITH collect(DISTINCT r) AS rs FOREACH (r IN rs | DELETE r) RETURN size(rs) AS n",
                json!({ "names": names_vec }),
            ));
            if !dropped.is_empty() {
                stmts.push(Statement::new(
                    "MATCH (e:Entity {tenant_id: $tenant_id}) WHERE e.name IN $names WITH collect(e) AS es FOREACH (e IN es | DELETE e) RETURN size(es) AS n",
                    json!({ "names": dropped }),
                ));
            }
        }
        let mut changed_nodes = BTreeMap::new();
        for name in &names_vec {
            if let Some(p) = sim_nodes.get(name) {
                changed_nodes.insert(name.clone(), p.clone());
            }
        }
        if !changed_nodes.is_empty() {
            stmts.push(gs::node_save_statement(&changed_nodes));
        }
        // Re-create edges among all nodes that remain in scope.
        let mut relevant_edges = Vec::new();
        for (a, b, kind, props) in &sim_edges {
            if names_vec.iter().any(|n| n == a || n == b) && sim_nodes.contains_key(a) && sim_nodes.contains_key(b) {
                relevant_edges.push((a.clone(), b.clone(), kind.clone(), props.clone()));
            }
        }
        if !relevant_edges.is_empty() {
            stmts.push(gs::edge_save_statement(&relevant_edges));
        }

        let audit_list = crate::graph::graph_ops::next_audit_entries(&state.neo4j, tenant_id, &audit_new).await;
        stmts.push(gs::set_audit_statement(&audit_list));

        match state.neo4j.run_for_tenant(tenant_id, &stmts).await {
            Ok(_) => {
                gs::bump_local_epoch(tenant_id);
                return Ok(json!({
                    "success": true,
                    "merged_count": merged_count,
                    "cleaned_aliases_count": dismiss_count,
                    "undo_id": last_undo,
                }));
            }
            Err(err) => {
                let s = map_merge_write_error(err, tenant_id, "", None);
                if crate::graph::graph_ops::is_rev_conflict(&s) {
                    continue;
                }
                return Err(s);
            }
        }
    }
    Err(GraphHttpError::conflict(
        "图谱已变化，本次未写入。请重新预览并审核。",
    ))
}


/// Undo the most recent merge (`undo_id` must match `g.undo[-1].id`; LIFO only).
pub async fn undo_merge(
    state: &AppState,
    tenant_id: &str,
    undo_id: &str,
    actor_id: Option<i64>,
) -> GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    for _attempt in 0..6 {
        let history = gs::read_undo_history(&state.neo4j, tenant_id).await?;
        let last = history
            .last()
            .and_then(|s| serde_json::from_str::<Value>(s).ok());
        let item = last.filter(|item| item.get("id").and_then(Value::as_str) == Some(undo_id));
        let Some(item) = item else {
            return Err(GraphHttpError::conflict(
                "只能按倒序撤销当前图谱中连续执行的合并。",
            ));
        };
        let expected_rev = gs::neo4j_revision(&state.neo4j, tenant_id).await?;
        let next_history = history[..history.len().saturating_sub(1)].to_vec();
        let final_name = item
            .get("final")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        let mut nodes = BTreeMap::new();
        if let Some(obj) = item.get("nodes").and_then(Value::as_object) {
            for (name, props) in obj {
                let mut p = props.clone();
                if let Some(pm) = p.as_object_mut() {
                    pm.remove("created_at_iso");
                }
                nodes.insert(name.clone(), p);
            }
        }
        let mut edges = Vec::new();
        if let Some(arr) = item.get("edges").and_then(Value::as_array) {
            for e in arr {
                if let Some(items) = e.as_array() {
                    if items.len() == 4 {
                        let a = items[0].as_str().unwrap_or_default().to_string();
                        let b = items[1].as_str().unwrap_or_default().to_string();
                        let k = items[2].as_str().unwrap_or_default().to_string();
                        let mut props = items[3].clone();
                        if let Some(obj) = props.as_object_mut() {
                            obj.remove("created_at_iso");
                        }
                        edges.push((a, b, k, props));
                    }
                }
            }
        }

        // Remove `final_name` and re-create archived nodes and edges in ONE transaction.
        let mut stmts = vec![gs::lock_statement(false, Some(&expected_rev), Some(&next_history))];
        stmts.push(Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id})-[r:RELATES]-(o:Entity {tenant_id: $tenant_id}) WHERE e.name IN $names WITH collect(DISTINCT r) AS rs FOREACH (r IN rs | DELETE r) RETURN size(rs) AS n",
            json!({ "names": [final_name.clone()] }),
        ));
        stmts.push(Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id, name: $name}) WITH collect(e) AS es FOREACH (e IN es | DELETE e) RETURN size(es) AS n",
            json!({ "name": final_name }),
        ));
        stmts.push(gs::node_save_statement(&nodes));
        if !edges.is_empty() {
            stmts.push(gs::edge_save_statement(&edges));
        }
        let restored_names: Vec<String> = nodes.keys().cloned().collect();
        let audit_entry = gs::audit_json("undo", actor_id, Some(undo_id), &restored_names);
        let audit_list = crate::graph::graph_ops::next_audit_entries(&state.neo4j, tenant_id, &[audit_entry]).await;
        stmts.push(gs::set_audit_statement(&audit_list));

        match state.neo4j.run_for_tenant(tenant_id, &stmts).await {
            Ok(_) => {
                gs::bump_local_epoch(tenant_id);
                // Python: `json.loads(history[-2])["id"] if len(history) > 1 else None`
                // on the pre-pop `history` — equivalent to the last element of `next_history`.
                let next_undo = next_history
                    .last()
                    .and_then(|s| serde_json::from_str::<Value>(s).ok())
                    .and_then(|v| v.get("id").and_then(Value::as_str).map(str::to_string));
                return Ok(json!({
                    "success": true,
                    "restored": restored_names,
                    "undo_id": next_undo,
                }));
            }
            Err(err) => {
                let s = map_merge_write_error(err, tenant_id, "", None);
                if crate::graph::graph_ops::is_rev_conflict(&s) {
                    continue;
                }
                return Err(s);
            }
        }
    }
    Err(GraphHttpError::conflict(
        "图谱已变化，本次未写入。请重新预览并审核。",
    ))
}

