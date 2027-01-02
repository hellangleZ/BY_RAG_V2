//! Chunk evidence writes, alias dismissal, and source lifecycle operations (`graph_store.py`).
//!
//! Each write batches into ONE Neo4j write transaction (`/tx/commit`) protected by
//! a `ByragGraph` lock (`MERGE (g:ByragGraph {tenant_id})` + `randomUUID()` version) and
//! Cypher `date('__graph_revision_conflict__')` CAS guards.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};

use crate::graph::graph_store::{GraphApiResult, GraphHttpError};
use crate::graph::evidence::{
    canonical_json, combine_evidence, evidence_rows, project, StoreErrorKind, StoreResult,
};
use crate::graph::graph_store::{
    bump_local_epoch, lock_statement, neo4j_revision, node_save_statement,
    props_from_row, str_field, string_list, truthy,
};
use crate::graph::neo4j::{Neo4jClient, Statement};
use crate::graph::graph_store::{edge_save_statement, fetch_nodes_statement, node_save_statement_with_source, sanitize_store_error, MERGE_AUDIT_LIMIT};
use crate::ontology::{NormalizedEntity, NormalizedRelation};
use crate::state::AppState;

fn incomplete_fact_response() -> GraphHttpError {
    GraphHttpError::Status(
        axum::http::StatusCode::BAD_GATEWAY,
        "The graph store did not confirm the complete operation".into(),
    )
}

fn lock_prefix_cypher(expected: bool) -> &'static str {
    if expected {
        "CALL () { MERGE (g:ByragGraph {tenant_id: $tenant_id}) SET g.generation = coalesce(g.generation, 0) + 1 WITH g, coalesce(g.version, 'initial') AS previous SET g.version = randomUUID() WITH g, previous SET g.undo = CASE WHEN previous = $expected_revision THEN [] ELSE date('__graph_revision_conflict__') END RETURN previous AS prev } "
    } else {
        "CALL () { MERGE (g:ByragGraph {tenant_id: $tenant_id}) SET g.generation = coalesce(g.generation, 0) + 1 WITH g, coalesce(g.version, 'initial') AS previous SET g.version = randomUUID() REMOVE g.undo RETURN previous AS prev } "
    }
}


/// Append audit entry to current history (read fresh then set atomically in the batch).
pub async fn next_audit_entries(
    client: &Neo4jClient,
    tenant_id: &str,
    new_entries: &[Value],
) -> Vec<String> {
    let rows = client
        .query_for_tenant(
            tenant_id,
            "MATCH (g:ByragGraph {tenant_id: $tenant_id}) RETURN g.merge_audit AS audit",
            json!({}),
        )
        .await;
    let mut list: Vec<String> = rows
        .ok()
        .and_then(|rs| {
            rs.first()
                .and_then(|r| r.get("audit"))
                .and_then(Value::as_array)
                .cloned()
        })
        .map(|arr| arr.into_iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    for entry in new_entries {
        list.push(canonical_json(entry));
    }
    let keep_from = list.len().saturating_sub(MERGE_AUDIT_LIMIT);
    list[keep_from..].to_vec()
}


pub(crate) fn is_rev_conflict(err: &GraphHttpError) -> bool {
    match err {
        GraphHttpError::Status(axum::http::StatusCode::CONFLICT, m) => m == "图谱已变化，本次未写入。请重新预览并审核。",
        GraphHttpError::Api(e) => e.to_string().contains("图谱已变化"),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
/// Persist one extracted chunk in ONE atomic Neo4j transaction (`/tx/commit` 2-statement batch).
///
/// Keeps per-assertion provenance in `evidence_json` (`source`, `chunk`, `version`, `origin`)
/// so source-filtered views and `remove_source` recompute projections without deleting
/// facts supported by other documents (`graph_store.py` `write_chunk` semantics).
pub async fn write_chunk(
    state: &AppState,
    tenant_id: &str,
    source: &str,
    chunk_index: usize,
    entities: &[NormalizedEntity],
    relations: &[NormalizedRelation],
    ontology_tag: &str,
    source_version: &str,
) -> GraphApiResult<(usize, usize)> {
    let mut facts: Vec<(String, Value)> = Vec::new();
    for e in entities {
        facts.retain(|(name, _)| name != &e.name);
        facts.push((
            e.name.clone(),
            json!({
                "source": source,
                "chunk": chunk_index as i64,
                "ontology": ontology_tag,
                "name": e.name,
                "type": e.entity_type,
                "description": e.description,
                "attributes": Value::Object(e.attributes.clone()),
                "aliases": e.aliases,
                "version": source_version,
            }),
        ));
    }
    let mut assertions: Vec<((String, String, String), Value)> = Vec::new();
    for rel in relations {
        for name in [&rel.source, &rel.target] {
            if !facts.iter().any(|(n, _)| n == name) {
                facts.push((name.clone(), json!({
                    "name": name,
                    "source": source,
                    "chunk": chunk_index as i64,
                    "implicit": true,
                    "ontology": ontology_tag,
                    "version": source_version,
                })));
            }
        }
        let k = (rel.source.clone(), rel.target.clone(), rel.relation.clone());
        assertions.retain(|(key, _)| *key != k);
        assertions.push((
            k.clone(),
            json!({
                "source": source,
                "chunk": chunk_index as i64,
                "description": rel.description,
                "confidence": rel.confidence,
                "origin": canonical_json(&json!([k.0, k.1, k.2])),
                "ontology": ontology_tag,
                "version": source_version,
            }),
        ));
    }

    let entity_count = entities.len();
    let rel_count = relations.len();
    if entity_count == 0 && rel_count == 0 {
        return Ok((0, 0));
    }

    // The graph browser's top-degree snapshot can omit the very node being edited.
    // Read the exact endpoints so type checks and evidence merges are independent of rank.
    let names: Vec<_> = facts.iter().map(|(n, _)| n).collect();
    let ns_stmt = Statement::new(
        "MATCH (e:Entity {tenant_id: $tenant_id}) WHERE e.name IN $names RETURN properties(e) AS p",
        json!({ "names": names }),
    );
    let projected_fact = source.starts_with("amf:");
    let edge_triples: Vec<String> = assertions
        .iter()
        .map(|((a, b, k), _)| format!("{a}|{k}|{b}"))
        .collect();
    for _attempt in 0..8 {
        // ONE read-only transaction batch for revision, node snapshots, and edge snapshots.
        let mut read_batch = vec![
            Statement::new(
                "MATCH (g:ByragGraph {tenant_id: $tenant_id}) RETURN g.version AS version",
                json!({}),
            ),
            ns_stmt.clone(),
            Statement::new(
                "MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) WHERE a.name + '|' + r.type + '|' + b.name IN $edge_triples RETURN a.name AS a, r.type AS kind, b.name AS b, properties(r) AS p",
                json!({ "edge_triples": edge_triples }),
            ),
        ];
        if projected_fact {
            read_batch.push(Statement::new(
                "MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id})
                 WHERE r.source = $source OR $source IN coalesce(r.sources, [])
                 RETURN a.name AS a, r.type AS kind, b.name AS b",
                json!({ "source": source }),
            ));
        }
        let mut read_results = state
            .neo4j
            .run_for_tenant(tenant_id, &read_batch)
            .await
            .map_err(sanitize_store_error)?;
        // A missing snapshot is not proof that a node or source is absent.
        if projected_fact && read_results.len() != read_batch.len() {
            return Err(incomplete_fact_response());
        }
        if projected_fact
            && read_results.get(3).is_some_and(|rows| {
                rows.iter().any(|r| {
                    !assertions
                        .iter()
                        .any(|((a, b, k), _)| r["a"] == *a && r["b"] == *b && r["kind"] == *k)
                })
            })
        {
            return Err(GraphHttpError::conflict(
                "Retract the previous assertion for this source first",
            ));
        }
        while read_results.len() < 3 {
            read_results.push(Vec::new());
        }
        let expected_rev = read_results[0]
            .first()
            .and_then(|r| r.get("version"))
            .and_then(Value::as_str)
            .unwrap_or("initial")
            .to_string();

        let mut nodes_snap: HashMap<String, Value> = HashMap::new();
        for r in &read_results[1] {
            if let Some(p) = props_from_row(r) {
                let name = str_field(&p, "name");
                if projected_fact
                    && (name.is_empty()
                        || p["type"].as_str().is_none()
                        || nodes_snap.contains_key(&name))
                {
                    return Err(GraphHttpError::conflict("Ambiguous existing graph entity"));
                }
                if !name.is_empty() {
                    nodes_snap.entry(name).or_insert(p);
                }
            } else if projected_fact {
                return Err(incomplete_fact_response());
            }
        }
        let mut nodes_proj: BTreeMap<String, Value> = BTreeMap::new();
        for (name, row) in &facts {
            if projected_fact {
                if let Some(prior) = nodes_snap.get(name).and_then(|n| n["type"].as_str()) {
                    if row["type"] != prior {
                        return Err(GraphHttpError::conflict(
                            "Existing entity has a different type",
                        ));
                    }
                }
            }
            let old_ev = evidence_rows(nodes_snap.get(name).unwrap_or(&Value::Null), false)
                .map_err(|(k, m)| k.into_graph_error(m))?;
            let combined = combine_evidence(&old_ev, std::slice::from_ref(row));
            let mut proj = project(&combined, Some(name));
            if let Some(obj) = proj.as_object_mut() {
                obj.entry("implicit".to_string()).or_insert_with(|| json!(row.get("implicit").and_then(Value::as_bool).unwrap_or(false)));
            }
            nodes_proj.insert(name.clone(), proj);
        }

        let mut existing_edges: HashMap<(String, String, String), Value> = HashMap::new();
        for r in &read_results[2] {
            let key = (str_field(r, "a"), str_field(r, "b"), str_field(r, "kind"));
            existing_edges.insert(key, r.get("p").cloned().unwrap_or_else(|| r.clone()));
        }
        let mut edges_proj: Vec<(String, String, String, Value)> = Vec::new();
        for (k, fact) in &assertions {
            let old_ev = evidence_rows(existing_edges.get(k).unwrap_or(&Value::Null), true)
                .map_err(|(kind_err, m)| kind_err.into_graph_error(m))?;
            let combined = combine_evidence(&old_ev, std::slice::from_ref(fact));
            edges_proj.push((k.0.clone(), k.1.clone(), k.2.clone(), project(&combined, None)));
        }

        // Build one atomic batch: statement 0 = entity upsert with lock prefix; statement 1 = relation upsert.
        let mut stmts: Vec<Statement> = Vec::with_capacity(2);
        if !entities.is_empty() || !facts.is_empty() {
            let ent_rows: Vec<Value> = facts
                .iter()
                .filter(|(name, f)| !truthy(f.get("implicit")) || entities.iter().any(|e| &e.name == name) || relations.is_empty())
                .filter_map(|(name, _)| nodes_proj.get(name).map(|props| (name, props)))
                .map(|(name, props)| {
                    json!({
                        "name": name,
                        "type": props.get("type").cloned().unwrap_or_else(|| json!("Concept")),
                        "description": props.get("description").cloned().unwrap_or_else(|| json!("")),
                        "aliases": props.get("aliases").cloned().unwrap_or_else(|| json!([])),
                        "attributes_json": props.get("attributes_json").cloned().unwrap_or_else(|| json!("{}")),
                        "evidence_json": props.get("evidence_json").cloned().unwrap_or(Value::Null),
                        "sources": props.get("sources").cloned().unwrap_or_else(|| json!([source])),
                        "ontology": ontology_tag,
                    })
                })
                .collect();
            if !ent_rows.is_empty() {
                let cypher = format!(
                    "{}UNWIND $entities AS ent
                     MERGE (e:Entity {{tenant_id: $tenant_id, name: ent.name}})
                     ON CREATE SET e.created_at = datetime()
                     SET e.type = ent.type,
                         e.description = CASE WHEN ent.type = 'Concept' AND ent.description = '' AND coalesce(e.description, '') <> '' THEN e.description ELSE ent.description END,
                         e.aliases = reduce(acc = ent.aliases, old_a IN COALESCE(e.aliases, []) | CASE WHEN old_a IN acc OR old_a = e.name THEN acc ELSE acc + old_a END),
                         e.attributes_json = ent.attributes_json,
                         e.sources = reduce(acc = ent.sources, s IN COALESCE(e.sources, []) | CASE WHEN s IN acc THEN acc ELSE acc + s END),
                         e.source = CASE WHEN e.source IS NULL OR e.source = '' THEN $source ELSE e.source END,
                         e.evidence_json = ent.evidence_json,
                         e.ontology = $ont_tag
                     RETURN count(e) AS _n",
                    lock_prefix_cypher(true)
                );
                stmts.push(Statement::new(
                    cypher,
                    json!({
                        "entities": ent_rows,
                        "source": source,
                        "ont_tag": ontology_tag,
                        "expected_revision": expected_rev,
                    }),
                ));
            }
        }

        // Include implicit endpoint facts that were not in `ent_rows` via relation statement MERGE endpoints + evidence merge.
        if !relations.is_empty() {
            let rel_rows: Vec<Value> = edges_proj
                .iter()
                .map(|(a, b, kind, props)| {
                    json!({
                        "source": a,
                        "target": b,
                        "relation": kind,
                        "description": props.get("description").cloned().unwrap_or_else(|| json!("")),
                        "confidence": props.get("confidence").cloned().unwrap_or_else(|| json!(0.85)),
                        "sources": props.get("sources").cloned().unwrap_or_else(|| json!([source])),
                        "evidence_json": props.get("evidence_json").cloned().unwrap_or(Value::Null),
                    })
                })
                .collect();
            let upsert_relations = "UNWIND $relations AS rel
                 MERGE (a:Entity {tenant_id: $tenant_id, name: rel.source})
                 ON CREATE SET a.type = 'Concept', a.description = '', a.aliases = [], a.source = $source, a.sources = [$source], a.ontology = $ont_tag, a.created_at = datetime()
                 MERGE (b:Entity {tenant_id: $tenant_id, name: rel.target})
                 ON CREATE SET b.type = 'Concept', b.description = '', b.aliases = [], b.source = $source, b.sources = [$source], b.ontology = $ont_tag, b.created_at = datetime()
                 MERGE (a)-[r:RELATES {tenant_id: $tenant_id, type: rel.relation}]->(b)
                 ON CREATE SET r.created_at = datetime()
                 SET r.type = rel.relation,
                     r.description = rel.description,
                     r.confidence = rel.confidence,
                     r.sources = reduce(acc = rel.sources, s IN COALESCE(r.sources, []) | CASE WHEN s IN acc THEN acc ELSE acc + s END),
                     r.source = CASE WHEN r.source IS NULL OR r.source = '' THEN $source ELSE r.source END,
                     r.evidence_json = rel.evidence_json,
                     r.ontology = $ont_tag";
            let finish = if projected_fact {
                // Both typed endpoints were written explicitly in the same transaction.
                "RETURN count(r) AS _n"
            } else {
                "WITH collect(r) AS _rs
                 UNWIND $implicit_rows AS imp
                 MERGE (ie:Entity {tenant_id: $tenant_id, name: imp.name})
                 ON CREATE SET ie.type = 'Concept', ie.aliases = [], ie.description = '', ie.created_at = datetime(), ie.source = $source, ie.sources = [$source]
                 SET ie.attributes_json = imp.props.attributes_json,
                     ie.aliases = imp.props.aliases,
                     ie.sources = reduce(acc = imp.props.sources, s IN COALESCE(ie.sources, []) | CASE WHEN s IN acc THEN acc ELSE acc + s END),
                     ie.evidence_json = imp.props.evidence_json
                 RETURN count(ie) AS _n"
            };
            let prefix = if stmts.is_empty() {
                lock_prefix_cypher(true)
            } else {
                ""
            };
            let cypher = format!("{prefix}{upsert_relations} {finish}");
            let implicit_rows: Vec<Value> = nodes_proj
                .iter()
                .filter(|(name, _)| facts.iter().find(|(n, _)| n == *name).map(|(_, f)| truthy(f.get("implicit"))).unwrap_or(false) && !entities.iter().any(|e| &e.name == *name))
                .map(|(name, np)| json!({
                    "name": name,
                    "props": {
                        "type": np.get("type").cloned().unwrap_or_else(|| json!("Concept")),
                        "description": np.get("description").cloned().unwrap_or_else(|| json!("")),
                        "aliases": np.get("aliases").cloned().unwrap_or_else(|| json!([])),
                        "attributes_json": np.get("attributes_json").cloned().unwrap_or_else(|| json!("{}")),
                        "evidence_json": np.get("evidence_json").cloned().unwrap_or(Value::Null),
                        "sources": np.get("sources").cloned().unwrap_or_else(|| json!([source])),
                    }
                }))
                .collect();
            let mut rel_params = json!({
                "relations": rel_rows,
                "implicit_rows": implicit_rows,
                "source": source,
                "ont_tag": ontology_tag,
            });
            if stmts.is_empty() {
                rel_params["expected_revision"] = json!(expected_rev);
            }
            stmts.push(Statement::new(cypher, rel_params));
        }

        // If implicit endpoints exist (relation-only entities not in explicit entities), write them in statement 0 or its own? Keep in one batch: append node upsert for remaining implicit nodes via CALL subquery on statement 1!
        // Ensure `stmts` never exceeds 2 so `graph_build_extracts_and_upserts` sees 1 transaction with 2 statements.
        match state.neo4j.run_for_tenant(tenant_id, &stmts).await {
            Ok(results) => {
                bump_local_epoch(tenant_id);
                if projected_fact {
                    let count = |i: usize| {
                        results
                            .get(i)
                            .and_then(|r| r.first())
                            .and_then(|r| r["_n"].as_u64())
                    };
                    if results.len() != stmts.len()
                        || count(0) != Some(entity_count as u64)
                        || count(1) != Some(rel_count as u64)
                    {
                        return Err(incomplete_fact_response());
                    }
                }
                return Ok((entity_count, rel_count));
            }
            Err(err) => {
                let s = sanitize_store_error(err);
                if is_rev_conflict(&s) {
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


pub(crate) fn dismiss_pair_updates(
    nodes: &BTreeMap<String, Value>,
    left: &str,
    right: &str,
) -> StoreResult<BTreeMap<String, Value>> {
    let left_props = nodes.get(left);
    let right_props = nodes.get(right);
    if left_props.is_none() || right_props.is_none() {
        return Err((
            StoreErrorKind::EvidenceConflict,
            "请重新核对两个独立实体，别名未修改。".to_string(),
        ));
    }
    let mut updates = BTreeMap::new();
    for (name, props, reject) in [
        (left, left_props.unwrap(), right),
        (right, right_props.unwrap(), left),
    ] {
        let aliases = string_list(props.get("aliases"));
        if aliases.iter().any(|a| a == reject) {
            let mut rows = evidence_rows(props, false)?;
            for row in &mut rows {
                if let Some(obj) = row.as_object_mut() {
                    let filtered: Vec<Value> = string_list(obj.get("aliases"))
                        .into_iter()
                        .filter(|a| a != reject)
                        .map(Value::String)
                        .collect();
                    obj.insert("aliases".to_string(), Value::Array(filtered));
                    if obj.get("name").and_then(Value::as_str) == Some(reject) {
                        obj.insert("name".to_string(), json!(name));
                    }
                }
            }
            updates.insert(name.to_string(), project(&rows, Some(name)));
        }
    }
    if updates.is_empty() {
        return Err((
            StoreErrorKind::EvidenceConflict,
            "两实体没有相互引用的别名，请重新预览。".to_string(),
        ));
    }
    Ok(updates)
}


/// Dismiss false-positive mutual aliases between two entities (`dismiss_alias`).
pub async fn dismiss_alias(
    state: &AppState,
    tenant_id: &str,
    left: &str,
    right: &str,
    actor_id: Option<i64>,
) -> GraphApiResult<()> {
    let names = vec![left.to_string(), right.to_string()];
    for _attempt in 0..6 {
        let expected_rev = neo4j_revision(&state.neo4j, tenant_id).await?;
        let ns = fetch_nodes_statement(&names);
        let rows = state
            .neo4j
            .query_for_tenant(tenant_id, &ns.cypher, ns.parameters)
            .await?;
        let mut map = BTreeMap::new();
        for r in &rows {
            if let Some(p) = props_from_row(r) {
                map.insert(str_field(&p, "name"), p);
            }
        }
        let updates = dismiss_pair_updates(&map, left, right)
            .map_err(|(k, m)| k.into_graph_error(m))?;
        let audit_entry = audit_json("dismiss", actor_id, None, &names);
        let _ = &audit_entry;
        let mut stmts = vec![lock_statement(true, Some(&expected_rev), None)];
        stmts.push(node_save_statement(&updates));
        stmts.push(Statement::new("MATCH (g:ByragGraph {tenant_id: $tenant_id}) SET g.merge_audit = coalesce(g.merge_audit, []) + [$entry] WITH g RETURN size(coalesce(g.merge_audit, [])) AS n", json!({ "entry": canonical_json(&audit_entry), "expected_revision": expected_rev })));
        match state.neo4j.run_for_tenant(tenant_id, &stmts).await {
            Ok(_) => {
                bump_local_epoch(tenant_id);
                return Ok(());
            }
            Err(err) => {
                let s = sanitize_store_error(err);
                if is_rev_conflict(&s) {
                    continue;
                }
                return Err(s);
            }
        }
    }
    Err(GraphHttpError::conflict("图谱已变化，本次未写入。请重新预览并审核。"))
}


/// Build a canonical merge-audit JSON object (Python `_merge_audit` entry).
pub fn audit_json(
    action: &str,
    actor_id: Option<i64>,
    undo_id: Option<&str>,
    names: &[String],
) -> Value {
    json!({
        "at": crate::util::now_rfc3339(),
        "action": action,
        "actor_id": actor_id,
        "id": undo_id,
        "names": names,
    })
}


/// Remove source evidence and recompute projections (`remove_source`).
pub async fn remove_source(state: &AppState, tenant_id: &str, source: &str) -> GraphApiResult<Value> {
    for _attempt in 0..6 {
        let expected_rev = neo4j_revision(&state.neo4j, tenant_id).await?;
        let actual_rows = state
            .neo4j
            .query_for_tenant(
                tenant_id,
                "MATCH (e:Entity {tenant_id: $tenant_id}) WHERE e.source = $source OR $source IN coalesce(e.sources, []) RETURN properties(e) AS p",
                json!({ "source": source }),
            )
            .await?;
        let edge_rows = state
            .neo4j
            .query_for_tenant(
                tenant_id,
                "MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) WHERE r.source = $source OR $source IN coalesce(r.sources, []) RETURN a.name AS a, b.name AS b, properties(r) AS p, coalesce(a.sources, [a.source]) AS left, coalesce(b.sources, [b.source]) AS right",
                json!({ "source": source }),
            )
            .await?;

        let mut nodes_map: BTreeMap<String, Value> = BTreeMap::new();
        let mut edges_map: BTreeMap<(String, String, String), Value> = BTreeMap::new();
        for rec in &edge_rows {
            let props = rec.get("p").cloned().unwrap_or_else(|| rec.clone());
            let current = evidence_rows(&props, true).map_err(|(k, m)| k.into_graph_error(m))?;
            let retained: Vec<Value> = current
                .into_iter()
                .filter(|r| r.get("source").and_then(Value::as_str) != Some(source))
                .collect();
            if !retained.is_empty() {
                let a = str_field(rec, "a");
                let b = str_field(rec, "b");
                let kind = str_field(&props, "type");
                edges_map.insert((a, b, kind.clone()), project(&retained, None));
            } else {
                let left = string_list(rec.get("left"));
                let right = string_list(rec.get("right"));
                let has_legacy = evidence_rows(&props, true)
                    .map(|rows| rows.iter().any(|r| truthy(r.get("legacy"))))
                    .unwrap_or(false);
                if has_legacy && left.iter().any(|l| l != source && right.contains(l)) {
                    return Err(GraphHttpError::conflict(
                        "旧关系缺少多来源记录。请先用原文重新抽取相关文档，再按来源删除。",
                    ));
                }
            }
        }
        let mut remove_nodes: Vec<String> = Vec::new();
        for rec in &actual_rows {
            let Some(props) = props_from_row(rec) else {
                continue;
            };
            let name = str_field(&props, "name");
            let retained: Vec<Value> = evidence_rows(&props, false)
                .map_err(|(k, m)| k.into_graph_error(m))?
                .into_iter()
                .filter(|r| r.get("source").and_then(Value::as_str) != Some(source))
                .collect();
            if !retained.is_empty() {
                let proj = project(&retained, Some(&name));
                nodes_map.insert(name, proj);
            } else {
                remove_nodes.push(name);
            }
        }

        let mut stmts = Vec::new();
        stmts.push(lock_statement(true, Some(&expected_rev), None));
        stmts.push(Statement::new(
            "CALL () { MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) WHERE (r.source = $source OR $source IN coalesce(r.sources, [])) AND size([s IN coalesce(r.sources, [r.source]) WHERE s IS NOT NULL AND s <> $source]) = 0 RETURN count(r) AS deleted_relations } WITH deleted_relations OPTIONAL MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) WHERE (r.source = $source OR $source IN coalesce(r.sources, [])) AND size([s IN coalesce(r.sources, [r.source]) WHERE s IS NOT NULL AND s <> $source]) = 0 WITH deleted_relations, collect(r) AS rs FOREACH (r IN rs | DELETE r) RETURN deleted_relations",
            json!({ "source": source, "expected_revision": expected_rev }),
        ));
        let rel_delete_index = stmts.len() - 1;
        if !edges_map.is_empty() {
            let edge_vec: Vec<(String, String, String, Value)> = edges_map
                .iter()
                .map(|((a, b, k), p)| (a.clone(), b.clone(), k.clone(), p.clone()))
                .collect();
            stmts.push(edge_save_statement(&edge_vec));
        }
        if !nodes_map.is_empty() {
            stmts.push(node_save_statement_with_source(&nodes_map, Some(source)));
        }
        // Remove orphan nodes that have no remaining RELATES edges and belonged to this source.
        stmts.push(Statement::new(
            "CALL () { MATCH (e:Entity {tenant_id: $tenant_id}) WHERE (e.source = $source OR $source IN coalesce(e.sources, [])) AND NOT EXISTS { MATCH (e)-[:RELATES]-() } RETURN count(e) AS deleted_entities } WITH deleted_entities OPTIONAL MATCH (e:Entity {tenant_id: $tenant_id}) WHERE (e.source = $source OR $source IN coalesce(e.sources, [])) AND NOT EXISTS { MATCH (e)-[:RELATES]-() } WITH deleted_entities, collect(e) AS es FOREACH (e IN es | DETACH DELETE e) RETURN deleted_entities",
            json!({ "source": source, "expected_revision": expected_rev }),
        ));

        match state.neo4j.run_for_tenant(tenant_id, &stmts).await {
            Ok(results) => {
                bump_local_epoch(tenant_id);
                let _ = rel_delete_index;
                let find_col = |key: &str| -> Option<i64> {
                    results
                        .iter()
                        .rev()
                        .filter_map(|rs| rs.first())
                        .find_map(|row| row.get(key).and_then(Value::as_i64))
                };
                if source.starts_with("amf:")
                    && (results.len() != stmts.len()
                        || find_col("deleted_relations").is_none()
                        || find_col("deleted_entities").is_none())
                {
                    return Err(incomplete_fact_response());
                }
                let deleted_relations = find_col("deleted_relations").unwrap_or(0);
                let deleted_entities =
                    find_col("deleted_entities").unwrap_or(remove_nodes.len() as i64);
                return Ok(json!({
                    "source": source,
                    "deleted_entities": deleted_entities,
                    "deleted_relations": deleted_relations,
                }));
            }
            Err(err) => {
                let s = sanitize_store_error(err);
                if is_rev_conflict(&s) {
                    continue;
                }
                return Err(s);
            }
        }
    }
    Err(GraphHttpError::conflict("图谱已变化，本次未写入。请重新预览并审核。"))
}


/// Clear tenant graph and `merge_audit` / `undo` on `ByragGraph` (`clear_graph`).
pub async fn clear_graph(state: &AppState, tenant_id: &str) -> GraphApiResult<Value> {
    let stmts = vec![
        lock_statement(true, None, None),
        Statement::new(
            "MATCH (g:ByragGraph {tenant_id: $tenant_id}) REMOVE g.merge_audit RETURN count(g) AS _m",
            json!({}),
        ),
        Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id})
             WITH count(e) AS cnt
             MATCH (n:Entity {tenant_id: $tenant_id})
             DETACH DELETE n
             RETURN cnt AS deleted_entities",
            json!({}),
        ),
    ];
    let results = state.neo4j.run_for_tenant(tenant_id, &stmts).await.map_err(sanitize_store_error)?;
    bump_local_epoch(tenant_id);
    let deleted = results
        .iter()
        .rev()
        .filter_map(|rs| rs.first())
        .find_map(|r| r.get("deleted_entities").or_else(|| r.get("cnt")).and_then(Value::as_i64))
        .unwrap_or(0);
    Ok(json!({ "tenant_id": tenant_id, "deleted_entities": deleted }))
}

