//! Graph governance: neighborhoods (with center metadata), graph visualization payload, sources, clear, stats.

use serde_json::{json, Map, Value};

use crate::error::{ApiError, ApiResult};
#[allow(unused_imports)]
use crate::graph::neo4j::Statement;
use crate::graph::{GraphService, GraphStats, MAX_NAME_CHARS};
use crate::state::AppState;
use crate::util::validate_tenant_id;

/// Default node limit for `/graph/data`.
pub const DEFAULT_GRAPH_DATA_LIMIT: usize = 120;
/// Maximum node limit for `/graph/data`.
pub const MAX_GRAPH_DATA_LIMIT: usize = 500;

fn clean_str(row: &Value, key: &str) -> String {
    row.get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

fn non_empty_str(row: &Value, key: &str) -> Option<String> {
    row.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn entity_type_or_concept(row: &Value, key: &str) -> String {
    row.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("Concept")
        .to_string()
}

fn aliases_or_empty(row: &Value, key: &str) -> Vec<Value> {
    row.get(key)
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
}

fn confidence_or_default(row: &Value, default: f64) -> f64 {
    row.get("confidence")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn row_count_i64(row: Option<&Value>, key: &str) -> i64 {
    row.and_then(|r| r.get(key))
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
        .unwrap_or(0)
}

/// Parse `attributes_json` into a JSON object (or `{}` when missing/invalid).
pub fn parse_attributes_json(row: &Value) -> Map<String, Value> {
    if let Some(map) = row.get("attributes").and_then(Value::as_object) {
        return map.clone();
    }
    match row.get("attributes_json") {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(raw)) if !raw.trim().is_empty() => serde_json::from_str::<Value>(raw)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default(),
        _ => Map::new(),
    }
}

/// Require Neo4j to be configured; otherwise return 503 mentioning `NEO4J_HTTP_URL`.
pub fn require_neo4j_configured(state: &AppState) -> ApiResult<()> {
    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        ));
    }
    Ok(())
}

/// Whether Neo4j can be queried right now (`is_configured()` + `is_reachable()`).
pub async fn neo4j_available(state: &AppState) -> bool {
    state.neo4j.is_configured() && state.neo4j.is_reachable().await
}

/// Build `{entities, relations}` from neighborhood rows supporting BOTH Python `center_name` rows
/// and existing Rust `neighbors_statement` rows.
pub fn neighborhood_from_rows(requested_name: &str, rows: &[Value]) -> (Vec<Value>, Vec<Value>) {
    let has_center_columns = rows.iter().any(|row| row.get("center_name").is_some());
    let mut entity_order: Vec<String> = Vec::new();
    let mut entity_map: Map<String, Value> = Map::new();
    let mut relations: Vec<Value> = Vec::new();
    let mut rel_seen: std::collections::HashSet<(String, String, String)> =
        std::collections::HashSet::new();
    let mut deg_map: std::collections::HashMap<String, usize> = std::collections::HashMap::new();

    let mut insert_entity = |name: String, item: Value| {
        if !entity_map.contains_key(&name) {
            entity_order.push(name.clone());
        }
        let entry = entity_map.entry(name.clone()).or_insert(item.clone());
        // Upgrade bare `{name, type}` stubs with richer details when available.
        for key in ["description", "aliases", "attributes", "source"] {
            let existing_missing = entry
                .get(key)
                .map(|v| match v {
                    Value::String(s) => s.is_empty(),
                    Value::Array(a) => a.is_empty(),
                    Value::Object(o) => o.is_empty(),
                    Value::Null => true,
                    _ => false,
                })
                .unwrap_or(true);
            let incoming_present = item.get(key).map(|v| !v.is_null()).unwrap_or(false);
            if existing_missing && incoming_present {
                entry[key] = item[key].clone();
            }
        }
    };

    let node_from_side = |row: &Value, side: &str| -> Option<(String, Value)> {
        let name = non_empty_str(row, side)?;
        let type_key = if side == "source" { "source_type" } else { "target_type" };
        let type_key_alt = format!("{side}_type");
        let prefix = side;
        let desc_key = format!("{prefix}_desc");
        let type_desc_key = format!("{type_key}_desc");
        let desc = non_empty_str(row, &desc_key).or_else(|| non_empty_str(row, &type_desc_key))
            .unwrap_or_default();
        let aliases = row
            .get(format!("{prefix}_aliases"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let attrs_raw = row
            .get(format!("{prefix}_attrs"))
            .or_else(|| row.get(format!("{prefix}_attributes_json")));
        let attrs = match attrs_raw {
            Some(Value::String(s)) if !s.trim().is_empty() => serde_json::from_str::<Value>(s)
                .ok()
                .filter(|v| v.is_object())
                .unwrap_or_else(|| json!({})),
            Some(Value::Object(m)) => Value::Object(m.clone()),
            _ => json!({}),
        };
        let source_val = clean_str(row, &format!("{prefix}_src"));
        let ty = row
            .get(type_key)
            .or_else(|| row.get(&type_key_alt))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("Concept")
            .to_string();
        Some((
            name.clone(),
            json!({
                "name": name,
                "type": ty,
                "description": desc,
                "aliases": aliases,
                "attributes": attrs,
                "source": source_val,
            }),
        ))
    };

    if has_center_columns {
        for row in rows {
            if let Some(center_name) = non_empty_str(row, "center_name") {
                let center_type = entity_type_or_concept(row, "center_type");
                let description = clean_str(row, "center_desc");
                let aliases = aliases_or_empty(row, "center_aliases");
                insert_entity(
                    center_name.clone(),
                    json!({
                        "name": center_name,
                        "type": center_type,
                        "description": description,
                        "aliases": aliases,
                    }),
                );
            }
            let source = non_empty_str(row, "source");
            let target = non_empty_str(row, "target");
            let relation = non_empty_str(row, "relation");
            if let (Some(src), Some(tgt), Some(rel)) = (source, target, relation) {
                let src_type = entity_type_or_concept(row, "source_type");
                let tgt_type = entity_type_or_concept(row, "target_type");
                let description = clean_str(row, "description");
                let confidence = confidence_or_default(row, 0.85);
                if rel_seen.insert((src.clone(), rel.clone(), tgt.clone())) {
                    relations.push(json!({
                        "source": src,
                        "source_type": src_type,
                        "relation": rel,
                        "description": description,
                        "confidence": confidence,
                        "target": tgt,
                        "target_type": tgt_type,
                    }));
                }
                if let Some((n, item)) = node_from_side(row, "source") {
                    insert_entity(n, item);
                } else {
                    insert_entity(src.clone(), json!({ "name": src, "type": src_type }));
                }
                if let Some((n, item)) = node_from_side(row, "target") {
                    insert_entity(n, item);
                } else {
                    insert_entity(tgt.clone(), json!({ "name": tgt, "type": tgt_type }));
                }
                *deg_map.entry(src.clone()).or_insert(0) += 1;
                *deg_map.entry(tgt.clone()).or_insert(0) += 1;
            }
        }
    } else {
        if rows.is_empty() {
            return (Vec::new(), Vec::new());
        }
        // Rust `neighbors_statement` shape: UNWIND scope AS n -> (n)-[r]->(m).
        // Put the center first (using its row's type when it appears as a source) and
        // preserve first-seen order for the remaining nodes.
        let mut center_type = "Concept".to_string();
        for row in rows {
            if row.get("source").and_then(Value::as_str) == Some(requested_name) {
                center_type = entity_type_or_concept(row, "source_type");
                break;
            }
        }
        for row in rows {
            if let Some((n, item)) = node_from_side(row, "source") {
                insert_entity(n, item);
            }
            if let Some((n, item)) = node_from_side(row, "target") {
                insert_entity(n, item);
            }
        }
        let center_item = entity_map
            .remove(requested_name)
            .unwrap_or_else(|| json!({ "name": requested_name, "type": center_type, "description": "", "aliases": [] }));
        entity_order.retain(|name| name != requested_name);
        let mut ordered_names = vec![requested_name.to_string()];
        ordered_names.extend(entity_order);
        entity_order = ordered_names;
        entity_map.insert(requested_name.to_string(), center_item);

        for row in rows {
            if let (Some(src), Some(tgt), Some(rel)) = (
                non_empty_str(row, "source"),
                non_empty_str(row, "target"),
                non_empty_str(row, "relation"),
            ) {
                if rel_seen.insert((src.clone(), rel.clone(), tgt.clone())) {
                    relations.push(json!({
                        "source": src,
                        "relation": rel,
                        "target": tgt,
                        "description": clean_str(row, "description"),
                        "confidence": confidence_or_default(row, 0.85),
                    }));
                    *deg_map.entry(src).or_insert(0) += 1;
                    *deg_map.entry(tgt).or_insert(0) += 1;
                }
            }
        }
    }

    let entities: Vec<Value> = entity_order
        .into_iter()
        .filter_map(|name| {
            let mut item = entity_map.remove(&name)?;
            let deg = deg_map.get(&name).copied().unwrap_or(0);
            item["degree"] = json!(deg);
            item["description"] = json!(item.get("description").and_then(Value::as_str).unwrap_or(""));
            if item.get("aliases").is_none() || item["aliases"].is_null() {
                item["aliases"] = json!([]);
            }
            if item.get("attributes").is_none() || item["attributes"].is_null() {
                item["attributes"] = json!({});
            }
            Some(item)
        })
        .collect();
    (entities, relations)
}

/// Fetch the neighborhood for `/graph/entity/{name}/neighbors`.
pub async fn neighbors(
    state: &AppState,
    tenant_id: &str,
    name: &str,
    depth: u32,
) -> crate::graph::graph_store::GraphApiResult<Value> {
    require_neo4j_configured(state)?;
    if name.trim().is_empty() || name.chars().count() > MAX_NAME_CHARS {
        return Err((ApiError::unprocessable("Invalid entity name")).into());
    }
    if !(1..=4).contains(&depth) {
        return Err((ApiError::unprocessable(format!(
            "depth must be between 1 and 4 (got {depth})"
        ))).into());
    }
    let statement = crate::graph::neighbors_statement(name, depth)?;
    let rows = state
        .neo4j
        .query_for_tenant(tenant_id, &statement.cypher, statement.parameters)
        .await?;
    let (entities, relations) = neighborhood_from_rows(name, &rows);
    Ok(json!({ "entities": entities, "relations": relations }))
}

/// Build `/graph/data` node and edge statements plus the parsed graph payload.
pub async fn get_graph_data(
    state: &AppState,
    tenant_id: &str,
    limit: usize,
    source: Option<&str>,
    entity_type: Option<&str>,
) -> crate::graph::graph_store::GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let ont = crate::ontology::load_tenant_ontology(state, tenant_id);
    let color_map = ont.get_entity_color_map();
    if !neo4j_available(state).await {
        return Ok(json!({
            "neo4j_available": false,
            "error": null,
            "entities": [],
            "relations": [],
            "node_count": 0,
            "edge_count": 0,
            "color_map": color_map,
        }));
    }

    let safe_limit = limit.clamp(1, MAX_GRAPH_DATA_LIMIT);
    let has_source_filter = source.is_some_and(|s| !s.is_empty());
    let mut filters = vec!["(e.tenant_id = $tenant_id)".to_string()];
    let mut params = json!({ "tenant_id": tenant_id, "limit": safe_limit });
    if let Some(src) = source.filter(|s| !s.is_empty()) {
        filters.push("(e.source = $source OR $source IN COALESCE(e.sources, []))".to_string());
        params["source"] = json!(src);
    }
    if let Some(et) = entity_type.filter(|s| !s.is_empty()) {
        filters.push("e.type = $entity_type".to_string());
        params["entity_type"] = json!(et);
    }
    let edge_guard = if has_source_filter {
        "AND (r.source = $source OR $source IN coalesce(r.sources, []))"
    } else {
        ""
    };
    let where_clause = filters.join(" AND ");
    let node_cypher = format!(
        "MATCH (e:Entity)
         WHERE {where_clause}
         OPTIONAL MATCH (e)-[r:RELATES]-(other:Entity)
         WHERE other.tenant_id = $tenant_id {edge_guard}
         WITH e, count(r) AS degree
         ORDER BY degree DESC, e.name ASC
         LIMIT $limit
         RETURN e.name AS name,
                COALESCE(e.type, 'Concept') AS type,
                COALESCE(e.description, '') AS description,
                COALESCE(e.aliases, []) AS aliases,
                COALESCE(e.attributes_json, '') AS attributes_json,
                COALESCE(e.source, '') AS source, coalesce(e.sources, [e.source]) AS sources,
                e.evidence_json AS evidence_json, degree"
    );
    let node_rows = state
        .neo4j
        .query_for_tenant(tenant_id, &node_cypher, params.clone())
        .await?;
    let mut nodes: Vec<Value> = Vec::new();
    let mut node_names: Vec<Value> = Vec::new();
    for row in &node_rows {
        let Some(name) = non_empty_str(row, "name") else {
            continue;
        };
        node_names.push(Value::String(name.clone()));
        let mut item = json!({
            "name": name,
            "type": entity_type_or_concept(row, "type"),
            "description": clean_str(row, "description"),
            "aliases": aliases_or_empty(row, "aliases"),
            "source": clean_str(row, "source"),
            "sources": row.get("sources").cloned().unwrap_or_else(|| json!([clean_str(row, "source")])),
            "degree": row.get("degree").cloned().unwrap_or(json!(0)),
            "attributes": Value::Object(parse_attributes_json(row)),
        });
        if let Some(ev) = row.get("evidence_json").cloned() {
            item["evidence_json"] = ev;
        }
        if item.get("degree") == Some(&Value::Null) {
            item["degree"] = json!(0);
        }
        let scoped = crate::graph::evidence::public_evidence(item, source.filter(|s| !s.is_empty()), false)
            .map_err(|(kind, msg)| kind.into_graph_error(msg))?;
        nodes.push(scoped);
    }

    let mut edges: Vec<Value> = Vec::new();
    if !node_names.is_empty() {
        let edge_cypher = format!(
            "MATCH (a:Entity)-[r:RELATES]->(b:Entity)
             WHERE (a.tenant_id = $tenant_id) AND (b.tenant_id = $tenant_id)
               AND a.name IN $names AND b.name IN $names {edge_guard}
             RETURN a.name AS source,
                    b.name AS target,
                    r.type AS relation,
                    COALESCE(r.description, '') AS description,
                    COALESCE(r.confidence, 0.85) AS confidence,
                    coalesce(r.sources, [r.source]) AS sources, r.evidence_json AS evidence_json
             LIMIT $edge_limit"
        );
        let mut edge_params = params.clone();
        edge_params["names"] = Value::Array(node_names);
        edge_params["edge_limit"] = json!(safe_limit * 8);
        let edge_rows = state
            .neo4j
            .query_for_tenant(tenant_id, &edge_cypher, edge_params)
            .await?;
        for row in &edge_rows {
            if let (Some(src), Some(tgt)) =
                (non_empty_str(row, "source"), non_empty_str(row, "target"))
            {
                let mut edge = json!({
                    "source": src,
                    "target": tgt,
                    "relation": row.get("relation").cloned().unwrap_or(Value::Null),
                    "description": clean_str(row, "description"),
                    "confidence": confidence_or_default(row, 0.85),
                    "sources": row.get("sources").cloned().unwrap_or_else(|| json!([])),
                });
                if let Some(ev) = row.get("evidence_json").cloned() {
                    edge["evidence_json"] = ev;
                }
                let scoped = crate::graph::evidence::public_evidence(
                    edge,
                    source.filter(|s| !s.is_empty()),
                    true,
                )
                .map_err(|(kind, msg)| kind.into_graph_error(msg))?;
                edges.push(scoped);
            }
        }
    }

    Ok(json!({
        "entities": nodes,
        "relations": edges,
        "node_count": nodes.len(),
        "edge_count": edges.len(),
        "neo4j_available": true,
        "color_map": color_map,
    }))
}

/// List distinct document sources for a tenant (`/graph/documents`).
pub async fn list_sources(state: &AppState, tenant_id: &str) -> crate::graph::graph_store::GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    if !neo4j_available(state).await {
        return Ok(json!({ "neo4j_available": false, "sources": [] }));
    }
    let cypher = "MATCH (e:Entity)
         WHERE e.tenant_id = $tenant_id
         UNWIND CASE WHEN size(coalesce(e.sources, [])) > 0 THEN e.sources ELSE [coalesce(e.source, 'unknown')] END AS source
         WITH source, count(DISTINCT e) AS entity_count
         ORDER BY entity_count DESC, source ASC
         RETURN source, entity_count";
    let rows = state
        .neo4j
        .query_for_tenant(tenant_id, cypher, json!({}))
        .await?;
    let sources: Vec<Value> = rows
        .iter()
        .map(|row| {
            json!({
                "source": row.get("source").and_then(Value::as_str).unwrap_or("unknown"),
                "entity_count": row_count_i64(Some(row), "entity_count"),
            })
        })
        .collect();
    Ok(json!({ "neo4j_available": true, "sources": sources }))
}

/// Withdraw one source and recompute facts from remaining evidence (`graph_store.remove_source`).
pub async fn delete_source(state: &AppState, tenant_id: &str, source: &str) -> crate::graph::graph_store::GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    require_neo4j_configured(state)?;
    crate::graph::ontology_prompt::ensure_graph_schema(&state.neo4j).await;
    crate::graph::graph_store::remove_source(state, tenant_id, source).await
}

/// Clear every entity, relation and undo/audit state belonging to `tenant_id` (`graph_store.clear_graph`).
pub async fn clear_tenant_graph(state: &AppState, tenant_id: &str) -> crate::graph::graph_store::GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    require_neo4j_configured(state)?;
    crate::graph::graph_store::clear_graph(state, tenant_id).await
}

/// Tenant graph statistics (`GET /graph/stats`), with offline fallback and 502 on query errors.
pub async fn get_stats(state: &AppState, tenant_id: &str) -> crate::graph::graph_store::GraphApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    if !neo4j_available(state).await {
        return Ok(json!({
            "total_entities": 0,
            "total_relations": 0,
            "entity_types": {},
            "neo4j_available": false,
        }));
    }
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let stats: GraphStats = service.stats(tenant_id).await?;
    let mut value = serde_json::to_value(stats).unwrap_or(Value::Null);
    if let Some(object) = value.as_object_mut() {
        object.insert("neo4j_available".to_string(), Value::Bool(true));
    }
    Ok(value)
}
