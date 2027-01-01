//! Graph governance: neighborhoods (with center metadata), graph visualization payload, sources, clear, stats.

use serde_json::{json, Map, Value};

use crate::error::{ApiError, ApiResult};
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

    let mut insert_entity = |name: String, item: Value| {
        if !entity_map.contains_key(&name) {
            entity_order.push(name.clone());
        }
        entity_map.entry(name).or_insert(item);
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
                insert_entity(src.clone(), json!({ "name": src, "type": src_type }));
                insert_entity(tgt.clone(), json!({ "name": tgt, "type": tgt_type }));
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
            if let Some(source) = non_empty_str(row, "source") {
                let src_type = entity_type_or_concept(row, "source_type");
                insert_entity(source.clone(), json!({ "name": source, "type": src_type }));
            }
            if let Some(target) = non_empty_str(row, "target") {
                let tgt_type = entity_type_or_concept(row, "target_type");
                insert_entity(target.clone(), json!({ "name": target, "type": tgt_type }));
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
                }
            }
        }
    }

    let entities: Vec<Value> = entity_order
        .into_iter()
        .filter_map(|name| entity_map.remove(&name))
        .collect();
    (entities, relations)
}

/// Fetch the neighborhood for `/graph/entity/{name}/neighbors`.
pub async fn neighbors(
    state: &AppState,
    tenant_id: &str,
    name: &str,
    depth: u32,
) -> ApiResult<Value> {
    require_neo4j_configured(state)?;
    if name.trim().is_empty() || name.chars().count() > MAX_NAME_CHARS {
        return Err(ApiError::unprocessable("Invalid entity name"));
    }
    if !(1..=4).contains(&depth) {
        return Err(ApiError::unprocessable(format!(
            "depth must be between 1 and 4 (got {depth})"
        )));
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
) -> ApiResult<Value> {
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
    let where_clause = filters.join(" AND ");
    let node_cypher = format!(
        "MATCH (e:Entity)
         WHERE {where_clause}
         OPTIONAL MATCH (e)-[r:RELATES]-(other:Entity)
         WHERE other.tenant_id = $tenant_id
         WITH e, count(r) AS degree
         ORDER BY degree DESC, e.name ASC
         LIMIT $limit
         RETURN e.name AS name,
                COALESCE(e.type, 'Concept') AS type,
                COALESCE(e.description, '') AS description,
                COALESCE(e.aliases, []) AS aliases,
                COALESCE(e.attributes_json, '') AS attributes_json,
                COALESCE(e.source, '') AS source,
                degree"
    );
    let node_rows = state
        .neo4j
        .query_for_tenant(tenant_id, &node_cypher, params)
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
            "degree": row.get("degree").cloned().unwrap_or(json!(0)),
            "attributes": Value::Object(parse_attributes_json(row)),
        });
        if item.get("degree") == Some(&Value::Null) {
            item["degree"] = json!(0);
        }
        nodes.push(item);
    }

    let mut edges: Vec<Value> = Vec::new();
    if !node_names.is_empty() {
        let edge_cypher = "MATCH (a:Entity)-[r:RELATES]->(b:Entity)
             WHERE (a.tenant_id = $tenant_id) AND (b.tenant_id = $tenant_id)
               AND a.name IN $names AND b.name IN $names
             RETURN a.name AS source,
                    b.name AS target,
                    r.type AS relation,
                    COALESCE(r.description, '') AS description,
                    COALESCE(r.confidence, 0.85) AS confidence
             LIMIT $edge_limit";
        let edge_params = json!({
            "tenant_id": tenant_id,
            "names": node_names,
            "edge_limit": safe_limit * 8,
        });
        let edge_rows = state
            .neo4j
            .query_for_tenant(tenant_id, edge_cypher, edge_params)
            .await?;
        for row in &edge_rows {
            if let (Some(src), Some(tgt)) =
                (non_empty_str(row, "source"), non_empty_str(row, "target"))
            {
                edges.push(json!({
                    "source": src,
                    "target": tgt,
                    "relation": row.get("relation").cloned().unwrap_or(Value::Null),
                    "description": clean_str(row, "description"),
                    "confidence": confidence_or_default(row, 0.85),
                }));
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
pub async fn list_sources(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    if !neo4j_available(state).await {
        return Ok(json!({ "neo4j_available": false, "sources": [] }));
    }
    let cypher = "MATCH (e:Entity)
         WHERE e.tenant_id = $tenant_id
         WITH COALESCE(e.source, 'unknown') AS source, count(e) AS entity_count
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

/// Delete relations and orphan entities belonging to `source` for `tenant_id` (`DELETE /graph/documents/{source}`).
pub async fn delete_source(state: &AppState, tenant_id: &str, source: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    require_neo4j_configured(state)?;
    let statements = vec![
        Statement::new(
            "MATCH (a:Entity)-[r:RELATES]->(:Entity)
             WHERE a.tenant_id = $tenant_id AND r.source = $source
             DELETE r
             RETURN count(r) AS deleted_relations",
            json!({ "source": source }),
        ),
        Statement::new(
            "MATCH (e:Entity)
             WHERE e.tenant_id = $tenant_id AND e.source = $source
               AND NOT EXISTS { MATCH (e)-[:RELATES]-() }
             DETACH DELETE e
             RETURN count(e) AS deleted_entities",
            json!({ "source": source }),
        ),
    ];
    let results = state.neo4j.run_for_tenant(tenant_id, &statements).await?;
    let deleted_relations =
        row_count_i64(results.first().and_then(|r| r.first()), "deleted_relations");
    let deleted_entities =
        row_count_i64(results.get(1).and_then(|r| r.first()), "deleted_entities");
    Ok(json!({
        "source": source,
        "deleted_entities": deleted_entities,
        "deleted_relations": deleted_relations,
    }))
}

/// Clear every entity and relation belonging to `tenant_id` (`DELETE /graph`).
pub async fn clear_tenant_graph(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    require_neo4j_configured(state)?;
    let statement = Statement::new(
        "MATCH (e:Entity {tenant_id: $tenant_id})
         WITH count(e) AS cnt
         MATCH (n:Entity {tenant_id: $tenant_id})
         DETACH DELETE n
         RETURN cnt AS deleted_entities",
        json!({}),
    );
    let rows = state
        .neo4j
        .query_for_tenant(tenant_id, &statement.cypher, statement.parameters)
        .await?;
    let deleted = row_count_i64(rows.first(), "deleted_entities");
    Ok(json!({
        "tenant_id": tenant_id,
        "deleted_entities": deleted,
    }))
}

/// Tenant graph statistics (`GET /graph/stats`), with offline fallback and 502 on query errors.
pub async fn get_stats(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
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
