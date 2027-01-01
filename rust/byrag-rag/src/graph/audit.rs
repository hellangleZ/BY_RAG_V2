//! Ontology compliance audit (`GraphQuerier.audit_ontology`).

use std::collections::{HashMap, HashSet};

use serde_json::{json, Map, Value};

use crate::error::{ApiError, ApiResult};
use crate::graph::neo4j::Statement;
use crate::ontology::{load_tenant_ontology, Ontology};
use crate::state::AppState;
use crate::util::validate_tenant_id;

/// Maximum number of constraint violation records returned.
pub const MAX_CONSTRAINT_VIOLATIONS: usize = 30;

/// Pure audit over entity-type count rows and relation rows (exact Python `audit_ontology` scoring).
pub fn audit_rows(ontology: &Ontology, ent_rows: &[Value], rel_rows: &[Value]) -> Value {
    let known_entity_types: HashSet<&str> = ontology
        .entity_types
        .iter()
        .map(|et| et.name.as_str())
        .collect();
    let rel_defs: HashMap<&str, _> = ontology
        .relation_types
        .iter()
        .map(|rt| (rt.name.as_str(), rt))
        .collect();

    let mut total_entities: i64 = 0;
    let mut unmodeled_entity_types: Map<String, Value> = Map::new();
    for row in ent_rows {
        let count = row.get("cnt").and_then(Value::as_i64).unwrap_or(0);
        let entity_type = row
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("Unknown")
            .to_string();
        total_entities += count;
        if !known_entity_types.contains(entity_type.as_str()) {
            unmodeled_entity_types.insert(entity_type, json!(count));
        }
    }
    let unmodeled_ent_sum: i64 = unmodeled_entity_types
        .values()
        .filter_map(Value::as_i64)
        .sum();
    let compliant_entities = total_entities - unmodeled_ent_sum;

    let total_relations = rel_rows.len() as i64;
    let mut unmodeled_relation_types: Map<String, Value> = Map::new();
    let mut constraint_violations: Vec<Value> = Vec::new();
    let mut compliant_relations: i64 = 0;

    for row in rel_rows {
        let relation = row
            .get("relation")
            .and_then(Value::as_str)
            .unwrap_or("Unknown")
            .to_string();
        let Some(rdef) = rel_defs.get(relation.as_str()) else {
            let entry = unmodeled_relation_types
                .entry(relation)
                .or_insert_with(|| json!(0));
            *entry = json!(entry.as_i64().unwrap_or(0) + 1);
            continue;
        };
        let source_type = row
            .get("source_type")
            .and_then(Value::as_str)
            .unwrap_or("Unknown");
        let target_type = row
            .get("target_type")
            .and_then(Value::as_str)
            .unwrap_or("Unknown");
        let domain_bad = !rdef.source_types.is_empty()
            && !rdef
                .source_types
                .iter()
                .any(|allowed| allowed == source_type);
        let range_bad = !rdef.target_types.is_empty()
            && !rdef
                .target_types
                .iter()
                .any(|allowed| allowed == target_type);
        if domain_bad || range_bad {
            if constraint_violations.len() < MAX_CONSTRAINT_VIOLATIONS {
                constraint_violations.push(json!({
                    "source": row.get("source").cloned().unwrap_or(Value::Null),
                    "source_type": source_type,
                    "relation": relation,
                    "target": row.get("target").cloned().unwrap_or(Value::Null),
                    "target_type": target_type,
                    "expected_source_types": rdef.source_types,
                    "expected_target_types": rdef.target_types,
                }));
            }
        } else {
            compliant_relations += 1;
        }
    }

    let total_items = total_entities + total_relations;
    let score = if total_items > 0 {
        let raw = ((compliant_entities + compliant_relations) as f64 / total_items as f64) * 100.0;
        (raw * 10.0).round() / 10.0
    } else {
        100.0
    };

    json!({
        "ontology_name": ontology.name,
        "ontology_version": ontology.version,
        "compliance_score": score,
        "total_entities": total_entities,
        "compliant_entities": compliant_entities,
        "total_relations": total_relations,
        "compliant_relations": compliant_relations,
        "unmodeled_entity_types": unmodeled_entity_types,
        "unmodeled_relation_types": unmodeled_relation_types,
        "constraint_violations": constraint_violations,
    })
}

/// Audit the tenant's Neo4j graph against its active ontology.
pub async fn audit_ontology(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        ));
    }
    if !state.neo4j.is_reachable().await {
        return Err(ApiError::unavailable(
            "Neo4j is unavailable (connection probe failed)",
        ));
    }
    let ontology = load_tenant_ontology(state, tenant_id);
    let statements = vec![
        Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN COALESCE(e.type, 'Unknown') AS type, count(e) AS cnt",
            json!({}),
        ),
        Statement::new(
            "MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) \
             RETURN a.name AS source, COALESCE(a.type, 'Unknown') AS source_type, \
                    COALESCE(r.type, 'Unknown') AS relation, \
                    b.name AS target, COALESCE(b.type, 'Unknown') AS target_type",
            json!({}),
        ),
    ];
    let mut results = state
        .neo4j
        .run_for_tenant(tenant_id, &statements)
        .await
        .map_err(|err| match err {
            ApiError::ServiceUnavailable(_) => ApiError::unavailable("Neo4j is unavailable"),
            other => other,
        })?;
    results.resize(2, Vec::new());
    Ok(audit_rows(&ontology, &results[0], &results[1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ontology::get_preset_ontology;

    #[test]
    fn audit_fixture_matches_python_test() {
        let ont = get_preset_ontology("literature").unwrap();
        let ent_rows = vec![
            json!({"type": "Character", "cnt": 2}),
            json!({"type": "AlienType", "cnt": 1}),
        ];
        let rel_rows = vec![
            json!({"source": "田小娥", "source_type": "Character", "relation": "SPOUSE_OR_LOVER", "target": "黑娃", "target_type": "Character"}),
            json!({"source": "白鹿村", "source_type": "Place", "relation": "SPOUSE_OR_LOVER", "target": "黑娃", "target_type": "Character"}),
            json!({"source": "田小娥", "source_type": "Character", "relation": "WEIRD_REL", "target": "黑娃", "target_type": "Character"}),
        ];
        let report = audit_rows(&ont, &ent_rows, &rel_rows);
        assert_eq!(report["unmodeled_entity_types"], json!({"AlienType": 1}));
        assert_eq!(report["unmodeled_relation_types"], json!({"WEIRD_REL": 1}));
        assert_eq!(report["constraint_violations"].as_array().unwrap().len(), 1);
        assert_eq!(report["compliance_score"], 50.0);
        assert_eq!(report["ontology_name"], "literature");
        assert_eq!(report["total_entities"], 3);
        assert_eq!(report["compliant_entities"], 2);
        assert_eq!(report["total_relations"], 3);
        assert_eq!(report["compliant_relations"], 1);
        assert_eq!(
            report["constraint_violations"][0]["expected_source_types"],
            json!(["Character"])
        );
    }

    #[test]
    fn audit_empty_graph_scores_100_and_caps_violations() {
        let ont = get_preset_ontology("general").unwrap();
        let empty = audit_rows(&ont, &[], &[]);
        assert_eq!(empty["compliance_score"], 100.0);
        assert_eq!(empty["total_entities"], 0);

        let rel_rows: Vec<Value> = (0..40)
            .map(|i| {
                json!({
                    "source": format!("E{i}"), "source_type": "Location",
                    "relation": "BELONGS_TO",
                    "target": format!("T{i}"), "target_type": "Concept"
                })
            })
            .collect();
        let report = audit_rows(&ont, &[], &rel_rows);
        assert_eq!(
            report["constraint_violations"].as_array().unwrap().len(),
            MAX_CONSTRAINT_VIOLATIONS
        );
        assert_eq!(report["compliant_relations"], 0);
    }
}
