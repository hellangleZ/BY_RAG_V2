//! One-click migration of legacy Graphiti (`group_id` / `RELATES_TO`) data (`GraphQuerier.migrate_legacy_graphiti_data`).

use serde_json::{json, Value};

use crate::auth::Principal;
use crate::error::{ApiError, ApiResult};
use crate::graph::neo4j::Statement;
use crate::graph::ontology_prompt::write_normalized_to_neo4j;
use crate::ontology::{load_tenant_ontology, NormalizedEntity, NormalizedRelation, Ontology};
use crate::state::AppState;
use crate::util::validate_tenant_id;

/// Build `raw_entities` from legacy node rows (`labels` fallback, `type` fallback, `Concept` default).
pub fn legacy_raw_entities(legacy_nodes: &[Value]) -> Vec<Value> {
    legacy_nodes
        .iter()
        .map(|node| {
            let name = node.get("name").and_then(Value::as_str).unwrap_or_default();
            let existing_type = node
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string();
            let non_generic: Vec<&str> = node
                .get("labels")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter(|label| *label != "Entity")
                .collect();
            let raw_type = if !existing_type.is_empty() {
                existing_type
            } else if let Some(first_label) = non_generic.first() {
                (*first_label).to_string()
            } else {
                "Concept".to_string()
            };
            let description = node
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("");
            json!({
                "name": name,
                "type": raw_type,
                "description": description,
            })
        })
        .collect()
}

fn read_legacy_statements(group_id: &str) -> Vec<Statement> {
    vec![
        Statement::new(
            "MATCH (e:Entity)
             WHERE e.tenant_id IS NULL
               AND COALESCE(e.group_id, '') = $group_id
               AND e.name IS NOT NULL
             RETURN e.name AS name,
                    COALESCE(e.type, '') AS type,
                    COALESCE(e.labels, []) AS labels,
                    COALESCE(e.summary, e.description, '') AS description",
            json!({ "group_id": group_id }),
        ),
        Statement::new(
            "MATCH (a:Entity)-[r:RELATES_TO|RELATES]->(b:Entity)
             WHERE a.tenant_id IS NULL AND b.tenant_id IS NULL
               AND COALESCE(a.group_id, '') = $group_id
               AND COALESCE(b.group_id, '') = $group_id
               AND a.name IS NOT NULL AND b.name IS NOT NULL
             RETURN a.name AS source,
                    b.name AS target,
                    COALESCE(r.name, r.type, 'RELATED_TO') AS relation,
                    COALESCE(r.fact, r.description, '') AS description",
            json!({ "group_id": group_id }),
        ),
    ]
}

fn build_source_label(from_group_id: &str) -> String {
    let suffix = if from_group_id.is_empty() {
        "default"
    } else {
        from_group_id
    };
    format!("legacy_graphiti:{suffix}")
}

/// Normalize legacy rows and upsert them into the caller's tenant (pure write side, separated for tests).
pub async fn write_migrated(
    state: &AppState,
    tenant_id: &str,
    from_group_id: &str,
    ontology: &Ontology,
    norm_entities: &[NormalizedEntity],
    norm_relations: &[NormalizedRelation],
    warnings: &[String],
) -> ApiResult<Value> {
    let source = build_source_label(from_group_id);
    let (ent_cnt, rel_cnt) = write_normalized_to_neo4j(
        state,
        tenant_id,
        &source,
        ontology,
        norm_entities,
        norm_relations,
    )
    .await?;
    Ok(json!({
        "migrated_entities": ent_cnt,
        "migrated_relations": rel_cnt,
        "from_group_id": from_group_id,
        "ontology_warnings": warnings.iter().take(20).cloned().collect::<Vec<_>>(),
        "message": format!("成功从旧 Graphiti (group_id='{from_group_id}') 迁移 {ent_cnt} 个实体、{rel_cnt} 条关系。"),
    }))
}

/// Client-safe error message when legacy migration authorization fails.
pub const LEGACY_MIGRATION_FORBIDDEN_MESSAGE: &str =
    "Legacy graph migration requires administrator privileges (BYRAG_ADMIN_USERS).";

fn env_truthy(raw: Option<String>) -> bool {
    raw.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Pure admin-gate decision over `BYRAG_ADMIN_USERS` / `BYRAG_ALLOW_LEGACY_MIGRATION` values.
///
/// - `BYRAG_ADMIN_USERS` is a comma-separated list of usernames; `"*"` allows any user
///   (explicit opt-in used by test harnesses).
/// - `BYRAG_ALLOW_LEGACY_MIGRATION` (`1`/`true`/`yes`/`on`) explicitly enables legacy
///   migration for all callers on dedicated legacy-import deployments.
/// - When neither is configured, nobody is authorized (safe default: cross-tenant
///   `tenant_id IS NULL` reads are never exposed to ordinary tenants).
pub fn is_legacy_migration_allowed(
    username: &str,
    admin_users: Option<&str>,
    allow_all: Option<&str>,
) -> bool {
    if env_truthy(allow_all.map(str::to_string)) {
        return true;
    }
    let Some(list) = admin_users.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    list.split(',').map(str::trim).any(|entry| {
        !entry.is_empty() && (entry == "*" || (!username.is_empty() && entry == username))
    })
}

/// Authorize a `/graph/migrate-legacy` caller using configured `CompatConfig` (from env or lookup).
pub fn require_legacy_migration_admin(state: &AppState, principal: &Principal) -> ApiResult<()> {
    let env_admin = std::env::var("BYRAG_ADMIN_USERS").ok();
    let admin_ref: Option<&str> = if !state.config.compat.admin_users.trim().is_empty() {
        Some(state.config.compat.admin_users.as_str())
    } else {
        env_admin.as_deref()
    };
    let env_allow = std::env::var("BYRAG_ALLOW_LEGACY_MIGRATION").ok();
    let allow_ref: Option<&str> = if state.config.compat.allow_legacy_migration {
        Some("1")
    } else {
        env_allow.as_deref()
    };
    let admin_users = admin_ref;
    let allow_all_str = allow_ref;
    if is_legacy_migration_allowed(&principal.username, admin_users, allow_all_str) {
        Ok(())
    } else {
        Err(ApiError::forbidden(LEGACY_MIGRATION_FORBIDDEN_MESSAGE))
    }
}

/// Migrate legacy Graphiti data filtered by `from_group_id` into `tenant_id`.
pub async fn migrate_legacy_graphiti_data(
    state: &AppState,
    tenant_id: &str,
    from_group_id: &str,
) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        ));
    }
    let ontology = load_tenant_ontology(state, tenant_id);
    let legacy_reads = read_legacy_statements(from_group_id);
    let mut read_results = state.neo4j.run(&legacy_reads).await?;
    read_results.resize(2, Vec::new());
    let legacy_nodes = &read_results[0];
    let legacy_edges = &read_results[1];

    if legacy_nodes.is_empty() && legacy_edges.is_empty() {
        return Ok(json!({
            "migrated_entities": 0,
            "migrated_relations": 0,
            "from_group_id": from_group_id,
            "message": format!("未在 Neo4j 中发现 group_id='{from_group_id}' 的旧 Graphiti 数据。"),
        }));
    }

    let raw_entities = legacy_raw_entities(legacy_nodes);
    let (norm_entities, norm_relations, warnings) =
        ontology.validate_and_normalize(&raw_entities, legacy_edges);
    write_migrated(
        state,
        tenant_id,
        from_group_id,
        &ontology,
        &norm_entities,
        &norm_relations,
        &warnings,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_entity_type_prefers_type_then_labels_then_concept() {
        let nodes = vec![
            json!({"name": "A", "type": "Person", "labels": ["Entity", "Concept"]}),
            json!({"name": "B", "type": " ", "labels": ["Entity", "Character"]}),
            json!({"name": "C", "type": "", "labels": ["Entity"]}),
        ];
        let raw = legacy_raw_entities(&nodes);
        assert_eq!(raw[0]["type"], "Person");
        assert_eq!(raw[1]["type"], "Character");
        assert_eq!(raw[2]["type"], "Concept");
    }

    #[test]
    fn source_label_uses_default_for_empty_group() {
        assert_eq!(build_source_label(""), "legacy_graphiti:default");
        assert_eq!(build_source_label("g1"), "legacy_graphiti:g1");
    }

    #[test]
    fn read_statements_filter_null_tenant_and_group_id_param() {
        let stmts = read_legacy_statements("grp");
        assert_eq!(stmts[0].parameters["group_id"], "grp");
        assert!(stmts[0].cypher.contains("e.tenant_id IS NULL"));
        assert!(stmts[1].cypher.contains("RELATES_TO|RELATES"));
        assert!(stmts[1]
            .cypher
            .contains("COALESCE(a.group_id, '') = $group_id"));
    }

    #[test]
    fn legacy_admin_gate_defaults_deny_and_honours_allowlists() {
        assert!(!is_legacy_migration_allowed("alice", None, None));
        assert!(!is_legacy_migration_allowed("alice", Some(""), None));
        assert!(!is_legacy_migration_allowed("alice", Some("bob, carol"), None));
        assert!(is_legacy_migration_allowed("bob", Some("alice, bob"), None));
        assert!(is_legacy_migration_allowed("anyone", Some("*"), None));
        assert!(is_legacy_migration_allowed("anyone", None, Some("1")));
        assert!(is_legacy_migration_allowed("anyone", None, Some("TRUE")));
        assert!(!is_legacy_migration_allowed("anyone", None, Some("0")));
        assert!(!is_legacy_migration_allowed("", Some("bob"), None));
    }
}
