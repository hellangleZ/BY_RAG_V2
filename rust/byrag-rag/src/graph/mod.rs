//! Knowledge-graph model, queries and context extraction.
//!
//! Graph shape (shared with the Python `graph_builder`):
//!
//! ```text
//! (:Entity {tenant_id, name, type, description, aliases, attributes_json,
//!           source, sources, ontology, created_at})
//!   -[:RELATES {tenant_id, type, description, confidence, source, ontology, created_at}]->
//! (:Entity)
//! ```
//!
//! Every Cypher statement filters on `tenant_id` for both endpoints.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::GraphConfig;
use crate::error::{ApiError, ApiResult};
/// Ontology compliance audit over the tenant graph.
pub mod audit;
/// Text extraction for `/graph/build-file` uploads (txt/md/csv/pdf/docx).
pub mod build_file_extract;
/// Bilingual entity similarity, dedup scan, confirmation and atomic merge.
pub mod dedup;
/// Server-side storage and validation for dedup preview/apply drafts.
pub mod dedup_review;
/// Batch LLM arbitration and read-only preview proposals.
pub mod dedup_arbitration;
/// Source-level evidence projections (`graph_store.py` pure evidence model).
pub mod evidence;
pub mod extract;
/// Transactional `ByragGraph` persistence, chunk evidence writes, dismiss, undo history.
pub mod graph_store;
/// Chunk evidence writes, alias dismiss, and source lifecycle operations.
pub mod graph_ops;
/// Graph governance: neighborhoods, visualization payload, sources, clear, stats.
pub mod govern;
/// One-click migration of legacy Graphiti (`group_id` / `RELATES_TO`) data.
pub mod migrate;

/// Atomic entity merge in a single Neo4j transaction.
pub mod merge;
/// Legacy guarded-Cypher merge statements kept for direct callers.
pub mod merge_legacy;
/// Merge projection planning and undo archive builders.
pub mod merge_archive;
/// Reviewed batch merge/dismiss apply and LIFO undo.
pub mod merge_batch;
/// Cypher statement builders for atomic merge write/pre-check batches.
pub mod merge_cypher;
pub mod neo4j;
/// Ontology-guided graph building (prompt construction, normalization, upsert).
pub mod ontology_prompt;

/// Built-in Ontology preset literal tables.
pub mod ontology_presets;

/// Ontology entity & relation validation and normalization.
pub mod ontology_validate;

use crate::graph::neo4j::{Neo4jClient, Statement};
use crate::util::validate_tenant_id;

/// Default entity type when none was extracted.
pub const DEFAULT_ENTITY_TYPE: &str = "Concept";
/// Default relation confidence.
pub const DEFAULT_CONFIDENCE: f64 = 0.85;
/// Longest entity name accepted.
pub const MAX_NAME_CHARS: usize = 256;
/// Maximum neighbourhood rows returned by `neighbors_statement`.
pub const NEIGHBORS_MAX_ROWS: usize = 1000;
/// Maximum neighbourhood neighbours collected before scope expansion.
pub const NEIGHBORS_MAX_SCOPE: usize = 500;

const ENTITY_RETURN: &str = "e.name AS name, COALESCE(e.type, 'Concept') AS type, \
     COALESCE(e.description, '') AS description, COALESCE(e.aliases, []) AS aliases, \
     COALESCE(e.attributes_json, '') AS attributes_json";

/// A graph entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    /// Canonical name.
    pub name: String,
    /// Entity type.
    #[serde(rename = "type")]
    pub entity_type: String,
    /// Free-text description.
    pub description: String,
    /// Alternative names.
    pub aliases: Vec<String>,
    /// Parsed `attributes_json`.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub attributes: Value,
}

/// A relation between two entities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relation {
    /// Source entity name.
    pub source: String,
    /// Relation type.
    pub relation: String,
    /// Target entity name.
    pub target: String,
    /// Free-text description.
    pub description: String,
    /// Confidence in `0..=1`.
    pub confidence: f64,
}

fn as_string(value: &Value, key: &str) -> String {
    value.get(key).and_then(Value::as_str).unwrap_or_default().to_string()
}

fn as_f64(value: &Value, key: &str, default: f64) -> f64 {
    value
        .get(key)
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite())
        .unwrap_or(default)
}

fn as_aliases(value: &Value) -> Vec<String> {
    value
        .get("aliases")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Parse an entity row returned by [`ENTITY_RETURN`].
pub fn entity_from_row(row: &Value) -> Option<Entity> {
    let name = row.get("name").and_then(Value::as_str).filter(|name| !name.is_empty())?;
    let attributes = row
        .get("attributes_json")
        .and_then(Value::as_str)
        .filter(|raw| !raw.is_empty())
        .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
        .unwrap_or(Value::Null);
    let entity_type = row
        .get("type")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .unwrap_or(DEFAULT_ENTITY_TYPE);
    Some(Entity {
        name: name.to_string(),
        entity_type: entity_type.to_string(),
        description: as_string(row, "description"),
        aliases: as_aliases(row),
        attributes,
    })
}

/// Parse a relation row (`source`, `relation`/`type`, `target`).
pub fn relation_from_row(row: &Value) -> Option<Relation> {
    let source = row.get("source").and_then(Value::as_str).filter(|v| !v.is_empty())?;
    let target = row.get("target").and_then(Value::as_str).filter(|v| !v.is_empty())?;
    let relation = row
        .get("relation")
        .or_else(|| row.get("type"))
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())?;
    let description = row
        .get("description")
        .or_else(|| row.get("rel_desc"))
        .or_else(|| row.get("desc"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    Some(Relation {
        source: source.to_string(),
        relation: relation.to_string(),
        target: target.to_string(),
        description,
        confidence: as_f64(row, "confidence", DEFAULT_CONFIDENCE).clamp(0.0, 1.0),
    })
}

/// Validate an entity name used in a path parameter or query string.
pub fn validate_name(name: &str) -> ApiResult<()> {
    if name.trim().is_empty() {
        return Err(ApiError::unprocessable("Entity name must not be blank"));
    }
    if name.chars().count() > MAX_NAME_CHARS {
        return Err(ApiError::unprocessable(format!(
            "Entity name must be at most {MAX_NAME_CHARS} characters"
        )));
    }
    Ok(())
}

/// Cypher: entities whose name, aliases or description contain `keyword` (ranked like Python `search_entities`).
pub fn search_statement(keyword: &str, limit: usize) -> ApiResult<Statement> {
    validate_name(keyword)?;
    Ok(Statement::new(
        format!(
            "MATCH (e:Entity)
             WHERE e.tenant_id = $tenant_id
               AND (
                 toLower(e.name) CONTAINS toLower($keyword)
                 OR toLower(COALESCE(e.description, '')) CONTAINS toLower($keyword)
                 OR ANY(a IN COALESCE(e.aliases, []) WHERE toLower(a) CONTAINS toLower($keyword))
               )
             WITH e,
                  CASE
                      WHEN toLower(e.name) = toLower($keyword) THEN 0
                      WHEN toLower(e.name) STARTS WITH toLower($keyword) THEN 1
                      WHEN toLower(e.name) CONTAINS toLower($keyword) THEN 2
                      WHEN ANY(a IN COALESCE(e.aliases, []) WHERE toLower(a) CONTAINS toLower($keyword)) THEN 3
                      ELSE 4
                  END AS match_rank
             ORDER BY match_rank ASC, size(e.name) ASC, e.name ASC
             RETURN {ENTITY_RETURN}
             LIMIT $limit"
        ),
        json!({ "keyword": keyword, "limit": limit.clamp(1, 200) }),
    ))
}

/// Cypher: incoming and outgoing relations of one entity (at most 500 of each).
pub fn relations_statement(name: &str) -> ApiResult<Statement> {
    validate_name(name)?;
    Ok(Statement::new(
        "CALL {
             MATCH (e:Entity {tenant_id: $tenant_id, name: $name})-[r:RELATES]->(other:Entity)
             WHERE other.tenant_id = $tenant_id AND r.tenant_id = $tenant_id
             RETURN e.name AS source, r.type AS relation, other.name AS target,
                    COALESCE(r.description, '') AS description,
                    COALESCE(r.confidence, 0.85) AS confidence,
                    COALESCE(other.type, 'Concept') AS target_type,
                    'target_type' AS endpoint_kind
             LIMIT 500
             UNION ALL
             MATCH (other:Entity)-[r:RELATES]->(e:Entity {tenant_id: $tenant_id, name: $name})
             WHERE other.tenant_id = $tenant_id AND r.tenant_id = $tenant_id
             RETURN other.name AS source, r.type AS relation, e.name AS target,
                    COALESCE(r.description, '') AS description,
                    COALESCE(r.confidence, 0.85) AS confidence,
                    COALESCE(other.type, 'Concept') AS target_type,
                    'source_type' AS endpoint_kind
             LIMIT 500
         }
         RETURN source, relation, target, description, confidence, target_type, endpoint_kind
         LIMIT 1000",
        json!({ "name": name }),
    ))
}

/// Cypher: shortest path between two entities, up to `max_depth` hops.
pub fn path_statement(from: &str, to: &str, max_depth: u32) -> ApiResult<Statement> {
    validate_name(from)?;
    validate_name(to)?;
    let depth = max_depth.clamp(1, 6);
    Ok(Statement::new(
        format!(
            "MATCH (a:Entity {{tenant_id: $tenant_id, name: $from_name}})
             WITH a
             MATCH (b:Entity {{tenant_id: $tenant_id, name: $to_name}})
             WHERE b.tenant_id = $tenant_id
             MATCH path = shortestPath((a)-[:RELATES*1..{depth}]-(b))
             WHERE ALL(n IN nodes(path) WHERE n.tenant_id = $tenant_id)
               AND ALL(r IN relationships(path) WHERE r.tenant_id = $tenant_id)
             RETURN [n IN nodes(path) | {{name: n.name, type: COALESCE(n.type, 'Concept')}}] AS nodes,
                    [r IN relationships(path) | {{type: r.type, relation: r.type,
                                                  source: startNode(r).name, target: endNode(r).name,
                                                  desc: COALESCE(r.description, ''), description: COALESCE(r.description, ''),
                                                  confidence: COALESCE(r.confidence, 0.85)}}] AS relations
             LIMIT 1"
        ),
        json!({ "from_name": from, "to_name": to }),
    ))
}

/// Cypher: the neighbourhood of one entity within `depth` hops.
///
/// Every node and relationship on every traversal path must belong to `$tenant_id`
/// (`ALL(... nodes(p))` and `ALL(... relationships(p))`), so neither a foreign
/// intermediate node nor a cross-tenant edge can bridge into foreign data.
/// Neighbour count is bounded before the scope expansion and output rows are capped.
pub fn neighbors_statement(name: &str, depth: u32) -> ApiResult<Statement> {
    validate_name(name)?;
    let depth = depth.clamp(1, 4);
    Ok(Statement::new(
        format!(
            "MATCH (center:Entity {{tenant_id: $tenant_id, name: $name}})
             CALL {{
                 WITH center
                 OPTIONAL MATCH p = (center)-[:RELATES*1..{depth}]-(neighbor:Entity)
                 WHERE ALL(n IN nodes(p) WHERE n.tenant_id = $tenant_id)
                   AND ALL(rel IN relationships(p) WHERE rel.tenant_id = $tenant_id)
                 RETURN neighbor AS neighbor
                 LIMIT {NEIGHBORS_MAX_SCOPE}
             }}
             WITH center, collect(DISTINCT neighbor) AS neighbors
             WITH center, [center] + neighbors AS scope
             UNWIND scope AS node
             WITH center, collect(DISTINCT node) AS scope
             UNWIND scope AS n
             OPTIONAL MATCH (n)-[r:RELATES]->(m:Entity)
             WHERE m IN scope AND n.tenant_id = $tenant_id AND m.tenant_id = $tenant_id AND r.tenant_id = $tenant_id
             RETURN n.name AS source, COALESCE(n.type, 'Concept') AS source_type,
                    COALESCE(n.description, '') AS source_desc, COALESCE(n.aliases, []) AS source_aliases,
                    COALESCE(n.attributes_json, '') AS source_attrs, COALESCE(n.source, '') AS source_src,
                    r.type AS relation, COALESCE(r.description, '') AS description,
                    COALESCE(r.confidence, 0.85) AS confidence,
                    m.name AS target, COALESCE(m.type, 'Concept') AS target_type,
                    COALESCE(m.description, '') AS target_desc, COALESCE(m.aliases, []) AS target_aliases,
                    COALESCE(m.attributes_json, '') AS target_attrs, COALESCE(m.source, '') AS target_src,
                    center.name AS center_name, COALESCE(center.type, 'Concept') AS center_type,
                    COALESCE(center.description, '') AS center_desc, COALESCE(center.aliases, []) AS center_aliases
             LIMIT {NEIGHBORS_MAX_ROWS}"
        ),
        json!({ "name": name }),
    ))
}

/// Cypher: tenant statistics (entities, relations, entity types).
pub fn stats_statements() -> Vec<Statement> {
    vec![
        Statement::new(
            "MATCH (e:Entity) WHERE e.tenant_id = $tenant_id RETURN count(e) AS cnt",
            json!({}),
        ),
        Statement::new(
            "MATCH (a:Entity)-[r:RELATES]->(b:Entity)
             WHERE a.tenant_id = $tenant_id AND b.tenant_id = $tenant_id AND r.tenant_id = $tenant_id
             RETURN count(r) AS cnt",
            json!({}),
        ),
        Statement::new(
            "MATCH (e:Entity) WHERE e.tenant_id = $tenant_id
             RETURN COALESCE(e.type, 'Concept') AS type, count(*) AS cnt ORDER BY cnt DESC LIMIT 100",
            json!({}),
        ),
    ]
}

/// Cypher: upsert entities (MERGE on `(tenant_id, name)`).
pub fn upsert_entities_statement(entities: &[Entity], source: &str) -> ApiResult<Statement> {
    let rows: Vec<Value> = entities
        .iter()
        .map(|entity| {
            json!({
                "name": entity.name,
                "type": entity.entity_type,
                "description": entity.description,
                "aliases": entity.aliases,
                "attributes_json": if entity.attributes.is_null() {
                    String::new()
                } else {
                    entity.attributes.to_string()
                },
            })
        })
        .collect();
    Ok(Statement::new(
        "UNWIND $entities AS ent
         MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})
         ON CREATE SET
           e.type = ent.type,
           e.description = ent.description,
           e.aliases = ent.aliases,
           e.attributes_json = ent.attributes_json,
           e.source = $source,
           e.sources = [$source],
           e.ontology = 'general:2.0',
           e.created_at = datetime()
         ON MATCH SET
           e.type = COALESCE(ent.type, e.type),
           e.description = CASE
             WHEN e.description IS NULL OR e.description = '' THEN ent.description
             ELSE e.description END,
           e.aliases = reduce(acc = COALESCE(e.aliases, []), a IN ent.aliases |
             CASE WHEN a IN acc THEN acc ELSE acc + a END),
           e.sources = CASE
             WHEN $source IN COALESCE(e.sources, []) THEN COALESCE(e.sources, [$source])
             ELSE COALESCE(e.sources, []) + $source END,
           e.ontology = 'general:2.0'",
        json!({ "entities": rows, "source": source }),
    ))
}

/// Cypher: upsert relations (MERGE on `(tenant_id, type)` between the two entities).
pub fn upsert_relations_statement(relations: &[Relation], source: &str) -> ApiResult<Statement> {
    let rows: Vec<Value> = relations
        .iter()
        .map(|relation| {
            json!({
                "source": relation.source,
                "target": relation.target,
                "relation": relation.relation,
                "description": relation.description,
                "confidence": relation.confidence,
            })
        })
        .collect();
    Ok(Statement::new(
        "UNWIND $relations AS rel
         MERGE (a:Entity {tenant_id: $tenant_id, name: rel.source})
         ON CREATE SET a.type = 'Concept', a.description = '', a.aliases = [], a.source = $source,
                       a.sources = [$source], a.ontology = 'general:2.0', a.created_at = datetime()
         MERGE (b:Entity {tenant_id: $tenant_id, name: rel.target})
         ON CREATE SET b.type = 'Concept', b.description = '', b.aliases = [], b.source = $source,
                       b.sources = [$source], b.ontology = 'general:2.0', b.created_at = datetime()
         MERGE (a)-[r:RELATES {tenant_id: $tenant_id, type: rel.relation}]->(b)
         ON CREATE SET
           r.description = rel.description,
           r.confidence = rel.confidence,
           r.source = $source,
           r.ontology = 'general:2.0',
           r.created_at = datetime()
         ON MATCH SET
           r.confidence = CASE
             WHEN rel.confidence > COALESCE(r.confidence, 0.0) THEN rel.confidence
             ELSE COALESCE(r.confidence, rel.confidence) END,
           r.description = CASE
             WHEN r.description IS NULL OR r.description = '' THEN rel.description
             ELSE r.description END",
        json!({ "relations": rows, "source": source }),
    ))
}


/// Graph context for one question.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GraphContext {
    /// Seed entities found in the question.
    pub entities: Vec<Entity>,
    /// Relations collected around the seeds.
    pub relations: Vec<Relation>,
    /// Human-readable summary handed to the LLM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl GraphContext {
    /// `true` when nothing was found.
    pub fn is_empty(&self) -> bool {
        self.entities.is_empty() && self.relations.is_empty()
    }
}

/// Deduplicate entities by name, keeping the first occurrence.
pub fn dedupe_entities(entities: Vec<Entity>) -> Vec<Entity> {
    let mut seen = HashSet::new();
    entities
        .into_iter()
        .filter(|entity| seen.insert(entity.name.clone()))
        .collect()
}

/// Deduplicate relations by `(source, relation, target)`, keeping the first occurrence.
pub fn dedupe_relations(relations: Vec<Relation>) -> Vec<Relation> {
    let mut seen = HashSet::new();
    relations
        .into_iter()
        .filter(|relation| seen.insert((relation.source.clone(), relation.relation.clone(), relation.target.clone())))
        .collect()
}

/// Render the summary: `相关实体` then `相关关系`, bounded by `max_relations` and `max_chars`.
pub fn summarize(entities: &[Entity], relations: &[Relation], config: &GraphConfig) -> Option<String> {
    let mut summary = String::new();
    if !entities.is_empty() {
        summary.push_str("相关实体：\n");
        for entity in entities.iter().take(10) {
            let alias = if entity.aliases.is_empty() {
                String::new()
            } else {
                format!(" [别名: {}]", entity.aliases.iter().take(4).cloned().collect::<Vec<_>>().join(", "))
            };
            let description = if entity.description.is_empty() {
                String::new()
            } else {
                format!(": {}", entity.description)
            };
            summary.push_str(&format!("- {} ({}){alias}{description}\n", entity.name, entity.entity_type));
        }
    }
    if !relations.is_empty() {
        if !summary.is_empty() {
            summary.push('\n');
        }
        summary.push_str("相关关系：\n");
        for relation in relations.iter().take(config.max_relations) {
            summary.push_str(&format!(
                "- {} --[{}]--> {} [conf={:.2}]\n",
                relation.source, relation.relation, relation.target, relation.confidence
            ));
        }
    }
    let trimmed = summary.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() > config.max_chars {
        let truncated = crate::util::truncate_chars(trimmed, config.max_chars);
        return Some(format!("{}…", truncated.trim_end()));
    }
    Some(trimmed.to_string())
}

/// Query helpers bound to a client and a tenant.
pub struct GraphService<'a> {
    client: &'a Neo4jClient,
    config: &'a GraphConfig,
}

impl<'a> GraphService<'a> {
    /// Bind a service to a client.
    pub fn new(client: &'a Neo4jClient, config: &'a GraphConfig) -> Self {
        Self { client, config }
    }

    /// Search entities by keyword.
    pub async fn search(&self, tenant_id: &str, keyword: &str, limit: usize) -> ApiResult<Vec<Entity>> {
        let statement = search_statement(keyword, limit)?;
        let rows = self.client.query_for_tenant(tenant_id, &statement.cypher, statement.parameters).await?;
        Ok(rows.iter().filter_map(entity_from_row).collect())
    }

    /// Incoming and outgoing relations of one entity.
    pub async fn relations(&self, tenant_id: &str, name: &str) -> ApiResult<Vec<Relation>> {
        let statement = relations_statement(name)?;
        let rows = self
            .client
            .query_for_tenant(tenant_id, &statement.cypher, statement.parameters)
            .await?;
        Ok(rows.iter().filter_map(relation_from_row).collect())
    }

    /// Incoming and outgoing relations serialized with both Rust (`relation`,
    /// `description`) and Python (`rel_desc`, `target_type`/`source_type`) keys.
    pub async fn relation_items(&self, tenant_id: &str, name: &str) -> ApiResult<Vec<Value>> {
        let statement = relations_statement(name)?;
        let rows = self
            .client
            .query_for_tenant(tenant_id, &statement.cypher, statement.parameters)
            .await?;
        let mut items = Vec::new();
        for row in &rows {
            if let Some(rel) = relation_from_row(row) {
                let mut obj = serde_json::Map::new();
                obj.insert("source".to_string(), json!(rel.source));
                obj.insert("relation".to_string(), json!(rel.relation));
                obj.insert("target".to_string(), json!(rel.target));
                obj.insert("description".to_string(), json!(rel.description));
                obj.insert("rel_desc".to_string(), json!(rel.description));
                obj.insert("confidence".to_string(), json!(rel.confidence));
                if let Some(endpoint_type) = row
                    .get("target_type")
                    .or_else(|| row.get("source_type"))
                    .and_then(Value::as_str)
                {
                    if row.get("endpoint_kind").and_then(Value::as_str) == Some("source_type") {
                        obj.insert("source_type".to_string(), json!(endpoint_type));
                    } else {
                        obj.insert("target_type".to_string(), json!(endpoint_type));
                    }
                }
                items.push(Value::Object(obj));
            }
        }
        Ok(items)
    }

    /// Shortest path between two entities: `Ok(None)` when there is none.
    pub async fn path(&self, tenant_id: &str, from: &str, to: &str, max_depth: u32) -> ApiResult<Option<Path>> {
        validate_name(from)?;
        validate_name(to)?;
        // Neo4j `shortestPath` throws when start and end nodes are identical;
        // a path from an entity to itself is the 0-hop path (found iff entity exists).
        if from == to {
            // Exact lookup by canonical name (never fuzzy substring search).
            let cypher = format!("MATCH (e:Entity {{tenant_id: $tenant_id, name: $exact_name}}) RETURN {ENTITY_RETURN} LIMIT 1");
            let rows = self
                .client
                .query_for_tenant(tenant_id, &cypher, json!({ "exact_name": from }))
                .await?;
            return Ok(rows
                .iter()
                .filter_map(entity_from_row)
                .next()
                .map(|entity| Path {
                    nodes: vec![entity],
                    relations: Vec::new(),
                }));
        }
        let statement = path_statement(from, to, max_depth)?;
        let rows = self.client.query_for_tenant(tenant_id, &statement.cypher, statement.parameters).await?;
        Ok(rows.first().and_then(path_from_row))
    }

    /// The neighbourhood of one entity.
    pub async fn neighbors(&self, tenant_id: &str, name: &str, depth: u32) -> ApiResult<Neighborhood> {
        let statement = neighbors_statement(name, depth)?;
        let rows = self.client.query_for_tenant(tenant_id, &statement.cypher, statement.parameters).await?;
        let mut entities: Vec<Entity> = Vec::new();
        let mut relations: Vec<Relation> = Vec::new();
        for row in &rows {
            if let Some(source) = row.get("source").and_then(Value::as_str) {
                entities.push(Entity {
                    name: source.to_string(),
                    entity_type: as_string(row, "source_type"),
                    description: String::new(),
                    aliases: Vec::new(),
                    attributes: Value::Null,
                });
            }
            if let Some(target) = row.get("target").and_then(Value::as_str) {
                entities.push(Entity {
                    name: target.to_string(),
                    entity_type: as_string(row, "target_type"),
                    description: String::new(),
                    aliases: Vec::new(),
                    attributes: Value::Null,
                });
            }
            if let Some(relation) = relation_from_row(row) {
                relations.push(relation);
            }
        }
        Ok(Neighborhood {
            entities: dedupe_entities(entities),
            relations: dedupe_relations(relations),
        })
    }

    /// Entity/relation counts and entity types for the tenant.
    pub async fn stats(&self, tenant_id: &str) -> ApiResult<GraphStats> {
        validate_tenant_id(tenant_id)?;
        let statements = stats_statements();
        let mut results = self.client.run_for_tenant(tenant_id, &statements).await?;
        results.resize(statements.len(), Vec::new());
        let count = |rows: &[Value]| -> u64 {
            rows.first()
                .and_then(|row| row.get("cnt"))
                .and_then(Value::as_u64)
                .unwrap_or(0)
        };
        let mut entity_types = serde_json::Map::new();
        for row in &results[2] {
            if let Some(entity_type) = row.get("type").and_then(Value::as_str) {
                entity_types.insert(entity_type.to_string(), json!(count(std::slice::from_ref(row))));
            }
        }
        Ok(GraphStats {
            total_entities: count(&results[0]),
            total_relations: count(&results[1]),
            entity_types,
        })
    }

    /// Context for a question: find the entities it mentions, then traverse 1–2 hops.
    ///
    /// Fails open: any error is logged and an empty context is returned, because
    /// graph context is an optional enhancement.
    pub async fn context_for_question(&self, tenant_id: &str, question: &str) -> GraphContext {
        match self.context_inner(tenant_id, question).await {
            Ok(context) => context,
            Err(error) => {
                tracing::warn!(error = %error, "graph context extraction failed; continuing without it");
                GraphContext::default()
            }
        }
    }

    async fn context_inner(&self, tenant_id: &str, question: &str) -> ApiResult<GraphContext> {
        let keywords = extract_keywords(question);
        if keywords.is_empty() {
            return Ok(GraphContext::default());
        }
        let mut entities = Vec::new();
        for keyword in keywords.iter().take(6) {
            entities.extend(self.search(tenant_id, keyword, 5).await?);
        }
        let entities = dedupe_entities(entities);
        if entities.is_empty() {
            return Ok(GraphContext::default());
        }

        let mut relations = Vec::new();
        for entity in entities.iter().take(self.config.max_seeds) {
            let statement = relations_statement(&entity.name)?;
            let rows = self
                .client
                .query_for_tenant(tenant_id, &statement.cypher, statement.parameters)
                .await?;
            relations.extend(rows.iter().filter_map(relation_from_row).take(10));
        }
        let mut relations = dedupe_relations(relations);
        relations.truncate(self.config.max_relations);
        let entities: Vec<Entity> = entities.into_iter().take(10).collect();
        let summary = summarize(&entities, &relations, self.config);
        Ok(GraphContext {
            entities,
            relations,
            summary,
        })
    }

    /// Upsert extracted entities and relations for the tenant.
    pub async fn upsert(
        &self,
        tenant_id: &str,
        entities: &[Entity],
        relations: &[Relation],
        source: &str,
    ) -> ApiResult<()> {
        validate_tenant_id(tenant_id)?;
        let mut statements = Vec::new();
        if !entities.is_empty() {
            statements.push(upsert_entities_statement(entities, source)?);
        }
        if !relations.is_empty() {
            statements.push(upsert_relations_statement(relations, source)?);
        }
        if statements.is_empty() {
            return Ok(());
        }
        self.client.run_for_tenant(tenant_id, &statements).await?;
        Ok(())
    }
}

/// A shortest path.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Path {
    /// Nodes in order.
    pub nodes: Vec<Entity>,
    /// Relations in order.
    pub relations: Vec<Relation>,
}

fn path_from_row(row: &Value) -> Option<Path> {
    let nodes = row.get("nodes")?.as_array()?;
    let relations = row.get("relations")?.as_array()?;
    Some(Path {
        nodes: nodes
            .iter()
            .filter_map(|node| {
                Some(Entity {
                    name: node.get("name")?.as_str()?.to_string(),
                    entity_type: node
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or(DEFAULT_ENTITY_TYPE)
                        .to_string(),
                    description: String::new(),
                    aliases: Vec::new(),
                    attributes: Value::Null,
                })
            })
            .collect(),
        relations: relations
            .iter()
            .enumerate()
            .filter_map(|(index, relation)| {
                let fallback_source = nodes.get(index)?.get("name")?.as_str()?.to_string();
                let fallback_target = nodes.get(index + 1)?.get("name")?.as_str()?.to_string();
                let source = relation
                    .get("source")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or(fallback_source);
                let target = relation
                    .get("target")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or(fallback_target);
                Some(Relation {
                    source,
                    relation: relation
                        .get("type")
                        .or_else(|| relation.get("relation"))
                        .and_then(Value::as_str)?
                        .to_string(),
                    target,
                    description: relation
                        .get("description")
                        .or_else(|| relation.get("desc"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    confidence: as_f64(relation, "confidence", DEFAULT_CONFIDENCE).clamp(0.0, 1.0),
                })
            })
            .collect(),
    })
}

/// The neighbourhood of an entity.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Neighborhood {
    /// Entities within the requested depth.
    pub entities: Vec<Entity>,
    /// Relations between them.
    pub relations: Vec<Relation>,
}

/// Graph statistics for one tenant.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GraphStats {
    /// Number of entities.
    pub total_entities: u64,
    /// Number of relations.
    pub total_relations: u64,
    /// Entity counts by type.
    pub entity_types: serde_json::Map<String, Value>,
}

const CN_STOP_PHRASES: [&str; 41] = [
    "分别叫什么名字", "是什么关系", "有几个", "是多少", "怎么样", "为什么",
    "在哪里", "在什么地方", "指的是", "有哪些", "怎么", "如何", "什么",
    "哪里", "分别", "后来", "以及", "还是", "或者", "因为", "所以",
    "可以", "需要", "应该", "关于", "对于", "请问", "告诉我",
    "谁", "是", "的", "了", "吗", "呢", "啊", "吧", "和", "与", "跟", "在", "上",
];

const EN_STOP_WORDS: [&str; 24] = [
    "what", "who", "where", "when", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "about",
    "does", "do",
];

fn is_cn_punctuation(ch: char) -> bool {
    matches!(
        ch,
        ' ' | ',' | '，' | '。' | '！' | '？' | '?' | '!' | '、' | '；' | ';' | '：' | ':'
            | '"' | '\'' | '“' | '”' | '‘' | '’' | '(' | ')' | '（' | '）' | '[' | ']'
            | '【' | '】' | '《' | '》' | '\n' | '\t' | '\r'
    )
}

/// Split a question into candidate entity keywords (port of `_extract_keywords`).
///
/// Punctuation splits first; each part is then split on Chinese stop phrases;
/// parts shorter than two characters and English stop words are dropped. The
/// result is ordered longest first, which favours the most specific candidates.
pub fn extract_keywords(text: &str) -> Vec<String> {
    let mut keywords: Vec<String> = Vec::new();
    let mut seen = HashSet::new();

    for part in text.split(is_cn_punctuation) {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let mut pieces: Vec<&str> = vec![part];
        for phrase in CN_STOP_PHRASES {
            pieces = pieces
                .into_iter()
                .flat_map(|piece| piece.split(phrase).collect::<Vec<_>>())
                .collect();
        }
        for piece in pieces {
            let piece = piece.trim();
            if piece.chars().count() < 2 {
                continue;
            }
            if EN_STOP_WORDS.contains(&piece.to_ascii_lowercase().as_str()) {
                continue;
            }
            if seen.insert(piece.to_string()) {
                keywords.push(piece.to_string());
            }
        }
    }

    keywords.sort_by_key(|keyword| std::cmp::Reverse(keyword.chars().count()));
    keywords
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(name: &str) -> Entity {
        Entity {
            name: name.to_string(),
            entity_type: "Person".to_string(),
            description: format!("about {name}"),
            aliases: Vec::new(),
            attributes: Value::Null,
        }
    }

    fn relation(source: &str, relation: &str, target: &str) -> Relation {
        Relation {
            source: source.to_string(),
            relation: relation.to_string(),
            target: target.to_string(),
            description: String::new(),
            confidence: 0.9,
        }
    }

    #[test]
    fn entities_are_parsed_from_rows() {
        let row = json!({
            "name": "Alice",
            "type": "Person",
            "description": "engineer",
            "aliases": ["A"],
            "attributes_json": "{\"role\":\"lead\"}"
        });
        let parsed = entity_from_row(&row).unwrap();
        assert_eq!(parsed.name, "Alice");
        assert_eq!(parsed.entity_type, "Person");
        assert_eq!(parsed.aliases, ["A"]);
        assert_eq!(parsed.attributes["role"], "lead");

        let minimal = json!({ "name": "Bob" });
        let parsed = entity_from_row(&minimal).unwrap();
        assert_eq!(parsed.entity_type, DEFAULT_ENTITY_TYPE);
        assert_eq!(parsed.attributes, Value::Null);
        assert!(entity_from_row(&json!({ "name": "" })).is_none());
    }

    #[test]
    fn relations_are_parsed_from_rows() {
        let row = json!({ "source": "A", "relation": "KNOWS", "target": "B", "confidence": 1.5 });
        let parsed = relation_from_row(&row).unwrap();
        assert_eq!(parsed.confidence, 1.0, "clamped");
        let defaulted = json!({ "source": "A", "type": "OWNS", "target": "B" });
        assert_eq!(relation_from_row(&defaulted).unwrap().confidence, DEFAULT_CONFIDENCE);
        assert!(relation_from_row(&json!({ "source": "A", "target": "B" })).is_none());
    }

    #[test]
    fn every_statement_filters_on_the_tenant() {
        let statements = [
            search_statement("alice", 20).unwrap(),
            relations_statement("alice").unwrap(),
            path_statement("a", "b", 3).unwrap(),
            neighbors_statement("a", 2).unwrap(),
            upsert_entities_statement(&[entity("A")], "src").unwrap(),
            upsert_relations_statement(&[relation("A", "R", "B")], "src").unwrap(),
        ]
        .into_iter()
        .chain(stats_statements());
        for statement in statements {
            assert!(statement.cypher.contains("tenant_id"), "{}", statement.cypher);
        }
    }

    #[test]
    fn depths_are_clamped_before_interpolation() {
        let path = path_statement("a", "b", 99).unwrap();
        assert!(path.cypher.contains("*1..6"), "{}", path.cypher);
        assert!(!path.cypher.contains("99"));
        let neighbors = neighbors_statement("a", 0).unwrap();
        assert!(neighbors.cypher.contains("*1..1"));
    }

    #[test]
    fn blank_names_are_rejected() {
        assert!(search_statement("  ", 10).is_err());
        assert!(relations_statement("").is_err());
        assert!(validate_name(&"x".repeat(MAX_NAME_CHARS + 1)).is_err());
        assert!(validate_name("valid").is_ok());
    }

    #[test]
    fn upsert_parameters_carry_the_extracted_graph() {
        let statement = upsert_relations_statement(&[relation("A", "WORKS_AT", "B")], "doc-1").unwrap();
        let rows = statement.parameters["relations"].as_array().unwrap();
        assert_eq!(rows[0]["source"], "A");
        assert_eq!(rows[0]["relation"], "WORKS_AT");
        assert_eq!(rows[0]["target"], "B");
        assert_eq!(statement.parameters["source"], "doc-1");
    }

    #[test]
    fn keywords_drop_stop_words_and_short_parts() {
        let keywords = extract_keywords("请问 Alice 和 Bob 是什么关系？");
        assert_eq!(keywords, ["Alice", "Bob"]);
        let keywords = extract_keywords("What is the Atlas project?");
        assert_eq!(keywords, ["project", "Atlas"], "longest first");
        assert!(extract_keywords("的了吗").is_empty());
    }

    #[test]
    fn keywords_are_ordered_longest_first() {
        let keywords = extract_keywords("中科 阿尔法");
        assert_eq!(keywords, ["阿尔法", "中科"]);
    }

    #[test]
    fn summary_lists_entities_and_relations() {
        let config = GraphConfig {
            max_relations: 50,
            max_chars: 4000,
            max_seeds: 4,
            build_chunk_size: 4000,
            build_max_chunks: 32,
            max_graph_chunks: 500,
            build_concurrency: 4,
        };
        let summary = summarize(
            &[entity("Alice")],
            &[relation("Alice", "WORKS_AT", "Acme")],
            &config,
        )
        .unwrap();
        assert!(summary.contains("相关实体："));
        assert!(summary.contains("- Alice (Person): about Alice"));
        assert!(summary.contains("- Alice --[WORKS_AT]--> Acme [conf=0.90]"));
        assert!(summarize(&[], &[], &config).is_none());
    }

    #[test]
    fn summary_is_bounded_by_relations_and_characters() {
        let config = GraphConfig {
            max_relations: 2,
            max_chars: 80,
            max_seeds: 4,
            build_chunk_size: 4000,
            build_max_chunks: 32,
            max_graph_chunks: 500,
            build_concurrency: 4,
        };
        let relations: Vec<Relation> = (0..20)
            .map(|i| relation("A", "REL", &format!("B{i}")))
            .collect();
        let summary = summarize(&[entity("Alice")], &relations, &config).unwrap();
        assert!(summary.chars().count() <= 81, "{}", summary.chars().count());
        assert!(summary.ends_with('…'));
    }

    #[test]
    fn deduplication_keeps_the_first_occurrence() {
        let entities = dedupe_entities(vec![entity("A"), entity("A"), entity("B")]);
        assert_eq!(entities.len(), 2);
        let relations = dedupe_relations(vec![
            relation("A", "R", "B"),
            relation("A", "R", "B"),
            relation("B", "R", "A"),
        ]);
        assert_eq!(relations.len(), 2);
    }

    #[test]
    fn paths_are_parsed_from_rows() {
        let row = json!({
            "nodes": [{ "name": "A", "type": "Person" }, { "name": "B", "type": "Org" }],
            "relations": [{ "type": "WORKS_AT", "description": "d", "confidence": 0.7 }]
        });
        let path = path_from_row(&row).unwrap();
        assert_eq!(path.nodes.len(), 2);
        assert_eq!(path.relations[0].source, "A");
        assert_eq!(path.relations[0].target, "B");
        assert_eq!(path.relations[0].confidence, 0.7);
    }
}
