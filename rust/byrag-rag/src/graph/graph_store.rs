//! Transactional `ByragGraph` Neo4j persistence (`graph_store.py` write side).
//!
//! Every write executes as ONE Neo4j transaction (`POST .../tx/commit` with a
//! multi-statement `statements` array). Statement 0 takes the tenant write lock on
//! `(:ByragGraph {tenant_id})` via `SET g.version = randomUUID()`, which serializes
//! concurrent writers on that node until commit. An optional CAS check
//! (`previous = $expected_revision`) aborts and rolls back the entire batch via
//! `date('__graph_revision_conflict__')` when the graph changed since the caller's read.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Value};

use crate::error::{ApiError, ApiResult};
pub use crate::graph::evidence::{
    canonical_json, combine_evidence, evidence_rows, merge_audit_statement, project, StoreErrorKind,
    StoreResult,
};
use crate::graph::neo4j::{Neo4jClient, Statement};
use crate::state::AppState;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;

/// HTTP error type for graph endpoints that must return `409` EvidenceConflict
/// without touching shared `error.rs` (owned by a sibling worker).
#[derive(Debug)]
pub enum GraphHttpError {
    /// Pass-through `ApiError` (422, 404, 401, 503, sanitized 500, etc.).
    Api(ApiError),
    /// Explicit HTTP status + client-safe detail string (e.g. 409 EvidenceConflict).
    Status(StatusCode, String),
}

impl GraphHttpError {
    /// Build a 409 `EvidenceConflict` error.
    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Status(StatusCode::CONFLICT, message.into())
    }

    /// Convert a 409 `ApiError` produced internally into `Status(409)` or pass through.
    pub fn from_api(err: ApiError) -> Self {
        Self::Api(err)
    }

    /// Return HTTP status code of this error.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Api(e) => e.status(),
            Self::Status(code, _) => *code,
        }
    }
}

impl From<ApiError> for GraphHttpError {
    fn from(err: ApiError) -> Self {
        // Map legacy ConflictMessage strings when encountered via From<ApiError> is not needed
        // (error.rs has no ConflictMessage); conflicts use GraphHttpError::conflict directly.
        Self::Api(err)
    }
}

impl IntoResponse for GraphHttpError {
    fn into_response(self) -> Response {
        match self {
            Self::Api(err) => err.into_response(),
            Self::Status(code, msg) => (code, Json(serde_json::json!({ "detail": msg }))).into_response(),
        }
    }
}



impl std::fmt::Display for GraphHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Api(e) => std::fmt::Display::fmt(e, f),
            Self::Status(code, msg) => write!(f, "HTTP {}: {msg}", code.as_u16()),
        }
    }
}

impl From<GraphHttpError> for ApiError {
    fn from(err: GraphHttpError) -> Self {
        match err {
            GraphHttpError::Api(e) => e,
            GraphHttpError::Status(code, msg) => match code {
                StatusCode::CONFLICT => ApiError::bad_request(msg),
                StatusCode::NOT_FOUND => ApiError::not_found(msg),
                StatusCode::UNPROCESSABLE_ENTITY => ApiError::unprocessable(msg),
                _ => ApiError::bad_request(msg),
            },
        }
    }
}

/// Result alias for graph endpoints returning `GraphHttpError` (409-capable).
pub type GraphApiResult<T> = std::result::Result<T, GraphHttpError>;


/// Maximum merge snapshots retained on `(:ByragGraph).undo`.
pub const UNDO_HISTORY_LIMIT: usize = 20;
/// Maximum merge audit entries retained on `g.merge_audit`.
pub const MERGE_AUDIT_LIMIT: usize = 200;
/// Cypher guard marker for revision CAS failure.
pub const GUARD_REVISION_CONFLICT: &str = "__graph_revision_conflict__";
/// Cypher guard marker for concurrent delete protection (PR #2 atomic merge guard).
pub const GUARD_ENTITY_DELETED: &str = "__merge_guard_deleted__";
/// Cypher guard marker for rename collision protection (PR #2 atomic merge guard).
pub const GUARD_RENAME_FAILED: &str = "__merge_rename_guard_failed__";

static LOCAL_EPOCH: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

pub(crate) fn bump_local_epoch(tenant_id: &str) {
    let m = LOCAL_EPOCH.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = m.lock() {
        let entry = guard.entry(tenant_id.to_string()).or_insert(0);
        *entry += 1;
    }
}

fn local_epoch(tenant_id: &str) -> u64 {
    LOCAL_EPOCH
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .ok()
        .and_then(|g| g.get(tenant_id).copied())
        .unwrap_or(0)
}

pub use crate::graph::merge_archive::{build_archive, compute_merge_projection, extend_audit, push_history, MergeComputed};
pub use crate::graph::graph_ops::{audit_json, clear_graph, dismiss_alias, remove_source, write_chunk};

pub(crate) fn str_field(props: &Value, key: &str) -> String {
    props
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

pub(crate) fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

pub(crate) fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|v| v != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

/// Extract node properties from a row (`properties(e)` aliased as `p`, or the row itself).
pub(crate) fn props_from_row(row: &Value) -> Option<Value> {
    if let Some(p) = row.get("p").and_then(Value::as_object) {
        return Some(Value::Object(p.clone()));
    }
    if row.get("name").is_some() {
        return Some(row.clone());
    }
    None
}

/// Extract ISO-8601 string of `created_at` from Neo4j node props.
pub fn created_at_iso(props: &Value) -> Option<String> {
    match props.get("created_at") {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(Value::Object(m)) => m
            .get("datetime")
            .and_then(Value::as_str)
            .map(str::to_string),
        _ => None,
    }
}

/// Cypher statement fetching node properties for `names`.
pub fn fetch_nodes_statement(_names: &[String]) -> Statement {
    Statement::new(
        "MATCH (e:Entity)
         WHERE (e.tenant_id = $tenant_id)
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
                coalesce(e.sources, [e.source]) AS sources,
                e.evidence_json AS evidence_json, degree",
        json!({ "limit": 5000 }),
    )
}

/// Cypher statement fetching `RELATES` edges (filtered to endpoints in `names` when given).
pub fn incident_edges_statement(names: &[String]) -> Statement {
    Statement::new(
        "MATCH (a:Entity)-[r:RELATES]->(b:Entity)
         WHERE (a.tenant_id = $tenant_id) AND (b.tenant_id = $tenant_id)
           AND a.name IN $names AND b.name IN $names
         RETURN a.name AS source, b.name AS target,
                r.type AS relation, COALESCE(r.description, '') AS description,
                COALESCE(r.confidence, 0.85) AS confidence, r.type AS kind, properties(r) AS p
         LIMIT $edge_limit",
        json!({ "names": names, "edge_limit": 20000 }),
    )
}

/// Map internal Cypher guard markers into clean client-safe `GraphHttpError`s (409/404/422).
pub fn sanitize_store_error(err: ApiError) -> GraphHttpError {
    let detail = match &err {
        ApiError::BadGateway { detail, .. } => detail.clone(),
        other => return GraphHttpError::Api(other.clone()),
    };
    if detail.contains(GUARD_REVISION_CONFLICT) {
        return GraphHttpError::conflict("图谱已变化，本次未写入。请重新预览并审核。");
    }
    if detail.contains(GUARD_RENAME_FAILED) || detail.contains(GUARD_ENTITY_DELETED) {
        return GraphHttpError::Status(StatusCode::NOT_FOUND, "实体已被并发修改，合并未执行".to_string());
    }
    GraphHttpError::Api(err)
}

/// Ensure `ByragGraph` uniqueness constraint and indexes once per process.
pub async fn ensure_graph_indexes(state: &AppState) {
    crate::graph::ontology_prompt::ensure_graph_schema(&state.neo4j).await;
}

pub(crate) fn schema_statements() -> Vec<Statement> {
    vec![
        Statement::new(
            "CREATE CONSTRAINT byrag_graph_tenant IF NOT EXISTS FOR (g:ByragGraph) REQUIRE g.tenant_id IS UNIQUE",
            json!({}),
        ),
        Statement::new(
            "CREATE INDEX entity_tenant_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.tenant_id, e.name)",
            json!({}),
        ),
        Statement::new(
            "CREATE INDEX entity_tenant_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.tenant_id, e.type)",
            json!({}),
        ),
    ]
}

/// Read `ByragGraph.version` for the tenant (`"initial"` when absent).
pub async fn neo4j_revision(client: &Neo4jClient, tenant_id: &str) -> ApiResult<String> {
    let rows = client
        .query_for_tenant(
            tenant_id,
            "MATCH (g:ByragGraph {tenant_id: $tenant_id}) RETURN g.version AS version",
            json!({}),
        )
        .await?;
    Ok(rows
        .first()
        .and_then(|r| r.get("version"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("initial")
        .to_string())
}

/// Combined revision string (Neo4j `g.version` + local process write epoch).
pub async fn revision(client: &Neo4jClient, tenant_id: &str) -> ApiResult<String> {
    let v = neo4j_revision(client, tenant_id).await?;
    Ok(format!("{v}:{}", local_epoch(tenant_id)))
}

/// Read `g.undo` JSON strings for `tenant_id`.
pub async fn read_undo_history(client: &Neo4jClient, tenant_id: &str) -> ApiResult<Vec<String>> {
    let rows = client
        .query_for_tenant(
            tenant_id,
            "MATCH (g:ByragGraph {tenant_id: $tenant_id}) RETURN g.undo AS undo",
            json!({}),
        )
        .await?;
    Ok(rows
        .first()
        .and_then(|r| r.get("undo"))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default())
}

/// Cypher `ByragGraph` lock + CAS guard statement (statement 0 of every write batch).
///
/// `invalidate_undo=false` preserves `g.undo` (merges and undo); `true` clears it
/// (chunk writes, dismissals, source deletes, clear) exactly like Python `_lock`.
pub fn lock_statement(
    invalidate_undo: bool,
    expected_revision: Option<&str>,
    new_undo_json_list: Option<&[String]>,
) -> Statement {
    let expected_check = if expected_revision.is_some() {
        "CASE WHEN previous = $expected_revision THEN true ELSE false END"
    } else {
        "true"
    };
    let undo_expr = if invalidate_undo {
        "[]".to_string()
    } else if new_undo_json_list.is_some() {
        "$new_undo_list".to_string()
    } else {
        "coalesce(g.undo, [])".to_string()
    };
    let cypher = format!(
        "MERGE (g:ByragGraph {{tenant_id: $tenant_id}})
         SET g.generation = coalesce(g.generation, 0) + 1
         WITH g, coalesce(g.version, 'initial') AS previous
         SET g.version = randomUUID()
         WITH g, previous, ({expected_check}) AS rev_ok
         SET g.undo = CASE WHEN rev_ok THEN {undo_expr} ELSE date('{GUARD_REVISION_CONFLICT}') END
         RETURN previous AS prev, size(coalesce(g.undo, [])) AS undo_len"
    );
    let mut params = json!({ "expected_revision": expected_revision });
    if new_undo_json_list.is_some() && !invalidate_undo {
        params["new_undo_list"] = json!(new_undo_json_list.unwrap_or(&[]));
    }
    Statement::new(cypher, params)
}

/// Cypher statement setting `g.merge_audit` to `$audit_entries` (precomputed bounded list).
pub fn set_audit_statement(audit_entries: &[String]) -> Statement {
    Statement::new(
        "MATCH (g:ByragGraph {tenant_id: $tenant_id}) SET g.merge_audit = $audit_entries RETURN size(g.merge_audit) AS n",
        json!({ "audit_entries": audit_entries }),
    )
}

/// Build Cypher node upsert statement (`MERGE (e:Entity ...)` keyed by `(tenant_id, name)`).
pub fn node_save_statement(nodes: &BTreeMap<String, Value>) -> Statement {
    node_save_statement_with_source(nodes, None)
}

/// Node upsert with optional top-level `source` param for first-source stamping on CREATE.
pub fn node_save_statement_with_source(nodes: &BTreeMap<String, Value>, source: Option<&str>) -> Statement {
    let entities: Vec<Value> = nodes
        .iter()
        .map(|(name, props)| {
            json!({
                "name": name,
                "type": props.get("type").cloned().filter(|v| truthy(Some(v))).unwrap_or_else(|| json!("Concept")),
                "description": props.get("description").cloned().unwrap_or_else(|| json!("")),
                "aliases": props.get("aliases").cloned().unwrap_or_else(|| json!([])),
                "attributes_json": props.get("attributes_json").cloned().unwrap_or_else(|| json!("{}")),
                "source": props.get("source").cloned().or_else(|| source.map(|s| json!(s))).unwrap_or_else(|| json!("")),
                "sources": props.get("sources").cloned().unwrap_or_else(|| json!([])),
                "evidence_json": props.get("evidence_json").cloned().unwrap_or(Value::Null),
                "ontology": props.get("ontology").cloned().unwrap_or_else(|| json!("general:2.0")),
                "created_at_iso": created_at_iso(props),
            })
        })
        .collect();
    Statement::new(
        "UNWIND $entities AS ent
         MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})
         ON CREATE SET
           e.type = ent.type,
           e.description = ent.description,
           e.aliases = ent.aliases,
           e.attributes_json = ent.attributes_json,
           e.source = CASE WHEN ent.source <> '' THEN ent.source ELSE $source END,
           e.sources = CASE WHEN size(ent.sources) > 0 THEN ent.sources WHEN $source <> '' THEN [$source] ELSE [] END,
           e.ontology = ent.ontology,
           e.evidence_json = ent.evidence_json,
           e.created_at = datetime()
         SET e.type = ent.type,
             e.description = ent.description,
             e.aliases = ent.aliases,
             e.attributes_json = ent.attributes_json,
             e.sources = ent.sources,
             e.evidence_json = ent.evidence_json,
             e.ontology = CASE WHEN ent.ontology <> '' THEN ent.ontology ELSE e.ontology END
         WITH e, ent
         SET e.source = CASE WHEN e.source IS NULL OR e.source = '' THEN ent.source ELSE e.source END,
             e.created_at = CASE WHEN ent.created_at_iso IS NOT NULL THEN datetime(ent.created_at_iso) ELSE e.created_at END
         RETURN e.name AS name",
        json!({ "entities": entities, "source": source.unwrap_or("") }),
    )
}

/// Build Cypher edge upsert statement from `(source, target, kind, props)` tuples.
pub fn edge_save_statement(edges: &[(String, String, String, Value)]) -> Statement {
    let relations: Vec<Value> = edges
        .iter()
        .map(|(a, b, kind, props)| {
            json!({
                "source": a,
                "target": b,
                "relation": kind,
                "type": kind,
                "description": props.get("description").cloned().unwrap_or_else(|| json!("")),
                "confidence": props.get("confidence").cloned().unwrap_or_else(|| json!(0.85)),
                "sources": props.get("sources").cloned().unwrap_or_else(|| json!([])),
                "source_prop": props.get("source").cloned().unwrap_or(Value::Null),
                "evidence_json": props.get("evidence_json").cloned().unwrap_or(Value::Null),
            })
        })
        .collect();
    Statement::new(
        "UNWIND $relations AS rel
         MERGE (a:Entity {tenant_id: $tenant_id, name: rel.source})
         ON CREATE SET a.type = 'Concept', a.description = '', a.aliases = [], a.source = rel.source_prop, a.sources = rel.sources, a.created_at = datetime()
         MERGE (b:Entity {tenant_id: $tenant_id, name: rel.target})
         ON CREATE SET b.type = 'Concept', b.description = '', b.aliases = [], b.source = rel.source_prop, b.sources = rel.sources, b.created_at = datetime()
         MERGE (a)-[r:RELATES {tenant_id: $tenant_id, type: rel.relation}]->(b)
         ON CREATE SET r.created_at = datetime()
         SET r.type = rel.type,
             r.description = CASE WHEN rel.description IS NOT NULL AND rel.description <> '' THEN rel.description ELSE coalesce(r.description, '') END,
             r.confidence = rel.confidence,
             r.sources = rel.sources,
             r.source = CASE WHEN rel.source_prop IS NOT NULL AND rel.source_prop <> '' THEN rel.source_prop ELSE r.source END
         WITH r, rel
         SET r.evidence_json = CASE WHEN rel.evidence_json IS NOT NULL THEN rel.evidence_json ELSE r.evidence_json END
         RETURN r.type AS type",
        json!({ "relations": relations }),
    )
}

/// Schema statements used by `ensure_graph_schema`.
pub fn graph_schema_statements() -> Vec<Statement> {
    schema_statements()
}

/// Read all node properties for a set of names into a sorted map.
pub async fn fetch_nodes_map(
    client: &Neo4jClient,
    tenant_id: &str,
    names: &[String],
) -> ApiResult<BTreeMap<String, Value>> {
    let ns = fetch_nodes_statement(names);
    let rows = client
        .query_for_tenant(tenant_id, &ns.cypher, ns.parameters)
        .await?;
    let wanted: std::collections::HashSet<&str> = names.iter().map(String::as_str).collect();
    let mut out = BTreeMap::new();
    for r in &rows {
        if let Some(p) = props_from_row(r) {
            let name = str_field(&p, "name");
            if !name.is_empty() && (wanted.is_empty() || wanted.contains(name.as_str())) {
                out.entry(name).or_insert(p);
            }
        }
    }
    Ok(out)
}

/// Read incident edges for a set of names into `(a, b, kind, props)` tuples.
pub async fn fetch_incident_edges(
    client: &Neo4jClient,
    tenant_id: &str,
    names: &[String],
) -> ApiResult<Vec<(String, String, String, Value)>> {
    let es = incident_edges_statement(names);
    let rows = client
        .query_for_tenant(tenant_id, &es.cypher, es.parameters)
        .await?;
    let wanted: std::collections::HashSet<&str> = names.iter().map(String::as_str).collect();
    let mut out = Vec::new();
    for r in &rows {
        let p = r.get("p").and_then(Value::as_object).cloned().map(Value::Object);
        let a = p
            .as_ref()
            .map(|v| str_field(v, "a"))
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let s = str_field(r, "a");
                if !s.is_empty() {
                    Some(s)
                } else {
                    let s = str_field(r, "source");
                    if s.is_empty() { None } else { Some(s) }
                }
            });
        let b = p
            .as_ref()
            .map(|v| str_field(v, "b"))
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let s = str_field(r, "b");
                if !s.is_empty() {
                    Some(s)
                } else {
                    let s = str_field(r, "target");
                    if s.is_empty() { None } else { Some(s) }
                }
            });
        let (Some(a), Some(b)) = (a, b) else { continue };
        if !wanted.is_empty() && !wanted.contains(a.as_str()) && !wanted.contains(b.as_str()) {
            continue;
        }
        let mut props = p.unwrap_or_else(|| r.clone());
        if let Some(obj) = props.as_object_mut() {
            obj.entry("type".to_string()).or_insert_with(|| {
                r.get("relation").cloned().unwrap_or_else(|| json!("RELATED_TO"))
            });
        }
        let kind = {
            let k = str_field(&props, "type");
            if k.is_empty() {
                let rel = str_field(r, "relation");
                if rel.is_empty() { "RELATED_TO".to_string() } else { rel }
            } else {
                k
            }
        };
        out.push((a, b, kind, props));
    }
    Ok(out)
}




/// Read `version`, `undo` and `merge_audit` of `ByragGraph` in one statement.
pub async fn read_byrag_graph_meta(client: &Neo4jClient, tenant_id: &str) -> (String, Vec<String>, Vec<String>) {
    let rows = client
        .query_for_tenant(
            tenant_id,
            "MATCH (g:ByragGraph {tenant_id: $tenant_id}) RETURN g.version AS version, coalesce(g.undo, []) AS undo, coalesce(g.merge_audit, []) AS audit",
            json!({}),
        )
        .await
        .unwrap_or_default();
    let first = rows.first();
    let version = first
        .and_then(|r| r.get("version"))
        .and_then(Value::as_str)
        .unwrap_or("initial")
        .to_string();
    let undo = first
        .and_then(|r| r.get("undo"))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    let audit = first
        .and_then(|r| r.get("audit"))
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default();
    (version, undo, audit)
}


