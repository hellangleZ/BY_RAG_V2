//! Neo4j client over the HTTP transactional endpoint.
//!
//! Statements run through `POST <NEO4J_HTTP_URL>` with the pre-encoded
//! `NEO4J_HTTP_AUTH` value as the `Authorization` header (the edge expects the
//! value to already be `Basic <base64>`). The bolt URL in `NEO4J_URI` is used
//! only for a TCP reachability probe.

use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::net::TcpStream;

use crate::config::{Neo4jConfig, Secret};
use crate::error::ModelError;
use crate::http;

const SERVICE: &str = "neo4j";

/// Longest keyword or name accepted by the query helpers, in characters.
const MAX_QUERY_CHARS: usize = 500;

/// One Cypher statement with its parameters.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CypherStatement {
    /// Cypher text; only `$name` parameters are used, never interpolation.
    pub statement: String,
    /// Parameter map.
    pub parameters: Value,
}

impl CypherStatement {
    /// Build a statement. Parameters must be a JSON object; anything else is
    /// normalised to an empty object.
    pub fn new(statement: impl Into<String>, parameters: Value) -> Self {
        Self {
            statement: statement.into(),
            parameters: if parameters.is_object() {
                parameters
            } else {
                json!({})
            },
        }
    }

    /// Build a statement without parameters.
    pub fn plain(statement: impl Into<String>) -> Self {
        Self::new(statement, json!({}))
    }
}

/// Result of one statement.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CypherResultSet {
    /// Column names in `rows` order.
    pub columns: Vec<String>,
    /// Rows, each a JSON array aligned with `columns`.
    pub rows: Vec<Value>,
    /// Per-statement error message, when the server reported one.
    pub error: Option<String>,
}

impl CypherResultSet {
    /// Look up a column index by name.
    pub fn column(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }

    /// Read a cell as a string; missing or non-string cells become `""`.
    pub fn cell_str(&self, row: &Value, column: &str) -> String {
        self.column(column)
            .and_then(|idx| row.get(idx))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    }

    /// Read a cell as an array of strings; other values become an empty list.
    pub fn cell_strings(&self, row: &Value, column: &str) -> Vec<String> {
        self.column(column)
            .and_then(|idx| row.get(idx))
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

    /// Read a cell as a number, defaulting to `0.0`.
    pub fn cell_f64(&self, row: &Value, column: &str) -> f64 {
        self.column(column)
            .and_then(|idx| row.get(idx))
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
    }
}

/// Result of a transactional commit.
#[derive(Debug, Clone, PartialEq)]
pub struct CypherResult {
    /// One entry per submitted statement, in order.
    pub results: Vec<CypherResultSet>,
    /// Transaction errors reported by the server.
    pub errors: Vec<CypherError>,
    /// The last commit, when the server returned a new transaction id.
    pub commit: Option<String>,
}

impl CypherResult {
    /// True when no statement or transaction error was reported.
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty() && self.results.iter().all(|r| r.error.is_none())
    }

    /// Number of rows in the first result set.
    pub fn first_row_count(&self) -> usize {
        self.results.first().map_or(0, |r| r.rows.len())
    }
}

/// An error reported by Neo4j for the transaction or one statement.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CypherError {
    /// Neo4j error code, for example `Neo.ClientError.Statement.SyntaxError`.
    pub code: String,
    /// Human-readable message.
    pub message: String,
}

/// A graph entity as stored by the BY_RAG graph builder.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphEntity {
    /// Canonical name.
    pub name: String,
    /// Entity type (`Concept` when unset).
    pub entity_type: String,
    /// Description.
    pub description: String,
    /// Aliases.
    pub aliases: Vec<String>,
}

/// A `RELATES` edge between two entities.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphRelation {
    /// Source entity name.
    pub source: String,
    /// Relation type.
    pub relation: String,
    /// Target entity name.
    pub target: String,
    /// Edge description.
    pub description: String,
    /// Edge confidence.
    pub confidence: f64,
}

/// Neo4j HTTP client.
#[derive(Debug, Clone)]
pub struct Neo4jClient {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    http: reqwest::Client,
    http_url: Option<String>,
    http_auth: Secret,
    uri: Option<String>,
    timeout: Duration,
}

#[derive(Debug, Deserialize)]
struct TxResponse {
    #[serde(default)]
    results: Vec<RawResult>,
    #[serde(default)]
    errors: Vec<CypherError>,
    #[serde(default)]
    commit: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawResult {
    #[serde(default)]
    columns: Vec<String>,
    #[serde(default)]
    data: Vec<RawRow>,
    #[serde(default)]
    error: Option<CypherError>,
}

#[derive(Debug, Deserialize)]
struct RawRow {
    #[serde(default)]
    row: Value,
}

impl Neo4jClient {
    /// Build the client from environment variables.
    pub fn from_env() -> Result<Self, ModelError> {
        Self::new(Neo4jConfig::from_env())
    }

    /// Build the client from an explicit configuration.
    pub fn new(cfg: Neo4jConfig) -> Result<Self, ModelError> {
        let inner = Inner {
            http: http::build_client(SERVICE, cfg.timeout)?,
            http_url: cfg
                .http_url
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty()),
            http_auth: cfg.http_auth,
            uri: cfg
                .uri
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty()),
            timeout: cfg.timeout,
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// True when `NEO4J_HTTP_URL` is set.
    pub fn is_configured(&self) -> bool {
        self.inner.http_url.is_some()
    }

    /// Run `statements` in one transaction and commit.
    ///
    /// Returns `Ok` even when Neo4j reports statement errors; inspect
    /// [`CypherResult::is_ok`] and [`CypherResult::errors`]. An empty statement
    /// list short-circuits without a request.
    pub async fn tx_commit(
        &self,
        statements: Vec<CypherStatement>,
    ) -> Result<CypherResult, ModelError> {
        let url = self
            .inner
            .http_url
            .as_deref()
            .ok_or_else(|| ModelError::NotConfigured {
                service: SERVICE,
                reason: "NEO4J_HTTP_URL is not set".to_string(),
            })?;
        if statements.is_empty() {
            return Ok(CypherResult {
                results: Vec::new(),
                errors: Vec::new(),
                commit: None,
            });
        }

        let body = json!({
            "statements": statements
                .iter()
                .map(|s| json!({ "statement": s.statement, "parameters": s.parameters }))
                .collect::<Vec<_>>(),
        });
        let mut req = self.inner.http.post(url).json(&body);
        if !self.inner.http_auth.is_empty() {
            req = req.header(
                reqwest::header::AUTHORIZATION,
                self.inner.http_auth.expose(),
            );
        }
        let resp = req.send().await.map_err(|e| http::transport(SERVICE, e))?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        let parsed: TxResponse = http::read_json(SERVICE, resp).await?;
        Ok(into_result(parsed))
    }

    /// True when the bolt endpoint accepts a TCP connection within the timeout.
    ///
    /// Falls back to a `GET` of the HTTP endpoint when no bolt URI is set.
    /// Never panics and never blocks the runtime.
    pub async fn reachable(&self) -> bool {
        if let Some(uri) = self.inner.uri.as_deref() {
            let Some((host, port)) = bolt_host_port(uri) else {
                tracing::warn!("NEO4J_URI has no host:port; treating Neo4j as unreachable");
                return false;
            };
            return match tokio::time::timeout(self.inner.timeout, TcpStream::connect((host, port)))
                .await
            {
                Ok(Ok(_)) => true,
                Ok(Err(err)) => {
                    tracing::debug!(%err, "Neo4j bolt probe failed");
                    false
                }
                Err(_) => {
                    tracing::debug!("Neo4j bolt probe timed out");
                    false
                }
            };
        }

        let Some(url) = self.inner.http_url.as_deref() else {
            return false;
        };
        match tokio::time::timeout(self.inner.timeout, self.inner.http.get(url).send()).await {
            Ok(Ok(resp)) => resp.status().as_u16() < 500,
            Ok(Err(err)) => {
                tracing::debug!(%err, "Neo4j HTTP probe failed");
                false
            }
            Err(_) => false,
        }
    }

    /// Search entities by name, alias or description inside one tenant.
    ///
    /// Returns at most `limit` entities (clamped to 1..=200). Matching is
    /// case-insensitive substring matching, as in the Python builder.
    pub async fn query_entities(
        &self,
        tenant_id: &str,
        query: &str,
        limit: u32,
    ) -> Result<Vec<GraphEntity>, ModelError> {
        let safe_limit = limit.clamp(1, 200);
        let statement = CypherStatement::new(
            SEARCH_ENTITIES_CYPHER,
            json!({
                "tenant_id": tenant_id,
                "keyword": head_chars(query.trim(), MAX_QUERY_CHARS),
                "limit": safe_limit,
            }),
        );
        let result = self.tx_commit(vec![statement]).await?;
        let set = result.results.into_iter().next().unwrap_or_default();
        Ok(set
            .rows
            .iter()
            .map(|row| GraphEntity {
                name: set.cell_str(row, "name"),
                entity_type: non_empty_or(&set.cell_str(row, "type"), "Concept"),
                description: set.cell_str(row, "description"),
                aliases: set.cell_strings(row, "aliases"),
            })
            .collect())
    }

    /// All incoming and outgoing `RELATES` edges of one entity inside a tenant.
    pub async fn query_related(
        &self,
        tenant_id: &str,
        entity_name: &str,
    ) -> Result<Vec<GraphRelation>, ModelError> {
        let params = json!({
            "tenant_id": tenant_id,
            "name": head_chars(entity_name.trim(), MAX_QUERY_CHARS),
        });
        let outgoing = CypherStatement::new(OUTGOING_RELATIONS_CYPHER, params.clone());
        let incoming = CypherStatement::new(INCOMING_RELATIONS_CYPHER, params);
        let result = self.tx_commit(vec![outgoing, incoming]).await?;
        let mut relations = Vec::new();
        for set in &result.results {
            for row in &set.rows {
                relations.push(GraphRelation {
                    source: set.cell_str(row, "source"),
                    relation: set.cell_str(row, "relation"),
                    target: set.cell_str(row, "target"),
                    description: set.cell_str(row, "rel_desc"),
                    confidence: set.cell_f64(row, "confidence"),
                });
            }
        }
        Ok(relations)
    }

    /// Names of the distinct document sources ingested for a tenant.
    pub async fn list_sources(&self, tenant_id: &str) -> Result<Vec<String>, ModelError> {
        let statement =
            CypherStatement::new(LIST_SOURCES_CYPHER, json!({ "tenant_id": tenant_id }));
        let result = self.tx_commit(vec![statement]).await?;
        let set = result.results.into_iter().next().unwrap_or_default();
        Ok(set
            .rows
            .iter()
            .map(|row| set.cell_str(row, "source"))
            .filter(|s| !s.is_empty())
            .collect())
    }

    /// Delete a tenant's entities and relations. Returns the number of
    /// entities the server reported as deleted.
    pub async fn clear_tenant_graph(&self, tenant_id: &str) -> Result<u64, ModelError> {
        let statements = [
            CypherStatement::new(
                "MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(:Entity) DELETE r",
                json!({ "tenant_id": tenant_id }),
            ),
            CypherStatement::new(
                "MATCH (e:Entity {tenant_id: $tenant_id}) DETACH DELETE e RETURN count(e) AS deleted",
                json!({ "tenant_id": tenant_id }),
            ),
        ];
        let result = self.tx_commit(statements.to_vec()).await?;
        let set = result.results.get(1).cloned().unwrap_or_default();
        Ok(set
            .rows
            .first()
            .map(|row| set.cell_f64(row, "deleted").max(0.0) as u64)
            .unwrap_or(0))
    }
}

/// Tenant-scoped entity search, mirroring `GraphBuilder.search_entities`.
const SEARCH_ENTITIES_CYPHER: &str = r#"
MATCH (e:Entity)
WHERE e.tenant_id = $tenant_id
  AND (
    toLower(e.name) CONTAINS toLower($keyword)
    OR toLower(COALESCE(e.description, '')) CONTAINS toLower($keyword)
    OR ANY(a IN COALESCE(e.aliases, []) WHERE toLower(a) CONTAINS toLower($keyword))
  )
RETURN e.name AS name,
       COALESCE(e.type, 'Concept') AS type,
       COALESCE(e.description, '') AS description,
       COALESCE(e.aliases, []) AS aliases
LIMIT $limit
"#;

const OUTGOING_RELATIONS_CYPHER: &str = r#"
MATCH (e:Entity {name: $name})-[r:RELATES]->(other:Entity)
WHERE e.tenant_id = $tenant_id AND other.tenant_id = $tenant_id
RETURN e.name AS source, r.type AS relation, other.name AS target,
       COALESCE(r.description, '') AS rel_desc,
       COALESCE(r.confidence, 0.85) AS confidence
"#;

const INCOMING_RELATIONS_CYPHER: &str = r#"
MATCH (other:Entity)-[r:RELATES]->(e:Entity {name: $name})
WHERE e.tenant_id = $tenant_id AND other.tenant_id = $tenant_id
RETURN other.name AS source, r.type AS relation, e.name AS target,
       COALESCE(r.description, '') AS rel_desc,
       COALESCE(r.confidence, 0.85) AS confidence
"#;

const LIST_SOURCES_CYPHER: &str = r#"
MATCH (e:Entity)
WHERE e.tenant_id = $tenant_id
WITH COALESCE(e.source, 'unknown') AS source, count(e) AS entity_count
ORDER BY entity_count DESC, source ASC
RETURN source, entity_count
"#;

fn into_result(parsed: TxResponse) -> CypherResult {
    let mut errors = parsed.errors;
    let results = parsed
        .results
        .into_iter()
        .map(|raw| {
            let error = raw.error.map(|e| {
                errors.push(e.clone());
                format!("{}: {}", e.code, e.message)
            });
            CypherResultSet {
                columns: raw.columns,
                rows: raw.data.into_iter().map(|d| d.row).collect(),
                error,
            }
        })
        .collect();
    CypherResult {
        results,
        errors,
        commit: parsed.commit,
    }
}

/// Split `bolt://host:port[/path]` into host and port.
fn bolt_host_port(uri: &str) -> Option<(String, u16)> {
    let after_scheme = uri.split_once("://").map_or(uri, |(_, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(after_scheme);
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    if authority.is_empty() {
        return None;
    }
    if let Some(rest) = authority.strip_prefix('[') {
        // IPv6 literal: [::1]:7687
        let (host, tail) = rest.split_once(']')?;
        let port = match tail.strip_prefix(':') {
            Some(p) => p.parse().ok()?,
            None => 7687,
        };
        return Some((host.to_string(), port));
    }
    match authority.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
            Some((host.to_string(), port.parse().ok()?))
        }
        _ => Some((authority.to_string(), 7687)),
    }
}

fn non_empty_or(value: &str, fallback: &str) -> String {
    if value.is_empty() {
        fallback.to_string()
    } else {
        value.to_string()
    }
}

fn head_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statement_normalises_non_object_parameters() {
        let s = CypherStatement::new("RETURN 1", json!([1, 2]));
        assert_eq!(s.parameters, json!({}));
        let s = CypherStatement::new("RETURN $x", json!({"x": 1}));
        assert_eq!(s.parameters, json!({"x": 1}));
        assert_eq!(CypherStatement::plain("RETURN 1").parameters, json!({}));
    }

    #[test]
    fn bolt_uri_parsing() {
        assert_eq!(
            bolt_host_port("bolt://localhost:7687"),
            Some(("localhost".to_string(), 7687))
        );
        assert_eq!(
            bolt_host_port("neo4j+s://user:pw@db.example.com:7688/"),
            Some(("db.example.com".to_string(), 7688))
        );
        assert_eq!(
            bolt_host_port("bolt://db.example.com"),
            Some(("db.example.com".to_string(), 7687))
        );
        assert_eq!(
            bolt_host_port("bolt://[::1]:7687"),
            Some(("::1".to_string(), 7687))
        );
        assert_eq!(bolt_host_port("bolt://"), None);
    }

    #[test]
    fn tx_response_maps_rows_and_errors() {
        let raw: TxResponse = serde_json::from_value(json!({
            "results": [
                {"columns": ["name", "aliases", "n"], "data": [{"row": ["a", ["x"], 2]}]},
                {"columns": [], "data": [], "error": {"code": "C", "message": "bad"}}
            ],
            "errors": [{"code": "T", "message": "tx"}],
            "commit": "http://tx/2"
        }))
        .expect("valid");
        let result = into_result(raw);
        assert!(!result.is_ok());
        assert_eq!(result.errors.len(), 2);
        assert_eq!(result.first_row_count(), 1);
        assert_eq!(result.commit.as_deref(), Some("http://tx/2"));
        let set = &result.results[0];
        assert_eq!(set.cell_str(&set.rows[0], "name"), "a");
        assert_eq!(set.cell_strings(&set.rows[0], "aliases"), vec!["x"]);
        assert_eq!(set.cell_f64(&set.rows[0], "n"), 2.0);
        assert_eq!(set.cell_str(&set.rows[0], "missing"), "");
        assert_eq!(result.results[1].error.as_deref(), Some("C: bad"));
    }

    #[test]
    fn head_chars_is_char_safe() {
        assert_eq!(head_chars("日本語テキスト", 3), "日本語");
        assert_eq!(head_chars("abc", 9), "abc");
    }
}
