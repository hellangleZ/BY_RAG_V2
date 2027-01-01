//! Neo4j client over the HTTP transaction endpoint.
//!
//! Every statement is tenant-scoped in Cypher (`tenant_id` is a parameter, never
//! interpolated) and runs as a read or write transaction through
//! `POST …/tx/commit`. The optional pre-encoded `Basic` credential in
//! `NEO4J_HTTP_AUTH` is sent as-is and never logged.

use std::net::{SocketAddr, ToSocketAddrs};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::clients::build_client;
use crate::config::{Neo4jConfig, Secret};
use crate::error::{ApiError, ApiResult};
use crate::util::{truncate_chars, validate_tenant_id};

/// Bolt port used when the URI does not name one.
pub const DEFAULT_BOLT_PORT: u16 = 7687;
/// Longest error body kept for the log.
const MAX_ERROR_CHARS: usize = 300;
/// Reachability cache lifetime: a probe is at most one TCP connect.
const REACHABILITY_TTL: Duration = Duration::from_secs(10);
/// How long a transport-level failure marks an HTTP-only client unreachable.
const FAILURE_TTL: Duration = Duration::from_secs(5);
/// How long a successful Cypher query skips the TCP probe for a bolt config.
const SUCCESS_TTL: Duration = Duration::from_secs(5);
/// Timeout of the TCP probe.
const PROBE_TIMEOUT: Duration = Duration::from_millis(800);

/// One Cypher statement with its parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct Statement {
    /// Cypher text.
    pub cypher: String,
    /// Parameters.
    pub parameters: Value,
}

impl Statement {
    /// A statement with object parameters.
    pub fn new(cypher: impl Into<String>, parameters: Value) -> Self {
        Self {
            cypher: cypher.into(),
            parameters,
        }
    }
}

/// Parse a `bolt://host:port` (or `neo4j://`) URI into a socket address.
pub fn parse_bolt_uri(uri: &str) -> Option<SocketAddr> {
    let rest = uri
        .strip_prefix("bolt://")
        .or_else(|| uri.strip_prefix("neo4j://"))
        .or_else(|| uri.strip_prefix("bolt+s://"))
        .or_else(|| uri.strip_prefix("neo4j+s://"))
        .unwrap_or(uri);
    let authority = rest.split('/').next().unwrap_or_default();
    // Credentials are not part of the address.
    let authority = authority.rsplit('@').next().unwrap_or_default();
    let (host, port) = if authority.starts_with('[') {
        // Bracketed IPv6 literal: `[::1]` or `[::1]:7687`.
        let end = authority.find(']')?;
        match authority[end + 1..].strip_prefix(':') {
            Some(port) => (&authority[..=end], port.parse::<u16>().ok()?),
            None => (&authority[..=end], DEFAULT_BOLT_PORT),
        }
    } else {
        match authority.rsplit_once(':') {
            Some((host, port)) => (host, port.parse::<u16>().ok()?),
            None => (authority, DEFAULT_BOLT_PORT),
        }
    };
    if host.is_empty() {
        return None;
    }
    // Resolving "host:port" keeps the port; resolving the bare host would yield port 0.
    format!("{host}:{port}").to_socket_addrs().ok()?.next()
}

/// Client for the graph database.
pub struct Neo4jClient {
    config: Neo4jConfig,
    http: reqwest::Client,
    /// Cached reachability observation: `(checked_at, reachable)`. Updated by
    /// TCP probes, transport failures and successful Cypher queries alike.
    reachable: std::sync::Mutex<Option<(Instant, bool)>>,
    /// Last time a Cypher query succeeded (time-bounded, never a permanent latch).
    last_success_at: std::sync::Mutex<Option<Instant>>,
}

impl Neo4jClient {
    /// Build the client from configuration.
    pub fn new(config: Neo4jConfig) -> ApiResult<Self> {
        let http = build_client(config.timeout)?;
        Ok(Self {
            config,
            http,
            reachable: std::sync::Mutex::new(None),
            last_success_at: std::sync::Mutex::new(None),
        })
    }

    /// `true` when the HTTP transaction endpoint is configured.
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    fn record_success(&self) {
        let now = Instant::now();
        if let Ok(mut guard) = self.last_success_at.lock() {
            *guard = Some(now);
        }
        if let Ok(mut guard) = self.reachable.lock() {
            *guard = Some((now, true));
        }
    }

    fn record_transport_failure(&self) {
        let now = Instant::now();
        if let Ok(mut guard) = self.last_success_at.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.reachable.lock() {
            *guard = Some((now, false));
        }
    }

    /// Whether a graph query can run: the HTTP endpoint is configured and, when a
    /// bolt URI is given, the port answers. Results are cached only for a short
    /// TTL, and a transport failure during `run()` is reflected immediately.
    pub async fn is_reachable(&self) -> bool {
        if !self.is_configured() {
            return false;
        }
        let cached = self
            .reachable
            .lock()
            .ok()
            .and_then(|guard| *guard);
        let Some(uri) = self.config.bolt_uri.clone() else {
            // HTTP-only configuration: do not issue unmocked Cypher probes; only a
            // recent transport failure flips availability to false (for FAILURE_TTL).
            if let Some((checked_at, reachable)) = cached {
                let elapsed = checked_at.elapsed();
                if !reachable && elapsed < FAILURE_TTL {
                    return false;
                }
                if reachable && elapsed < REACHABILITY_TTL {
                    return true;
                }
            }
            return true;
        };
        if let Ok(guard) = self.last_success_at.lock() {
            if let Some(at) = *guard {
                if at.elapsed() < SUCCESS_TTL {
                    return true;
                }
            }
        }
        if let Some((checked_at, reachable)) = cached {
            if checked_at.elapsed() < REACHABILITY_TTL {
                return reachable;
            }
        }
        let reachable = tokio::task::spawn_blocking(move || probe_tcp(&uri))
            .await
            .unwrap_or(false);
        if reachable {
            self.record_success();
        } else {
            self.record_transport_failure();
        }
        reachable
    }

    fn headers(&self) -> ApiResult<reqwest::header::HeaderMap> {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            reqwest::header::CONTENT_TYPE,
            reqwest::header::HeaderValue::from_static("application/json"),
        );
        if !self.config.http_auth.is_empty() {
            let value = reqwest::header::HeaderValue::from_str(self.config.http_auth.expose())
                .map_err(|_| ApiError::internal("neo4j auth header", "invalid characters"))?;
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
        Ok(headers)
    }

    /// Run statements in one transaction and return the rows of each result,
    /// with cells rendered as JSON values.
    pub async fn run(&self, statements: &[Statement]) -> ApiResult<Vec<Vec<Value>>> {
        let url = self.config.http_url.as_deref().ok_or_else(|| {
            ApiError::unavailable("Graph is not configured (set NEO4J_HTTP_URL)")
        })?;
        if statements.is_empty() {
            return Ok(Vec::new());
        }
        let payload = json!({
            "statements": statements
                .iter()
                .map(|statement| json!({ "statement": statement.cypher, "parameters": statement.parameters }))
                .collect::<Vec<_>>()
        });
        let response = self
            .http
            .post(url)
            .headers(self.headers()?)
            .json(&payload)
            .send()
            .await
            .map_err(|err| {
                self.record_transport_failure();
                ApiError::upstream("neo4j", err)
            })?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            let snippet = truncate_chars(&text, MAX_ERROR_CHARS);
            return Err(ApiError::upstream("neo4j", format!("HTTP {status}: {snippet}")));
        }
        let body: Value = response
            .json()
            .await
            .map_err(|err| ApiError::upstream("neo4j", format!("invalid JSON body: {err}")))?;
        if let Some(errors) = body.get("errors").and_then(Value::as_array) {
            if !errors.is_empty() {
                let rendered = errors
                    .iter()
                    .map(|error| {
                        let code = error.get("code").and_then(Value::as_str).unwrap_or("error");
                        let message = error.get("message").and_then(Value::as_str).unwrap_or_default();
                        format!("{code}: {message}")
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(ApiError::upstream("neo4j", rendered));
            }
        }
        self.record_success();
        Ok(body
            .get("results")
            .and_then(Value::as_array)
            .map(|results| results.iter().map(result_rows).collect())
            .unwrap_or_default())
    }

    /// Run one statement and return its rows.
    pub async fn query(&self, statement: Statement) -> ApiResult<Vec<Value>> {
        let mut results = self.run(std::slice::from_ref(&statement)).await?;
        Ok(results.pop().unwrap_or_default())
    }

    /// Run statements in one transaction with `tenant_id` injected into each of them.
    ///
    /// Every Cypher statement in this crate scopes itself with `$tenant_id`; this
    /// is the single place that guarantees the parameter is actually sent.
    pub async fn run_for_tenant(&self, tenant_id: &str, statements: &[Statement]) -> ApiResult<Vec<Vec<Value>>> {
        validate_tenant_id(tenant_id)?;
        let scoped: Vec<Statement> = statements
            .iter()
            .map(|statement| with_tenant(statement, tenant_id))
            .collect();
        self.run(&scoped).await
    }

    /// Run a tenant-scoped query: the tenant id is validated and injected.
    pub async fn query_for_tenant(&self, tenant_id: &str, cypher: &str, parameters: Value) -> ApiResult<Vec<Value>> {
        let mut results = self
            .run_for_tenant(tenant_id, &[Statement::new(cypher, parameters)])
            .await?;
        Ok(results.pop().unwrap_or_default())
    }
}

/// A copy of `statement` whose parameters include `tenant_id`.
pub fn with_tenant(statement: &Statement, tenant_id: &str) -> Statement {
    let mut parameters = statement.parameters.clone();
    if !parameters.is_object() {
        parameters = json!({});
    }
    if let Some(object) = parameters.as_object_mut() {
        object.insert("tenant_id".to_string(), json!(tenant_id));
    }
    Statement {
        cypher: statement.cypher.clone(),
        parameters,
    }
}

/// Turn one `results[]` entry into a list of row objects keyed by column name.
fn result_rows(result: &Value) -> Vec<Value> {
    let columns: Vec<&str> = result
        .get("columns")
        .and_then(Value::as_array)
        .map(|columns| columns.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    result
        .get("data")
        .and_then(Value::as_array)
        .map(|data| {
            data.iter()
                .map(|entry| {
                    let row = entry.get("row").and_then(Value::as_array).cloned().unwrap_or_default();
                    let mut object = serde_json::Map::new();
                    for (index, column) in columns.iter().enumerate() {
                        object.insert(
                            (*column).to_string(),
                            row.get(index).cloned().unwrap_or(Value::Null),
                        );
                    }
                    Value::Object(object)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Open a TCP connection to the bolt port within [`PROBE_TIMEOUT`].
fn probe_tcp(uri: &str) -> bool {
    let Some(address) = parse_bolt_uri(uri) else {
        return false;
    };
    std::net::TcpStream::connect_timeout(&address, PROBE_TIMEOUT).is_ok()
}

/// Normalize a bolt URI for display: scheme and any embedded `user:password@`
/// are stripped, so only `host:port` remains.
pub fn display_uri(uri: &str) -> String {
    let without_scheme = uri.split_once("://").map_or(uri, |(_, rest)| rest);
    let authority = without_scheme.split('/').next().unwrap_or_default();
    authority.rsplit('@').next().unwrap_or(authority).to_string()
}

/// Ensure the tenant parameter is present; used by the graph routes.
pub fn tenant_parameters(tenant_id: &str, extra: Value) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let mut object = extra.as_object().cloned().unwrap_or_default();
    object.insert("tenant_id".to_string(), json!(tenant_id));
    Ok(Value::Object(object))
}

/// The `Basic` credential is a secret; this keeps it out of `Debug` output.
pub fn redact(secret: &Secret) -> &'static str {
    if secret.is_empty() {
        "<unset>"
    } else {
        "<redacted>"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bolt_uris_are_parsed() {
        // Host names need a resolver, which a test must not depend on.
        assert_eq!(
            parse_bolt_uri("bolt://127.0.0.1:7687").map(|a| a.port()),
            Some(7687)
        );
        assert_eq!(
            parse_bolt_uri("neo4j://user:pass@127.0.0.1:7688/path").map(|a| a.port()),
            Some(7688)
        );
        assert_eq!(parse_bolt_uri("bolt://127.0.0.1").map(|a| a.port()), Some(7687));
        assert_eq!(parse_bolt_uri("bolt://[::1]:7689").map(|a| a.port()), Some(7689));
        assert_eq!(parse_bolt_uri("bolt://[::1]").map(|a| a.port()), Some(7687));
        assert!(parse_bolt_uri("bolt://").is_none());
        assert!(parse_bolt_uri("bolt://127.0.0.1:notaport").is_none());
        assert_eq!(parse_bolt_uri("bolt://127.0.0.1:7687/db").map(|a| a.port()), Some(7687));
        assert_eq!(
            parse_bolt_uri("bolt://127.0.0.1:7687").map(|a| a.ip().to_string()),
            Some("127.0.0.1".to_string())
        );
    }

    #[test]
    fn result_rows_are_keyed_by_column() {
        let result = json!({
            "columns": ["name", "count"],
            "data": [{ "row": ["a", 1] }, { "row": ["b", 2] }]
        });
        let rows = result_rows(&result);
        assert_eq!(rows[0]["name"], "a");
        assert_eq!(rows[1]["count"], 2);
        assert!(result_rows(&json!({})).is_empty());
    }

    #[tokio::test]
    async fn unconfigured_client_reports_unavailable() {
        let client = Neo4jClient::new(Neo4jConfig {
            http_url: None,
            http_auth: Secret::default(),
            bolt_uri: None,
            timeout: Duration::from_secs(5),
        })
        .unwrap();
        assert!(!client.is_configured());
        assert!(matches!(client.query(Statement::new("RETURN 1", json!({}))).await, Err(ApiError::ServiceUnavailable(_))));
    }

    #[test]
    fn tenant_id_is_injected_into_every_statement() {
        let statements = [
            Statement::new("MATCH (e) WHERE e.tenant_id = $tenant_id RETURN e", json!({ "limit": 5 })),
            Statement::new("MATCH (e) WHERE e.tenant_id = $tenant_id RETURN e", json!({ "tenant_id": "spoofed" })),
            Statement::new("MATCH (e) WHERE e.tenant_id = $tenant_id RETURN e", json!(null)),
        ];
        let scoped: Vec<Statement> = statements.iter().map(|s| with_tenant(s, "t1")).collect();
        assert_eq!(scoped[0].parameters["tenant_id"], "t1");
        assert_eq!(scoped[0].parameters["limit"], 5, "other parameters are kept");
        assert_eq!(scoped[1].parameters["tenant_id"], "t1", "a spoofed value is overwritten");
        assert_eq!(scoped[2].parameters["tenant_id"], "t1");
        assert_eq!(scoped[0].cypher, statements[0].cypher);
    }

    #[test]
    fn secrets_are_redacted() {
        assert_eq!(redact(&Secret::default()), "<unset>");
        assert_eq!(redact(&Secret::new("Basic abc")), "<redacted>");
    }

    #[test]
    fn display_uri_drops_the_scheme_path_and_credentials() {
        assert_eq!(display_uri("bolt://host:7687"), "host:7687");
        assert_eq!(display_uri("neo4j://host:7687/db"), "host:7687");
        assert_eq!(display_uri("bolt://neo4j:s3cret@host:7687"), "host:7687");
        assert_eq!(display_uri("host:7687"), "host:7687");
    }
}
