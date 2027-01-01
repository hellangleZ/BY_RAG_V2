//! Qdrant client for the BY_RAG memory collections.
//!
//! One client speaks to either deployment shape:
//! - A102 edge: `QDRANT_URL` contains `/qdrant`; the key is sent as
//!   `Authorization: Bearer <key>`.
//! - Direct Qdrant: `QDRANT_URL` has no `/qdrant`; the key is sent as
//!   `api-key: <key>`.
//!
//! Write paths are restricted on purpose: the client may only create or modify
//! the collection named by `QDRANT_COLLECTION`, and it refuses reserved
//! collection names used by other BY_RAG subsystems.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::config::{QdrantConfig, Secret};
use crate::error::ModelError;
use crate::http;

const SERVICE: &str = "qdrant";

/// Collections owned by other BY_RAG subsystems; this client never touches them.
pub const RESERVED_COLLECTIONS: [&str; 5] = [
    "byrag_documents",
    "byrag_questions",
    "byrag_cicd_code",
    "byrag_cicd_failures",
    "byrag_cicd_incidents",
];

/// Required prefix for any collection name this client will operate on.
const COLLECTION_PREFIX: &str = "byrag_";

/// A point identifier: Qdrant accepts unsigned integers or UUID strings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PointId {
    /// Numeric id.
    Number(u64),
    /// UUID string.
    Uuid(String),
}

impl From<u64> for PointId {
    fn from(value: u64) -> Self {
        Self::Number(value)
    }
}

impl From<&str> for PointId {
    fn from(value: &str) -> Self {
        Self::Uuid(value.to_string())
    }
}

impl From<String> for PointId {
    fn from(value: String) -> Self {
        Self::Uuid(value)
    }
}

/// A point to upsert.
#[derive(Debug, Clone, PartialEq)]
pub struct QdrantPoint {
    /// Point id.
    pub id: PointId,
    /// Dense vector; its length must match the collection dimension.
    pub vector: Vec<f32>,
    /// Arbitrary JSON payload.
    pub payload: Value,
}

impl QdrantPoint {
    /// Build a point with an object payload.
    pub fn new(id: impl Into<PointId>, vector: Vec<f32>, payload: Value) -> Self {
        Self {
            id: id.into(),
            vector,
            payload,
        }
    }
}

/// One scored point from a vector query.
#[derive(Debug, Clone, PartialEq)]
pub struct QdrantHit {
    /// Point id.
    pub id: PointId,
    /// Similarity score.
    pub score: f32,
    /// Payload, present when requested.
    pub payload: Option<Value>,
    /// Vector, present when requested.
    pub vector: Option<Vec<f32>>,
}

/// One page of a scroll.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScrollPage {
    /// Points in this page.
    pub points: Vec<QdrantHit>,
    /// Offset to pass to the next call, or `None` at the end.
    pub next_offset: Option<PointId>,
}

/// Summary of a collection.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectionInfo {
    /// Whether the collection exists and is usable.
    pub exists: bool,
    /// Collection status (`"green"`, `"yellow"`, ...), when reported.
    pub status: Option<String>,
    /// Number of points, when reported.
    pub points_count: Option<u64>,
    /// Vector size, when reported.
    pub vector_size: Option<u64>,
    /// Distance metric, when reported.
    pub distance: Option<String>,
}

/// Build a Qdrant filter from `must` and `must_not` match conditions.
///
/// Each condition is `(key, value)` and becomes `{"key": key, "match": {"value": value}}`.
/// Empty lists are omitted, so `filter_from(&[], &[])` yields `None`.
pub fn filter_from(must: &[(&str, Value)], must_not: &[(&str, Value)]) -> Option<Value> {
    let must = conditions(must);
    let must_not = conditions(must_not);
    if must.is_empty() && must_not.is_empty() {
        return None;
    }
    let mut filter = serde_json::Map::new();
    if !must.is_empty() {
        filter.insert("must".to_string(), Value::Array(must));
    }
    if !must_not.is_empty() {
        filter.insert("must_not".to_string(), Value::Array(must_not));
    }
    Some(Value::Object(filter))
}

fn conditions(pairs: &[(&str, Value)]) -> Vec<Value> {
    pairs
        .iter()
        .map(|(key, value)| json!({ "key": key, "match": { "value": value } }))
        .collect()
}

/// Qdrant HTTP client restricted to BY_RAG memory collections.
#[derive(Debug, Clone)]
pub struct QdrantClient {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    http: reqwest::Client,
    base: String,
    edge: bool,
    api_key: Secret,
    collection: String,
}

#[derive(Debug, Deserialize)]
struct QueryResponse {
    #[serde(default)]
    result: Vec<RawHit>,
}

#[derive(Debug, Deserialize)]
struct ScrollResponse {
    #[serde(default)]
    result: Option<ScrollResult>,
}

#[derive(Debug, Deserialize)]
struct ScrollResult {
    #[serde(default)]
    points: Vec<RawHit>,
    #[serde(default)]
    next_page_offset: Option<PointId>,
}

#[derive(Debug, Deserialize)]
struct RawHit {
    id: PointId,
    #[serde(default)]
    score: Option<f32>,
    #[serde(default)]
    payload: Option<Value>,
    #[serde(default)]
    vector: Option<Value>,
}

impl RawHit {
    fn into_hit(self) -> QdrantHit {
        QdrantHit {
            id: self.id,
            score: self.score.unwrap_or(0.0),
            payload: self.payload,
            vector: self.vector.and_then(extract_vector),
        }
    }
}

/// Read a named or unnamed dense vector out of a Qdrant `vector` field.
fn extract_vector(raw: Value) -> Option<Vec<f32>> {
    let items = match raw {
        Value::Array(items) => items,
        Value::Object(map) => match map.into_iter().next() {
            Some((_, Value::Array(items))) => items,
            _ => return None,
        },
        _ => return None,
    };
    items
        .iter()
        .map(|item| item.as_f64().map(|v| v as f32))
        .collect()
}

impl QdrantClient {
    /// Build the client from environment variables.
    pub fn from_env() -> Result<Self, ModelError> {
        Self::new(QdrantConfig::from_env())
    }

    /// Build the client from an explicit configuration.
    pub fn new(cfg: QdrantConfig) -> Result<Self, ModelError> {
        let base = cfg.base()?.trim_end_matches('/').to_string();
        let inner = Inner {
            http: http::build_client(SERVICE, cfg.timeout)?,
            edge: cfg.is_edge(),
            api_key: cfg.api_key,
            collection: cfg.collection,
            base,
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// The single collection this client may create or modify.
    pub fn collection(&self) -> &str {
        &self.inner.collection
    }

    /// True when the URL points at the A102 edge proxy.
    pub fn is_edge(&self) -> bool {
        self.inner.edge
    }

    /// Ensure the collection called `name` exists with a `dim`-dimensional
    /// Cosine vector.
    ///
    /// The collection is created (`PUT`) only when a `GET` answers 404.
    /// Returns `true` when this call created it and `false` when it already
    /// existed.
    ///
    /// Refuses any name that is not the configured collection, does not start
    /// with `byrag_`, or is in [`RESERVED_COLLECTIONS`].
    pub async fn ensure_collection(&self, name: &str, dim: u64) -> Result<bool, ModelError> {
        self.guard_writable(name, "create collection")?;
        if dim == 0 {
            return Err(ModelError::Rejected {
                service: SERVICE,
                reason: "vector dimension must be greater than zero".to_string(),
            });
        }

        match self.get(&format!("collections/{name}")).await {
            Ok(_) => return Ok(false),
            Err(err) if err.is_status(404) => {}
            Err(err) => return Err(err),
        }

        let body = json!({ "vectors": { "size": dim, "distance": "Cosine" } });
        let resp = self
            .send(
                reqwest::Method::PUT,
                &format!("collections/{name}"),
                Some(&body),
                None,
            )
            .await?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        tracing::info!(collection = %name, dim, "created Qdrant collection");
        Ok(true)
    }

    /// Ensure the configured collection ([`QdrantClient::collection`]) exists.
    pub async fn ensure_configured_collection(&self, dim: u64) -> Result<bool, ModelError> {
        let name = self.inner.collection.clone();
        self.ensure_collection(&name, dim).await
    }

    /// Insert or overwrite `points` in the collection called `name`.
    pub async fn upsert_points(
        &self,
        name: &str,
        points: Vec<QdrantPoint>,
    ) -> Result<(), ModelError> {
        self.guard_writable(name, "upsert points")?;
        if points.is_empty() {
            return Ok(());
        }
        let body = json!({
            "points": points
                .iter()
                .map(|p| json!({ "id": p.id, "vector": p.vector, "payload": p.payload }))
                .collect::<Vec<_>>(),
        });
        let resp = self
            .send(
                reqwest::Method::PUT,
                &format!("collections/{name}/points"),
                Some(&body),
                Some("wait=true"),
            )
            .await?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        Ok(())
    }

    /// Delete every point matching `filter` in the collection called `name`.
    ///
    /// `filter` must be an object; an absent or empty filter is refused so a
    /// bug cannot wipe a collection.
    pub async fn delete_points(&self, name: &str, filter: Value) -> Result<(), ModelError> {
        self.guard_writable(name, "delete points")?;
        if !filter.is_object() {
            return Err(ModelError::Rejected {
                service: SERVICE,
                reason: "delete filter must be a JSON object".to_string(),
            });
        }
        let body = json!({ "filter": filter });
        let resp = self
            .send(
                reqwest::Method::POST,
                &format!("collections/{name}/points/delete"),
                Some(&body),
                Some("wait=true"),
            )
            .await?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        Ok(())
    }

    /// Nearest-neighbour search.
    pub async fn query_points(
        &self,
        name: &str,
        vector: &[f32],
        limit: u32,
        filter: Option<Value>,
        with_payload: bool,
    ) -> Result<Vec<QdrantHit>, ModelError> {
        self.guard_name(name)?;
        if vector.is_empty() {
            return Err(ModelError::Rejected {
                service: SERVICE,
                reason: "query vector must not be empty".to_string(),
            });
        }
        let mut body = json!({
            "query": vector,
            "limit": limit,
            "with_payload": with_payload,
            "with_vector": false,
        });
        if let Some(filter) = filter {
            body["filter"] = filter;
        }
        let resp = self
            .send(
                reqwest::Method::POST,
                &format!("collections/{name}/points/query"),
                Some(&body),
                None,
            )
            .await?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        let parsed: QueryResponse = http::read_json(SERVICE, resp).await?;
        Ok(parsed.result.into_iter().map(RawHit::into_hit).collect())
    }

    /// Page through points.
    pub async fn scroll(
        &self,
        name: &str,
        limit: u32,
        offset: Option<PointId>,
        filter: Option<Value>,
        with_payload: bool,
        with_vector: bool,
    ) -> Result<ScrollPage, ModelError> {
        self.guard_name(name)?;
        let mut body = json!({
            "limit": limit,
            "with_payload": with_payload,
            "with_vector": with_vector,
        });
        if let Some(offset) = offset {
            body["offset"] = json!(offset);
        }
        if let Some(filter) = filter {
            body["filter"] = filter;
        }
        let resp = self
            .send(
                reqwest::Method::POST,
                &format!("collections/{name}/points/scroll"),
                Some(&body),
                None,
            )
            .await?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        let parsed: ScrollResponse = http::read_json(SERVICE, resp).await?;
        let result = parsed.result.unwrap_or(ScrollResult {
            points: Vec::new(),
            next_page_offset: None,
        });
        Ok(ScrollPage {
            points: result.points.into_iter().map(RawHit::into_hit).collect(),
            next_offset: result.next_page_offset,
        })
    }

    /// Fetch collection metadata. A missing collection is reported as
    /// `exists: false` rather than an error.
    pub async fn collection_info(&self, name: &str) -> Result<CollectionInfo, ModelError> {
        self.guard_name(name)?;
        let resp = self
            .send(
                reqwest::Method::GET,
                &format!("collections/{name}"),
                None,
                None,
            )
            .await?;
        if resp.status().as_u16() == 404 {
            return Ok(CollectionInfo {
                exists: false,
                status: None,
                points_count: None,
                vector_size: None,
                distance: None,
            });
        }
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        let body: Value = http::read_json(SERVICE, resp).await?;
        let result = body.get("result").cloned().unwrap_or(Value::Null);
        Ok(CollectionInfo {
            exists: true,
            status: result
                .get("status")
                .and_then(Value::as_str)
                .map(str::to_string),
            points_count: result.get("points_count").and_then(Value::as_u64),
            vector_size: result
                .pointer("/config/params/vectors/size")
                .and_then(Value::as_u64),
            distance: result
                .pointer("/config/params/vectors/distance")
                .and_then(Value::as_str)
                .map(str::to_string),
        })
    }

    /// Reject any name other than a well-formed BY_RAG memory collection.
    fn guard_name(&self, name: &str) -> Result<(), ModelError> {
        if !is_valid_collection_name(name) {
            return Err(ModelError::Rejected {
                service: SERVICE,
                reason: format!(
                    "collection name {name:?} must start with {COLLECTION_PREFIX:?} and contain only [A-Za-z0-9_]"
                ),
            });
        }
        if RESERVED_COLLECTIONS.contains(&name) {
            return Err(ModelError::Rejected {
                service: SERVICE,
                reason: format!("collection {name:?} is reserved for another BY_RAG subsystem"),
            });
        }
        Ok(())
    }

    /// Reject writes to anything but the configured collection.
    fn guard_writable(&self, name: &str, action: &str) -> Result<(), ModelError> {
        self.guard_name(name)?;
        if name != self.inner.collection {
            return Err(ModelError::Rejected {
                service: SERVICE,
                reason: format!(
                    "refusing to {action} in {name:?}: this client only writes to {:?}",
                    self.inner.collection
                ),
            });
        }
        Ok(())
    }

    async fn get(&self, path: &str) -> Result<reqwest::Response, ModelError> {
        let resp = self.send(reqwest::Method::GET, path, None, None).await?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        Ok(resp)
    }

    async fn send(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        query: Option<&str>,
    ) -> Result<reqwest::Response, ModelError> {
        let mut url = http::join(&self.inner.base, path);
        if let Some(query) = query {
            url.push('?');
            url.push_str(query);
        }
        let mut req = self.inner.http.request(method, &url);
        if !self.inner.api_key.is_empty() {
            req = if self.inner.edge {
                req.header(
                    reqwest::header::AUTHORIZATION,
                    format!("Bearer {}", self.inner.api_key.expose()),
                )
            } else {
                req.header("api-key", self.inner.api_key.expose())
            };
        }
        if let Some(body) = body {
            req = req.json(body);
        }
        req.send().await.map_err(|e| http::transport(SERVICE, e))
    }
}

/// True for names that are safe to interpolate into a URL path.
fn is_valid_collection_name(name: &str) -> bool {
    name.strip_prefix(COLLECTION_PREFIX)
        .is_some_and(|rest| !rest.is_empty())
        && name.len() <= 128
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_builder_shape() {
        let filter = filter_from(
            &[("tenant_id", json!("t1")), ("kind", json!(3))],
            &[("deleted", json!(true))],
        )
        .expect("filter");
        assert_eq!(
            filter,
            json!({
                "must": [
                    {"key": "tenant_id", "match": {"value": "t1"}},
                    {"key": "kind", "match": {"value": 3}}
                ],
                "must_not": [{"key": "deleted", "match": {"value": true}}]
            })
        );
        assert!(filter_from(&[], &[]).is_none());
        let only_must_not = filter_from(&[], &[("x", json!(1))]).expect("filter");
        assert!(only_must_not.get("must").is_none());
    }

    #[test]
    fn collection_name_validation() {
        assert!(is_valid_collection_name("byrag_amf_memory"));
        assert!(!is_valid_collection_name("amf_memory"));
        assert!(!is_valid_collection_name("byrag_"));
        assert!(!is_valid_collection_name("byrag_a/b"));
        assert!(!is_valid_collection_name("byrag_a b"));
        assert!(!is_valid_collection_name(""));
    }

    #[test]
    fn point_id_serialises_untagged() {
        assert_eq!(serde_json::to_value(PointId::Number(7)).unwrap(), json!(7));
        assert_eq!(
            serde_json::to_value(PointId::from("abc")).unwrap(),
            json!("abc")
        );
        let parsed: PointId = serde_json::from_value(json!("abc")).expect("uuid");
        assert_eq!(parsed, PointId::Uuid("abc".into()));
        let parsed: PointId = serde_json::from_value(json!(7)).expect("number");
        assert_eq!(parsed, PointId::Number(7));
    }

    #[test]
    fn vector_extraction_handles_named_and_plain() {
        let plain = extract_vector(json!([0.1, 0.2]));
        assert_eq!(plain, Some(vec![0.1_f32, 0.2_f32]));
        let named = extract_vector(json!({"default": [1.0, 2.0]}));
        assert_eq!(named, Some(vec![1.0_f32, 2.0_f32]));
        assert!(extract_vector(json!("nope")).is_none());
    }
}
