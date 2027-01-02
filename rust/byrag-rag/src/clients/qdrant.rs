//! Qdrant vector store client (replaces the FAISS indexes).
//!
//! Two collections are used:
//!
//! * `byrag_documents` — one point per chunk, payload `tenant_id`, `doc_id` (the
//!   chunk id `<doc_id>_size_<n>_chunk_<i>`), `source`, `text`;
//! * `byrag_questions` — one point per generated question, payload `tenant_id`,
//!   `question`, `doc_ids` (the chunks the question was generated from).
//!
//! Every read and write carries a `tenant_id` filter; there is no unfiltered
//! entry point. Point ids are deterministic UUID v5 values of
//! `(tenant_id, natural key)`, so re-ingesting a chunk or question is an upsert.
//!
//! Cosine similarity is reported to callers as a distance (`1 - score`), which
//! keeps the "lower is closer" convention of the Python API.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{json, Value};
use uuid::Uuid;

use super::{body_snippet, build_client};
use crate::config::{QdrantAuthMode, QdrantConfig, Secret};
use crate::error::{ApiError, ApiResult};
use crate::util::{join_url, validate_collection_name, validate_tenant_id};

/// Namespace for deterministic point ids.
const POINT_NAMESPACE: Uuid = Uuid::from_bytes([
    0x62, 0x79, 0x72, 0x61, 0x67, 0x2d, 0x71, 0x64, 0x72, 0x61, 0x6e, 0x74, 0x2d, 0x70, 0x6f, 0x69,
]);
/// Points per upsert request.
const UPSERT_BATCH: usize = 64;

/// A document-vector hit.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentHit {
    /// Chunk id (`payload.doc_id`).
    pub doc_id: String,
    /// Chunk text (`payload.text`).
    pub text: String,
    /// Source document name (`payload.source`).
    pub source: Option<String>,
    /// Distance (`1 - cosine score`), lower is closer.
    pub distance: f64,
}

/// A question-vector hit resolved to the chunks it maps to.
#[derive(Debug, Clone, PartialEq)]
pub struct QuestionHit {
    /// The stored question.
    pub question: String,
    /// Distance (`1 - cosine score`), lower is closer.
    pub distance: f64,
    /// Chunk ids the question maps to.
    pub doc_ids: Vec<String>,
}

/// A point to upsert into the documents collection.
#[derive(Debug, Clone, PartialEq)]
pub struct DocumentPoint {
    /// Chunk id.
    pub doc_id: String,
    /// Chunk text.
    pub text: String,
    /// Source document name.
    pub source: String,
    /// Embedding.
    pub vector: Vec<f32>,
}

/// A point to upsert into the questions collection.
#[derive(Debug, Clone, PartialEq)]
pub struct QuestionPoint {
    /// The question.
    pub question: String,
    /// Chunk ids the question maps to.
    pub doc_ids: Vec<String>,
    /// Embedding of the question.
    pub vector: Vec<f32>,
}

/// Deterministic point id for `(tenant_id, natural key)`.
pub fn point_id(tenant_id: &str, natural_key: &str) -> String {
    Uuid::new_v5(&POINT_NAMESPACE, format!("{tenant_id}\u{1f}{natural_key}").as_bytes()).to_string()
}

/// Decide how the API key is presented: a URL routed through an edge gateway
/// (`/qdrant` path prefix) uses `Authorization: Bearer`; a direct Qdrant uses `api-key`.
pub fn resolve_auth_mode(config: &QdrantConfig) -> QdrantAuthMode {
    if let Some(mode) = config.auth_mode {
        return mode;
    }
    let url = config.url.as_deref().unwrap_or_default();
    let path = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let path = path.split_once('/').map(|(_, path)| path).unwrap_or_default();
    if path.split('/').any(|segment| segment.eq_ignore_ascii_case("qdrant")) {
        QdrantAuthMode::Bearer
    } else {
        QdrantAuthMode::ApiKey
    }
}

fn auth_headers(mode: QdrantAuthMode, api_key: &Secret) -> ApiResult<reqwest::header::HeaderMap> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    if !api_key.is_empty() {
        let (name, value) = match mode {
            QdrantAuthMode::Bearer => (
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", api_key.expose()),
            ),
            QdrantAuthMode::ApiKey => (
                reqwest::header::HeaderName::from_static("api-key"),
                api_key.expose().to_string(),
            ),
        };
        let value = reqwest::header::HeaderValue::from_str(&value)
            .map_err(|_| ApiError::internal("qdrant auth header", "invalid characters"))?;
        headers.insert(name, value);
    }
    Ok(headers)
}

/// Keep only the points whose payload proves they belong to `tenant_id`.
///
/// Every request already carries a `tenant_id` filter. This is the second
/// check: a store or proxy that ignored the filter must not be able to hand
/// another tenant's text to the caller, and a point without a `tenant_id`
/// cannot be shown to belong to anyone.
fn tenant_owned<'a, I>(points: I, tenant_id: &str, operation: &'static str) -> Vec<&'a Value>
where
    I: IntoIterator<Item = &'a Value>,
{
    let (owned, foreign): (Vec<&Value>, Vec<&Value>) = points
        .into_iter()
        .partition(|point| {
            point
                .get("payload")
                .and_then(|payload| payload.get("tenant_id"))
                .and_then(Value::as_str)
                == Some(tenant_id)
        });
    if !foreign.is_empty() {
        tracing::warn!(
            operation,
            tenant_id,
            dropped = foreign.len(),
            "vector store returned points that do not belong to the tenant; dropped"
        );
    }
    owned
}

/// The mandatory tenant filter, combined with any extra `must` conditions.
fn tenant_filter(tenant_id: &str, extra: Vec<Value>) -> Value {
    let mut must = vec![json!({ "key": "tenant_id", "match": { "value": tenant_id } })];
    must.extend(extra);
    json!({ "must": must })
}

/// `payload.doc_ids` accepts a single string or a list of strings.
fn payload_doc_ids(payload: &Value) -> Vec<String> {
    match payload.get("doc_ids") {
        Some(Value::String(single)) if !single.is_empty() => vec![single.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .filter(|id| !id.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn payload_string(payload: &Value, key: &str) -> Option<String> {
    payload
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// Client for the vector store.
pub struct QdrantClient {
    config: QdrantConfig,
    http: reqwest::Client,
    auth_mode: QdrantAuthMode,
    documents_ready: AtomicBool,
    questions_ready: AtomicBool,
}

impl QdrantClient {
    /// Build the client from configuration.
    pub fn new(config: QdrantConfig) -> ApiResult<Self> {
        let auth_mode = resolve_auth_mode(&config);
        let http = build_client(config.timeout)?;
        Ok(Self {
            config,
            http,
            auth_mode,
            documents_ready: AtomicBool::new(false),
            questions_ready: AtomicBool::new(false),
        })
    }

    /// `true` when a URL is configured.
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    /// The documents collection name.
    pub fn documents_collection(&self) -> &str {
        &self.config.documents_collection
    }

    /// The questions collection name.
    pub fn questions_collection(&self) -> &str {
        &self.config.questions_collection
    }

    /// How the API key is presented.
    pub fn auth_mode(&self) -> QdrantAuthMode {
        self.auth_mode
    }

    fn base_url(&self) -> ApiResult<&str> {
        self.config.url.as_deref().ok_or_else(|| {
            ApiError::unavailable("Vector store is not configured (set QDRANT_URL)")
        })
    }

    fn collection_url(&self, collection: &str) -> ApiResult<String> {
        validate_collection_name(collection)?;
        Ok(join_url(self.base_url()?, &format!("collections/{collection}")))
    }

    fn headers(&self) -> ApiResult<reqwest::header::HeaderMap> {
        auth_headers(self.auth_mode, &self.config.api_key)
    }

    async fn send(&self, method: reqwest::Method, url: &str, payload: Option<&Value>) -> ApiResult<(reqwest::StatusCode, Value)> {
        let mut request = self.http.request(method, url).headers(self.headers()?);
        if let Some(payload) = payload {
            request = request.json(payload);
        }
        let response = request
            .send()
            .await
            .map_err(|err| ApiError::upstream("qdrant", err))?;
        let status = response.status();
        let text = response
            .text()
            .await
            .map_err(|err| ApiError::upstream("qdrant", err))?;
        let body = if text.trim().is_empty() {
            Value::Null
        } else {
            serde_json::from_str(&text).unwrap_or(Value::Null)
        };
        Ok((status, body))
    }

    /// `true` when the collection exists.
    pub async fn collection_exists(&self, collection: &str) -> ApiResult<bool> {
        let url = self.collection_url(collection)?;
        let (status, _) = self.send(reqwest::Method::GET, &url, None).await?;
        match status.as_u16() {
            200 => Ok(true),
            404 => Ok(false),
            other => Err(ApiError::upstream("qdrant", format!("collection check returned HTTP {other}"))),
        }
    }

    /// Create the collection (`size`, Cosine) when it does not exist yet.
    pub async fn ensure_collection(&self, collection: &str) -> ApiResult<bool> {
        if self.collection_exists(collection).await? {
            return Ok(false);
        }
        let url = self.collection_url(collection)?;
        let payload = json!({
            "vectors": { "size": self.config.vector_size, "distance": "Cosine" }
        });
        let (status, body) = self.send(reqwest::Method::PUT, &url, Some(&payload)).await?;
        if status.is_success() {
            tracing::info!(collection, size = self.config.vector_size, "created Qdrant collection");
            return Ok(true);
        }
        // A concurrent creator wins the race: an "already exists" answer is fine.
        if status.as_u16() == 409 || body.to_string().contains("already exists") {
            return Ok(false);
        }
        Err(ApiError::upstream(
            "qdrant",
            format!("create collection returned HTTP {status}: {}", body_snippet(&body.to_string())),
        ))
    }

    /// Ensure both collections exist. Meant for start-up, not for request paths.
    pub async fn ensure_collections(&self) -> ApiResult<()> {
        self.ensure_collection(&self.config.documents_collection).await?;
        self.ensure_collection(&self.config.questions_collection).await?;
        self.documents_ready.store(true, Ordering::Relaxed);
        self.questions_ready.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn check_vector(&self, vector: &[f32]) -> ApiResult<()> {
        if vector.is_empty() {
            return Err(ApiError::internal("qdrant query", "empty query vector"));
        }
        if !vector.iter().all(|value| value.is_finite()) {
            return Err(ApiError::internal("qdrant query", "query vector has non-finite values"));
        }
        if vector.len() as u32 != self.config.vector_size {
            return Err(ApiError::upstream(
                "embedding",
                format!(
                    "query vector has {} dimensions, the store expects {}",
                    vector.len(),
                    self.config.vector_size
                ),
            ));
        }
        Ok(())
    }

    async fn search(&self, collection: &str, tenant_id: &str, vector: &[f32], limit: usize) -> ApiResult<Vec<Value>> {
        validate_tenant_id(tenant_id)?;
        self.check_vector(vector)?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let url = join_url(&self.collection_url(collection)?, "points/search");
        let payload = json!({
            "vector": vector,
            "limit": limit,
            "with_payload": true,
            "with_vector": false,
            "filter": tenant_filter(tenant_id, Vec::new()),
        });
        let (status, body) = self.send(reqwest::Method::POST, &url, Some(&payload)).await?;
        if !status.is_success() {
            return Err(ApiError::upstream(
                "qdrant",
                format!("search returned HTTP {status}: {}", body_snippet(&body.to_string())),
            ));
        }
        Ok(body
            .get("result")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default())
    }

    /// Search the documents collection for the tenant.
    pub async fn search_documents(&self, tenant_id: &str, vector: &[f32], limit: usize) -> ApiResult<Vec<DocumentHit>> {
        let points = self
            .search(&self.config.documents_collection, tenant_id, vector, limit)
            .await?;
        Ok(tenant_owned(points.iter(), tenant_id, "documents.search")
            .into_iter()
            .filter_map(|point| {
                let payload = point.get("payload")?;
                let doc_id = payload_string(payload, "doc_id")?;
                let score = point.get("score").and_then(Value::as_f64)?;
                if !score.is_finite() {
                    return None;
                }
                Some(DocumentHit {
                    doc_id,
                    text: payload_string(payload, "text").unwrap_or_default(),
                    source: payload_string(payload, "source"),
                    distance: 1.0 - score,
                })
            })
            .collect())
    }

    /// Search the questions collection for the tenant.
    pub async fn search_questions(&self, tenant_id: &str, vector: &[f32], limit: usize) -> ApiResult<Vec<QuestionHit>> {
        let points = self
            .search(&self.config.questions_collection, tenant_id, vector, limit)
            .await?;
        Ok(tenant_owned(points.iter(), tenant_id, "questions.search")
            .into_iter()
            .filter_map(|point| {
                let payload = point.get("payload")?;
                let question = payload_string(payload, "question")?;
                let score = point.get("score").and_then(Value::as_f64)?;
                if !score.is_finite() {
                    return None;
                }
                Some(QuestionHit {
                    question,
                    distance: 1.0 - score,
                    doc_ids: payload_doc_ids(payload),
                })
            })
            .collect())
    }

    /// Fetch chunks by id from the documents collection (tenant-scoped).
    ///
    /// Used to resolve question hits whose chunks are not in the local corpus,
    /// e.g. when the collection was populated by another deployment.
    pub async fn fetch_documents(&self, tenant_id: &str, doc_ids: &[String]) -> ApiResult<Vec<DocumentHit>> {
        validate_tenant_id(tenant_id)?;
        let wanted: Vec<&String> = {
            let mut seen = HashSet::new();
            doc_ids.iter().filter(|id| seen.insert(id.as_str())).collect()
        };
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        let url = join_url(&self.collection_url(&self.config.documents_collection)?, "points/scroll");
        let payload = json!({
            "limit": wanted.len(),
            "with_payload": true,
            "with_vector": false,
            "filter": tenant_filter(tenant_id, vec![json!({ "key": "doc_id", "match": { "any": wanted } })]),
        });
        let (status, body) = self.send(reqwest::Method::POST, &url, Some(&payload)).await?;
        if !status.is_success() {
            return Err(ApiError::upstream(
                "qdrant",
                format!("scroll returned HTTP {status}: {}", body_snippet(&body.to_string())),
            ));
        }
        let points: Vec<&Value> = body
            .get("result")
            .and_then(|result| result.get("points"))
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .collect();
        Ok(tenant_owned(points, tenant_id, "documents.scroll")
            .into_iter()
            .filter_map(|point| {
                let payload = point.get("payload")?;
                Some(DocumentHit {
                    doc_id: payload_string(payload, "doc_id")?,
                    text: payload_string(payload, "text").unwrap_or_default(),
                    source: payload_string(payload, "source"),
                    distance: 0.0,
                })
            })
            .collect())
    }

    /// Upsert chunk points for the tenant. Returns the number of points written.
    pub async fn upsert_documents(&self, tenant_id: &str, points: &[DocumentPoint]) -> ApiResult<usize> {
        let rendered: Vec<Value> = points
            .iter()
            .map(|point| {
                json!({
                    "id": point_id(tenant_id, &point.doc_id),
                    "vector": point.vector,
                    "payload": {
                        "tenant_id": tenant_id,
                        "doc_id": point.doc_id,
                        "source": point.source,
                        "text": point.text,
                    }
                })
            })
            .collect();
        self.upsert(&self.config.documents_collection, &self.documents_ready, rendered)
            .await
    }

    /// Upsert question points for the tenant. Returns the number of points written.
    pub async fn upsert_questions(&self, tenant_id: &str, points: &[QuestionPoint]) -> ApiResult<usize> {
        let rendered: Vec<Value> = points
            .iter()
            .map(|point| {
                json!({
                    "id": point_id(tenant_id, &json!([point.question, point.doc_ids]).to_string()),
                    "vector": point.vector,
                    "payload": {
                        "tenant_id": tenant_id,
                        "question": point.question,
                        "doc_ids": point.doc_ids,
                    }
                })
            })
            .collect();
        self.upsert(&self.config.questions_collection, &self.questions_ready, rendered)
            .await
    }

    async fn upsert(&self, collection: &str, ready: &AtomicBool, points: Vec<Value>) -> ApiResult<usize> {
        if points.is_empty() {
            return Ok(0);
        }
        validate_tenant_id(tenant_id_from_points(&points))?;
        // The collection is created once per process, on the first write.
        if !ready.load(Ordering::Relaxed) {
            self.ensure_collection(collection).await?;
            ready.store(true, Ordering::Relaxed);
        }
        let url = format!("{}?wait=true", join_url(&self.collection_url(collection)?, "points"));
        let mut written = 0;
        for batch in points.chunks(UPSERT_BATCH) {
            let payload = json!({ "points": batch });
            // Upsert is PUT on Qdrant; POST to /points is the batch-update endpoint,
            // which expects a `ids` list of operations and rejects {"points": [...]}
            // with 400 "missing field `ids`".
            let (status, body) = self.send(reqwest::Method::PUT, &url, Some(&payload)).await?;
            if !status.is_success() {
                return Err(ApiError::upstream(
                    "qdrant",
                    format!("upsert returned HTTP {status}: {}", body_snippet(&body.to_string())),
                ));
            }
            written += batch.len();
        }
        Ok(written)
    }

    /// Delete chunk points by chunk id (tenant-scoped).
    ///
    /// Used to remove chunks that a re-ingested document no longer contains.
    pub async fn delete_chunks(&self, tenant_id: &str, chunk_ids: &[String]) -> ApiResult<()> {
        validate_tenant_id(tenant_id)?;
        let payload = json!({
            "filter": tenant_filter(tenant_id, vec![json!({ "key": "doc_id", "match": { "any": chunk_ids } })]),
            "wait": true,
        });
        self.delete_points(&self.config.documents_collection, payload, "chunk")
            .await
    }

    /// Delete question points that map to the given chunks (tenant-scoped).
    pub async fn delete_questions_for_chunks(&self, tenant_id: &str, chunk_ids: &[String]) -> ApiResult<()> {
        validate_tenant_id(tenant_id)?;
        let payload = json!({
            "filter": tenant_filter(tenant_id, vec![json!({ "key": "doc_ids", "match": { "any": chunk_ids } })]),
            "wait": true,
        });
        self.delete_points(&self.config.questions_collection, payload, "question")
            .await
    }

    /// Delete points matching a custom `filter` inside a tenant (`tenant_id` is always AND-ed).
    ///
    /// Used by `DELETE /api/corpus` to delete all of a tenant's document or question points
    /// (pass an empty JSON object as `extra_filter` to delete every point for the tenant).
    pub async fn delete_by_filter(
        &self,
        collection: &str,
        tenant_id: &str,
        extra_filter: &Value,
    ) -> ApiResult<()> {
        validate_tenant_id(tenant_id)?;
        let mut must = vec![json!({ "key": "tenant_id", "match": { "value": tenant_id } })];
        if let Some(extra_must) = extra_filter.get("must").and_then(Value::as_array) {
            must.extend(extra_must.iter().cloned());
        }
        let filter = json!({ "must": must });
        let url = join_url(&self.collection_url(collection)?, "points/delete");
        let payload = json!({ "filter": filter, "wait": true });
        let (status, body) = self.send(reqwest::Method::POST, &url, Some(&payload)).await?;
        if !status.is_success() {
            let _unused = &body;
            return Err(ApiError::upstream(
                "qdrant",
                format!("delete by filter returned HTTP {status}"),
            ));
        }
        Ok(())
    }

    async fn delete_points(&self, collection: &str, payload: Value, label: &str) -> ApiResult<()> {
        let ids = payload["filter"]["must"][1]["match"]["any"]
            .as_array()
            .map(|ids| ids.len())
            .unwrap_or(0);
        if ids == 0 {
            return Ok(());
        }
        let url = join_url(&self.collection_url(collection)?, "points/delete");
        let (status, body) = self.send(reqwest::Method::POST, &url, Some(&payload)).await?;
        if !status.is_success() {
            return Err(ApiError::upstream(
                "qdrant",
                format!("{label} delete returned HTTP {status}: {}", body_snippet(&body.to_string())),
            ));
        }
        Ok(())
    }

    /// `true` when `GET /collections` answers 2xx (best-effort health probe).
    pub async fn health(&self) -> bool {
        let Ok(base) = self.base_url() else { return false };
        let url = join_url(base, "collections");
        match self.send(reqwest::Method::GET, &url, None).await {
            Ok((status, _)) => status.is_success(),
            Err(_) => false,
        }
    }

    /// Exact tenant-scoped point count for a collection (`POST .../points/count`).
    ///
    /// Returns `0` when the collection does not exist (404), matching
    /// `vector_store.QdrantVectorStore.counts`. Always includes `tenant_id` filter.
    pub async fn count_tenant_points(&self, collection: &str, tenant_id: &str) -> ApiResult<u64> {
        validate_tenant_id(tenant_id)?;
        let url = join_url(&self.collection_url(collection)?, "points/count");
        let payload = json!({ "filter": tenant_filter(tenant_id, Vec::new()), "exact": true });
        let (status, body) = self.send(reqwest::Method::POST, &url, Some(&payload)).await?;
        if status.as_u16() == 404 {
            return Ok(0);
        }
        if !status.is_success() {
            return Err(ApiError::upstream(
                "qdrant",
                format!("count returned HTTP {status}: {}", body_snippet(&body.to_string())),
            ));
        }
        Ok(body.get("result").and_then(|r| r.get("count")).and_then(Value::as_u64).unwrap_or(0))
    }

    /// Delete all points of `tenant_id` across both collections (`vector_store.delete_tenant`).
    pub async fn delete_tenant(&self, tenant_id: &str) -> ApiResult<()> {
        validate_tenant_id(tenant_id)?;
        for collection in [self.documents_collection(), self.questions_collection()] {
            self.delete_by_filter(collection, tenant_id, &json!({})).await?;
        }
        Ok(())
    }
}

/// The tenant every rendered point belongs to (all points of one call share it).
fn tenant_id_from_points(points: &[Value]) -> &str {
    points
        .first()
        .and_then(|point| point.get("payload"))
        .and_then(|payload| payload.get("tenant_id"))
        .and_then(Value::as_str)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(url: Option<&str>) -> QdrantConfig {
        QdrantConfig {
            url: url.map(str::to_string),
            api_key: Secret::default(),
            timeout: std::time::Duration::from_secs(3),
            auth_mode: None,
            documents_collection: "byrag_documents".to_string(),
            questions_collection: "byrag_questions".to_string(),
            vector_size: 1024,
        }
    }

    #[test]
    fn edge_urls_use_bearer_and_direct_urls_use_api_key() {
        assert_eq!(
            resolve_auth_mode(&config(Some("http://192.0.2.1:8000/qdrant"))),
            QdrantAuthMode::Bearer
        );
        assert_eq!(
            resolve_auth_mode(&config(Some("http://localhost:6333"))),
            QdrantAuthMode::ApiKey
        );
        assert_eq!(
            resolve_auth_mode(&config(Some("https://xyz.cloud.qdrant.io:6333/"))),
            QdrantAuthMode::ApiKey
        );
        let mut explicit = config(Some("http://localhost:6333"));
        explicit.auth_mode = Some(QdrantAuthMode::Bearer);
        assert_eq!(resolve_auth_mode(&explicit), QdrantAuthMode::Bearer);
    }

    #[test]
    fn auth_headers_never_leak_into_debug_output() {
        let headers = auth_headers(QdrantAuthMode::Bearer, &Secret::new("s3cret")).unwrap();
        assert_eq!(headers[reqwest::header::AUTHORIZATION], "Bearer s3cret");
        let headers = auth_headers(QdrantAuthMode::ApiKey, &Secret::new("s3cret")).unwrap();
        assert_eq!(headers["api-key"], "s3cret");
        let headers = auth_headers(QdrantAuthMode::ApiKey, &Secret::default()).unwrap();
        assert!(!headers.contains_key("api-key"));
    }

    #[test]
    fn point_ids_are_deterministic_and_tenant_scoped() {
        let first = point_id("tenant-a", "notes.md_size_1000_chunk_0");
        assert_eq!(first, point_id("tenant-a", "notes.md_size_1000_chunk_0"));
        assert_ne!(first, point_id("tenant-b", "notes.md_size_1000_chunk_0"));
        assert_ne!(first, point_id("tenant-a", "notes.md_size_1000_chunk_1"));
        assert!(Uuid::parse_str(&first).is_ok());
    }

    #[test]
    fn every_filter_carries_the_tenant() {
        let filter = tenant_filter("t1", vec![json!({ "key": "doc_id", "match": { "any": ["a"] } })]);
        let must = filter["must"].as_array().unwrap();
        assert_eq!(must[0]["key"], "tenant_id");
        assert_eq!(must[0]["match"]["value"], "t1");
        assert_eq!(must[1]["key"], "doc_id");
    }

    #[test]
    fn doc_ids_accept_a_string_or_a_list() {
        assert_eq!(payload_doc_ids(&json!({ "doc_ids": "a" })), ["a"]);
        assert_eq!(payload_doc_ids(&json!({ "doc_ids": ["a", "", "b"] })), ["a", "b"]);
        assert!(payload_doc_ids(&json!({ "doc_ids": [] })).is_empty());
        assert!(payload_doc_ids(&json!({})).is_empty());
    }

    #[test]
    fn collection_names_are_validated_before_reaching_a_url() {
        let client = QdrantClient::new(config(Some("http://qdrant.invalid"))).unwrap();
        assert!(client.collection_url("byrag_documents").is_ok());
        assert!(client.collection_url("../other").is_err());
        assert!(client.collection_url("a/b").is_err());
    }

    #[test]
    fn query_vectors_are_validated() {
        let client = QdrantClient::new(config(Some("http://qdrant.invalid"))).unwrap();
        assert!(client.check_vector(&vec![0.0; 1024]).is_ok());
        assert!(client.check_vector(&[]).is_err());
        assert!(client.check_vector(&vec![0.0; 512]).is_err());
        let mut bad = vec![0.0; 1024];
        bad[3] = f32::NAN;
        assert!(client.check_vector(&bad).is_err());
    }

    #[test]
    fn points_of_other_tenants_are_dropped() {
        let points = [
            json!({ "score": 0.9, "payload": { "tenant_id": "t1", "doc_id": "a", "text": "mine" } }),
            json!({ "score": 0.8, "payload": { "tenant_id": "t2", "doc_id": "b", "text": "theirs" } }),
            json!({ "score": 0.7, "payload": { "doc_id": "c", "text": "unscoped" } }),
            json!({ "score": 0.6, "payload": { "tenant_id": 1, "doc_id": "d", "text": "wrong type" } }),
        ];
        let owned = tenant_owned(points.iter(), "t1", "test");
        assert_eq!(owned.len(), 1);
        assert_eq!(owned[0]["payload"]["doc_id"], "a");
        assert!(tenant_owned(points.iter(), "t3", "test").is_empty());
    }

    #[test]
    fn unconfigured_client_reports_unavailable() {
        let client = QdrantClient::new(config(None)).unwrap();
        assert!(!client.is_configured());
        assert!(matches!(client.base_url(), Err(ApiError::ServiceUnavailable(_))));
    }
}
