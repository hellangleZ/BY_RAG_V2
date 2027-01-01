//! Embedding client for an OpenAI-compatible `POST /embeddings` endpoint.
//!
//! Texts are de-duplicated, split into batches of `EMBEDDING_BATCH_SIZE`, and
//! the batches are sent with bounded concurrency (`EMBEDDING_MAX_WORKERS`).
//! Results are re-ordered by the `index` field of each item and validated
//! (finite numbers, consistent dimension, one vector per input).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use futures_util::stream::{self, StreamExt};
use tokio::sync::Semaphore;
use serde_json::{json, Value};

use super::{body_snippet, build_client, json_headers};
use crate::config::EmbeddingConfig;
use crate::error::{ApiError, ApiResult};
use crate::util::join_url;

/// Everything one embedding batch needs. It is owned and cheap to clone, so the
/// future of a batch borrows nothing from the caller.
#[derive(Clone)]
struct BatchRequest {
    http: reqwest::Client,
    url: String,
    headers: reqwest::header::HeaderMap,
    model: String,
    api_version: String,
    azure: bool,
    /// Process-wide (per client instance) gate on concurrent upstream requests:
    /// shared across ALL concurrent queries/writes, not just within one call.
    semaphore: Arc<Semaphore>,
}

impl BatchRequest {
    async fn embed(self, batch: Vec<String>) -> ApiResult<Vec<Vec<f32>>> {
        let _permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ApiError::upstream("embedding", "concurrency semaphore closed"))?;
        let expected = batch.len();
        let (url, headers) = if self.azure {
            let (u, h) = azure_request(&self.url, &self.model, &self.api_version, &self.headers)?;
            (u, h)
        } else {
            (self.url.clone(), self.headers.clone())
        };
        let payload = json!({ "input": batch, "model": self.model });
        let response = self
            .http
            .post(&url)
            .headers(headers)
            .json(&payload)
            .send()
            .await
            .map_err(|err| ApiError::upstream("embedding", err))?;
        if !response.status().is_success() {
            let status = response.status();
            let snippet = body_snippet(&response.text().await.unwrap_or_default());
            return Err(ApiError::upstream("embedding", format!("HTTP {status}: {snippet}")));
        }
        let body: Value = response
            .json()
            .await
            .map_err(|err| ApiError::upstream("embedding", format!("invalid JSON body: {err}")))?;
        parse_embeddings(&body, expected)
    }
}

/// Client for the embedding service.
pub struct EmbeddingClient {
    config: EmbeddingConfig,
    http: reqwest::Client,
    semaphore: Arc<Semaphore>,
    /// Embedding cache (`runtime_cache`): L1 (+ Redis L2 when `REDIS_URL` is set).
    cache: Arc<crate::cache_tiered::TieredCache>,
}

impl EmbeddingClient {
    /// Build the client from configuration. Upstream concurrency across ALL
    /// concurrent queries and builds is bounded by `config.max_workers`
    /// (`EMBEDDING_MAX_WORKERS`, default `4`).
    pub fn new(config: EmbeddingConfig) -> ApiResult<Self> {
        let http = build_client(config.timeout)?;
        let semaphore = Arc::new(Semaphore::new(config.max_workers.max(1)));
        Ok(Self {
            config,
            http,
            semaphore,
            cache: Arc::new(crate::cache_tiered::TieredCache::new(
                Duration::from_secs(3600),
                std::env::var("EMBED_CACHE_SIZE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048).max(1),
                std::path::PathBuf::from("./tenant_data/cache"),
            )),
        })
    }

    /// Override the maximum number of concurrent upstream `/embeddings`
    /// requests (clamped to `1..=64`, default `4`).
    pub fn with_max_concurrency(mut self, max_concurrency: usize) -> Self {
        let limit = max_concurrency.clamp(1, 64);
        self.config.max_workers = limit;
        self.semaphore = Arc::new(Semaphore::new(limit));
        self
    }

    /// Configured upstream concurrency limit.
    pub fn max_concurrency(&self) -> usize {
        self.config.max_workers
    }

    /// `true` when a base URL is configured.
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    /// The configured model name.
    pub fn model(&self) -> &str {
        &self.config.model
    }

    /// Embed one query, applying `EMBEDDING_QUERY_PREFIX`.
    pub async fn embed_query(&self, query: &str) -> ApiResult<Vec<f32>> {
        self.embed_query_with_prefix(query, None).await
    }

    /// Embed one query, optionally overriding `query_prefix` (from `vectorizer_params.query_prefix`).
    pub async fn embed_query_with_prefix(&self, query: &str, prefix: Option<&str>) -> ApiResult<Vec<f32>> {
        let p = prefix.unwrap_or(&self.config.query_prefix);
        let prefixed = if p.is_empty() || query.starts_with(p) { query.to_string() } else { format!("{p}{query}") };
        let mut vectors = self.embed_documents(&[prefixed.as_str()]).await?;
        vectors
            .pop()
            .ok_or_else(|| ApiError::upstream("embedding", "no vector returned for the query"))
    }

    /// Embed documents (no query prefix), preserving input order.
    pub async fn embed_documents(&self, texts: &[&str]) -> ApiResult<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let azure = self.config.provider == "azure_openai";
        let base = self.config.base_url.as_deref().ok_or_else(|| {
            ApiError::unavailable("Embedding is not configured (set EMBEDDING_BASE_URL)")
        })?;
        let url = join_url(base, "embeddings");
        let headers = if azure {
            let mut h = reqwest::header::HeaderMap::new();
            h.insert(
                reqwest::header::CONTENT_TYPE,
                reqwest::header::HeaderValue::from_static("application/json"),
            );
            if !self.config.api_key.is_empty() {
                let v = reqwest::header::HeaderValue::from_str(self.config.api_key.expose())
                    .map_err(|_| ApiError::internal("api-key header", "invalid characters"))?;
                h.insert("api-key", v);
            }
            h
        } else {
            json_headers(&self.config.api_key)?
        };
        let model_tag = if azure {
            format!("azure:{}:{}", base.trim_end_matches('/'), self.config.model)
        } else {
            format!("oai_compat:{}:{}", base.trim_end_matches('/'), self.config.model)
        };

        // 1. De-duplicate sanitized texts (Python `_embedding_batches` groups by sanitized text).
        let mut unique: Vec<String> = Vec::new();
        let mut input_unique_idx: Vec<usize> = Vec::with_capacity(texts.len());
        for text in texts {
            let sanitized = sanitize(text).to_string();
            let idx = match unique.iter().position(|u| *u == sanitized) {
                Some(existing) => existing,
                None => {
                    unique.push(sanitized);
                    unique.len() - 1
                }
            };
            input_unique_idx.push(idx);
        }

        // 2. Look up cache (L1 first, optional Redis L2) for each unique text.
        let lookups: Vec<_> = unique
            .iter()
            .map(|text| {
                let cache = Arc::clone(&self.cache);
                let key = crate::cache_tiered::TieredCache::make_embedding_key(&model_tag, text);
                async move { cache.get_embedding(&key).await }
            })
            .collect();
        let hits = futures_util::future::join_all(lookups).await;
        let mut unique_vectors: Vec<Option<Vec<f32>>> = hits;
        let missing_texts: Vec<String> = unique
            .iter()
            .zip(unique_vectors.iter())
            .filter(|(_, slot)| slot.is_none())
            .map(|(text, _)| text.clone())
            .collect();

        // 3. Batch only cache misses, bounded by the shared semaphore + max_workers.
        if !missing_texts.is_empty() {
            let batch_request = BatchRequest {
                http: self.http.clone(),
                url,
                headers,
                model: self.config.model.clone(),
                api_version: self.config.api_version.clone(),
                azure,
                semaphore: Arc::clone(&self.semaphore),
            };
            let batches: Vec<Vec<String>> = missing_texts
                .chunks(self.config.batch_size.max(1))
                .map(|batch| batch.to_vec())
                .collect();
            let batch_outputs = stream::iter(batches.into_iter().map(|batch| {
                let batch_request = batch_request.clone();
                async move { batch_request.embed(batch).await }
            }))
            .buffer_unordered(self.config.max_workers.max(1))
            .collect::<Vec<ApiResult<Vec<Vec<f32>>>>>()
            .await
            .into_iter()
            .collect::<ApiResult<Vec<_>>>()?;

            // Validate every batch shape + cross-batch dimension consistency (Python `_embedding_batches`).
            let mut dimension: Option<usize> = None;
            let mut computed: HashMap<String, Vec<f32>> = HashMap::with_capacity(missing_texts.len());
            for (batch_texts, rows) in missing_texts
                .chunks(self.config.batch_size.max(1))
                .zip(batch_outputs)
            {
                if rows.len() != batch_texts.len() || rows.iter().any(|r| r.is_empty()) {
                    return Err(ApiError::upstream(
                        "embedding",
                        "Embedding service returned the wrong number of vectors.",
                    ));
                }
                for row in &rows {
                    if !row.iter().all(|v| v.is_finite()) {
                        return Err(ApiError::upstream(
                            "embedding",
                            "Embedding service returned invalid vector values or dimensions.",
                        ));
                    }
                    match dimension {
                        None => dimension = Some(row.len()),
                        Some(d) if d != row.len() => {
                            return Err(ApiError::upstream(
                                "embedding",
                                "Embedding dimensions differ between batches.",
                            ));
                        }
                        Some(_) => {}
                    }
                }
                for (text, vec) in batch_texts.iter().zip(rows) {
                    computed.insert(text.clone(), vec);
                }
            }

            // Persist computed embeddings in L1/L2 and fill cache-miss slots.
            for text in &missing_texts {
                if let Some(vec) = computed.get(text) {
                    let key = crate::cache_tiered::TieredCache::make_embedding_key(&model_tag, text);
                    self.cache.set_embedding(&key, vec, 3600).await;
                }
            }
            for (text, slot) in unique.iter().zip(unique_vectors.iter_mut()) {
                if slot.is_none() {
                    *slot = computed.get(text).cloned();
                }
            }
        }

        unique_vectors
            .into_iter()
            .map(|slot| slot.ok_or_else(|| ApiError::upstream("embedding", "expected vector missing from results")))
            .collect::<ApiResult<Vec<Vec<f32>>>>()
            .and_then(|unique_vecs| {
                input_unique_idx
                    .into_iter()
                    .map(|idx| {
                        unique_vecs.get(idx).cloned().ok_or_else(|| {
                            ApiError::upstream("embedding", "embedding index out of bounds")
                        })
                    })
                    .collect()
            })
    }
}

fn percent_encode_segment(raw: &str) -> String {
    let mut out = String::new();
    for b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(*b, b'-' | b'_' | b'.' | b'~') {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn azure_request(
    base: &str,
    model: &str,
    version: &str,
    headers: &reqwest::header::HeaderMap,
) -> ApiResult<(String, reqwest::header::HeaderMap)> {
    let clean = base.trim_end_matches('/');
    let url = if clean.contains("/openai/deployments/") {
        let clean = clean.trim_end_matches("/embeddings");
        format!("{clean}/embeddings?api-version={version}")
    } else {
        format!("{clean}/openai/deployments/{}/embeddings?api-version={version}", percent_encode_segment(model))
    };
    Ok((url, headers.clone()))
}

/// Compute the embedding cache key (`runtime_cache.make_embedding_key`, `byrag:emb:<sha256[:32]>`).
pub fn make_embedding_cache_key(model_tag: &str, text: &str) -> String {
    crate::cache_tiered::TieredCache::make_embedding_key(model_tag, text)
}

/// Empty text is replaced by a single space, which every embedding API accepts.
fn sanitize(text: &str) -> &str {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        " "
    } else {
        trimmed
    }
}

/// Parse an OpenAI-compatible embeddings body: `{"data": [{"index": 0, "embedding": [...]}]}`.
///
/// Items are ordered by `index`; a missing `index` falls back to the response
/// order. Every vector must be non-empty, finite and of the same dimension.
pub fn parse_embeddings(body: &Value, expected: usize) -> ApiResult<Vec<Vec<f32>>> {
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::upstream("embedding", "response has no data array"))?;
    if data.len() != expected {
        return Err(ApiError::upstream(
            "embedding",
            format!("expected {expected} embeddings, received {}", data.len()),
        ));
    }

    // Python `_ordered_vectors`: either EVERY item omits `index` (order preserved)
    // or EVERY item carries a valid integer `index` covering 0..expected; mixed -> error.
    let omitted: usize = data
        .iter()
        .filter(|item| matches!(item.get("index"), None | Some(Value::Null)))
        .count();
    if omitted > 0 && omitted < data.len() {
        return Err(ApiError::upstream(
            "embedding",
            "Embedding response contains missing or duplicate indices.",
        ));
    }

    let mut items: Vec<(usize, &Value)> = Vec::with_capacity(data.len());
    for (position, item) in data.iter().enumerate() {
        let raw_index = match item.get("index") {
            None | Some(Value::Null) => position,
            Some(v) => v.as_u64().and_then(|u| usize::try_from(u).ok()).ok_or_else(|| {
                ApiError::upstream("embedding", format!("non-integer embedding index at position {position}"))
            })?,
        };
        items.push((raw_index, item));
    }
    items.sort_by_key(|(index, _)| *index);
    // Reject duplicate, missing or out-of-range indices: never write a mis-mapped vector.
    for (expected_pos, (index, _)) in items.iter().enumerate() {
        if *index != expected_pos || *index >= expected {
            return Err(ApiError::upstream(
                "embedding",
                format!("invalid or duplicate embedding index {index} (expected 0..{expected})"),
            ));
        }
    }

    let mut dimension: Option<usize> = None;
    let mut vectors = Vec::with_capacity(items.len());
    for (index, item) in items {
        let values = item
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| ApiError::upstream("embedding", format!("item {index} has no embedding")))?;
        if values.is_empty() {
            return Err(ApiError::upstream("embedding", format!("item {index} has an empty embedding")));
        }
        let mut vector = Vec::with_capacity(values.len());
        for value in values {
            let number = value
                .as_f64()
                .filter(|number| number.is_finite())
                .ok_or_else(|| ApiError::upstream("embedding", format!("item {index} has a non-numeric value")))?;
            vector.push(number as f32);
        }
        match dimension {
            None => dimension = Some(vector.len()),
            Some(expected_dimension) if expected_dimension != vector.len() => {
                return Err(ApiError::upstream(
                    "embedding",
                    format!(
                        "inconsistent dimensions: {} and {}",
                        expected_dimension,
                        vector.len()
                    ),
                ));
            }
            Some(_) => {}
        }
        vectors.push(vector);
    }
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embeddings_are_ordered_by_index() {
        let body = json!({
            "data": [
                { "index": 1, "embedding": [0.3, 0.4] },
                { "index": 0, "embedding": [0.1, 0.2] }
            ]
        });
        let vectors = parse_embeddings(&body, 2).unwrap();
        assert_eq!(vectors[0], vec![0.1, 0.2]);
        assert_eq!(vectors[1], vec![0.3, 0.4]);
    }

    #[test]
    fn missing_index_falls_back_to_response_order() {
        let body = json!({ "data": [{ "embedding": [1.0] }, { "embedding": [2.0] }] });
        let vectors = parse_embeddings(&body, 2).unwrap();
        assert_eq!(vectors, vec![vec![1.0], vec![2.0]]);
    }

    #[test]
    fn malformed_responses_are_rejected() {
        assert!(parse_embeddings(&json!({}), 1).is_err());
        assert!(parse_embeddings(&json!({ "data": [] }), 1).is_err());
        assert!(parse_embeddings(&json!({ "data": [{ "index": 0 }] }), 1).is_err());
        assert!(parse_embeddings(&json!({ "data": [{ "index": 0, "embedding": [] }] }), 1).is_err());
        assert!(parse_embeddings(&json!({ "data": [{ "index": 0, "embedding": ["x"] }] }), 1).is_err());
        let mixed = json!({ "data": [
            { "index": 0, "embedding": [1.0, 2.0] },
            { "index": 1, "embedding": [1.0] }
        ]});
        assert!(parse_embeddings(&mixed, 2).is_err());
    }

    #[test]
    fn blank_text_is_replaced_by_a_space() {
        assert_eq!(sanitize("  "), " ");
        assert_eq!(sanitize("  hello "), "hello");
    }

    #[test]
    fn rejects_duplicate_and_out_of_range_indices() {
        let dup = serde_json::json!({
            "data": [
                {"index": 0, "embedding": [1.0, 0.0]},
                {"index": 0, "embedding": [0.0, 1.0]},
                {"index": 2, "embedding": [0.5, 0.5]}
            ]
        });
        assert!(parse_embeddings(&dup, 3).is_err());
        let oob = serde_json::json!({
            "data": [
                {"index": 0, "embedding": [1.0, 0.0]},
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 5, "embedding": [0.5, 0.5]}
            ]
        });
        assert!(parse_embeddings(&oob, 3).is_err());
        let mixed = json!({ "data": [{"index": 0, "embedding": [1.0]}, {"embedding": [2.0]}] });
        assert!(parse_embeddings(&mixed, 2).is_err(), "mixed missing index rejected like Python _ordered_vectors");
    }

    #[tokio::test]
    async fn shared_semaphore_bounds_inflight_across_concurrent_callers() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let inflight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let inf_srv = Arc::clone(&inflight);
        let pk_srv = Arc::clone(&peak);
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { break };
                let inf = Arc::clone(&inf_srv);
                let pk = Arc::clone(&pk_srv);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 { return; }
                    let now = inf.fetch_add(1, Ordering::SeqCst) + 1;
                    pk.fetch_max(now, Ordering::SeqCst);
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    inf.fetch_sub(1, Ordering::SeqCst);
                    let body = r#"{"data":[{"index":0,"embedding":[0.1,0.2,0.3]}]}"#;
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body);
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });

        let mut env = std::collections::HashMap::new();
        env.insert("EMBEDDING_BASE_URL".to_string(), format!("http://{addr}/v1"));
        env.insert("EMBEDDING_MODEL".to_string(), "test-model".to_string());
        env.insert("EMBEDDING_MAX_WORKERS".to_string(), "2".to_string());
        let cfg = crate::config::Config::from_lookup(|k| env.get(k).cloned()).embedding;
        assert_eq!(cfg.max_workers, 2);
        let client = std::sync::Arc::new(EmbeddingClient::new(cfg).unwrap().with_max_concurrency(2));
        assert_eq!(client.max_concurrency(), 2);

        // Fire 8 concurrent embed_query calls through the SAME client instance.
        let handles: Vec<_> = (0..8).map(|i| {
            let c = std::sync::Arc::clone(&client);
            tokio::spawn(async move { c.embed_query(&format!("query-{i}")).await.unwrap() })
        }).collect();
        for h in handles { h.await.unwrap(); }
        assert_eq!(peak.load(Ordering::SeqCst), 2, "in-flight HTTP requests must never exceed the configured limit of 2");
    }
}
