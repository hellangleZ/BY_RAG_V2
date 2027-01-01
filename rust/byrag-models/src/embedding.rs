//! OpenAI-compatible embeddings client (`POST <base>/embeddings`).

use std::sync::Arc;

use futures_util::stream::{self, StreamExt, TryStreamExt};
use serde::Deserialize;

use crate::config::EmbeddingConfig;
use crate::error::ModelError;
use crate::http;

/// Maximum number of embedding batches in flight at once.
const MAX_CONCURRENT_BATCHES: usize = 4;

const SERVICE: &str = "embedding";

#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    #[serde(default)]
    data: Vec<EmbeddingDatum>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingDatum {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    embedding: Vec<f32>,
}

/// Client for an OpenAI-compatible embeddings endpoint.
///
/// Clone is cheap: the inner state is shared.
#[derive(Debug, Clone)]
pub struct EmbeddingClient {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    http: reqwest::Client,
    url: String,
    api_key: crate::config::Secret,
    model: String,
    batch_size: usize,
    query_prefix: String,
}

impl EmbeddingClient {
    /// Build the client from environment variables.
    pub fn from_env() -> Result<Self, ModelError> {
        Self::new(EmbeddingConfig::from_env())
    }

    /// Build the client from an explicit configuration.
    pub fn new(cfg: EmbeddingConfig) -> Result<Self, ModelError> {
        let base = cfg
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|b| !b.is_empty());
        let base = match base {
            Some(b) => b.trim_end_matches('/'),
            None => {
                return Err(ModelError::NotConfigured {
                    service: SERVICE,
                    reason: "EMBEDDING_BASE_URL is not set".to_string(),
                })
            }
        };
        let inner = Inner {
            http: http::build_client(SERVICE, cfg.timeout)?,
            url: http::join(base, "embeddings"),
            api_key: cfg.api_key,
            model: cfg.model,
            batch_size: cfg.batch_size.max(1),
            query_prefix: cfg.query_prefix,
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Model name sent with every request.
    pub fn model(&self) -> &str {
        &self.inner.model
    }

    /// Texts per request.
    pub fn batch_size(&self) -> usize {
        self.inner.batch_size
    }

    /// Embed `texts`, preserving input order.
    ///
    /// Texts are split into batches of `EMBEDDING_BATCH_SIZE`, sent with at
    /// most four batches in flight, and stitched back together in order. When
    /// `is_query` is set, [`EmbeddingConfig::query_prefix`] is prepended to
    /// every text that does not already start with it.
    ///
    /// Returns an error when a batch fails, when the response length does not
    /// match the request, when `data[i].index` is not the permutation of
    /// `0..n`, when a vector is empty or contains NaN/infinity, or when
    /// dimensions differ across texts.
    pub async fn embed(
        &self,
        texts: &[String],
        is_query: bool,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let prepared = self.prepare(texts, is_query);
        let batches: Vec<&[String]> = prepared.chunks(self.inner.batch_size).collect();
        tracing::debug!(
            texts = prepared.len(),
            batches = batches.len(),
            is_query,
            "embedding texts"
        );

        // `buffer_unordered` yields batches as they finish, so sort them back
        // into request order before stitching.
        let mut results: Vec<(usize, Vec<Vec<f32>>)> = stream::iter(
            batches.into_iter().enumerate(),
        )
        .map(|(idx, batch)| async move { self.embed_batch(idx, batch).await.map(|v| (idx, v)) })
        .buffer_unordered(MAX_CONCURRENT_BATCHES)
        .try_collect()
        .await?;
        results.sort_by_key(|(idx, _)| *idx);

        let mut vectors = Vec::with_capacity(prepared.len());
        for (_, batch) in results {
            vectors.extend(batch);
        }
        validate_dimensions(&vectors)?;
        Ok(vectors)
    }

    /// Apply the sanitising and query-prefix rules used before sending.
    fn prepare(&self, texts: &[String], is_query: bool) -> Vec<String> {
        let prefix = self.inner.query_prefix.as_str();
        texts
            .iter()
            .map(|text| {
                let trimmed = text.trim();
                let base = if trimmed.is_empty() { " " } else { trimmed };
                if is_query && !prefix.is_empty() && !base.starts_with(prefix) {
                    format!("{prefix}{base}")
                } else {
                    base.to_string()
                }
            })
            .collect()
    }

    async fn embed_batch(
        &self,
        batch_idx: usize,
        batch: &[String],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let body = serde_json::json!({
            "input": batch,
            "model": self.inner.model,
        });
        let req =
            http::bearer(self.inner.http.post(&self.inner.url), &self.inner.api_key).json(&body);
        let resp = req.send().await.map_err(|e| http::transport(SERVICE, e))?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        let parsed: EmbeddingResponse = http::read_json(SERVICE, resp).await?;
        order_batch(batch_idx, batch.len(), parsed)
    }
}

/// Validate one batch response and return its vectors in request order.
fn order_batch(
    batch_idx: usize,
    expected: usize,
    parsed: EmbeddingResponse,
) -> Result<Vec<Vec<f32>>, ModelError> {
    let n = parsed.data.len();
    if n != expected {
        return Err(http::invalid(
            SERVICE,
            format!("batch {batch_idx}: sent {expected} texts but received {n} vectors"),
        ));
    }

    let mut slots: Vec<Option<Vec<f32>>> = vec![None; n];
    for (position, datum) in parsed.data.into_iter().enumerate() {
        let index = datum.index.unwrap_or(position);
        if index >= n {
            return Err(http::invalid(
                SERVICE,
                format!("batch {batch_idx}: data[{position}].index {index} is out of range 0..{n}"),
            ));
        }
        if slots[index].is_some() {
            return Err(http::invalid(
                SERVICE,
                format!("batch {batch_idx}: duplicate index {index}"),
            ));
        }
        if datum.embedding.is_empty() {
            return Err(http::invalid(
                SERVICE,
                format!("batch {batch_idx}: vector at index {index} is empty"),
            ));
        }
        if datum.embedding.iter().any(|v| !v.is_finite()) {
            return Err(http::invalid(
                SERVICE,
                format!("batch {batch_idx}: vector at index {index} contains NaN or infinity"),
            ));
        }
        slots[index] = Some(datum.embedding);
    }

    slots
        .into_iter()
        .enumerate()
        .map(|(index, slot)| {
            slot.ok_or_else(|| {
                http::invalid(
                    SERVICE,
                    format!("batch {batch_idx}: missing vector for index {index}"),
                )
            })
        })
        .collect()
}

/// Reject vectors whose dimensions differ from the first one.
fn validate_dimensions(vectors: &[Vec<f32>]) -> Result<(), ModelError> {
    let Some(first) = vectors.first() else {
        return Ok(());
    };
    let dim = first.len();
    match vectors.iter().position(|v| v.len() != dim) {
        Some(pos) => Err(http::invalid(
            SERVICE,
            format!(
                "dimension mismatch: text 0 has {dim} dimensions but text {pos} has {}",
                vectors[pos].len()
            ),
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn datum(index: usize, len: usize) -> EmbeddingDatum {
        EmbeddingDatum {
            index: Some(index),
            embedding: vec![0.0; len],
        }
    }

    #[test]
    fn out_of_order_indices_are_restored() {
        let parsed = EmbeddingResponse {
            data: vec![datum(2, 3), datum(0, 3), datum(1, 3)],
        };
        let out = order_batch(0, 3, parsed).expect("ordered");
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn wrong_count_is_an_error() {
        let parsed = EmbeddingResponse {
            data: vec![datum(0, 3)],
        };
        assert!(order_batch(0, 2, parsed).is_err());
    }

    #[test]
    fn out_of_range_and_duplicate_indices_are_errors() {
        let parsed = EmbeddingResponse {
            data: vec![datum(0, 3), datum(5, 3)],
        };
        assert!(order_batch(0, 2, parsed).is_err());
        let parsed = EmbeddingResponse {
            data: vec![datum(0, 3), datum(0, 3)],
        };
        assert!(order_batch(0, 2, parsed).is_err());
    }

    #[test]
    fn empty_and_non_finite_vectors_are_errors() {
        let parsed = EmbeddingResponse {
            data: vec![datum(0, 0)],
        };
        assert!(order_batch(0, 1, parsed).is_err());
        let parsed = EmbeddingResponse {
            data: vec![EmbeddingDatum {
                index: Some(0),
                embedding: vec![1.0, f32::NAN],
            }],
        };
        assert!(order_batch(0, 1, parsed).is_err());
    }

    #[test]
    fn dimension_mismatch_across_texts_is_an_error() {
        assert!(validate_dimensions(&[vec![0.0; 4], vec![0.0; 4]]).is_ok());
        assert!(validate_dimensions(&[vec![0.0; 4], vec![0.0; 3]]).is_err());
        assert!(validate_dimensions(&[]).is_ok());
    }
}
