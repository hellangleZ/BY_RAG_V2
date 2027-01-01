//! OpenAI-compatible embedding client (Jina, vLLM, ...).

use std::time::Duration;

use std::sync::Arc;

use futures_util::stream::{self, StreamExt};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::config::EmbeddingConfig;
use crate::error::VectorError;
use crate::http::send_json;

const SERVICE: &str = "embedding";

/// Embed `texts`, preserving input order.
///
/// Texts are sent in chunks of [`EmbeddingConfig::batch_size`], gated by the
/// shared `semaphore` (default 4 permits) so concurrent callers never exceed
/// `EMBEDDING_MAX_WORKERS` upstream requests in flight. Every returned vector must
/// have `expected_dim` finite components, otherwise the whole call fails.
pub(crate) async fn embed_texts(
    http: &reqwest::Client,
    config: &EmbeddingConfig,
    timeout: Duration,
    expected_dim: usize,
    texts: &[String],
    semaphore: &Arc<Semaphore>,
) -> Result<Vec<Vec<f32>>, VectorError> {
    let base_url = config
        .base_url
        .as_deref()
        .ok_or(VectorError::NotConfigured("EMBEDDING_BASE_URL"))?;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let url = format!("{base_url}/embeddings");
    let batches: Vec<&[String]> = texts.chunks(config.batch_size).collect();
    let mut slots: Vec<Option<Vec<Vec<f32>>>> = vec![None; batches.len()];

    // Build the futures up front instead of inside a closure: a closure over
    // `&[String]` does not generalize over the borrow's lifetime, which makes
    // `embed_texts` unusable from a crate that depends on this one.
    let futures: Vec<_> = batches
        .iter()
        .enumerate()
        .map(|(index, batch)| {
            let sem = Arc::clone(semaphore);
            let url = url.clone();
            async move {
                let _permit = sem
                    .acquire_owned()
                    .await
                    .map_err(|_| VectorError::Response {
                        service: SERVICE,
                        reason: "embedding concurrency semaphore closed".into(),
                    })?;
                embed_batch(http, config, timeout, &url, expected_dim, index, batch).await
            }
        })
        .collect();
    let max_inflight = config.max_concurrency.max(1);
    let mut pending = std::pin::pin!(stream::iter(futures).buffer_unordered(max_inflight));
    while let Some(result) = pending.next().await {
        let (index, vectors) = result?;
        slots[index] = Some(vectors);
    }
    Ok(slots
        .into_iter()
        .flat_map(|batch| batch.unwrap_or_default())
        .collect())
}

async fn embed_batch(
    http: &reqwest::Client,
    config: &EmbeddingConfig,
    timeout: Duration,
    url: &str,
    expected_dim: usize,
    index: usize,
    batch: &[String],
) -> Result<(usize, Vec<Vec<f32>>), VectorError> {
    let input: Vec<&str> = batch.iter().map(|text| sanitize(text)).collect();
    let mut request = http
        .post(url)
        .timeout(timeout)
        .json(&json!({"input": input, "model": config.model}));
    if let Some(key) = config.api_key.as_deref() {
        request = request.bearer_auth(key);
    }
    let value = send_json(request, SERVICE, &[config.api_key.as_deref()]).await?;
    let vectors = parse_vectors(&value, batch.len(), expected_dim)?;
    Ok((index, vectors))
}

/// Text sent for a blank input: embedding servers reject empty strings.
fn sanitize(text: &str) -> &str {
    if text.trim().is_empty() {
        " "
    } else {
        text
    }
}

/// Extract `expected` vectors of `dim` components, ordered by `index`.
fn parse_vectors(value: &Value, expected: usize, dim: usize) -> Result<Vec<Vec<f32>>, VectorError> {
    let invalid = |reason: String| VectorError::Response {
        service: SERVICE,
        reason,
    };
    let data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("missing `data` array".into()))?;
    if data.len() != expected {
        return Err(invalid(format!(
            "expected {expected} embeddings, got {}",
            data.len()
        )));
    }

    let mut items = Vec::with_capacity(data.len());
    for item in data {
        let components = item
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("item without `embedding` array".into()))?;
        items.push((
            item.get("index").and_then(Value::as_u64),
            parse_vector(components, dim)?,
        ));
    }

    if items.iter().all(|(index, _)| index.is_some()) {
        items.sort_by_key(|(index, _)| *index);
        let ordered = items
            .iter()
            .enumerate()
            .all(|(position, (index, _))| *index == Some(position as u64));
        if !ordered {
            return Err(invalid(
                "`index` values are duplicated or out of range".into(),
            ));
        }
    }
    Ok(items.into_iter().map(|(_, vector)| vector).collect())
}

fn parse_vector(components: &[Value], dim: usize) -> Result<Vec<f32>, VectorError> {
    if components.len() != dim {
        return Err(VectorError::Response {
            service: SERVICE,
            reason: format!(
                "expected dimension {dim}, got {} (check VECTOR_DIM)",
                components.len()
            ),
        });
    }
    let mut vector = Vec::with_capacity(dim);
    for component in components {
        let value = component.as_f64().ok_or_else(|| VectorError::Response {
            service: SERVICE,
            reason: "embedding component is not a number".into(),
        })?;
        let value = value as f32;
        if !value.is_finite() {
            return Err(VectorError::Response {
                service: SERVICE,
                reason: "embedding contains NaN or infinite values".into(),
            });
        }
        vector.push(value);
    }
    Ok(vector)
}

/// One raw batched `/embeddings` request issued by the coalescer (the batcher
/// itself already holds one shared semaphore permit, so this must not acquire
/// the semaphore a second time and deadlock).
pub(crate) async fn embed_query_batch_raw(
    http: &reqwest::Client,
    config: &EmbeddingConfig,
    timeout: Duration,
    expected_dim: usize,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, VectorError> {
    let base_url = config
        .base_url
        .as_deref()
        .ok_or(VectorError::NotConfigured("EMBEDDING_BASE_URL"))?;
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let url = format!("{base_url}/embeddings");
    let (_, vectors) = embed_batch(http, config, timeout, &url, expected_dim, 0, texts).await?;
    Ok(vectors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn vector(dim: usize, fill: f64) -> Vec<Value> {
        vec![json!(fill); dim]
    }

    #[test]
    fn vectors_are_ordered_by_index() {
        let value = json!({"data": [
            {"index": 2, "embedding": vector(3, 0.3)},
            {"index": 0, "embedding": vector(3, 0.1)},
            {"index": 1, "embedding": vector(3, 0.2)},
        ]});
        let vectors = parse_vectors(&value, 3, 3).expect("vectors");
        assert_eq!(
            vectors,
            vec![
                vec![0.1, 0.1, 0.1],
                vec![0.2, 0.2, 0.2],
                vec![0.3, 0.3, 0.3]
            ]
        );
    }

    #[test]
    fn missing_index_falls_back_to_response_order() {
        let value = json!({"data": [
            {"embedding": vector(2, 0.1)},
            {"embedding": vector(2, 0.2)},
        ]});
        let vectors = parse_vectors(&value, 2, 2).expect("vectors");
        assert_eq!(vectors, vec![vec![0.1, 0.1], vec![0.2, 0.2]]);
    }

    #[test]
    fn dimension_mismatch_is_an_error() {
        let value = json!({"data": [{"index": 0, "embedding": vector(4, 0.1)}]});
        let error = parse_vectors(&value, 1, 3).expect_err("mismatch");
        assert!(error.to_string().contains("expected dimension 3, got 4"));
    }

    #[test]
    fn count_mismatch_and_bad_indexes_are_errors() {
        let value = json!({"data": [{"index": 0, "embedding": vector(2, 0.1)}]});
        assert!(parse_vectors(&value, 2, 2).is_err());

        let duplicated = json!({"data": [
            {"index": 0, "embedding": vector(2, 0.1)},
            {"index": 0, "embedding": vector(2, 0.2)},
        ]});
        assert!(parse_vectors(&duplicated, 2, 2).is_err());

        let out_of_range = json!({"data": [
            {"index": 0, "embedding": vector(2, 0.1)},
            {"index": 7, "embedding": vector(2, 0.2)},
        ]});
        assert!(parse_vectors(&out_of_range, 2, 2).is_err());

        assert!(parse_vectors(&json!({}), 1, 2).is_err());
        assert!(parse_vectors(&json!({"data": [{"index": 0}]}), 1, 2).is_err());
        assert!(parse_vectors(
            &json!({"data": [{"index": 0, "embedding": [1, "x"]}]}),
            1,
            2
        )
        .is_err());
    }

    #[test]
    fn non_finite_components_are_errors() {
        let value = json!({"data": [{"index": 0, "embedding": [1.0, 1e300]}]});
        assert!(parse_vectors(&value, 1, 2).is_err());
    }

    #[test]
    fn blank_text_is_replaced_by_a_space() {
        assert_eq!(sanitize(""), " ");
        assert_eq!(sanitize("  \n"), " ");
        assert_eq!(sanitize(" 记忆 "), " 记忆 ");
    }
}
