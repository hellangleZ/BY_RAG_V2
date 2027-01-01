//! Cross-encoder reranking client (`POST <base>/rerank`).

use std::sync::Arc;

use serde::Deserialize;

use crate::config::RerankConfig;
use crate::error::ModelError;
use crate::http;

const SERVICE: &str = "rerank";

/// Longest document text sent to the reranker, in characters.
const MAX_DOC_CHARS: usize = 3000;

/// One reranked document, identified by its index in the input slice.
#[derive(Debug, Clone, PartialEq)]
pub struct RerankHit {
    /// Index into the `docs` slice passed to [`RerankClient::rerank`].
    pub index: usize,
    /// Relevance score reported by the cross-encoder (higher is more relevant).
    pub score: f64,
}

#[derive(Debug, Deserialize)]
struct RerankResponse {
    #[serde(default)]
    results: Vec<RerankItem>,
}

#[derive(Debug, Deserialize)]
struct RerankItem {
    #[serde(default)]
    index: Option<i64>,
    #[serde(default)]
    relevance_score: Option<f64>,
    #[serde(default)]
    score: Option<f64>,
}

/// Client for a Jina / Cohere / vLLM compatible rerank endpoint.
#[derive(Debug, Clone)]
pub struct RerankClient {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    http: reqwest::Client,
    url: String,
    api_key: crate::config::Secret,
    model: String,
}

impl RerankClient {
    /// Build the client from environment variables.
    pub fn from_env() -> Result<Self, ModelError> {
        Self::new(RerankConfig::from_env())
    }

    /// Build the client from an explicit configuration.
    pub fn new(cfg: RerankConfig) -> Result<Self, ModelError> {
        let base = match cfg
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|b| !b.is_empty())
        {
            Some(b) => b.trim_end_matches('/').to_string(),
            None => {
                return Err(ModelError::NotConfigured {
                    service: SERVICE,
                    reason: "RERANK_BASE_URL is not set".to_string(),
                })
            }
        };
        let inner = Inner {
            http: http::build_client(SERVICE, cfg.timeout)?,
            url: http::join(&base, "rerank"),
            api_key: cfg.api_key,
            model: cfg.model,
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Model name sent with every request.
    pub fn model(&self) -> &str {
        &self.inner.model
    }

    /// Rerank `docs` against `query`.
    ///
    /// Returns hits sorted by descending score. `top_n` caps the number of
    /// hits requested and returned; it is clamped to `docs.len()`. An empty
    /// `docs` slice short-circuits to an empty result without a request.
    pub async fn rerank(
        &self,
        query: &str,
        docs: &[String],
        top_n: Option<usize>,
    ) -> Result<Vec<RerankHit>, ModelError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let limit = top_n
            .filter(|n| *n > 0)
            .map_or(docs.len(), |n| n.min(docs.len()));
        let texts: Vec<String> = docs.iter().map(|d| clip(d)).collect();
        let body = serde_json::json!({
            "model": self.inner.model,
            "query": query,
            "documents": texts,
            "top_n": limit,
        });

        tracing::debug!(docs = docs.len(), top_n = limit, "reranking documents");
        let req =
            http::bearer(self.inner.http.post(&self.inner.url), &self.inner.api_key).json(&body);
        let resp = req.send().await.map_err(|e| http::transport(SERVICE, e))?;
        if !resp.status().is_success() {
            return Err(http::http_error(SERVICE, resp).await);
        }
        let parsed: RerankResponse = http::read_json(SERVICE, resp).await?;
        let mut hits = collect_hits(parsed, docs.len())?;
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
        hits.truncate(limit);
        Ok(hits)
    }

    /// Rerank without ever failing: on any error, or when the reranker is not
    /// configured, the original order is returned.
    ///
    /// The result is a list of indices into `docs`, truncated to `top_n`.
    pub async fn rerank_fail_open(
        &self,
        query: &str,
        docs: &[String],
        top_n: Option<usize>,
    ) -> Vec<usize> {
        let identity: Vec<usize> = (0..docs.len()).collect();
        if docs.is_empty() {
            return identity;
        }
        let limit = top_n
            .filter(|n| *n > 0)
            .map_or(docs.len(), |n| n.min(docs.len()));
        match self.rerank(query, docs, top_n).await {
            Ok(hits) if !hits.is_empty() => hits.into_iter().map(|h| h.index).collect(),
            Ok(_) => identity.into_iter().take(limit).collect(),
            Err(err) => {
                tracing::warn!(error = %err, "reranker unavailable; keeping original order");
                identity.into_iter().take(limit).collect()
            }
        }
    }
}

/// Keep the first [`MAX_DOC_CHARS`] characters of a document.
fn clip(doc: &str) -> String {
    if doc.chars().count() <= MAX_DOC_CHARS {
        return doc.to_string();
    }
    doc.chars().take(MAX_DOC_CHARS).collect()
}

/// Validate indices and scores, dropping duplicates and out-of-range entries.
fn collect_hits(parsed: RerankResponse, doc_count: usize) -> Result<Vec<RerankHit>, ModelError> {
    let mut hits: Vec<RerankHit> = Vec::with_capacity(parsed.results.len());
    for (position, item) in parsed.results.into_iter().enumerate() {
        let Some(index) = item.index else {
            return Err(http::invalid(
                SERVICE,
                format!("results[{position}] has no integer index"),
            ));
        };
        if index < 0 || index as usize >= doc_count {
            tracing::warn!(
                index,
                doc_count,
                "reranker returned an out-of-range index; skipping"
            );
            continue;
        }
        let score = item.relevance_score.or(item.score).unwrap_or(0.0);
        if !score.is_finite() {
            return Err(http::invalid(
                SERVICE,
                format!("results[{position}].relevance_score is not a finite number"),
            ));
        }
        let index = index as usize;
        if hits.iter().any(|h| h.index == index) {
            continue;
        }
        hits.push(RerankHit { index, score });
    }
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_limits_characters_not_bytes() {
        let doc = "é".repeat(MAX_DOC_CHARS + 10);
        let clipped = clip(&doc);
        assert_eq!(clipped.chars().count(), MAX_DOC_CHARS);
        assert_eq!(clip("short"), "short");
    }

    #[test]
    fn out_of_range_indices_are_dropped() {
        let parsed = RerankResponse {
            results: vec![
                RerankItem {
                    index: Some(1),
                    relevance_score: Some(0.5),
                    score: None,
                },
                RerankItem {
                    index: Some(7),
                    relevance_score: Some(0.9),
                    score: None,
                },
            ],
        };
        let hits = collect_hits(parsed, 2).expect("valid");
        assert_eq!(
            hits,
            vec![RerankHit {
                index: 1,
                score: 0.5
            }]
        );
    }

    #[test]
    fn missing_index_is_an_error() {
        let parsed = RerankResponse {
            results: vec![RerankItem {
                index: None,
                relevance_score: Some(0.5),
                score: None,
            }],
        };
        assert!(collect_hits(parsed, 2).is_err());
    }

    #[test]
    fn non_finite_score_is_an_error() {
        let parsed = RerankResponse {
            results: vec![RerankItem {
                index: Some(0),
                relevance_score: Some(f64::NAN),
                score: None,
            }],
        };
        assert!(collect_hits(parsed, 2).is_err());
    }
}
