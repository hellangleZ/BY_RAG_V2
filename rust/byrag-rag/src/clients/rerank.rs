//! Cross-encoder reranking client (Jina / Cohere / vLLM compatible).
//!
//! The reranker is optional: every failure is logged and the caller keeps the
//! fused RRF ordering (fail-open), so Q&A never breaks because of it.

use serde_json::{json, Value};

use super::{body_snippet, build_client, json_headers};
use crate::config::RerankConfig;
use crate::error::{ApiError, ApiResult};
use crate::fusion::FusedDoc;
use crate::util::{join_url, truncate_chars};

/// Longest passage text sent to the reranker.
pub const MAX_PASSAGE_CHARS: usize = 3000;

/// Client for the rerank service.
pub struct RerankClient {
    config: RerankConfig,
    http: reqwest::Client,
}

impl RerankClient {
    /// Build the client from configuration.
    pub fn new(config: RerankConfig) -> ApiResult<Self> {
        let http = build_client(config.timeout)?;
        Ok(Self { config, http })
    }

    /// `true` when a base URL is configured.
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    /// The configured model name.
    pub fn model(&self) -> &str {
        &self.config.model
    }

    /// Re-score `docs` against `query` and return the best `top_n`.
    ///
    /// On any failure the input order is preserved and truncated to `top_n`;
    /// `rerank_score` is left unset, which is how callers detect the fallback.
    pub async fn rerank(&self, query: &str, docs: Vec<FusedDoc>, top_n: usize) -> Vec<FusedDoc> {
        if docs.is_empty() || top_n == 0 {
            return Vec::new();
        }
        if !self.is_configured() {
            return truncate(docs, top_n);
        }
        match self.call(query, &docs, top_n).await {
            Ok(reranked) => reranked,
            Err(error) => {
                tracing::warn!(error = %error, "reranker call failed; falling back to RRF ranking");
                truncate(docs, top_n)
            }
        }
    }

    async fn call(&self, query: &str, docs: &[FusedDoc], top_n: usize) -> ApiResult<Vec<FusedDoc>> {
        let base = self
            .config
            .base_url
            .as_deref()
            .ok_or_else(|| ApiError::unavailable("Rerank is not configured (set RERANK_BASE_URL)"))?;
        let url = join_url(base, "rerank");
        let limit = top_n.min(docs.len());
        let texts: Vec<&str> = docs
            .iter()
            .map(|doc| truncate_chars(&doc.text, MAX_PASSAGE_CHARS))
            .collect();
        let payload = json!({
            "model": self.config.model,
            "query": query,
            "documents": texts,
            "top_n": limit,
        });

        let response = self
            .http
            .post(&url)
            .headers(json_headers(&self.config.api_key)?)
            .json(&payload)
            .send()
            .await
            .map_err(|err| ApiError::upstream("rerank", err))?;
        if !response.status().is_success() {
            let status = response.status();
            let snippet = body_snippet(&response.text().await.unwrap_or_default());
            return Err(ApiError::upstream("rerank", format!("HTTP {status}: {snippet}")));
        }
        let body: Value = response
            .json()
            .await
            .map_err(|err| ApiError::upstream("rerank", format!("invalid JSON body: {err}")))?;
        apply_ranking(&body, docs, limit)
    }
}

fn truncate(docs: Vec<FusedDoc>, top_n: usize) -> Vec<FusedDoc> {
    let mut docs = docs;
    docs.truncate(top_n);
    docs
}

/// Reorder `docs` by the reranker's `results`, filling `rerank_score`.
///
/// Out-of-range or duplicate indexes are skipped; documents the reranker did not
/// return are appended in their original order, so nothing is lost.
pub fn apply_ranking(body: &Value, docs: &[FusedDoc], limit: usize) -> ApiResult<Vec<FusedDoc>> {
    let results = body
        .get("results")
        .and_then(Value::as_array)
        .filter(|results| !results.is_empty())
        .ok_or_else(|| ApiError::upstream("rerank", "response has no results"))?;

    let mut ranked: Vec<FusedDoc> = Vec::with_capacity(docs.len());
    let mut used = vec![false; docs.len()];
    for item in results {
        let Some(index) = item.get("index").and_then(Value::as_i64) else {
            continue;
        };
        let Ok(index) = usize::try_from(index) else {
            continue;
        };
        if index >= docs.len() || used[index] {
            continue;
        }
        let score = item
            .get("relevance_score")
            .and_then(Value::as_f64)
            .filter(|score| score.is_finite())
            .unwrap_or(0.0);
        let mut doc = docs[index].clone();
        doc.rerank_score = Some((score * 1_000_000.0).round() / 1_000_000.0);
        used[index] = true;
        ranked.push(doc);
        if ranked.len() >= limit {
            return Ok(ranked);
        }
    }
    if ranked.is_empty() {
        return Err(ApiError::upstream("rerank", "no usable result indexes"));
    }
    for (index, doc) in docs.iter().enumerate() {
        if ranked.len() >= limit {
            break;
        }
        if !used[index] {
            ranked.push(doc.clone());
        }
    }
    Ok(ranked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: &str) -> FusedDoc {
        FusedDoc {
            id: id.to_string(),
            text: format!("text {id}"),
            source: None,
            distance: None,
            question_distance: None,
            bm25_score: None,
            rrf_score: 0.01,
            rerank_score: None,
            matched_via: vec!["bm25".to_string()],
        }
    }

    #[test]
    fn ranking_follows_the_reranker() {
        let docs = vec![doc("a"), doc("b"), doc("c")];
        let body = json!({ "results": [
            { "index": 2, "relevance_score": 0.9 },
            { "index": 0, "relevance_score": 0.5 },
            { "index": 1, "relevance_score": 0.1 }
        ]});
        let ranked = apply_ranking(&body, &docs, 3).unwrap();
        assert_eq!(ranked.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), ["c", "a", "b"]);
        assert_eq!(ranked[0].rerank_score, Some(0.9));
        assert_eq!(ranked[2].rerank_score, Some(0.1));
    }

    #[test]
    fn ranking_truncates_to_the_limit() {
        let docs = vec![doc("a"), doc("b"), doc("c")];
        let body = json!({ "results": [
            { "index": 2, "relevance_score": 0.9 },
            { "index": 0, "relevance_score": 0.5 }
        ]});
        let ranked = apply_ranking(&body, &docs, 2).unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].id, "c");
        assert_eq!(ranked[1].id, "a");
    }

    #[test]
    fn documents_the_reranker_skipped_are_appended() {
        let docs = vec![doc("a"), doc("b"), doc("c")];
        let body = json!({ "results": [{ "index": 1, "relevance_score": 0.7 }] });
        let ranked = apply_ranking(&body, &docs, 3).unwrap();
        assert_eq!(ranked.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), ["b", "a", "c"]);
        assert_eq!(ranked[1].rerank_score, None);
    }

    #[test]
    fn unusable_rankings_are_errors_so_callers_fall_back() {
        let docs = vec![doc("a")];
        assert!(apply_ranking(&json!({}), &docs, 1).is_err());
        assert!(apply_ranking(&json!({ "results": [] }), &docs, 1).is_err());
        assert!(apply_ranking(&json!({ "results": [{ "index": 7 }] }), &docs, 1).is_err());
        assert!(apply_ranking(&json!({ "results": [{ "index": -1 }] }), &docs, 1).is_err());
    }

    #[test]
    fn duplicate_indexes_are_ignored() {
        let docs = vec![doc("a"), doc("b")];
        let body = json!({ "results": [
            { "index": 0, "relevance_score": 0.2 },
            { "index": 0, "relevance_score": 0.9 }
        ]});
        let ranked = apply_ranking(&body, &docs, 2).unwrap();
        assert_eq!(ranked[0].id, "a");
        assert_eq!(ranked[0].rerank_score, Some(0.2));
        assert_eq!(ranked[1].id, "b");
    }
}
