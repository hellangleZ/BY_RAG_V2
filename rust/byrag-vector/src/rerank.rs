//! Cross-encoder reranking (Jina / Cohere / vLLM compatible `/rerank`).

use serde_json::{json, Value};

use crate::config::RerankConfig;
use crate::error::VectorError;
use crate::http::send_json;
use crate::ids::truncate_chars;
use crate::types::{VectorHit, MAX_RERANK_DOCS, MAX_RERANK_DOC_CHARS};

const SERVICE: &str = "rerank";

/// Re-order `hits` by cross-encoder relevance.
///
/// Only the first [`MAX_RERANK_DOCS`] hits are scored; each document is clipped
/// to [`MAX_RERANK_DOC_CHARS`] characters. `limit` caps both the requested
/// `top_n` and the returned length. Hits the reranker did not score keep their
/// original relative order and follow the scored ones.
///
/// Errors are returned to the caller, which decides how to fail open; `hits`
/// is only borrowed, so the caller keeps its input for that case.
pub(crate) async fn rerank_hits(
    http: &reqwest::Client,
    config: &RerankConfig,
    query: &str,
    hits: &[VectorHit],
    limit: usize,
) -> Result<Vec<VectorHit>, VectorError> {
    let base_url = config
        .base_url
        .as_deref()
        .ok_or(VectorError::NotConfigured("RERANK_BASE_URL"))?;
    let (scored, remainder) = hits.split_at(hits.len().min(MAX_RERANK_DOCS));
    let documents: Vec<&str> = scored
        .iter()
        .map(|hit| truncate_chars(&hit.text, MAX_RERANK_DOC_CHARS))
        .collect();

    let mut request = http
        .post(format!("{base_url}/rerank"))
        .timeout(config.timeout)
        .json(&json!({
            "model": config.model,
            "query": query,
            "documents": documents,
            "top_n": limit.min(documents.len()),
        }));
    if let Some(key) = config.api_key.as_deref() {
        request = request.bearer_auth(key);
    }
    let value = send_json(request, SERVICE, &[config.api_key.as_deref()]).await?;
    let order = parse_results(&value, scored.len())?;

    let mut pool: Vec<Option<VectorHit>> = scored.iter().cloned().map(Some).collect();
    let mut output: Vec<VectorHit> = order
        .into_iter()
        .filter_map(|index| pool[index].take())
        .collect();
    output.extend(pool.into_iter().flatten());
    output.extend(remainder.iter().cloned());
    output.truncate(limit);
    Ok(output)
}

/// Indices of scored documents sorted by descending relevance score.
///
/// Entries with an out-of-range or duplicated `index`, or with a non-finite
/// score, are skipped. A response that leaves no usable entry is an error, so
/// the caller falls back to its input order instead of silently emptying it.
fn parse_results(value: &Value, document_count: usize) -> Result<Vec<usize>, VectorError> {
    let invalid = |reason: String| VectorError::Response {
        service: SERVICE,
        reason,
    };
    let results = value
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("missing `results` array".into()))?;

    let mut scored: Vec<(usize, f64)> = Vec::with_capacity(results.len());
    for item in results {
        let Some(index) = item.get("index").and_then(Value::as_u64) else {
            continue;
        };
        let index = usize::try_from(index).unwrap_or(usize::MAX);
        let score = item
            .get("relevance_score")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if index >= document_count || !score.is_finite() || scored.iter().any(|(i, _)| *i == index)
        {
            continue;
        }
        scored.push((index, score));
    }
    if scored.is_empty() {
        return Err(invalid("no usable `results` entries".into()));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(scored.into_iter().map(|(index, _)| index).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_are_sorted_by_descending_score() {
        let value = json!({"results": [
            {"index": 0, "relevance_score": 0.1},
            {"index": 1, "relevance_score": 0.9},
            {"index": 2, "relevance_score": 0.5},
        ]});
        assert_eq!(parse_results(&value, 3).unwrap(), vec![1, 2, 0]);
    }

    #[test]
    fn equal_scores_keep_response_order() {
        let value = json!({"results": [
            {"index": 2, "relevance_score": 0.5},
            {"index": 1, "relevance_score": 0.5},
        ]});
        assert_eq!(parse_results(&value, 3).unwrap(), vec![2, 1]);
    }

    #[test]
    fn invalid_entries_are_skipped() {
        let value = json!({"results": [
            {"index": 9, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.2},
            {"index": 0, "relevance_score": 0.8},
            {"index": 1, "relevance_score": "high"},
            {"relevance_score": 0.7},
            {"index": 2},
        ]});
        assert_eq!(parse_results(&value, 3).unwrap(), vec![0, 1, 2]);
    }

    #[test]
    fn malformed_responses_are_errors() {
        assert!(parse_results(&json!({}), 3).is_err());
        assert!(parse_results(&json!({"results": []}), 3).is_err());
        assert!(parse_results(&json!({"results": [{"index": 5}]}), 3).is_err());
    }

    #[test]
    fn document_text_is_clipped() {
        let long = "字".repeat(MAX_RERANK_DOC_CHARS + 10);
        let hit = VectorHit {
            entry_id: "e1".to_string(),
            text: long,
            ..VectorHit::default()
        };
        let clipped = truncate_chars(&hit.text, MAX_RERANK_DOC_CHARS);
        assert_eq!(clipped.chars().count(), MAX_RERANK_DOC_CHARS);
    }
}
