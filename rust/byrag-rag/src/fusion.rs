//! Reciprocal Rank Fusion over the retrieval channels.
//!
//! Three channels feed the fusion: question-to-question vector hits resolved to
//! chunks, document vector hits, and lexical (BM25) hits. Each channel
//! contributes `weight / (RRF_K + rank)`; a chunk found by several channels
//! accumulates their contributions and records every channel in `matched_via`.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

/// RRF smoothing constant (the standard value).
pub const RRF_K: f64 = 60.0;
/// Weight of the question-vector channel.
pub const WEIGHT_QUESTION_VECTOR: f64 = 1.05;
/// Weight of the document-vector channel.
pub const WEIGHT_DOCUMENT_VECTOR: f64 = 1.0;
/// Weight of the BM25 channel.
pub const WEIGHT_BM25: f64 = 1.0;

/// Channel name for question-to-question vector hits.
pub const CHANNEL_QUESTION_VECTOR: &str = "question_vector";
/// Channel name for document vector hits.
pub const CHANNEL_DOCUMENT_VECTOR: &str = "document_vector";
/// Channel name for lexical hits.
pub const CHANNEL_BM25: &str = "bm25";

/// One hit of a single retrieval channel.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelHit {
    /// Chunk id.
    pub doc_id: String,
    /// Chunk text.
    pub text: String,
    /// Source document name.
    pub source: Option<String>,
    /// Vector distance (lower is closer) from the document-vector channel.
    pub distance: Option<f64>,
    /// Vector distance (lower is closer) from the question-vector channel.
    pub question_distance: Option<f64>,
    /// Lexical relevance (higher is better).
    pub bm25_score: Option<f64>,
}

impl ChannelHit {
    /// A hit that only carries an id and text; scores are added by the channel.
    pub fn new(doc_id: impl Into<String>, text: impl Into<String>, source: Option<String>) -> Self {
        Self {
            doc_id: doc_id.into(),
            text: text.into(),
            source,
            distance: None,
            question_distance: None,
            bm25_score: None,
        }
    }

    /// Set the document-vector distance.
    pub fn with_distance(mut self, distance: f64) -> Self {
        self.distance = Some(distance);
        self
    }

    /// Set the question-vector distance.
    pub fn with_question_distance(mut self, distance: f64) -> Self {
        self.question_distance = Some(distance);
        self
    }

    /// Set the lexical score.
    pub fn with_bm25_score(mut self, score: f64) -> Self {
        self.bm25_score = Some(score);
        self
    }
}

/// One ranked channel: its name, weight and hits in best-first order.
#[derive(Debug, Clone)]
pub struct Channel {
    /// Provenance name, e.g. `document_vector`.
    pub name: &'static str,
    /// Fusion weight.
    pub weight: f64,
    /// Hits, best first.
    pub hits: Vec<ChannelHit>,
}

/// A fused candidate. Serializes to the `source_documents` element of a query response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedDoc {
    /// Chunk id.
    pub id: String,
    /// Chunk text.
    pub text: String,
    /// Source document name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Best (smallest) document-vector distance across channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub distance: Option<f64>,
    /// Best (smallest) question-vector distance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question_distance: Option<f64>,
    /// Best (largest) lexical score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bm25_score: Option<f64>,
    /// Fused RRF score, rounded to six decimals.
    pub rrf_score: f64,
    /// Cross-encoder score, filled in by the rerank stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank_score: Option<f64>,
    /// Channels that matched this chunk, in fusion order.
    #[serde(default)]
    pub matched_via: Vec<String>,
}

fn min_option(current: Option<f64>, candidate: Option<f64>) -> Option<f64> {
    match (current, candidate) {
        (None, other) | (other, None) => other,
        (Some(a), Some(b)) => Some(a.min(b)),
    }
}

fn max_option(current: Option<f64>, candidate: Option<f64>) -> Option<f64> {
    match (current, candidate) {
        (None, other) | (other, None) => other,
        (Some(a), Some(b)) => Some(a.max(b)),
    }
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

/// Fuse `channels` with Reciprocal Rank Fusion and return the best `limit` candidates.
///
/// Duplicates are removed by `doc_id` (the first channel that produced a chunk
/// supplies its text). The order is: descending `rrf_score`, then ascending
/// `distance`, then `doc_id` for determinism.
pub fn fuse(channels: &[Channel], limit: usize) -> Vec<FusedDoc> {
    let mut fused: HashMap<String, FusedDoc> = HashMap::new();
    let mut order: Vec<String> = Vec::new();

    for channel in channels {
        // A chunk can appear twice in one channel (two questions mapping to the
        // same chunk); only its best rank in that channel counts.
        let mut seen: HashMap<&str, ()> = HashMap::new();
        let mut rank = 0.0;
        for hit in &channel.hits {
            if seen.insert(hit.doc_id.as_str(), ()).is_some() {
                continue;
            }
            rank += 1.0;
            let contribution = channel.weight / (RRF_K + rank);
            match fused.get_mut(&hit.doc_id) {
                None => {
                    order.push(hit.doc_id.clone());
                    fused.insert(
                        hit.doc_id.clone(),
                        FusedDoc {
                            id: hit.doc_id.clone(),
                            text: hit.text.clone(),
                            source: hit.source.clone(),
                            distance: hit.distance,
                            question_distance: hit.question_distance,
                            bm25_score: hit.bm25_score,
                            rrf_score: contribution,
                            rerank_score: None,
                            matched_via: vec![channel.name.to_string()],
                        },
                    );
                }
                Some(existing) => {
                    existing.rrf_score += contribution;
                    if !existing.matched_via.iter().any(|name| name == channel.name) {
                        existing.matched_via.push(channel.name.to_string());
                    }
                    if existing.text.is_empty() && !hit.text.is_empty() {
                        existing.text = hit.text.clone();
                    }
                    if existing.source.is_none() {
                        existing.source = hit.source.clone();
                    }
                    existing.distance = min_option(existing.distance, hit.distance);
                    existing.question_distance =
                        min_option(existing.question_distance, hit.question_distance);
                    existing.bm25_score = max_option(existing.bm25_score, hit.bm25_score);
                }
            }
        }
    }

    let mut ranked: Vec<FusedDoc> = order
        .into_iter()
        .filter_map(|doc_id| fused.remove(&doc_id))
        .collect();
    let far = f64::INFINITY;
    ranked.sort_by(|a, b| {
        b.rrf_score
            .total_cmp(&a.rrf_score)
            .then(a.distance.unwrap_or(far).total_cmp(&b.distance.unwrap_or(far)))
            .then_with(|| a.id.cmp(&b.id))
    });
    ranked.truncate(limit);
    for doc in &mut ranked {
        doc.rrf_score = round6(doc.rrf_score);
    }
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hit(id: &str) -> ChannelHit {
        ChannelHit::new(id, format!("text of {id}"), Some("source.md".to_string()))
    }

    #[test]
    fn single_channel_is_ranked_by_position() {
        let fused = fuse(
            &[Channel {
                name: CHANNEL_DOCUMENT_VECTOR,
                weight: 1.0,
                hits: vec![hit("a"), hit("b")],
            }],
            10,
        );
        assert_eq!(fused.iter().map(|d| d.id.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        // Scores are rounded to six decimals.
        assert!((fused[0].rrf_score - 1.0 / 61.0).abs() < 1e-6);
        assert!((fused[1].rrf_score - 1.0 / 62.0).abs() < 1e-6);
        assert_eq!(fused[0].matched_via, ["document_vector"]);
    }

    #[test]
    fn weights_and_multi_channel_agreement_drive_the_order() {
        // question_vector (1.05) ranks "q" first; document_vector ranks "d" first.
        let fused = fuse(
            &[
                Channel {
                    name: CHANNEL_QUESTION_VECTOR,
                    weight: WEIGHT_QUESTION_VECTOR,
                    hits: vec![hit("q"), hit("d")],
                },
                Channel {
                    name: CHANNEL_DOCUMENT_VECTOR,
                    weight: WEIGHT_DOCUMENT_VECTOR,
                    hits: vec![hit("d"), hit("x")],
                },
                Channel {
                    name: CHANNEL_BM25,
                    weight: WEIGHT_BM25,
                    hits: vec![hit("d"), hit("b")],
                },
            ],
            10,
        );
        assert_eq!(fused[0].id, "d", "found by all three channels");
        assert_eq!(fused[0].matched_via, ["question_vector", "document_vector", "bm25"]);
        let expected = 1.05 / 62.0 + 1.0 / 61.0 + 1.0 / 61.0;
        assert!((fused[0].rrf_score - expected).abs() < 1e-6);
        // "q" (1.05/61) outranks "x" and "b" (1/62 each).
        assert_eq!(fused[1].id, "q");
        assert_eq!(fused[2].id, "b");
        assert_eq!(fused[3].id, "x");
    }

    #[test]
    fn duplicates_within_a_channel_count_once_at_their_best_rank() {
        let fused = fuse(
            &[Channel {
                name: CHANNEL_BM25,
                weight: 1.0,
                hits: vec![hit("a"), hit("a"), hit("b")],
            }],
            10,
        );
        assert_eq!(fused.len(), 2);
        assert!((fused[0].rrf_score - 1.0 / 61.0).abs() < 1e-6);
        assert!((fused[1].rrf_score - 1.0 / 62.0).abs() < 1e-6);
        assert_eq!(fused[0].matched_via, ["bm25"]);
    }

    #[test]
    fn per_channel_scores_are_merged() {
        let fused = fuse(
            &[
                Channel {
                    name: CHANNEL_DOCUMENT_VECTOR,
                    weight: 1.0,
                    hits: vec![hit("a").with_distance(0.4), hit("b").with_distance(0.2)],
                },
                Channel {
                    name: CHANNEL_QUESTION_VECTOR,
                    weight: 1.05,
                    hits: vec![hit("a").with_question_distance(0.7)],
                },
                Channel {
                    name: CHANNEL_BM25,
                    weight: 1.0,
                    hits: vec![hit("a").with_bm25_score(3.5), hit("b").with_bm25_score(1.5)],
                },
            ],
            10,
        );
        let a = fused.iter().find(|d| d.id == "a").unwrap();
        assert_eq!(a.distance, Some(0.4));
        assert_eq!(a.question_distance, Some(0.7));
        assert_eq!(a.bm25_score, Some(3.5));
        let b = fused.iter().find(|d| d.id == "b").unwrap();
        assert_eq!(b.distance, Some(0.2));
        assert_eq!(b.bm25_score, Some(1.5));
        assert_eq!(b.question_distance, None);
    }

    #[test]
    fn limit_truncates_after_fusion() {
        let fused = fuse(
            &[Channel {
                name: CHANNEL_BM25,
                weight: 1.0,
                hits: vec![hit("a"), hit("b"), hit("c")],
            }],
            2,
        );
        assert_eq!(fused.len(), 2);
    }

    #[test]
    fn empty_channels_produce_no_candidates() {
        assert!(fuse(&[], 5).is_empty());
        assert!(fuse(
            &[Channel {
                name: CHANNEL_BM25,
                weight: 1.0,
                hits: vec![],
            }],
            5
        )
        .is_empty());
    }

    #[test]
    fn ties_are_broken_by_distance_then_id() {
        let fused = fuse(
            &[Channel {
                name: CHANNEL_DOCUMENT_VECTOR,
                weight: 1.0,
                hits: vec![hit("z").with_distance(0.5), hit("a").with_distance(0.1)],
            }],
            10,
        );
        assert_eq!(fused[0].id, "z", "rank beats distance");
        // Same score, different distance: handled by a second channel at the same rank.
        let fused = fuse(
            &[
                Channel {
                    name: CHANNEL_BM25,
                    weight: 1.0,
                    hits: vec![hit("z").with_distance(0.5)],
                },
                Channel {
                    name: CHANNEL_DOCUMENT_VECTOR,
                    weight: 1.0,
                    hits: vec![hit("a").with_distance(0.1)],
                },
            ],
            10,
        );
        assert_eq!(fused[0].id, "a");
    }
}
