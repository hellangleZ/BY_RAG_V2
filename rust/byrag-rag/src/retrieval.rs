//! Retrieval: the three channels, run in parallel, then fused with RRF.
//!
//! 1. **question_vector** — nearest stored questions in Qdrant `byrag_questions`,
//!    resolved to the chunks they map to;
//! 2. **document_vector** — nearest chunks in Qdrant `byrag_documents`;
//! 3. **bm25** — SQLite FTS5 over the tenant's corpus.
//!
//! The query is embedded once and shared by both vector channels. Chunk text
//! comes from the local corpus when it has the chunk, otherwise from the Qdrant
//! payload, so a collection populated by another deployment still works.
//! Every channel is optional: a failure is logged and the other channels still
//! produce candidates.

use std::collections::{HashMap, HashSet};

use serde::Serialize;
use serde_json::Value;

use crate::clients::qdrant::{DocumentHit, QuestionHit};
use crate::corpus::{Chunk, LexicalHit};
use crate::error::ApiResult;
use crate::fusion::{
    fuse, Channel, ChannelHit, FusedDoc, CHANNEL_BM25, CHANNEL_DOCUMENT_VECTOR,
    CHANNEL_QUESTION_VECTOR, WEIGHT_BM25, WEIGHT_DOCUMENT_VECTOR, WEIGHT_QUESTION_VECTOR,
};
use crate::state::AppState;
use crate::util::{blocking, validate_tenant_id};

/// One nearest stored question (for `related_questions`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RelatedQuestion {
    /// The stored question.
    pub question: String,
    /// The first chunk it maps to.
    pub doc_id: String,
    /// Vector distance, lower is closer.
    pub distance: f64,
}

/// The result of the first-stage retrieval.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Retrieval {
    /// Fused candidates, best first.
    pub documents: Vec<FusedDoc>,
    /// Nearest stored questions.
    pub related_questions: Vec<RelatedQuestion>,
    /// Channels that produced at least one hit.
    pub channels_used: Vec<String>,
    /// Channels that failed, with the reason.
    pub channel_errors: Vec<String>,
}

impl Retrieval {
    /// `true` when no channel produced anything.
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty() && self.related_questions.is_empty()
    }
}

/// How many candidates each channel contributes: `max(limit, 5)`, capped at 100.
pub fn channel_k(limit: usize) -> usize {
    limit.clamp(1, 100).max(5)
}

/// Report a failed channel and keep going with the others.
///
/// The cause goes to the log only: it can contain an upstream response body or
/// an internal address, neither of which belongs in an API response.
fn unwrap_channel<T>(name: &str, result: ApiResult<Vec<T>>, errors: &mut Vec<String>) -> Vec<T> {
    match result {
        Ok(items) => items,
        Err(error) => {
            tracing::warn!(channel = name, error = %error, "retrieval channel failed; continuing with the others");
            errors.push(format!("{name} channel unavailable"));
            Vec::new()
        }
    }
}

/// Run all three channels in parallel and fuse their hits.
pub async fn retrieve(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    limit: usize,
    use_bm25: bool,
) -> ApiResult<Retrieval> {
    retrieve_with_prefix(state, tenant_id, question, limit, use_bm25, None).await
}

/// Like [`retrieve`], with an optional `query_prefix` override from `vectorizer_params`.
pub async fn retrieve_with_prefix(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    limit: usize,
    use_bm25: bool,
    query_prefix: Option<&str>,
) -> ApiResult<Retrieval> {
    validate_tenant_id(tenant_id)?;
    let limit = channel_k(limit);

    let mut channel_errors = Vec::new();
    let vector = match embed_query(state, question, query_prefix).await {
        Ok(vector) => vector,
        Err(error) => {
            // Without an embedding the vector channels cannot run; BM25 may still answer.
            tracing::warn!(error = %error, "query embedding failed; vector channels skipped");
            channel_errors.push("embedding unavailable".to_string());
            None
        }
    };

    let (question_hits, document_hits, lexical_hits) = tokio::join!(
        async {
            match &vector {
                Some(vector) => state.qdrant.search_questions(tenant_id, vector, limit).await,
                None => Ok(Vec::new()),
            }
        },
        async {
            match &vector {
                Some(vector) => state.qdrant.search_documents(tenant_id, vector, limit).await,
                None => Ok(Vec::new()),
            }
        },
        lexical(state, tenant_id, question, limit, use_bm25),
    );

    let question_hits = unwrap_channel(CHANNEL_QUESTION_VECTOR, question_hits, &mut channel_errors);
    let document_hits = unwrap_channel(CHANNEL_DOCUMENT_VECTOR, document_hits, &mut channel_errors);
    let lexical_hits = unwrap_channel(CHANNEL_BM25, lexical_hits, &mut channel_errors);

    let related_questions = related_questions(&question_hits);
    let question_channel = match resolve_question_hits(state, tenant_id, &question_hits, &document_hits).await? {
        Some(hits) => Channel {
            name: CHANNEL_QUESTION_VECTOR,
            weight: WEIGHT_QUESTION_VECTOR,
            hits,
        },
        None => Channel {
            name: CHANNEL_QUESTION_VECTOR,
            weight: WEIGHT_QUESTION_VECTOR,
            hits: Vec::new(),
        },
    };
    let document_channel = Channel {
        name: CHANNEL_DOCUMENT_VECTOR,
        weight: WEIGHT_DOCUMENT_VECTOR,
        hits: document_hits
            .iter()
            .map(|hit| {
                ChannelHit::new(hit.doc_id.clone(), hit.text.clone(), hit.source.clone())
                    .with_distance(hit.distance)
            })
            .collect(),
    };
    let lexical_channel = Channel {
        name: CHANNEL_BM25,
        weight: WEIGHT_BM25,
        hits: lexical_hits
            .iter()
            .map(|hit| {
                ChannelHit::new(hit.id.clone(), hit.text.clone(), hit.source.clone())
                    .with_bm25_score(hit.score)
            })
            .collect(),
    };

    let channels = [question_channel, document_channel, lexical_channel];
    let documents = fuse(&channels, limit);
    let channels_used = channels
        .iter()
        .filter(|channel| !channel.hits.is_empty())
        .map(|channel| channel.name.to_string())
        .collect();

    Ok(Retrieval {
        documents,
        related_questions,
        channels_used,
        channel_errors,
    })
}

/// Embed the question once; `Ok(None)` when a vector channel is not configured.
async fn embed_query(state: &AppState, question: &str, query_prefix: Option<&str>) -> ApiResult<Option<Vec<f32>>> {
    if !state.qdrant.is_configured() || !state.embedding.is_configured() {
        return Ok(None);
    }
    // Embedding vector cache (L1 + Redis L2 when enabled), keyed by model + effective prefix + text
    // so prefix changes never mix vectors (PR #2 / owner P2 wiring of embedding cache).
    let effective_prefix = query_prefix.unwrap_or(&state.config.embedding.query_prefix);
    let cache_key = crate::cache_tiered::TieredCache::make_embedding_key(
        &format!("{}:{}", state.config.embedding.model, effective_prefix),
        question,
    );
    if state.cache.is_enabled() {
        if let Some(cached) = state.cache.get_embedding(&cache_key).await {
            if cached.len() == state.config.qdrant.vector_size as usize || cached.len() > 0 {
                return Ok(Some(cached));
            }
        }
    }
    let vec = state.embedding.embed_query_with_prefix(question, query_prefix).await?;
    if state.cache.is_enabled() && !vec.is_empty() {
        state.cache.set_embedding(&cache_key, &vec, 3600).await;
    }
    Ok(Some(vec))
}

/// The lexical channel. A tenant without a corpus yields no hits (and no file is created).
async fn lexical(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    limit: usize,
    use_bm25: bool,
) -> ApiResult<Vec<LexicalHit>> {
    if !use_bm25 {
        return Ok(Vec::new());
    }
    let Some(corpus) = state.corpus.get(tenant_id, false)? else {
        return Ok(Vec::new());
    };
    let question = question.to_string();
    blocking(move || corpus.lexical_search(&question, limit)).await
}

/// The nearest questions with the first chunk each maps to.
fn related_questions(hits: &[QuestionHit]) -> Vec<RelatedQuestion> {
    hits.iter()
        .filter_map(|hit| {
            let doc_id = hit.doc_ids.first()?.clone();
            Some(RelatedQuestion {
                question: hit.question.clone(),
                doc_id,
                distance: hit.distance,
            })
        })
        .collect()
}

/// Turn question hits into chunk hits, best question first, one hit per chunk.
///
/// Returns `None` when no hit could be resolved to a chunk.
async fn resolve_question_hits(
    state: &AppState,
    tenant_id: &str,
    question_hits: &[QuestionHit],
    document_hits: &[DocumentHit],
) -> ApiResult<Option<Vec<ChannelHit>>> {
    if question_hits.is_empty() {
        return Ok(None);
    }
    let mut wanted: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for hit in question_hits {
        for doc_id in &hit.doc_ids {
            if seen.insert(doc_id.as_str()) {
                wanted.push(doc_id.clone());
            }
        }
    }
    let chunks = resolve_chunks(state, tenant_id, &wanted, document_hits).await?;
    let by_id: HashMap<&str, &Chunk> = chunks.iter().map(|chunk| (chunk.id.as_str(), chunk)).collect();

    let mut hits = Vec::new();
    let mut emitted: HashSet<&str> = HashSet::new();
    for hit in question_hits {
        for doc_id in &hit.doc_ids {
            let Some(chunk) = by_id.get(doc_id.as_str()) else {
                continue;
            };
            if !emitted.insert(doc_id.as_str()) {
                continue;
            }
            hits.push(
                ChannelHit::new(
                    chunk.id.clone(),
                    chunk.text.clone(),
                    Some(chunk.source.clone()),
                )
                .with_question_distance(hit.distance),
            );
        }
    }
    if hits.is_empty() {
        Ok(None)
    } else {
        Ok(Some(hits))
    }
}

/// Resolve chunk text for `wanted` ids: the local corpus first, then Qdrant
/// payloads already retrieved for this query, then a tenant-scoped scroll for the rest.
async fn resolve_chunks(
    state: &AppState,
    tenant_id: &str,
    wanted: &[String],
    document_hits: &[DocumentHit],
) -> ApiResult<Vec<Chunk>> {
    if wanted.is_empty() {
        return Ok(Vec::new());
    }
    let mut chunks = match state.corpus.get(tenant_id, false)? {
        Some(corpus) => {
            let wanted = wanted.to_vec();
            blocking(move || corpus.chunks_by_ids(&wanted)).await?
        }
        None => Vec::new(),
    };
    let have: HashSet<&str> = chunks.iter().map(|chunk| chunk.id.as_str()).collect();
    let missing: Vec<String> = wanted
        .iter()
        .filter(|id| !have.contains(id.as_str()))
        .cloned()
        .collect();
    if missing.is_empty() {
        return Ok(chunks);
    }

    let mut fetched: Vec<Chunk> = document_hits
        .iter()
        .filter(|hit| missing.contains(&hit.doc_id))
        .map(|hit| Chunk {
            id: hit.doc_id.clone(),
            source: hit.source.clone().unwrap_or_default(),
            chunk_size: 0,
            text: hit.text.clone(),
        })
        .collect();
    let still_missing: Vec<String> = missing
        .into_iter()
        .filter(|id| !fetched.iter().any(|chunk| &chunk.id == id))
        .collect();
    if !still_missing.is_empty() {
        match state.qdrant.fetch_documents(tenant_id, &still_missing).await {
            Ok(hits) => fetched.extend(hits.into_iter().map(|hit| Chunk {
                id: hit.doc_id,
                source: hit.source.unwrap_or_default(),
                chunk_size: 0,
                text: hit.text,
            })),
            Err(error) => {
                tracing::warn!(error = %error, "could not fetch chunk payloads from the vector store");
            }
        }
    }
    chunks.extend(fetched);
    Ok(chunks)
}

/// Serialise `related_questions` the way the Python API does (a list of objects).
pub fn related_questions_value(questions: &[RelatedQuestion]) -> Option<Value> {
    if questions.is_empty() {
        return None;
    }
    Some(Value::Array(
        questions
            .iter()
            .map(|question| {
                serde_json::json!({
                    "question": question.question,
                    "doc_id": question.doc_id,
                    "distance": question.distance,
                })
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn question_hit(question: &str, distance: f64, doc_ids: &[&str]) -> QuestionHit {
        QuestionHit {
            question: question.to_string(),
            distance,
            doc_ids: doc_ids.iter().map(|id| (*id).to_string()).collect(),
        }
    }

    #[test]
    fn channel_k_has_a_floor_and_a_cap() {
        assert_eq!(channel_k(1), 5);
        assert_eq!(channel_k(5), 5);
        assert_eq!(channel_k(12), 12);
        assert_eq!(channel_k(500), 100);
    }

    #[test]
    fn related_questions_serialise_as_objects() {
        let questions = related_questions(&[question_hit("q?", 0.25, &["d"])]);
        let value = related_questions_value(&questions).unwrap();
        assert_eq!(value[0]["question"], "q?");
        assert_eq!(value[0]["doc_id"], "d");
        assert_eq!(value[0]["distance"], 0.25);
        assert!(related_questions_value(&[]).is_none());
    }

    #[test]
    fn related_questions_skip_hits_without_a_mapping() {
        let questions = related_questions(&[question_hit("q?", 0.1, &[]), question_hit("r?", 0.2, &["d"])]);
        assert_eq!(questions.len(), 1);
        assert_eq!(questions[0].question, "r?");
    }
}
