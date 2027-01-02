//! Retrieval: parallel vector and lexical channels plus optional graph expansion, fused with RRF.
//!
//! 1. **question_vector** — nearest stored questions in Qdrant `byrag_questions`,
//!    resolved to the chunks they map to (weight 1.05);
//! 2. **document_vector** — nearest chunks in Qdrant `byrag_documents` (weight 1.0);
//! 3. **bm25** — SQLite FTS5 over the tenant's corpus (weight 1.0, only when enabled).
//! 4. **graph** — new passages containing a directly linked entity, from the same tenant.
//!
//! Mirrors `retriever.py` (`retrieve_documents`) and `core_logic.py`
//! (`retrieval_metadata`): results carry `channel_ranks`, `retrieval_rank` and
//! `final_rank` alongside the fusion scores.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelatedQuestion {
    /// The stored question.
    pub question: String,
    /// The chunk it maps to.
    pub doc_id: String,
    /// Vector distance (`1 - cosine score`), lower is closer.
    pub distance: f64,
}

/// One ranked evidence item, matching Python `api.DocumentSource` (all fields present, null when absent).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentSource {
    /// Chunk id (`doc.get("doc_id") or doc.get("id")` in Python).
    pub id: Option<String>,
    /// Passage text.
    pub text: String,
    /// Source document name.
    pub source: Option<String>,
    /// Stable source identifier, chunk locator and immutable revision of the cited passage.
    #[serde(default)]
    pub document_id: String,
    /// Publication sequence within this source, independent of business effective dates.
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub document_version: Option<i64>,
    /// Immutable publication token for optimistic updates.
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub document_revision: Option<String>,
    /// Effective publication and business scope, when the source is governed.
    #[serde(default,skip_serializing_if="Option::is_none")]
    pub publication: Option<Value>,
    /// Zero-based segment within the source when encoded in the upstream identifier.
    #[serde(default)]
    pub chunk_index: Option<usize>,
    /// SHA-256 of the exact quoted text, independent of ranking and cache state.
    #[serde(default)]
    pub passage_revision: String,
    /// Best vector distance across vector channels.
    pub distance: Option<f64>,
    /// Best question-vector distance.
    pub question_distance: Option<f64>,
    /// Best BM25 score.
    pub bm25_score: Option<f64>,
    /// Fused RRF score (always a number so the UI can format it).
    pub rrf_score: f64,
    /// Cross-encoder score, set only when reranking succeeded.
    pub rerank_score: Option<f64>,
    /// Channels that matched this chunk.
    pub matched_via: Vec<String>,
    /// Best rank (1-based) in each channel that matched it.
    pub channel_ranks: BTreeMap<String, usize>,
    /// Rank (1-based) after first-stage RRF fusion, before reranking.
    pub retrieval_rank: Option<usize>,
    /// Rank (1-based) in the final result returned to the caller.
    pub final_rank: Option<usize>,
}

pub(crate) fn passage_revision(text: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

impl DocumentSource {
    /// Convert a `FusedDoc` into a `DocumentSource` (no ranks yet).
    pub fn from_fused(doc: FusedDoc) -> Self {
        let (document_id, index) = crate::corpus::split_chunk_id(&doc.id);
        let chunk_index = (document_id != doc.id).then_some(index);
        let passage_revision = passage_revision(&doc.text);
        Self {
            document_id,
            document_version: None,
            document_revision: None,
            publication: None,
            chunk_index,
            passage_revision,
            id: Some(doc.id),
            text: doc.text,
            source: doc.source,
            distance: doc.distance,
            question_distance: doc.question_distance,
            bm25_score: doc.bm25_score,
            rrf_score: doc.rrf_score,
            rerank_score: doc.rerank_score,
            matched_via: doc.matched_via,
            channel_ranks: BTreeMap::new(),
            retrieval_rank: None,
            final_rank: None,
        }
    }
}

impl From<DocumentSource> for FusedDoc {
    fn from(doc: DocumentSource) -> Self {
        FusedDoc {
            id: doc.id.unwrap_or_default(),
            text: doc.text,
            source: doc.source,
            distance: doc.distance,
            question_distance: doc.question_distance,
            bm25_score: doc.bm25_score,
            rrf_score: doc.rrf_score,
            rerank_score: doc.rerank_score,
            matched_via: doc.matched_via,
        }
    }
}

/// The result of the first-stage retrieval.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Retrieval {
    /// Fused candidates, best first (RRF order, before reranking truncation to `top_k`).
    pub documents: Vec<FusedDoc>,
    /// Nearest stored questions.
    pub related_questions: Vec<RelatedQuestion>,
    /// Channels that produced at least one hit.
    pub channels_used: Vec<String>,
    /// Channels that failed without aborting (non-empty only for non-fatal skips).
    pub channel_errors: Vec<String>,
    /// Per-document best rank per channel, keyed by chunk id.
    pub channel_ranks: HashMap<String, BTreeMap<String, usize>>,
}

impl Retrieval {
    /// `true` when no channel produced anything.
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty() && self.related_questions.is_empty()
    }

    /// Attach `channel_ranks` and `retrieval_rank` and convert to `DocumentSource`.
    pub fn into_sources(&self) -> Vec<DocumentSource> {
        self.documents
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, doc)| {
                let id = doc.id.clone();
                let channel_ranks = self.channel_ranks.get(&id).cloned().unwrap_or_default();
                let mut source = DocumentSource::from_fused(doc);
                source.retrieval_rank = Some(index + 1);
                source.final_rank = Some(index + 1);
                source.channel_ranks = channel_ranks;
                source
            })
            .collect()
    }
}

/// Convert `Retrieval` + post-rerank `DocumentSource` list preserving `retrieval_rank` from RRF.
pub fn apply_final_order(retrieval: &Retrieval, docs: Vec<FusedDoc>) -> Vec<DocumentSource> {
    let retrieval_rank_by_id: HashMap<&str, usize> = retrieval
        .documents
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.as_str(), i + 1))
        .collect();
    docs.into_iter()
        .enumerate()
        .map(|(index, doc)| {
            let id = doc.id.clone();
            let retrieval_rank = retrieval_rank_by_id.get(id.as_str()).copied().or(Some(index + 1));
            let channel_ranks = retrieval.channel_ranks.get(&id).cloned().unwrap_or_default();
            DocumentSource {
                channel_ranks,
                retrieval_rank,
                final_rank: Some(index + 1),
                ..DocumentSource::from_fused(doc)
            }
        })
        .collect()
}

/// Report a failed channel and continue with the remaining channels (fail-open).
/// Causes go to the log only — upstream bodies/addresses never reach the client.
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

/// How many candidates each channel is asked for: `max(top_k, 5)` (`retriever.py`).
pub fn channel_k(limit: usize) -> usize {
    limit.clamp(1, 100).max(5)
}

/// Run the three channels and fuse their hits (embeds the question itself).
pub async fn retrieve(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    candidate_k: usize,
    use_bm25: bool,
) -> ApiResult<Retrieval> {
    retrieve_with_embedding(state, tenant_id, question, candidate_k, use_bm25, None).await
}

/// Like [`retrieve`], reusing an already-computed query `embedding` when provided.
pub async fn retrieve_with_embedding(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    candidate_k: usize,
    use_bm25: bool,
    query_vector: Option<Vec<f32>>,
) -> ApiResult<Retrieval> {
    validate_tenant_id(tenant_id)?;
    let vector = match query_vector {
        Some(v) => Ok(Some(v)),
        None => embed_query_text(state, question).await,
    };
    Ok(
        retrieve_prepared(state, tenant_id, question, candidate_k, use_bm25, vector)
            .await?
            .finish(),
    )
}

pub(crate) struct Candidates {
    pub(crate) channels: Vec<Channel>,
    related_questions: Vec<RelatedQuestion>,
    channel_errors: Vec<String>,
    fused_limit: usize,
}

/// A failed prefetch is a completed attempt. Do not issue a second embedding request.
pub(crate) async fn retrieve_prepared(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    candidate_k: usize,
    use_bm25: bool,
    query_vector: ApiResult<Option<Vec<f32>>>,
) -> ApiResult<Candidates> {
    validate_tenant_id(tenant_id)?;
    let fused_limit = candidate_k.clamp(1, 100);
    let search_limit = channel_k(fused_limit);
    let mut channel_errors = Vec::new();
    let vector = query_vector.unwrap_or_else(|error| {
        tracing::warn!(error = %error, "query embedding failed; vector channels skipped");
        channel_errors.push("embedding unavailable".to_string());
        None
    });

    let (question_hits, document_hits, lexical_hits) = tokio::join!(
        async {
            match &vector {
                Some(vector) if state.qdrant.is_configured() => state.qdrant.search_questions(tenant_id, vector, search_limit).await,
                _ => Ok(Vec::new()),
            }
        },
        async {
            match &vector {
                Some(vector) if state.qdrant.is_configured() => state.qdrant.search_documents(tenant_id, vector, search_limit).await,
                _ => Ok(Vec::new()),
            }
        },
        lexical(state, tenant_id, question, search_limit, use_bm25),
    );

    let question_hits = unwrap_channel(CHANNEL_QUESTION_VECTOR, question_hits, &mut channel_errors);
    let document_hits = unwrap_channel(CHANNEL_DOCUMENT_VECTOR, document_hits, &mut channel_errors);
    let lexical_hits = unwrap_channel(CHANNEL_BM25, lexical_hits, &mut channel_errors);

    // Keep vector-only deployments working until this tenant uses local publication.
    // The reservation file survives a clear, so failed remote deletes cannot revive data.
    let managed = state.tenant_data.tenant_dir(tenant_id)?.join(".publication.lock").exists();
    let (question_hits, document_hits) = if let Some(corpus) = state.corpus.get(tenant_id, false)? {
        blocking(move || {
            let mut docs = document_hits;
            let mut questions = question_hits;
            if managed || corpus.has_versions()? {
                corpus.filter_live(&mut docs, &mut questions)?;
            }
            Ok((questions, docs))
        }).await?
    } else if managed {
        (Vec::new(), Vec::new())
    } else {
        (question_hits, document_hits)
    };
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

    Ok(Candidates {
        channels: vec![question_channel, document_channel, lexical_channel],
        related_questions,
        channel_errors,
        fused_limit,
    })
}

impl Candidates {
    /// Expand at most eight neighbor names. An assertion or its attributes are never
    /// a document. Resolve from the tenant corpus and do not count the same text twice.
    pub(crate) async fn expand_graph(
        &mut self,
        state: &AppState,
        tenant: &str,
        question: &str,
        graph: &crate::graph::GraphContext,
    ) {
        let question = question.to_lowercase();
        let mut terms = Vec::new();
        for name in graph.relations.iter().flat_map(|r| [&r.source, &r.target]) {
            let term = name.trim().to_lowercase();
            if (2..=96).contains(&term.chars().count())
                && !question.contains(&term)
                && !terms.contains(&term)
            {
                terms.push(term);
                if terms.len() == 8 {
                    break;
                }
            }
        }
        if terms.is_empty() {
            return;
        }
        let result = lexical(
            state,
            tenant,
            &terms.join(" "),
            channel_k(self.fused_limit),
            true,
        )
        .await;
        let rows = unwrap_channel("graph", result, &mut self.channel_errors);
        let direct: HashSet<_> = self
            .channels
            .iter()
            .flat_map(|c| c.hits.iter().map(|h| h.doc_id.as_str()))
            .collect();
        let hits = rows
            .into_iter()
            .filter(|row| {
                let text = row.text.to_lowercase();
                !direct.contains(row.id.as_str()) && terms.iter().any(|term| text.contains(term))
            })
            .map(|row| ChannelHit::new(row.id, row.text, row.source).with_bm25_score(row.score))
            .collect();
        self.channels.push(Channel {
            name: "graph",
            weight: WEIGHT_BM25,
            hits,
        });
    }

    pub(crate) fn finish(self) -> Retrieval {
        let Candidates {
            channels,
            related_questions,
            channel_errors,
            fused_limit,
        } = self;
        let mut channel_ranks: HashMap<String, BTreeMap<String, usize>> = HashMap::new();
        for channel in &channels {
            let mut seen: HashSet<&str> = HashSet::new();
            let mut rank = 0usize;
            for hit in &channel.hits {
                if !seen.insert(hit.doc_id.as_str()) {
                    continue;
                }
                rank += 1;
                channel_ranks
                    .entry(hit.doc_id.clone())
                    .or_default()
                    .insert(channel.name.to_string(), rank);
            }
        }

        let documents = fuse(&channels, fused_limit);
        let channels_used = channels
            .iter()
            .filter(|channel| !channel.hits.is_empty())
            .map(|channel| channel.name.to_string())
            .collect();

        Retrieval {
            documents,
            related_questions,
            channels_used,
            channel_errors,
            channel_ranks,
        }
    }
}

/// Embed the question once; `Ok(None)` when a vector channel is not configured.
pub async fn embed_query_text(state: &AppState, question: &str) -> ApiResult<Option<Vec<f32>>> {
    embed_query(state, question, None).await
}

async fn embed_query(state: &AppState, question: &str, query_prefix: Option<&str>) -> ApiResult<Option<Vec<f32>>> {
    if !state.qdrant.is_configured() || !state.embedding.is_configured() {
        return Ok(None);
    }
    // Embedding vector cache (L1 + Redis L2 when enabled), keyed by model + effective prefix + text
    // so prefix changes never mix vectors. EMBEDDING_MAX_WORKERS semaphore lives inside EmbeddingClient.
    let effective_prefix = query_prefix.unwrap_or(&state.config.embedding.query_prefix);
    let cache_key = crate::cache_tiered::TieredCache::make_embedding_key(
        &format!("{}:{}", state.config.embedding.model, effective_prefix),
        question,
    );
    if state.cache.is_enabled() {
        if let Some(cached) = state.cache.get_embedding(&cache_key).await {
            if !cached.is_empty() {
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

/// The nearest questions with every chunk each maps to (Python `retriever.py` emits one row per mapped doc).
fn related_questions(hits: &[QuestionHit]) -> Vec<RelatedQuestion> {
    let mut out = Vec::new();
    for hit in hits {
        for doc_id in &hit.doc_ids {
            out.push(RelatedQuestion {
                question: hit.question.clone(),
                doc_id: doc_id.clone(),
                distance: hit.distance,
            });
        }
    }
    out
}

/// Turn question hits into chunk hits, best question first, one hit per chunk.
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
                .with_question_distance(hit.distance)
                .with_distance(hit.distance),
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


/// Batch size for the cross-encoder reranker (`RERANK_BATCH_SIZE`, default 8, clamped `1..=60`).
fn rerank_batch_size() -> usize {
    std::env::var("RERANK_BATCH_SIZE")
        .ok()
        .and_then(|v| v.trim().parse::<i64>().ok())
        .map_or(8, |n| n.clamp(1, 60) as usize)
}

/// Cross-encoder reranking (exact port of `reranker.py` `rerank_documents`).
///
/// Batches candidates by `RERANK_BATCH_SIZE` so the global top-N is guaranteed to
/// be in the union of per-batch top-N results. On any transport/HTTP/schema error
/// returns the original RRF order truncated to `top_n` (without `rerank_score`).
pub async fn rerank_documents(
    state: &AppState,
    query: &str,
    documents: Vec<FusedDoc>,
    top_n: usize,
) -> Vec<FusedDoc> {
    let limit = if top_n > 0 { top_n.min(documents.len()) } else { documents.len() };
    if documents.is_empty() {
        return Vec::new();
    }
    let Some(base_url) = state
        .config
        .rerank
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        let mut out = documents;
        out.truncate(limit);
        return out;
    };

    match rerank_batched(state, base_url, query, &documents, limit).await {
        Ok(ranked) => ranked,
        Err(error) => {
            tracing::warn!(error = %error, "reranker call failed; using RRF for all candidates");
            let mut out = documents;
            out.truncate(limit);
            out
        }
    }
}

async fn rerank_batched(
    state: &AppState,
    base_url: &str,
    query: &str,
    documents: &[FusedDoc],
    limit: usize,
) -> crate::error::ApiResult<Vec<FusedDoc>> {
    let http = reqwest::Client::builder()
        .timeout(state.config.rerank.timeout)
        .no_proxy()
        .build()
        .map_err(|err| crate::error::ApiError::internal("rerank http client", err))?;
    let url = crate::util::join_url(base_url, "rerank");
    let batch_size = rerank_batch_size();
    let texts: Vec<String> = documents.iter().map(|d| crate::util::truncate_chars(&d.text, 3000).to_string()).collect();

    let mut scores: std::collections::HashMap<usize, f64> = std::collections::HashMap::new();
    for start in (0..texts.len()).step_by(batch_size) {
        let end = (start + batch_size).min(texts.len());
        let batch = &texts[start..end];
        let count = limit.min(batch.len());
        let mut payload = serde_json::json!({
            "query": query,
            "documents": batch,
            "top_n": count,
        });
        if !state.config.rerank.model.trim().is_empty() {
            payload["model"] = serde_json::Value::String(state.config.rerank.model.clone());
        }
        let mut req = http.post(&url).json(&payload);
        if !state.config.rerank.api_key.is_empty() {
            req = req.bearer_auth(state.config.rerank.api_key.expose());
        }
        let resp = req.send().await.map_err(|e| crate::error::ApiError::upstream("rerank", e))?;
        if !resp.status().is_success() {
            return Err(crate::error::ApiError::upstream("rerank", format!("HTTP {}", resp.status())));
        }
        let body: Value = resp.json().await.map_err(|e| crate::error::ApiError::upstream("rerank", e))?;
        let ranked = body
            .get("results")
            .and_then(Value::as_array)
            .ok_or_else(|| crate::error::ApiError::upstream("rerank", "response has no results"))?;
        if ranked.len() < count {
            return Err(crate::error::ApiError::upstream("rerank", "incomplete reranking batch"));
        }
        for item in ranked {
            let Some(index) = item.get("index").and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()) else {
                return Err(crate::error::ApiError::upstream("rerank", "invalid index type"));
            };
            let Some(score) = item.get("relevance_score").and_then(Value::as_f64).filter(|s| s.is_finite()) else {
                return Err(crate::error::ApiError::upstream("rerank", "invalid relevance score"));
            };
            if index >= batch.len() || scores.contains_key(&(start + index)) {
                return Err(crate::error::ApiError::upstream("rerank", "duplicate or out-of-range index"));
            }
            scores.insert(start + index, score);
        }
    }

    let mut order: Vec<usize> = scores.keys().copied().collect();
    order.sort_by(|&a, &b| {
        scores[&b]
            .total_cmp(&scores[&a])
            .then_with(|| a.cmp(&b))
    });
    let mut out = Vec::with_capacity(limit.min(order.len()));
    for i in order.into_iter().take(limit) {
        let mut doc = documents[i].clone();
        doc.rerank_score = Some((scores[&i] * 1_000_000.0).round() / 1_000_000.0);
        out.push(doc);
    }
    Ok(out)
}

/// Serialise `related_questions` the way the Python API does (a list of objects, `[]` when empty).
pub fn related_questions_value(questions: &[RelatedQuestion]) -> Value {
    serde_json::to_value(questions).unwrap_or(Value::Array(Vec::new()))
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
        let value = related_questions_value(&questions);
        assert_eq!(value[0]["question"], "q?");
        assert_eq!(value[0]["doc_id"], "d");
        assert_eq!(value[0]["distance"], 0.25);
        assert_eq!(related_questions_value(&[]), serde_json::json!([]));
    }

    #[test]
    fn related_questions_emit_each_mapped_doc() {
        let questions = related_questions(&[question_hit("q?", 0.1, &[]), question_hit("r?", 0.2, &["d", "e"])]);
        assert_eq!(questions.len(), 2);
        assert_eq!(questions[0].doc_id, "d");
        assert_eq!(questions[1].doc_id, "e");
    }

    #[test]
    fn document_source_serializes_all_python_keys() {
        let doc = DocumentSource::from_fused(FusedDoc {
            id: "c1".into(),
            text: "hello".into(),
            source: None,
            distance: None,
            question_distance: None,
            bm25_score: None,
            rrf_score: 0.016,
            rerank_score: None,
            matched_via: vec!["bm25".into()],
        });
        let v = serde_json::to_value(&doc).unwrap();
        for key in [
            "id", "text", "source", "distance", "question_distance", "bm25_score", "rrf_score",
            "rerank_score", "matched_via", "channel_ranks", "retrieval_rank", "final_rank",
        ] {
            assert!(v.get(key).is_some(), "missing {key}: {v}");
        }
        assert!(v["rrf_score"].is_number());
        assert!(v["rerank_score"].is_null());
    }
}
