//! Document ingestion (`POST /api/build`): chunk → store → embed → upsert.
//!
//! For every document each requested chunk size produces chunks with ids
//! `<doc_id>_size_<n>_chunk_<i>` (the Python id scheme). Chunks are written to
//! the tenant's corpus (SQLite + FTS5), embedded in batches, and upserted into
//! Qdrant `byrag_documents` with payload `tenant_id`, `doc_id`, `source`, `text`.
//! Generated questions (optional) go to the corpus and to `byrag_questions`
//! with payload `tenant_id`, `question`, `doc_ids`.
//!
//! Re-ingesting a document replaces it: chunks, vectors and questions that the
//! new text no longer contains are deleted first.

use std::collections::{HashMap, HashSet};

use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::chunking::{chunk_text, parse_chunk_sizes};
use crate::clients::llm::{CompletionOptions, LlmClient, Message};
use crate::clients::qdrant::{DocumentPoint, QuestionPoint};
use crate::corpus::Chunk;
use crate::error::{ApiError, ApiResult};
use crate::metrics::Counter;
use crate::state::AppState;
use crate::util::{blocking, char_len, truncate_chars};

/// Largest number of documents accepted in one build request.
pub const MAX_DOCUMENTS: usize = 100;
/// Longest document name accepted.
pub const MAX_NAME_CHARS: usize = 200;
/// Longest text sent to the question generator per chunk.
const QUESTION_CONTEXT_CHARS: usize = 4000;

/// One document to ingest.
#[derive(Debug, Clone, Deserialize)]
pub struct DocumentInput {
    /// File name; becomes the document id and the `source` payload field.
    pub name: String,
    /// Plain text or Markdown content.
    pub text: String,
}

/// `POST /api/build` body (JSON variant).
#[derive(Debug, Clone, Deserialize)]
pub struct BuildRequest {
    /// Documents to ingest.
    pub documents: Vec<DocumentInput>,
    /// Comma-separated chunk sizes, e.g. `"1000"` or `"500,1000"`.
    #[serde(default = "default_chunk_sizes")]
    pub chunk_sizes: String,
    /// Generate questions per chunk and index them for question-to-question retrieval.
    #[serde(default)]
    pub generate_questions: bool,
}

fn default_chunk_sizes() -> String {
    "1000".to_string()
}

/// `POST /api/build` response.
#[derive(Debug, Clone, Serialize)]
pub struct BuildResponse {
    /// `success` or `partial_success`.
    pub status: String,
    /// Counts and per-document details.
    pub detail: serde_json::Value,
}

/// What one document contributed.
#[derive(Debug, Clone, Serialize)]
pub struct DocumentResult {
    /// Document id.
    pub doc_id: String,
    /// Number of chunks.
    pub chunks: usize,
    /// Number of generated questions.
    pub questions: usize,
}

/// Outcome of a build.
#[derive(Debug, Clone, Default)]
pub struct BuildOutcome {
    /// Per-document results.
    pub documents: Vec<DocumentResult>,
    /// Number of chunk points upserted.
    pub chunk_points: usize,
    /// Number of question points upserted.
    pub question_points: usize,
    /// Stale chunks removed.
    pub chunks_removed: usize,
    /// Non-fatal errors.
    pub errors: Vec<String>,
}

impl BuildOutcome {
    /// Total chunks.
    pub fn total_chunks(&self) -> usize {
        self.documents.iter().map(|document| document.chunks).sum()
    }

    /// Total generated questions.
    pub fn total_questions(&self) -> usize {
        self.documents
            .iter()
            .map(|document| document.questions)
            .sum()
    }

    /// The `detail` object of the response.
    pub fn detail(&self) -> serde_json::Value {
        json!({
            "documents": self.documents,
            "new_files_processed_count": self.documents.len(),
            "total_documents": self.total_chunks(),
            "total_questions": self.total_questions(),
            "chunk_points_upserted": self.chunk_points,
            "question_points_upserted": self.question_points,
            "chunks_removed": self.chunks_removed,
            "errors": self.errors,
        })
    }
}

/// Normalize a document name into a document id.
///
/// Path separators are stripped (a name is never a path), control characters
/// are rejected, and the result is bounded to [`MAX_NAME_CHARS`] characters.
pub fn document_id(name: &str) -> ApiResult<String> {
    let trimmed = name.trim();
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default()
        .trim();
    if base.is_empty() || base == "." || base == ".." {
        return Err(ApiError::unprocessable("Document name must not be empty."));
    }
    if base.chars().any(|ch| ch.is_control()) {
        return Err(ApiError::unprocessable(
            "Document name contains control characters.",
        ));
    }
    if char_len(base) > MAX_NAME_CHARS {
        return Err(ApiError::unprocessable(format!(
            "Document name must be at most {MAX_NAME_CHARS} characters."
        )));
    }
    Ok(base.to_string())
}

/// A validated build request: `(document id, text)` pairs and the chunk sizes.
pub type ValidatedBuild = (Vec<(String, String)>, Vec<usize>);

/// Validate a build request and return `(documents, chunk_sizes)`.
pub fn validate(
    request: &BuildRequest,
    max_document_chars: usize,
    max_chunks: usize,
) -> ApiResult<ValidatedBuild> {
    if request.documents.is_empty() {
        return Err(ApiError::unprocessable(
            "At least one document is required.",
        ));
    }
    if request.documents.len() > MAX_DOCUMENTS {
        return Err(ApiError::unprocessable(format!(
            "At most {MAX_DOCUMENTS} documents are allowed per build (got {}).",
            request.documents.len()
        )));
    }
    crate::ingest_pipeline::enforce_parsed_chunk_sizes(&request.chunk_sizes)?;
    let sizes = parse_chunk_sizes(&request.chunk_sizes)?;
    let text_bytes: usize = request
        .documents
        .iter()
        .fold(0usize, |acc, d| acc.saturating_add(d.text.len()));
    crate::ingest_pipeline::enforce_chunk_estimate(text_bytes, &sizes, max_chunks)?;
    let mut documents = Vec::with_capacity(request.documents.len());
    let mut seen = HashSet::new();
    for document in &request.documents {
        let doc_id = document_id(&document.name)?;
        if !seen.insert(doc_id.clone()) {
            return Err(ApiError::unprocessable(format!(
                "Duplicate document name: {doc_id}"
            )));
        }
        if document.text.trim().is_empty() {
            return Err(ApiError::unprocessable(format!(
                "Document {doc_id} has no text."
            )));
        }
        if char_len(&document.text) > max_document_chars {
            return Err(ApiError::unprocessable(format!(
                "Document {doc_id} exceeds the {max_document_chars} character limit."
            )));
        }
        documents.push((doc_id, document.text.clone()));
    }
    // Chunk counts are known before anything is written.
    let total: usize = documents
        .iter()
        .map(|(_, text)| {
            sizes
                .iter()
                .map(|size| chunk_text(text, *size).len())
                .sum::<usize>()
        })
        .sum();
    if total > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "Upload would create {total} chunks, exceeding the limit of {max_chunks}. \
             Use larger chunk sizes or upload fewer/smaller documents."
        )));
    }
    Ok((documents, sizes))
}

/// Chunk one document across all sizes.
pub fn chunk_document(doc_id: &str, text: &str, sizes: &[usize]) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    for size in sizes {
        for (index, chunk) in chunk_text(text, *size).into_iter().enumerate() {
            chunks.push(Chunk {
                id: format!("{doc_id}_size_{size}_chunk_{index}"),
                source: doc_id.to_string(),
                chunk_size: *size,
                text: chunk,
            });
        }
    }
    chunks
}

/// Parse the question generator's answer into standalone questions.
///
/// Numbered or bulleted prefixes are stripped, meta lines ("以下是…：") are
/// dropped, duplicates and very short lines are removed, and at most `max`
/// questions are kept (port of `question_generator._parse_questions`).
pub fn parse_questions(text: &str, max: usize) -> Vec<String> {
    const PREFIXES: [&str; 5] = ["-", "*", "•", "Q", "q"];
    let mut questions = Vec::new();
    let mut seen = HashSet::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let is_meta = [
            "以下是",
            "下面",
            "相关问题",
            "问题如下",
            "here are",
            "questions",
        ]
        .iter()
        .any(|prefix| lower.starts_with(prefix));
        if is_meta && (line.ends_with(':') || line.ends_with('：')) {
            continue;
        }
        let cleaned = strip_prefix(line, &PREFIXES);
        if char_len(&cleaned) < 4 || !seen.insert(cleaned.clone()) {
            continue;
        }
        questions.push(cleaned);
        if questions.len() >= max {
            break;
        }
    }
    questions
}

/// Separators that may follow a list number.
const LIST_SEPARATORS: [char; 6] = ['.', '、', ')', '）', ':', '：'];

/// Drop a leading ASCII number and the list separator after it, if both are present.
fn strip_numbered_prefix(text: &str) -> Option<&str> {
    // ASCII digits are one byte each, so the byte offset equals the count.
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 {
        return None;
    }
    let tail = text[digits..].trim_start();
    tail.strip_prefix(LIST_SEPARATORS).map(str::trim)
}

/// Remove a bullet, `Q1:` or `1.` / `1、` style prefix.
fn strip_prefix(line: &str, prefixes: &[&str]) -> String {
    let mut rest = line.trim_start();
    for prefix in prefixes {
        let Some(after) = rest.strip_prefix(prefix) else {
            continue;
        };
        let after = after.trim_start();
        if let Some(cleaned) = strip_numbered_prefix(after) {
            return cleaned.to_string();
        }
        if matches!(*prefix, "-" | "*" | "•") {
            // A bare bullet: drop it and look for a number behind it.
            rest = after;
        }
    }
    // A bare number followed by a separator, e.g. "1. ...".
    strip_numbered_prefix(rest).unwrap_or(rest).to_string()
}

/// The question-generation messages for one chunk.
pub fn question_messages(chunk: &str, per_chunk: usize) -> Vec<Message> {
    vec![
        Message::system(format!(
            "你是一个精准的问答数据生成助手。根据给定文本片段，生成{per_chunk}个用户可能会提出的高质量问题。\
             每行输出一个问题，不要输出序号、前缀或解释性文字。"
        )),
        Message::user(format!(
            "请根据以下内容生成{per_chunk}个最核心的问题：\n\n{}",
            truncate_chars(chunk, QUESTION_CONTEXT_CHARS)
        )),
    ]
}

/// Generate questions for every chunk with bounded concurrency.
///
/// A failing chunk is recorded in `errors` and skipped; the others still count.
pub(crate) async fn generate_questions(
    llm: &LlmClient,
    chunks: &[Chunk],
    per_chunk: usize,
    concurrency: usize,
    errors: &mut Vec<String>,
) -> Vec<(String, String)> {
    if per_chunk == 0 || chunks.is_empty() || !llm.is_configured() {
        return Vec::new();
    }
    let options = CompletionOptions {
        max_tokens: 300,
        temperature: 0.5,
        json_object: false,
    };
    // The closure yields owned data so the future it returns does not borrow its argument.
    let items: Vec<(String, String)> = chunks
        .iter()
        .map(|chunk| (chunk.id.clone(), chunk.text.clone()))
        .collect();
    let results = stream::iter(items.into_iter().map(|(chunk_id, text)| {
        let options = options.clone();
        async move {
            let answer = llm
                .complete(&question_messages(&text, per_chunk), &options)
                .await;
            (chunk_id, answer)
        }
    }))
    .buffer_unordered(concurrency.max(1))
    .collect::<Vec<_>>()
    .await;

    let mut generated = Vec::new();
    for (chunk_id, answer) in results {
        match answer {
            Ok(completion) => {
                for question in parse_questions(&completion.text, per_chunk) {
                    generated.push((question, chunk_id.clone()));
                }
            }
            Err(error) => {
                // The cause is logged; the client only learns which chunk failed.
                tracing::warn!(chunk = %chunk_id, error = %error, "question generation failed for chunk");
                errors.push(format!("question generation failed for {chunk_id}"));
            }
        }
    }
    generated
}

/// Run the ingestion pipeline for one tenant (holds `tenant_lock(tenant_id)` for the whole build).
pub async fn build(
    state: &AppState,
    tenant_id: &str,
    request: &BuildRequest,
) -> ApiResult<BuildOutcome> {
    let lock = state.tenant_data.tenant_lock(tenant_id)?;
    let _guard = lock.lock().await;
    build_locked(state, tenant_id, request).await
}

/// Unlocked inner entry point for callers that ALREADY hold `tenant_lock(tenant_id)`.
///
/// Prefer [`build`] (which acquires `tenant_lock`) unless `tenant_lock` is already held;
/// `tokio::sync::Mutex` is non-reentrant so callers holding the lock must not re-acquire it.
pub(crate) async fn build_locked(
    state: &AppState,
    tenant_id: &str,
    request: &BuildRequest,
) -> ApiResult<BuildOutcome> {
    let (documents, sizes) = validate(
        request,
        state.config.build.max_document_chars,
        state.config.build.max_chunks,
    )?;
    if !state.config.compat.disable_rate_limit {
        state
            .rate_limiter
            .check(crate::rate_limit::LimitClass::Build, tenant_id)?;
    }
    run_replace_build(
        state,
        tenant_id,
        documents,
        sizes,
        request.generate_questions,
        true,
        true,
    )
    .await
}

/// Replace-by-`doc_id` ingestion shared by `build()` and JSON `/api/build`.
///
/// Callers MUST rate-limit and hold `tenant_lock(tenant_id)` (both [`build`] and
/// `ingest_pipeline::build_json_documents` do). `run_replace_build` itself never
/// takes `tenant_lock` so it can safely be called while the caller holds it.
pub(crate) async fn run_replace_build(
    state: &AppState,
    tenant_id: &str,
    documents: Vec<(String, String)>,
    sizes: Vec<usize>,
    generate_q: bool,
    use_bm25: bool,
    persist_metadata: bool,
) -> ApiResult<BuildOutcome> {
    // PR #2 exact chunk budget AFTER chunking and BEFORE question generation or embedding.
    let total_new_chunks: usize = documents
        .iter()
        .map(|(_, text)| {
            sizes
                .iter()
                .map(|size| chunk_text(text, *size).len())
                .sum::<usize>()
        })
        .sum();
    let max_chunks = state.config.build.max_chunks;
    if total_new_chunks > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "Build would create {total_new_chunks} chunks, exceeding the limit of {max_chunks}. \
             Use larger chunk sizes or upload fewer/smaller files."
        )));
    }
    if !state.embedding.is_configured() || !state.qdrant.is_configured() {
        return Err(ApiError::unavailable(
            "Ingestion requires the embedding service and the vector store (set EMBEDDING_BASE_URL and QDRANT_URL).",
        ));
    }
    if generate_q && !state.llm.is_configured() {
        return Err(ApiError::unavailable(
            "Question generation requires the LLM (set LLM_BASE_URL and LLM_MODEL).",
        ));
    }

    // Captured after acquiring the tenant lock so only clears from OTHER processes
    // (which bump `corpus_versions` without this process's mutex) appear here.
    let ver_before = state.corpus_versions.get_async(tenant_id).await;
    let corpus = state
        .corpus
        .get(tenant_id, true)?
        .ok_or_else(|| ApiError::internal("open corpus", "registry returned no corpus"))?;
    let mut outcome = BuildOutcome::default();
    let mut all_chunks: Vec<Chunk> = Vec::new();
    let mut all_prev_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();

    for (doc_id, text) in &documents {
        let chunks = chunk_document(doc_id, text, &sizes);
        let new_ids: HashSet<&str> = chunks.iter().map(|chunk| chunk.id.as_str()).collect();
        let existing = {
            let corpus = corpus.clone();
            let doc_id = doc_id.clone();
            blocking(move || corpus.chunk_ids_for_document(&doc_id)).await?
        };
        all_prev_ids.extend(existing.iter().cloned());
        let stale: Vec<String> = existing
            .into_iter()
            .filter(|id| !new_ids.contains(id.as_str()))
            .collect();
        if !stale.is_empty() {
            outcome.chunks_removed += stale.len();
            if let Err(error) = state.qdrant.delete_chunks(tenant_id, &stale).await {
                tracing::warn!(error = %error, "could not delete stale chunk points");
            }
            let stale_for_corpus = stale.clone();
            let removed = {
                let corpus = corpus.clone();
                blocking(move || corpus.delete_chunks(&stale_for_corpus)).await?
            };
            tracing::info!(doc_id, removed, "removed stale chunks");
        }
        // M-4: replacing a document always removes its old questions, even when every
        // chunk id was reused (or `generate_questions` is now false).
        let doc_id_for_questions = doc_id.clone();
        let corpus_for_questions = corpus.clone();
        blocking(move || corpus_for_questions.delete_questions_for_document(&doc_id_for_questions))
            .await?;
        let written = {
            let corpus = corpus.clone();
            let chunks = chunks.clone();
            blocking(move || corpus.upsert_chunks(&chunks)).await?
        };
        debug_assert_eq!(written, chunks.len());
        outcome.documents.push(DocumentResult {
            doc_id: doc_id.clone(),
            chunks: chunks.len(),
            questions: 0,
        });
        all_chunks.extend(chunks);
    }

    // Delete Qdrant question vectors for ALL previous chunk ids of replaced documents
    // (chunk ids that stayed identical otherwise keep orphaned question vectors).
    let prev_ids: Vec<String> = all_prev_ids.into_iter().collect();
    for batch in prev_ids.chunks(512) {
        if let Err(error) = state
            .qdrant
            .delete_questions_for_chunks(tenant_id, batch)
            .await
        {
            tracing::warn!(error = %error, "could not delete old question points for replaced documents");
        }
    }

    // Embed every chunk (batched, bounded concurrency) and upsert the vectors.
    let texts: Vec<&str> = all_chunks.iter().map(|chunk| chunk.text.as_str()).collect();
    let vectors = state.embedding.embed_documents(&texts).await?;
    state.metrics.embedding_calls_total.add(1);
    if vectors.len() != all_chunks.len() {
        return Err(ApiError::upstream(
            "embedding",
            format!(
                "expected {} vectors, received {}",
                all_chunks.len(),
                vectors.len()
            ),
        ));
    }
    if state.corpus_versions.get_async(tenant_id).await != ver_before {
        // A concurrent `DELETE /api/corpus` ran while embedding was in flight (possibly in
        // another process). Do NOT resurrect deleted data into Qdrant.
        let chunk_ids: Vec<String> = all_chunks.iter().map(|c| c.id.clone()).collect();
        rollback_replaced_documents(state, &corpus, tenant_id, &documents, &chunk_ids).await;
        return Err(ApiError::unprocessable(
            "Corpus was cleared concurrently during build; rebuild aborted.",
        ));
    }
    let points: Vec<DocumentPoint> = all_chunks
        .iter()
        .zip(vectors)
        .map(|(chunk, vector)| DocumentPoint {
            doc_id: chunk.id.clone(),
            text: chunk.text.clone(),
            source: chunk.source.clone(),
            vector,
        })
        .collect();
    outcome.chunk_points = state.qdrant.upsert_documents(tenant_id, &points).await?;
    state
        .metrics
        .chunks_indexed_total
        .add(outcome.chunk_points as u64);
    state
        .metrics
        .documents_indexed_total
        .add(documents.len() as u64);

    if generate_q {
        let per_chunk = state.config.build.questions_per_chunk;
        let generated = generate_questions(
            &state.llm,
            &all_chunks,
            per_chunk,
            state.config.build.question_concurrency,
            &mut outcome.errors,
        )
        .await;
        if !generated.is_empty() {
            // One point per question; a question generated by several chunks maps to all of them.
            let mut by_question: HashMap<String, Vec<String>> = HashMap::new();
            let mut order: Vec<String> = Vec::new();
            for (question, chunk_id) in &generated {
                let entry = by_question.entry(question.clone()).or_insert_with(|| {
                    order.push(question.clone());
                    Vec::new()
                });
                if !entry.contains(chunk_id) {
                    entry.push(chunk_id.clone());
                }
            }
            let unique: Vec<String> = order;
            let question_texts: Vec<&str> = unique.iter().map(String::as_str).collect();
            let question_vectors = state.embedding.embed_documents(&question_texts).await?;
            state.metrics.embedding_calls_total.add(1);
            if question_vectors.len() == unique.len() {
                if state.corpus_versions.get_async(tenant_id).await != ver_before {
                    rollback_generated_questions(&corpus, &documents).await;
                    return Err(ApiError::unprocessable(
                        "Corpus was cleared concurrently during build; question indexing aborted.",
                    ));
                }
                let question_points: Vec<QuestionPoint> = unique
                    .iter()
                    .zip(question_vectors)
                    .map(|(question, vector)| QuestionPoint {
                        question: question.clone(),
                        doc_ids: by_question.get(question).cloned().unwrap_or_default(),
                        vector,
                    })
                    .collect();
                outcome.question_points = state
                    .qdrant
                    .upsert_questions(tenant_id, &question_points)
                    .await?;
            } else {
                outcome.errors.push(format!(
                    "question embeddings: expected {}, received {}",
                    unique.len(),
                    question_vectors.len()
                ));
            }

            if state.corpus_versions.get_async(tenant_id).await == ver_before {
                let rows: Vec<(String, String, String)> = generated
                    .iter()
                    .map(|(question, chunk_id)| {
                        let doc_id = chunk_id
                            .split("_size_")
                            .next()
                            .unwrap_or(chunk_id)
                            .to_string();
                        (question.clone(), doc_id, chunk_id.clone())
                    })
                    .collect();
                let corpus_for_questions = corpus.clone();
                blocking(move || corpus_for_questions.insert_questions(&rows)).await?;
            } else {
                rollback_generated_questions(&corpus, &documents).await;
                return Err(ApiError::unprocessable(
                    "Corpus was cleared concurrently during question indexing; build aborted.",
                ));
            }
            attribute_questions_to_documents(&mut outcome, &all_chunks, &generated);
        }
    }

    if state.corpus_versions.get_async(tenant_id).await != ver_before {
        rollback_generated_questions(&corpus, &documents).await;
        return Err(ApiError::unprocessable(
            "Corpus was cleared concurrently during build; rebuild aborted.",
        ));
    }
    if persist_metadata {
        persist_json_build_metadata(state, tenant_id, &documents, use_bm25)?;
    }

    state.cache.invalidate_tenant(tenant_id);
    state.corpus_versions.bump_async(tenant_id).await;
    Ok(outcome)
}

async fn rollback_generated_questions(
    corpus: &std::sync::Arc<crate::corpus::TenantCorpus>,
    documents: &[(String, String)],
) {
    let corpus = corpus.clone();
    let doc_ids: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    let _ = blocking(move || {
        for doc_id in &doc_ids {
            corpus.delete_questions_for_document(doc_id)?;
        }
        Ok(())
    })
    .await;
}

/// Undo local SQLite rows written by an aborted replace build so a concurrent clear leaves
/// no resurrected local chunks or question rows behind.
async fn rollback_replaced_documents(
    state: &AppState,
    corpus: &std::sync::Arc<crate::corpus::TenantCorpus>,
    tenant_id: &str,
    documents: &[(String, String)],
    new_chunk_ids: &[String],
) {
    let corpus_handle = corpus.clone();
    let ids = new_chunk_ids.to_vec();
    let doc_ids: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    let _ = blocking(move || {
        corpus_handle.delete_chunks(&ids)?;
        for doc_id in &doc_ids {
            corpus_handle.delete_questions_for_document(doc_id)?;
        }
        Ok(())
    })
    .await;

    // Best-effort removal of local metadata/files belonging to this aborted build, but only
    // for files still matching this build's content (never clobber a newer build's files).
    let tenant_data = state.tenant_data.clone();
    let tid = tenant_id.to_string();
    let entries: Vec<(String, String)> = documents
        .iter()
        .map(|(id, text)| (id.clone(), crate::ingest_files::sha256_hex(text.as_bytes())))
        .collect();
    let _ = blocking(move || -> ApiResult<()> {
        let mut hashes = tenant_data.file_hashes(&tid)?;
        let mut changed = false;
        for (doc_id, hash) in &entries {
            if hashes.get(doc_id).map(String::as_str) == Some(hash.as_str()) {
                hashes.remove(doc_id);
                changed = true;
            }
            let dir = tenant_data.documents_dir(&tid)?;
            let path = dir.join(doc_id);
            if let Ok(bytes) = std::fs::read(&path) {
                if crate::ingest_files::sha256_hex(&bytes) == *hash {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        if changed {
            let _ = tenant_data.save_file_hashes(&tid, &hashes);
        }
        Ok(())
    })
    .await;
    state.cache.invalidate_tenant(tenant_id);
}

/// Assign generated questions to `DocumentResult`s by owning chunk (handles CSV row ids too).
pub(crate) fn attribute_questions_to_documents(
    outcome: &mut BuildOutcome,
    all_chunks: &[Chunk],
    generated: &[(String, String)],
) {
    let owner: HashMap<&str, &str> = all_chunks
        .iter()
        .map(|chunk| (chunk.id.as_str(), chunk.source.as_str()))
        .collect();
    for document in &mut outcome.documents {
        document.questions = 0;
    }
    for (_, chunk_id) in generated {
        if let Some(source) = owner.get(chunk_id.as_str()) {
            if let Some(document) = outcome
                .documents
                .iter_mut()
                .find(|doc| &doc.doc_id == source)
            {
                document.questions += 1;
            }
        }
    }
}

fn persist_json_build_metadata(
    state: &AppState,
    tenant_id: &str,
    documents: &[(String, String)],
    use_bm25: bool,
) -> ApiResult<()> {
    let tenant_data = &state.tenant_data;
    let docs_dir = tenant_data.ensure_documents_dir(tenant_id)?;
    let mut file_hashes = tenant_data.file_hashes(tenant_id)?;
    let mut processed_entries = Vec::new();
    for (doc_id, text) in documents {
        let hash = crate::ingest_files::sha256_hex(text.as_bytes());
        write_stored_file(&docs_dir.join(doc_id), text.as_bytes())?;
        file_hashes.insert(doc_id.clone(), hash.clone());
        processed_entries.push((doc_id.clone(), hash));
    }
    tenant_data.save_file_hashes(tenant_id, &file_hashes)?;
    tenant_data.record_processed(tenant_id, &processed_entries)?;
    tenant_data.set_bm25_enabled(tenant_id, use_bm25)?;
    Ok(())
}

fn write_stored_file(path: &std::path::Path, bytes: &[u8]) -> ApiResult<()> {
    let mut tmp_name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".{}.tmp", uuid::Uuid::new_v4().simple()));
    let tmp = path.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes).map_err(|err| ApiError::internal("write stored document", err))?;
    std::fs::rename(&tmp, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        ApiError::internal("store document", err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn document(name: &str, text: &str) -> DocumentInput {
        DocumentInput {
            name: name.to_string(),
            text: text.to_string(),
        }
    }

    fn request(documents: Vec<DocumentInput>, chunk_sizes: &str) -> BuildRequest {
        BuildRequest {
            documents,
            chunk_sizes: chunk_sizes.to_string(),
            generate_questions: false,
        }
    }

    #[test]
    fn document_names_become_safe_ids() {
        assert_eq!(document_id(" notes.md ").unwrap(), "notes.md");
        assert_eq!(document_id("/etc/passwd").unwrap(), "passwd");
        assert_eq!(document_id("a\\b.txt").unwrap(), "b.txt");
        for bad in ["", "   ", "/", "..", "a\nb"] {
            assert!(document_id(bad).is_err(), "{bad:?}");
        }
        assert!(document_id(&"x".repeat(MAX_NAME_CHARS + 1)).is_err());
    }

    #[test]
    fn chunk_ids_follow_the_python_scheme() {
        let text = "a".repeat(250);
        let chunks = chunk_document("notes.md", &text, &[100, 500]);
        let ids: Vec<&str> = chunks.iter().map(|chunk| chunk.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "notes.md_size_100_chunk_0",
                "notes.md_size_100_chunk_1",
                "notes.md_size_100_chunk_2",
                "notes.md_size_500_chunk_0",
            ]
        );
        assert_eq!(chunks[3].chunk_size, 500);
        assert_eq!(chunks[3].source, "notes.md");
    }

    #[test]
    fn request_validation_rejects_bad_input() {
        assert!(validate(&request(vec![], "1000"), 1000, 100).is_err());
        assert!(validate(&request(vec![document("a.md", "  ")], "1000"), 1000, 100).is_err());
        assert!(validate(
            &request(vec![document("a.md", "x"), document("a.md", "y")], "1000"),
            1000,
            100
        )
        .is_err());
        assert!(validate(&request(vec![document("a.md", "x")], "0"), 1000, 100).is_err());
        assert!(validate(
            &request(vec![document("a.md", &"x".repeat(1001))], "1000"),
            1000,
            100
        )
        .is_err());
        // Chunk budget: 3 chunks of size 100 (overlap 10) for a 250-character document, limit 2.
        let error = validate(
            &request(vec![document("a.md", &"x".repeat(250))], "100"),
            1000,
            2,
        )
        .unwrap_err();
        assert!(error.to_string().contains("exceeding the limit"), "{error}");
    }

    #[test]
    fn unknown_fields_are_ignored_like_pydantic() {
        let body = r#"{"documents":[{"name":"a","text":"b"}],"vectorizer_params":{}}"#;
        assert!(serde_json::from_str::<BuildRequest>(body).is_ok());
        let body = r#"{"documents":[{"name":"a","text":"b","extra":1}]}"#;
        assert!(serde_json::from_str::<BuildRequest>(body).is_ok());
        let ok = r#"{"documents":[{"name":"a","text":"b"}]}"#;
        let parsed: BuildRequest = serde_json::from_str(ok).unwrap();
        assert_eq!(parsed.chunk_sizes, "1000");
        assert!(!parsed.generate_questions);
    }

    #[test]
    fn questions_are_cleaned_and_bounded() {
        let text = "以下是相关问题：\n1. 第一个问题是什么？\n2、第二个问题是什么？\n- 第三个问题是什么？\nQ4: 第四个问题是什么？\n第一个问题是什么？\n短\n";
        // Multi-byte separators and text must not panic.
        assert_eq!(parse_questions("1、问题是什么？", 3), ["问题是什么？"]);
        assert_eq!(parse_questions("2）问题是什么？", 3), ["问题是什么？"]);
        assert_eq!(parse_questions("Q1：问题是什么？", 3), ["问题是什么？"]);
        assert_eq!(parse_questions("• 问题是什么？", 3), ["问题是什么？"]);
        assert_eq!(parse_questions("1000 是多少", 3), ["1000 是多少"]);
        let questions = parse_questions(text, 3);
        assert_eq!(
            questions,
            [
                "第一个问题是什么？",
                "第二个问题是什么？",
                "第三个问题是什么？"
            ]
        );
        assert!(parse_questions(text, 10).iter().all(|q| q != "短"));
        assert!(parse_questions("", 3).is_empty());
    }

    #[test]
    fn question_prompt_mentions_the_requested_count() {
        let messages = question_messages("chunk text", 3);
        assert!(messages[0].content.contains("生成3个"));
        assert!(messages[1].content.contains("chunk text"));
    }

    #[test]
    fn outcome_detail_reports_totals() {
        let outcome = BuildOutcome {
            documents: vec![
                DocumentResult {
                    doc_id: "a".to_string(),
                    chunks: 2,
                    questions: 3,
                },
                DocumentResult {
                    doc_id: "b".to_string(),
                    chunks: 1,
                    questions: 0,
                },
            ],
            chunk_points: 3,
            question_points: 3,
            chunks_removed: 1,
            errors: Vec::new(),
        };
        let detail = outcome.detail();
        assert_eq!(detail["total_documents"], 3);
        assert_eq!(detail["total_questions"], 3);
        assert_eq!(detail["new_files_processed_count"], 2);
        assert_eq!(detail["chunks_removed"], 1);
    }
}
