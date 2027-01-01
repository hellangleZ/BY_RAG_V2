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

use crate::chunking::{chunk_text_for_source, parse_chunk_sizes};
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
    /// `true` when requested Q2Q yielded zero questions: nothing was committed and
    /// callers must report `No new questions generated from the new documents.`.
    pub no_questions_generated: bool,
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
        .map(|(id, text)| {
            sizes
                .iter()
                .map(|size| chunk_text_for_source(text, *size, id).len())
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

/// Chunk one document across all sizes with contextual section headers.
pub fn chunk_document(doc_id: &str, text: &str, sizes: &[usize]) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    let mut seen_sizes: Vec<usize> = Vec::new();
    for size in sizes {
        if seen_sizes.contains(size) {
            continue;
        }
        seen_sizes.push(*size);
        for (index, chunk) in chunk_text_for_source(text, *size, doc_id).into_iter().enumerate() {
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

/// Generate Q2Q questions BEFORE any corpus write (PR #2 Finding 11 semantics).
///
/// Mirrors Python `question_generator.generate_questions`:
/// - LLM unconfigured -> returns `Ok(Vec::new())` (Python `is_configured()` returns `False` -> `[]`).
/// - LLM transport / API failure -> returns `Err` (Python raises; build aborts with zero commits).
/// - Non-empty parsed questions -> `Ok((question, chunk_id))` pairs.
pub(crate) async fn generate_questions_strict(
    llm: &LlmClient,
    chunks: &[Chunk],
    per_chunk: usize,
    concurrency: usize,
) -> ApiResult<Vec<(String, String)>> {
    generate_questions_with_progress(llm, chunks, per_chunk, concurrency, None).await
}

/// Progress callback `(done_chunks, total_chunks)` invoked as each chunk's Q2Q completes.
pub(crate) type Q2QProgress = std::sync::Arc<
    dyn Fn(usize, usize) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync,
>;

pub(crate) async fn generate_questions_with_progress(
    llm: &LlmClient,
    chunks: &[Chunk],
    per_chunk: usize,
    concurrency: usize,
    on_progress: Option<Q2QProgress>,
) -> ApiResult<Vec<(String, String)>> {
    if per_chunk == 0 || chunks.is_empty() || !llm.is_configured() {
        return Ok(Vec::new());
    }
    let options = CompletionOptions {
            reasoning_effort: None,
        // Never cap output tokens on reasoning models: thinking consumes tokens too.
        max_tokens: 0,
        temperature: 0.5,
        json_object: false,
    };
    let items: Vec<(String, String)> = chunks
        .iter()
        .map(|chunk| (chunk.id.clone(), chunk.text.clone()))
        .collect();
    let total = items.len();
    let done = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let mut stream = std::pin::pin!(
        stream::iter(items.into_iter().map(|(chunk_id, text)| {
            let options = options.clone();
            async move {
                let answer = llm
                    .complete(&question_messages(&text, per_chunk), &options)
                    .await;
                (chunk_id, answer)
            }
        }))
        .buffer_unordered(concurrency.max(1))
    );
    let mut results = Vec::with_capacity(total);
    while let Some(item) = futures_util::StreamExt::next(&mut stream).await {
        results.push(item);
        if let Some(cb) = &on_progress {
            let n = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            cb(n, total).await;
        }
    }

    let mut generated = Vec::new();
    for (chunk_id, answer) in results {
        match answer {
            Ok(completion) => {
                for question in parse_questions(&completion.text, per_chunk) {
                    generated.push((question, chunk_id.clone()));
                }
            }
            Err(error) => {
                // An HTTP-200 response whose body had whitespace-only text is parsed as an
                // empty response by `extract_*_text` ("no final message text" / "no message
                // content"): Python `_parse_questions("")` returns `[]`, which triggers the
                // `No new questions` status. Only genuine transport/HTTP-API errors abort.
                let msg = error.to_string();
                if crate::clients::llm::is_empty_output_error(&error)
                    || msg.contains("no final message text")
                    || msg.contains("no message content")
                {
                    tracing::warn!(chunk = %chunk_id, "question generation returned empty text; treating as 0 questions");
                    continue;
                }
                tracing::warn!(chunk = %chunk_id, error = %error, "question generation failed; aborting build before any commit");
                return Err(match error {
                    ApiError::BadGateway { .. } => error,
                    other => ApiError::upstream("llm", other.to_string()),
                });
            }
        }
    }
    Ok(generated)
}

/// Group `(question, chunk_id)` pairs into unique ordered question strings and per-question chunk ids.
pub(crate) fn group_questions(
    generated: &[(String, String)],
) -> (Vec<String>, HashMap<String, Vec<String>>) {
    let mut by_question: HashMap<String, Vec<String>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (question, chunk_id) in generated {
        let entry = by_question.entry(question.clone()).or_insert_with(|| {
            order.push(question.clone());
            Vec::new()
        });
        if !entry.contains(chunk_id) {
            entry.push(chunk_id.clone());
        }
    }
    (order, by_question)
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

/// Read pre-existing `(question, doc_id, chunk_id)` rows for `doc_ids` from SQLite (read-only).
fn snapshot_questions_for_docs(
    state: &AppState,
    tenant_id: &str,
    doc_ids: &[String],
) -> ApiResult<Vec<(String, String, String)>> {
    let db_path = state.corpus.corpus_path(tenant_id)?;
    if !db_path.exists() || doc_ids.is_empty() {
        return Ok(Vec::new());
    }
    let conn = rusqlite::Connection::open_with_flags(
        &db_path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let mut all = Vec::new();
    for doc_id in doc_ids {
        let mut stmt = conn.prepare(
            "SELECT question, doc_id, chunk_id FROM questions WHERE doc_id = ?1",
        )?;
        let rows = stmt.query_map([doc_id], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })?;
        for r in rows {
            all.push(r?);
        }
    }
    Ok(all)
}

/// Replace-by-`doc_id` ingestion shared by `build()` and JSON `/api/build`.
///
/// Callers MUST rate-limit and hold `tenant_lock(tenant_id)` (both [`build`] and
/// `ingest_pipeline::build_json_documents` do). `run_replace_build` itself never
/// takes `tenant_lock` so it can safely be called while the caller holds it.
///
/// PR #2 atomicity: Q2Q generation and all embeddings run BEFORE deleting old chunks,
/// old questions, or files, so an LLM / embedding failure leaves pre-existing state intact.
pub(crate) async fn run_replace_build(
    state: &AppState,
    tenant_id: &str,
    documents: Vec<(String, String)>,
    sizes: Vec<usize>,
    generate_q: bool,
    use_bm25: bool,
    persist_metadata: bool,
) -> ApiResult<BuildOutcome> {
    if !state.embedding.is_configured() || !state.qdrant.is_configured() {
        return Err(ApiError::unavailable(
            "Ingestion requires the embedding service and the vector store (set EMBEDDING_BASE_URL and QDRANT_URL).",
        ));
    }

    let mut all_chunks: Vec<Chunk> = Vec::new();
    for (doc_id, text) in &documents {
        all_chunks.extend(chunk_document(doc_id, text, &sizes));
    }
    let max_chunks = state.config.build.max_chunks;
    if all_chunks.len() > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "Build would create {} chunks, exceeding the limit of {max_chunks}. \
             Use larger chunk sizes or upload fewer/smaller files.",
            all_chunks.len()
        )));
    }

    // Phase 1: Q2Q question generation BEFORE any SQLite/Qdrant/file mutation.
    let generated: Vec<(String, String)> = if generate_q {
        let generated = generate_questions_strict(
            &state.llm,
            &all_chunks,
            state.config.build.questions_per_chunk,
            state.config.build.question_concurrency,
        )
        .await?;
        if generated.is_empty() {
            return Ok(BuildOutcome {
                no_questions_generated: true,
                ..BuildOutcome::default()
            });
        }
        generated
    } else {
        Vec::new()
    };

    // Phase 2: embed chunks and question strings BEFORE touching existing rows.
    let ver_before = state.corpus_versions.get_async(tenant_id).await;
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

    let (unique_questions, by_question) = group_questions(&generated);
    let question_vectors = if !unique_questions.is_empty() {
        let q_texts: Vec<&str> = unique_questions.iter().map(String::as_str).collect();
        let qv = state.embedding.embed_documents(&q_texts).await?;
        state.metrics.embedding_calls_total.add(1);
        if qv.len() != unique_questions.len() {
            return Err(ApiError::upstream(
                "embedding",
                format!(
                    "expected {} question vectors, received {}",
                    unique_questions.len(),
                    qv.len()
                ),
            ));
        }
        qv
    } else {
        Vec::new()
    };

    if state.corpus_versions.get_async(tenant_id).await != ver_before {
        return Err(ApiError::unprocessable(
            "Corpus was cleared concurrently during build; rebuild aborted.",
        ));
    }

    // Phase 3: snapshot prior SQLite chunks so any local write failure can restore them.
    let corpus = state
        .corpus
        .get(tenant_id, true)?
        .ok_or_else(|| ApiError::internal("open corpus", "registry returned no corpus"))?;
    let mut prior_chunks: Vec<Chunk> = Vec::new();
    let mut all_prev_ids: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for (doc_id, _) in &documents {
        let corpus_for_lookup = corpus.clone();
        let id = doc_id.clone();
        let existing_ids = blocking(move || corpus_for_lookup.chunk_ids_for_document(&id)).await?;
        all_prev_ids.extend(existing_ids.iter().cloned());
        if !existing_ids.is_empty() {
            let corpus_for_rows = corpus.clone();
            let mut rows = blocking(move || corpus_for_rows.chunks_by_ids(&existing_ids)).await?;
            prior_chunks.append(&mut rows);
        }
    }
    let prev_ids: Vec<String> = all_prev_ids.into_iter().collect();
    let prev_id_set: HashSet<&str> = prev_ids.iter().map(String::as_str).collect();
    let new_ids: HashSet<&str> = all_chunks.iter().map(|c| c.id.as_str()).collect();
    let stale_ids: Vec<String> = prev_ids
        .iter()
        .filter(|id| !new_ids.contains(id.as_str()))
        .cloned()
        .collect();
    let new_only_ids: Vec<String> = all_chunks
        .iter()
        .filter(|c| !prev_id_set.contains(c.id.as_str()))
        .map(|c| c.id.clone())
        .collect();

    let doc_ids_list: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    let prior_questions = snapshot_questions_for_docs(state, tenant_id, &doc_ids_list).unwrap_or_default();
    let prior_files = snapshot_stored_files(state, tenant_id, &doc_ids_list);

    let mut outcome = BuildOutcome {
        documents: documents
            .iter()
            .map(|(doc_id, _)| {
                let chunks = all_chunks
                    .iter()
                    .filter(|c| &c.source == doc_id)
                    .count();
                DocumentResult {
                    doc_id: doc_id.clone(),
                    chunks,
                    questions: 0,
                }
            })
            .collect(),
        chunk_points: 0,
        question_points: 0,
        chunks_removed: stale_ids.len(),
        errors: Vec::new(),
        no_questions_generated: false,
    };

    // Phase 4: upsert vectors first, then SQLite rows, then remove stale points/rows.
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
    if let Err(err) = state.qdrant.upsert_documents(tenant_id, &points).await {
        let _ = state.qdrant.delete_chunks(tenant_id, &new_only_ids).await;
        return Err(err);
    }
    outcome.chunk_points = points.len();
    state
        .metrics
        .chunks_indexed_total
        .add(outcome.chunk_points as u64);
    state
        .metrics
        .documents_indexed_total
        .add(documents.len() as u64);

    // Delete old question vectors for prior chunk ids (best-effort like Python/Qdrant semantics).
    for batch in prev_ids.chunks(512) {
        if let Err(error) = state
            .qdrant
            .delete_questions_for_chunks(tenant_id, batch)
            .await
        {
            tracing::warn!(error = %error, "could not delete old question points for replaced documents");
        }
    }

    if !unique_questions.is_empty() {
        let q_points: Vec<QuestionPoint> = unique_questions
            .iter()
            .zip(question_vectors)
            .map(|(question, vector)| QuestionPoint {
                question: question.clone(),
                doc_ids: by_question.get(question).cloned().unwrap_or_default(),
                vector,
            })
            .collect();
        if let Err(err) = state.qdrant.upsert_questions(tenant_id, &q_points).await {
            let snapshot = PriorReplaceState {
                chunks: prior_chunks.clone(),
                questions: prior_questions.clone(),
                files: prior_files.clone(),
                new_only_ids: new_only_ids.clone(),
            };
            rollback_failed_replace(state, &corpus, tenant_id, &documents, &snapshot).await;
            return Err(err);
        }
        outcome.question_points = q_points.len();
    }

    // Local SQLite commit (each helper uses its own transaction).
    let corpus_for_commit = corpus.clone();
    let chunks_for_commit = all_chunks.clone();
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
    let stale_for_commit = stale_ids.clone();
    let doc_ids_for_commit: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    let commit_res = blocking(move || {
        for doc_id in &doc_ids_for_commit {
            corpus_for_commit.delete_questions_for_document(doc_id)?;
        }
        corpus_for_commit.upsert_chunks(&chunks_for_commit)?;
        corpus_for_commit.insert_questions(&rows)?;
        if !stale_for_commit.is_empty() {
            corpus_for_commit.delete_chunks(&stale_for_commit)?;
        }
        Ok(())
    })
    .await;

    if let Err(err) = commit_res {
        let snapshot = PriorReplaceState {
            chunks: prior_chunks.clone(),
            questions: prior_questions.clone(),
            files: prior_files.clone(),
            new_only_ids: new_only_ids.clone(),
        };
        rollback_failed_replace(state, &corpus, tenant_id, &documents, &snapshot).await;
        return Err(err);
    }

    // Remove stale Qdrant chunk points after new chunks are durable.
    for batch in stale_ids.chunks(512) {
        if let Err(error) = state.qdrant.delete_chunks(tenant_id, batch).await {
            tracing::warn!(error = %error, "could not delete stale chunk points");
        }
    }

    attribute_questions_to_documents(&mut outcome, &all_chunks, &generated);

    if state.corpus_versions.get_async(tenant_id).await != ver_before {
        cleanup_after_concurrent_clear(
            state,
            &corpus,
            tenant_id,
            &documents,
            &all_chunks,
            &prior_questions,
        )
        .await;
        return Err(ApiError::unprocessable(
            "Corpus was cleared concurrently during build; rebuild aborted.",
        ));
    }
    if persist_metadata {
        if let Err(err) = persist_json_build_metadata(state, tenant_id, &documents, use_bm25) {
            let snapshot = PriorReplaceState {
                chunks: prior_chunks.clone(),
                questions: prior_questions.clone(),
                files: prior_files.clone(),
                new_only_ids: new_only_ids.clone(),
            };
            rollback_failed_replace(state, &corpus, tenant_id, &documents, &snapshot).await;
            return Err(err);
        }
    }

    state.cache.invalidate_tenant(tenant_id);
    state.corpus_versions.bump_async(tenant_id).await;
    Ok(outcome)
}

struct PriorReplaceState {
    chunks: Vec<Chunk>,
    questions: Vec<(String, String, String)>,
    files: Vec<(String, Option<Vec<u8>>)>,
    new_only_ids: Vec<String>,
}

fn snapshot_stored_files(
    state: &AppState,
    tenant_id: &str,
    doc_ids: &[String],
) -> Vec<(String, Option<Vec<u8>>)> {
    let Ok(dir) = state.tenant_data.documents_dir(tenant_id) else {
        return Vec::new();
    };
    doc_ids
        .iter()
        .map(|id| (id.clone(), std::fs::read(dir.join(id)).ok()))
        .collect()
}

/// Undo local and remote writes made by a failed replace build and restore pre-existing SQLite
/// chunks, pre-existing SQLite question rows, and pre-existing stored file contents.
async fn rollback_failed_replace(
    state: &AppState,
    corpus: &std::sync::Arc<crate::corpus::TenantCorpus>,
    tenant_id: &str,
    documents: &[(String, String)],
    prior: &PriorReplaceState,
) {
    let corpus_handle = corpus.clone();
    let restore = prior.chunks.clone();
    let restore_q = prior.questions.clone();
    let restore_files = prior.files.clone();
    let new_only_ids = &prior.new_only_ids;
    let doc_ids: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    // Also delete any new-only chunk ids from SQLite so partial upserts are removed.
    let extra_ids = prior.new_only_ids.clone();
    let _ = blocking(move || -> ApiResult<()> {
        if !extra_ids.is_empty() {
            corpus_handle.delete_chunks(&extra_ids)?;
        }
        for doc_id in &doc_ids {
            corpus_handle.delete_questions_for_document(doc_id)?;
        }
        if !restore.is_empty() {
            corpus_handle.upsert_chunks(&restore)?;
        }
        if !restore_q.is_empty() {
            corpus_handle.insert_questions(&restore_q)?;
        }
        Ok(())
    })
    .await;
    for batch in new_only_ids.chunks(512) {
        let _ = state.qdrant.delete_questions_for_chunks(tenant_id, batch).await;
        let _ = state.qdrant.delete_chunks(tenant_id, batch).await;
    }
    // Restore prior stored files (or remove newly created files for docs that had none).
    let tdata = state.tenant_data.clone();
    let tid = tenant_id.to_string();
    let _ = blocking(move || {
        if let Ok(dir) = tdata.documents_dir(&tid) {
            for (doc_id, prev) in &restore_files {
                let path = dir.join(doc_id);
                match prev {
                    Some(bytes) => {
                        let _ = write_stored_file(&path, bytes);
                    }
                    None => {
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
        Ok(())
    })
    .await;
    state.cache.invalidate_tenant(tenant_id);
}

/// Remove chunks/questions upserted by a build that raced with a cross-process corpus clear,
/// without resurrecting pre-clear `prior_chunks`.
async fn cleanup_after_concurrent_clear(
    state: &AppState,
    corpus: &std::sync::Arc<crate::corpus::TenantCorpus>,
    tenant_id: &str,
    documents: &[(String, String)],
    all_chunks: &[Chunk],
    prior_questions: &[(String, String, String)],
) {
    let chunk_ids: Vec<String> = all_chunks.iter().map(|c| c.id.clone()).collect();
    for batch in chunk_ids.chunks(512) {
        let _ = state.qdrant.delete_questions_for_chunks(tenant_id, batch).await;
        let _ = state.qdrant.delete_chunks(tenant_id, batch).await;
    }
    let corpus_handle = corpus.clone();
    let ids = chunk_ids;
    let doc_ids: Vec<String> = documents.iter().map(|(id, _)| id.clone()).collect();
    let _ = blocking(move || -> ApiResult<()> {
        corpus_handle.delete_chunks(&ids)?;
        for doc_id in &doc_ids {
            corpus_handle.delete_questions_for_document(doc_id)?;
        }
        Ok(())
    })
    .await;
    let _ = prior_questions;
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
            no_questions_generated: false,
        };
        let detail = outcome.detail();
        assert_eq!(detail["total_documents"], 3);
        assert_eq!(detail["total_questions"], 3);
        assert_eq!(detail["new_files_processed_count"], 2);
        assert_eq!(detail["chunks_removed"], 1);
    }
}
