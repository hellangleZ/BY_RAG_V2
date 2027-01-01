//! Incremental corpus ingestion (JSON + multipart on `/api/build`) and shared ingestion for jobs/url fetch.
//! Owned exclusively by Worker B2. Public signatures below are frozen by the scaffold.
//!
//! Semantics:
//! - Multipart uploads, `/api/build-url` and `/api/jobs/build` follow Python's
//!   `build_or_update_database` append-hash behavior: exact content hashes already
//!   in `processed_hashes.txt` are skipped; same filename with a different hash is
//!   stored as `<stem>_<hash8><ext>` and appended without touching prior chunks.
//! - JSON `{documents:[{name, text}]}` on `/api/build` is the Rust-native replace-by-name
//!   API: re-posting a `doc_id` with changed text replaces its chunks (removing stale
//!   ones), while identical content hash for an already-indexed `doc_id` is skipped
//!   (`No new documents to process.`).
//! - `generate_questions` defaults to `true` for multipart (Python runs Q2Q by default)
//!   and `false` for JSON unless explicitly passed (existing Rust contract).

#![allow(missing_docs)]

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use axum::extract::{DefaultBodyLimit, FromRequest, Multipart};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::build::{DocumentInput, DocumentResult};
use crate::chunking::{parse_chunk_sizes, MAX_CHUNK_SIZE, MAX_CHUNK_SIZES, MIN_CHUNK_SIZE};
use crate::clients::qdrant::{DocumentPoint, QuestionPoint};
use crate::corpus::{Chunk, TenantCorpus};
use crate::error::{ApiError, ApiResult};
use crate::ingest_files::{
    basename_of, check_extension_and_encoding, check_file_size, chunk_logical_documents,
    extract_logical_documents, lowercase_extension, sha256_hex, validate_text_documents,
    LogicalDocument,
};
use crate::metrics::Counter;
use crate::rate_limit::LimitClass;
use crate::state::AppState;
use crate::util::blocking;

const MAX_JSON_BUILD_BYTES: usize = 64 * 1024 * 1024;
const FILE_FIELD_NAMES: [&str; 3] = ["files", "file", "documents"];
const PYTHON_BUILD_STATUS: &str = "Vector database built/updated successfully.";
/// Python `api.py` `_PLAIN_TEXT_EXTENSIONS` — extensions whose byte size bounds extracted text size.
const PLAIN_TEXT_EXTENSIONS: [&str; 3] = [".csv", ".txt", ".md"];
/// Maximum raw `chunk_sizes` string length (`UrlBuildRequest` `max_length=64` spirit).
const MAX_CHUNK_SIZES_RAW_CHARS: usize = 64;

/// Whether `filename` has a plain-text extension (`.csv`, `.txt`, `.md`, case-insensitive).
pub fn is_plain_text_filename(filename: &str) -> bool {
    PLAIN_TEXT_EXTENSIONS.contains(&lowercase_extension(filename).as_str())
}

/// Port of PR #2 `api.py enforce_chunk_estimate(text_bytes, chunk_sizes)`.
///
/// `estimated_chunks = text_bytes / (4 * min(chunk_sizes))` (integer division);
/// when `estimated_chunks > max_chunks` returns HTTP 422 whose detail contains
/// `"exceeding the limit"`. Callers must pass ONLY plain-text byte counts (never
/// compressed `.pdf`/`.docx` bytes).
pub fn enforce_chunk_estimate(
    text_bytes: usize,
    chunk_sizes: &[usize],
    max_chunks: usize,
) -> ApiResult<()> {
    let min_size = chunk_sizes
        .iter()
        .copied()
        .min()
        .unwrap_or(MIN_CHUNK_SIZE)
        .max(1);
    let estimated_chunks = text_bytes / (4 * min_size);
    if estimated_chunks > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "Upload would create at least ~{estimated_chunks} chunks, exceeding the limit of \
             {max_chunks}. Use larger chunk sizes or upload fewer/smaller files."
        )));
    }
    Ok(())
}

/// Additional PR #2 bounds on the raw `chunk_sizes` string before `parse_chunk_sizes`:
/// at most 64 characters (matches `UrlBuildRequest` `Field(max_length=64)`; any 3 valid
/// sizes take at most 17 characters so only excessive whitespace padding can exceed 64).
pub(crate) fn enforce_parsed_chunk_sizes(raw: &str) -> ApiResult<()> {
    if raw.chars().count() > MAX_CHUNK_SIZES_RAW_CHARS {
        return Err(ApiError::unprocessable(format!(
            "chunk_sizes must be at most {MAX_CHUNK_SIZES_RAW_CHARS} characters."
        )));
    }
    Ok(())
}

fn parse_raw_chunk_sizes(raw: &str) -> ApiResult<Vec<usize>> {
    enforce_parsed_chunk_sizes(raw)?;
    parse_chunk_sizes(raw)
}

/// One uploaded source file (original filename + raw bytes).
#[derive(Debug, Clone)]
pub struct IngestFile {
    pub name: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct JsonBuildBody {
    documents: Vec<DocumentInput>,
    #[serde(default = "default_json_chunk_sizes")]
    chunk_sizes: String,
    #[serde(default)]
    generate_questions: bool,
    #[serde(default)]
    use_bm25: Option<bool>,
}

fn default_json_chunk_sizes() -> String {
    "1000".to_string()
}

pub(crate) struct MultipartForm {
    pub files: Vec<IngestFile>,
    pub chunk_sizes_raw: Option<String>,
    pub use_bm25: Option<bool>,
    pub generate_questions: Option<bool>,
    pub also_build_graph: Option<bool>,
}

fn parse_bool_text(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn media_type(raw: &str) -> String {
    raw.split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
}

fn content_type_of(headers: &header::HeaderMap) -> String {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string()
}

fn is_multipart_error_limit(err: &axum::extract::multipart::MultipartError) -> bool {
    let mut source: Option<&dyn std::error::Error> = Some(err);
    while let Some(current) = source {
        let text = current.to_string();
        if text.contains("length limit exceeded") || text.contains("LengthLimitError") {
            return true;
        }
        source = current.source();
    }
    false
}

/// Effective per-file byte limit: honors `MAX_UPLOAD_BYTES` (`build.max_upload_bytes`),
/// which defaults to `MAX_FILE_SIZE_MB * 1024 * 1024` (L-5).
pub(crate) fn effective_max_file_bytes(state: &AppState) -> usize {
    state.config.build.max_upload_bytes.max(1)
}

fn map_multipart_error(err: &axum::extract::multipart::MultipartError, context: &str) -> ApiError {
    if is_multipart_error_limit(err) {
        ApiError::payload_too_large(format!("Multipart body exceeds size limit ({context})"))
    } else {
        ApiError::bad_request(format!("Failed to read multipart form: {err}"))
    }
}

async fn read_bounded_field_bytes(
    mut field: axum::extract::multipart::Field<'_>,
    limit: usize,
    too_large: ApiError,
    context: &str,
) -> ApiResult<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let chunk = field
            .chunk()
            .await
            .map_err(|e| map_multipart_error(&e, context))?;
        let Some(bytes) = chunk else {
            break;
        };
        if out.len().saturating_add(bytes.len()) > limit {
            return Err(too_large);
        }
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

/// Parse a multipart body (shared by `/api/build` and `/api/jobs/build`).
///
/// Each file field is streamed via `field.chunk()` with its own `max_file_bytes`
/// budget so an oversized file is rejected as soon as it crosses the limit instead of
/// being buffered in full. Total multipart body is bounded by
/// `min(max(max_file_bytes * 16, 64 MiB), 512 MiB)` (never multi-GB).
pub(crate) async fn parse_multipart_upload(
    state: &Arc<AppState>,
    mut req: axum::extract::Request,
) -> ApiResult<MultipartForm> {
    let max_file_bytes = effective_max_file_bytes(state);
    let max_mb = max_file_bytes.div_ceil(1024 * 1024).max(1);
    let body_cap = max_file_bytes
        .saturating_mul(16)
        .clamp(64 * 1024 * 1024, 512 * 1024 * 1024);
    DefaultBodyLimit::max(body_cap).apply(&mut req);
    let mut multipart = Multipart::from_request(req, state.as_ref())
        .await
        .map_err(|err| {
            if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
                ApiError::payload_too_large(format!("File exceeds {max_mb}MB limit"))
            } else {
                ApiError::bad_request(format!("Invalid multipart form: {err}"))
            }
        })?;

    let mut files: Vec<IngestFile> = Vec::new();
    let mut seen_names = HashSet::new();
    let mut chunk_sizes_raw = None;
    let mut use_bm25 = None;
    let mut generate_questions = None;
    let mut also_build_graph = None;
    const MAX_FORM_FIELD_BYTES: usize = 64 * 1024;

    loop {
        let next = multipart
            .next_field()
            .await
            .map_err(|err| map_multipart_error(&err, "form"))?;
        let Some(field) = next else {
            break;
        };
        let field_name = field.name().unwrap_or_default().to_string();
        let filename = field.file_name().map(str::to_string);
        let is_file_field = FILE_FIELD_NAMES.contains(&field_name.as_str());
        if is_file_field {
            let Some(raw_name) = filename else {
                return Err(ApiError::unprocessable("File part is missing a filename."));
            };
            let safe_name = basename_of(&raw_name);
            if safe_name.is_empty() {
                return Err(ApiError::unprocessable("Empty filename."));
            }
            if !seen_names.insert(safe_name.clone()) {
                return Err(ApiError::unprocessable(format!(
                    "Duplicate filename in upload: {safe_name}"
                )));
            }
            let too_large =
                ApiError::payload_too_large(format!("File {safe_name} exceeds {max_mb}MB limit"));
            let bytes =
                read_bounded_field_bytes(field, max_file_bytes, too_large.clone(), &safe_name)
                    .await
                    .map_err(|err| match err {
                        ApiError::PayloadTooLarge(_) => too_large,
                        other => other,
                    })?;
            check_file_size(&safe_name, bytes.len(), max_file_bytes, max_mb)
                .map_err(ApiError::payload_too_large)?;
            check_extension_and_encoding(&safe_name, &bytes)?;
            files.push(IngestFile {
                name: safe_name,
                bytes,
            });
        } else {
            let field_limit = MAX_FORM_FIELD_BYTES.min(max_file_bytes.max(4096));
            let raw = read_bounded_field_bytes(
                field,
                field_limit,
                ApiError::payload_too_large(format!("Form field {field_name} exceeds size limit")),
                "form field",
            )
            .await?;
            let text = String::from_utf8_lossy(&raw).into_owned();
            match field_name.as_str() {
                "chunk_sizes" => chunk_sizes_raw = Some(text),
                "use_bm25" => use_bm25 = parse_bool_text(&text),
                "generate_questions" => generate_questions = parse_bool_text(&text),
                "also_build_graph" => also_build_graph = parse_bool_text(&text),
                _ => {}
            }
        }
    }

    Ok(MultipartForm {
        files,
        chunk_sizes_raw,
        use_bm25,
        generate_questions,
        also_build_graph,
    })
}

pub(crate) fn check_build_rate_limit(state: &AppState, tenant_id: &str) -> ApiResult<()> {
    if state.config.compat.disable_rate_limit || state.rate_limiter.is_disabled() {
        return Ok(());
    }
    state.rate_limiter.check(LimitClass::Build, tenant_id)
}

pub(crate) fn check_ingest_services(state: &AppState) -> ApiResult<()> {
    if !state.embedding.is_configured() || !state.qdrant.is_configured() {
        return Err(ApiError::unavailable(
            "Ingestion requires the embedding service and the vector store (set EMBEDDING_BASE_URL and QDRANT_URL).",
        ));
    }
    Ok(())
}

/// Exact chunk budget check applied AFTER chunking and BEFORE embedding / question generation
/// (port of PR #2 `core_logic.build_or_update_database` `len(newly_loaded_documents) > MAX_CHUNKS_PER_BUILD`).
fn check_exact_chunk_budget(total_chunks: usize, max_chunks: usize) -> ApiResult<usize> {
    if total_chunks > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "Build would create {total_chunks} chunks, exceeding the limit of {max_chunks}. \
             Use larger chunk sizes or upload fewer/smaller files."
        )));
    }
    Ok(total_chunks)
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> ApiResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| ApiError::internal("create directory", err))?;
    }
    let mut tmp_name = path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".{}.tmp", uuid::Uuid::new_v4().simple()));
    let tmp = path.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes).map_err(|err| ApiError::internal("write file", err))?;
    std::fs::rename(&tmp, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        ApiError::internal("rename file", err)
    })
}

fn current_chunk_total(state: &AppState, tenant_id: &str) -> usize {
    state
        .corpus
        .get(tenant_id, false)
        .ok()
        .flatten()
        .and_then(|corpus| corpus.chunk_count().ok())
        .unwrap_or(0)
}

fn current_question_total(state: &AppState, tenant_id: &str) -> usize {
    state
        .corpus
        .get(tenant_id, false)
        .ok()
        .flatten()
        .and_then(|corpus| corpus.question_count().ok())
        .unwrap_or(0)
}

struct NewChunksIndexResult {
    chunk_points: usize,
    question_points: usize,
    per_source_chunks: HashMap<String, usize>,
    per_source_questions: HashMap<String, usize>,
    errors: Vec<String>,
}

/// Embed + upsert new chunks and optional Q2Q questions (append path: never deletes prior points).
async fn index_new_chunks(
    state: &AppState,
    tenant_id: &str,
    corpus: &Arc<TenantCorpus>,
    all_chunks: &[Chunk],
    generate_questions: bool,
    ver_before: u64,
) -> ApiResult<NewChunksIndexResult> {
    let mut result = NewChunksIndexResult {
        chunk_points: 0,
        question_points: 0,
        per_source_chunks: HashMap::new(),
        per_source_questions: HashMap::new(),
        errors: Vec::new(),
    };
    for chunk in all_chunks {
        *result
            .per_source_chunks
            .entry(chunk.source.clone())
            .or_insert(0) += 1;
    }
    if all_chunks.is_empty() {
        return Ok(result);
    }

    // Embed before mutating Qdrant so an embedding outage never writes partial points.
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
        // Cross-process clear (or unserialized clear) bumped corpus_versions while we
        // awaited embedding — abort before any SQLite or Qdrant upsert.
        return Err(ApiError::unavailable(
            "Corpus was cleared concurrently during build; nothing was indexed. Retry the upload.",
        ));
    }

    let to_write = all_chunks.to_vec();
    let corpus_handle = corpus.clone();
    blocking(move || corpus_handle.upsert_chunks(&to_write)).await?;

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
    result.chunk_points = state.qdrant.upsert_documents(tenant_id, &points).await?;
    state
        .metrics
        .chunks_indexed_total
        .add(result.chunk_points as u64);
    state
        .metrics
        .documents_indexed_total
        .add(result.per_source_chunks.len() as u64);

    if !generate_questions {
        return Ok(result);
    }

    let generated = crate::build::generate_questions(
        &state.llm,
        all_chunks,
        state.config.build.questions_per_chunk,
        state.config.build.question_concurrency,
        &mut result.errors,
    )
    .await;
    if generated.is_empty() {
        return Ok(result);
    }

    let chunk_owner: HashMap<&str, &str> = all_chunks
        .iter()
        .map(|chunk| (chunk.id.as_str(), chunk.source.as_str()))
        .collect();
    for (_, chunk_id) in &generated {
        if let Some(source) = chunk_owner.get(chunk_id.as_str()) {
            *result
                .per_source_questions
                .entry((*source).to_string())
                .or_insert(0) += 1;
        }
    }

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
    let q_texts: Vec<&str> = order.iter().map(String::as_str).collect();
    let q_vectors = state.embedding.embed_documents(&q_texts).await?;
    state.metrics.embedding_calls_total.add(1);
    if state.corpus_versions.get_async(tenant_id).await != ver_before {
        let question_chunk_ids: Vec<String> = all_chunks.iter().map(|c| c.id.clone()).collect();
        if let Err(err) = state
            .qdrant
            .delete_questions_for_chunks(tenant_id, &question_chunk_ids)
            .await
        {
            tracing::warn!(error = %err, "best-effort cleanup of question vectors after concurrent clear failed");
        }
        let c_handle = corpus.clone();
        let _ = blocking(move || c_handle.delete_chunks(&question_chunk_ids)).await;
        return Err(ApiError::unavailable(
            "Corpus was cleared concurrently during question indexing; question upsert aborted.",
        ));
    }
    if q_vectors.len() != order.len() {
        result.errors.push(format!(
            "question embeddings: expected {}, received {}",
            order.len(),
            q_vectors.len()
        ));
    } else {
        let q_points: Vec<QuestionPoint> = order
            .iter()
            .zip(q_vectors)
            .map(|(question, vector)| QuestionPoint {
                question: question.clone(),
                doc_ids: by_question.get(question).cloned().unwrap_or_default(),
                vector,
            })
            .collect();
        result.question_points = state.qdrant.upsert_questions(tenant_id, &q_points).await?;
    }

    let rows: Vec<(String, String, String)> = generated
        .into_iter()
        .map(|(question, chunk_id)| {
            let doc_id = chunk_id
                .split("_size_")
                .next()
                .unwrap_or(&chunk_id)
                .to_string();
            (question, doc_id, chunk_id)
        })
        .collect();
    let corpus_handle = corpus.clone();
    blocking(move || corpus_handle.insert_questions(&rows)).await?;
    Ok(result)
}

/// Remove stored files and SQLite chunks written by a failed append batch so a concurrent
/// clear (or embedding failure) never leaves partial unrecorded state behind.
async fn cleanup_failed_append(
    state: &AppState,
    tenant_id: &str,
    corpus: &Arc<TenantCorpus>,
    all_chunks: &[Chunk],
    to_process: &[(String, String, Vec<u8>)],
) {
    let ids: Vec<String> = all_chunks.iter().map(|c| c.id.clone()).collect();
    // Best-effort cleanup of any question/chunk points that may have been upserted before failure.
    for batch in ids.chunks(512) {
        let _ = state.qdrant.delete_questions_for_chunks(tenant_id, batch).await;
        let _ = state.qdrant.delete_chunks(tenant_id, batch).await;
    }
    let corpus_handle = corpus.clone();
    let mut doc_ids: Vec<String> = all_chunks
        .iter()
        .map(|c| c.id.split("_size_").next().unwrap_or(&c.id).to_string())
        .collect();
    doc_ids.sort();
    doc_ids.dedup();
    let _ = blocking(move || {
        corpus_handle.delete_chunks(&ids)?;
        for doc_id in doc_ids {
            corpus_handle.delete_questions_for_document(&doc_id)?;
        }
        Ok(())
    })
    .await;
    if !to_process.is_empty() {
        if let Ok(docs_dir) = state.tenant_data.documents_dir(tenant_id) {
            for (stored_name, _, _) in to_process {
                let path = docs_dir.join(stored_name);
                let _ = tokio::fs::remove_file(path).await;
            }
        }
    }
}

/// Write uploaded file bytes into a private temp staging directory (outside `documents/`).
async fn write_staged_copies(
    staging_dir: &Path,
    to_process: &[(String, String, Vec<u8>)],
) -> ApiResult<()> {
    let staging_dir = staging_dir.to_path_buf();
    let entries: Vec<(String, Vec<u8>)> = to_process
        .iter()
        .map(|(name, _, bytes)| (name.clone(), bytes.clone()))
        .collect();
    blocking(move || {
        std::fs::create_dir_all(&staging_dir)
            .map_err(|err| ApiError::internal("create ingest staging directory", err))?;
        for (name, bytes) in entries {
            write_bytes_atomic(&staging_dir.join(&name), &bytes)?;
        }
        Ok(())
    })
    .await
}

/// Atomically move staged copies into `documents/`. On error, removes any copies already moved.
async fn commit_staged_copies(
    staging_dir: &Path,
    docs_dir: &Path,
    to_process: &[(String, String, Vec<u8>)],
) -> ApiResult<()> {
    let staging_dir = staging_dir.to_path_buf();
    let docs_dir = docs_dir.to_path_buf();
    let names: Vec<String> = to_process.iter().map(|(n, _, _)| n.clone()).collect();
    blocking(move || {
        std::fs::create_dir_all(&docs_dir)
            .map_err(|err| ApiError::internal("create tenant documents directory", err))?;
        let mut moved: Vec<std::path::PathBuf> = Vec::new();
        for name in names {
            let dest = docs_dir.join(&name);
            if let Err(err) = std::fs::rename(staging_dir.join(&name), &dest) {
                for path in &moved {
                    let _ = std::fs::remove_file(path);
                }
                return Err(ApiError::internal("commit staged document", err));
            }
            moved.push(dest);
        }
        Ok(())
    })
    .await
}

/// Shared incremental ingestion entry used by HTTP handlers, URL ingest and async jobs.
///
/// Implements Python's `build_or_update_database` append-hash semantics.
pub async fn ingest_files(
    state: &Arc<AppState>,
    tenant_id: &str,
    files: Vec<IngestFile>,
    chunk_sizes: Vec<usize>,
    use_bm25: bool,
    generate_questions: bool,
) -> ApiResult<Value> {
    if files.is_empty() {
        return Err(ApiError::unprocessable("At least one file is required."));
    }
    if chunk_sizes.is_empty() {
        return Err(ApiError::unprocessable("No valid chunk_sizes provided."));
    }
    if chunk_sizes.len() > MAX_CHUNK_SIZES {
        return Err(ApiError::unprocessable(format!(
            "At most {MAX_CHUNK_SIZES} chunk sizes are allowed (got {}).",
            chunk_sizes.len()
        )));
    }
    for size in &chunk_sizes {
        if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(size) {
            return Err(ApiError::unprocessable(format!(
                "chunk size {size} is out of range [{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}]."
            )));
        }
    }

    // Validate filenames/extensions and estimate chunk fan-out on PLAIN-TEXT bytes only
    // BEFORE any network call (embedding/LLM/Qdrant), file write, or tenant dir creation.
    let mut plain_text_bytes = 0usize;
    for file in &files {
        let safe_name = basename_of(&file.name);
        if safe_name.is_empty() {
            return Err(ApiError::unprocessable("Empty filename."));
        }
        check_extension_and_encoding(&safe_name, &file.bytes)?;
        if is_plain_text_filename(&safe_name) {
            plain_text_bytes = plain_text_bytes.saturating_add(file.bytes.len());
        }
    }
    enforce_chunk_estimate(plain_text_bytes, &chunk_sizes, state.config.build.max_chunks)?;

    check_ingest_services(state)?;

    let lock = state.tenant_data.tenant_lock(tenant_id)?;
    let _guard = lock.lock().await;

    // Version captured under the lock: if another process clears the corpus while we
    // await embeddings, `get_async` before Qdrant upsert will differ and abort.
    let ver_before = state.corpus_versions.get_async(tenant_id).await;

    let docs_dir = state.tenant_data.documents_dir(tenant_id)?;
    let processed_hashes = state.tenant_data.processed_hashes(tenant_id)?;
    let mut batch_hashes: HashSet<String> = HashSet::new();
    let mut reserved_names: HashSet<String> = HashSet::new();
    let mut skipped_files: Vec<String> = Vec::new();

    // Phase 1: hash BEFORE writing so duplicate uploads never overwrite stored files.
    // Files are NOT written into `documents/` yet — only staged into memory / a temp dir
    // until embedding and upsert succeed (PR #2 no-orphan rollback guarantee).
    let mut to_process: Vec<(String, String, Vec<u8>)> = Vec::new();
    for file in &files {
        let safe_name = basename_of(&file.name);
        let hash = sha256_hex(&file.bytes);
        if processed_hashes.contains(&hash) || batch_hashes.contains(&hash) {
            skipped_files.push(safe_name);
            continue;
        }
        batch_hashes.insert(hash.clone());
        let mut stored_name = safe_name.clone();
        if docs_dir.join(&safe_name).exists() || reserved_names.contains(&safe_name) {
            stored_name = crate::ingest_files::disambiguated_filename(&safe_name, &hash);
        }
        reserved_names.insert(stored_name.clone());
        to_process.push((stored_name, hash, file.bytes.clone()));
    }

    if to_process.is_empty() {
        let total_documents = current_chunk_total(state, tenant_id);
        let total_questions = current_question_total(state, tenant_id);
        return Ok(json!({
            "status": "No new documents to process.",
            "new_files_processed_count": 0,
            "total_documents": total_documents,
            "total_questions": total_questions,
            "faiss_documents_count": total_documents,
            "faiss_questions_count": total_questions,
            "incremental": total_documents > 0,
            "bm25_enabled": use_bm25,
            "chunk_points_upserted": 0,
            "question_points_upserted": 0,
            "chunks_removed": 0,
            "documents": [],
            "errors": [],
            "skipped_files": skipped_files,
        }));
    }

    // Phase 2: extract + chunk in memory (before any document copy, embedding, or corpus write).
    let mut logical_docs: Vec<LogicalDocument> = Vec::new();
    let mut new_files_info: Vec<(String, String)> = Vec::new();
    let mut source_names: Vec<String> = Vec::new();
    for (stored_name, hash, bytes) in &to_process {
        let mut extracted = extract_logical_documents(stored_name, bytes)?;
        for doc in &mut extracted {
            doc.source = stored_name.clone();
        }
        new_files_info.push((stored_name.clone(), hash.clone()));
        source_names.push(stored_name.clone());
        logical_docs.extend(extracted);
    }

    let all_chunks = chunk_logical_documents(&logical_docs, &chunk_sizes);
    // Exact budget enforced after chunking and before question generation / embedding.
    check_exact_chunk_budget(all_chunks.len(), state.config.build.max_chunks)?;

    if all_chunks.is_empty() {
        // Like Python's early return inside `try` with `build_succeeded = False`, no file
        // copies, hash manifests, or SQLite rows are left behind.
        let total_documents = current_chunk_total(state, tenant_id);
        let total_questions = current_question_total(state, tenant_id);
        return Ok(json!({
            "status": "No new documents were successfully loaded or extracted.",
            "new_files_processed_count": 0,
            "total_documents": total_documents,
            "total_questions": total_questions,
            "faiss_documents_count": total_documents,
            "faiss_questions_count": total_questions,
            "incremental": total_documents > 0,
            "bm25_enabled": use_bm25,
            "chunk_points_upserted": 0,
            "question_points_upserted": 0,
            "chunks_removed": 0,
            "documents": [],
            "errors": [],
            "skipped_files": skipped_files,
        }));
    }

    // Stage file copies in a temp directory inside the tenant dir; move into `documents/`
    // and update hash manifests ONLY after embedding/upsert succeed.
    let tenant_dir = state.tenant_data.tenant_dir(tenant_id)?;
    let staging_dir = tenant_dir.join(format!(
        ".ingest_staging_{}",
        uuid::Uuid::new_v4().simple()
    ));
    if let Err(err) = write_staged_copies(&staging_dir, &to_process).await {
        let _ = tokio::fs::remove_dir_all(&staging_dir).await;
        return Err(err);
    }

    let had_existing = current_chunk_total(state, tenant_id) > 0;
    let corpus = state
        .corpus
        .get(tenant_id, true)?
        .ok_or_else(|| ApiError::internal("open corpus", "registry returned no corpus"))?;
    let result = match index_new_chunks(
        state,
        tenant_id,
        &corpus,
        &all_chunks,
        generate_questions,
        ver_before,
    )
    .await
    {
        Ok(res) => res,
        Err(err) => {
            cleanup_failed_append(state, tenant_id, &corpus, &all_chunks, &to_process).await;
            let _ = tokio::fs::remove_dir_all(&staging_dir).await;
            return Err(err);
        }
    };

    if let Err(err) = commit_staged_copies(&staging_dir, &docs_dir, &to_process).await {
        cleanup_failed_append(state, tenant_id, &corpus, &all_chunks, &to_process).await;
        let _ = tokio::fs::remove_dir_all(&staging_dir).await;
        return Err(err);
    }
    let _ = tokio::fs::remove_dir_all(&staging_dir).await;

    // Only record hashes once embedding/upsert and file commits succeeded (failed builds stay retryable).
    if let Err(err) = state
        .tenant_data
        .record_processed(tenant_id, &new_files_info)
    {
        cleanup_failed_append(state, tenant_id, &corpus, &all_chunks, &to_process).await;
        return Err(err);
    }
    state.tenant_data.set_bm25_enabled(tenant_id, use_bm25)?;

    state.cache.invalidate_tenant(tenant_id);
    state.corpus_versions.bump_async(tenant_id).await;

    let total_documents = current_chunk_total(state, tenant_id);
    let total_questions = current_question_total(state, tenant_id);
    let documents: Vec<DocumentResult> = source_names
        .iter()
        .map(|name| DocumentResult {
            doc_id: name.clone(),
            chunks: result.per_source_chunks.get(name).copied().unwrap_or(0),
            questions: result.per_source_questions.get(name).copied().unwrap_or(0),
        })
        .collect();
    let status = if result.errors.is_empty() {
        PYTHON_BUILD_STATUS
    } else {
        "partial_success"
    };
    Ok(json!({
        "status": status,
        "new_files_processed_count": new_files_info.len(),
        "total_documents": total_documents,
        "total_questions": total_questions,
        "faiss_documents_count": total_documents,
        "faiss_questions_count": total_questions,
        "incremental": had_existing,
        "bm25_enabled": use_bm25,
        "documents": documents,
        "chunk_points_upserted": result.chunk_points,
        "question_points_upserted": result.question_points,
        "chunks_removed": 0,
        "errors": result.errors,
        "skipped_files": skipped_files,
    }))
}

/// `POST /api/build` and `POST /api/build/upload` (multipart `files` per Python, or JSON `{documents, chunk_sizes, ...}` per Rust).
pub async fn build_endpoint(
    state: axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let state = state.0;
    let principal = match crate::http::principal_from_extensions(req.extensions()) {
        Ok(principal) => principal,
        Err(error) => return error.into_response(),
    };
    match build_inner(&state, &principal.tenant_id, req).await {
        Ok(value) => (StatusCode::OK, Json(value)).into_response(),
        Err(error) => error.into_response(),
    }
}

async fn build_inner(
    state: &Arc<AppState>,
    tenant_id: &str,
    req: axum::extract::Request,
) -> ApiResult<Value> {
    let content_type = content_type_of(req.headers());
    let media = media_type(&content_type);
    let is_upload_route = req.uri().path().ends_with("/upload");

    if media == "multipart/form-data" {
        let form = parse_multipart_upload(state, req).await?;
        if form.files.is_empty() {
            return Err(ApiError::unprocessable("At least one file is required."));
        }
        let raw_sizes = form.chunk_sizes_raw.as_deref().unwrap_or("500");
        let sizes = parse_raw_chunk_sizes(raw_sizes)?;
        let use_bm25 = form.use_bm25.unwrap_or(false);
        let generate_questions = form.generate_questions.unwrap_or(true);
        check_build_rate_limit(state, tenant_id)?;
        let mut result = ingest_files(
            state,
            tenant_id,
            form.files,
            sizes,
            use_bm25,
            generate_questions,
        )
        .await?;
        // Python `/api/build` puts `result.status` at top level ("...built/updated successfully.").
        // Rust-native `/api/build/upload` keeps `"success"` / `"partial_success"` (existing tests),
        // with Python's full status string in `detail.status`.
        let inner_status = result
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or(PYTHON_BUILD_STATUS)
            .to_string();
        if is_upload_route {
            let short = if inner_status.starts_with("No new documents") {
                inner_status.clone()
            } else if inner_status == "partial_success" {
                "partial_success".to_string()
            } else {
                "success".to_string()
            };
            result = json!({ "status": short, "detail": result });
        } else {
            result = json!({ "status": inner_status, "detail": result });
        }
        return Ok(result);
    }

    if is_upload_route {
        return Err(ApiError::unsupported_media_type(
            "Expected `multipart/form-data` upload with `files`.",
        ));
    }
    if media != "application/json" {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json` or `multipart/form-data`.",
        ));
    }

    let (_parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, MAX_JSON_BUILD_BYTES)
        .await
        .map_err(|err| {
            if is_length_limit_error(&err) {
                ApiError::payload_too_large(format!(
                    "Request body exceeds the {MAX_JSON_BUILD_BYTES} byte limit"
                ))
            } else {
                ApiError::bad_request("Failed to read the request body")
            }
        })?;
    let parsed: JsonBuildBody = serde_json::from_slice(&bytes).map_err(|err| {
        if err.is_syntax() || err.is_eof() {
            ApiError::bad_request(format!("Failed to parse the request body as JSON: {err}"))
        } else {
            ApiError::unprocessable(format!("Failed to deserialize the JSON body: {err}"))
        }
    })?;

    let use_bm25 = parsed.use_bm25.unwrap_or(true);
    check_build_rate_limit(state, tenant_id)?;
    build_json_documents(
        state,
        tenant_id,
        parsed.documents,
        &parsed.chunk_sizes,
        parsed.generate_questions,
        use_bm25,
    )
    .await
}

fn is_length_limit_error(error: &axum::Error) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = source {
        if current.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        source = current.source();
    }
    false
}

/// JSON replace-by-name ingestion (Rust-native `POST /api/build` JSON body).
async fn build_json_documents(
    state: &Arc<AppState>,
    tenant_id: &str,
    inputs: Vec<DocumentInput>,
    chunk_sizes_raw: &str,
    generate_questions: bool,
    use_bm25: bool,
) -> ApiResult<Value> {
    if inputs.is_empty() {
        return Err(ApiError::unprocessable(
            "At least one document is required.",
        ));
    }
    // Validate exact JSON contract via `build::validate` (checks chunk sizes, estimate & exact budget).
    let sizes = parse_raw_chunk_sizes(chunk_sizes_raw)?;
    let raw_docs: Vec<(String, String)> = inputs
        .iter()
        .map(|doc| (doc.name.clone(), doc.text.clone()))
        .collect();
    validate_text_documents(&raw_docs, state.config.build.max_document_chars)?;
    let (validated_docs, _) = crate::build::validate(
        &crate::build::BuildRequest {
            documents: inputs,
            chunk_sizes: chunk_sizes_raw.to_string(),
            generate_questions,
        },
        state.config.build.max_document_chars,
        state.config.build.max_chunks,
    )?;
    let text_bytes: usize = validated_docs
        .iter()
        .fold(0usize, |acc, (_, text)| acc.saturating_add(text.len()));
    enforce_chunk_estimate(text_bytes, &sizes, state.config.build.max_chunks)?;

    check_ingest_services(state)?;
    if generate_questions && !state.llm.is_configured() {
        return Err(ApiError::unavailable(
            "Question generation requires the LLM (set LLM_BASE_URL and LLM_MODEL).",
        ));
    }

    let lock = state.tenant_data.tenant_lock(tenant_id)?;
    let _guard = lock.lock().await;

    let mut file_hashes = state.tenant_data.file_hashes(tenant_id)?;
    let mut to_replace: Vec<(String, String)> = Vec::new();
    let mut skipped_files: Vec<String> = Vec::new();
    let mut skipped_counts: Vec<(String, usize)> = Vec::new();

    for (doc_id, text) in &validated_docs {
        let hash = sha256_hex(text.as_bytes());
        let existing_count = match state.corpus.get(tenant_id, false)? {
            Some(corpus) => {
                let handle = corpus.clone();
                let id = doc_id.clone();
                blocking(move || handle.chunk_ids_for_document(&id))
                    .await?
                    .len()
            }
            None => 0,
        };
        let stored_hash = match file_hashes.get(doc_id).cloned() {
            Some(value) => Some(value),
            None if existing_count > 0 => {
                let path = state.tenant_data.documents_dir(tenant_id)?.join(doc_id);
                std::fs::read(path).ok().map(|bytes| sha256_hex(&bytes))
            }
            None => None,
        };
        if existing_count > 0 && stored_hash.as_deref() == Some(hash.as_str()) {
            skipped_files.push(doc_id.clone());
            skipped_counts.push((doc_id.clone(), existing_count));
            continue;
        }
        file_hashes.insert(doc_id.clone(), hash);
        to_replace.push((doc_id.clone(), text.clone()));
    }

    if to_replace.is_empty() {
        state.tenant_data.set_bm25_enabled(tenant_id, use_bm25)?;
        state
            .tenant_data
            .save_file_hashes(tenant_id, &file_hashes)?;
        state.cache.invalidate_tenant(tenant_id);
        state.corpus_versions.bump(tenant_id);
        let total_documents = current_chunk_total(state, tenant_id);
        let total_questions = current_question_total(state, tenant_id);
        return Ok(json!({
            "status": "No new documents to process.",
            "detail": {
                "status": "No new documents to process.",
                "documents": skipped_files.iter().map(|id| json!({"doc_id": id, "chunks": 0, "questions": 0, "skipped": true})).collect::<Vec<_>>(),
                "new_files_processed_count": 0,
                "total_documents": total_documents,
                "total_questions": total_questions,
                "chunk_points_upserted": 0,
                "question_points_upserted": 0,
                "chunks_removed": 0,
                "errors": [],
                "incremental": total_documents > 0,
                "bm25_enabled": use_bm25,
                "skipped_files": skipped_files,
                "faiss_documents_count": total_documents,
                "faiss_questions_count": total_questions,
            },
        }));
    }

    let had_existing = current_chunk_total(state, tenant_id) > 0;
    // Release the outer lock before calling `run_replace_build`? It does not take the lock itself — safe to hold.
    let outcome = crate::build::run_replace_build(
        state,
        tenant_id,
        to_replace,
        sizes,
        generate_questions,
        use_bm25,
        true,
    )
    .await?;
    state
        .tenant_data
        .save_file_hashes(tenant_id, &file_hashes)?;
    state.tenant_data.set_bm25_enabled(tenant_id, use_bm25)?;

    let total_documents = current_chunk_total(state, tenant_id);
    let total_questions = current_question_total(state, tenant_id);

    let mut documents_json: Vec<Value> = Vec::new();
    for doc in &outcome.documents {
        documents_json
            .push(json!({"doc_id": doc.doc_id, "chunks": doc.chunks, "questions": doc.questions}));
    }
    for (doc_id, count) in &skipped_counts {
        documents_json
            .push(json!({"doc_id": doc_id, "chunks": count, "questions": 0, "skipped": true}));
    }

    let status = if !outcome.errors.is_empty() {
        "partial_success"
    } else {
        "success"
    };
    let detail_status = if status == "partial_success" {
        "partial_success"
    } else {
        PYTHON_BUILD_STATUS
    };
    // `BuildOutcome::detail` contract: `total_documents`/`total_questions` report this
    // build's contribution (sum over `documents`); `faiss_*` mirror full corpus counts.
    let build_chunks: usize = outcome.documents.iter().map(|doc| doc.chunks).sum();
    let build_questions: usize = outcome.documents.iter().map(|doc| doc.questions).sum();

    Ok(json!({
        "status": status,
        "detail": {
            "status": detail_status,
            "documents": documents_json,
            "new_files_processed_count": outcome.documents.len(),
            "total_documents": build_chunks,
            "total_questions": build_questions,
            "corpus_total_chunks": total_documents,
            "corpus_total_questions": total_questions,
            "chunk_points_upserted": outcome.chunk_points,
            "question_points_upserted": outcome.question_points,
            "chunks_removed": outcome.chunks_removed,
            "errors": outcome.errors,
            "incremental": had_existing,
            "bm25_enabled": use_bm25,
            "skipped_files": skipped_files,
            "faiss_documents_count": total_documents,
            "faiss_questions_count": total_questions,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_estimate_matches_python_formula_and_boundary() {
        // Python test_chunk_estimate_never_rejects_below_the_cap:
        // max_chunks = 10, chunk_sizes = [100]: 4000 // 400 = 10 (not > 10 -> Ok), 4401 // 400 = 11 (> 10 -> 422).
        enforce_chunk_estimate(4000, &[100], 10).expect("exact bound is accepted");
        let err = enforce_chunk_estimate(4401, &[100], 10).unwrap_err();
        assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert!(err.to_string().contains("exceeding the limit"), "{err}");

        // Empty sizes never panics; larger min size raises byte budget proportionally.
        enforce_chunk_estimate(0, &[], 0).unwrap();
        enforce_chunk_estimate(1_600_000, &[200], 1_000).unwrap_err();
        enforce_chunk_estimate(1_600_000, &[400], 1_000).expect("4000 chars / 400 = 10 <= 1000");
    }

    #[test]
    fn plain_text_extension_detection_is_case_insensitive() {
        assert!(is_plain_text_filename("a.txt"));
        assert!(is_plain_text_filename("A.TXT"));
        assert!(is_plain_text_filename("table.Csv"));
        assert!(is_plain_text_filename("notes.MD"));
        assert!(!is_plain_text_filename("doc.pdf"));
        assert!(!is_plain_text_filename("doc.DOCX"));
        assert!(!is_plain_text_filename("archive.zip"));
    }

    #[test]
    fn raw_chunk_sizes_length_cap_enforced() {
        let padded = format!("{}{}", " ".repeat(70), "100");
        assert_eq!(
            enforce_parsed_chunk_sizes(&padded).unwrap_err().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
        enforce_parsed_chunk_sizes(" 100, 200 ,50000").unwrap();
    }
}
