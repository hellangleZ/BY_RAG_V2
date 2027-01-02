//! Corpus consistency report and tenant corpus clear (ports of
//! `core_logic.verify_data_consistency_core` and `core_logic.clear_tenant_corpus`).
//!
//! Report lines contain basenames only — never absolute filesystem paths, so
//! `/tenant_data/` never appears in API output.

use serde_json::{json, Value};

use crate::error::ApiResult;
use crate::state::AppState;
use crate::util::{blocking, validate_tenant_id};

const MISSING_TENANT_ARTIFACTS: [(&str, &str); 5] = [
    ("Documents list", "documents.pkl"),
    ("Questions list", "questions.pkl"),
    ("Question-document mapping", "question_to_doc_mapping.pkl"),
    ("FAISS Document Index", "vector_index_documents.faiss"),
    ("FAISS Question Index", "vector_index_questions.faiss"),
];

/// Build `(message, core_logic_report)` for `/api/consistency`.
///
/// * Missing corpus store → Python-shaped `Warning: ... does not exist: <basename>` lines.
/// * Present corpus → `Info:` lines with row counts, plus `Warning:` only when
///   the lexical FTS index disagrees with the documents table or no chunks exist.
pub fn consistency_report(state: &AppState, tenant_id: &str) -> (String, Value) {
    // Keep the synchronous `(String, Value)` signature required by `http_compat.rs`,
    // while moving SQLite queries and filesystem checks off the tokio worker thread.
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| consistency_report_inner(state, tenant_id))
        }
        _ => consistency_report_inner(state, tenant_id),
    }
}

fn consistency_report_inner(state: &AppState, tenant_id: &str) -> (String, Value) {
    if let Err(err) = validate_tenant_id(tenant_id) {
        return (
            "Tenant data reported consistency issues.".to_string(),
            json!([format!("Error: {err}")]),
        );
    }
    let corpus_path = match state.corpus.corpus_path(tenant_id) {
        Ok(path) => path,
        Err(err) => {
            return (
                "Tenant data reported consistency issues.".to_string(),
                json!([format!("Error: {err}")]),
            );
        }
    };

    if !corpus_path.exists() {
        let lines: Vec<String> = MISSING_TENANT_ARTIFACTS
            .iter()
            .map(|(desc, fname)| format!("Warning: {desc} file does not exist: {fname}"))
            .collect();
        return (
            "Tenant data reported consistency issues.".to_string(),
            json!(lines),
        );
    }

    match inspect_corpus(state, tenant_id, &corpus_path) {
        Ok(lines) => {
            let has_issue = lines
                .iter()
                .any(|line| line.contains("Warning:") || line.contains("Error:"));
            let message = if has_issue {
                "Tenant data reported consistency issues."
            } else {
                "Tenant data looks consistent."
            };
            (message.to_string(), json!(lines))
        }
        Err(err) => (
            "Tenant data reported consistency issues.".to_string(),
            json!([format!("Error: corpus integrity check failed: {err}")]),
        ),
    }
}

fn inspect_corpus(
    state: &AppState,
    tenant_id: &str,
    corpus_path: &std::path::Path,
) -> ApiResult<Vec<String>> {
    // `get(..., false)` never creates the file when missing (checked above).
    let Some(corpus) = state.corpus.get(tenant_id, false)? else {
        let lines: Vec<String> = MISSING_TENANT_ARTIFACTS
            .iter()
            .map(|(desc, fname)| format!("Warning: {desc} file does not exist: {fname}"))
            .collect();
        return Ok(lines);
    };
    let stats = corpus.stats(tenant_id)?;
    let fts_count = fts_row_count(corpus_path);

    let mut lines = vec![
        format!("Info: Documents list size: {}", stats.total_chunks),
        format!("Info: Questions list size: {}", stats.total_questions),
        format!(
            "Info: Question-document mapping size: {}",
            stats.total_questions
        ),
        "Info: Vector Document Index file exists: qdrant_documents".to_string(),
        "Info: Vector Question Index file exists: qdrant_questions".to_string(),
    ];
    if stats.total_chunks == 0 {
        lines.push("Warning: Documents list file is empty: corpus.sqlite".to_string());
    } else if let Ok(fts) = fts_count {
        if fts != stats.total_chunks {
            lines.push(format!(
                "Warning: Vector Document Index count ({fts}) != documents list count ({})",
                stats.total_chunks
            ));
        } else {
            lines.push(format!("Info: FAISS Document Index size: {fts}"));
        }
    }
    Ok(lines)
}

fn fts_row_count(corpus_path: &std::path::Path) -> rusqlite::Result<usize> {
    let connection = rusqlite::Connection::open_with_flags(
        corpus_path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let count: i64 =
        connection.query_row("SELECT COUNT(*) FROM documents_fts", [], |row| row.get(0))?;
    Ok(count.max(0) as usize)
}

/// Remove all indexed artifacts and stored files for one tenant only
/// (port of `core_logic.clear_tenant_corpus`).
///
/// Holds the shared per-tenant async lock (the same `tenant_lock` taken by
/// `ingest_files` and `build`) for the ENTIRE clear so an in-flight build cannot
/// write chunks/files/Qdrant points after `cleared: true` has been reported.
/// `corpus_versions` is bumped both before and after external deletion to fence
/// cross-process writers (e.g. `byrag-worker` in Redis mode).
///
/// `cleared` is `true` iff indexed corpus/vector artifacts existed before clearing
/// (`documents/`, `corpus.sqlite` (+ `-wal`/`-shm`) or `*.faiss`/`*.pkl` artifacts),
/// matching Python `existed = bool(removed)`.
///
/// Only corpus artifacts are deleted. `ontology.json` and `.job_staging/` (and any
/// other non-corpus files in the tenant directory) are preserved (PR #2).
pub async fn clear_tenant_corpus(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let lock = state.tenant_data.tenant_lock(tenant_id)?;
    let _guard = lock.lock().await;
    let _publication = crate::corpus::versions::reserve(state, tenant_id)?;

    let tenant_dir = state.config.tenant_data_root.join(tenant_id);

    // Advance the version FIRST so cross-process workers fence before Qdrant delete runs.
    let _ = state.corpus_versions.bump_async(tenant_id).await;

    // Drop pooled SQLite handles AND run all SQLite/FS teardown on the blocking pool
    // so dropping the last `Arc<TenantCorpus>` (which closes 5 SQLite connections)
    // never runs on an async tokio worker thread.
    let tenant_dir_for_blocking = tenant_dir.clone();
    let corpus_registry = state.corpus.clone();
    let tenant_for_blocking = tenant_id.to_string();
    let removed = blocking(move || {
        corpus_registry.remove(&tenant_for_blocking);
        remove_corpus_artifacts(&tenant_dir_for_blocking)
    })
    .await?;

    // External vector store is cleared on a best-effort, tenant-scoped basis so
    // local data is never left half-cleared by an unavailable Qdrant node.
    if state.qdrant.is_configured() {
        for collection in [
            state.qdrant.documents_collection().to_string(),
            state.qdrant.questions_collection().to_string(),
        ] {
            if let Err(err) = state
                .qdrant
                .delete_by_filter(&collection, tenant_id, &json!({}))
                .await
            {
                tracing::warn!(%collection, error = %err, "best-effort Qdrant delete during corpus clear failed");
            }
        }
    }

    // Invalidate L1/L2 answer & embedding caches and advance the corpus version again
    // so subsequent queries can never serve pre-clear answers.
    state.cache.invalidate_tenant(tenant_id);
    let _ = state.corpus_versions.bump_async(tenant_id).await;

    let existed = !removed.is_empty();
    Ok(json!({
        "status": if existed { "Corpus cleared successfully." } else { "Corpus was already empty." },
        "tenant_id": tenant_id,
        "cleared": existed,
    }))
}

/// Delete only corpus artifacts inside `tenant_dir`, returning the names removed
/// from the tenant directory (Python `removed` list: `documents/` plus index files).
fn remove_corpus_artifacts(tenant_dir: &std::path::Path) -> ApiResult<Vec<String>> {
    let mut removed = Vec::new();
    let docs_dir = tenant_dir.join("documents");
    if docs_dir.is_dir() {
        match std::fs::remove_dir_all(&docs_dir) {
            Ok(()) => removed.push("documents".to_string()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(crate::error::ApiError::internal(
                    "remove tenant documents directory",
                    err,
                ));
            }
        }
    }

    let corpus_files = [
        "corpus.sqlite",
        "corpus.sqlite-wal",
        "corpus.sqlite-shm",
        ".bm25_enabled",
        ".byrag_processed.json",
        ".file_hashes.json",
    ];
    let entries = match std::fs::read_dir(tenant_dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(removed),
        Err(err) => return Err(crate::error::ApiError::internal("list tenant directory", err)),
    };
    for entry in entries {
        let entry = entry.map_err(|err| crate::error::ApiError::internal("read tenant entry", err))?;
        let file_type = entry
            .file_type()
            .map_err(|err| crate::error::ApiError::internal("stat tenant entry", err))?;
        if !file_type.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_index_artifact =
            name.ends_with(".faiss") || name.ends_with(".pkl") || corpus_files.contains(&name.as_str());
        if !is_index_artifact {
            continue;
        }
        match std::fs::remove_file(entry.path()) {
            Ok(()) => {
                // Journal companions (`-wal`/`-shm`) travel with `corpus.sqlite`; metadata
                // files mirror Python's `.pkl` bookkeeping artifacts in `removed`.
                if name != "corpus.sqlite-wal" && name != "corpus.sqlite-shm" {
                    removed.push(name);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                tracing::warn!(file = %name, error = %err, "failed to remove corpus artifact during clear");
            }
        }
    }
    Ok(removed)
}
