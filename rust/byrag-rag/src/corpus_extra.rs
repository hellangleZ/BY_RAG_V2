//! Corpus persistence extras. Owned by Worker B2.
//!
//! Helpers shared by ingestion, corpus clearing (B1) and consistency checks (B1).

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::error::ApiResult;
use crate::state::AppState;
use crate::util::blocking;

/// Effective `bm25_available` flag for a tenant: explicit persisted flag wins,
/// otherwise `true` iff the corpus has chunks (Python `bm25_model.pkl` existence parity).
pub fn bm25_available(state: &AppState, tenant_id: &str) -> ApiResult<bool> {
    if let Some(flag) = state.tenant_data.bm25_enabled(tenant_id) {
        let has_chunks = state
            .corpus
            .get(tenant_id, false)?
            .and_then(|corpus| corpus.chunk_count().ok())
            .unwrap_or(0)
            > 0;
        return Ok(flag && has_chunks);
    }
    Ok(state
        .corpus
        .get(tenant_id, false)?
        .and_then(|corpus| corpus.chunk_count().ok())
        .unwrap_or(0)
        > 0)
}

/// Clear all persisted ingestion metadata (`documents/`, `.file_hashes.json`,
/// `.bm25_enabled`) for a tenant. Returns `true` if anything existed.
pub fn clear_tenant_metadata(state: &AppState, tenant_id: &str) -> ApiResult<bool> {
    state.tenant_data.clear_metadata(tenant_id)
}

/// Path of a tenant's stored uploaded documents directory.
pub fn tenant_documents_dir(state: &AppState, tenant_id: &str) -> ApiResult<PathBuf> {
    state.tenant_data.documents_dir(tenant_id)
}

/// Consistency report lines (Python `verify_data_consistency_core` spirit, basenames only).
pub async fn consistency_report(state: &AppState, tenant_id: &str) -> ApiResult<Vec<String>> {
    let mut report = Vec::new();
    let docs_dir = state.tenant_data.documents_dir(tenant_id)?;
    let hashes_path = docs_dir.join("processed_hashes.txt");
    if !hashes_path.exists() {
        report.push("Warning: Hashes list file does not exist: processed_hashes.txt".to_string());
    } else {
        let hashes = state.tenant_data.processed_hashes(tenant_id)?;
        report.push(format!("Info: Hashes list size: {}", hashes.len()));
    }
    let corpus = state.corpus.get(tenant_id, false)?;
    match corpus {
        Some(corpus) => {
            let (chunks, questions) =
                blocking(move || Ok((corpus.chunk_count()?, corpus.question_count()?))).await?;
            report.push(format!("Info: Corpus SQLite exists: corpus.sqlite ({chunks} chunks, {questions} questions)"));
        }
        None => {
            report.push("Warning: Corpus database file does not exist: corpus.sqlite".to_string());
        }
    }
    Ok(report)
}

/// Summary of persisted ingestion state for a tenant (metadata, hashes count, bm25 flag).
pub fn metadata_summary(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    let files = state.tenant_data.processed_files(tenant_id)?;
    let hashes = state.tenant_data.processed_hashes(tenant_id)?;
    Ok(json!({
        "tenant_id": tenant_id,
        "processed_files": files,
        "processed_hashes_count": hashes.len(),
        "bm25_enabled": state.tenant_data.bm25_enabled(tenant_id),
    }))
}

/// Full tenant corpus wipe: local SQLite corpus, stored files/metadata, Qdrant points, cache and version bump.
/// Used by `DELETE /api/corpus` (B1 may call this or compose its own helpers from this module).
pub async fn clear_tenant_everything(state: &AppState, tenant_id: &str) -> ApiResult<bool> {
    let lock = state.tenant_data.tenant_lock(tenant_id)?;
    let _guard = lock.lock().await;
    let mut existed = false;

    if let Some(corpus) = state.corpus.get(tenant_id, false)? {
        let handle = corpus.clone();
        blocking(move || handle.clear_all()).await?;
        existed = true;
    }
    if state.tenant_data.clear_metadata(tenant_id)? {
        existed = true;
    }

    if state.qdrant.is_configured() {
        let documents_collection = state.qdrant.documents_collection().to_string();
        let questions_collection = state.qdrant.questions_collection().to_string();
        let _ = state
            .qdrant
            .delete_by_filter(&documents_collection, tenant_id, &serde_json::json!({}))
            .await;
        let _ = state
            .qdrant
            .delete_by_filter(&questions_collection, tenant_id, &serde_json::json!({}))
            .await;
    }

    state.cache.invalidate_tenant(tenant_id);
    state.corpus_versions.bump_async(tenant_id).await;
    Ok(existed)
}

/// Persist the per-tenant BM25 `use_bm25` flag (`"1"`/`"0"` in `.bm25_enabled`).
pub fn set_bm25_flag(state: &AppState, tenant_id: &str, enabled: bool) -> ApiResult<()> {
    state.tenant_data.set_bm25_enabled(tenant_id, enabled)
}

/// Read the raw persisted BM25 flag (`None` when no build has recorded one).
pub fn stored_bm25_flag(state: &AppState, tenant_id: &str) -> Option<bool> {
    state.tenant_data.bm25_enabled(tenant_id)
}
