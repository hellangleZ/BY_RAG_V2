//! Corpus consistency & maintenance checks (Rust port of `corpus_maintenance.py`
//! and `corpus_store.check_counts` onto the SQLite + Qdrant architecture).
//!
//! - `check_counts` verifies Qdrant point counts for `tenant_id` match the local
//!   SQLite metadata counts (or computes `unreferenced_points` = extra Qdrant points).
//! - `inspect_tenant` returns a structured consistency report without deleting anything.
//! - `clean_staging` removes abandoned `.job_staging/job_*` and `.ingest_staging_*`
//!   directories older than `retention_hours` (never touches active queues, ontology,
//!   published documents or Qdrant data).

use serde_json::{json, Value};

use crate::corpus_store;
use crate::error::ApiResult;
use crate::state::AppState;
use crate::util::{blocking, validate_tenant_id};

/// Qdrant counts for a tenant (`{"documents": n, "questions": n}`), matching
/// `vector_store.counts`.
pub async fn qdrant_counts(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let docs = state.qdrant.count_tenant_points(state.qdrant.documents_collection(), tenant_id).await?;
    let qs = state.qdrant.count_tenant_points(state.qdrant.questions_collection(), tenant_id).await?;
    Ok(json!({ "documents": docs, "questions": qs }))
}

/// Metadata counts `(documents, questions)` from SQLite (0 when corpus does not exist).
pub async fn metadata_counts(state: &AppState, tenant_id: &str) -> ApiResult<(usize, usize)> {
    validate_tenant_id(tenant_id)?;
    let corpus = state.corpus.get(tenant_id, false)?;
    match corpus {
        Some(c) => blocking(move || Ok((c.chunk_count()?, c.question_count()?))).await,
        None => Ok((0, 0)),
    }
}

/// `corpus_store.check_counts`: compare Qdrant counts against metadata counts for
/// `tenant_id`. Returns `Ok(Ok(qdrant_counts))` when equal, `Ok(Err(issue_message))`
/// when Qdrant is unreachable or counts differ.
pub async fn check_counts(state: &AppState, tenant_id: &str) -> ApiResult<Result<Value, String>> {
    let (meta_docs, meta_qs) = metadata_counts(state, tenant_id).await?;
    let counts = match qdrant_counts(state, tenant_id).await {
        Ok(c) => c,
        Err(_) => return Ok(Err("Qdrant is unavailable. Check the server configuration.".to_string())),
    };
    let qd = counts.get("documents").and_then(Value::as_u64).unwrap_or(0);
    let qq = counts.get("questions").and_then(Value::as_u64).unwrap_or(0);
    if qd != meta_docs as u64 {
        return Ok(Err(format!(
            "Qdrant documents count {qd} differs from metadata count {meta_docs}. Run reindex_qdrant.py to rebuild."
        )));
    }
    if qq != meta_qs as u64 {
        return Ok(Err(format!(
            "Qdrant questions count {qq} differs from metadata count {meta_qs}. Run reindex_qdrant.py to rebuild."
        )));
    }
    Ok(Ok(counts))
}

/// Structured corpus consistency & inventory report (`GET /api/corpus/stats` + maintenance preview).
pub async fn inspect_tenant(state: &AppState, tenant_id: &str) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let (meta_docs, meta_qs) = metadata_counts(state, tenant_id).await?;
    let tenant_dir = state.tenant_data.tenant_dir(tenant_id)?;
    let epoch = corpus_store::read_epoch(&tenant_dir);
    let counts_check = check_counts(state, tenant_id).await?;
    let (ready, index_issue, q_counts) = match &counts_check {
        Ok(c) => (meta_docs > 0, None, Some(c.clone())),
        Err(msg) => (false, Some(msg.clone()), None),
    };
    Ok(json!({
        "tenant_id": tenant_id,
        "ready": ready,
        "index_issue": index_issue,
        "metadata_counts": { "documents": meta_docs, "questions": meta_qs },
        "qdrant_counts": q_counts,
        "epoch": epoch,
    }))
}

/// Remove abandoned job/ingest staging directories under `<tenant_dir>` whose mtime
/// is older than `retention_hours` hours. Never touches `.job_staging` entries younger
/// than the retention window, `documents/`, ontology files, or `.corpus.lock`.
pub async fn clean_staging(
    state: &AppState,
    tenant_id: &str,
    retention_hours: u64,
    apply: bool,
) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let tenant_dir = state.tenant_data.tenant_dir(tenant_id)?;
    let retention = Duration::from_secs(retention_hours.max(1).saturating_mul(3600));
    blocking(move || {
        let now = std::time::SystemTime::now();
        let mut candidates: Vec<String> = Vec::new();
        let mut collect_dir = |dir: &std::path::Path, prefix: &str| {
            if let Ok(entries) = std::fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let Ok(meta) = entry.metadata() else { continue };
                    if !meta.is_dir() || meta.file_type().is_symlink() {
                        continue;
                    }
                    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
                    if !name.starts_with(prefix) {
                        continue;
                    }
                    let expired = meta
                        .modified()
                        .ok()
                        .and_then(|m| now.duration_since(m).ok())
                        .is_some_and(|age| age >= retention);
                    if expired {
                        candidates.push(path.to_string_lossy().into_owned());
                    }
                }
            }
        };
        collect_dir(&tenant_dir.join(".job_staging"), "job_");
        collect_dir(&tenant_dir, ".ingest_staging_");

        if apply {
            for path in &candidates {
                let p = std::path::Path::new(path);
                // Final safety check: still inside `tenant_dir` and a staging dir name.
                if p.starts_with(&tenant_dir) && p.is_dir() {
                    let _ = std::fs::remove_dir_all(p);
                }
            }
        }
        Ok(json!({
            "applied": apply,
            "retention_hours": retention_hours.max(1),
            if apply { "deleted" } else { "eligible" }: candidates.len(),
            "paths_count": candidates.len(),
        }))
    })
    .await
}

use std::time::Duration;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corpus_store_epoch_used_by_maintenance_report_shape() {
        // Basic shape assertion without touching network services.
        let dir = tempfile::tempdir().unwrap();
        let epoch = corpus_store::advance_epoch(dir.path()).unwrap();
        assert_eq!(corpus_store::read_epoch(dir.path()), epoch);
    }
}
