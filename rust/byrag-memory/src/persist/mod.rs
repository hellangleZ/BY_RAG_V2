//! Entry persistence: Markdown file + index, kept in sync under the workspace
//! write lock.
//!
//! Markdown is the source of truth. Per write mode the index update is:
//!
//! * `Append` — one write call on the file and one index insert. The file is
//!   **not** re-read: the new entry's row is built from the plan and the cached
//!   line/byte counts are advanced. Only when the cache is unknown or stale
//!   (external edit, first append) is the file read once and fully re-indexed.
//! * `ReplaceInFile` — for a new key, the new row is inserted after a plain
//!   append. For an existing key the file is compacted (removing the old entry)
//!   and the new entry appended; because compaction shifts the line numbers of
//!   every remaining entry, the path's index rows are rebuilt from disk.
//! * `OverwriteFile` — the file is replaced atomically and its index rows replaced.
//!
//! Compaction (`delete_by_path`) and full rebuilds re-read the affected file(s).

use std::path::Path;
use std::sync::Arc;

use byrag_types::{format_entry, iter_entries, now_iso, ApiError, ApiResult, WriteResponse};
use serde_json::Value;
use uuid::Uuid;

use crate::index::IndexRow;
use crate::storage::{self, FileState};
use crate::workspace::{blocking_index, WorkspaceRegistry, WorkspaceState};
use crate::write::{logical_key_for, tier_from_metadata, WriteMode, WritePlan};

/// A write plan with the server-assigned identity fields filled in.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedWrite {
    /// The validated plan.
    pub plan: WritePlan,
    /// Server-assigned entry id.
    pub entry_id: String,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: String,
}

/// Assign `entry_id` / `created_at` and complete the header metadata.
pub fn prepare_write(plan: WritePlan) -> PreparedWrite {
    // Always server-generated: a caller-supplied `metadata.id` is never reused
    // as `entry_id`, so it cannot hijack another entry's SQLite row (via
    // ON CONFLICT(entry_id)), misdirect an entry_id delete, or overwrite
    // another tenant's Qdrant point (`point_id` hashes `entry_id`).
    let entry_id = Uuid::new_v4().simple().to_string();
    let created_at = plan
        .metadata
        .get("created_at")
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|value| !value.is_empty())
        .unwrap_or_else(now_iso);

    let mut metadata = plan.metadata.clone();
    metadata.insert("id".to_string(), Value::String(entry_id.clone()));
    metadata.insert("created_at".to_string(), Value::String(created_at.clone()));
    if let Some(ttl_s) = plan.ttl_s {
        // AMF stores an absolute deadline; an unparsable `created_at` falls back
        // to "now" so a TTL can never become "already expired" by accident.
        let created = byrag_types::epoch_seconds_from_iso(&created_at)
            .unwrap_or_else(byrag_types::now_epoch_seconds);
        metadata.insert(
            "expires_at_s".to_string(),
            Value::from((created + ttl_s) as f64),
        );
    }
    metadata.insert(
        "tier".to_string(),
        Value::String(plan.tier.as_str().to_string()),
    );
    metadata.insert(
        "scope".to_string(),
        Value::String(plan.scope.as_str().to_string()),
    );
    metadata.insert(
        "memory_kind".to_string(),
        Value::String(plan.memory_kind().as_str().to_string()),
    );

    PreparedWrite {
        plan: WritePlan { metadata, ..plan },
        entry_id,
        created_at,
    }
}

/// Persist one prepared entry and re-index its file.
///
/// Must run while holding the workspace write lock (the caller takes it).
pub fn persist_entry(
    state: &WorkspaceState,
    prepared: &PreparedWrite,
    tenant_id: &str,
    workspace_id: &str,
) -> ApiResult<WriteResponse> {
    let plan = &prepared.plan;
    let absolute = WorkspaceRegistry::resolve_for_write(state, &plan.path)?;

    let mut metadata = plan.metadata.clone();
    metadata.insert(
        "tenant_id".to_string(),
        Value::String(tenant_id.to_string()),
    );
    metadata.insert(
        "workspace_id".to_string(),
        Value::String(workspace_id.to_string()),
    );
    if let Some(owner) = &plan.owner {
        metadata.insert("user_id".to_string(), Value::String(owner.clone()));
    } else if !plan.tier.is_private() {
        // Shared tiers are not owned by a single user; drop spoofed attribution.
        metadata.remove("user_id");
    }

    let entry_text = format_entry(&metadata, &plan.content);
    let row = row_for(prepared, &metadata, &plan.path, 0);
    // Ids of the entries this write replaces; reported so the caller can drop
    // them from a vector backend, which is keyed by entry id.
    let mut superseded_entry_ids: Vec<String> = Vec::new();

    match plan.mode {
        WriteMode::Append => {
            let cached = state
                .index
                .file_state(&plan.path)
                .map_err(ApiError::from)?
                .map(|(line_count, byte_len)| FileState {
                    line_count,
                    byte_len,
                });
            let outcome = storage::append_entry(&absolute, &entry_text, cached)?;
            let appended = outcome.appended();
            let line_start = appended.line_start;
            if outcome.needs_resync() {
                // Cache miss (first append, or the file changed underneath us):
                // rebuild this file's rows from disk.
                let rows = resync_rows(&plan.path, &absolute)?;
                state
                    .index
                    .replace_path(&plan.path, &rows)
                    .map_err(ApiError::from)?;
                state
                    .index
                    .set_file_state(&plan.path, appended.line_count, appended.byte_len)
                    .map_err(ApiError::from)?;
            } else {
                state
                    .index
                    .insert_rows(&[IndexRow {
                        line: line_start,
                        ..row
                    }])
                    .map_err(ApiError::from)?;
                state
                    .index
                    .set_file_state(&plan.path, appended.line_count, appended.byte_len)
                    .map_err(ApiError::from)?;
            }
            Ok(WriteResponse {
                entry_id: prepared.entry_id.clone(),
                path: plan.path.clone(),
                line_start,
                created_at: prepared.created_at.clone(),
                superseded_entry_ids,
            })
        }
        WriteMode::ReplaceInFile => {
            // Preferences share one file per actor: drop the previous version of
            // this key from the index, compact the file, append the new entry.
            let superseded = state
                .index
                .entries_for_path(&plan.path)
                .map_err(ApiError::from)?
                .into_iter()
                .filter(|existing| existing.logical_key == plan.logical_key)
                .map(|existing| existing.entry_id)
                .collect::<Vec<_>>();
            superseded_entry_ids = state
                .index
                .delete_entries(&plan.path, &superseded)
                .map_err(ApiError::from)?;

            // A new key has nothing to compact: a plain append that keeps the
            // cached line count and adds one row. A replaced key rewrites the
            // file, shifting every remaining entry's line numbers, so the whole
            // path must be re-indexed from disk afterwards.
            let (resync, appended) = if superseded.is_empty() {
                let cached = state
                    .index
                    .file_state(&plan.path)
                    .map_err(ApiError::from)?
                    .map(|(line_count, byte_len)| FileState {
                        line_count,
                        byte_len,
                    });
                let outcome = storage::append_entry(&absolute, &entry_text, cached)?;
                (outcome.needs_resync(), outcome.appended().clone())
            } else {
                storage::compact_entries(&absolute, &superseded)?;
                let appended = storage::append_entry(&absolute, &entry_text, None)?;
                (true, appended.appended().clone())
            };
            let mut line_start = appended.line_start;
            if resync {
                // Compaction or cache miss (first write, or an external edit):
                // rebuild this file's rows from disk so every line number
                // matches the rewritten file.
                let synced = resync_rows(&plan.path, &absolute)?;
                if let Some(new_row) = synced
                    .iter()
                    .find(|existing| existing.entry_id == prepared.entry_id)
                {
                    line_start = new_row.line;
                }
                state
                    .index
                    .replace_path(&plan.path, &synced)
                    .map_err(ApiError::from)?;
            } else {
                state
                    .index
                    .insert_rows(&[IndexRow {
                        line: line_start,
                        ..row
                    }])
                    .map_err(ApiError::from)?;
            }
            state
                .index
                .set_file_state(&plan.path, appended.line_count, appended.byte_len)
                .map_err(ApiError::from)?;
            tracing::debug!(
                path = %plan.path,
                superseded = superseded.len(),
                "replaced previous version of logical entry"
            );
            Ok(WriteResponse {
                entry_id: prepared.entry_id.clone(),
                path: plan.path.clone(),
                line_start,
                created_at: prepared.created_at.clone(),
                superseded_entry_ids,
            })
        }
        WriteMode::OverwriteFile => {
            // Every entry of the file is replaced: read their ids before the
            // index rows are swapped for the new one.
            superseded_entry_ids = state
                .index
                .entries_for_path(&plan.path)
                .map_err(ApiError::from)?
                .into_iter()
                .map(|existing| existing.entry_id)
                .collect();
            storage::write_atomic(&absolute, &entry_text)?;
            let file_state = FileState {
                line_count: byrag_types::count_lines(&entry_text) as u64,
                byte_len: entry_text.len() as u64,
            };
            state
                .index
                .replace_path(&plan.path, &[IndexRow { line: 1, ..row }])
                .map_err(ApiError::from)?;
            state
                .index
                .set_file_state(&plan.path, file_state.line_count, file_state.byte_len)
                .map_err(ApiError::from)?;
            Ok(WriteResponse {
                entry_id: prepared.entry_id.clone(),
                path: plan.path.clone(),
                line_start: 1,
                created_at: prepared.created_at.clone(),
                superseded_entry_ids,
            })
        }
    }
}

/// Index row for a prepared write. `line` is filled in by the caller.
fn row_for(
    prepared: &PreparedWrite,
    metadata: &byrag_types::Metadata,
    path: &str,
    line: u64,
) -> IndexRow {
    let plan = &prepared.plan;
    IndexRow {
        entry_id: prepared.entry_id.clone(),
        path: path.to_string(),
        line,
        tier: plan.tier,
        scope: plan.scope.clone(),
        memory_kind: plan.memory_kind(),
        owner_user_id: plan.owner.clone(),
        created_at: prepared.created_at.clone(),
        content: plan.content.clone(),
        metadata: metadata.clone(),
        pref_key: plan.pref_key.clone(),
        logical_key: plan.logical_key.clone(),
    }
}

/// Re-read one Markdown file and return the rows it should have in the index.
fn resync_rows(relative: &str, absolute: &Path) -> ApiResult<Vec<IndexRow>> {
    match std::fs::read_to_string(absolute) {
        Ok(text) => Ok(rows_from_markdown(relative, &text)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => {
            tracing::error!(error = %error, "failed to read file for re-index");
            Err(ApiError::internal("Storage I/O error"))
        }
    }
}

/// Convert the entries of one Markdown file into index rows.
pub fn rows_from_markdown(relative: &str, text: &str) -> Vec<IndexRow> {
    iter_entries(text)
        .into_iter()
        .filter_map(|entry| {
            let entry_id = entry
                .metadata
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_string)?;
            if entry.content.is_empty() {
                return None;
            }
            // Tier and owner come from the storage path first: an entry under a
            // private tier directory (`stm/`, `wm/`, `preferences/`) can never be
            // made shared by a forged `metadata.tier` header in an external file.
            let path_tier = relative
                .split('/')
                .next()
                .and_then(|seg| seg.parse::<byrag_types::Tier>().ok());
            let tier = match path_tier {
                Some(by_tier) => by_tier,
                None if relative.starts_with("memory/") => byrag_types::Tier::Semantic,
                None => tier_from_metadata(&entry.metadata),
            };
            let path_owner = crate::path_id::owner_from_private_path(relative);
            let metadata_owner = entry
                .metadata
                .get("user_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string);
            let owner_user_id = if tier.is_private() {
                match (&path_owner, &metadata_owner) {
                    // Both must agree; disagreement hides the entry from
                    // unprivileged users instead of trusting metadata.
                    (Some(p), Some(m)) if p == m => Some(p.clone()),
                    (Some(p), None) => Some(p.clone()),
                    _ => None,
                }
            } else {
                None
            };
            let scope = entry
                .metadata
                .get("scope")
                .and_then(Value::as_str)
                .and_then(|value| value.parse().ok())
                .unwrap_or_default();
            Some(IndexRow {
                entry_id,
                path: relative.to_string(),
                line: entry.start_line as u64,
                tier,
                scope,
                memory_kind: tier.memory_kind(),
                owner_user_id: owner_user_id.clone(),
                created_at: entry
                    .metadata
                    .get("created_at")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                content: entry.content,
                metadata: entry.metadata.clone(),
                pref_key: (tier == byrag_types::Tier::Preferences)
                    .then(|| {
                        entry
                            .metadata
                            .get("key")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    })
                    .flatten(),
                logical_key: {
                    let mut logical_meta = entry.metadata.clone();
                    match &owner_user_id {
                        Some(owner) => {
                            logical_meta.insert("user_id".into(), Value::String(owner.clone()));
                        }
                        None => {
                            logical_meta.remove("user_id");
                        }
                    }
                    logical_key_for(tier, &logical_meta)
                },
            })
        })
        .collect()
}

/// Write one entry end to end (plan + persist) under the workspace write lock.
pub async fn write_entry(
    state: Arc<WorkspaceState>,
    plan: WritePlan,
    tenant_id: String,
    workspace_id: String,
) -> ApiResult<WriteResponse> {
    let prepared = prepare_write(plan);
    let guard = WorkspaceRegistry::lock_for_write(&state).await;
    let response = blocking_index(None, move || {
        let _guard = guard;
        persist_entry(&state, &prepared, &tenant_id, &workspace_id)
    })
    .await?;
    Ok(response)
}

/// Remove entries from disk and index, returning the removed entry ids.
///
/// Runs under the workspace write lock. A missing file is not an error: it is
/// treated as "nothing to delete", and any leftover index rows for it are dropped.
pub async fn delete_matching(
    state: Arc<WorkspaceState>,
    relative: String,
    ids: Vec<String>,
) -> ApiResult<Vec<String>> {
    let guard = WorkspaceRegistry::lock_for_write(&state).await;
    blocking_index(None, move || {
        let _guard = guard;
        let absolute = match WorkspaceRegistry::resolve_existing(&state, &relative) {
            Ok(absolute) => absolute,
            Err(error) if error.code == 404 => {
                state.index.delete_path(&relative).map_err(ApiError::from)?;
                return Ok(Vec::new());
            }
            Err(error) => return Err(error),
        };
        let (removed, remaining) = storage::compact_entries(&absolute, &ids)?;
        let (rows, line_count, byte_len) = match &remaining {
            Some(text) => (
                rows_from_markdown(&relative, text),
                byrag_types::count_lines(text) as u64,
                text.len() as u64,
            ),
            None => (Vec::new(), 0, 0),
        };
        state
            .index
            .replace_path(&relative, &rows)
            .map_err(ApiError::from)?;
        state
            .index
            .set_file_state(&relative, line_count, byte_len)
            .map_err(ApiError::from)?;
        Ok(removed)
    })
    .await
}

/// Rebuild the whole workspace index from the Markdown files.
pub fn rebuild(state: &WorkspaceState) -> ApiResult<u64> {
    let mut indexed = 0u64;
    let mut paths: Vec<String> = Vec::new();
    collect_markdown_files(&state.root, &state.root, &mut paths)?;

    state
        .index
        .with_writer(|tx| {
            tx.execute("DELETE FROM entries", [])?;
            tx.execute("DELETE FROM file_state", [])?;
            Ok(())
        })
        .map_err(ApiError::from)?;

    for relative in paths {
        let absolute = state.root.join(&relative);
        let text = match std::fs::read_to_string(&absolute) {
            Ok(text) => text,
            Err(_) => continue,
        };
        let rows = rows_from_markdown(&relative, &text);
        indexed += rows.len() as u64;
        state
            .index
            .replace_path(&relative, &rows)
            .map_err(ApiError::from)?;
        state
            .index
            .set_file_state(
                &relative,
                byrag_types::count_lines(&text) as u64,
                text.len() as u64,
            )
            .map_err(ApiError::from)?;
    }
    Ok(indexed)
}

fn collect_markdown_files(root: &Path, current: &Path, out: &mut Vec<String>) -> ApiResult<()> {
    let entries = std::fs::read_dir(current).map_err(|error| {
        tracing::error!(error = %error, "failed to scan workspace");
        ApiError::internal("Storage I/O error")
    })?;
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name == ".index" {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            collect_markdown_files(root, &path, out)?;
        } else if name.to_ascii_lowercase().ends_with(".md") {
            if let Ok(relative) = path.strip_prefix(root) {
                out.push(relative.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out.sort();
    Ok(())
}

#[cfg(test)]
mod tests;
