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
//!
//! Compaction (`delete_by_path`), explicit `supersedes` marking and full rebuilds
//! re-read the affected file(s).

use std::path::Path;
use std::sync::Arc;

use byrag_types::{
    format_entry, iso_str_to_z, iter_entries, now_z_iso, ApiError, ApiResult, Tier, WriteResponse,
};
use serde_json::Value;
use uuid::Uuid;

use crate::actor::Actor;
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
    // as `entry_id`, so it cannot hijack another entry's SQLite row.
    let entry_id = Uuid::new_v4().simple().to_string();
    let now = now_z_iso();
    let created_at = plan
        .metadata
        .get("created_at")
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|value| !value.is_empty())
        .map(|raw| iso_str_to_z(&raw).unwrap_or(raw))
        .unwrap_or_else(|| now.clone());

    let mut metadata = plan.metadata.clone();
    metadata.insert("id".to_string(), Value::String(entry_id.clone()));
    metadata.insert("created_at".to_string(), Value::String(created_at.clone()));
    if plan.tier != Tier::Preferences {
        metadata.insert("recorded_at".to_string(), Value::String(created_at.clone()));
    }
    // Expiry: an explicit `expires_at` already set on metadata wins; otherwise
    // derive from `ttl_s` relative to `recorded_at`.
    let has_explicit_expiry = metadata
        .get("expires_at")
        .and_then(|v| {
            byrag_types::parse_timestamp_value(v, "expires_at")
                .ok()
                .flatten()
        })
        .is_some();
    if !has_explicit_expiry {
        if let Some(ttl_s) = plan.ttl_s {
            let recorded_at = metadata
                .get("recorded_at")
                .and_then(Value::as_str)
                .unwrap_or(&created_at)
                .to_owned();
            crate::write::apply_relative_ttl(&mut metadata, &recorded_at, ttl_s);
        } else if plan.expires_at.is_some() {
            // Already inserted by planner when explicit.
        } else {
            metadata.insert("expires_at".to_string(), Value::Null);
            metadata.remove("expires_at_s");
        }
    } else if let Some((_, epoch)) = metadata
        .get("expires_at")
        .and_then(|v| {
            byrag_types::parse_timestamp_value(v, "expires_at")
                .ok()
                .flatten()
        })
        .map(|dt| (dt, dt.timestamp()))
    {
        metadata.insert("expires_at_s".to_string(), Value::from(epoch as f64));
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
    } else if plan.tier != Tier::Semantic {
        // Non-semantic shared context: drop spoofed attribution. `semantic`
        // keeps `user_id` strictly as provenance metadata (never private).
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
                superseded: Vec::new(),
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
                superseded: Vec::new(),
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
            // Skip legacy entries whose recorded tier is no longer supported
            // (`wm` / `graph` Markdown files on disk are never re-indexed into recall).
            if let Some(raw_tier) = entry.metadata.get("tier").and_then(Value::as_str) {
                if raw_tier.parse::<byrag_types::Tier>().is_err() {
                    return None;
                }
            }
            // Tier and owner come from the storage path first: an entry under a
            // private tier directory (`stm/`, `preferences/`) can never be
            // made shared by a forged `metadata.tier` header in an external file.
            let first_seg = relative.split('/').next().unwrap_or_default();
            if first_seg == "wm" || first_seg == "graph" {
                return None;
            }
            let path_tier = first_seg.parse::<byrag_types::Tier>().ok();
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
///
/// Also:
/// * preserves the original `created_at` of a `preferences` `(owner, key)` across upserts;
/// * validates `plan.supersedes` target visibility BEFORE any mutation (a private
///   target owned by another non-privileged actor is `403`; unknown ids are ignored)
///   and marks authorized targets with `metadata.superseded_by` on disk and index
///   atomically inside the same write lock.
pub async fn write_entry(
    state: Arc<WorkspaceState>,
    mut plan: WritePlan,
    tenant_id: String,
    workspace_id: String,
    actor: &Actor,
) -> ApiResult<WriteResponse> {
    let guard = WorkspaceRegistry::lock_for_write(&state).await;
    let (state_for_work, tenant_for_work, workspace_for_work, actor_for_work) = (
        state.clone(),
        tenant_id.clone(),
        workspace_id.clone(),
        actor.clone(),
    );
    blocking_index(None, move || -> ApiResult<WriteResponse> {
        let _guard = guard;
        if plan.tier == Tier::Preferences {
            let old = state_for_work
                .index
                .entries_for_path(&plan.path)?
                .into_iter()
                .find(|row| row.logical_key == plan.logical_key && row.logical_key.is_some());
            if let Some(expected) = plan
                .metadata
                .get("expected_revision_id")
                .and_then(Value::as_str)
            {
                if old.as_ref().map(|r| {
                    r.metadata
                        .get("revision_id")
                        .and_then(Value::as_str)
                        .unwrap_or(&r.entry_id)
                }) != Some(expected)
                {
                    return Err(ApiError::new(
                        409,
                        "Preference changed. Reload before editing.",
                    ));
                }
            }
            if let Some(iso) = old.as_ref().and_then(|r| iso_str_to_z(&r.created_at)) {
                plan.metadata
                    .insert("created_at".into(), Value::String(iso));
            }
            crate::lifecycle::carry_preference_versions(
                &mut plan.metadata,
                old.as_ref().map(|r| &r.metadata),
            );
        }
        let prepared = prepare_write(plan);
        let auto_ids = if prepared.plan.auto_supersede && prepared.plan.tier == Tier::Semantic {
            find_auto_supersede_candidates(&state_for_work, &prepared.plan.metadata)?
        } else {
            Vec::new()
        };
        let mut all_targets = prepared.plan.supersedes.clone();
        for id in &auto_ids {
            if !all_targets.contains(id) {
                all_targets.push(id.clone());
            }
        }
        if !all_targets.is_empty() {
            verify_supersede_targets(&state_for_work, &all_targets, &actor_for_work)?;
        }
        if let Some(expected) = prepared
            .plan
            .metadata
            .get("expected_entry_id")
            .and_then(Value::as_str)
        {
            if !all_targets.iter().any(|t| t == expected)
                || state_for_work
                    .index
                    .entry_by_id(expected)
                    .map_err(ApiError::from)?
                    .is_none()
            {
                return Err(ApiError::new(
                    409,
                    "The version being edited no longer exists",
                ));
            }
        }
        let mut response = persist_entry(
            &state_for_work,
            &prepared,
            &tenant_for_work,
            &workspace_for_work,
        )?;
        if !all_targets.is_empty() {
            let marked = mark_superseded_entries(
                &state_for_work,
                &all_targets,
                &prepared.entry_id,
                &prepared.plan.metadata,
                &tenant_for_work,
                &workspace_for_work,
            )?;
            response.superseded = marked;
        }
        Ok(response)
    })
    .await
}

/// Find non-superseded `semantic` entries in the same workspace that share
/// `(relationship.subject, relationship.relation)` with a **different**
/// `relationship.object` (case-insensitive subject/object comparison). Only
/// called for single-valued relations.
fn find_auto_supersede_candidates(
    state: &WorkspaceState,
    new_metadata: &byrag_types::Metadata,
) -> ApiResult<Vec<String>> {
    let rel = byrag_types::stored_relationship(new_metadata);
    let Some(rel_obj) = rel.as_object() else {
        return Ok(Vec::new());
    };
    let subject = rel_obj.get("subject").and_then(Value::as_str).unwrap_or("");
    let relation = rel_obj
        .get("relation")
        .and_then(Value::as_str)
        .unwrap_or("");
    let object = rel_obj.get("object").and_then(Value::as_str).unwrap_or("");
    if subject.is_empty()
        || object.is_empty()
        || !byrag_types::SINGLE_VALUED_RELATIONS.contains(&relation)
    {
        return Ok(Vec::new());
    }

    let rows = state
        .index
        .entries_with_path_prefix("memory/")
        .map_err(ApiError::from)?;
    let now_ms = crate::lifecycle::now_millis();
    let mut out = Vec::new();
    for row in rows {
        if row.tier != Tier::Semantic || !crate::persist::is_supported_row(&row) {
            continue;
        }
        if crate::lifecycle::is_superseded(&row.metadata)
            || crate::lifecycle::is_expired_at(&row.metadata, now_ms)
        {
            continue;
        }
        let old_rel = byrag_types::stored_relationship(&row.metadata);
        let Some(old_obj) = old_rel.as_object() else {
            continue;
        };
        let old_subj = old_obj.get("subject").and_then(Value::as_str).unwrap_or("");
        let old_rel_name = old_obj
            .get("relation")
            .and_then(Value::as_str)
            .unwrap_or("");
        let old_object = old_obj.get("object").and_then(Value::as_str).unwrap_or("");
        if old_subj.eq_ignore_ascii_case(subject)
            && old_rel_name == relation
            && !old_object.eq_ignore_ascii_case(object)
        {
            out.push(row.entry_id);
        }
    }
    Ok(out)
}

/// Reject before any write if a `supersedes` target is a private entry the
/// caller could not read. Unknown ids are ignored (idempotent supersedes).
fn verify_supersede_targets(
    state: &WorkspaceState,
    target_ids: &[String],
    actor: &Actor,
) -> ApiResult<()> {
    for id in target_ids {
        let row = state.index.entry_by_id(id).map_err(ApiError::from)?;
        if let Some(row) = row {
            if !is_supported_row(&row) {
                continue;
            }
            if row.tier.is_private() && !actor.can_read(row.tier, row.owner_user_id.as_deref()) {
                return Err(ApiError::forbidden(
                    "cannot supersede another user's private memory entry",
                ));
            }
            if crate::lifecycle::is_superseded(&row.metadata) {
                return Err(ApiError::new(
                    409,
                    "This memory was already revised. Reload the current version.",
                ));
            }
        }
    }
    Ok(())
}

/// Stamp `metadata.superseded_by = new_entry_id` on each target's Markdown
/// header line (in place, preserving every line number) and re-index its path.
fn mark_superseded_entries(
    state: &WorkspaceState,
    target_ids: &[String],
    new_entry_id: &str,
    replacement: &byrag_types::Metadata,
    tenant_id: &str,
    workspace_id: &str,
) -> ApiResult<Vec<String>> {
    let mut by_path: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for id in target_ids {
        let Some(row) = state.index.entry_by_id(id).map_err(ApiError::from)? else {
            continue;
        };
        if !is_supported_row(&row) {
            continue;
        }
        by_path.entry(row.path).or_default().push(id.clone());
    }

    let mut marked_ids = Vec::new();
    for (relative, ids) in by_path {
        let absolute = match WorkspaceRegistry::resolve_existing(state, &relative) {
            Ok(path) => path,
            Err(error) if error.code == 404 => continue,
            Err(error) => return Err(error),
        };
        let text = std::fs::read_to_string(&absolute)
            .map_err(|_| ApiError::internal("Storage I/O error"))?;
        let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
        let mut changed = false;
        for line in lines.iter_mut() {
            if let Some(mut meta) = byrag_types::parse_entry_header(line) {
                let id_opt = meta.get("id").and_then(Value::as_str).map(str::to_string);
                let matches = id_opt.as_ref().is_some_and(|id| {
                    ids.iter().any(|target| target == id) && !marked_ids.contains(id)
                }) && meta
                    .get("workspace_id")
                    .and_then(Value::as_str)
                    .map(|ws| ws == workspace_id)
                    .unwrap_or(true)
                    && meta
                        .get("tenant_id")
                        .and_then(Value::as_str)
                        .map(|t| t == tenant_id)
                        .unwrap_or(true);
                if matches {
                    meta.insert(
                        "superseded_by".to_string(),
                        Value::String(new_entry_id.to_string()),
                    );
                    for (field, key) in [
                        ("superseded_at", "recorded_at"),
                        ("superseded_from", "valid_from"),
                    ] {
                        meta.insert(
                            field.to_string(),
                            replacement.get(key).cloned().unwrap_or(Value::Null),
                        );
                    }
                    let rendered = format_entry(&meta, "");
                    if let Some(header) = rendered.split('\n').next() {
                        *line = header.to_string();
                        changed = true;
                        if let Some(id) = id_opt {
                            marked_ids.push(id);
                        }
                    }
                }
            }
        }
        if changed {
            while lines.last().is_some_and(|l| l.is_empty()) {
                lines.pop();
            }
            let mut rendered = lines.join("\n");
            rendered.push('\n');
            storage::write_atomic(&absolute, &rendered)?;
            let rows = rows_from_markdown(&relative, &rendered);
            state
                .index
                .replace_path(&relative, &rows)
                .map_err(ApiError::from)?;
            state
                .index
                .set_file_state(
                    &relative,
                    byrag_types::count_lines(&rendered) as u64,
                    rendered.len() as u64,
                )
                .map_err(ApiError::from)?;
        }
    }
    // Preserve deterministic target order in reported list.
    Ok(target_ids
        .iter()
        .filter(|id| marked_ids.contains(id))
        .cloned()
        .collect())
}

/// `true` when a row belongs to one of the three supported memory tiers (never
/// a legacy `wm`/`graph` path or metadata label).
pub fn is_supported_row(row: &IndexRow) -> bool {
    let first = row.path.split('/').next().unwrap_or_default();
    if first == "wm" || first == "graph" {
        return false;
    }
    if let Some(raw) = row.metadata.get("tier").and_then(Value::as_str) {
        if !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "preferences" | "semantic" | "stm"
        ) {
            return false;
        }
    }
    true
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
