//! `POST /v1/memory/get` and `POST /v1/memory/delete_by_path`.
//!
//! `get` returns a Markdown file (optionally a line window). Files under a
//! private tier are readable only by the owner of **every** entry in the file
//! (or an admin/owner role). `delete_by_path` compacts the file and the index
//! under the same isolation rules.

use std::sync::Arc;

use byrag_types::{
    iter_entries, ApiError, ApiResult, DeleteByPathRequest, GetRequest, GetResponse, Tier,
};
use serde_json::Value;

use crate::actor::{normalize_pref_key, Actor};
use crate::index::IndexRow;
use crate::persist::delete_matching;
use crate::workspace::{blocking_index, WorkspaceRegistry, WorkspaceState};

/// Default number of lines returned when only `start_line` is given.
pub const DEFAULT_MAX_LINES: i64 = 200;
/// Upper bound for `max_lines`.
pub const MAX_MAX_LINES: i64 = 10_000;

/// Read one workspace file.
pub async fn get_memory(
    state: Arc<WorkspaceState>,
    request: &GetRequest,
    actor: &Actor,
) -> ApiResult<GetResponse> {
    let normalized = byrag_types::paths::normalize_relative_path(&request.path)?;
    let relative = crate::path_id::canonical_private_path(&normalized)?;
    let start_line = request.start_line.unwrap_or(1);
    let max_lines = request
        .max_lines
        .unwrap_or(DEFAULT_MAX_LINES)
        .min(MAX_MAX_LINES);
    if start_line <= 0 || max_lines <= 0 {
        return Err(ApiError::unprocessable("Invalid start_line/max_lines"));
    }

    let permit = state.index.reader_permit().await;
    let path = relative.clone();
    let lookup_state = state.clone();
    let text = blocking_index(Some(permit), move || {
        let absolute = WorkspaceRegistry::resolve_existing(&lookup_state, &path)?;
        std::fs::read_to_string(&absolute).map_err(|error| {
            if error.kind() == std::io::ErrorKind::NotFound {
                ApiError::not_found("Not found")
            } else {
                tracing::error!(error = %error, "failed to read workspace file");
                ApiError::internal("Storage I/O error")
            }
        })
    })
    .await?;

    ensure_file_readable(&relative, &text, actor)?;

    let windowed = request.start_line.is_some() || request.max_lines.is_some();
    let content = if windowed {
        let start = usize::try_from(start_line).unwrap_or(1).max(1);
        let count = usize::try_from(max_lines).unwrap_or(0);
        text.split('\n')
            .skip(start - 1)
            .take(count)
            .collect::<Vec<_>>()
            .join("\n")
            .trim_end_matches('\r')
            .to_string()
    } else {
        text
    };

    Ok(GetResponse {
        path: relative,
        content,
    })
}

/// A file under a private tier must be owned end-to-end by the caller.
fn ensure_file_readable(relative: &str, text: &str, actor: &Actor) -> ApiResult<()> {
    let tier = tier_of_path(relative);
    let private_path = tier.is_private() || relative.starts_with("wm/");
    if !private_path || actor.is_privileged() {
        return Ok(());
    }
    let entries = iter_entries(text);
    let Some(actor_id) = actor.user_id.as_deref() else {
        return Err(ApiError::forbidden("memory user scope denied"));
    };
    if entries.is_empty() {
        return Err(ApiError::forbidden("memory user scope denied"));
    }
    let all_mine = entries.iter().all(|entry| {
        entry
            .metadata
            .get("user_id")
            .and_then(Value::as_str)
            .map(str::trim)
            == Some(actor_id)
    });
    if all_mine {
        Ok(())
    } else {
        Err(ApiError::forbidden("memory user scope denied"))
    }
}

/// Tier implied by the first path segment (`stm/…` -> `stm`).
pub fn tier_of_path(relative: &str) -> Tier {
    relative
        .split('/')
        .next()
        .unwrap_or_default()
        .parse()
        .unwrap_or(Tier::Semantic)
}

/// What a delete removed.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Deleted {
    /// Number of entries removed from the Markdown file and the index.
    pub count: u64,
    /// Ids of the removed entries (so the vector backend can drop them too).
    pub entry_ids: Vec<String>,
}

/// Delete entries by path and/or entry id.
pub async fn delete_by_path(
    state: Arc<WorkspaceState>,
    request: &DeleteByPathRequest,
    actor: &Actor,
) -> ApiResult<Deleted> {
    delete_entries(state, request, actor, None).await
}

/// Delete entries selected by path, entry id and/or preference key.
///
/// `key` is the AMF `DeleteRequest.key` selector: when given, only the entries
/// of `path` whose preference key matches (whitespace-normalized) are removed,
/// never the whole file. `key` alone (without `path`) selects nothing and is a
/// `400`, because a key is only unique within one owner's preference file.
pub async fn delete_entries(
    state: Arc<WorkspaceState>,
    request: &DeleteByPathRequest,
    actor: &Actor,
    key: Option<&str>,
) -> ApiResult<Deleted> {
    let relative = request
        .path
        .as_deref()
        .map(byrag_types::paths::normalize_relative_path)
        .transpose()?
        .map(|normalized| crate::path_id::canonical_private_path(&normalized))
        .transpose()?;
    let entry_id = request
        .entry_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    let key = key
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(normalize_pref_key);

    if key.is_some() && relative.is_none() {
        return Err(ApiError::bad_request("delete by key requires path"));
    }

    match (relative, entry_id) {
        (Some(relative), Some(entry_id)) => {
            let permit = state.index.reader_permit().await;
            let path = relative.clone();
            let lookup_state = state.clone();
            let rows = blocking_index(Some(permit), move || {
                lookup_state.index.entries_for_path(&path)
            })
            .await?;
            let row = rows
                .iter()
                .find(|row| row.entry_id == entry_id)
                .ok_or_else(|| ApiError::not_found("Not found"))?;
            ensure_can_mutate_row(actor, row)?;
            if let Some(key) = &key {
                if row.pref_key.as_deref() != Some(key.as_str()) {
                    return Err(ApiError::not_found("Not found"));
                }
            }
            let removed = delete_matching(state, relative, vec![entry_id]).await?;
            Ok(Deleted::from(removed))
        }
        (Some(relative), None) => {
            let permit = state.index.reader_permit().await;
            let path = relative.clone();
            let lookup_state = state.clone();
            let rows = blocking_index(Some(permit), move || {
                lookup_state.index.entries_for_path(&path)
            })
            .await?;
            for row in &rows {
                ensure_can_mutate_row(actor, row)?;
            }
            let ids: Vec<String> = match &key {
                Some(key) => rows
                    .iter()
                    .filter(|row| row.pref_key.as_deref() == Some(key.as_str()))
                    .map(|row| row.entry_id.clone())
                    .collect(),
                None => rows.iter().map(|row| row.entry_id.clone()).collect(),
            };
            // With nothing indexed the call still clears any leftover file / rows.
            let removed = delete_matching(state, relative, ids).await?;
            Ok(Deleted::from(removed))
        }
        (None, Some(entry_id)) => {
            let permit = state.index.reader_permit().await;
            let id = entry_id.clone();
            let lookup_state = state.clone();
            let row = blocking_index(Some(permit), move || lookup_state.index.entry_by_id(&id))
                .await?
                .ok_or_else(|| ApiError::not_found("Not found"))?;
            ensure_can_mutate_row(actor, &row)?;
            let removed = delete_matching(state, row.path, vec![entry_id]).await?;
            Ok(Deleted::from(removed))
        }
        (None, None) => Err(ApiError::bad_request(
            "delete_by_path requires path or entry_id",
        )),
    }
}

impl From<Vec<String>> for Deleted {
    fn from(entry_ids: Vec<String>) -> Self {
        Self {
            count: entry_ids.len() as u64,
            entry_ids,
        }
    }
}

fn ensure_can_mutate_row(actor: &Actor, row: &IndexRow) -> ApiResult<()> {
    if actor.can_read(row.tier, row.owner_user_id.as_deref()) {
        Ok(())
    } else {
        Err(ApiError::forbidden("memory user scope denied"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MemoryConfig, TenantAllowList};
    use crate::persist::{persist_entry, prepare_write};
    use crate::write::{WriteMode, WritePlan};
    use byrag_types::{Metadata, Scope};

    fn state(root: &std::path::Path) -> Arc<WorkspaceState> {
        let config = MemoryConfig::new(root, Some("k".into()), TenantAllowList::parse("*"));
        WorkspaceRegistry::new()
            .get_or_open(&config, "t1", "w1")
            .unwrap()
    }

    fn write(
        state: &WorkspaceState,
        tier: Tier,
        path: &str,
        owner: Option<&str>,
        content: &str,
    ) -> String {
        let mut metadata = Metadata::new();
        if let Some(owner) = owner {
            metadata.insert("user_id".into(), Value::String(owner.into()));
        }
        let plan = WritePlan {
            tier,
            scope: Scope::Project,
            path: path.to_string(),
            content: content.to_string(),
            metadata,
            mode: WriteMode::Append,
            owner: owner.map(str::to_string),
            pref_key: None,
            logical_key: None,
            ttl_s: None,
            expires_at: None,
            supersedes: Vec::new(),
            auto_supersede: false,
        };
        persist_entry(state, &prepare_write(plan), "t1", "w1")
            .unwrap()
            .entry_id
    }

    fn get_request(path: &str, user: &str) -> GetRequest {
        GetRequest {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            path: path.into(),
            start_line: None,
            max_lines: None,
            actor_user_id: Some(user.into()),
            actor_role: None,
        }
    }

    fn delete_request(
        path: Option<&str>,
        entry_id: Option<&str>,
        user: &str,
    ) -> DeleteByPathRequest {
        DeleteByPathRequest {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            path: path.map(str::to_string),
            entry_id: entry_id.map(str::to_string),
            actor_user_id: Some(user.into()),
            actor_role: None,
        }
    }

    #[tokio::test]
    async fn get_returns_content_and_line_windows() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(&state, Tier::Semantic, "memory/x.md", None, "alpha");
        write(&state, Tier::Semantic, "memory/x.md", None, "beta");

        let full = get_memory(
            state.clone(),
            &get_request("memory/x.md", "alice"),
            &Actor::new(Some("alice"), None),
        )
        .await
        .unwrap();
        assert_eq!(full.path, "memory/x.md");
        assert!(full.content.starts_with("<!-- am:entry {"));
        assert!(full.content.contains("alpha"));
        assert!(full.content.contains("beta"));

        let mut window = get_request("memory/x.md", "alice");
        window.start_line = Some(2);
        window.max_lines = Some(1);
        let lines = get_memory(state.clone(), &window, &Actor::new(Some("alice"), None))
            .await
            .unwrap();
        assert_eq!(lines.content, "alpha");
        assert!(!lines.content.contains("beta"));
    }

    #[tokio::test]
    async fn get_rejects_traversal_and_missing_files() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let actor = Actor::new(Some("alice"), None);

        for bad in [
            "../escape.md",
            "/etc/passwd",
            "memory/../../x.md",
            "x.txt",
            "",
        ] {
            let error = get_memory(state.clone(), &get_request(bad, "alice"), &actor)
                .await
                .unwrap_err();
            assert_eq!(error.code, 422, "{bad:?}");
        }
        let missing = get_memory(state, &get_request("memory/none.md", "alice"), &actor)
            .await
            .unwrap_err();
        assert_eq!(missing.code, 404);
    }

    #[tokio::test]
    async fn private_files_are_owner_only() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(
            &state,
            Tier::Stm,
            "stm/alice/c1.md",
            Some("alice"),
            "alice note",
        );

        let owner = Actor::new(Some("alice"), None);
        let other = Actor::new(Some("bob"), None);
        let admin = Actor::new(Some("root"), Some("admin"));

        assert!(get_memory(
            state.clone(),
            &get_request("stm/alice/c1.md", "alice"),
            &owner
        )
        .await
        .is_ok());
        assert_eq!(
            get_memory(
                state.clone(),
                &get_request("stm/alice/c1.md", "bob"),
                &other
            )
            .await
            .unwrap_err()
            .code,
            403
        );
        assert_eq!(
            get_memory(
                state.clone(),
                &get_request("stm/alice/c1.md", "bob"),
                &Actor::anonymous()
            )
            .await
            .unwrap_err()
            .code,
            403
        );
        assert!(
            get_memory(state, &get_request("stm/alice/c1.md", "root"), &admin)
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn delete_by_path_removes_every_entry_and_compacts() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(&state, Tier::Semantic, "memory/x.md", None, "alpha");
        write(&state, Tier::Semantic, "memory/x.md", None, "beta");
        write(&state, Tier::Semantic, "memory/y.md", None, "gamma");

        let deleted = delete_by_path(
            state.clone(),
            &delete_request(Some("memory/x.md"), None, "alice"),
            &Actor::new(Some("alice"), None),
        )
        .await
        .unwrap();
        assert_eq!(deleted.count, 2);
        assert_eq!(deleted.entry_ids.len(), 2);
        assert!(!state.root.join("memory/x.md").exists());
        assert_eq!(state.index.count_entries().unwrap(), 1);

        let missing = delete_by_path(
            state.clone(),
            &delete_request(Some("memory/none.md"), None, "alice"),
            &Actor::new(Some("alice"), None),
        )
        .await
        .unwrap();
        assert_eq!(missing.count, 0);
        assert!(missing.entry_ids.is_empty());
    }

    #[tokio::test]
    async fn delete_by_entry_id_respects_ownership() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let alice_id = write(
            &state,
            Tier::Stm,
            "stm/alice/c1.md",
            Some("alice"),
            "alice note",
        );
        let shared_id = write(&state, Tier::Semantic, "memory/x.md", None, "shared");

        let bob = Actor::new(Some("bob"), None);
        let denied = delete_by_path(
            state.clone(),
            &delete_request(Some("stm/alice/c1.md"), Some(&alice_id), "bob"),
            &bob,
        )
        .await
        .unwrap_err();
        assert_eq!(denied.code, 403);

        let removed = delete_by_path(
            state.clone(),
            &delete_request(None, Some(&shared_id), "bob"),
            &bob,
        )
        .await
        .unwrap();
        assert_eq!(removed.count, 1);
        assert_eq!(removed.entry_ids, vec![shared_id.clone()]);
        assert!(state.index.entry_by_id(&shared_id).unwrap().is_none());
        assert!(state.index.entry_by_id(&alice_id).unwrap().is_some());

        let not_found = delete_by_path(
            state.clone(),
            &delete_request(None, Some("nope"), "bob"),
            &bob,
        )
        .await
        .unwrap_err();
        assert_eq!(not_found.code, 404);

        let owner_removed = delete_by_path(
            state,
            &delete_request(None, Some(&alice_id), "alice"),
            &Actor::new(Some("alice"), None),
        )
        .await
        .unwrap();
        assert_eq!(owner_removed.count, 1);
        assert_eq!(owner_removed.entry_ids, vec![alice_id]);
    }

    #[tokio::test]
    async fn delete_requires_a_target_and_rejects_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let actor = Actor::new(Some("alice"), None);

        let error = delete_by_path(state.clone(), &delete_request(None, None, "alice"), &actor)
            .await
            .unwrap_err();
        assert_eq!(error.code, 400);

        let error = delete_by_path(
            state,
            &delete_request(Some("../escape.md"), None, "alice"),
            &actor,
        )
        .await
        .unwrap_err();
        assert_eq!(error.code, 422);
    }

    #[test]
    fn tier_of_path_reads_the_first_segment() {
        assert_eq!(tier_of_path("stm/alice/c1.md"), Tier::Stm);
        assert_eq!(tier_of_path("preferences/alice.md"), Tier::Preferences);
        assert_eq!(tier_of_path("memory/2026-01-01.md"), Tier::Semantic);
        // Removed memory tiers fall back to Semantic label (never used for writes).
        assert_eq!(tier_of_path("wm/alice/t1.md"), Tier::Semantic);
        assert_eq!(tier_of_path("graph/relations/x.md"), Tier::Semantic);
        assert_eq!(tier_of_path("other/x.md"), Tier::Semantic);
    }
}
