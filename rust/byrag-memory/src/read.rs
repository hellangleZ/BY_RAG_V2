//! `POST /v1/memory/read`: tier-shaped reads of stored memory.
//!
//! * `preferences` — `{key: value}` native JSON map for the owner, or a single
//!   native JSON value when `key` is given (`null` when absent).
//! * `stm` — array of canonical 14-key STM items in chronological order (oldest
//!   → newest, default limit 15 of the most recent items after filtering).
//! * `semantic` — `422` (`"semantic memories are read through search"`).
//! * `wm` / `graph` — `422` (`"Unsupported tier: ..."`, removed memory tiers).
//!
//! All reads filter TTL-expired entries and (unless `include_superseded` is
//! `true`) superseded entries, plus optional `as_of` (record time) and `valid_at`
//! (event/valid time) point-in-time filters. Private tiers (`preferences`, `stm`)
//! are visible only to their owner (or an admin/owner role).

use std::sync::Arc;

use byrag_types::{ApiError, ApiResult, ReadData, ReadRequest, Tier};
use serde_json::{Map, Value};

use crate::actor::{normalize_pref_key, Actor};
use crate::index::IndexRow;
use crate::lifecycle::{overfetch_limit, LifecycleFilter};
use crate::workspace::{blocking_index, WorkspaceState};

/// Default number of `stm` items returned.
pub const DEFAULT_STM_LIMIT: i64 = 15;
/// Default number of preference keys returned.
pub const DEFAULT_PREF_LIMIT: i64 = 50;

/// Read one tier.
#[allow(clippy::too_many_arguments)]
pub async fn read_memory(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    vector: &Arc<dyn byrag_types::VectorRecall>,
    snippet_chars: usize,
    tenant_id: &str,
    workspace_id: &str,
) -> ApiResult<ReadData> {
    let _ = (vector, snippet_chars, tenant_id, workspace_id);
    read_memory_primed(state, request, actor, None).await
}

/// [`read_memory`] (kept with `primed` parameter for API compatibility; the
/// remaining read lanes are lexical/index-only).
pub async fn read_memory_primed(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    primed: Option<&byrag_types::QueryVectors>,
) -> ApiResult<ReadData> {
    let _ = primed;
    crate::write::reject_removed_target(request.target.as_deref())?;
    let tier: Tier = match request.tier.trim().parse::<Tier>() {
        Ok(tier) => tier,
        Err(_) => {
            return Err(ApiError::unprocessable(format!(
                "Unsupported tier: {}",
                request.tier.trim()
            )))
        }
    };

    let lifecycle = LifecycleFilter::from_request(
        request.include_superseded,
        request.as_of.as_ref(),
        request.valid_at.as_ref(),
    )?;

    match tier {
        Tier::Semantic => Err(ApiError::unprocessable(
            "semantic memories are read through search",
        )),
        Tier::Preferences => read_preferences(state, request, actor, &lifecycle).await,
        Tier::Stm => read_stm(state, request, actor, &lifecycle).await,
    }
}

async fn read_preferences(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    lifecycle: &LifecycleFilter,
) -> ApiResult<ReadData> {
    let owner = actor.resolve_owner(request.user_id.as_deref(), false)?;
    let key = request
        .key
        .as_deref()
        .map(normalize_pref_key)
        .filter(|key| !key.is_empty());
    let limit = request
        .limit
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_PREF_LIMIT) as usize;

    let permit = state.index.reader_permit().await;
    let prefix = match &owner {
        Some(owner) => format!("preferences:{owner}:"),
        None => "preferences:".to_string(),
    };
    // Over-fetch candidates before post-filters so `as_of` / superseded / TTL
    // filters never under-fill the result map.
    let scan_cap = overfetch_limit(limit).max(500);
    let rows = blocking_index(Some(permit), move || {
        Ok::<_, crate::index::IndexError>(
            state
                .index
                .entries_with_logical_prefix(&prefix)?
                .into_iter()
                .rev()
                .take(scan_cap)
                .collect::<Vec<_>>(),
        )
    })
    .await?;

    let now_ms = crate::lifecycle::now_millis();
    let mut rows: Vec<IndexRow> = rows
        .into_iter()
        .filter(|row| actor.can_read(row.tier, row.owner_user_id.as_deref()))
        .filter_map(|mut row| {
            let selected = crate::lifecycle::preference_at(&row.metadata, lifecycle, now_ms)?;
            if !std::ptr::eq(&row.metadata, selected) {
                row.metadata = selected.clone();
            }
            Some(row)
        })
        .collect();
    // Restore chronological order so the newest matching version of a key wins.
    rows.reverse();

    if let Some(key) = key {
        let value = rows
            .iter()
            .rev()
            .find(|row| row.pref_key.as_deref() == Some(key.as_str()))
            .map(preference_value)
            .unwrap_or(Value::Null);
        return Ok(ReadData::Value(value));
    }

    // One file per owner and one entry per key, so each key appears once.
    let mut latest: Map<String, Value> = Map::new();
    for row in rows {
        if let Some(key) = &row.pref_key {
            let mut value = preference_value(&row);
            if request.include_provenance {
                let field = |k: &str| row.metadata.get(k);
                value = serde_json::json!({"key":key,"value":value,"entry_id":field("id").and_then(Value::as_str).unwrap_or(&row.entry_id),
                    "revision_id":field("revision_id"),"recorded_at":field("recorded_at"),
                    "valid_from":field("valid_from"),"valid_until":field("valid_until")});
            }
            latest.insert(key.clone(), value);
        }
    }
    if latest.len() > limit {
        let keys: Vec<String> = latest.keys().cloned().collect();
        let mut trimmed = Map::new();
        for key in keys
            .into_iter()
            .rev()
            .take(limit)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
        {
            if let Some(value) = latest.remove(&key) {
                trimmed.insert(key, value);
            }
        }
        latest = trimmed;
    }
    if request.include_provenance {
        return Ok(ReadData::Value(Value::Array(
            latest.into_iter().map(|(_, row)| row).collect(),
        )));
    }
    Ok(ReadData::Map(latest))
}

/// Stored preference value: return the stored JSON `value` verbatim so a string
/// like `"123"` stays `"123"` and a number `123` stays `123`.
fn preference_value(row: &IndexRow) -> Value {
    row.metadata.get("value").cloned().unwrap_or(Value::Null)
}

/// Read `stm` items for a conversation, chronological (oldest → newest).
///
/// `exclude_recent_turns = N` (`N > 0`, alias `skip_recent`):
/// 1. Candidates are first filtered for lifecycle (TTL, superseded, `as_of`,
///    `valid_at`) and sorted chronologically (`created_at`, then line append order).
/// 2. If any surviving entry carries numeric turn coverage (`covers_to_turn` or
///    numeric `round_id`), let `max_turn` be the maximum end-turn across all
///    surviving entries of this conversation. Keep only entries with an explicit
///    `covers_to_turn <= max_turn - N` — i.e. coverage ending strictly before the
///    excluded recent window `[max_turn - N + 1, max_turn]`. Entries that partially
///    overlap (e.g. `covers_to_turn = 12` when `max_turn - N = 9`) and entries
///    without numeric coverage are excluded, guaranteeing zero overlap with the
///    agent's last-N-turns raw history window.
/// 3. If no entry has numeric turn coverage, fallback to skipping the last
///    `min(N, len)` items by count.
/// 4. `limit` (default 15) then keeps the latest `limit` items, still ordered
///    oldest → newest.
async fn read_stm(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    lifecycle: &LifecycleFilter,
) -> ApiResult<ReadData> {
    let conversation_id = request
        .conversation_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::unprocessable("stm read requires conversation_id"))?;
    byrag_types::paths::validate_opaque_id(conversation_id, "conversation_id")?;
    let owner = actor.resolve_owner(request.user_id.as_deref(), false)?;
    let limit = request
        .limit
        .or(request.top_k)
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_STM_LIMIT) as usize;
    if let Some(exclude) = request.exclude_recent_turns {
        if exclude < 0 {
            return Err(ApiError::unprocessable(
                "exclude_recent_turns must be a non-negative integer",
            ));
        }
    }

    let permit = state.index.reader_permit().await;
    let conversation = conversation_id.to_string();
    let owner_dir = owner
        .as_deref()
        .map(|raw| crate::path_id::encode_dir_component(raw, "actor_user_id"))
        .transpose()?;
    let rows = blocking_index(Some(permit), move || {
        let rows = match &owner_dir {
            Some(owner_dir) => state
                .index
                .entries_for_path(&format!("stm/{owner_dir}/{conversation}.md"))?,
            None => state.index.entries_with_path_prefix("stm/")?,
        };
        Ok::<_, crate::index::IndexError>(
            rows.into_iter()
                .filter(|row| path_stem(row) == conversation.as_str())
                .collect::<Vec<_>>(),
        )
    })
    .await?;

    let now_ms = crate::lifecycle::now_millis();
    let mut filtered: Vec<IndexRow> = rows
        .into_iter()
        .filter(|row| row.tier == Tier::Stm)
        .filter(|row| actor.can_read(row.tier, row.owner_user_id.as_deref()))
        .filter(|row| lifecycle.allows(row, now_ms))
        .collect();

    // Deterministic chronological order (append order `line` breaks ties on
    // second-precision `created_at` within the same file).
    filtered.sort_by(|a, b| {
        a.created_at
            .cmp(&b.created_at)
            .then(a.path.cmp(&b.path))
            .then(a.line.cmp(&b.line))
    });

    let exclude_recent = request.exclude_recent_turns.unwrap_or(0).max(0) as usize;
    if exclude_recent > 0 {
        filtered = exclude_recent_stm_items(filtered, exclude_recent);
    }

    if filtered.len() > limit {
        filtered.drain(..filtered.len() - limit);
    }
    let items: Vec<Value> = filtered.iter().map(stm_item).collect();
    Ok(ReadData::List(items))
}

/// Apply the `exclude_recent_turns` rule to chronologically sorted STM rows.
pub fn exclude_recent_stm_items(rows: Vec<IndexRow>, exclude_recent: usize) -> Vec<IndexRow> {
    if exclude_recent == 0 || rows.is_empty() {
        return rows;
    }
    let end_turn = |row: &IndexRow| -> Option<i64> {
        let (_, to) = byrag_types::stm_turn_range(&row.metadata);
        to.filter(|t| *t >= 1)
    };
    let max_turn = rows.iter().filter_map(end_turn).max();
    match max_turn {
        Some(max_turn) => {
            let cutoff = max_turn - exclude_recent as i64;
            rows.into_iter()
                .filter(|row| end_turn(row).is_some_and(|end| end <= cutoff))
                .collect()
        }
        None => {
            let keep = rows.len().saturating_sub(exclude_recent);
            rows.into_iter().take(keep).collect()
        }
    }
}

/// File name of a row's path without the `.md` suffix (`stm/<owner>/<id>.md` -> `<id>`).
fn path_stem(row: &IndexRow) -> &str {
    row.path
        .rsplit('/')
        .next()
        .and_then(|name| name.strip_suffix(".md"))
        .unwrap_or_default()
}

/// One `stm` item: exact 14-key canonical STM object (same as `search.hits[].data`).
fn stm_item(row: &IndexRow) -> Value {
    byrag_types::canonical_stm_data(&row.metadata, &row.content, &row.created_at, &row.entry_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MemoryConfig, TenantAllowList};
    use crate::persist::{persist_entry, prepare_write};
    use crate::workspace::WorkspaceRegistry;
    use crate::write::{plan_write, WriteMode, WritePlan};
    use byrag_types::{Metadata, Scope, WriteRequest};

    fn state(root: &std::path::Path) -> Arc<WorkspaceState> {
        let config = MemoryConfig::new(root, Some("k".into()), TenantAllowList::parse("*"));
        WorkspaceRegistry::new()
            .get_or_open(&config, "t1", "w1")
            .unwrap()
    }

    fn read_request(tier: &str) -> ReadRequest {
        serde_json::from_value(serde_json::json!({
            "tenant_id": "t1", "workspace_id": "w1", "tier": tier
        }))
        .unwrap()
    }

    fn alice() -> Actor {
        Actor::new(Some("alice"), None)
    }

    async fn call(
        state: &Arc<WorkspaceState>,
        req: &ReadRequest,
        actor: &Actor,
    ) -> ApiResult<ReadData> {
        read_memory_primed(state.clone(), req, actor, None).await
    }

    #[tokio::test]
    async fn preferences_native_json_types_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let values = [
            ("num", serde_json::json!(123)),
            ("strnum", serde_json::json!("123")),
            ("boolv", serde_json::json!(true)),
            ("strbool", serde_json::json!("true")),
            ("obj", serde_json::json!({"a": 1})),
        ];
        for (key, value) in &values {
            let req: WriteRequest = serde_json::from_value(serde_json::json!({
                "tenant_id": "t1", "workspace_id": "w1", "tier": "preferences",
                "actor_user_id": "alice",
                "data": {"key": key, "value": value}
            }))
            .unwrap();
            let plan = plan_write(&req, &alice()).unwrap();
            persist_entry(&state, &prepare_write(plan), "t1", "w1").unwrap();
        }

        for (key, expected) in values {
            let mut req = read_request("preferences");
            req.key = Some(key.to_string());
            assert_eq!(
                call(&state, &req, &alice()).await.unwrap(),
                ReadData::Value(expected)
            );
        }
        match call(&state, &read_request("preferences"), &alice())
            .await
            .unwrap()
        {
            ReadData::Map(map) => {
                assert_eq!(map["num"], serde_json::json!(123));
                assert_eq!(map["strnum"], serde_json::json!("123"));
                assert_eq!(map["boolv"], serde_json::json!(true));
                assert_eq!(map["strbool"], serde_json::json!("true"));
            }
            other => panic!("unexpected {other:?}"),
        }

        // Bob cannot read Alice's preferences.
        let bob = Actor::new(Some("bob"), None);
        assert_eq!(
            call(&state, &read_request("preferences"), &bob)
                .await
                .unwrap(),
            ReadData::Map(Map::new())
        );
    }

    #[tokio::test]
    async fn removed_and_semantic_tiers_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        for tier in ["wm", "graph", "WM", "Graph"] {
            let err = call(&state, &read_request(tier), &alice())
                .await
                .unwrap_err();
            assert_eq!(err.code, 422);
            assert!(err.message.contains("Unsupported tier"));
        }
        let err = call(&state, &read_request("semantic"), &alice())
            .await
            .unwrap_err();
        assert_eq!(err.code, 422);
        assert!(err.message.contains("read through search"));
    }

    #[tokio::test]
    async fn stm_canonical_14_keys_chronological_order_and_exclude_recent_turns() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let ranges = [(1, 3), (4, 6), (7, 9), (10, 12)];
        for (i, (from, to)) in ranges.into_iter().enumerate() {
            let req: WriteRequest = serde_json::from_value(serde_json::json!({
                "tenant_id": "t1", "workspace_id": "w1", "tier": "stm",
                "actor_user_id": "alice", "conversation_id": "c1",
                "data": {
                    "summary": format!("summary {}..{}", from, to),
                    "covers_from_turn": from,
                    "covers_to_turn": to,
                    "key_points": [format!("kp{i}")]
                }
            }))
            .unwrap();
            let plan = plan_write(&req, &alice()).unwrap();
            persist_entry(&state, &prepare_write(plan), "t1", "w1").unwrap();
        }
        // Partial overlap entry 9..12 must also be excluded.
        let partial: WriteRequest = serde_json::from_value(serde_json::json!({
            "tenant_id": "t1", "workspace_id": "w1", "tier": "stm",
            "actor_user_id": "alice", "conversation_id": "c1",
            "content": "partial 9..12", "metadata": {"covers_from_turn": 9, "covers_to_turn": 12}
        }))
        .unwrap();
        let plan = plan_write(&partial, &alice()).unwrap();
        persist_entry(&state, &prepare_write(plan), "t1", "w1").unwrap();

        let mut req = read_request("stm");
        req.conversation_id = Some("c1".into());
        req.limit = Some(10);
        let all = call(&state, &req, &alice()).await.unwrap();
        let ReadData::List(items) = &all else {
            panic!("list")
        };
        assert_eq!(items.len(), 5);
        for item in items {
            assert_eq!(
                item.as_object()
                    .unwrap()
                    .keys()
                    .cloned()
                    .collect::<std::collections::BTreeSet<_>>(),
                byrag_types::STM_DATA_KEYS
                    .iter()
                    .map(|k| k.to_string())
                    .collect::<std::collections::BTreeSet<_>>()
            );
            assert_eq!(item["summary"], item["content"]);
        }
        assert_eq!(items[0]["summary"], serde_json::json!("summary 1..3"));
        assert_eq!(items[4]["summary"], serde_json::json!("partial 9..12"));

        req.exclude_recent_turns = Some(3);
        let kept = call(&state, &req, &alice()).await.unwrap();
        let ReadData::List(kept) = kept else {
            panic!("list")
        };
        let summaries: Vec<&str> = kept.iter().filter_map(|v| v["summary"].as_str()).collect();
        assert_eq!(
            summaries,
            vec!["summary 1..3", "summary 4..6", "summary 7..9"]
        );

        // Without coverage metadata fallback skips last N items by count.
        let plain_dir = tempfile::tempdir().unwrap();
        let plain_state = super::tests::state(plain_dir.path());
        for i in 1..=5 {
            let r: WriteRequest = serde_json::from_value(serde_json::json!({
                "tenant_id": "t1", "workspace_id": "w1", "tier": "stm",
                "actor_user_id": "alice", "conversation_id": "plain", "content": format!("msg {i}")
            }))
            .unwrap();
            persist_entry(
                &plain_state,
                &prepare_write(plan_write(&r, &alice()).unwrap()),
                "t1",
                "w1",
            )
            .unwrap();
        }
        let mut plain_req = read_request("stm");
        plain_req.conversation_id = Some("plain".into());
        plain_req.exclude_recent_turns = Some(2);
        let ReadData::List(plain_items) = call(&plain_state, &plain_req, &alice()).await.unwrap()
        else {
            panic!()
        };
        assert_eq!(plain_items.len(), 3);
        assert_eq!(plain_items[0]["summary"], serde_json::json!("msg 1"));

        // Alias `skip_recent` works via serde.
        let alias_req: ReadRequest = serde_json::from_value(serde_json::json!({
            "tenant_id": "t1", "workspace_id": "w1", "tier": "stm",
            "conversation_id": "plain", "skip_recent": 4, "limit": 10
        }))
        .unwrap();
        let ReadData::List(alias_items) = call(&plain_state, &alias_req, &alice()).await.unwrap()
        else {
            panic!()
        };
        assert_eq!(alias_items.len(), 1);
        assert_eq!(alias_items[0]["summary"], serde_json::json!("msg 1"));
    }

    #[test]
    fn exclude_recent_pure_boundary_cases() {
        let row = |from: i64, to: i64| IndexRow {
            entry_id: format!("{from}-{to}"),
            path: "stm/alice/c.md".into(),
            line: from as u64,
            tier: Tier::Stm,
            scope: Scope::Project,
            memory_kind: byrag_types::MemoryKind::StmSummary,
            owner_user_id: Some("alice".into()),
            created_at: "2027-01-02T10:00:00Z".into(),
            content: "x".into(),
            metadata: [
                ("covers_from_turn".into(), serde_json::json!(from)),
                ("covers_to_turn".into(), serde_json::json!(to)),
            ]
            .into_iter()
            .collect::<Metadata>(),
            pref_key: None,
            logical_key: None,
        };
        let rows = vec![row(1, 3), row(4, 6), row(7, 9), row(10, 12)];
        let kept = exclude_recent_stm_items(rows, 3);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[2].entry_id, "7-9");
    }

    #[test]
    fn write_mode_only_append_and_replace() {
        assert_ne!(WriteMode::Append, WriteMode::ReplaceInFile);
        let plan = WritePlan {
            tier: Tier::Stm,
            scope: Scope::Project,
            path: "stm/a/c.md".into(),
            content: "c".into(),
            metadata: Metadata::new(),
            mode: WriteMode::Append,
            owner: Some("a".into()),
            pref_key: None,
            logical_key: None,
            ttl_s: None,
            expires_at: None,
            supersedes: Vec::new(),
            auto_supersede: false,
        };
        assert!(!plan.supersedes_previous());
    }
}
