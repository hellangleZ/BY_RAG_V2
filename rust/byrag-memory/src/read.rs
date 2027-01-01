//! `POST /v1/memory/read`: tier-shaped reads of stored memory.
//!
//! * `preferences` — `{key: value}` for the owner, or a single value when `key` is given
//! * `stm` — list of items, latest last (default limit 15)
//! * `wm` — the stored JSON object, or `null`
//! * `graph` — delegates to search (tier `graph`, kind `kg_relation`, prefix
//!   `graph/relations/`), forwarding `actor_user_id` / `actor_role`
//! * `semantic` — `422` (semantic memories are read through search)
//!
//! Private tiers follow the same isolation rules as search: only the owner (or an
//! admin/owner role) may read them.

use std::sync::Arc;

use byrag_types::{
    first_json_code_block, ApiError, ApiResult, ReadData, ReadRequest, SearchResponse, Tier,
};
use serde_json::{Map, Value};

use crate::actor::{normalize_pref_key, Actor};
use crate::index::IndexRow;
use crate::search::{self, SearchParams};
use crate::workspace::{blocking_index, WorkspaceState};

/// Default number of `stm` items returned.
pub const DEFAULT_STM_LIMIT: i64 = 15;
/// Default number of preference keys returned.
pub const DEFAULT_PREF_LIMIT: i64 = 50;
/// Default number of graph hits returned.
pub const DEFAULT_GRAPH_TOP_K: i64 = 5;

/// Read one tier.
pub async fn read_memory(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    vector: &Arc<dyn byrag_types::VectorRecall>,
    snippet_chars: usize,
    tenant_id: &str,
    workspace_id: &str,
) -> ApiResult<ReadData> {
    read_memory_primed(
        state,
        request,
        actor,
        vector,
        None,
        snippet_chars,
        tenant_id,
        workspace_id,
    )
    .await
}

/// [`read_memory`] for a lane whose query embedding the caller already primed.
///
/// Only a `graph` read reaches the vector backend; `primed` is the result of
/// [`VectorRecall::prime_query_vectors`](byrag_types::VectorRecall::prime_query_vectors)
/// for the batch this read belongs to, and `None` runs the plain path.
#[allow(clippy::too_many_arguments)]
pub async fn read_memory_primed(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    vector: &Arc<dyn byrag_types::VectorRecall>,
    primed: Option<&byrag_types::QueryVectors>,
    snippet_chars: usize,
    tenant_id: &str,
    workspace_id: &str,
) -> ApiResult<ReadData> {
    let tier: Tier = request.tier.trim().parse().map_err(|_| {
        ApiError::unprocessable(format!("Unsupported tier: {}", request.tier.trim()))
    })?;

    match tier {
        Tier::Semantic => Err(ApiError::unprocessable(
            "semantic memories are read through search",
        )),
        Tier::Preferences => read_preferences(state, request, actor).await,
        Tier::Stm => read_stm(state, request, actor).await,
        Tier::Wm => read_wm(state, request, actor).await,
        Tier::Graph => {
            read_graph(
                state,
                request,
                actor,
                vector,
                primed,
                snippet_chars,
                tenant_id,
                workspace_id,
            )
            .await
        }
    }
}

async fn read_preferences(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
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
    let rows = blocking_index(Some(permit), move || {
        state.index.entries_with_logical_prefix(&prefix)
    })
    .await?;

    let rows: Vec<IndexRow> = rows
        .into_iter()
        .filter(|row| actor.can_read(row.tier, row.owner_user_id.as_deref()))
        .collect();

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
            latest.insert(key.clone(), preference_value(&row));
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
        return Ok(ReadData::Map(trimmed));
    }
    Ok(ReadData::Map(latest))
}

async fn read_stm(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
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

    let mut items: Vec<Value> = Vec::new();
    for row in rows {
        if !actor.can_read(row.tier, row.owner_user_id.as_deref()) {
            continue;
        }
        items.push(stm_item(&row));
    }
    if items.len() > limit {
        items.drain(..items.len() - limit);
    }
    Ok(ReadData::List(items))
}

/// Stored preference value: a stored string that parses as JSON is returned as
/// that JSON value, anything else is returned unchanged.
fn preference_value(row: &IndexRow) -> Value {
    match row.metadata.get("value") {
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text.trim()) {
            Ok(parsed) => parsed,
            Err(_) => Value::String(text.clone()),
        },
        Some(other) => other.clone(),
        None => Value::Null,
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

/// One `stm` item: `metadata.stm_summary` when present, else `{content, metadata}`.
fn stm_item(row: &IndexRow) -> Value {
    if let Some(Value::Object(summary)) = row.metadata.get("stm_summary") {
        return Value::Object(summary.clone());
    }
    let mut item = Map::new();
    item.insert("content".to_string(), Value::String(row.content.clone()));
    item.insert(
        "created_at".to_string(),
        Value::String(row.created_at.clone()),
    );
    item.insert("metadata".to_string(), Value::Object(row.metadata.clone()));
    Value::Object(item)
}

async fn read_wm(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
) -> ApiResult<ReadData> {
    let task_id = request
        .task_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::unprocessable("wm read requires task_id"))?;
    byrag_types::paths::validate_opaque_id(task_id, "task_id")?;
    let owner = actor.resolve_owner(request.user_id.as_deref(), false)?;

    let permit = state.index.reader_permit().await;
    let task = task_id.to_string();
    let owner_dir = owner
        .as_deref()
        .map(|raw| crate::path_id::encode_dir_component(raw, "actor_user_id"))
        .transpose()?;
    let rows = blocking_index(Some(permit), move || {
        let rows = match &owner_dir {
            Some(owner_dir) => state
                .index
                .entries_for_path(&format!("wm/{owner_dir}/{task}.md"))?,
            None => state.index.entries_with_path_prefix("wm/")?,
        };
        Ok::<_, crate::index::IndexError>(
            rows.into_iter()
                .filter(|row| path_stem(row) == task.as_str())
                .collect::<Vec<_>>(),
        )
    })
    .await?;

    // A privileged caller without an explicit owner may match several actors' files;
    // the newest entry wins.
    let Some(row) = rows
        .into_iter()
        .max_by(|a, b| a.created_at.cmp(&b.created_at).then(a.line.cmp(&b.line)))
    else {
        return Ok(ReadData::Value(Value::Null));
    };
    if !actor.can_read(row.tier, row.owner_user_id.as_deref()) {
        return Err(ApiError::forbidden("memory user scope denied"));
    }

    // An expired working state reads as `null`. AMF also deletes the file and
    // drops the index rows; the service keeps them until a later write
    // overwrites the file or an index rebuild runs, so the outcome (the caller
    // sees nothing) is the same without an implicit mutation during a read.
    if byrag_types::is_expired(&row.metadata, byrag_types::now_epoch_seconds()) {
        return Ok(ReadData::Value(Value::Null));
    }

    // Prefer the stored `state` object, then a fenced JSON block, then the raw body
    // when it parses as a JSON object.
    if let Some(Value::Object(state)) = row.metadata.get("state") {
        return Ok(ReadData::Map(state.clone()));
    }
    if let Some(block) = first_json_code_block(&row.content) {
        return Ok(ReadData::Map(block));
    }
    match serde_json::from_str::<Value>(row.content.trim()) {
        Ok(Value::Object(map)) => Ok(ReadData::Map(map)),
        _ => Ok(ReadData::Value(Value::Null)),
    }
}

#[allow(clippy::too_many_arguments)]
async fn read_graph(
    state: Arc<WorkspaceState>,
    request: &ReadRequest,
    actor: &Actor,
    vector: &Arc<dyn byrag_types::VectorRecall>,
    primed: Option<&byrag_types::QueryVectors>,
    snippet_chars: usize,
    tenant_id: &str,
    workspace_id: &str,
) -> ApiResult<ReadData> {
    let query = request
        .query
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| ApiError::unprocessable("graph read requires query"))?;
    let top_k = request
        .top_k
        .or(request.limit)
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_GRAPH_TOP_K)
        .clamp(1, search::MAX_TOP_K) as usize;
    let scopes = search::normalize_scopes(request.scopes.as_deref())?;

    let params = SearchParams {
        query: query.to_string(),
        top_k,
        filters: search::graph_filters(scopes, actor),
    };
    let (response, _used_vector): (SearchResponse, bool) = search::run_search_primed(
        state,
        tenant_id,
        workspace_id,
        &params,
        actor,
        vector,
        primed,
        snippet_chars,
    )
    .await?;
    Ok(ReadData::Search(response))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MemoryConfig, TenantAllowList};
    use crate::persist::{persist_entry, prepare_write};
    use crate::workspace::WorkspaceRegistry;
    use crate::write::{WriteMode, WritePlan};
    use byrag_types::{Metadata, Scope};

    fn state(root: &std::path::Path) -> Arc<WorkspaceState> {
        let config = MemoryConfig::new(root, Some("k".into()), TenantAllowList::parse("*"));
        WorkspaceRegistry::new()
            .get_or_open(&config, "t1", "w1")
            .unwrap()
    }

    fn plan(
        tier: Tier,
        path: &str,
        mode: WriteMode,
        metadata: Metadata,
        content: &str,
    ) -> WritePlan {
        let owner = metadata
            .get("user_id")
            .and_then(Value::as_str)
            .map(str::to_string);
        let logical_key = crate::write::logical_key_for(tier, &metadata);
        let pref_key = (tier == Tier::Preferences)
            .then(|| {
                metadata
                    .get("key")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .flatten();
        WritePlan {
            tier,
            scope: Scope::Project,
            path: path.to_string(),
            content: content.to_string(),
            metadata,
            mode,
            owner,
            pref_key,
            logical_key,
            ttl_s: None,
        }
    }

    fn read_request(tier: &str) -> ReadRequest {
        ReadRequest {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            tier: tier.into(),
            conversation_id: None,
            task_id: None,
            user_id: None,
            key: None,
            query: None,
            limit: None,
            top_k: None,
            scopes: None,
            actor_user_id: None,
            actor_role: None,
        }
    }

    fn alice() -> Actor {
        Actor::new(Some("alice"), None)
    }

    fn noop() -> Arc<dyn byrag_types::VectorRecall> {
        Arc::new(byrag_types::NoopVector)
    }

    #[tokio::test]
    async fn preferences_listing_and_single_key() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        for (key, value) in [("语言 偏好", "中文"), ("theme", "dark")] {
            let mut metadata = Metadata::new();
            metadata.insert("user_id".into(), Value::String("alice".into()));
            metadata.insert("key".into(), Value::String(key.into()));
            metadata.insert("value".into(), Value::String(value.into()));
            persist_entry(
                &state,
                &prepare_write(plan(
                    Tier::Preferences,
                    "preferences/alice.md",
                    WriteMode::ReplaceInFile,
                    metadata,
                    &format!("- {key}: {value}"),
                )),
                "t1",
                "w1",
            )
            .unwrap();
        }

        let listing = read_memory(
            state.clone(),
            &read_request("preferences"),
            &alice(),
            &noop(),
            200,
            "t1",
            "w1",
        )
        .await
        .unwrap();
        assert_eq!(
            listing,
            ReadData::Map(
                [
                    ("语言 偏好".to_string(), Value::String("中文".into())),
                    ("theme".to_string(), Value::String("dark".into())),
                ]
                .into_iter()
                .collect()
            )
        );

        let mut single = read_request("preferences");
        single.key = Some(" 语言  偏好 ".into());
        let value = read_memory(state.clone(), &single, &alice(), &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert_eq!(value, ReadData::Value(Value::String("中文".into())));

        // A value stored as a JSON string is returned as JSON.
        let mut json_metadata = Metadata::new();
        json_metadata.insert("user_id".into(), Value::String("alice".into()));
        json_metadata.insert("key".into(), Value::String("limits".into()));
        json_metadata.insert("value".into(), Value::String("{\"max\":3}".into()));
        persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Preferences,
                "preferences/alice.md",
                WriteMode::ReplaceInFile,
                json_metadata,
                "- limits: {\"max\":3}",
            )),
            "t1",
            "w1",
        )
        .unwrap();
        let mut json_key = read_request("preferences");
        json_key.key = Some("limits".into());
        assert_eq!(
            read_memory(state.clone(), &json_key, &alice(), &noop(), 200, "t1", "w1")
                .await
                .unwrap(),
            ReadData::Value(serde_json::json!({"max": 3}))
        );

        let mut missing = read_request("preferences");
        missing.key = Some("nope".into());
        assert_eq!(
            read_memory(state.clone(), &missing, &alice(), &noop(), 200, "t1", "w1")
                .await
                .unwrap(),
            ReadData::Value(Value::Null)
        );
    }

    #[tokio::test]
    async fn preferences_are_invisible_to_other_actors() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let mut metadata = Metadata::new();
        metadata.insert("user_id".into(), Value::String("alice".into()));
        metadata.insert("key".into(), Value::String("lang".into()));
        metadata.insert("value".into(), Value::String("zh".into()));
        persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Preferences,
                "preferences/alice.md",
                WriteMode::ReplaceInFile,
                metadata,
                "- lang: zh",
            )),
            "t1",
            "w1",
        )
        .unwrap();

        let bob = Actor::new(Some("bob"), None);
        let listing = read_memory(
            state.clone(),
            &read_request("preferences"),
            &bob,
            &noop(),
            200,
            "t1",
            "w1",
        )
        .await
        .unwrap();
        assert_eq!(listing, ReadData::Map(Map::new()));

        let admin = Actor::new(Some("root"), Some("admin"));
        let mut for_alice = read_request("preferences");
        for_alice.user_id = Some("alice".into());
        let listing = read_memory(state, &for_alice, &admin, &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert!(matches!(listing, ReadData::Map(map) if map.len() == 1));
    }

    #[tokio::test]
    async fn stm_returns_latest_last_with_limit() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        for index in 1..=3 {
            let mut metadata = Metadata::new();
            metadata.insert("user_id".into(), Value::String("alice".into()));
            metadata.insert(
                "stm_summary".into(),
                serde_json::json!({"final_answer": format!("answer {index}")}),
            );
            persist_entry(
                &state,
                &prepare_write(plan(
                    Tier::Stm,
                    "stm/alice/c1.md",
                    WriteMode::Append,
                    metadata,
                    &format!("turn {index}"),
                )),
                "t1",
                "w1",
            )
            .unwrap();
        }

        let mut request = read_request("stm");
        request.conversation_id = Some("c1".into());
        let items = read_memory(state.clone(), &request, &alice(), &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert_eq!(
            items,
            ReadData::List(vec![
                serde_json::json!({"final_answer": "answer 1"}),
                serde_json::json!({"final_answer": "answer 2"}),
                serde_json::json!({"final_answer": "answer 3"}),
            ])
        );

        request.limit = Some(2);
        let items = read_memory(state.clone(), &request, &alice(), &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert_eq!(
            items,
            ReadData::List(vec![
                serde_json::json!({"final_answer": "answer 2"}),
                serde_json::json!({"final_answer": "answer 3"}),
            ])
        );

        // Another actor's namespace simply does not contain this conversation.
        let bob = Actor::new(Some("bob"), None);
        let empty = read_memory(state.clone(), &request, &bob, &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert_eq!(empty, ReadData::List(Vec::new()));

        // Asking for alice's namespace as bob is a scope violation.
        let mut for_alice = request.clone();
        for_alice.user_id = Some("alice".into());
        let denied = read_memory(state.clone(), &for_alice, &bob, &noop(), 200, "t1", "w1")
            .await
            .unwrap_err();
        assert_eq!(denied.code, 403);

        // An admin defaults to their own namespace, so they must name the owner.
        let admin = Actor::new(Some("root"), Some("admin"));
        let mut for_alice = request.clone();
        for_alice.user_id = Some("alice".into());
        for_alice.limit = None;
        let items = read_memory(state.clone(), &for_alice, &admin, &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert!(matches!(items, ReadData::List(list) if list.len() == 3));

        let own = read_memory(state.clone(), &request, &admin, &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert_eq!(own, ReadData::List(Vec::new()));

        // An admin that sends no identity at all is not confined to a namespace.
        let identity_less = Actor::new(None, Some("admin"));
        let mut no_owner = request.clone();
        no_owner.limit = None;
        let items = read_memory(state, &no_owner, &identity_less, &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert!(matches!(items, ReadData::List(list) if list.len() == 3));
    }

    #[tokio::test]
    async fn wm_returns_state_object_or_null() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let mut metadata = Metadata::new();
        metadata.insert("user_id".into(), Value::String("alice".into()));
        metadata.insert("task_id".into(), Value::String("t1".into()));
        persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Wm,
                "wm/alice/t1.md",
                WriteMode::OverwriteFile,
                metadata,
                "```json\n{\"step\":2}\n```",
            )),
            "t1",
            "w1",
        )
        .unwrap();

        let mut request = read_request("wm");
        request.task_id = Some("t1".into());
        let value = read_memory(state.clone(), &request, &alice(), &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        assert_eq!(
            value,
            ReadData::Map([("step".to_string(), Value::from(2))].into_iter().collect())
        );

        let mut unknown = read_request("wm");
        unknown.task_id = Some("nope".into());
        assert_eq!(
            read_memory(state, &unknown, &alice(), &noop(), 200, "t1", "w1")
                .await
                .unwrap(),
            ReadData::Value(Value::Null)
        );
    }

    #[tokio::test]
    async fn semantic_is_rejected_and_graph_delegates_to_search() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        let mut metadata = Metadata::new();
        metadata.insert("subject".into(), Value::String("甲".into()));
        metadata.insert("relation".into(), Value::String("喜欢".into()));
        metadata.insert("obj".into(), Value::String("茶".into()));
        persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Graph,
                "graph/relations/2026-01-01.md",
                WriteMode::Append,
                metadata,
                "- (甲) -[喜欢]-> (茶)",
            )),
            "t1",
            "w1",
        )
        .unwrap();

        let semantic = read_memory(
            state.clone(),
            &read_request("semantic"),
            &alice(),
            &noop(),
            200,
            "t1",
            "w1",
        )
        .await
        .unwrap_err();
        assert_eq!(semantic.code, 422);
        assert!(semantic.message.contains("read through search"));

        let mut graph = read_request("graph");
        graph.query = Some("甲".into());
        let data = read_memory(state.clone(), &graph, &alice(), &noop(), 200, "t1", "w1")
            .await
            .unwrap();
        match data {
            ReadData::Search(response) => {
                assert_eq!(response.hits.len(), 1);
                assert_eq!(response.hits[0].tier, Some(Tier::Graph));
            }
            other => panic!("unexpected read data: {other:?}"),
        }

        let mut no_query = read_request("graph");
        no_query.query = None;
        assert_eq!(
            read_memory(state, &no_query, &alice(), &noop(), 200, "t1", "w1")
                .await
                .unwrap_err()
                .code,
            422
        );
    }

    #[tokio::test]
    async fn missing_identifiers_are_422() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        assert_eq!(
            read_memory(
                state.clone(),
                &read_request("stm"),
                &alice(),
                &noop(),
                200,
                "t1",
                "w1"
            )
            .await
            .unwrap_err()
            .code,
            422
        );
        assert_eq!(
            read_memory(
                state.clone(),
                &read_request("wm"),
                &alice(),
                &noop(),
                200,
                "t1",
                "w1"
            )
            .await
            .unwrap_err()
            .code,
            422
        );
        assert_eq!(
            read_memory(
                state,
                &read_request("nope"),
                &alice(),
                &noop(),
                200,
                "t1",
                "w1"
            )
            .await
            .unwrap_err()
            .code,
            422
        );
    }
}
