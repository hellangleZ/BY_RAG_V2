//! Server-side storage for dedup preview drafts (`runtime_cache` `_review_key` in Python `api.py`).
//!
//! Each draft is keyed by `(tenant_id, user_id, preview_id)` with a 900-second TTL and
//! stores `{revision, actions: [{action, keep, drop}], expires}`. Applying a draft requires
//! the exact same `(tenant_id, user_id)` pair so neither another tenant nor another user
//! in the same tenant can replay someone else's reviewed selection.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::auth::Principal;
use crate::error::{ApiError, ApiResult};
use crate::graph::merge::{self, ReviewedAction};
use crate::graph::graph_store::GraphApiResult;
use crate::graph::{dedup, graph_store, validate_name};
use crate::state::AppState;
use crate::graph::graph_store::GraphHttpError;

/// TTL for review drafts (`_REVIEW_SECONDS = 900` in Python `api.py`).
pub const REVIEW_SECONDS: u64 = 900;
/// Maximum stored preview drafts across the process (bounded memory, oldest evicted).
const MAX_DRAFTS: usize = 20_000;

struct DraftEntry {
    revision: String,
    actions: Vec<ReviewedAction>,
    expires_at: Instant,
}

struct DraftStore {
    entries: std::collections::HashMap<String, DraftEntry>,
    insertion_order: std::collections::VecDeque<String>,
}

static STORE: OnceLock<Mutex<DraftStore>> = OnceLock::new();

fn store() -> &'static Mutex<DraftStore> {
    STORE.get_or_init(|| {
        Mutex::new(DraftStore {
            entries: std::collections::HashMap::new(),
            insertion_order: std::collections::VecDeque::new(),
        })
    })
}

fn review_key(tenant_id: &str, user_id: i64, preview_id: &str) -> String {
    format!("byrag:dedup:{tenant_id}:{user_id}:{preview_id}")
}

/// Resolve the caller's numeric user id (0 for anonymous/unregistered principals).
pub async fn actor_id(state: &AppState, principal: &Principal) -> i64 {
    let auth = state.auth.clone();
    let username = principal.username.clone();
    crate::util::blocking(move || Ok(auth.user_public(&username).ok().map(|u| u.id).unwrap_or(0)))
        .await
        .unwrap_or(0)
}

fn insert_draft(key: String, entry: DraftEntry) {
    if let Ok(mut guard) = store().lock() {
        let now = Instant::now();
        guard.entries.retain(|_, e| e.expires_at > now);
        while guard.entries.len() >= MAX_DRAFTS {
            match guard.insertion_order.pop_front() {
                Some(oldest) => {
                    guard.entries.remove(&oldest);
                }
                None => break,
            }
        }
        if !guard.entries.contains_key(&key) {
            guard.insertion_order.push_back(key.clone());
        }
        guard.entries.insert(key, entry);
    }
}

fn get_draft(key: &str) -> Option<DraftEntry> {
    let guard = store().lock().ok()?;
    let entry = guard.entries.get(key)?;
    if entry.expires_at <= Instant::now() {
        drop(guard);
        if let Ok(mut w) = store().lock() {
            w.entries.remove(key);
        }
        return None;
    }
    Some(DraftEntry {
        revision: entry.revision.clone(),
        actions: entry.actions.clone(),
        expires_at: entry.expires_at,
    })
}

/// Validate `DedupApplyRequest` strictly (`extra="forbid"`, `StrictInt`, `StrictBool`, hex32 pattern).
pub fn validate_apply_payload(payload: &Value) -> ApiResult<(String, Vec<usize>)> {
    let Some(obj) = payload.as_object() else {
        return Err(ApiError::unprocessable("Request body must be a JSON object."));
    };
    for key in obj.keys() {
        if key != "preview_id" && key != "selected_ids" && key != "confirmed" {
            return Err(ApiError::unprocessable(format!(
                "Extra inputs are not permitted: '{key}'"
            )));
        }
    }
    let preview_id = obj
        .get("preview_id")
        .and_then(Value::as_str)
        .filter(|s| {
            s.len() == 32 && s.chars().all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c))
        })
        .ok_or_else(|| {
            ApiError::unprocessable("preview_id must be a 32-character lowercase hex string.")
        })?
        .to_string();

    let raw_ids = obj
        .get("selected_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| ApiError::unprocessable("selected_ids must be a list of integers."))?;
    if raw_ids.is_empty() || raw_ids.len() > 20 {
        return Err(ApiError::unprocessable(
            "selected_ids must contain between 1 and 20 items.",
        ));
    }
    let mut ids: Vec<usize> = Vec::with_capacity(raw_ids.len());
    for item in raw_ids {
        match item {
            Value::Number(n) => {
                let Some(v) = n.as_i64() else {
                    return Err(ApiError::unprocessable(
                        "selected_ids values must be integers.",
                    ));
                };
                if v < 0 {
                    return Err(ApiError::unprocessable(
                        "selected_ids values must be non-negative integers.",
                    ));
                }
                ids.push(v as usize);
            }
            _ => {
                return Err(ApiError::unprocessable(
                    "selected_ids values must be integers (not booleans or floats).",
                ));
            }
        }
    }
    let original_len = ids.len();
    ids.sort_unstable();
    ids.dedup();
    if ids.len() != original_len {
        return Err(ApiError::unprocessable(
            "勾选项必须属于本次预览且不能重复。",
        ));
    }
    // Preserve ascending numeric order for replay.
    let sorted_ids: Vec<usize> = ids;

    match obj.get("confirmed") {
        Some(Value::Bool(true)) => {}
        _ => return Err(ApiError::unprocessable("请先确认已逐对审核。")),
    }

    Ok((preview_id, sorted_ids))
}

/// Run read-only preview (`auto_resolve_duplicates` in Python `api.py`), cache the draft
/// when `proposals` is non-empty, and detect concurrent graph changes during inference.
pub async fn run_preview(
    state: &AppState,
    principal: &Principal,
    min_similarity: f64,
    min_confidence: f64,
    max_merges: usize,
) -> GraphApiResult<Value> {
    if !state.neo4j.is_configured() {
        return Err((ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        )).into());
    }
    graph_store::ensure_graph_indexes(state).await;
    let tenant_id = &principal.tenant_id;
    let before_rev = graph_store::revision(&state.neo4j, tenant_id).await?;
    let mut preview = dedup::propose_auto_resolution(
        state,
        tenant_id,
        min_similarity,
        min_confidence,
        max_merges,
    )
    .await?;
    let after_rev = graph_store::revision(&state.neo4j, tenant_id).await?;
    if before_rev != after_rev {
        return Err(GraphHttpError::conflict("预览期间图谱已变化，请重新预览。"));
    }

    let proposals_empty = preview
        .get("proposals")
        .and_then(Value::as_array)
        .map(Vec::is_empty)
        .unwrap_or(true);
    if !proposals_empty {
        let preview_id = uuid::Uuid::new_v4().simple().to_string();
        let proposals = preview["proposals"].as_array().cloned().unwrap_or_default();
        let actions: Vec<ReviewedAction> = proposals
            .iter()
            .map(|p| ReviewedAction {
                action: p.get("action").and_then(Value::as_str).unwrap_or_default().to_string(),
                keep: p.get("keep").and_then(Value::as_str).unwrap_or_default().to_string(),
                drop: p.get("drop").and_then(Value::as_str).unwrap_or_default().to_string(),
            })
            .collect();
        let uid = actor_id(state, principal).await;
        let key = review_key(tenant_id, uid, &preview_id);
        insert_draft(
            key,
            DraftEntry {
                revision: before_rev,
                actions,
                expires_at: Instant::now() + Duration::from_secs(REVIEW_SECONDS),
            },
        );
        if let Some(obj) = preview.as_object_mut() {
            obj.insert("preview_id".to_string(), json!(preview_id));
            obj.insert("expires_in".to_string(), json!(REVIEW_SECONDS));
        }
    }
    Ok(preview)
}

/// Apply selected server-side actions from a cached preview (`POST /graph/dedup/apply`).
pub async fn apply_reviewed_selection(
    state: &AppState,
    principal: &Principal,
    preview_id: &str,
    selected_ids: &[usize],
) -> GraphApiResult<Value> {
    let uid = actor_id(state, principal).await;
    let key = review_key(&principal.tenant_id, uid, preview_id);
    let draft = get_draft(&key)
        .ok_or_else(|| GraphHttpError::conflict("预览已失效，请重新生成并审核。"))?;
    if let Some(&max_id) = selected_ids.iter().max() {
        if max_id >= draft.actions.len() {
            return Err((ApiError::unprocessable("选择超出本次预览范围。")).into());
        }
    }
    let selected: Vec<ReviewedAction> = selected_ids
        .iter()
        .map(|&i| draft.actions[i].clone())
        .collect();

    // Validate conflicting actions against THIS selection before checking Neo4j revision
    // (matches Python `apply_reviewed` pre-tx validation order).
    merge::validate_reviewed_actions(&selected).map_err(GraphHttpError::conflict)?;

    // Verify graph revision before writing so stale previews get 409 even when Neo4j
    // `ByragGraph` is absent (`initial`).
    let current_rev = graph_store::revision(&state.neo4j, &principal.tenant_id).await?;
    if current_rev != draft.revision {
        return Err(GraphHttpError::conflict("图谱已变化，本次未写入。请重新预览并审核。"));
    }

    merge::apply_reviewed(
        state,
        &principal.tenant_id,
        Some(uid),
        &draft.revision,
        &selected,
    )
    .await
}

/// Dismiss false aliases (`POST /graph/dedup/dismiss`).
pub async fn dismiss_false_alias(
    state: &AppState,
    principal: &Principal,
    entity1_name: &str,
    entity2_name: &str,
) -> GraphApiResult<Value> {
    let n1 = entity1_name.trim();
    let n2 = entity2_name.trim();
    if n1.is_empty() || n2.is_empty() {
        return Err((ApiError::unprocessable("entity1_name and entity2_name are required.")).into());
    }
    validate_name(n1)?;
    validate_name(n2)?;
    graph_store::ensure_graph_indexes(state).await;
    let uid = actor_id(state, principal).await;
    graph_store::dismiss_alias(state, &principal.tenant_id, n1, n2, Some(uid)).await?;
    Ok(json!({
        "success": true,
        "entity1": n1,
        "entity2": n2,
        "message": "已移除相互误关联的别名。",
    }))
}
