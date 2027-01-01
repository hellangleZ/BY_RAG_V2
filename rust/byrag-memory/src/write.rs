//! Entry planning: turn a [`WriteRequest`] into a fully validated
//! [`WritePlan`] (path, metadata, content, mode) before touching any file.
//!
//! All tier rules live here, so validation is pure and unit-testable.

use byrag_types::{
    coerce_state_object, fold_write_metadata, paths, utc_date, ApiError, ApiResult, MemoryKind,
    Metadata, Scope, Tier, WriteRequest,
};
use serde_json::Value;

use crate::actor::{normalize_pref_key, Actor};

/// How the entry reaches the Markdown file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteMode {
    /// Append to the end of the file (`semantic`, `graph`, `stm`).
    Append,
    /// Replace the whole file with this single entry (`wm`: one file per task).
    OverwriteFile,
    /// Replace the entry with the same logical key inside a shared file and
    /// append the new version (`preferences`: one file per actor, one entry per key).
    ReplaceInFile,
}

/// Everything needed to persist one entry.
#[derive(Debug, Clone, PartialEq)]
pub struct WritePlan {
    /// Validated tier.
    pub tier: Tier,
    /// Validated scope.
    pub scope: Scope,
    /// Workspace-relative Markdown path.
    pub path: String,
    /// Entry body.
    pub content: String,
    /// Full metadata written into the header (id / created_at / tier / scope / …).
    pub metadata: Metadata,
    /// Append or overwrite.
    pub mode: WriteMode,
    /// Owner of a private entry.
    pub owner: Option<String>,
    /// Preference key (`preferences` only).
    pub pref_key: Option<String>,
    /// Index key identifying the single logical entry an upsert replaces.
    pub logical_key: Option<String>,
    /// Lifetime in seconds; `metadata.expires_at_s` is derived from it at persist
    /// time. `None` means the entry never expires.
    pub ttl_s: Option<i64>,
}

impl WritePlan {
    /// Fixed memory kind for this entry.
    pub fn memory_kind(&self) -> MemoryKind {
        self.tier.memory_kind()
    }

    /// `true` when a successful write replaces a previous version of this entry
    /// (so no stale hit may survive in the index).
    pub fn supersedes_previous(&self) -> bool {
        !matches!(self.mode, WriteMode::Append)
    }
}

/// Validate `request` for `actor` and produce the write plan.
pub fn plan_write(request: &WriteRequest, actor: &Actor) -> ApiResult<WritePlan> {
    let tier: Tier = parse_tier(&request.tier)?;
    let scope = parse_scope(request.scope.as_deref())?;
    validate_target(tier, request.target.as_deref())?;

    // AMF bodies may carry key/value/subject/relation/obj/state/ttl_s at the top
    // level; `metadata.<key>` always wins over the top-level field.
    let mut metadata = fold_write_metadata(request);
    metadata.insert(
        "memory_kind".to_string(),
        Value::String(tier.memory_kind().as_str().to_string()),
    );
    // Reject an unusable ttl before anything is written.
    let ttl_s = positive_ttl(&metadata)?;
    let content = request.content.trim().to_string();

    let mut plan = match tier {
        Tier::Preferences => plan_preferences(actor, scope, metadata, &content)?,
        Tier::Stm => plan_stm(request, actor, scope, metadata, content)?,
        Tier::Wm => plan_wm(request, actor, scope, metadata, content)?,
        Tier::Semantic => plan_semantic(scope, metadata, content)?,
        Tier::Graph => plan_graph(scope, metadata, content)?,
    };
    plan.ttl_s = ttl_s;
    Ok(plan)
}

fn parse_tier(raw: &str) -> ApiResult<Tier> {
    raw.trim()
        .parse::<Tier>()
        .map_err(|_| ApiError::unprocessable(format!("Unsupported tier: {}", raw.trim())))
}

fn parse_scope(raw: Option<&str>) -> ApiResult<Scope> {
    let Some(raw) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(Scope::Project);
    };
    raw.parse::<Scope>()
        .map_err(|_| ApiError::unprocessable(format!("Unsupported scope: {raw}")))
}

fn validate_target(tier: Tier, target: Option<&str>) -> ApiResult<()> {
    let Some(target) = target.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(());
    };
    if !target.eq_ignore_ascii_case(tier.target()) {
        return Err(ApiError::unprocessable(format!(
            "tier {:?} must use target {:?}",
            tier.as_str(),
            tier.target()
        )));
    }
    Ok(())
}

/// A positive integer lifetime in seconds, from `metadata.ttl_s`.
///
/// Accepts a JSON integer or a numeric string (AMF accepts both); anything else,
/// including zero and negative values, is a `422`.
pub fn positive_ttl(metadata: &Metadata) -> ApiResult<Option<i64>> {
    let Some(raw) = metadata.get("ttl_s") else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let parsed = match raw {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|value| value as i64)),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        _ => None,
    };
    match parsed {
        Some(seconds) if seconds > 0 => Ok(Some(seconds)),
        _ => Err(ApiError::unprocessable("ttl_s must be a positive integer")),
    }
}

fn requested_owner(metadata: &Metadata) -> Option<String> {
    metadata
        .get("user_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|value| !value.trim().is_empty())
}

fn owner_path_part(owner: &str) -> ApiResult<String> {
    crate::path_id::encode_dir_component(owner, "actor_user_id")
}

fn plan_preferences(
    actor: &Actor,
    scope: Scope,
    mut metadata: Metadata,
    content: &str,
) -> ApiResult<WritePlan> {
    let raw_key = metadata
        .get("key")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let key = normalize_pref_key(raw_key);
    if key.is_empty() {
        return Err(ApiError::unprocessable("preferences write requires key"));
    }

    let owner = actor
        .resolve_owner(requested_owner(&metadata).as_deref(), true)?
        .ok_or_else(|| ApiError::unprocessable("actor_user_id required for private memory"))?;
    let owner_part = owner_path_part(&owner)?;

    let value = metadata
        .get("value")
        .cloned()
        .unwrap_or_else(|| Value::String(content.to_string()));
    let body = if content.is_empty() {
        format!("- {key}: {}", value_to_markdown(&value))
    } else {
        content.to_string()
    };

    metadata.insert("key".to_string(), Value::String(key.clone()));
    metadata.insert("value".to_string(), value);
    metadata.insert("user_id".to_string(), Value::String(owner.clone()));

    let logical_key = logical_key_for(Tier::Preferences, &metadata);
    Ok(WritePlan {
        tier: Tier::Preferences,
        scope,
        path: format!("preferences/{owner_part}.md"),
        content: body,
        metadata,
        mode: WriteMode::ReplaceInFile,
        owner: Some(owner.clone()),
        pref_key: Some(key.clone()),
        logical_key,
        ttl_s: None,
    })
}

fn plan_stm(
    request: &WriteRequest,
    actor: &Actor,
    scope: Scope,
    mut metadata: Metadata,
    content: String,
) -> ApiResult<WritePlan> {
    let raw_conversation = metadata
        .get("conversation_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| request.conversation_id.clone())
        .unwrap_or_default();
    let conversation_id = paths::validate_opaque_id(&raw_conversation, "conversation_id")
        .map_err(|_| ApiError::unprocessable("stm write requires conversation_id"))?;

    let owner = actor
        .resolve_owner(requested_owner(&metadata).as_deref(), true)?
        .ok_or_else(|| ApiError::unprocessable("actor_user_id required for private memory"))?;
    let owner_part = owner_path_part(&owner)?;

    let content = if content.is_empty() {
        metadata
            .get("stm_summary")
            .and_then(|summary| summary.get("final_answer"))
            .and_then(Value::as_str)
            .or_else(|| metadata.get("summary").and_then(Value::as_str))
            .unwrap_or_default()
            .trim()
            .to_string()
    } else {
        content
    };
    if content.is_empty() {
        return Err(ApiError::unprocessable("stm write requires content"));
    }

    metadata.insert(
        "conversation_id".to_string(),
        Value::String(conversation_id.clone()),
    );
    metadata.insert("user_id".to_string(), Value::String(owner.clone()));

    Ok(WritePlan {
        tier: Tier::Stm,
        scope,
        path: format!("stm/{owner_part}/{conversation_id}.md"),
        content,
        metadata,
        mode: WriteMode::Append,
        owner: Some(owner),
        pref_key: None,
        logical_key: None,
        ttl_s: None,
    })
}

fn plan_wm(
    request: &WriteRequest,
    actor: &Actor,
    scope: Scope,
    mut metadata: Metadata,
    content: String,
) -> ApiResult<WritePlan> {
    let raw_task = metadata
        .get("task_id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| request.task_id.clone())
        .unwrap_or_default();
    let task_id = paths::validate_opaque_id(&raw_task, "task_id")
        .map_err(|_| ApiError::unprocessable("wm write requires task_id"))?;

    let owner = actor
        .resolve_owner(requested_owner(&metadata).as_deref(), true)?
        .ok_or_else(|| ApiError::unprocessable("actor_user_id required for private memory"))?;
    let owner_part = owner_path_part(&owner)?;

    let content = if content.is_empty() {
        let state = metadata.get("state").cloned().unwrap_or(Value::Null);
        let state_object = coerce_state_object(&state);
        format!(
            "```json\n{}\n```",
            serde_json::to_string(&Value::Object(state_object))
                .map_err(|_| ApiError::internal("Failed to encode working state"))?
        )
    } else {
        content
    };

    metadata.insert("task_id".to_string(), Value::String(task_id.clone()));
    metadata.insert("user_id".to_string(), Value::String(owner.clone()));

    let logical_key = logical_key_for(Tier::Wm, &metadata);
    Ok(WritePlan {
        tier: Tier::Wm,
        scope,
        path: format!("wm/{owner_part}/{task_id}.md"),
        content,
        metadata,
        mode: WriteMode::OverwriteFile,
        owner: Some(owner.clone()),
        pref_key: None,
        logical_key,
        ttl_s: None,
    })
}

fn plan_semantic(scope: Scope, metadata: Metadata, content: String) -> ApiResult<WritePlan> {
    if content.is_empty() {
        return Err(ApiError::unprocessable("semantic write requires content"));
    }
    Ok(WritePlan {
        tier: Tier::Semantic,
        scope,
        path: format!("memory/{}.md", utc_date()),
        content,
        metadata,
        mode: WriteMode::Append,
        owner: None,
        pref_key: None,
        logical_key: None,
        ttl_s: None,
    })
}

fn plan_graph(scope: Scope, mut metadata: Metadata, content: String) -> ApiResult<WritePlan> {
    let subject = string_field(&metadata, "subject");
    let relation = string_field(&metadata, "relation");
    let obj = string_field(&metadata, "obj");
    if subject.is_empty() || relation.is_empty() || obj.is_empty() {
        return Err(ApiError::unprocessable(
            "graph write requires subject/relation/obj",
        ));
    }
    let content = if content.is_empty() {
        format!("- ({subject}) -[{relation}]-> ({obj})")
    } else {
        content
    };
    metadata.insert("subject".to_string(), Value::String(subject));
    metadata.insert("relation".to_string(), Value::String(relation));
    metadata.insert("obj".to_string(), Value::String(obj));

    Ok(WritePlan {
        tier: Tier::Graph,
        scope,
        path: format!("graph/relations/{}.md", utc_date()),
        content,
        metadata,
        mode: WriteMode::Append,
        owner: None,
        pref_key: None,
        logical_key: None,
        ttl_s: None,
    })
}

/// Derive the logical key of an entry from its metadata.
///
/// The key identifies the single logical entry that an upsert replaces:
/// `preferences:<owner>:<key>` and `wm:<owner>:<task_id>`. Entries of other tiers
/// are append-only and have no logical key.
pub fn logical_key_for(tier: Tier, metadata: &Metadata) -> Option<String> {
    let owner = string_field(metadata, "user_id");
    if owner.is_empty() {
        return None;
    }
    match tier {
        Tier::Preferences => {
            let key = normalize_pref_key(&string_field(metadata, "key"));
            (!key.is_empty()).then(|| format!("preferences:{owner}:{key}"))
        }
        Tier::Wm => {
            let task = string_field(metadata, "task_id");
            (!task.is_empty()).then(|| format!("wm:{owner}:{task}"))
        }
        Tier::Stm | Tier::Semantic | Tier::Graph => None,
    }
}

/// Tier recorded in entry metadata (defaults to `semantic`).
pub fn tier_from_metadata(metadata: &Metadata) -> Tier {
    string_field(metadata, "tier")
        .parse()
        .unwrap_or(Tier::Semantic)
}

fn string_field(metadata: &Metadata, key: &str) -> String {
    metadata
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// Render a JSON value for a one-line Markdown list item.
pub fn value_to_markdown(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn request(tier: &str, pairs: &[(&str, Value)]) -> WriteRequest {
        let mut body = serde_json::Map::new();
        body.insert("tenant_id".into(), json!("t"));
        body.insert("workspace_id".into(), json!("w"));
        body.insert("tier".into(), json!(tier));
        for (key, value) in pairs {
            body.insert((*key).to_string(), value.clone());
        }
        serde_json::from_value(Value::Object(body)).unwrap()
    }

    fn alice() -> Actor {
        Actor::new(Some("alice"), None)
    }

    #[test]
    fn semantic_requires_content_and_defaults_scope() {
        let plan = plan_write(
            &request("semantic", &[("content", json!("hello"))]),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.scope, Scope::Project);
        assert_eq!(plan.mode, WriteMode::Append);
        assert!(plan.path.starts_with("memory/"));
        assert_eq!(plan.metadata["memory_kind"], json!("semantic_fact"));

        let empty = plan_write(&request("semantic", &[]), &alice()).unwrap_err();
        assert_eq!(empty.code, 422);
    }

    #[test]
    fn unknown_tier_scope_and_target_are_422() {
        assert_eq!(
            plan_write(&request("nope", &[("content", json!("x"))]), &alice())
                .unwrap_err()
                .code,
            422
        );
        // Like Python `scope: str`, non-standard labels are accepted; invalid labels are 422.
        assert_eq!(
            plan_write(
                &request(
                    "semantic",
                    &[("content", json!("x")), ("scope", json!("global"))]
                ),
                &alice()
            )
            .unwrap()
            .scope
            .as_str(),
            "global"
        );
        assert_eq!(
            plan_write(
                &request(
                    "semantic",
                    &[("content", json!("x")), ("scope", json!("bad\nlabel"))]
                ),
                &alice()
            )
            .unwrap_err()
            .code,
            422
        );
        assert_eq!(
            plan_write(
                &request(
                    "semantic",
                    &[("content", json!("x")), ("target", json!("stm"))]
                ),
                &alice()
            )
            .unwrap_err()
            .code,
            422
        );
        assert!(plan_write(
            &request(
                "semantic",
                &[("content", json!("x")), ("target", json!("daily"))]
            ),
            &alice()
        )
        .is_ok());
    }

    #[test]
    fn preferences_require_key_and_owner_and_upsert_by_actor_key() {
        let missing_key = plan_write(&request("preferences", &[]), &alice()).unwrap_err();
        assert_eq!(missing_key.code, 422);

        let anonymous = plan_write(
            &request("preferences", &[("metadata", json!({"key": "语言 偏好"}))]),
            &Actor::anonymous(),
        )
        .unwrap_err();
        assert_eq!(anonymous.code, 422);

        let plan = plan_write(
            &request(
                "preferences",
                &[
                    (
                        "metadata",
                        json!({"key": "  语言   偏好 ", "value": "中文"}),
                    ),
                    ("scope", json!("user")),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.pref_key.as_deref(), Some("语言 偏好"));
        assert_eq!(plan.metadata["key"], json!("语言 偏好"));
        assert_eq!(plan.metadata["value"], json!("中文"));
        assert_eq!(plan.metadata["memory_kind"], json!("preference"));
        assert_eq!(plan.path, "preferences/alice.md");
        assert_eq!(plan.mode, WriteMode::ReplaceInFile);
        assert_eq!(
            plan.logical_key.as_deref(),
            Some("preferences:alice:语言 偏好")
        );
        assert_eq!(plan.content, "- 语言 偏好: 中文");
        assert!(plan.supersedes_previous());
    }

    #[test]
    fn preferences_value_falls_back_to_content() {
        let plan = plan_write(
            &request(
                "preferences",
                &[
                    ("metadata", json!({"key": "theme"})),
                    ("content", json!("dark")),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.metadata["value"], json!("dark"));
    }

    #[test]
    fn stm_requires_conversation_content_and_owner() {
        let missing_conversation =
            plan_write(&request("stm", &[("content", json!("x"))]), &alice()).unwrap_err();
        assert_eq!(missing_conversation.code, 422);

        let missing_content = plan_write(
            &request("stm", &[("conversation_id", json!("c1"))]),
            &alice(),
        )
        .unwrap_err();
        assert_eq!(missing_content.code, 422);

        let no_actor = plan_write(
            &request(
                "stm",
                &[("conversation_id", json!("c1")), ("content", json!("x"))],
            ),
            &Actor::anonymous(),
        )
        .unwrap_err();
        assert_eq!(no_actor.code, 422);

        let plan = plan_write(
            &request(
                "stm",
                &[("conversation_id", json!("c1")), ("content", json!("x"))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.path, "stm/alice/c1.md");
        assert_eq!(plan.mode, WriteMode::Append);
        assert_eq!(plan.metadata["conversation_id"], json!("c1"));
        assert_eq!(plan.metadata["memory_kind"], json!("stm_summary"));

        let from_metadata = plan_write(
            &request(
                "stm",
                &[(
                    "metadata",
                    json!({"conversation_id": "c2", "summary": "from summary"}),
                )],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(from_metadata.path, "stm/alice/c2.md");
        assert_eq!(from_metadata.content, "from summary");
    }

    #[test]
    fn stm_rejects_traversal_in_conversation_id() {
        for bad in ["../escape", "a/b", ".."] {
            let error = plan_write(
                &request(
                    "stm",
                    &[("conversation_id", json!(bad)), ("content", json!("x"))],
                ),
                &alice(),
            )
            .unwrap_err();
            assert_eq!(error.code, 422, "{bad:?}");
        }
    }

    #[test]
    fn wm_requires_task_and_wraps_state_as_json_block() {
        let missing_task =
            plan_write(&request("wm", &[("content", json!("{}"))]), &alice()).unwrap_err();
        assert_eq!(missing_task.code, 422);

        let plan = plan_write(
            &request(
                "wm",
                &[
                    ("task_id", json!("t1")),
                    ("metadata", json!({"state": {"step": 2}})),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.path, "wm/alice/t1.md");
        assert_eq!(plan.mode, WriteMode::OverwriteFile);
        assert_eq!(plan.logical_key.as_deref(), Some("wm:alice:t1"));
        assert_eq!(plan.content, "```json\n{\"step\":2}\n```");
        assert_eq!(plan.metadata["memory_kind"], json!("working_state"));

        let raw = plan_write(
            &request(
                "wm",
                &[("task_id", json!("t1")), ("content", json!("{\"a\":1}"))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(raw.content, "{\"a\":1}");
    }

    #[test]
    fn graph_requires_triple_and_defaults_content() {
        let missing = plan_write(&request("graph", &[]), &alice()).unwrap_err();
        assert_eq!(missing.code, 422);

        let plan = plan_write(
            &request(
                "graph",
                &[(
                    "metadata",
                    json!({"subject": "甲", "relation": "喜欢", "obj": "茶"}),
                )],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.content, "- (甲) -[喜欢]-> (茶)");
        assert!(plan.path.starts_with("graph/relations/"));
        assert_eq!(plan.metadata["memory_kind"], json!("kg_relation"));
        assert_eq!(plan.mode, WriteMode::Append);
    }

    #[test]
    fn privileged_actor_may_write_for_another_owner() {
        let admin = Actor::new(Some("root"), Some("admin"));
        let plan = plan_write(
            &request(
                "stm",
                &[
                    ("conversation_id", json!("c1")),
                    ("content", json!("x")),
                    ("metadata", json!({"user_id": "bob"})),
                ],
            ),
            &admin,
        )
        .unwrap();
        assert_eq!(plan.owner.as_deref(), Some("bob"));
        assert_eq!(plan.path, "stm/bob/c1.md");

        let denied = plan_write(
            &request(
                "stm",
                &[
                    ("conversation_id", json!("c1")),
                    ("content", json!("x")),
                    ("metadata", json!({"user_id": "bob"})),
                ],
            ),
            &alice(),
        )
        .unwrap_err();
        assert_eq!(denied.code, 403);
    }

    #[test]
    fn logical_key_derivation_matches_the_plan() {
        let plan = plan_write(
            &request(
                "wm",
                &[("task_id", json!("t1")), ("metadata", json!({"state": {}}))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(
            logical_key_for(Tier::Wm, &plan.metadata).as_deref(),
            Some("wm:alice:t1")
        );
        assert_eq!(logical_key_for(Tier::Semantic, &plan.metadata), None);
        assert_eq!(tier_from_metadata(&plan.metadata), Tier::Semantic);
        let prepared = crate::persist::prepare_write(plan);
        assert_eq!(tier_from_metadata(&prepared.plan.metadata), Tier::Wm);
        assert_eq!(
            logical_key_for(Tier::Wm, &prepared.plan.metadata).as_deref(),
            Some("wm:alice:t1")
        );

        let mut no_owner = Metadata::new();
        no_owner.insert("key".into(), json!("k"));
        assert_eq!(logical_key_for(Tier::Preferences, &no_owner), None);
    }

    #[test]
    fn value_to_markdown_renders_scalars_and_json() {
        assert_eq!(value_to_markdown(&json!("text")), "text");
        assert_eq!(value_to_markdown(&json!(5)), "5");
        assert_eq!(value_to_markdown(&json!(null)), "");
        assert_eq!(value_to_markdown(&json!({"a": 1})), "{\"a\":1}");
    }

    // ------------------------------------------------- AMF top-level fields

    #[test]
    fn top_level_key_and_value_are_fallbacks_for_preferences() {
        let plan = plan_write(
            &request(
                "preferences",
                &[("key", json!("theme")), ("value", json!("dark"))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.pref_key.as_deref(), Some("theme"));
        assert_eq!(plan.metadata["key"], json!("theme"));
        assert_eq!(plan.metadata["value"], json!("dark"));
        assert_eq!(plan.content, "- theme: dark");
    }

    #[test]
    fn metadata_key_and_value_win_over_the_top_level_fields() {
        let plan = plan_write(
            &request(
                "preferences",
                &[
                    ("key", json!("top")),
                    ("value", json!("top-value")),
                    (
                        "metadata",
                        json!({"key": "meta key", "value": {"nested": true}}),
                    ),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.pref_key.as_deref(), Some("meta key"));
        assert_eq!(plan.metadata["value"], json!({"nested": true}));
        assert_eq!(plan.content, "- meta key: {\"nested\":true}");
    }

    #[test]
    fn top_level_value_falls_back_to_content_then_key_is_still_required() {
        let plan = plan_write(
            &request(
                "preferences",
                &[("key", json!("theme")), ("content", json!("light"))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.metadata["value"], json!("light"));

        let missing =
            plan_write(&request("preferences", &[("value", json!("x"))]), &alice()).unwrap_err();
        assert_eq!(missing.code, 422);
    }

    #[test]
    fn top_level_triple_is_a_fallback_for_graph() {
        let plan = plan_write(
            &request(
                "graph",
                &[
                    ("subject", json!("甲")),
                    ("relation", json!("喜欢")),
                    ("obj", json!("茶")),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.content, "- (甲) -[喜欢]-> (茶)");
        assert_eq!(plan.metadata["subject"], json!("甲"));
        assert_eq!(plan.metadata["relation"], json!("喜欢"));
        assert_eq!(plan.metadata["obj"], json!("茶"));

        let mixed = plan_write(
            &request(
                "graph",
                &[
                    ("subject", json!("top")),
                    ("relation", json!("top")),
                    ("obj", json!("top")),
                    (
                        "metadata",
                        json!({"subject": "甲", "relation": "喜欢", "obj": "茶"}),
                    ),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(mixed.metadata["subject"], json!("甲"));
        assert_eq!(mixed.metadata["obj"], json!("茶"));

        let missing =
            plan_write(&request("graph", &[("subject", json!("甲"))]), &alice()).unwrap_err();
        assert_eq!(missing.code, 422);
    }

    #[test]
    fn top_level_state_is_a_fallback_for_wm() {
        let plan = plan_write(
            &request(
                "wm",
                &[("task_id", json!("t1")), ("state", json!({"step": 3}))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.content, "```json\n{\"step\":3}\n```");
        assert_eq!(plan.metadata["state"], json!({"step": 3}));

        // A non-object state is coerced the same way AMF coerces it.
        let scalar = plan_write(
            &request("wm", &[("task_id", json!("t1")), ("state", json!("plain"))]),
            &alice(),
        )
        .unwrap();
        assert_eq!(scalar.content, "```json\n{\"raw\":\"plain\"}\n```");

        // Content wins over state.
        let with_content = plan_write(
            &request(
                "wm",
                &[
                    ("task_id", json!("t1")),
                    ("state", json!({"step": 3})),
                    ("content", json!("```json\n{\"step\":9}\n```")),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(with_content.content, "```json\n{\"step\":9}\n```");
    }

    #[test]
    fn ttl_is_validated_and_carried_on_the_plan() {
        let with = |ttl: Value| {
            plan_write(
                &request("semantic", &[("content", json!("x")), ("ttl_s", ttl)]),
                &alice(),
            )
        };
        assert_eq!(with(json!(60)).unwrap().ttl_s, Some(60));
        assert_eq!(with(json!("60")).unwrap().ttl_s, Some(60));
        assert_eq!(with(json!(null)).unwrap().ttl_s, None);
        assert_eq!(
            with(json!(1.9)).unwrap().ttl_s,
            Some(1),
            "truncated like top_k"
        );
        assert_eq!(
            with(json!(0)).unwrap_err().code,
            422,
            "zero is not a positive integer"
        );
        assert_eq!(with(json!(-5)).unwrap_err().code, 422);

        // A value that is not an integer at all is rejected while the body is
        // parsed (the HTTP layer answers 422 for that).
        let mut body = serde_json::Map::new();
        body.insert("tenant_id".into(), json!("t"));
        body.insert("workspace_id".into(), json!("w"));
        body.insert("tier".into(), json!("semantic"));
        body.insert("ttl_s".into(), json!("soon"));
        assert!(serde_json::from_value::<WriteRequest>(Value::Object(body)).is_err());

        let from_metadata = plan_write(
            &request(
                "semantic",
                &[
                    ("content", json!("x")),
                    ("ttl_s", json!(10)),
                    ("metadata", json!({"ttl_s": 20})),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(from_metadata.ttl_s, Some(20), "metadata wins");
    }

    #[test]
    fn top_level_user_id_is_not_folded_into_metadata() {
        let plan = plan_write(
            &request(
                "stm",
                &[
                    ("conversation_id", json!("c1")),
                    ("content", json!("x")),
                    ("user_id", json!("alice")),
                ],
            ),
            &Actor::anonymous(),
        );
        // `user_id` alone is not a caller identity: the planner still requires
        // `actor_user_id` (the service resolves `actor_user_id > user_id`).
        assert!(plan.is_err());
    }
}
