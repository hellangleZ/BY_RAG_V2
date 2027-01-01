//! Entry planning: turn a [`WriteRequest`] into a fully validated
//! [`WritePlan`] (path, metadata, content, mode) before touching any file.
//!
//! All tier rules live here, so validation is pure and unit-testable. Only the
//! three canonical memory tiers (`preferences`, `semantic`, `stm`) are accepted;
//! legacy `wm` and `graph` tier names (or `target: "wm"` / `"graph"`) are `422`.

use byrag_types::{
    fold_write_metadata, now_z_iso, parse_timestamp_value, paths, to_z_iso, utc_date,
    value_json_type, ApiError, ApiResult, MemoryKind, Metadata, Scope, Tier, WriteRequest,
};
use chrono::{DateTime, Utc};
use serde_json::{json, Value};

use crate::actor::{normalize_pref_key, Actor};

/// Maximum `semantic` `text` length in characters.
pub const MAX_SEMANTIC_TEXT_CHARS: usize = 4_000;
/// Allowed `semantic` `category` values.
pub const SEMANTIC_CATEGORIES: [&str; 4] = ["fact", "decision", "constraint", "contract"];
/// Maximum number of `semantic` tags.
pub const MAX_SEMANTIC_TAGS: usize = 20;
/// Maximum characters per `semantic` tag.
pub const MAX_SEMANTIC_TAG_CHARS: usize = 64;
/// Maximum number of `stm` `key_points`.
pub const MAX_STM_KEY_POINTS: usize = 30;

/// How the entry reaches the Markdown file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteMode {
    /// Append to the end of the file (`semantic`, `stm`).
    Append,
    /// Replace the entry with the same logical key inside a per-owner file and
    /// append the new version (`preferences`).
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
    /// Append or replace-in-file.
    pub mode: WriteMode,
    /// Owner of a private entry.
    pub owner: Option<String>,
    /// Preference key (`preferences` only).
    pub pref_key: Option<String>,
    /// Index key identifying the single logical entry an upsert replaces.
    pub logical_key: Option<String>,
    /// Lifetime in seconds; `metadata.expires_at_s` is derived from it at persist
    /// time unless `expires_at` is set. `None` means the entry never expires.
    pub ttl_s: Option<i64>,
    /// Explicit expiry ISO `...Z` timestamp (wins over `ttl_s`).
    pub expires_at: Option<String>,
    /// Entry ids this entry explicitly supersedes (`semantic` primarily).
    pub supersedes: Vec<String>,
    /// Whether single-valued `relationship` conflicts auto-supersede older facts.
    pub auto_supersede: bool,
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

    let metadata = fold_write_metadata(request);
    let ttl_s = positive_ttl(&metadata)?;

    match tier {
        Tier::Preferences => plan_preferences(request, actor, scope, metadata, ttl_s),
        Tier::Semantic => plan_semantic(request, actor, scope, metadata, ttl_s),
        Tier::Stm => plan_stm(request, actor, scope, metadata, ttl_s),
    }
}

fn parse_tier(raw: &str) -> ApiResult<Tier> {
    let trimmed = raw.trim();
    if byrag_types::is_removed_tier(trimmed) {
        return Err(ApiError::unprocessable(format!(
            "Unsupported tier: {trimmed}"
        )));
    }
    trimmed
        .parse::<Tier>()
        .map_err(|_| ApiError::unprocessable(format!("Unsupported tier: {trimmed}")))
}

fn parse_scope(raw: Option<&str>) -> ApiResult<Scope> {
    let Some(raw) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(Scope::Project);
    };
    raw.parse::<Scope>()
        .map_err(|_| ApiError::unprocessable(format!("Unsupported scope: {raw}")))
}

/// Reject `wm`/`graph` routing targets on search/read where tier is optional.
pub fn reject_removed_target(target: Option<&str>) -> ApiResult<()> {
    if let Some(t) = target.map(str::trim) {
        if byrag_types::is_removed_tier(t) {
            return Err(ApiError::unprocessable(format!("Unsupported target: {t}")));
        }
    }
    Ok(())
}

/// Validate the optional routing `target` against the tier's canonical target.
///
/// Expected mapping: `preferences -> "preferences"`, `semantic -> "daily"`,
/// `stm -> "stm"`. `wm` / `graph` targets are rejected explicitly as `422`.
pub fn validate_target(tier: Tier, target: Option<&str>) -> ApiResult<()> {
    let Some(target) = target.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(());
    };
    if byrag_types::is_removed_tier(target) {
        return Err(ApiError::unprocessable(format!(
            "Unsupported target: {target}"
        )));
    }
    if !target.eq_ignore_ascii_case(tier.target()) {
        return Err(ApiError::unprocessable(format!(
            "Unsupported target: {target} for tier {:?}; expected {:?}",
            tier.as_str(),
            tier.target()
        )));
    }
    Ok(())
}

/// A positive integer lifetime in seconds, from `metadata.ttl_s`.
pub fn positive_ttl(metadata: &Metadata) -> ApiResult<Option<i64>> {
    let Some(raw) = metadata.get("ttl_s") else {
        return Ok(None);
    };
    if raw.is_null() {
        return Ok(None);
    }
    let parsed = match raw {
        Value::Number(number) => number.as_i64(),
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

/// Pick a timestamp input by priority: `data.<field>` -> top-level `request.<field>`
/// -> `metadata.<field>` (for `stm`, `metadata.stm_summary.<field>` last), and
/// **tolerantly** normalize to `YYYY-MM-DDTHH:MM:SSZ`. Unparseable or wrong-typed
/// values become `None` (`null` in metadata) — never a 422.
fn time_input(request: &WriteRequest, metadata: &Metadata, field: &str) -> Option<String> {
    let data_obj = request.data.as_ref().and_then(Value::as_object);
    let top_level = match field {
        "occurred_at" => &request.occurred_at,
        "occurred_from" => &request.occurred_from,
        "occurred_to" => &request.occurred_to,
        "valid_from" => &request.valid_from,
        "valid_until" => &request.valid_until,
        "expires_at" => &request.expires_at,
        _ => &None,
    };
    let raw = data_obj
        .and_then(|obj| obj.get(field))
        .filter(|value| !value.is_null())
        .or_else(|| top_level.as_ref().filter(|value| !value.is_null()))
        .or_else(|| metadata.get(field).filter(|value| !value.is_null()))
        .or_else(|| {
            metadata
                .get("stm_summary")
                .and_then(Value::as_object)
                .and_then(|obj| obj.get(field))
                .filter(|value| !value.is_null())
        });
    raw.and_then(byrag_types::salvage_timestamp)
}

fn insert_time_opt(metadata: &mut Metadata, field: &str, value: Option<String>) {
    metadata.insert(field.to_string(), value.map_or(Value::Null, Value::String));
}

/// Resolve `expires_at` / `expires_at_s` / `ttl_s` consistently.
/// Explicit `expires_at` wins over `ttl_s` when valid (and `ttl_s` is dropped);
/// otherwise relative `ttl_s` (if positive) or explicit null expiry applies.
fn resolve_expiry(
    metadata: &mut Metadata,
    ttl_s: Option<i64>,
    explicit_expires_at: Option<&String>,
) -> Option<String> {
    if let Some(iso) = explicit_expires_at {
        metadata.insert("expires_at".to_string(), Value::String(iso.clone()));
        if let Ok(Some(dt)) = parse_timestamp_value(&Value::String(iso.clone()), "expires_at") {
            metadata.insert(
                "expires_at_s".to_string(),
                Value::from(dt.timestamp() as f64),
            );
        }
        metadata.remove("ttl_s");
        Some(iso.clone())
    } else if let Some(ttl) = ttl_s {
        metadata.insert("ttl_s".to_string(), Value::from(ttl));
        None
    } else {
        metadata.remove("ttl_s");
        metadata.remove("expires_at_s");
        metadata.insert("expires_at".to_string(), Value::Null);
        None
    }
}

fn epoch_seconds_to_z(epoch: i64) -> String {
    to_z_iso(DateTime::<Utc>::from_timestamp(epoch, 0).unwrap_or_else(Utc::now))
}

fn finish_base_metadata(metadata: &mut Metadata, tier: Tier) -> ApiResult<()> {
    metadata.insert(
        "memory_kind".to_string(),
        Value::String(tier.memory_kind().as_str().to_string()),
    );
    metadata.insert("tier".to_string(), Value::String(tier.as_str().to_string()));
    Ok(())
}

fn plan_preferences(
    request: &WriteRequest,
    actor: &Actor,
    scope: Scope,
    mut metadata: Metadata,
    ttl_s: Option<i64>,
) -> ApiResult<WritePlan> {
    let data_obj = request.data.as_ref().and_then(Value::as_object);

    // Key priority: data.key -> metadata.key -> request.key -> `data: "k:v"` string.
    let data_pair = request.data.as_ref().and_then(Value::as_str).and_then(|s| {
        s.split_once(':')
            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
    });
    let raw_key = data_obj
        .and_then(|obj| obj.get("key"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            metadata
                .get("key")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| request.key.clone())
        .or_else(|| data_pair.as_ref().map(|(k, _)| k.clone()))
        .unwrap_or_default();
    let key = normalize_pref_key(&raw_key);
    if key.is_empty() {
        return Err(ApiError::unprocessable("preferences write requires key"));
    }

    let owner = actor
        .resolve_owner(requested_owner(&metadata).as_deref(), true)?
        .ok_or_else(|| ApiError::unprocessable("actor_user_id required for private memory"))?;
    let owner_part = owner_path_part(&owner)?;

    // Value priority: data.value -> metadata.value (includes folded top-level value)
    // -> request.value -> `data: "k:v"` value -> content -> null. Always native JSON.
    let value = data_obj
        .and_then(|obj| obj.get("value"))
        .cloned()
        .or_else(|| metadata.get("value").cloned())
        .or_else(|| request.value.clone())
        .or_else(|| {
            data_pair.as_ref().and_then(|(_, v)| {
                if request.content.trim().is_empty() {
                    Some(Value::String(v.clone()))
                } else {
                    None
                }
            })
        })
        .or_else(|| {
            let c = request.content.trim();
            if c.is_empty() {
                None
            } else {
                Some(Value::String(c.to_string()))
            }
        })
        .unwrap_or(Value::Null);

    // Declared `data.type` is tolerant too: mismatch just uses computed type.

    let valid_from = time_input(request, &metadata, "valid_from");
    let valid_until = time_input(request, &metadata, "valid_until");
    // Inverted window (valid_from >= valid_until) -> set both to null (no 422).
    let (valid_from, valid_until) = match (&valid_from, &valid_until) {
        (Some(from), Some(until)) if from >= until => (None, None),
        _ => (valid_from, valid_until),
    };

    let explicit_expiry = time_input(request, &metadata, "expires_at");
    resolve_expiry(&mut metadata, ttl_s, explicit_expiry.as_ref());

    let recorded_at = now_z_iso();
    metadata.insert("key".to_string(), Value::String(key.clone()));
    metadata.insert("value".to_string(), value.clone());
    metadata.insert(
        "type".to_string(),
        Value::String(value_json_type(&value).to_string()),
    );
    metadata.insert("user_id".to_string(), Value::String(owner.clone()));
    insert_time_opt(&mut metadata, "valid_from", valid_from);
    insert_time_opt(&mut metadata, "valid_until", valid_until);
    metadata.insert(
        "recorded_at".to_string(),
        Value::String(recorded_at.clone()),
    );
    metadata.insert("updated_at".to_string(), Value::String(recorded_at));
    let notes = byrag_types::validate_write_input(
        Tier::Preferences,
        request.data.as_ref(),
        &metadata,
        &request.content,
    );
    byrag_types::stamp_format_audit(&mut metadata, &notes);
    finish_base_metadata(&mut metadata, Tier::Preferences)?;

    let value_text = byrag_types::schema::value_display(&value);
    let content_trimmed = request.content.trim();
    let body = if content_trimmed.is_empty()
        || content_trimmed == value_text
        || data_obj.is_some()
        || data_pair.is_some()
    {
        format!("{key}: {value_text}")
    } else {
        content_trimmed.to_string()
    };

    let logical_key = logical_key_for(Tier::Preferences, &metadata);
    Ok(WritePlan {
        tier: Tier::Preferences,
        scope,
        path: format!("preferences/{owner_part}.md"),
        content: body,
        metadata,
        mode: WriteMode::ReplaceInFile,
        owner: Some(owner),
        pref_key: Some(key),
        logical_key,
        ttl_s,
        expires_at: explicit_expiry,
        supersedes: Vec::new(),
        auto_supersede: false,
    })
}

fn plan_semantic(
    request: &WriteRequest,
    actor: &Actor,
    scope: Scope,
    mut metadata: Metadata,
    ttl_s: Option<i64>,
) -> ApiResult<WritePlan> {
    let data_ref = request.data.as_ref().filter(|v| !v.is_null());
    let data_obj = data_ref.and_then(Value::as_object);

    // Primary text: data.text -> data (string) -> data.summary -> content ->
    // data object without string text -> compact JSON of data (never lose text!).
    let raw_text = data_obj
        .and_then(|obj| obj.get("text"))
        .and_then(Value::as_str)
        .or_else(|| data_ref.and_then(Value::as_str))
        .or_else(|| {
            data_obj
                .and_then(|obj| obj.get("summary"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            let c = request.content.trim();
            (!c.is_empty()).then_some(c)
        })
        .map(str::to_string)
        .unwrap_or_else(|| match data_ref {
            Some(other) => serde_json::to_string(other).unwrap_or_default(),
            None => String::new(),
        });
    let text = raw_text.trim().to_string();
    if text.is_empty() {
        return Err(ApiError::unprocessable(
            "semantic write requires text/content",
        ));
    }

    let category = byrag_types::salvage_category(
        data_obj
            .and_then(|obj| obj.get("category"))
            .or_else(|| metadata.get("category")),
    );
    let tags = byrag_types::salvage_tags(
        data_obj
            .and_then(|obj| obj.get("tags"))
            .or_else(|| metadata.get("tags")),
    );
    let importance = byrag_types::salvage_importance(
        data_obj
            .and_then(|obj| obj.get("importance"))
            .or_else(|| metadata.get("importance")),
    );

    let source = data_obj
        .and_then(|obj| obj.get("source"))
        .or_else(|| metadata.get("source"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("api")
        .to_string();

    // Provenance user_id: optional, never makes `semantic` private.
    let provenance_user = data_obj
        .and_then(|obj| obj.get("user_id"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| requested_owner(&metadata))
        .or_else(|| actor.user_id.clone())
        .unwrap_or_default();

    let occurred_at = time_input(request, &metadata, "occurred_at");
    let valid_from = time_input(request, &metadata, "valid_from");
    let valid_until = time_input(request, &metadata, "valid_until");
    let (valid_from, valid_until) = match (&valid_from, &valid_until) {
        (Some(from), Some(until)) if from >= until => (None, None),
        _ => (valid_from, valid_until),
    };
    let explicit_expiry = time_input(request, &metadata, "expires_at");
    resolve_expiry(&mut metadata, ttl_s, explicit_expiry.as_ref());

    // Supersedes: filter non-string/blank entries, never fail.
    let supersedes: Vec<String> = parse_supersedes_lenient(
        data_obj
            .and_then(|obj| obj.get("supersedes"))
            .or_else(|| metadata.get("supersedes")),
    );

    let (relationship, relationship_text) = byrag_types::salvage_relationship(
        data_obj
            .and_then(|obj| obj.get("relationship"))
            .or_else(|| metadata.get("relationship"))
            .unwrap_or(&Value::Null),
    );
    metadata.insert("relationship".to_string(), relationship);
    if let Some(raw_rel) = relationship_text {
        metadata.insert("relationship_text".to_string(), Value::String(raw_rel));
    }

    let recorded_at = now_z_iso();
    metadata.insert("text".to_string(), Value::String(text.clone()));
    metadata.insert("category".to_string(), Value::String(category.to_string()));
    metadata.insert("tags".to_string(), json!(tags));
    metadata.insert("importance".to_string(), json!(importance));
    metadata.insert("source".to_string(), Value::String(source));
    if provenance_user.is_empty() {
        metadata.remove("user_id");
    } else {
        metadata.insert("user_id".to_string(), Value::String(provenance_user));
    }
    insert_time_opt(&mut metadata, "occurred_at", occurred_at);
    insert_time_opt(&mut metadata, "valid_from", valid_from);
    insert_time_opt(&mut metadata, "valid_until", valid_until);
    metadata.insert("recorded_at".to_string(), Value::String(recorded_at));
    metadata.insert("supersedes".to_string(), json!(supersedes));
    let notes = semantic_audit_notes(request, &metadata, &text);
    byrag_types::stamp_format_audit(&mut metadata, &notes);
    finish_base_metadata(&mut metadata, Tier::Semantic)?;

    Ok(WritePlan {
        tier: Tier::Semantic,
        scope,
        path: format!("memory/{}.md", utc_date()),
        content: text,
        metadata,
        mode: WriteMode::Append,
        owner: None,
        pref_key: None,
        logical_key: None,
        ttl_s,
        expires_at: explicit_expiry,
        supersedes,
        auto_supersede: request.auto_supersede,
    })
}

fn parse_supersedes_lenient(raw: Option<&Value>) -> Vec<String> {
    let mut out = Vec::new();
    match raw {
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(id) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    if !out.iter().any(|seen| seen == id) {
                        out.push(id.to_string());
                    }
                }
            }
        }
        Some(Value::String(text)) if !text.trim().is_empty() => {
            out.push(text.trim().to_string());
        }
        _ => {}
    }
    out
}

fn plan_stm(
    request: &WriteRequest,
    actor: &Actor,
    scope: Scope,
    mut metadata: Metadata,
    ttl_s: Option<i64>,
) -> ApiResult<WritePlan> {
    let data_ref = request.data.as_ref().filter(|v| !v.is_null());
    let data_obj = data_ref.and_then(Value::as_object);
    let nested_summary = metadata
        .get("stm_summary")
        .and_then(Value::as_object)
        .cloned();
    let nested_ref = nested_summary.as_ref();

    let raw_conversation = data_obj
        .and_then(|obj| obj.get("conversation_id"))
        .and_then(Value::as_str)
        .or_else(|| metadata.get("conversation_id").and_then(Value::as_str))
        .map(str::to_string)
        .or_else(|| request.conversation_id.clone())
        .unwrap_or_default();
    let conversation_id = paths::validate_opaque_id(&raw_conversation, "conversation_id")
        .map_err(|_| ApiError::unprocessable("stm write requires conversation_id"))?;

    let owner = actor
        .resolve_owner(requested_owner(&metadata).as_deref(), true)?
        .ok_or_else(|| ApiError::unprocessable("actor_user_id required for private memory"))?;
    let owner_part = owner_path_part(&owner)?;

    // Summary fallback chain (tolerant):
    // data.summary -> data (string) -> data.text -> metadata.stm_summary.final_answer
    // -> metadata.stm_summary.summary -> metadata.summary -> content -> data stringified.
    let content_trimmed = request.content.trim();
    let raw_summary = data_obj
        .and_then(|obj| obj.get("summary"))
        .and_then(Value::as_str)
        .or_else(|| data_ref.and_then(Value::as_str))
        .or_else(|| {
            data_obj
                .and_then(|obj| obj.get("text"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            nested_ref
                .and_then(|obj| obj.get("final_answer"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            nested_ref
                .and_then(|obj| obj.get("summary"))
                .and_then(Value::as_str)
        })
        .or_else(|| metadata.get("summary").and_then(Value::as_str))
        .or_else(|| metadata.get("text").and_then(Value::as_str))
        .map(str::to_string)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            if !content_trimmed.is_empty() {
                content_trimmed.to_string()
            } else {
                match data_ref {
                    Some(other) => serde_json::to_string(other).unwrap_or_default(),
                    None => String::new(),
                }
            }
        });
    let summary = raw_summary.trim().to_string();
    if summary.is_empty() {
        return Err(ApiError::unprocessable(
            "stm write requires summary/content",
        ));
    }

    // Turn coverage: explicit covers_from_turn/covers_to_turn or derived from
    // round_id (+ chunk_rounds / covered_turns). Invalid values (0, negative,
    // non-integer, or covers_to_turn < covers_from_turn) -> both null (no 422).
    let read_u64 = |key: &str| {
        data_obj
            .and_then(|obj| obj.get(key))
            .and_then(Value::as_u64)
            .or_else(|| metadata.get(key).and_then(Value::as_u64))
            .or_else(|| {
                nested_ref
                    .and_then(|obj| obj.get(key))
                    .and_then(Value::as_u64)
            })
    };
    let explicit_from = read_u64("covers_from_turn");
    let explicit_to = read_u64("covers_to_turn");
    let round_id_val = data_obj
        .and_then(|obj| obj.get("round_id"))
        .or_else(|| metadata.get("round_id"))
        .or_else(|| nested_ref.and_then(|obj| obj.get("round_id")));
    let round_num = round_id_val.and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
    });

    let (covers_from_turn, covers_to_turn) = if explicit_from.is_some() || explicit_to.is_some() {
        match (explicit_from, explicit_to.or(explicit_from)) {
            (Some(from), Some(to)) if from >= 1 && to >= from => (Some(from), Some(to)),
            _ => (None, None),
        }
    } else if let Some(round) = round_num {
        if round >= 1 {
            let chunk = read_u64("chunk_rounds").or_else(|| read_u64("covered_turns"));
            let from = chunk
                .filter(|c| *c >= 1)
                .map_or(round, |c| round.saturating_sub(c - 1).max(1));
            (Some(from), Some(round))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    let round_id_str = match round_id_val {
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.trim().to_string()),
        Some(Value::Number(num)) => Some(num.to_string()),
        _ => None,
    };

    let key_points = byrag_types::salvage_key_points(
        data_obj
            .and_then(|obj| obj.get("key_points"))
            .or_else(|| metadata.get("key_points"))
            .or_else(|| nested_ref.and_then(|obj| obj.get("key_points"))),
    );

    let occurred_from = time_input(request, &metadata, "occurred_from");
    let occurred_to = time_input(request, &metadata, "occurred_to");
    // Inverted span (occurred_from > occurred_to) -> both null (no 422).
    let (occurred_from, occurred_to) = match (&occurred_from, &occurred_to) {
        (Some(from), Some(to)) if from > to => (None, None),
        _ => (occurred_from, occurred_to),
    };
    let occurred_at = time_input(request, &metadata, "occurred_at").or_else(|| occurred_to.clone());
    let explicit_expiry = time_input(request, &metadata, "expires_at");
    resolve_expiry(&mut metadata, ttl_s, explicit_expiry.as_ref());

    let supersedes = parse_supersedes_lenient(
        data_obj
            .and_then(|obj| obj.get("supersedes"))
            .or_else(|| metadata.get("supersedes")),
    );
    let (relationship, relationship_text) = byrag_types::salvage_relationship(
        data_obj
            .and_then(|obj| obj.get("relationship"))
            .or_else(|| metadata.get("relationship"))
            .unwrap_or(&Value::Null),
    );
    metadata.insert("relationship".to_string(), relationship);
    if let Some(raw_rel) = relationship_text {
        metadata.insert("relationship_text".to_string(), Value::String(raw_rel));
    }

    metadata.insert("summary".to_string(), Value::String(summary.clone()));
    metadata.insert(
        "conversation_id".to_string(),
        Value::String(conversation_id.clone()),
    );
    metadata.insert("user_id".to_string(), Value::String(owner.clone()));
    metadata.insert("key_points".to_string(), json!(key_points));
    metadata.insert(
        "covers_from_turn".to_string(),
        covers_from_turn.map_or(Value::Null, Value::from),
    );
    metadata.insert(
        "covers_to_turn".to_string(),
        covers_to_turn.map_or(Value::Null, Value::from),
    );
    metadata.insert(
        "round_id".to_string(),
        round_id_str.clone().map_or(Value::Null, Value::String),
    );
    insert_time_opt(&mut metadata, "occurred_at", occurred_at.clone());
    insert_time_opt(&mut metadata, "occurred_from", occurred_from.clone());
    insert_time_opt(&mut metadata, "occurred_to", occurred_to.clone());

    // Canonical `stm_summary` object for legacy readers (`final_answer`/`summary`).
    let mut stm_summary = serde_json::Map::new();
    if let Some(existing) = nested_ref {
        for (k, v) in existing {
            stm_summary.insert(k.clone(), v.clone());
        }
    }
    stm_summary.insert("summary".to_string(), Value::String(summary.clone()));
    stm_summary.insert("final_answer".to_string(), Value::String(summary.clone()));
    stm_summary.insert("content".to_string(), Value::String(summary.clone()));
    stm_summary.insert(
        "covers_from_turn".to_string(),
        covers_from_turn.map_or(Value::Null, Value::from),
    );
    stm_summary.insert(
        "covers_to_turn".to_string(),
        covers_to_turn.map_or(Value::Null, Value::from),
    );
    stm_summary.insert(
        "round_id".to_string(),
        round_id_str.map_or(Value::Null, Value::String),
    );
    stm_summary.insert("key_points".to_string(), json!(key_points));
    stm_summary.insert(
        "conversation_id".to_string(),
        Value::String(conversation_id.clone()),
    );
    insert_time_opt(&mut stm_summary, "occurred_at", occurred_at);
    insert_time_opt(&mut stm_summary, "occurred_from", occurred_from);
    insert_time_opt(&mut stm_summary, "occurred_to", occurred_to);
    stm_summary.insert(
        "relationship".to_string(),
        byrag_types::stored_relationship(&metadata),
    );
    metadata.insert("stm_summary".to_string(), Value::Object(stm_summary));

    let notes = stm_audit_notes(request, &metadata, &summary);
    byrag_types::stamp_format_audit(&mut metadata, &notes);
    finish_base_metadata(&mut metadata, Tier::Stm)?;

    Ok(WritePlan {
        tier: Tier::Stm,
        scope,
        path: format!("stm/{owner_part}/{conversation_id}.md"),
        content: summary,
        metadata,
        mode: WriteMode::Append,
        owner: Some(owner),
        pref_key: None,
        logical_key: None,
        ttl_s,
        expires_at: explicit_expiry,
        supersedes,
        auto_supersede: false,
    })
}

/// Audit notes computed against the ORIGINAL pre-normalization inputs so clean
/// canonical input yields `format_repaired: false` and repaired input yields notes.
fn semantic_audit_notes(
    request: &WriteRequest,
    normalized_meta: &Metadata,
    summary_or_text: &str,
) -> Vec<String> {
    let mut issues = match &request.data {
        Some(d) if !d.is_null() => byrag_types::validate_data_for_tier(Tier::Semantic, d),
        _ => {
            // Legacy metadata-only fields: build view from original folded request metadata.
            let orig = fold_write_metadata(request);
            let mut orig_for_check = orig;
            orig_for_check.insert("text".into(), Value::String(summary_or_text.to_string()));
            byrag_types::validate_data_for_tier(Tier::Semantic, &Value::Object(orig_for_check))
        }
    };
    let _ = normalized_meta;
    // Also detect non-string/non-object `data` shapes or `data.text` fallback strings (already flagged above).
    if let Some(d) = &request.data {
        if !d.is_null() {
            if let Some(s) = d.as_str() {
                if s.trim().is_empty() && !summary_or_text.is_empty() {
                    push_note_once(
                        &mut issues,
                        "data string was blank; fell back to content".to_string(),
                    );
                }
            }
        }
    }
    // Check top-level time fields too (time_input looked at them, validate_data_for_tier only sees data.*).
    for (field, raw) in [
        ("occurred_at", &request.occurred_at),
        ("valid_from", &request.valid_from),
        ("valid_until", &request.valid_until),
        ("expires_at", &request.expires_at),
    ] {
        if let Some(v) = raw {
            if !v.is_null() && !(v.as_str().is_some_and(|s| s.trim().is_empty())) {
                let ok = byrag_types::parse_timestamp_value(v, field)
                    .ok()
                    .flatten()
                    .is_some();
                if !ok {
                    push_note_once(
                        &mut issues,
                        format!("{field} not valid ISO 8601 or unix epoch"),
                    );
                }
            }
        }
    }
    issues.truncate(byrag_types::MAX_FORMAT_NOTES);
    issues
}

fn stm_audit_notes(
    request: &WriteRequest,
    _normalized_meta: &Metadata,
    _summary: &str,
) -> Vec<String> {
    let mut issues = match &request.data {
        Some(d) if !d.is_null() => byrag_types::validate_data_for_tier(Tier::Stm, d),
        _ => {
            let orig = fold_write_metadata(request);
            let mut m = orig.clone();
            m.insert("summary".into(), Value::String(_summary.to_string()));
            byrag_types::validate_data_for_tier(Tier::Stm, &Value::Object(m))
        }
    };
    for (field, raw) in [
        ("occurred_at", &request.occurred_at),
        ("occurred_from", &request.occurred_from),
        ("occurred_to", &request.occurred_to),
        ("expires_at", &request.expires_at),
    ] {
        if let Some(v) = raw {
            if !v.is_null() && !(v.as_str().is_some_and(|s| s.trim().is_empty())) {
                let ok = byrag_types::parse_timestamp_value(v, field)
                    .ok()
                    .flatten()
                    .is_some();
                if !ok {
                    push_note_once(
                        &mut issues,
                        format!("{field} not valid ISO 8601 or unix epoch"),
                    );
                }
            }
        }
    }
    issues.truncate(byrag_types::MAX_FORMAT_NOTES);
    issues
}

fn push_note_once(list: &mut Vec<String>, item: String) {
    if !list.contains(&item) && list.len() < byrag_types::MAX_FORMAT_NOTES {
        list.push(item);
    }
}

/// Compute `expires_at` (`recorded_at + ttl_s`) and `expires_at_s` in metadata
/// during `prepare_write` when a relative TTL was used.
pub fn apply_relative_ttl(metadata: &mut Metadata, recorded_at: &str, ttl_s: i64) {
    let base =
        byrag_types::parse_timestamp_value(&Value::String(recorded_at.to_string()), "recorded_at")
            .ok()
            .flatten()
            .map(|dt| dt.timestamp())
            .unwrap_or_else(|| chrono::Utc::now().timestamp());
    let deadline = base + ttl_s;
    metadata.insert("expires_at_s".to_string(), Value::from(deadline as f64));
    metadata.insert(
        "expires_at".to_string(),
        Value::String(epoch_seconds_to_z(deadline)),
    );
}

/// Derive the logical key of an entry from its metadata.
///
/// `preferences` upsert by `preferences:<owner>:<key>`; `semantic` and `stm`
/// are append-only and have no logical key.
pub fn logical_key_for(tier: Tier, metadata: &Metadata) -> Option<String> {
    match tier {
        Tier::Preferences => {
            let owner = string_field(metadata, "user_id");
            let key = normalize_pref_key(&string_field(metadata, "key"));
            if owner.is_empty() || key.is_empty() {
                None
            } else {
                Some(format!("preferences:{owner}:{key}"))
            }
        }
        Tier::Stm | Tier::Semantic => None,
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
    byrag_types::schema::value_display(value)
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
    fn wm_and_graph_and_targets_are_rejected_422() {
        for tier in ["wm", "graph", "WM", "Graph"] {
            let err = plan_write(&request(tier, &[("content", json!("x"))]), &alice()).unwrap_err();
            assert_eq!(err.code, 422, "{tier}");
            assert!(err.message.contains("Unsupported tier"));
        }
        for target in ["wm", "graph"] {
            let err = plan_write(
                &request(
                    "semantic",
                    &[("content", json!("x")), ("target", json!(target))],
                ),
                &alice(),
            )
            .unwrap_err();
            assert_eq!(err.code, 422);
            assert!(err.message.contains("Unsupported target"));
        }
        assert_eq!(
            plan_write(
                &request(
                    "stm",
                    &[("content", json!("s")), ("target", json!("daily"))]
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
        assert!(plan_write(
            &request(
                "stm",
                &[
                    ("content", json!("s")),
                    ("target", json!("stm")),
                    ("conversation_id", json!("c1"))
                ]
            ),
            &alice()
        )
        .is_ok());
    }

    #[test]
    fn semantic_canonical_fields_and_validation() {
        let plan = plan_write(
            &request(
                "semantic",
                &[(
                    "data",
                    json!({
                        "text": "灰度发布高峰期流量上限为 15%",
                        "category": "constraint",
                        "tags": ["release"],
                        "importance": 0.8,
                        "source": "api"
                    }),
                )],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.content, "灰度发布高峰期流量上限为 15%");
        assert_eq!(plan.metadata["category"], json!("constraint"));
        assert_eq!(plan.metadata["tags"], json!(["release"]));
        assert_eq!(plan.metadata["importance"], json!(0.8));
        assert_eq!(plan.metadata["memory_kind"], json!("semantic_fact"));
        assert_eq!(plan.mode, WriteMode::Append);

        // Legacy content produces the exact same canonical text default.
        let legacy = plan_write(
            &request("semantic", &[("content", json!("纯文本事实"))]),
            &alice(),
        )
        .unwrap();
        assert_eq!(legacy.content, "纯文本事实");
        assert_eq!(legacy.metadata["category"], json!("fact"));
        assert_eq!(legacy.metadata["tags"], json!([]));
        assert_eq!(legacy.metadata["importance"], json!(0.7));
        assert_eq!(legacy.metadata["source"], json!("api"));

        // Format flaws are salvaged (never 422); text is always preserved.
        let salvaged = plan_write(
            &request(
                "semantic",
                &[(
                    "data",
                    json!({
                        "text": "keep me",
                        "category": "bogus",
                        "importance": 1.5,
                        "tags": "release, canary",
                        "occurred_at": "yesterday",
                        "valid_from": "2027-01-03T00:00:00Z",
                        "valid_until": "2027-01-02T00:00:00Z"
                    }),
                )],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(salvaged.content, "keep me");
        assert_eq!(salvaged.metadata["category"], json!("fact"));
        assert_eq!(salvaged.metadata["importance"], json!(1.0));
        assert_eq!(salvaged.metadata["tags"], json!(["release", "canary"]));
        assert_eq!(salvaged.metadata["occurred_at"], Value::Null);
        assert_eq!(salvaged.metadata["valid_from"], Value::Null);
        assert_eq!(salvaged.metadata["valid_until"], Value::Null);

        assert_eq!(
            plan_write(
                &request("semantic", &[("data", json!({"text": "   "}))]),
                &alice()
            )
            .unwrap_err()
            .code,
            422
        );
        assert_eq!(
            plan_write(&request("semantic", &[]), &alice())
                .unwrap_err()
                .code,
            422
        );
    }

    #[test]
    fn preferences_preserve_native_json_and_validate_type() {
        for value in [
            json!(15),
            json!(true),
            json!("15"),
            json!({"a": 1}),
            Value::Null,
        ] {
            let plan = plan_write(
                &request(
                    "preferences",
                    &[("data", json!({"key": " k ", "value": value}))],
                ),
                &alice(),
            )
            .unwrap();
            assert_eq!(plan.metadata["value"], value);
            assert_eq!(
                plan.metadata["type"],
                json!(byrag_types::value_json_type(&value))
            );
            assert_eq!(plan.pref_key.as_deref(), Some("k"));
            assert_eq!(plan.logical_key.as_deref(), Some("preferences:alice:k"));
            assert_eq!(plan.mode, WriteMode::ReplaceInFile);
        }
        let mismatch = plan_write(
            &request(
                "preferences",
                &[("data", json!({"key": "k", "value": "15", "type": "number"}))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(mismatch.metadata["type"], json!("string"));
        let null_val = plan_write(
            &request("preferences", &[("data", json!({"key": "k"}))]),
            &alice(),
        )
        .unwrap();
        assert_eq!(null_val.metadata["value"], Value::Null);
        assert_eq!(null_val.metadata["type"], json!("null"));
        let meta_only = plan_write(
            &request("preferences", &[("metadata", json!({"key": "k"}))]),
            &alice(),
        )
        .unwrap();
        assert_eq!(meta_only.metadata["value"], Value::Null);
        assert_eq!(
            plan_write(&request("preferences", &[]), &alice())
                .unwrap_err()
                .code,
            422
        );
        // Legacy metadata.value fallback.
        let legacy = plan_write(
            &request(
                "preferences",
                &[("metadata", json!({"key": "lang", "value": "zh-CN"}))],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(legacy.metadata["value"], json!("zh-CN"));
        assert_eq!(legacy.metadata["type"], json!("string"));
        // Legacy string content fallback.
        let content_plan = plan_write(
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
        assert_eq!(content_plan.metadata["value"], json!("dark"));
    }

    #[test]
    fn stm_canonical_normalization_and_turn_validation() {
        let plan = plan_write(
            &request(
                "stm",
                &[
                    ("conversation_id", json!("conv-1")),
                    (
                        "data",
                        json!({
                            "summary": "今晚只对灰度集群发布",
                            "covers_from_turn": 1,
                            "covers_to_turn": 10,
                            "key_points": ["上限 15%"],
                            "occurred_from": "2027-01-02T09:00:00Z",
                            "occurred_to": "2027-01-02T09:55:00Z"
                        }),
                    ),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(plan.content, "今晚只对灰度集群发布");
        assert_eq!(plan.metadata["summary"], json!("今晚只对灰度集群发布"));
        assert_eq!(
            plan.metadata["stm_summary"]["final_answer"],
            json!("今晚只对灰度集群发布")
        );
        assert_eq!(plan.metadata["covers_from_turn"], json!(1));
        assert_eq!(plan.metadata["covers_to_turn"], json!(10));
        assert_eq!(plan.metadata["occurred_at"], json!("2027-01-02T09:55:00Z"));

        // round_id + chunk_rounds derive range.
        let derived = plan_write(
            &request(
                "stm",
                &[
                    ("conversation_id", json!("conv-1")),
                    ("content", json!("s")),
                    ("metadata", json!({"round_id": "10", "chunk_rounds": 4})),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(derived.metadata["covers_from_turn"], json!(7));
        assert_eq!(derived.metadata["covers_to_turn"], json!(10));
        assert_eq!(derived.metadata["round_id"], json!("10"));

        // metadata.stm_summary.final_answer fallback works.
        let legacy = plan_write(
            &request(
                "stm",
                &[(
                    "metadata",
                    json!({
                        "conversation_id": "c2",
                        "stm_summary": {"final_answer": "legacy summary"}
                    }),
                )],
            ),
            &alice(),
        )
        .unwrap();
        assert_eq!(legacy.content, "legacy summary");

        let inverted = plan_write(
            &request("stm", &[("conversation_id", json!("c")), ("data", json!({
                "summary": "ok", "covers_from_turn": 8, "covers_to_turn": 4,
                "occurred_from": "2027-01-02T10:00:00Z", "occurred_to": "2027-01-02T09:00:00Z"
            }))]),
            &alice(),
        )
        .unwrap();
        assert_eq!(inverted.metadata["covers_from_turn"], Value::Null);
        assert_eq!(inverted.metadata["covers_to_turn"], Value::Null);
        assert_eq!(inverted.metadata["occurred_from"], Value::Null);
        assert_eq!(inverted.metadata["occurred_to"], Value::Null);
        assert_eq!(inverted.metadata["summary"], json!("ok"));

        // Blank summary inside a non-null data object stringifies data rather than losing memory.
        let stringified = plan_write(
            &request(
                "stm",
                &[
                    ("conversation_id", json!("c")),
                    ("data", json!({"summary": "  "})),
                ],
            ),
            &alice(),
        )
        .unwrap();
        assert!(!stringified.content.is_empty());
        assert_eq!(
            plan_write(
                &request(
                    "stm",
                    &[("conversation_id", json!("c")), ("data", Value::Null)]
                ),
                &alice()
            )
            .unwrap_err()
            .code,
            422
        );
        assert_eq!(
            plan_write(
                &request("stm", &[("conversation_id", json!("c"))]),
                &alice()
            )
            .unwrap_err()
            .code,
            422
        );
        assert_eq!(
            plan_write(
                &request(
                    "stm",
                    &[
                        ("conversation_id", json!("c")),
                        ("content", json!("ok")),
                        ("ttl_s", json!(0))
                    ]
                ),
                &alice()
            )
            .unwrap_err()
            .code,
            422
        );
    }
}
