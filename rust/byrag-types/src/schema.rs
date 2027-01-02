//! Canonical JSON schemas for the three supported memory tiers
//! (`preferences`, `semantic`, `stm`) and shared bitemporal/timestamp helpers.
//!
//! Every `data` object emitted on search hits, retrieve lanes and `stm` `/read`
//! items has a **fixed key set**: nullable keys are always present with `null`
//! (never omitted), `superseded_by` lives in `metadata` only, and all timestamps
//! use UTC second-precision ISO 8601 ending in `Z` (`YYYY-MM-DDTHH:MM:SSZ`).

use chrono::{DateTime, SecondsFormat, TimeZone, Utc};
use serde_json::{json, Map, Value};

use crate::contract::Metadata;
use crate::error::{ApiError, ApiResult};

/// The canonical memory tiers, in declaration order.
pub const CANONICAL_TIERS: [&str; 3] = ["preferences", "semantic", "stm"];

/// Exact `data` keys for `preferences` (11 keys).
pub const PREFERENCE_DATA_KEYS: [&str; 11] = [
    "key",
    "value",
    "type",
    "user_id",
    "valid_from",
    "valid_until",
    "recorded_at",
    "created_at",
    "updated_at",
    "expires_at",
    "entry_id",
];

/// Exact `data` keys for `semantic` (15 keys).
pub const SEMANTIC_DATA_KEYS: [&str; 15] = [
    "text",
    "category",
    "tags",
    "importance",
    "source",
    "user_id",
    "occurred_at",
    "valid_from",
    "valid_until",
    "recorded_at",
    "created_at",
    "expires_at",
    "supersedes",
    "relationship",
    "entry_id",
];

/// Exact `data` / `stm` `/read` item keys for `stm` (15 keys).
pub const STM_DATA_KEYS: [&str; 15] = [
    "summary",
    "content",
    "covers_from_turn",
    "covers_to_turn",
    "round_id",
    "conversation_id",
    "key_points",
    "occurred_at",
    "occurred_from",
    "occurred_to",
    "recorded_at",
    "created_at",
    "expires_at",
    "relationship",
    "entry_id",
];

/// `true` for the removed legacy memory tiers (`wm` and `graph`, case-insensitive).
pub fn is_removed_tier(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "wm" | "graph")
}

/// Current UTC time formatted as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn now_z_iso() -> String {
    to_z_iso(Utc::now())
}

/// Format a UTC datetime as `YYYY-MM-DDTHH:MM:SSZ`.
pub fn to_z_iso(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Secs, true)
}

/// Parse an ISO 8601 / RFC 3339 string or a positive Unix epoch number into UTC.
///
/// `null` (and blank strings, treated as unset) yields `Ok(None)`; any other
/// invalid value is a `422` naming `field`.
pub fn parse_timestamp_value(value: &Value, field: &str) -> ApiResult<Option<DateTime<Utc>>> {
    let invalid = || {
        ApiError::unprocessable(format!(
            "Invalid timestamp field '{field}'; expected ISO 8601 or unix epoch seconds"
        ))
    };
    match value {
        Value::Null => Ok(None),
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            DateTime::parse_from_rfc3339(trimmed)
                .map(|parsed| Some(parsed.with_timezone(&Utc)))
                .map_err(|_| invalid())
        }
        Value::Number(number) => {
            let secs = number.as_f64().ok_or_else(invalid)?;
            if !secs.is_finite() || secs <= 0.0 {
                return Err(invalid());
            }
            let whole = secs.trunc() as i64;
            let nanos = ((secs - secs.trunc()) * 1_000_000_000.0).round() as u32;
            Utc.timestamp_opt(whole, nanos)
                .single()
                .map(Some)
                .ok_or_else(invalid)
        }
        _ => Err(invalid()),
    }
}

/// Normalized UTC `...Z` string for an optional stored timestamp value.
fn stored_z_iso(metadata: &Metadata, key: &str) -> Option<String> {
    metadata
        .get(key)
        .and_then(|value| parse_timestamp_value(value, key).ok().flatten())
        .map(to_z_iso)
}

fn nested_stored_z_iso(metadata: &Metadata, parent: &str, key: &str) -> Option<String> {
    metadata
        .get(parent)
        .and_then(Value::as_object)
        .and_then(|map| map.get(key))
        .and_then(|value| parse_timestamp_value(value, key).ok().flatten())
        .map(to_z_iso)
}

/// Best-effort conversion of an existing stored timestamp string to UTC `...Z`.
pub fn iso_str_to_z(raw: &str) -> Option<String> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|parsed| to_z_iso(parsed.with_timezone(&Utc)))
}

/// Human-readable rendering of a JSON value for snippets and Markdown bodies.
pub fn value_display(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// JSON type tag of `value` (`string`, `number`, `boolean`, `array`, `object`, `null`).
pub fn value_json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn non_blank_str(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn string_array(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn optional_i64(metadata: &Metadata, nested: Option<&Value>, key: &str) -> Option<i64> {
    let raw = metadata
        .get(key)
        .or_else(|| nested.and_then(|map| map.get(key)))?;
    raw.as_i64().or_else(|| {
        raw.as_str()
            .and_then(|text| text.trim().parse::<i64>().ok())
    })
}

fn entry_id_of(metadata: &Metadata, fallback: &str) -> String {
    non_blank_str(metadata.get("entry_id"))
        .or_else(|| non_blank_str(metadata.get("id")))
        .unwrap_or_else(|| fallback.to_string())
}

fn expires_at_of(metadata: &Metadata) -> Option<String> {
    stored_z_iso(metadata, "expires_at").or_else(|| {
        metadata
            .get("expires_at_s")
            .and_then(Value::as_f64)
            .filter(|secs| secs.is_finite() && *secs > 0.0)
            .and_then(|secs| Utc.timestamp_opt(secs.trunc() as i64, 0).single())
            .map(to_z_iso)
    })
}

fn recorded_at_of(metadata: &Metadata, fallback: &str) -> String {
    stored_z_iso(metadata, "recorded_at")
        .or_else(|| stored_z_iso(metadata, "updated_at"))
        .or_else(|| stored_z_iso(metadata, "created_at"))
        .or_else(|| iso_str_to_z(fallback))
        .unwrap_or_else(|| fallback.to_string())
}

fn created_at_of(metadata: &Metadata, fallback: &str) -> String {
    stored_z_iso(metadata, "created_at")
        .or_else(|| iso_str_to_z(fallback))
        .unwrap_or_else(|| fallback.to_string())
}

/// Build the locked 11-key canonical `data` object for a `preferences` entry.
pub fn canonical_preference_data(
    metadata: &Metadata,
    row_created_at: &str,
    row_entry_id: &str,
) -> Value {
    let value = metadata.get("value").cloned().unwrap_or(Value::Null);
    let recorded_at = recorded_at_of(metadata, row_created_at);
    let updated_at = stored_z_iso(metadata, "updated_at").unwrap_or_else(|| recorded_at.clone());
    json!({
        "key": non_blank_str(metadata.get("key")).unwrap_or_default(),
        "type": value_json_type(&value),
        "value": value,
        "user_id": metadata.get("user_id").and_then(Value::as_str).unwrap_or(""),
        "valid_from": stored_z_iso(metadata, "valid_from"),
        "valid_until": stored_z_iso(metadata, "valid_until"),
        "recorded_at": recorded_at,
        "created_at": created_at_of(metadata, row_created_at),
        "updated_at": updated_at,
        "expires_at": expires_at_of(metadata),
        "entry_id": entry_id_of(metadata, row_entry_id),
    })
}

/// Single-valued relationship predicates for which `auto_supersede: true`
/// replaces older active `semantic` facts with the same subject + relation and a
/// different object. Multi-valued relations (`depends_on`, `calls`, `uses`, …)
/// are NEVER auto-superseded because an entity can have many such relations.
pub const SINGLE_VALUED_RELATIONS: [&str; 4] =
    ["hosted_in", "deployed_in", "reports_to", "belongs_to"];

fn has_cjk(text: &str) -> bool {
    text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
}

/// Canonicalize a relationship predicate:
/// 1. trim; map built-in aliases (English case-insensitive, Chinese exact) to
///    canonical snake_case predicates (`depends_on`, `hosted_in`, …);
/// 2. for non-Chinese strings: lowercase, replace spaces/hyphens with `_`,
///    collapse repeated `_` and trim leading/trailing `_`;
/// 3. CJK strings not in the map are kept verbatim after trim (≤64 chars).
pub fn canonicalize_relation(raw: &str) -> ApiResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 64 {
        return Err(ApiError::unprocessable(
            "relation must be a non-empty string of at most 64 characters",
        ));
    }
    let lower = trimmed.to_ascii_lowercase();
    let mapped: Option<&str> = match lower.as_str() {
        "depends on" | "depends-on" | "depends_on" => Some("depends_on"),
        "hosted in" | "hosted-in" | "hosted_in" => Some("hosted_in"),
        "deployed in" | "deployed-in" | "deployed_in" => Some("deployed_in"),
        "calls" => Some("calls"),
        "uses" => Some("uses"),
        "owned by" | "owned-by" | "owned_by" => Some("owned_by"),
        "reports to" | "reports-to" | "reports_to" => Some("reports_to"),
        "part of" | "part-of" | "part_of" => Some("part_of"),
        "caused by" | "caused-by" | "caused_by" => Some("caused_by"),
        "leads to" | "leads-to" | "leads_to" => Some("leads_to"),
        "belongs to" | "belongs-to" | "belongs_to" => Some("belongs_to"),
        "依赖" | "依赖于" => Some("depends_on"),
        "托管于" | "托管在" => Some("hosted_in"),
        "部署于" | "部署在" => Some("hosted_in"),
        "调用" | "调用方" => Some("calls"),
        "使用" => Some("uses"),
        "负责人" | "负责" | "拥有" => Some("owned_by"),
        "汇报给" => Some("reports_to"),
        "属于" => Some("belongs_to"),
        "组成部分" => Some("part_of"),
        "由...引起" | "起因" => Some("caused_by"),
        "导致" => Some("leads_to"),
        _ => None,
    };
    if let Some(canonical) = mapped {
        return Ok(canonical.to_string());
    }
    if has_cjk(trimmed) {
        return Ok(trimmed.to_string());
    }
    let mut snake = String::with_capacity(lower.len());
    for ch in lower.chars() {
        if ch == ' ' || ch == '-' || ch == '_' || ch.is_whitespace() {
            if !snake.is_empty() && !snake.ends_with('_') {
                snake.push('_');
            }
        } else {
            snake.push(ch);
        }
    }
    let result = snake.trim_matches('_').to_string();
    if result.is_empty() || result.chars().count() > 64 {
        return Err(ApiError::unprocessable(
            "relation must normalize to a non-empty identifier of at most 64 characters",
        ));
    }
    Ok(result)
}

/// Validate and normalize a `relationship` value to `{subject, relation, object}` or `null`.
///
/// Accepted input aliases: `predicate` / `rel` -> `relation`, `obj` -> `object`.
/// `relation` is canonicalized via [`canonicalize_relation`]; `subject` and
/// `object` preserve case (trimmed, ≤256 chars each). Extra keys are dropped.
/// Non-null non-object values are `422`.
pub fn normalize_relationship(value: &Value) -> ApiResult<Value> {
    if value.is_null() {
        return Ok(Value::Null);
    }
    let invalid = |why: &str| ApiError::unprocessable(format!("Invalid relationship: {why}"));
    let Some(obj) = value.as_object() else {
        return Err(invalid(
            "must be an object with subject, relation and object strings, or null",
        ));
    };
    let pick_str = |primary: &str, aliases: &[&str]| -> Option<String> {
        std::iter::once(primary)
            .chain(aliases.iter().copied())
            .find_map(|key| obj.get(key).and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let subject =
        pick_str("subject", &[]).ok_or_else(|| invalid("requires a non-empty string 'subject'"))?;
    let raw_relation = pick_str("relation", &["predicate", "rel"])
        .ok_or_else(|| invalid("requires a non-empty string 'relation'"))?;
    let object = pick_str("object", &["obj"])
        .ok_or_else(|| invalid("requires a non-empty string 'object'"))?;
    if subject.chars().count() > 256 || object.chars().count() > 256 {
        return Err(invalid(
            "subject and object must each be at most 256 characters",
        ));
    }
    let relation = canonicalize_relation(&raw_relation)?;
    Ok(json!({"subject": subject, "relation": relation, "object": object}))
}

/// Best-effort projection of stored `metadata.relationship` (already normalized on write).
pub fn stored_relationship(metadata: &Metadata) -> Value {
    metadata
        .get("relationship")
        .and_then(|v| normalize_relationship(v).ok())
        .filter(|v| !v.is_null())
        .unwrap_or(Value::Null)
}

/// Tolerant `relationship` normalization for **writes** (LLM output salvage):
/// * `null` / absent -> `null`;
/// * object with non-blank `subject` and `object` (aliases `obj`) -> `{subject, relation, object}`
///   where missing/blank `relation` (or `predicate`/`rel`) defaults to `"related_to"`
///   and is canonicalized; overlong `subject`/`object` (>256 chars) are truncated;
/// * string `"A relation B"` (exactly 3 whitespace-separated non-empty tokens) -> parsed triple;
/// * any other malformed value -> `(Value::Null, raw_string_or_none)` so caller can
///   stash the raw text in `metadata.relationship_text` without ever failing the write.
pub fn salvage_relationship(value: &Value) -> (Value, Option<String>) {
    if value.is_null() {
        return (Value::Null, None);
    }
    let truncate_chars = |s: &str, max: usize| -> String { s.chars().take(max).collect() };
    match value {
        Value::Object(obj) => {
            let get_str = |keys: &[&str]| -> Option<String> {
                keys.iter()
                    .find_map(|k| obj.get(*k).and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            };
            let subject = get_str(&["subject"]).map(|s| truncate_chars(&s, 256));
            let object = get_str(&["object", "obj"]).map(|s| truncate_chars(&s, 256));
            if let (Some(subject), Some(object)) = (subject, object) {
                let raw_rel = get_str(&["relation", "predicate", "rel"])
                    .unwrap_or_else(|| "related_to".to_string());
                let relation =
                    canonicalize_relation(&raw_rel).unwrap_or_else(|_| "related_to".to_string());
                return (
                    json!({"subject": subject, "relation": relation, "object": object}),
                    None,
                );
            }
            (Value::Null, None)
        }
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return (Value::Null, None);
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() == 3 {
                let relation =
                    canonicalize_relation(parts[1]).unwrap_or_else(|_| "related_to".to_string());
                let subj = truncate_chars(parts[0], 256);
                let obj = truncate_chars(parts[2], 256);
                if subj.chars().count() > 0 && obj.chars().count() > 0 {
                    return (
                        json!({"subject": subj, "relation": relation, "object": obj}),
                        Some(trimmed.to_string()),
                    );
                }
            }
            (Value::Null, Some(trimmed.to_string()))
        }
        other => (Value::Null, Some(other.to_string())),
    }
}

/// Tolerant timestamp normalization for writes: valid ISO/epoch -> `Some("...Z")`,
/// anything else (unparseable string, bool, negative epoch) -> `None` (`null`).
pub fn salvage_timestamp(value: &Value) -> Option<String> {
    parse_timestamp_value(value, "ts")
        .ok()
        .flatten()
        .map(to_z_iso)
}

/// Tolerant `category` normalization: case-insensitive, known synonyms mapped,
/// unknown / non-string -> `"fact"`.
pub fn salvage_category(value: Option<&Value>) -> &'static str {
    let Some(raw) = value.and_then(Value::as_str).map(str::trim) else {
        return "fact";
    };
    match raw.to_ascii_lowercase().as_str() {
        "fact" => "fact",
        "decision" | "choice" => "decision",
        "constraint" | "rule" | "rules" => "constraint",
        "contract" | "interface" | "schema" => "contract",
        _ => "fact",
    }
}

/// Tolerant `tags` normalization: array -> non-empty string items (max 20, each
/// trimmed to <=64 chars); single string -> split on comma/whitespace; else `[]`.
pub fn salvage_tags(value: Option<&Value>) -> Vec<String> {
    let push_tag = |raw: &str, out: &mut Vec<String>| {
        let trimmed = raw.trim();
        if trimmed.is_empty() || out.len() >= 20 {
            return;
        }
        let tag: String = trimmed.chars().take(64).collect();
        if !out.contains(&tag) {
            out.push(tag);
        }
    };
    let mut out = Vec::new();
    match value {
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    push_tag(s, &mut out);
                }
            }
        }
        Some(Value::String(text)) => {
            for part in text.split([',', '，', ' ', '\t', '\n', ';', '；']) {
                push_tag(part, &mut out);
            }
        }
        _ => {}
    }
    out
}

/// Tolerant `importance` normalization: number (or numeric string) clamped into
/// `0.0..=1.0`, non-numeric / non-finite -> `0.7`.
pub fn salvage_importance(value: Option<&Value>) -> f64 {
    let num = match value {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    match num {
        Some(n) if n.is_finite() => n.clamp(0.0, 1.0),
        _ => 0.7,
    }
}

/// Tolerant `key_points` normalization: array of strings -> kept (max 30), else `[]`.
pub fn salvage_key_points(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .take(30)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Filter function for `entity` and `relation` search filters.
/// `entity` matches `relationship.subject` or `relationship.object` via
/// case-insensitive ASCII comparison; `relation` matches the canonical predicate.
pub fn matches_relationship_filter(
    metadata: &Metadata,
    entity: Option<&str>,
    relation: Option<&str>,
) -> bool {
    if entity.is_none() && relation.is_none() {
        return true;
    }
    let Some(rel) = metadata.get("relationship").filter(|v| !v.is_null()) else {
        return false;
    };
    if let Some(want) = entity {
        let subj = rel.get("subject").and_then(Value::as_str).unwrap_or("");
        let obj = rel.get("object").and_then(Value::as_str).unwrap_or("");
        if !(subj.eq_ignore_ascii_case(want) || obj.eq_ignore_ascii_case(want)) {
            return false;
        }
    }
    if let Some(want_rel) = relation {
        let actual = rel.get("relation").and_then(Value::as_str).unwrap_or("");
        if actual != want_rel {
            return false;
        }
    }
    true
}

/// Validate the optional `entity` and `relation` search filters; returns
/// normalized `(entity, relation)`.
pub fn validate_relationship_filters(
    entity: Option<&str>,
    relation: Option<&str>,
) -> ApiResult<(Option<String>, Option<String>)> {
    let entity_norm = match entity.map(str::trim) {
        None => None,
        Some("") => {
            return Err(ApiError::unprocessable(
                "entity must not be empty when provided",
            ))
        }
        Some(text) if text.chars().count() > 256 => {
            return Err(ApiError::unprocessable(
                "entity must be at most 256 characters",
            ))
        }
        Some(text) => Some(text.to_string()),
    };
    let relation_norm = match relation {
        None => None,
        Some(raw) => {
            if raw.trim().is_empty() || raw.trim().chars().count() > 64 {
                return Err(ApiError::unprocessable(
                    "relation must be a non-empty string of at most 64 characters",
                ));
            }
            Some(canonicalize_relation(raw)?)
        }
    };
    Ok((entity_norm, relation_norm))
}

/// Embedding/FTS text enrichment: append relationship triple words (and semantic
/// tags when requested) without changing clean `snippet` / `text` / `summary`.
pub fn enriched_text(metadata: &Metadata, content: &str) -> String {
    let mut out = content.to_string();
    let rel = stored_relationship(metadata);
    if let Some(obj) = rel.as_object() {
        for key in ["subject", "relation", "object"] {
            if let Some(part) = obj
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                out.push(' ');
                out.push_str(part);
            }
        }
    }
    out
}

/// Build the locked 15-key canonical `data` object for a `semantic` entry.
pub fn canonical_semantic_data(
    metadata: &Metadata,
    row_content: &str,
    row_created_at: &str,
    row_entry_id: &str,
) -> Value {
    json!({
        "text": non_blank_str(metadata.get("text")).unwrap_or_else(|| row_content.to_string()),
        "category": non_blank_str(metadata.get("category")).unwrap_or_else(|| "fact".to_string()),
        "tags": string_array(metadata.get("tags")),
        "importance": metadata.get("importance").and_then(Value::as_f64).unwrap_or(0.7),
        "source": non_blank_str(metadata.get("source")).unwrap_or_else(|| "api".to_string()),
        "user_id": metadata.get("user_id").and_then(Value::as_str).unwrap_or(""),
        "occurred_at": stored_z_iso(metadata, "occurred_at"),
        "valid_from": stored_z_iso(metadata, "valid_from"),
        "valid_until": stored_z_iso(metadata, "valid_until"),
        "recorded_at": recorded_at_of(metadata, row_created_at),
        "created_at": created_at_of(metadata, row_created_at),
        "expires_at": expires_at_of(metadata),
        "supersedes": string_array(metadata.get("supersedes")),
        "relationship": stored_relationship(metadata),
        "entry_id": entry_id_of(metadata, row_entry_id),
    })
}

/// Canonical summary text of an `stm` row (never empty when content exists).
pub fn stm_summary_text(metadata: &Metadata, row_content: &str) -> String {
    let nested = metadata.get("stm_summary");
    non_blank_str(metadata.get("summary"))
        .or_else(|| nested.and_then(|obj| non_blank_str(obj.get("summary"))))
        .or_else(|| nested.and_then(|obj| non_blank_str(obj.get("final_answer"))))
        .or_else(|| nested.and_then(|obj| non_blank_str(obj.get("content"))))
        .unwrap_or_else(|| row_content.to_string())
}

/// Derive `(covers_from_turn, covers_to_turn)` from explicit fields or
/// `round_id` / `chunk_rounds` metadata (checking `stm_summary` too).
pub fn stm_turn_range(metadata: &Metadata) -> (Option<i64>, Option<i64>) {
    let nested = metadata.get("stm_summary");
    let from = optional_i64(metadata, nested, "covers_from_turn");
    let to = optional_i64(metadata, nested, "covers_to_turn");
    if from.is_some() || to.is_some() {
        return (from, to.or(from));
    }
    let round = optional_i64(metadata, nested, "round_id").or_else(|| {
        metadata
            .get("round_id")
            .or_else(|| nested.and_then(|obj| obj.get("round_id")))
            .and_then(Value::as_str)
            .and_then(|text| text.trim().parse::<i64>().ok())
    });
    match round {
        Some(end) if end >= 1 => {
            let chunk = optional_i64(metadata, nested, "chunk_rounds")
                .or_else(|| optional_i64(metadata, nested, "covered_turns"));
            let start = chunk
                .filter(|count| *count >= 1)
                .map(|count| (end - count + 1).max(1))
                .unwrap_or(end);
            (Some(start), Some(end))
        }
        _ => (None, None),
    }
}

/// Build the locked 15-key canonical STM object used for BOTH `stm` `data`
/// and `stm` `/read` items.
pub fn canonical_stm_data(
    metadata: &Metadata,
    row_content: &str,
    row_created_at: &str,
    row_entry_id: &str,
) -> Value {
    let summary = stm_summary_text(metadata, row_content);
    let nested = metadata.get("stm_summary");
    let (covers_from_turn, covers_to_turn) = stm_turn_range(metadata);
    let round_id = metadata
        .get("round_id")
        .or_else(|| nested.and_then(|obj| obj.get("round_id")))
        .and_then(|value| match value {
            Value::String(text) if !text.trim().is_empty() => Some(text.trim().to_string()),
            Value::Number(number) => Some(number.to_string()),
            _ => None,
        });
    let occurred_from = stored_z_iso(metadata, "occurred_from")
        .or_else(|| nested_stored_z_iso(metadata, "stm_summary", "occurred_from"));
    let occurred_to = stored_z_iso(metadata, "occurred_to")
        .or_else(|| nested_stored_z_iso(metadata, "stm_summary", "occurred_to"));
    let occurred_at = stored_z_iso(metadata, "occurred_at")
        .or_else(|| nested_stored_z_iso(metadata, "stm_summary", "occurred_at"))
        .or_else(|| occurred_to.clone());
    let key_points = metadata
        .get("key_points")
        .or_else(|| nested.and_then(|obj| obj.get("key_points")));

    json!({
        "summary": summary,
        "content": summary,
        "covers_from_turn": covers_from_turn,
        "covers_to_turn": covers_to_turn,
        "round_id": round_id,
        "conversation_id": non_blank_str(metadata.get("conversation_id"))
            .or_else(|| nested.and_then(|obj| non_blank_str(obj.get("conversation_id"))))
            .unwrap_or_default(),
        "key_points": string_array(key_points),
        "occurred_at": occurred_at,
        "occurred_from": occurred_from,
        "occurred_to": occurred_to,
        "recorded_at": recorded_at_of(metadata, row_created_at),
        "created_at": created_at_of(metadata, row_created_at),
        "expires_at": expires_at_of(metadata),
        "relationship": stored_relationship(metadata),
        "entry_id": entry_id_of(metadata, row_entry_id),
    })
}

/// Canonical `stm` `/read` item (alias of [`canonical_stm_data`], 15 keys).
pub fn canonical_stm_item(
    metadata: &Metadata,
    row_content: &str,
    row_created_at: &str,
    row_entry_id: &str,
) -> Value {
    canonical_stm_data(metadata, row_content, row_created_at, row_entry_id)
}

/// Build the tier-specific canonical `data` object from an entry's metadata and body.
pub fn canonical_data_for_tier(
    tier: crate::tier::Tier,
    metadata: &Metadata,
    content: &str,
    created_at: &str,
    entry_id: &str,
) -> Value {
    match tier {
        crate::tier::Tier::Preferences => canonical_preference_data(metadata, created_at, entry_id),
        crate::tier::Tier::Semantic => {
            canonical_semantic_data(metadata, content, created_at, entry_id)
        }
        crate::tier::Tier::Stm => canonical_stm_data(metadata, content, created_at, entry_id),
    }
}

/// Empty object helper for callers constructing fresh metadata maps.
pub fn new_metadata_map() -> Metadata {
    Map::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tier::Tier;

    fn keys_of(value: &Value) -> std::collections::BTreeSet<String> {
        value.as_object().unwrap().keys().cloned().collect()
    }

    #[test]
    fn locked_key_sets_match_for_all_three_tiers() {
        let meta = Metadata::new();
        let pref =
            canonical_data_for_tier(Tier::Preferences, &meta, "", "2027-01-02T10:00:00Z", "e1");
        assert_eq!(
            keys_of(&pref),
            PREFERENCE_DATA_KEYS
                .iter()
                .map(|k| k.to_string())
                .collect::<std::collections::BTreeSet<_>>()
        );
        let sem =
            canonical_data_for_tier(Tier::Semantic, &meta, "body", "2027-01-02T10:00:00Z", "e1");
        assert_eq!(
            keys_of(&sem),
            SEMANTIC_DATA_KEYS
                .iter()
                .map(|k| k.to_string())
                .collect::<std::collections::BTreeSet<_>>()
        );
        let stm = canonical_data_for_tier(Tier::Stm, &meta, "sum", "2027-01-02T10:00:00Z", "e1");
        assert_eq!(
            keys_of(&stm),
            STM_DATA_KEYS
                .iter()
                .map(|k| k.to_string())
                .collect::<std::collections::BTreeSet<_>>()
        );
        assert!(stm.get("metadata").is_none());
        assert!(stm.get("user_id").is_none());
        assert!(stm.get("superseded_by").is_none());
        assert_eq!(stm["content"], stm["summary"]);
        assert_eq!(stm["summary"], json!("sum"));
    }

    #[test]
    fn timestamp_parsing_accepts_offsets_and_epochs_and_rejects_garbage() {
        assert_eq!(
            to_z_iso(
                parse_timestamp_value(&json!("2027-01-02T18:15:30+08:00"), "occurred_at")
                    .unwrap()
                    .unwrap()
            ),
            "2027-01-02T10:15:30Z"
        );
        assert_eq!(
            to_z_iso(
                parse_timestamp_value(&json!(1_767_225_600), "occurred_at")
                    .unwrap()
                    .unwrap()
            ),
            "2026-01-01T00:00:00Z"
        );
        assert_eq!(parse_timestamp_value(&Value::Null, "x").unwrap(), None);
        for bad in [json!("not-a-date"), json!(-5), json!(true), json!([1])] {
            assert_eq!(
                parse_timestamp_value(&bad, "occurred_at").unwrap_err().code,
                422
            );
        }
    }

    #[test]
    fn preference_value_keeps_native_json_type() {
        for value in [
            json!("123"),
            json!(123),
            json!(true),
            json!(null),
            json!({"a": 1}),
        ] {
            let mut meta = Metadata::new();
            meta.insert("value".into(), value.clone());
            meta.insert("key".into(), json!("k"));
            let data = canonical_preference_data(&meta, "2027-01-02T10:00:00Z", "e");
            assert_eq!(data["value"], value);
            assert_eq!(data["type"], json!(value_json_type(&value)));
        }
    }

    #[test]
    fn stm_turn_range_derives_from_round_id_and_chunk_rounds() {
        let mut meta = Metadata::new();
        meta.insert("round_id".into(), json!(10));
        meta.insert("chunk_rounds".into(), json!(4));
        assert_eq!(stm_turn_range(&meta), (Some(7), Some(10)));
        meta.insert("covers_from_turn".into(), json!(1));
        meta.insert("covers_to_turn".into(), json!(5));
        assert_eq!(stm_turn_range(&meta), (Some(1), Some(5)));
    }
}
