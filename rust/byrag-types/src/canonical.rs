//! Canonical memory format validation and tolerant normalization.
//!
//! Single pure, unit-testable module used by every write path:
//!
//! * [`validate_data_for_tier`] — strict schema inspection returning a list of
//!   human-readable **issues** (never rejects by itself);
//! * [`normalize_preference`], [`normalize_semantic`], [`normalize_stm`] —
//!   tolerant field-level salvage returning canonical typed values plus the
//!   format notes for repaired non-null fields;
//! * [`normalize_relationship`] — tolerant `relationship` canonicalizer (`Some`
//!   3-key object with normalized `subject`/`relation`/`object`, or `None` when
//!   unsalvageable so caller stores `null`).
//!
//! ## Salvage policy (never lose meaningful memory text)
//!
//! * **Never 422 over format flaws**: non-ISO timestamps become `null`, inverted
//!   windows become `null` on both sides, out-of-range `importance` clamps to
//!   `0.0..=1.0`, unknown `category` becomes `"fact"` (synonyms mapped), string
//!   `tags` split on comma/whitespace, `relationship` defaults `relation` to
//!   `"related_to"` or falls back to `null`.
//! * **Hard `422` ONLY for**:
//!   1. removed tiers (`wm`, `graph`) or removed `target`s;
//!   2. totally missing/blank memory text after every fallback;
//!   3. missing `preferences` key after every fallback.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::contract::Metadata;
use crate::error::{ApiError, ApiResult};
use crate::schema::{
    canonicalize_relation, salvage_category, salvage_importance, salvage_key_points,
    salvage_relationship, salvage_tags, salvage_timestamp, value_json_type,
};
use crate::tier::Tier;

/// Maximum notes recorded in `metadata.format_notes`.
pub const MAX_FORMAT_NOTES: usize = 5;

/// Canonical `preferences` value produced by [`normalize_preference`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalPreference {
    /// Whitespace-normalized preference key.
    pub key: String,
    /// Native JSON value (`"123"` stays string, `123` stays number).
    pub value: Value,
    /// JSON type tag of `value`.
    pub value_type: &'static str,
    /// Effective ISO window start (`null` when absent/repaired).
    pub valid_from: Option<String>,
    /// Effective ISO window end (`null` when absent/repaired).
    pub valid_until: Option<String>,
    /// Explicit expiry ISO string (`null` unless set and valid).
    pub expires_at: Option<String>,
    /// Short human-readable notes for any repaired non-null fields.
    pub notes: Vec<String>,
}

/// Canonical `semantic` value produced by [`normalize_semantic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalSemantic {
    /// Clean primary fact text.
    pub text: String,
    /// Canonical category (`fact` | `decision` | `constraint` | `contract`).
    pub category: String,
    /// Normalized tag list (<=20 items).
    pub tags: Vec<String>,
    /// Clamped importance in `0.0..=1.0`.
    pub importance: f64,
    /// Source label (`api` default).
    pub source: String,
    /// Event time ISO `...Z` or `null`.
    pub occurred_at: Option<String>,
    /// Valid window start ISO or `null`.
    pub valid_from: Option<String>,
    /// Valid window end ISO or `null`.
    pub valid_until: Option<String>,
    /// Explicit expiry ISO or `null`.
    pub expires_at: Option<String>,
    /// Entry ids this entry explicitly supersedes.
    pub supersedes: Vec<String>,
    /// Canonical 3-key relationship object or `Value::Null`.
    pub relationship: Value,
    /// Raw relationship string when the LLM supplied non-object relationship text.
    pub relationship_text: Option<String>,
    /// Repair notes.
    pub notes: Vec<String>,
}

/// Canonical `stm` value produced by [`normalize_stm`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalStm {
    /// Clean summary text (also mirrored into `content`).
    pub summary: String,
    /// Validated conversation id.
    pub conversation_id: String,
    /// Coverage start turn (`None` when unknown/repaired).
    pub covers_from_turn: Option<u64>,
    /// Coverage end turn (`None` when unknown/repaired).
    pub covers_to_turn: Option<u64>,
    /// Optional round label.
    pub round_id: Option<String>,
    /// Key points (<=30 strings).
    pub key_points: Vec<String>,
    /// Representative event time ISO (`occurred_at` or `occurred_to`).
    pub occurred_at: Option<String>,
    /// Event span start ISO.
    pub occurred_from: Option<String>,
    /// Event span end ISO.
    pub occurred_to: Option<String>,
    /// Canonical relationship object or `Value::Null`.
    pub relationship: Value,
    /// Raw relationship string when non-object.
    pub relationship_text: Option<String>,
    /// Repair notes.
    pub notes: Vec<String>,
}

fn non_blank_str(v: Option<&Value>) -> Option<&str> {
    v.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn is_valid_time(v: &Value) -> bool {
    if v.is_null() {
        return true;
    }
    if let Value::String(s) = v {
        if s.trim().is_empty() {
            return true;
        }
    }
    salvage_timestamp(v).is_some()
}

/// Tolerant `relationship` normalizer returning `Some` 3-key object or `None`
/// (unsalvageable values map to JSON `null` in metadata/data by callers).
pub fn normalize_relationship(value: &Value) -> Option<Value> {
    let (val, _) = salvage_relationship(value);
    if val.is_null() {
        None
    } else {
        Some(val)
    }
}

/// Strict inspection of a tier's canonical `data` object: returns a list of
/// format issues found on non-null fields (empty list means clean canonical input).
pub fn validate_data_for_tier(tier: Tier, data: &Value) -> Vec<String> {
    if data.is_null() {
        return Vec::new();
    }
    let mut issues = Vec::new();
    let Some(obj) = data.as_object() else {
        issues.push(format!("{} data is not a JSON object", tier.as_str()));
        return issues;
    };

    let check_time = |field: &str, issues: &mut Vec<String>| {
        if let Some(v) = obj.get(field) {
            if !is_valid_time(v) {
                issues.push(format!("{field} not valid ISO 8601 or unix epoch"));
            }
        }
    };

    let check_window = |from_key: &str, to_key: &str, issues: &mut Vec<String>| {
        if let (Some(f_iso), Some(t_iso)) = (
            obj.get(from_key).and_then(salvage_timestamp),
            obj.get(to_key).and_then(salvage_timestamp),
        ) {
            if f_iso >= t_iso {
                issues.push(format!("{from_key} >= {to_key}"));
            }
        }
    };

    match tier {
        Tier::Preferences => {
            if non_blank_str(obj.get("key")).is_none() {
                issues.push("preferences.key missing or not a non-empty string".to_string());
            }
            if !obj.contains_key("value") {
                issues.push("preferences.value missing".to_string());
            } else if let Some(declared) = obj.get("type").and_then(Value::as_str) {
                let actual = value_json_type(&obj["value"]);
                if declared.trim() != actual {
                    issues.push(format!(
                        "preferences.type '{declared}' != actual '{actual}'"
                    ));
                }
            }
            check_time("valid_from", &mut issues);
            check_time("valid_until", &mut issues);
            check_time("expires_at", &mut issues);
            check_window("valid_from", "valid_until", &mut issues);
        }
        Tier::Semantic => {
            if non_blank_str(obj.get("text")).is_none() {
                issues.push("semantic.text missing or not a non-blank string".to_string());
            }
            if let Some(cat) = obj.get("category") {
                if !cat.is_null() {
                    let ok = cat.as_str().is_some_and(|s| {
                        matches!(s, "fact" | "decision" | "constraint" | "contract")
                    });
                    if !ok {
                        issues.push(format!(
                            "category {cat} not in enum [fact, decision, constraint, contract]"
                        ));
                    }
                }
            }
            if let Some(tags) = obj.get("tags") {
                if !tags.is_null() {
                    let ok = tags.as_array().is_some_and(|arr| {
                        arr.len() <= 20
                            && arr.iter().all(|t| {
                                t.as_str().is_some_and(|s| {
                                    !s.trim().is_empty() && s.trim().chars().count() <= 64
                                })
                            })
                    });
                    if !ok {
                        issues.push(
                            "tags not an array of <=20 non-empty strings (<=64 chars)".to_string(),
                        );
                    }
                }
            }
            if let Some(imp) = obj.get("importance") {
                if !imp.is_null() {
                    let ok = imp
                        .as_f64()
                        .is_some_and(|n| n.is_finite() && (0.0..=1.0).contains(&n));
                    if !ok {
                        issues.push(format!("importance {imp} outside 0.0..=1.0"));
                    }
                }
            }
            check_time("occurred_at", &mut issues);
            check_time("valid_from", &mut issues);
            check_time("valid_until", &mut issues);
            check_time("expires_at", &mut issues);
            check_window("valid_from", "valid_until", &mut issues);
            if let Some(rel) = obj.get("relationship") {
                check_strict_relationship(rel, &mut issues);
            }
            if let Some(src) = obj.get("source") {
                if !src.is_null() && non_blank_str(Some(src)).is_none() {
                    issues.push("source is not a non-empty string".to_string());
                }
            }
        }
        Tier::Stm => {
            let has_summary = non_blank_str(obj.get("summary")).is_some()
                || non_blank_str(obj.get("text")).is_some();
            if !has_summary {
                issues.push("stm.summary missing or blank".to_string());
            }
            let from_u = obj
                .get("covers_from_turn")
                .filter(|v| !v.is_null())
                .and_then(Value::as_u64);
            let to_u = obj
                .get("covers_to_turn")
                .filter(|v| !v.is_null())
                .and_then(Value::as_u64);
            if let Some(f) = obj.get("covers_from_turn").filter(|v| !v.is_null()) {
                if from_u.filter(|n| *n >= 1).is_none() {
                    issues.push(format!(
                        "covers_from_turn {f} invalid (expected integer >= 1)"
                    ));
                }
            }
            if let Some(t) = obj.get("covers_to_turn").filter(|v| !v.is_null()) {
                if to_u.filter(|n| *n >= 1).is_none() {
                    issues.push(format!(
                        "covers_to_turn {t} invalid (expected integer >= 1)"
                    ));
                }
            }
            if let (Some(f), Some(t)) = (from_u, to_u) {
                if t < f {
                    issues.push("covers_to_turn < covers_from_turn".to_string());
                }
            }
            check_time("occurred_at", &mut issues);
            check_time("occurred_from", &mut issues);
            check_time("occurred_to", &mut issues);
            check_time("expires_at", &mut issues);
            if let (Some(f), Some(t)) = (
                obj.get("occurred_from").and_then(salvage_timestamp),
                obj.get("occurred_to").and_then(salvage_timestamp),
            ) {
                if f > t {
                    issues.push("occurred_from > occurred_to".to_string());
                }
            }
            if let Some(kp) = obj.get("key_points") {
                if !kp.is_null() {
                    let ok = kp
                        .as_array()
                        .is_some_and(|arr| arr.len() <= 30 && arr.iter().all(Value::is_string));
                    if !ok {
                        issues.push("key_points not an array of <=30 strings".to_string());
                    }
                }
            }
            if let Some(rel) = obj.get("relationship") {
                check_strict_relationship(rel, &mut issues);
            }
        }
    }
    issues
}

fn check_strict_relationship(rel: &Value, issues: &mut Vec<String>) {
    if rel.is_null() {
        return;
    }
    let Some(obj) = rel.as_object() else {
        issues.push("relationship not an object or null".to_string());
        return;
    };
    if non_blank_str(obj.get("subject")).is_none() {
        issues.push("relationship.subject missing or empty".to_string());
    } else if non_blank_str(obj.get("subject")).is_some_and(|s| s.chars().count() > 256) {
        issues.push("relationship.subject exceeds 256 characters".to_string());
    }
    if non_blank_str(obj.get("object")).is_none() {
        issues.push("relationship.object missing or empty".to_string());
    } else if non_blank_str(obj.get("object")).is_some_and(|s| s.chars().count() > 256) {
        issues.push("relationship.object exceeds 256 characters".to_string());
    }
    match obj.get("relation") {
        None | Some(Value::Null) => {
            issues.push("relationship.relation missing; defaulted to related_to".to_string());
        }
        Some(val) => {
            if let Some(raw) = val.as_str() {
                if raw.trim().is_empty() {
                    issues
                        .push("relationship.relation missing; defaulted to related_to".to_string());
                } else if canonicalize_relation(raw).ok().as_deref() != Some(raw.trim()) {
                    issues.push("relationship.relation not canonical snake_case".to_string());
                }
            } else {
                issues.push("relationship.relation not a string".to_string());
            }
        }
    }
    // Extra or alias keys mean input was not strict canonical shape.
    if obj
        .keys()
        .any(|k| !matches!(k.as_str(), "subject" | "relation" | "object"))
    {
        issues.push(
            "relationship contains non-canonical keys (only subject, relation, object allowed)"
                .to_string(),
        );
    }
}

/// Inspect a full [`WriteRequest`]-style input (`data` + `metadata` + `content`)
/// and return the list of strict format issues on non-null provided fields.
pub fn validate_write_input(
    tier: Tier,
    data: Option<&Value>,
    metadata: &Metadata,
    content: &str,
) -> Vec<String> {
    let mut issues = Vec::new();
    match tier {
        Tier::Preferences => {
            if let Some(d) = data.filter(|d| !d.is_null()) {
                issues.extend(validate_data_for_tier(tier, d));
            } else {
                // Legacy path: validate explicit non-null metadata time fields only.
                for field in ["valid_from", "valid_until", "expires_at"] {
                    if let Some(v) = metadata.get(field) {
                        if !is_valid_time(v) {
                            issues.push(format!("{field} not valid ISO 8601 or unix epoch"));
                        }
                    }
                }
            }
        }
        Tier::Semantic => {
            if let Some(d) = data.filter(|d| !d.is_null()) {
                issues.extend(validate_data_for_tier(tier, d));
            } else {
                issues.extend(validate_non_data_fields(
                    metadata,
                    &["occurred_at", "valid_from", "valid_until", "expires_at"],
                    content,
                    true,
                ));
            }
        }
        Tier::Stm => {
            if let Some(d) = data.filter(|d| !d.is_null()) {
                issues.extend(validate_data_for_tier(tier, d));
            } else {
                issues.extend(validate_non_data_fields(
                    metadata,
                    &["occurred_at", "occurred_from", "occurred_to", "expires_at"],
                    content,
                    false,
                ));
            }
        }
    }
    issues.truncate(MAX_FORMAT_NOTES);
    issues
}

fn validate_non_data_fields(
    metadata: &Metadata,
    time_fields: &[&str],
    content: &str,
    check_semantic_extras: bool,
) -> Vec<String> {
    let mut issues = Vec::new();
    for field in time_fields {
        if let Some(v) = metadata.get(*field) {
            if !is_valid_time(v) {
                issues.push(format!("{field} not valid ISO 8601 or unix epoch"));
            }
        }
    }
    if check_semantic_extras {
        let synthetic = json!({
            "text": if content.trim().is_empty() { "fallback" } else { content.trim() },
            "category": metadata.get("category").cloned().unwrap_or(Value::Null),
            "tags": metadata.get("tags").cloned().unwrap_or(Value::Null),
            "importance": metadata.get("importance").cloned().unwrap_or(Value::Null),
            "relationship": metadata.get("relationship").cloned().unwrap_or(Value::Null),
        });
        issues.extend(validate_data_for_tier(Tier::Semantic, &synthetic));
    } else if let Some(rel) = metadata.get("relationship") {
        check_strict_relationship(rel, &mut issues);
    }
    issues.truncate(MAX_FORMAT_NOTES);
    issues
}

/// Normalize a preference input into [`CanonicalPreference`] (tolerant salvage).
pub fn normalize_preference(
    data: Option<&Value>,
    metadata: &Metadata,
    top_key: Option<&str>,
    content: &str,
) -> ApiResult<CanonicalPreference> {
    let data_obj = data.and_then(Value::as_object);
    let pair = data
        .and_then(Value::as_str)
        .and_then(|s| s.split_once(':'))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()));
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
        .or_else(|| top_key.map(str::to_string))
        .or_else(|| pair.as_ref().map(|(k, _)| k.clone()))
        .unwrap_or_default();
    let key = crate::tier::Scope::parse_label(&raw_key)
        .ok()
        .map(|_| raw_key.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_else(|| raw_key.split_whitespace().collect::<Vec<_>>().join(" "));
    if key.is_empty() {
        return Err(ApiError::unprocessable("preferences write requires key"));
    }
    let value = data_obj
        .and_then(|obj| obj.get("value"))
        .cloned()
        .or_else(|| metadata.get("value").cloned())
        .or_else(|| pair.as_ref().map(|(_, v)| Value::String(v.clone())))
        .or_else(|| {
            let c = content.trim();
            (!c.is_empty()).then(|| Value::String(c.to_string()))
        })
        .unwrap_or(Value::Null);

    let notes = validate_write_input(Tier::Preferences, data, metadata, content);
    let valid_from = salvage_time_field(data_obj, metadata, "valid_from");
    let valid_until = salvage_time_field(data_obj, metadata, "valid_until");
    let (valid_from, valid_until) = match (&valid_from, &valid_until) {
        (Some(f), Some(t)) if f >= t => (None, None),
        _ => (valid_from, valid_until),
    };
    let expires_at = salvage_time_field(data_obj, metadata, "expires_at");
    Ok(CanonicalPreference {
        key,
        value_type: value_json_type(&value),
        value,
        valid_from,
        valid_until,
        expires_at,
        notes,
    })
}

fn salvage_time_field(
    data_obj: Option<&serde_json::Map<String, Value>>,
    metadata: &Metadata,
    field: &str,
) -> Option<String> {
    data_obj
        .and_then(|obj| obj.get(field))
        .filter(|v| !v.is_null())
        .or_else(|| metadata.get(field).filter(|v| !v.is_null()))
        .and_then(salvage_timestamp)
}

fn insert_if_repaired_notes(metadata: &mut Metadata, notes: &[String]) {
    metadata.insert(
        "format_repaired".to_string(),
        Value::Bool(!notes.is_empty()),
    );
    if !notes.is_empty() {
        metadata.insert("format_notes".to_string(), json!(notes));
    } else {
        metadata.remove("format_notes");
    }
}

/// Stamp `format_repaired` and (when non-empty) `format_notes` into `metadata`.
pub fn stamp_format_audit(metadata: &mut Metadata, notes: &[String]) {
    insert_if_repaired_notes(metadata, notes);
}

/// Tolerant `normalize_relationship` returning `(Option<Value>, raw_text)` for
/// callers that also want the raw non-object relationship string.
pub fn normalize_relationship_with_raw(value: &Value) -> (Option<Value>, Option<String>) {
    let (val, raw) = salvage_relationship(value);
    if val.is_null() {
        (None, raw)
    } else {
        (Some(val), raw)
    }
}

/// Tolerant `normalize_semantic` returning canonical [`CanonicalSemantic`]
/// (pure: no actor/owner required; `user_id` handled by caller).
pub fn normalize_semantic(
    data: Option<&Value>,
    metadata: &Metadata,
    content: &str,
) -> ApiResult<CanonicalSemantic> {
    let data_obj = data.and_then(Value::as_object);
    let data_str = data.and_then(Value::as_str);
    let raw_text = data_obj
        .and_then(|o| o.get("text"))
        .and_then(Value::as_str)
        .or(data_str)
        .or_else(|| {
            data_obj
                .and_then(|o| o.get("summary"))
                .and_then(Value::as_str)
        })
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if !content.trim().is_empty() {
                content.trim().to_string()
            } else {
                data.filter(|d| !d.is_null())
                    .map(|d| serde_json::to_string(d).unwrap_or_default())
                    .unwrap_or_default()
            }
        });
    let text = raw_text.trim().to_string();
    if text.is_empty() {
        return Err(ApiError::unprocessable(
            "semantic write requires text/content",
        ));
    }
    let mut notes = match data.filter(|d| !d.is_null()) {
        Some(d) => validate_data_for_tier(Tier::Semantic, d),
        None => validate_write_input(Tier::Semantic, None, metadata, &text),
    };
    notes.truncate(MAX_FORMAT_NOTES);

    let category = salvage_category(
        data_obj
            .and_then(|o| o.get("category"))
            .or_else(|| metadata.get("category")),
    )
    .to_string();
    let tags = salvage_tags(
        data_obj
            .and_then(|o| o.get("tags"))
            .or_else(|| metadata.get("tags")),
    );
    let importance = salvage_importance(
        data_obj
            .and_then(|o| o.get("importance"))
            .or_else(|| metadata.get("importance")),
    );
    let source = data_obj
        .and_then(|o| o.get("source"))
        .or_else(|| metadata.get("source"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("api")
        .to_string();
    let time_of = |field: &str| {
        data_obj
            .and_then(|o| o.get(field))
            .filter(|v| !v.is_null())
            .or_else(|| metadata.get(field).filter(|v| !v.is_null()))
            .and_then(salvage_timestamp)
    };
    let occurred_at = time_of("occurred_at");
    let (valid_from, valid_until) = match (time_of("valid_from"), time_of("valid_until")) {
        (Some(f), Some(t)) if f >= t => (None, None),
        pair => pair,
    };
    let expires_at = time_of("expires_at");
    let supersedes = salvage_supersedes(
        data_obj
            .and_then(|o| o.get("supersedes"))
            .or_else(|| metadata.get("supersedes")),
    );
    let (relationship, relationship_text) = normalize_relationship_with_raw(
        data_obj
            .and_then(|o| o.get("relationship"))
            .or_else(|| metadata.get("relationship"))
            .unwrap_or(&Value::Null),
    );
    Ok(CanonicalSemantic {
        text,
        category,
        tags,
        importance,
        source,
        occurred_at,
        valid_from,
        valid_until,
        expires_at,
        supersedes,
        relationship: relationship.unwrap_or(Value::Null),
        relationship_text,
        notes,
    })
}

/// Tolerant `normalize_stm` returning canonical [`CanonicalStm`] (pure).
pub fn normalize_stm(
    data: Option<&Value>,
    metadata: &Metadata,
    conversation_id: &str,
    content: &str,
) -> ApiResult<CanonicalStm> {
    let data_obj = data.and_then(Value::as_object);
    let nested = metadata.get("stm_summary").and_then(Value::as_object);
    let raw_summary = data_obj
        .and_then(|o| o.get("summary"))
        .and_then(Value::as_str)
        .or_else(|| data.and_then(Value::as_str))
        .or_else(|| data_obj.and_then(|o| o.get("text")).and_then(Value::as_str))
        .or_else(|| {
            nested
                .and_then(|o| o.get("final_answer"))
                .and_then(Value::as_str)
        })
        .or_else(|| {
            nested
                .and_then(|o| o.get("summary"))
                .and_then(Value::as_str)
        })
        .or_else(|| metadata.get("summary").and_then(Value::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if !content.trim().is_empty() {
                content.trim().to_string()
            } else {
                data.filter(|d| !d.is_null())
                    .map(|d| serde_json::to_string(d).unwrap_or_default())
                    .unwrap_or_default()
            }
        });
    let summary = raw_summary.trim().to_string();
    if summary.is_empty() {
        return Err(ApiError::unprocessable(
            "stm write requires summary/content",
        ));
    }
    let notes = match data.filter(|d| !d.is_null()) {
        Some(d) => validate_data_for_tier(Tier::Stm, d),
        None => validate_write_input(Tier::Stm, None, metadata, &summary),
    };
    let time_of = |field: &str| {
        data_obj
            .and_then(|o| o.get(field))
            .filter(|v| !v.is_null())
            .or_else(|| metadata.get(field).filter(|v| !v.is_null()))
            .and_then(salvage_timestamp)
    };
    let (occurred_from, occurred_to) = match (time_of("occurred_from"), time_of("occurred_to")) {
        (Some(f), Some(t)) if f > t => (None, None),
        pair => pair,
    };
    let occurred_at = time_of("occurred_at").or_else(|| occurred_to.clone());
    let mut meta_for_turns = metadata.clone();
    if let Some(obj) = data_obj {
        for (k, v) in obj {
            meta_for_turns.insert(k.clone(), v.clone());
        }
    }
    let (covers_from_turn, covers_to_turn, round_id) =
        salvage_turn_range(data_obj, &meta_for_turns);
    let key_points = salvage_key_points(
        data_obj
            .and_then(|o| o.get("key_points"))
            .or_else(|| metadata.get("key_points")),
    );
    let (relationship, relationship_text) = normalize_relationship_with_raw(
        data_obj
            .and_then(|o| o.get("relationship"))
            .or_else(|| metadata.get("relationship"))
            .unwrap_or(&Value::Null),
    );
    Ok(CanonicalStm {
        summary,
        conversation_id: conversation_id.to_string(),
        covers_from_turn,
        covers_to_turn,
        round_id,
        key_points,
        occurred_at,
        occurred_from,
        occurred_to,
        relationship: relationship.unwrap_or(Value::Null),
        relationship_text,
        notes,
    })
}

/// Tolerant `supersedes` list extraction.
pub fn salvage_supersedes(raw: Option<&Value>) -> Vec<String> {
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

/// Tolerant `stm` turn range from explicit fields or `round_id`/`chunk_rounds`.
pub fn salvage_turn_range(
    data_obj: Option<&serde_json::Map<String, Value>>,
    metadata: &Metadata,
) -> (Option<u64>, Option<u64>, Option<String>) {
    let nested = metadata.get("stm_summary").and_then(Value::as_object);
    let read_u64 = |key: &str| {
        data_obj
            .and_then(|obj| obj.get(key))
            .and_then(Value::as_u64)
            .or_else(|| metadata.get(key).and_then(Value::as_u64))
            .or_else(|| nested.and_then(|obj| obj.get(key)).and_then(Value::as_u64))
    };
    let explicit_from = read_u64("covers_from_turn");
    let explicit_to = read_u64("covers_to_turn");
    let round_val = data_obj
        .and_then(|obj| obj.get("round_id"))
        .or_else(|| metadata.get("round_id"))
        .or_else(|| nested.and_then(|obj| obj.get("round_id")));
    let round_num = round_val.and_then(|v| {
        v.as_u64()
            .or_else(|| v.as_str().and_then(|s| s.trim().parse::<u64>().ok()))
    });
    let (from, to) = if explicit_from.is_some() || explicit_to.is_some() {
        match (explicit_from, explicit_to.or(explicit_from)) {
            (Some(f), Some(t)) if f >= 1 && t >= f => (Some(f), Some(t)),
            _ => (None, None),
        }
    } else if let Some(r) = round_num.filter(|r| *r >= 1) {
        let chunk = read_u64("chunk_rounds").or_else(|| read_u64("covered_turns"));
        let start = chunk
            .filter(|c| *c >= 1)
            .map_or(r, |c| r.saturating_sub(c - 1).max(1));
        (Some(start), Some(r))
    } else {
        (None, None)
    };
    let round_str = match round_val {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    };
    (from, to, round_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{salvage_category, salvage_importance, salvage_tags};

    #[test]
    fn clean_canonical_inputs_have_zero_issues_and_no_repair_flag() {
        let meta = Metadata::new();
        let pref = json!({"key": "output_language", "value": "zh-CN"});
        assert!(validate_data_for_tier(Tier::Preferences, &pref).is_empty());
        assert!(validate_write_input(Tier::Preferences, Some(&pref), &meta, "").is_empty());

        let sem = json!({
            "text": "灰度上限 15%", "category": "constraint", "tags": ["release"],
            "importance": 0.8, "source": "api",
            "relationship": {"subject": "billing", "relation": "depends_on", "object": "auth"}
        });
        assert_eq!(
            validate_data_for_tier(Tier::Semantic, &sem),
            Vec::<String>::new()
        );

        let stm = json!({
            "summary": "摘要", "covers_from_turn": 1, "covers_to_turn": 10, "key_points": ["kp"],
            "occurred_from": "2027-01-02T09:00:00Z", "occurred_to": "2027-01-02T10:00:00Z"
        });
        assert_eq!(
            validate_data_for_tier(Tier::Stm, &stm),
            Vec::<String>::new()
        );

        let mut m = Metadata::new();
        stamp_format_audit(&mut m, &[]);
        assert_eq!(m["format_repaired"], json!(false));
    }

    #[test]
    fn legacy_content_and_metadata_without_data_are_not_flagged_repaired() {
        let mut meta = Metadata::new();
        meta.insert("conversation_id".into(), json!("c1"));
        meta.insert("stm_summary".into(), json!({"final_answer": "legacy"}));
        assert!(validate_write_input(Tier::Stm, None, &meta, "legacy").is_empty());
        assert!(validate_write_input(Tier::Semantic, None, &meta, "plain fact").is_empty());
    }

    #[test]
    fn salvage_and_issue_list_agree_on_malformed_inputs() {
        let messy = json!({
            "text": "备份保留35天", "category": "some_weird_label", "tags": "release, canary",
            "importance": 3.5, "occurred_at": "昨晚十一点",
            "valid_from": "2027-02-01T00:00:00Z", "valid_until": "2027-01-01T00:00:00Z",
            "relationship": {"subject": "A", "object": "B"}
        });
        let issues = validate_data_for_tier(Tier::Semantic, &messy);
        assert!(issues.len() >= 5, "{issues:?}");
        assert_eq!(salvage_category(messy.get("category")), "fact");
        assert_eq!(salvage_tags(messy.get("tags")), vec!["release", "canary"]);
        assert_eq!(salvage_importance(messy.get("importance")), 1.0);
        assert_eq!(salvage_timestamp(&messy["occurred_at"]), None);
        let (rel, _) = salvage_relationship(&messy["relationship"]);
        assert_eq!(rel["relation"], "related_to");
    }
}
