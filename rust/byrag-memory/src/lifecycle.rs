//! Lifecycle and bitemporal filtering shared by `/read`, `/search` and `/retrieve`.
//!
//! Rules (identical for lexical and vector paths, applied **before** final
//! `limit` / `top_k` truncation on over-fetched candidate sets):
//!
//! * **Tier allowlist**: only `preferences`, `semantic` and `stm` rows (and never
//!   `wm/` or `graph/` paths or metadata `tier` labels) may be returned, so
//!   pre-existing legacy rows/points never surface after an upgrade.
//! * **Superseded**: rows whose `metadata.superseded_by` is non-null and non-empty
//!   are excluded unless `include_superseded = true`.
//! * **TTL expiry**: rows whose `expires_at_s` / `expires_at` is at or before now
//!   are always excluded.
//! * **`as_of`** (record / system time — "what did we know then?"): keep only rows
//!   with `recorded_at <= as_of` (falls back to `created_at` when `recorded_at`
//!   is absent). Does not filter `occurred_*` or `valid_*`.
//! * **`valid_at`** (event / valid time — "what was true at event time T?"): keep
//!   only rows whose event start (`occurred_from` if set, else `occurred_at`) is
//!   `<= valid_at` (when set) and whose validity window satisfies
//!   `valid_from <= valid_at` (when non-null) and
//!   (`valid_until` is null or `valid_until > valid_at`).

use byrag_types::{parse_timestamp_value, ApiError, ApiResult};
use serde_json::Value;

use crate::index::IndexRow;
use crate::persist::is_supported_row;

/// How many candidates to fetch before applying post-filters, so selective
/// `as_of`/`valid_at`/expiry/superseded filters still return up to `limit` items.
pub fn overfetch_limit(limit: usize) -> usize {
    limit.saturating_mul(5).max(limit + 100).min(500).max(limit)
}

/// Parsed bitemporal/lifecycle filter options.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LifecycleFilter {
    /// Include explicitly superseded entries (`metadata.superseded_by` set).
    pub include_superseded: bool,
    /// Epoch milliseconds upper bound on `recorded_at` (`as_of`).
    pub as_of_ms: Option<i64>,
    /// Epoch milliseconds event/valid time (`valid_at`).
    pub valid_at_ms: Option<i64>,
}

impl LifecycleFilter {
    /// Build from raw optional request values (`422` on malformed timestamps).
    pub fn from_request(
        include_superseded: bool,
        as_of: Option<&Value>,
        valid_at: Option<&Value>,
    ) -> ApiResult<Self> {
        let parse_opt = |value: Option<&Value>, field: &str| -> ApiResult<Option<i64>> {
            match value {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(text)) if text.trim().is_empty() => Ok(None),
                Some(raw) => Ok(parse_timestamp_value(raw, field)?.map(|dt| dt.timestamp_millis())),
            }
        };
        Ok(Self {
            include_superseded,
            as_of_ms: parse_opt(as_of, "as_of")?,
            valid_at_ms: parse_opt(valid_at, "valid_at")?,
        })
    }

    /// `true` when `row` survives tier allowlist, superseded, TTL and point-in-time filters.
    pub fn allows(&self, row: &IndexRow, now_ms: i64) -> bool {
        self.allows_entry(
            &row.metadata,
            row.created_at.as_str(),
            row.path.as_str(),
            now_ms,
        )
    }

    /// Same check directly on metadata / created_at / path.
    pub fn allows_entry(
        &self,
        metadata: &byrag_types::Metadata,
        created_at: &str,
        path: &str,
        now_ms: i64,
    ) -> bool {
        let first = path.split('/').next().unwrap_or_default();
        if first == "wm" || first == "graph" {
            return false;
        }
        if let Some(raw_tier) = metadata.get("tier").and_then(Value::as_str) {
            if !matches!(
                raw_tier.trim().to_ascii_lowercase().as_str(),
                "preferences" | "semantic" | "stm"
            ) {
                return false;
            }
        }
        if !self.include_superseded && is_superseded(metadata) {
            // Older rows without revision times retain their original filtering.
            let known = self
                .as_of_ms
                .is_none_or(|t| field_ms(metadata, "superseded_at").is_none_or(|at| at <= t));
            let effective = self
                .valid_at_ms
                .is_none_or(|t| field_ms(metadata, "superseded_from").is_none_or(|at| at <= t));
            if known && effective {
                return false;
            }
        }
        if is_expired_at(metadata, now_ms) {
            return false;
        }
        if let Some(as_of) = self.as_of_ms {
            let recorded = recorded_at_ms(metadata, created_at);
            if recorded > as_of {
                return false;
            }
        }
        if let Some(valid_at) = self.valid_at_ms {
            if !valid_at_allows(metadata, valid_at) {
                return false;
            }
        }
        true
    }

    /// Visibility-only helper for callers with an `IndexRow`.
    pub fn check_row(&self, row: &IndexRow) -> bool {
        is_supported_row(row) && self.allows(row, now_millis())
    }
}

/// Current UTC time in milliseconds since epoch.
pub fn now_millis() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// `true` when `metadata.superseded_by` is a non-empty string or non-null non-string value.
pub fn is_superseded(metadata: &byrag_types::Metadata) -> bool {
    match metadata.get("superseded_by") {
        None | Some(Value::Null) => false,
        Some(Value::String(text)) => !text.trim().is_empty(),
        Some(_) => true,
    }
}

/// `true` when the entry's expiry deadline (`expires_at_s` or `expires_at`) is at or before `now_ms`.
pub fn is_expired_at(metadata: &byrag_types::Metadata, now_ms: i64) -> bool {
    if let Some(raw) = metadata.get("expires_at_s") {
        let epoch_s = match raw {
            Value::Number(n) => n.as_f64(),
            Value::String(text) => text.trim().parse::<f64>().ok(),
            _ => None,
        };
        if let Some(secs) = epoch_s.filter(|s| s.is_finite() && *s > 0.0) {
            return (now_ms as f64) >= secs * 1000.0;
        }
    }
    if let Some(value) = metadata.get("expires_at") {
        if let Ok(Some(dt)) = parse_timestamp_value(value, "expires_at") {
            return now_ms >= dt.timestamp_millis();
        }
    }
    false
}

// The preference key remains one private entry. Keep bounded, non-expiring versions
// with it so deletion also erases history and scheduled changes do not take effect early.
pub(crate) fn carry_preference_versions(
    meta: &mut byrag_types::Metadata,
    previous: Option<&byrag_types::Metadata>,
) {
    meta.remove("_versions");
    meta.insert(
        "revision_id".into(),
        Value::String(uuid::Uuid::new_v4().simple().to_string()),
    );
    // A direct byrag-mem preference upsert still removes its previous body by default.
    if meta.remove("retain_preference_history") != Some(Value::Bool(true)) {
        return;
    }
    let Some(old) = previous else { return };
    if ["expires_at", "expires_at_s", "ttl_s", "superseded_by"]
        .iter()
        .any(|k| old.get(*k).is_some_and(|v| !v.is_null()))
    {
        return;
    }
    let mut history = old
        .get("_versions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let fields = [
        "id",
        "revision_id",
        "_request",
        "source_actor",
        "source_event_id",
        "recorded_at",
        "created_at",
        "updated_at",
        "valid_from",
        "valid_until",
        "value",
    ];
    let snapshot = fields
        .into_iter()
        .filter_map(|k| old.get(k).map(|v| (k.to_owned(), v.clone())))
        .collect();
    history.push(Value::Object(snapshot));
    while history.len() > 32 || serde_json::to_vec(&history).map_or(usize::MAX, |b| b.len()) > 65536
    {
        if history.is_empty() {
            break;
        }
        history.remove(0);
    }
    if !history.is_empty() {
        meta.insert("_versions".into(), Value::Array(history));
    }
}

pub(crate) fn preference_at<'a>(
    meta: &'a byrag_types::Metadata,
    filter: &LifecycleFilter,
    now: i64,
) -> Option<&'a byrag_types::Metadata> {
    if is_expired_at(meta, now) || is_superseded(meta) && !filter.include_superseded {
        return None;
    }
    let eligible = |row: &&byrag_types::Metadata| {
        !filter.as_of_ms.is_some_and(|t| recorded_at_ms(row, "") > t)
            && !filter
                .valid_at_ms
                .is_some_and(|t| field_ms(row, "valid_from").is_some_and(|r| r > t))
    };
    let prev = meta
        .get("_versions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .rev()
        .filter_map(Value::as_object);
    std::iter::once(meta)
        .chain(prev)
        .find(eligible)
        .filter(|row| filter.allows_entry(row, "", "preferences/", now))
}

fn field_ms(metadata: &byrag_types::Metadata, key: &str) -> Option<i64> {
    metadata
        .get(key)
        .and_then(|value| parse_timestamp_value(value, key).ok().flatten())
        .map(|dt| dt.timestamp_millis())
}

fn recorded_at_ms(metadata: &byrag_types::Metadata, created_at: &str) -> i64 {
    field_ms(metadata, "recorded_at")
        .or_else(|| field_ms(metadata, "updated_at"))
        .or_else(|| field_ms(metadata, "created_at"))
        .or_else(|| {
            chrono::DateTime::parse_from_rfc3339(created_at.trim())
                .ok()
                .map(|dt| dt.timestamp_millis())
        })
        .unwrap_or(0)
}

fn valid_at_allows(metadata: &byrag_types::Metadata, valid_at_ms: i64) -> bool {
    let occurred_start =
        field_ms(metadata, "occurred_from").or_else(|| field_ms(metadata, "occurred_at"));
    if occurred_start.is_some_and(|start| start > valid_at_ms) {
        return false;
    }
    if field_ms(metadata, "valid_from").is_some_and(|from| from > valid_at_ms) {
        return false;
    }
    if field_ms(metadata, "valid_until").is_some_and(|until| until <= valid_at_ms) {
        return false;
    }
    true
}

#[allow(dead_code)]
fn _assert_api_error(_: ApiError) {}
