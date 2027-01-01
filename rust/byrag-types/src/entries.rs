//! Entry Markdown format, byte-compatible with
//! `agent_memory_service/file_first/entries.py`.
//!
//! An entry is a single header line
//!
//! ```text
//! <!-- am:entry {"created_at":"2026-01-01T00:00:00+00:00","id":"…"} -->
//! body line 1
//! body line 2
//! ```
//!
//! followed by the (right-trimmed) body. `iter_entries` yields
//! `(metadata, content, start_line)` with a 1-based `start_line` pointing at the
//! header line, so every hit stays traceable as `path:line`.

use chrono::{DateTime, SecondsFormat, Utc};
use serde_json::{Map, Value};

/// Header prefix.
pub const ENTRY_PREFIX: &str = "<!-- am:entry ";
/// Header suffix.
pub const ENTRY_SUFFIX: &str = " -->";

/// One entry parsed out of a Markdown file.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedEntry {
    /// Metadata object decoded from the header line.
    pub metadata: Map<String, Value>,
    /// Entry body (body lines joined with `\n`, then trimmed).
    pub content: String,
    /// 1-based line number of the header line.
    pub start_line: usize,
}

/// Current UTC time in the AMF format (`2026-01-01T00:00:00+00:00`, second precision).
pub fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Secs, false)
}

/// Current UTC date as `YYYY-MM-DD`.
pub fn utc_date() -> String {
    Utc::now().format("%Y-%m-%d").to_string()
}

/// Return a copy of `meta` that is guaranteed to carry `created_at` (ISO-8601 UTC).
///
/// An existing non-empty `created_at` is preserved verbatim, matching AMF.
pub fn normalize_metadata(meta: &Map<String, Value>) -> Map<String, Value> {
    let mut cleaned = meta.clone();
    let has_created_at = cleaned
        .get("created_at")
        .map(|value| !matches!(value, Value::Null))
        .unwrap_or(false);
    if !has_created_at {
        cleaned.insert("created_at".to_string(), Value::String(now_iso()));
    }
    cleaned
}

/// Render one entry: compact-JSON header line (`ensure_ascii=false`,
/// separators `,` / `:`) plus the right-trimmed body, always newline-terminated.
pub fn format_entry(metadata: &Map<String, Value>, content_md: &str) -> String {
    let meta = normalize_metadata(metadata);
    let json = serde_json::to_string(&Value::Object(meta)).unwrap_or_else(|_| "{}".to_string());
    let header = format!("{ENTRY_PREFIX}{json}{ENTRY_SUFFIX}");
    let body = content_md.trim_end();
    if body.is_empty() {
        format!("{header}\n")
    } else {
        format!("{header}\n{body}\n")
    }
}

/// Parse a header line into its metadata object, or `None` when it is not a header.
pub fn parse_entry_header(line: &str) -> Option<Map<String, Value>> {
    let trimmed = line.trim();
    let raw = trimmed
        .strip_prefix(ENTRY_PREFIX)?
        .strip_suffix(ENTRY_SUFFIX)?;
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    }
}

/// Split `text` into entries. Lines before the first header are ignored.
pub fn iter_entries(text: &str) -> Vec<ParsedEntry> {
    let mut entries: Vec<ParsedEntry> = Vec::new();
    let mut current: Option<(Map<String, Value>, usize, Vec<&str>)> = None;

    for (idx, line) in text.split('\n').enumerate() {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if let Some(meta) = parse_entry_header(line) {
            if let Some((metadata, start_line, body)) = current.take() {
                entries.push(ParsedEntry {
                    metadata,
                    content: body.join("\n").trim().to_string(),
                    start_line,
                });
            }
            current = Some((meta, idx + 1, Vec::new()));
            continue;
        }
        if let Some((_, _, body)) = current.as_mut() {
            body.push(line);
        }
    }

    if let Some((metadata, start_line, body)) = current {
        entries.push(ParsedEntry {
            metadata,
            content: body.join("\n").trim().to_string(),
            start_line,
        });
    }
    entries
}

/// Parse the first ```` ```json ```` fenced block of a Markdown string.
///
/// Returns `None` when there is no fenced block, the JSON is invalid, or the
/// value is not an object.
pub fn first_json_code_block(text: &str) -> Option<Map<String, Value>> {
    let mut inside = false;
    let mut buf: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        let trimmed = line.trim();
        if !inside {
            if let Some(info) = trimmed.strip_prefix("```") {
                if info.trim().eq_ignore_ascii_case("json") {
                    inside = true;
                }
            }
            continue;
        }
        if trimmed == "```" {
            let raw = buf.join("\n");
            return match serde_json::from_str::<Value>(raw.trim()) {
                Ok(Value::Object(map)) => Some(map),
                _ => None,
            };
        }
        buf.push(line);
    }
    None
}

/// Number of lines in `text` when split the way [`iter_entries`] splits it.
pub fn count_lines(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.split('\n').count() - usize::from(text.ends_with('\n'))
    }
}

/// Coerce an arbitrary JSON value into a JSON object, mirroring AMF's
/// `_coerce_wm_state_to_json_object`.
pub fn coerce_state_object(value: &Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map.clone(),
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Map::new();
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(map)) => map,
                Ok(other) => single_field("value", other),
                Err(_) => single_field("raw", Value::String(text.clone())),
            }
        }
        other => single_field("value", other.clone()),
    }
}

fn single_field(key: &str, value: Value) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(key.to_string(), value);
    map
}

/// Render an ISO-8601 UTC timestamp from a Unix epoch second count (second precision).
pub fn iso_from_epoch_seconds(seconds: i64) -> String {
    DateTime::from_timestamp(seconds, 0)
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(SecondsFormat::Secs, false)
}

/// Current Unix time in seconds.
pub fn now_epoch_seconds() -> i64 {
    Utc::now().timestamp()
}

/// Parse an ISO-8601 timestamp into Unix seconds; `None` when it cannot be parsed.
pub fn epoch_seconds_from_iso(text: &str) -> Option<i64> {
    DateTime::parse_from_rfc3339(text.trim())
        .ok()
        .map(|parsed| parsed.timestamp())
}

/// `true` when `metadata.expires_at_s` is present and already in the past.
///
/// Malformed values never expire an entry (mirroring AMF, which treats a
/// conversion failure as "not expired").
pub fn is_expired(metadata: &Map<String, Value>, now_epoch_seconds: i64) -> bool {
    let Some(raw) = metadata.get("expires_at_s") else {
        return false;
    };
    let expires_at = match raw {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    };
    expires_at.is_some_and(|expires_at| now_epoch_seconds as f64 >= expires_at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    #[test]
    fn header_is_compact_and_keeps_non_ascii() {
        let rendered = format_entry(
            &meta(&[("key", json!("语言 偏好")), ("id", json!("abc"))]),
            "正文\n",
        );
        assert!(rendered.starts_with("<!-- am:entry {"));
        assert!(rendered.contains("\"key\":\"语言 偏好\""));
        assert!(!rendered.contains(", "));
        assert!(rendered.ends_with("-->\n正文\n"));
    }

    #[test]
    fn normalize_metadata_adds_created_at_only_when_missing() {
        let mut with = meta(&[("created_at", json!("2020-01-01T00:00:00+00:00"))]);
        with = normalize_metadata(&with);
        assert_eq!(with["created_at"], json!("2020-01-01T00:00:00+00:00"));
        let added = normalize_metadata(&Map::new());
        assert!(added["created_at"].as_str().unwrap().ends_with("+00:00"));
    }

    #[test]
    fn iter_entries_reports_one_based_start_lines_and_trimmed_bodies() {
        let text = "preamble\n<!-- am:entry {\"id\":\"a\"} -->\nfirst\n\n<!-- am:entry {\"id\":\"b\"} -->\nsecond\n";
        let entries = iter_entries(text);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].metadata["id"], json!("a"));
        assert_eq!(entries[0].start_line, 2);
        assert_eq!(entries[0].content, "first");
        assert_eq!(entries[1].start_line, 5);
        assert_eq!(entries[1].content, "second");
    }

    #[test]
    fn malformed_headers_are_body_text() {
        let text = "<!-- am:entry {oops} -->\nbody\n";
        assert!(iter_entries(text).is_empty());
    }

    #[test]
    fn round_trip_format_then_parse() {
        let rendered = format_entry(&meta(&[("id", json!("x"))]), "line1\nline2");
        let entries = iter_entries(&rendered);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].content, "line1\nline2");
        assert_eq!(entries[0].start_line, 1);
    }

    #[test]
    fn first_json_code_block_reads_object_only() {
        let text = "intro\n```json\n{\"a\":1}\n```\ntail";
        assert_eq!(first_json_code_block(text).unwrap()["a"], json!(1));
        assert!(first_json_code_block("```json\n[1]\n```").is_none());
        assert!(first_json_code_block("no block").is_none());
    }

    #[test]
    fn count_lines_ignores_trailing_newline() {
        assert_eq!(count_lines(""), 0);
        assert_eq!(count_lines("a\n"), 1);
        assert_eq!(count_lines("a\nb"), 2);
        assert_eq!(count_lines("a\nb\n"), 2);
    }

    #[test]
    fn coerce_state_object_wraps_non_objects() {
        assert_eq!(coerce_state_object(&json!({"a": 1}))["a"], json!(1));
        assert_eq!(coerce_state_object(&json!("{\"a\":2}"))["a"], json!(2));
        assert_eq!(coerce_state_object(&json!(5))["value"], json!(5));
        assert_eq!(coerce_state_object(&json!("plain"))["raw"], json!("plain"));
    }

    #[test]
    fn iso_and_epoch_seconds_round_trip() {
        let iso = iso_from_epoch_seconds(1_767_225_600);
        assert_eq!(iso, "2026-01-01T00:00:00+00:00");
        assert_eq!(epoch_seconds_from_iso(&iso), Some(1_767_225_600));
        assert_eq!(epoch_seconds_from_iso("not a date"), None);
        assert!(now_epoch_seconds() > 1_767_225_600);
    }

    #[test]
    fn expiry_is_driven_by_expires_at_s() {
        let with = |value: Value| {
            let mut map = Map::new();
            map.insert("expires_at_s".into(), value);
            map
        };
        assert!(is_expired(&with(json!(100.5)), 101));
        assert!(!is_expired(&with(json!(100.5)), 100));
        assert!(is_expired(&with(json!("100")), 100));
        assert!(!is_expired(&with(json!("100")), 99));
        assert!(!is_expired(&Map::new(), i64::MAX));
        assert!(!is_expired(&with(json!("soon")), 1_000));
        assert!(!is_expired(&with(json!(null)), 1_000));
    }
}
