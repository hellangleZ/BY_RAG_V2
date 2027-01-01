//! `context_pack`: fused, non-LLM dual retrieval (memory + document chunks).
//!
//! Memory comes from `byrag-mem` `POST /v1/memory/retrieve` (pure read/search
//! lanes) and documents come from `byrag-rag` `POST /api/retrieve` (pure
//! evidence retrieval, never `/api/query`, never LLM generation). Both calls
//! run concurrently, each under its own deadline bounded by `timeout_ms`, and
//! either side can degrade gracefully while the other side succeeds — **except**
//! for HTTP `401`/`403` from either backend (or from the lightweight
//! `GET /api/me` authorization probe when `include_documents=false` under
//! projection auth), which fails closed immediately with no partial data.

use std::fmt;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::caller::{CallerContext, ContextScope, RagAuth};
use crate::config::Config;
use crate::response::{self, ToolOutcome};
use crate::text::truncate_chars;
use crate::upstream::{Upstream, UpstreamResponse};

/// Default number of memory items when `top_k` is omitted.
pub const DEFAULT_MEMORY_TOP_K: u64 = 8;
/// Default number of document chunks when `doc_top_k` is omitted.
pub const DEFAULT_DOC_TOP_K: u64 = 5;
/// Upper bound accepted for `top_k` (memory).
pub const MAX_MEMORY_TOP_K: u64 = 50;
/// Upper bound accepted for `doc_top_k` before clamping to `/api/retrieve`'s 20.
pub const MAX_DOC_TOP_K_INPUT: u64 = 50;
/// `byrag-rag` `RetrieveRequest.top_k` maximum (`query_models.rs` `MAX_TOP_K`).
pub const RAG_MAX_TOP_K: u64 = 20;
/// Default overall context budget in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 2_000;
/// Minimum overall context budget in milliseconds.
pub const MIN_TIMEOUT_MS: u64 = 50;
/// Maximum overall context budget in milliseconds.
pub const MAX_TIMEOUT_MS: u64 = 10_000;
/// Default maximum length of a rendered context text in characters.
pub const DEFAULT_MAX_CHARS: usize = 12_000;
/// Maximum `question` length accepted by `byrag-rag` `/api/retrieve`.
pub const MAX_QUESTION_CHARS: usize = 4_000;

/// Supported memory tiers (`byrag-types` `Tier`). Legacy `wm` and `graph` are removed.
pub const SUPPORTED_TIERS: [&str; 3] = ["preferences", "semantic", "stm"];

/// Validated `context_pack` arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextPackInput {
    /// Trimmed non-empty query text (<= 4000 characters).
    pub query: String,
    /// Memory items cap (`1..=50`).
    pub top_k: usize,
    /// Document chunks cap (`1..=50` accepted; clamped to `1..=20` for `/api/retrieve`).
    pub doc_top_k: usize,
    /// Effective document `top_k` sent to `/api/retrieve` (`min(doc_top_k, 20)`).
    pub rag_top_k: usize,
    /// Optional memory tier filter; `None` searches the standard default set.
    pub tiers: Option<Vec<String>>,
    /// Whether to retrieve from `byrag-mem`.
    pub include_memory: bool,
    /// Whether to retrieve from `byrag-rag`.
    pub include_documents: bool,
    /// Overall budget in ms (clamped to `50..=10000`).
    pub timeout_ms: u64,
    /// Maximum characters of the rendered text block.
    pub max_chars: usize,
    /// Optional `conversation_id` so a `stm` read lane can be included.
    pub conversation_id: Option<String>,
    /// Exclude STM summaries overlapping the last N turns (stm read lane only).
    pub exclude_recent_turns: Option<u32>,
    /// Record-time filter `recorded_at <= as_of` forwarded inside every retrieve query.
    pub as_of: Option<String>,
    /// Relationship entity filter for search lanes.
    pub entity: Option<String>,
    /// Relationship predicate filter for search lanes.
    pub relation: Option<String>,
    /// Optional `use_bm25` pass-through to `/api/retrieve`.
    pub use_bm25: Option<bool>,
    /// Optional `use_graph` pass-through to `/api/retrieve`.
    pub use_graph: Option<bool>,
    /// Optional `use_rerank` pass-through to `/api/retrieve`.
    pub use_rerank: Option<bool>,
    /// `auto_route` for `/api/retrieve` (default `false` to avoid the remote
    /// Decision router latency on the context-pack path; caller may enable).
    pub auto_route: bool,
}

/// Raw serde view of the input object (all fields already type-checked by `validate`).
#[derive(Debug, Deserialize)]
struct RawInput {
    query: Option<String>,
    top_k: Option<i64>,
    doc_top_k: Option<i64>,
    tiers: Option<Vec<String>>,
    include_memory: Option<bool>,
    include_documents: Option<bool>,
    timeout_ms: Option<i64>,
    max_chars: Option<i64>,
    conversation_id: Option<String>,
    exclude_recent_turns: Option<i64>,
    as_of: Option<String>,
    entity: Option<String>,
    relation: Option<String>,
    use_bm25: Option<bool>,
    use_graph: Option<bool>,
    use_rerank: Option<bool>,
    auto_route: Option<bool>,
}

impl ContextPackInput {
    /// Validate semantic rules on already-`validate()`d arguments, returning the
    /// error message for JSON-RPC `-32602`.
    pub fn validate_args(args: &Value) -> Result<(), String> {
        Self::from_args(args).map(|_| ())
    }

    /// Parse and validate/clamp from tool `arguments`. Returns an error message on
    /// invalid input (e.g. empty `query`, both `include_*` false, bad tier).
    pub fn from_args(args: &Value) -> Result<Self, String> {
        if !args.is_object() && !args.is_null() {
            return Err("arguments must be a JSON object".to_string());
        }
        let raw: RawInput = serde_json::from_value(args.clone())
            .map_err(|error| format!("invalid context_pack arguments: {error}"))?;
        let query = raw.query.unwrap_or_default();
        if query.trim().is_empty() {
            return Err("`query` must be a non-empty string".to_string());
        }
        if query.trim().chars().count() > MAX_QUESTION_CHARS {
            return Err(format!(
                "`query` must be at most {MAX_QUESTION_CHARS} characters"
            ));
        }
        let include_memory = raw.include_memory.unwrap_or(true);
        let include_documents = raw.include_documents.unwrap_or(true);
        if !include_memory && !include_documents {
            return Err(
                "at least one of `include_memory` or `include_documents` must be true".to_string(),
            );
        }

        let top_k = clamp_u64(raw.top_k, DEFAULT_MEMORY_TOP_K, 1, MAX_MEMORY_TOP_K) as usize;
        let doc_top_k =
            clamp_u64(raw.doc_top_k, DEFAULT_DOC_TOP_K, 1, MAX_DOC_TOP_K_INPUT) as usize;
        let rag_top_k = doc_top_k.min(RAG_MAX_TOP_K as usize);
        let timeout_ms = clamp_u64(
            raw.timeout_ms,
            DEFAULT_TIMEOUT_MS,
            MIN_TIMEOUT_MS,
            MAX_TIMEOUT_MS,
        );
        let max_chars = clamp_u64(raw.max_chars, DEFAULT_MAX_CHARS as u64, 200, 100_000) as usize;

        let tiers = match raw.tiers {
            None => None,
            Some(list) => {
                let mut normalized = Vec::new();
                for item in list {
                    let t = item.trim().to_ascii_lowercase();
                    if t.is_empty() {
                        continue;
                    }
                    if !SUPPORTED_TIERS.contains(&t.as_str()) {
                        return Err(format!(
                            "Unsupported memory tier '{}'; supported tiers: {}",
                            item.trim(),
                            SUPPORTED_TIERS.join(", ")
                        ));
                    }
                    if !normalized.contains(&t) {
                        normalized.push(t);
                    }
                }
                if normalized.is_empty() {
                    None
                } else {
                    Some(normalized)
                }
            }
        };

        let as_of = match raw
            .as_of
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            None => None,
            Some(text) => {
                if chrono::DateTime::parse_from_rfc3339(&text).is_err() {
                    return Err(format!(
                        "`as_of` must be a valid ISO 8601 timestamp (e.g. 2027-01-02T10:00:00Z), got '{text}'"
                    ));
                }
                Some(text)
            }
        };
        let exclude_recent_turns = match raw.exclude_recent_turns {
            None => None,
            Some(n) if n >= 0 => Some(n as u32),
            Some(n) => return Err(format!("`exclude_recent_turns` must be >= 0, got {n}")),
        };
        let entity = raw
            .entity
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if entity.as_ref().is_some_and(|s| s.chars().count() > 256) {
            return Err("`entity` must be at most 256 characters".to_string());
        }
        let relation = raw
            .relation
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if relation.as_ref().is_some_and(|s| s.chars().count() > 64) {
            return Err("`relation` must be at most 64 characters".to_string());
        }

        Ok(Self {
            query: query.trim().to_string(),
            top_k,
            doc_top_k,
            rag_top_k,
            tiers,
            include_memory,
            include_documents,
            timeout_ms,
            max_chars,
            conversation_id: raw
                .conversation_id
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            exclude_recent_turns,
            as_of,
            entity,
            relation,
            use_bm25: raw.use_bm25,
            use_graph: raw.use_graph,
            use_rerank: raw.use_rerank,
            auto_route: raw.auto_route.unwrap_or(false),
        })
    }

    /// Build the `POST /v1/memory/retrieve` body for `scope`.
    ///
    /// Emits ONLY the three canonical memory tiers (`preferences` read, `stm`
    /// read or search, `semantic` search). `as_of` and `entity`/`relation` are
    /// placed **inside each `queries[]` item** (never on the retrieve envelope)
    /// so flattened `ReadRequest` / `SearchRequest` deserialization applies them.
    pub fn memory_body(&self, scope: &ContextScope, actor_role: &str) -> Value {
        let per_lane = self.top_k.max(1) as i64;
        let query = self.query.as_str();
        let tier_on = |tier: &str| {
            self.tiers
                .as_ref()
                .is_none_or(|w| w.iter().any(|x| x == tier))
        };
        let mut queries: Vec<Value> = Vec::new();

        if tier_on("preferences") {
            let mut lane = json!({
                "name": "preferences", "kind": "read", "tier": "preferences",
                "limit": self.top_k as i64
            });
            if let Some(actor) = &scope.actor_user_id {
                lane["user_id"] = json!(actor);
            }
            if let Some(as_of) = &self.as_of {
                lane["as_of"] = json!(as_of);
            }
            queries.push(lane);
        }
        if tier_on("stm") {
            if let Some(conversation_id) = &self.conversation_id {
                let mut lane = json!({
                    "name": "stm", "kind": "read", "tier": "stm",
                    "conversation_id": conversation_id, "limit": self.top_k as i64
                });
                if let Some(n) = self.exclude_recent_turns {
                    lane["exclude_recent_turns"] = json!(n);
                }
                if let Some(as_of) = &self.as_of {
                    lane["as_of"] = json!(as_of);
                }
                queries.push(lane);
            } else {
                let mut lane = json!({
                    "name": "stm", "kind": "search", "query": query,
                    "top_k": per_lane, "tiers": ["stm"]
                });
                add_search_filters(
                    &mut lane,
                    &self.as_of,
                    self.entity.as_deref(),
                    self.relation.as_deref(),
                );
                queries.push(lane);
            }
        }
        if tier_on("semantic") {
            let mut lane = json!({
                "name": "semantic", "kind": "search", "query": query,
                "top_k": per_lane, "tiers": ["semantic"]
            });
            add_search_filters(
                &mut lane,
                &self.as_of,
                self.entity.as_deref(),
                self.relation.as_deref(),
            );
            queries.push(lane);
        }

        let mut body = json!({
            "tenant_id": scope.tenant_id,
            "workspace_id": scope.workspace_id,
            "actor_role": actor_role,
            "timeout_ms": self.timeout_ms as i64,
            "queries": queries,
        });
        if let Some(actor) = &scope.actor_user_id {
            body["actor_user_id"] = json!(actor);
        }
        body
    }

    /// Build the exact `POST /api/retrieve` body (`RetrieveRequest`,
    /// `deny_unknown_fields` — ONLY `question`, `top_k`, `use_bm25`,
    /// `use_graph`, `use_rerank`, `auto_route`).
    pub fn rag_body(&self) -> Value {
        let mut map = Map::new();
        map.insert("question".to_string(), json!(self.query));
        map.insert("top_k".to_string(), json!(self.rag_top_k));
        map.insert("auto_route".to_string(), json!(self.auto_route));
        if let Some(v) = self.use_bm25 {
            map.insert("use_bm25".to_string(), json!(v));
        }
        if let Some(v) = self.use_graph {
            map.insert("use_graph".to_string(), json!(v));
        }
        if let Some(v) = self.use_rerank {
            map.insert("use_rerank".to_string(), json!(v));
        }
        Value::Object(map)
    }
}

fn add_search_filters(
    lane: &mut Value,
    as_of: &Option<String>,
    entity: Option<&str>,
    relation: Option<&str>,
) {
    if let Some(obj) = lane.as_object_mut() {
        if let Some(as_of) = as_of {
            obj.insert("as_of".to_string(), json!(as_of));
        }
        if let Some(entity) = entity {
            obj.insert("entity".to_string(), json!(entity));
        }
        if let Some(relation) = relation {
            obj.insert("relation".to_string(), json!(relation));
        }
    }
}

fn clamp_u64(value: Option<i64>, default: u64, min: u64, max: u64) -> u64 {
    let raw = match value {
        Some(v) if v < 0 => 0,
        Some(v) => v as u64,
        None => default,
    };
    raw.clamp(min, max)
}

/// One normalized memory item in structured output.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct MemoryItem {
    /// Origin lane name (or tier for read maps).
    pub lane: String,
    /// Memory tier when known (`preferences`, `semantic`, `stm`).
    pub tier: String,
    /// Relevance score when the lane produced hits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
    /// Human-readable content / summary / value text (never raw metadata dump).
    pub text: String,
    /// Canonical `summary` for STM items when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    /// Canonical relationship object for semantic/stm items when non-null.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relationship: Option<Value>,
    /// Source memory path (`path` from hit or private-tier file path).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Entry id when available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_id: Option<String>,
    /// Business event time ISO `...Z` when known (`null`/absent when unknown).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub occurred_at: Option<String>,
    /// System record time ISO `...Z` when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recorded_at: Option<String>,
}

/// One normalized document chunk in structured output.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct DocumentItem {
    /// Chunk id (`id` from `source_documents`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Source filename (`source` from `source_documents`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Chunk text.
    pub text: String,
    /// Best available score (`rerank_score` or `rrf_score` or `score`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

/// Timings in milliseconds (rounded to 1 decimal).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PackTimings {
    /// Wall time of memory retrieval (0 when skipped).
    pub memory_ms: f64,
    /// Wall time of document retrieval (0 when skipped).
    pub documents_ms: f64,
    /// Total wall time of `context_pack`.
    pub total_ms: f64,
}

fn round_ms(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
}

fn non_empty_lines(text: &str, max_chars: usize) -> String {
    let cleaned: String = text
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    truncate_chars(&cleaned, max_chars).to_string()
}

fn field_string<'a>(value: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| value.get(*key).and_then(Value::as_str).map(str::trim))
        .filter(|s| !s.is_empty())
}

/// Parse the memory `/v1/memory/retrieve` `data` into items and lane warnings.
///
/// Only the three supported memory tiers (`preferences`, `semantic`, `stm`) are
/// admitted: even if a misbehaving upstream returned a `wm`/`graph` lane or hit,
/// it is skipped so `wm`/`graph` sections never appear in `<memory_context>`.
pub fn parse_memory_data(
    data: &Value,
    _scope: &ContextScope,
    max_per_item_chars: usize,
) -> (Vec<MemoryItem>, Vec<String>) {
    let mut items: Vec<MemoryItem> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let results = match data.get("results").and_then(Value::as_array) {
        Some(results) => results,
        None => {
            if let Some(hits) = data.get("hits").and_then(Value::as_array) {
                collect_hits("semantic", hits, &mut items, max_per_item_chars);
                return (dedup_memories(items), warnings);
            }
            warnings.push(
                "memory retrieval returned an unrecognized payload (no `results` array)"
                    .to_string(),
            );
            return (items, warnings);
        }
    };

    for lane in results {
        let name = lane.get("name").and_then(Value::as_str).unwrap_or("memory");
        if is_removed_memory_label(name) {
            continue;
        }
        if lane.get("ok").and_then(Value::as_bool) != Some(true) {
            let code = lane
                .get("error")
                .and_then(|e| e.get("code"))
                .map(Value::to_string)
                .unwrap_or_else(|| "?".to_string());
            let msg = lane
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("lane failed");
            warnings.push(format!(
                "memory lane `{name}` unavailable ({code}): {}",
                truncate_chars(msg, 160)
            ));
            continue;
        }
        let payload = lane.get("data").unwrap_or(&Value::Null);
        match payload {
            Value::Array(arr) => {
                for item in arr {
                    push_read_item(name, item, &mut items, max_per_item_chars);
                }
            }
            Value::Object(map) if map.contains_key("hits") => {
                if let Some(hits) = map.get("hits").and_then(Value::as_array) {
                    collect_hits(name, hits, &mut items, max_per_item_chars);
                }
            }
            Value::Object(map) if !map.is_empty() => {
                for (key, value) in map {
                    if key == "wm" || key == "graph" {
                        continue;
                    }
                    let rendered = render_value(value, max_per_item_chars);
                    items.push(MemoryItem {
                        lane: name.to_string(),
                        tier: "preferences".to_string(),
                        score: None,
                        text: format!("{key}: {rendered}"),
                        summary: None,
                        relationship: None,
                        source: Some(name.to_string()),
                        entry_id: None,
                        occurred_at: None,
                        recorded_at: None,
                    });
                }
            }
            Value::String(text) if !text.trim().is_empty() => {
                items.push(MemoryItem {
                    lane: name.to_string(),
                    tier: lane_default_tier(name).to_string(),
                    score: None,
                    text: non_empty_lines(text, max_per_item_chars),
                    summary: None,
                    relationship: None,
                    source: None,
                    entry_id: None,
                    occurred_at: None,
                    recorded_at: None,
                });
            }
            _ => {}
        }
    }

    (dedup_memories(items), warnings)
}

fn is_removed_memory_label(label: &str) -> bool {
    let lower = label.trim().to_ascii_lowercase();
    lower == "wm" || lower == "graph" || lower.starts_with("wm_") || lower.starts_with("graph_")
}

fn lane_default_tier(lane: &str) -> &'static str {
    match lane {
        s if s.starts_with("pref") => "preferences",
        s if s.starts_with("stm") => "stm",
        _ => "semantic",
    }
}

fn push_read_item(lane: &str, item: &Value, out: &mut Vec<MemoryItem>, max_chars: usize) {
    if let Some(rel) = item.get("relationship") {
        let _ = rel;
    }
    let tier = field_string(item, &["tier"])
        .filter(|t| SUPPORTED_TIERS.contains(t))
        .map(str::to_string)
        .unwrap_or_else(|| lane_default_tier(lane).to_string());
    if !SUPPORTED_TIERS.contains(&tier.as_str()) {
        return;
    }
    let summary_field = field_string(item, &["summary"]);
    let text = summary_field
        .or_else(|| field_string(item, &["content", "text", "snippet", "final_answer"]));
    if let Some(text) = text {
        out.push(MemoryItem {
            lane: lane.to_string(),
            tier,
            score: item.get("score").and_then(Value::as_f64),
            text: non_empty_lines(text, max_chars),
            summary: summary_field.map(|s| non_empty_lines(s, max_chars)),
            relationship: non_null_object(item.get("relationship")),
            source: field_string(item, &["path", "source"]).map(str::to_string),
            entry_id: field_string(item, &["entry_id", "id"]).map(str::to_string),
            occurred_at: field_string(item, &["occurred_at"]).map(str::to_string),
            recorded_at: field_string(item, &["recorded_at"]).map(str::to_string),
        });
    }
}

fn non_null_object(v: Option<&Value>) -> Option<Value> {
    v.filter(|val| val.is_object() && !val.is_null()).cloned()
}

fn collect_hits(lane: &str, hits: &[Value], out: &mut Vec<MemoryItem>, max_chars: usize) {
    for hit in hits {
        let hit_tier = field_string(hit, &["tier"]).unwrap_or_else(|| lane_default_tier(lane));
        if !SUPPORTED_TIERS.contains(&hit_tier) {
            continue;
        }
        let canonical = hit.get("data").filter(|v| v.is_object());
        // Clean text from canonical data (`text` for semantic, `summary` for stm)
        // preferred over metadata-derived snippets when present.
        let canonical_text: Option<String> = canonical.and_then(|d| match hit_tier {
            "stm" => field_string(d, &["summary", "content"]).map(str::to_string),
            "semantic" => field_string(d, &["text"]).map(str::to_string),
            _ => field_string(d, &["key"]).map(|key| {
                let val = d.get("value").map(value_display).unwrap_or_default();
                format!("{key}: {val}")
            }),
        });
        let text_owned: Option<String> = canonical_text
            .or_else(|| field_string(hit, &["snippet", "text", "content"]).map(str::to_string));
        let Some(text) = text_owned else {
            continue;
        };
        let summary_field = canonical
            .and_then(|d| field_string(d, &["summary"]))
            .or_else(|| {
                if hit_tier == "stm" {
                    field_string(hit, &["summary"])
                } else {
                    None
                }
            });
        let occurred_at = canonical
            .and_then(|d| field_string(d, &["occurred_at"]))
            .or_else(|| field_string(hit, &["occurred_at"]));
        let recorded_at = canonical
            .and_then(|d| field_string(d, &["recorded_at"]))
            .or_else(|| field_string(hit, &["recorded_at"]));
        let relationship = canonical
            .and_then(|d| non_null_object(d.get("relationship")))
            .or_else(|| non_null_object(hit.get("relationship")));
        out.push(MemoryItem {
            lane: lane.to_string(),
            tier: hit_tier.to_string(),
            score: hit.get("score").and_then(Value::as_f64),
            text: non_empty_lines(&text, max_chars),
            summary: summary_field.map(|s| non_empty_lines(s, max_chars)),
            relationship,
            source: field_string(hit, &["path", "source"]).map(str::to_string),
            entry_id: field_string(hit, &["entry_id", "id"]).map(str::to_string),
            occurred_at: occurred_at.map(str::to_string),
            recorded_at: recorded_at.map(str::to_string),
        });
    }
}

fn value_display(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn render_value(value: &Value, max_chars: usize) -> String {
    match value {
        Value::String(s) => non_empty_lines(s, max_chars),
        other => non_empty_lines(&other.to_string(), max_chars),
    }
}

fn dedup_memories(items: Vec<MemoryItem>) -> Vec<MemoryItem> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let key = format!(
            "{}|{}",
            item.entry_id
                .clone()
                .unwrap_or_else(|| format!("{}:{}", item.tier, item.text)),
            item.text
        );
        if seen.insert(key) {
            out.push(item);
        }
    }
    out
}

/// Parse the `byrag-rag` `/api/retrieve` response body (raw JSON — it is NOT
/// wrapped in `{"status":"success","data":…}`).
pub fn parse_documents_response(
    body: &Value,
    max_per_item_chars: usize,
) -> (Vec<DocumentItem>, Option<String>) {
    let mut docs: Vec<DocumentItem> = Vec::new();
    if let Some(arr) = body.get("source_documents").and_then(Value::as_array) {
        for doc in arr {
            // Accept `text` or `content` defensively.
            if let Some(text) = field_string(doc, &["text", "content"]) {
                let score = doc
                    .get("rerank_score")
                    .and_then(Value::as_f64)
                    .or_else(|| doc.get("score").and_then(Value::as_f64))
                    .or_else(|| doc.get("rrf_score").and_then(Value::as_f64));
                docs.push(DocumentItem {
                    id: field_string(doc, &["id", "doc_id", "chunk_id"]).map(str::to_string),
                    source: field_string(doc, &["source", "filename", "file_name"])
                        .map(str::to_string),
                    text: non_empty_lines(text, max_per_item_chars),
                    score,
                });
            }
        }
    }
    let mut graph_note = None;
    if let Some(summary) = body
        .get("graph_context")
        .and_then(|g| g.get("summary"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        graph_note = Some(non_empty_lines(summary, max_per_item_chars * 2));
    }
    (docs, graph_note)
}

/// Non-empty `channel_errors` strings returned alongside a `200` `/api/retrieve`.
///
/// `/api/retrieve` fails open per channel: an unreachable vector DB can still
/// answer `200` with `source_documents: []` and `channel_errors` populated.
fn parse_channel_errors(body: &Value) -> Vec<String> {
    body.get("channel_errors")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn format_score(score: Option<f64>) -> String {
    match score {
        Some(value) => format!("{value:.4}"),
        None => "n/a".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pack_text(
    memories: &[MemoryItem],
    documents: &[DocumentItem],
    graph_summary: Option<&str>,
    include_memory: bool,
    include_documents: bool,
    degraded: bool,
    warnings: &[String],
    timings: &PackTimings,
    max_chars: usize,
) -> String {
    let mut out = String::from("# Context Pack (memory + documents, non-LLM)\n");
    if degraded {
        out.push_str("DEGRADED: partial context — one or more retrieval backends/lanes failed or timed out; see warnings.\n");
    }
    if !warnings.is_empty() {
        out.push_str("Warnings:\n");
        for warning in warnings {
            out.push_str(&format!("- {warning}\n"));
        }
    }
    out.push_str(&format!(
        "Timings (ms): memory={:.1}, documents={:.1}, total={:.1}\n",
        timings.memory_ms, timings.documents_ms, timings.total_ms
    ));

    if include_memory {
        out.push_str("\n<memory_context>\n");
        if memories.is_empty() {
            out.push_str("(no memories matched)\n");
        } else {
            let mut last_tier = String::new();
            for (index, item) in memories.iter().enumerate() {
                if item.tier != last_tier {
                    if !last_tier.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(&format!("[tier: {}]\n", item.tier));
                    last_tier = item.tier.clone();
                }
                let source = item.source.as_deref().unwrap_or("memory");
                out.push_str(&format!(
                    "- [M{}] (score={}) {} — {source}\n",
                    index + 1,
                    format_score(item.score),
                    item.text
                ));
            }
        }
        out.push_str("</memory_context>\n");
    }

    if include_documents {
        out.push_str("\n<document_context>\n");
        if documents.is_empty() && graph_summary.is_none() {
            out.push_str("(no documents matched)\n");
        } else {
            for (index, doc) in documents.iter().enumerate() {
                let source = doc.source.as_deref().unwrap_or("unknown");
                let id = doc.id.as_deref().unwrap_or("-");
                out.push_str(&format!(
                    "- [D{}] (source={source}, id={id}, score={}) {}\n",
                    index + 1,
                    format_score(doc.score),
                    doc.text
                ));
            }
            if let Some(summary) = graph_summary {
                out.push_str(&format!("[graph_summary] {summary}\n"));
            }
        }
        out.push_str("</document_context>\n");
    }

    crate::context::clamp(out, max_chars)
}

struct MemoryOutcome {
    elapsed_ms: f64,
    result: Result<Value, UpstreamFailure>,
}

struct DocsOutcome {
    elapsed_ms: f64,
    result: Result<Value, UpstreamFailure>,
}

/// Why a single upstream step did not produce a usable payload.
#[derive(Debug)]
enum UpstreamFailure {
    /// The upstream rejected the caller's identity/authorization with `401` or `403`.
    /// Always fails closed across the whole `context_pack` call.
    AuthRejected {
        /// Which upstream rejected the call (for the error message).
        backend: &'static str,
        /// Exact HTTP status (`401` or `403`).
        status: u16,
        /// Safe, bounded error message from the upstream.
        message: String,
    },
    /// Non-authorization failure (timeout, transport error, 5xx, other 4xx, lane error).
    NonAuth(String),
}

impl fmt::Display for UpstreamFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AuthRejected {
                backend,
                status,
                message,
            } => write!(
                f,
                "{backend} rejected authorization (HTTP {status}): {message}"
            ),
            Self::NonAuth(message) => f.write_str(message),
        }
    }
}

fn is_auth_status(status: u16) -> bool {
    status == 401 || status == 403
}

fn classify_fail_closed(
    resp: UpstreamResponse,
    backend: &'static str,
) -> Result<Value, UpstreamFailure> {
    if is_auth_status(resp.status) {
        let status = resp.status;
        let message = match response::classify(resp) {
            Ok(_) => "authorization rejected".to_string(),
            Err(err) => err,
        };
        return Err(UpstreamFailure::AuthRejected {
            backend,
            status,
            message,
        });
    }
    response::classify(resp).map_err(UpstreamFailure::NonAuth)
}

/// Fail closed immediately: `isError: true` with an EMPTY `memories` and
/// `documents` payload so no private context from the other backend can leak.
fn fail_closed_outcome(failure: &UpstreamFailure, timings: PackTimings) -> ToolOutcome {
    let error_code = match failure {
        UpstreamFailure::AuthRejected { status, .. } => Some(*status),
        UpstreamFailure::NonAuth(_) => None,
    };
    let message = format!(
        "context_pack failed closed: upstream authorization rejected ({failure}). \
         No memory or document context was returned."
    );
    ToolOutcome::error_with_data(
        message.clone(),
        json!({
            "memories": [],
            "documents": [],
            "timings_ms": timings,
            "degraded": false,
            "warnings": [message],
            "error_code": error_code,
        }),
    )
}

/// Run the fused context pack for a resolved [`CallerContext`].
pub async fn run_context_pack(
    config: &Config,
    ctx: &CallerContext,
    upstream: &Upstream,
    args: &Value,
) -> ToolOutcome {
    let input = match ContextPackInput::from_args(args) {
        Ok(input) => input,
        Err(message) => {
            return ToolOutcome::error_with_data(
                message.clone(),
                json!({
                    "memories": [],
                    "documents": [],
                    "timings_ms": {"memory_ms": 0.0, "documents_ms": 0.0, "total_ms": 0.0},
                    "degraded": false,
                    "warnings": [message],
                    "error": message,
                }),
            )
        }
    };

    let scope = match ctx.resolve_context_scope(args, config) {
        Ok(scope) => scope,
        Err(failure) => {
            return ToolOutcome::error_with_data(
                failure.message.clone(),
                json!({
                    "memories": [],
                    "documents": [],
                    "timings_ms": {"memory_ms": 0.0, "documents_ms": 0.0, "total_ms": 0.0},
                    "degraded": false,
                    "warnings": [failure.message],
                    "error_code": failure.status,
                }),
            )
        }
    };

    let started = Instant::now();
    let budget = Duration::from_millis(input.timeout_ms);

    let memory_future = async {
        if !input.include_memory {
            return None;
        }
        let t0 = Instant::now();
        let body = input.memory_body(&scope, &ctx.actor_role());
        let call = upstream.memory_post(config, "/v1/memory/retrieve", body);
        let outcome = match tokio::time::timeout(budget, call).await {
            Ok(Ok(resp)) => classify_fail_closed(resp, "byrag-mem /v1/memory/retrieve"),
            Ok(Err(err)) => Err(UpstreamFailure::NonAuth(err.to_string())),
            Err(_) => Err(UpstreamFailure::NonAuth(format!(
                "timeout: memory retrieval exceeded budget of {} ms",
                input.timeout_ms
            ))),
        };
        Some(MemoryOutcome {
            elapsed_ms: round_ms(t0.elapsed().as_secs_f64() * 1_000.0),
            result: outcome,
        })
    };

    let docs_future = async {
        if !input.include_documents {
            return None;
        }
        let t0 = Instant::now();
        let body = input.rag_body();
        let call = upstream.rag_post_auth(config, "/api/retrieve", body, &scope.rag_auth, budget);
        let outcome = match tokio::time::timeout(budget, call).await {
            Ok(Ok(resp)) => classify_fail_closed(resp, "byrag-rag /api/retrieve"),
            Ok(Err(err)) => Err(UpstreamFailure::NonAuth(err.to_string())),
            Err(_) => Err(UpstreamFailure::NonAuth(format!(
                "timeout: document retrieval exceeded budget of {} ms",
                input.timeout_ms
            ))),
        };
        Some(DocsOutcome {
            elapsed_ms: round_ms(t0.elapsed().as_secs_f64() * 1_000.0),
            result: outcome,
        })
    };

    // When documents are skipped, `/api/retrieve` never runs. Under projection
    // auth (`byrag-mem` itself does not know about `byrag-rag` tenant/user
    // deactivation), probe `byrag-rag` `GET /api/me` concurrently with memory so
    // a deactivated tenant/user still fails closed on memory-only reads.
    let auth_probe_future = async {
        if input.include_documents || !matches!(scope.rag_auth, RagAuth::Projection { .. }) {
            return None;
        }
        let call = upstream.rag_me_auth(config, &scope.rag_auth, budget);
        match tokio::time::timeout(budget, call).await {
            Ok(Ok(resp)) => Some(
                classify_fail_closed(resp, "byrag-rag /api/me authorization probe").map(|_| ()),
            ),
            Ok(Err(err)) => Some(Err(UpstreamFailure::NonAuth(err.to_string()))),
            Err(_) => Some(Err(UpstreamFailure::NonAuth(format!(
                "timeout: authorization probe exceeded budget of {} ms",
                input.timeout_ms
            )))),
        }
    };

    let (memory_res, docs_res, auth_probe_res) =
        tokio::join!(memory_future, docs_future, auth_probe_future);

    let memory_ms = memory_res
        .as_ref()
        .map_or(0.0, |outcome| outcome.elapsed_ms);
    let documents_ms = docs_res.as_ref().map_or(0.0, |outcome| outcome.elapsed_ms);
    let total_ms = round_ms(started.elapsed().as_secs_f64() * 1_000.0);
    let timings = PackTimings {
        memory_ms,
        documents_ms,
        total_ms,
    };

    // Fail closed on ANY upstream 401/403 before emitting either side's items.
    let auth_failure = [
        memory_res.as_ref().and_then(|o| o.result.as_ref().err()),
        docs_res.as_ref().and_then(|o| o.result.as_ref().err()),
        auth_probe_res.as_ref().and_then(|r| r.as_ref().err()),
    ]
    .into_iter()
    .flatten()
    .find(|failure| matches!(failure, UpstreamFailure::AuthRejected { .. }));
    if let Some(failure) = auth_failure {
        return fail_closed_outcome(failure, timings);
    }

    let mut memories = Vec::new();
    let mut documents = Vec::new();
    let mut graph_summary: Option<String> = None;
    let mut warnings: Vec<String> = Vec::new();

    let mut memory_ok = !input.include_memory;
    let mut mem_lane_failed = false;
    let mut docs_ok = !input.include_documents;
    let mut docs_channel_degraded = false;

    if let Some(mem) = memory_res {
        match mem.result {
            Ok(data) => {
                let (items, lane_warnings) = parse_memory_data(&data, &scope, 1_200);
                memories = items;
                mem_lane_failed = !lane_warnings.is_empty();
                warnings.extend(lane_warnings);
                memory_ok = true;
            }
            Err(failure) => {
                warnings.push(format!("memory retrieval failed: {failure}"));
            }
        }
    }

    if let Some(docs) = docs_res {
        match docs.result {
            Ok(data) => {
                let channel_errors = parse_channel_errors(&data);
                if !channel_errors.is_empty() {
                    docs_channel_degraded = true;
                    warnings.push(format!(
                        "document retrieval channel degradation: {}",
                        channel_errors.join("; ")
                    ));
                }
                let (docs, summary) = parse_documents_response(&data, 2_000);
                documents = docs;
                graph_summary = summary;
                docs_ok = true;
            }
            Err(failure) => {
                warnings.push(format!("document retrieval failed: {failure}"));
            }
        }
    }

    let mut auth_probe_degraded = false;
    if let Some(Err(failure)) = auth_probe_res {
        auth_probe_degraded = true;
        warnings.push(format!("authorization probe degraded: {failure}"));
    }

    // Both attempted backends failed -> explicit error result, never fake empty success.
    if !memory_ok && !docs_ok {
        let reason = warnings.join("; ");
        return ToolOutcome::error_with_data(
            format!("context_pack failed: all requested backends failed ({reason})"),
            json!({
                "memories": memories,
                "documents": documents,
                "timings_ms": timings,
                "degraded": false,
                "warnings": warnings,
            }),
        );
    }

    let degraded = (input.include_memory && (!memory_ok || mem_lane_failed))
        || (input.include_documents && (!docs_ok || docs_channel_degraded))
        || auth_probe_degraded;
    let text = render_pack_text(
        &memories,
        &documents,
        graph_summary.as_deref(),
        input.include_memory,
        input.include_documents,
        degraded,
        &warnings,
        &timings,
        input.max_chars,
    );

    let structured = json!({
        "memories": memories,
        "documents": documents,
        "timings_ms": timings,
        "degraded": degraded,
        "warnings": warnings,
        "tenant_id": scope.tenant_id,
        "workspace_id": scope.workspace_id,
    });

    ToolOutcome::ok_with_structured(text, structured)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::caller::{IdentitySource, RagAuth};

    fn scope() -> ContextScope {
        ContextScope {
            tenant_id: "tenant-a".to_string(),
            workspace_id: "ws-a".to_string(),
            actor_user_id: Some("alice".to_string()),
            rag_auth: RagAuth::ConfigJwt,
        }
    }

    #[test]
    fn input_validation_and_clamping() {
        assert!(ContextPackInput::from_args(&json!({})).is_err());
        assert!(ContextPackInput::from_args(&json!({"query": "   "})).is_err());
        assert!(ContextPackInput::from_args(&json!({
            "query": "q", "include_memory": false, "include_documents": false
        }))
        .is_err());
        assert!(ContextPackInput::from_args(&json!({
            "query": "q", "tiers": ["unknown-tier"]
        }))
        .is_err());
        for removed in ["wm", "graph"] {
            let err = ContextPackInput::from_args(&json!({"query": "q", "tiers": [removed]}))
                .unwrap_err();
            assert!(err.contains("Unsupported memory tier"), "{err}");
            assert!(err.contains("preferences, semantic, stm"), "{err}");
        }
        assert!(
            ContextPackInput::from_args(&json!({"query": "q", "as_of": "not-a-time"})).is_err()
        );
        // context_pack schema rejects `tenant_id` via validate() (tested in tests/context_pack.rs);
        // even if passed internally, from_args ignores it.

        let input = ContextPackInput::from_args(&json!({
            "query": "  grpc timeout  ",
            "top_k": 500,
            "doc_top_k": 40,
            "timeout_ms": 99_999
        }))
        .unwrap();
        assert_eq!(input.query, "grpc timeout");
        assert_eq!(input.top_k, 50);
        assert_eq!(input.doc_top_k, 40);
        assert_eq!(
            input.rag_top_k, 20,
            "doc_top_k clamped to /api/retrieve max 20"
        );
        assert_eq!(input.timeout_ms, 10_000);

        let low = ContextPackInput::from_args(&json!({
            "query": "q", "top_k": 0, "doc_top_k": -3, "timeout_ms": 1
        }))
        .unwrap();
        assert_eq!(low.top_k, 1);
        assert_eq!(low.doc_top_k, 1);
        assert_eq!(low.timeout_ms, 50);

        let defaults = ContextPackInput::from_args(&json!({"query": "q"})).unwrap();
        assert_eq!(defaults.top_k, 8);
        assert_eq!(defaults.doc_top_k, 5);
        assert_eq!(defaults.timeout_ms, 2_000);
        assert!(defaults.include_memory && defaults.include_documents);
        assert!(!defaults.auto_route);
    }

    #[test]
    fn rag_body_has_only_retrieve_request_fields() {
        let input = ContextPackInput::from_args(&json!({"query": "gRPC timeout"})).unwrap();
        let body = input.rag_body();
        assert_eq!(body["question"], json!("gRPC timeout"));
        assert_eq!(body["top_k"], json!(5));
        assert!(body.get("query").is_none());
        assert!(body.get("tenant_id").is_none());
        assert!(body.get("mode").is_none());
        assert_eq!(body["auto_route"], json!(false));
    }

    #[test]
    fn memory_body_uses_context_scope_and_user_role() {
        let input = ContextPackInput::from_args(&json!({"query": "prefs", "top_k": 4})).unwrap();
        let body = input.memory_body(&scope(), "user");
        assert_eq!(body["tenant_id"], json!("tenant-a"));
        assert_eq!(body["workspace_id"], json!("ws-a"));
        assert_eq!(body["actor_user_id"], json!("alice"));
        assert_eq!(body["actor_role"], json!("user"));
        assert_eq!(body["timeout_ms"], json!(2_000));
        assert!(body.get("queries").and_then(Value::as_array).is_some());
    }

    #[test]
    fn parses_retrieve_and_document_shapes() {
        let mem_data = json!({
            "results": [
                {"name": "preferences", "kind": "read", "ok": true, "data": {"lang": "zh-CN"}},
                {"name": "semantic", "kind": "search", "ok": true, "data": {"hits": [
                    {"snippet": "Project uses Rust", "path": "memory/2027-01-02.md", "line": 1, "entry_id": "e1", "tier": "semantic", "score": 0.8}
                ]}},
                {"name": "broken", "kind": "search", "ok": false, "error": {"message": "boom", "code": "422"}}
            ]
        });
        let (mems, warns) = parse_memory_data(&mem_data, &scope(), 1_000);
        assert_eq!(mems.len(), 2);
        assert_eq!(warns.len(), 1);
        assert!(warns[0].contains("broken"));

        let rag_body = json!({
            "source_documents": [
                {"id": "c1", "source": "runbook.md", "text": "gRPC timeout = 120ms", "rrf_score": 0.02, "rerank_score": 0.91}
            ]
        });
        let (docs, _) = parse_documents_response(&rag_body, 1_000);
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].source.as_deref(), Some("runbook.md"));
        assert_eq!(docs[0].score, Some(0.91));
    }

    #[tokio::test]
    async fn run_context_pack_with_removed_tiers_returns_error_and_zero_lanes() {
        for tier in ["wm", "graph"] {
            let outcome = run_context_pack(
                &Config::default(),
                &crate::caller::CallerContext::from_config(&Config::default()),
                &Upstream::new(),
                &json!({"query": "q", "tiers": [tier]}),
            )
            .await;
            assert!(outcome.is_error, "{tier} must produce isError=true");
            assert!(
                outcome.text.contains("Unsupported memory tier"),
                "{}",
                outcome.text
            );
            assert_eq!(outcome.structured_content.unwrap()["memories"], json!([]));
        }
    }

    #[test]
    fn memory_body_default_emits_only_three_tiers_and_passes_as_of_in_queries() {
        let input = ContextPackInput::from_args(&json!({
            "query": "q", "as_of": "2027-01-02T10:00:00Z", "exclude_recent_turns": 3,
            "entity": "billing-service"
        }))
        .unwrap();
        let body = input.memory_body(&scope(), "user");
        assert!(body.get("as_of").is_none());
        let lanes = body["queries"].as_array().unwrap();
        let names: Vec<&str> = lanes.iter().map(|l| l["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["preferences", "stm", "semantic"]);
        for lane in lanes {
            assert_eq!(lane["as_of"], json!("2027-01-02T10:00:00Z"));
        }
    }

    #[test]
    fn parse_memory_data_never_renders_wm_or_graph_lanes_and_prefers_canonical_text() {
        let data = json!({
            "results": [
                {"name": "wm", "kind": "read", "ok": true, "data": {"state": "LEAKED_WM"}},
                {"name": "graph", "kind": "search", "ok": true, "data": {"hits": [{"snippet": "LEAKED_GRAPH", "tier": "graph"}]}},
                {"name": "stm", "kind": "read", "ok": true, "data": [
                    {"summary": "clean summary", "content": "clean summary", "occurred_at": "2027-01-01T10:00:00Z", "recorded_at": "2027-01-01T11:00:00Z", "entry_id": "s1"}
                ]},
                {"name": "semantic", "kind": "search", "ok": true, "data": {"hits": [
                    {"snippet": "snippet", "data": {"text": "clean semantic text", "occurred_at": "2027-01-01T08:00:00Z", "recorded_at": "2027-01-01T09:00:00Z"}, "tier": "semantic", "entry_id": "m1"}
                ]}}
            ]
        });
        let (mems, warns) = parse_memory_data(&data, &scope(), 1000);
        assert!(warns.is_empty());
        assert_eq!(mems.len(), 2);
        assert_eq!(mems[0].tier, "stm");
        assert_eq!(mems[0].text, "clean summary");
        assert_eq!(mems[0].summary.as_deref(), Some("clean summary"));
        assert_eq!(mems[0].occurred_at.as_deref(), Some("2027-01-01T10:00:00Z"));
        assert_eq!(mems[1].tier, "semantic");
        assert_eq!(mems[1].text, "clean semantic text");
        assert!(!render_pack_text(
            &mems,
            &[],
            None,
            true,
            false,
            false,
            &[],
            &PackTimings {
                memory_ms: 1.0,
                documents_ms: 0.0,
                total_ms: 1.0
            },
            6000
        )
        .contains("LEAKED_"));
    }

    #[test]
    fn bearer_caller_context_uses_token_for_rag() {
        let ctx = CallerContext {
            source: IdentitySource::BearerJwt {
                token: "tok".to_string(),
                tenant_id: "tenant-x".to_string(),
                username: "bob".to_string(),
            },
            default_tenant_id: "t".to_string(),
            default_workspace_id: "w".to_string(),
            default_actor_user_id: None,
            configured_actor_role: "user".to_string(),
            header_workspace_id: None,
            header_actor_user_id: None,
            allow_scope_override: true,
        };
        let scope = ctx
            .resolve_context_scope(&json!({"tenant_id": "other"}), &Config::default())
            .unwrap();
        assert_eq!(scope.tenant_id, "tenant-x");
        assert_eq!(scope.rag_auth, RagAuth::Bearer("tok".to_string()));
    }
}
