//! Response bodies of the AMF memory service contract.
//!
//! Every successful response is wrapped in [`SuccessEnvelope`]
//! (`{"status":"success","data":…}`); every failure in [`crate::ApiError`]
//! (`{"status":"error","message":…,"code":…}`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::contract::Metadata;
use crate::tier::{MemoryKind, Scope, Tier};

/// Outer envelope of every successful response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuccessEnvelope<T> {
    /// Always `"success"`.
    pub status: String,
    /// Endpoint-specific payload.
    pub data: T,
}

impl<T> SuccessEnvelope<T> {
    /// Wrap `data`.
    pub fn new(data: T) -> Self {
        Self {
            status: "success".to_string(),
            data,
        }
    }
}

/// `data` of `POST /v1/memory/write`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WriteResponse {
    /// Id of the written entry (also stored as `metadata.id`).
    pub entry_id: String,
    /// Workspace-relative Markdown path.
    pub path: String,
    /// 1-based line of the entry header inside the file.
    pub line_start: u64,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: String,
    /// Ids of the entries this write replaced (empty for an append and for the
    /// first version of a key or file). Absent from the JSON when empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded_entry_ids: Vec<String>,
    /// Entry ids explicitly or automatically superseded by this write (`metadata.superseded_by`).
    /// Distinct from `superseded_entry_ids` (which tracks replaced upsert versions).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub superseded: Vec<String>,
}

/// One search result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Relevance score (BM25-derived for lexical hits, RRF score when fused with vector hits).
    pub score: f64,
    /// Content excerpt around the match (~200 characters).
    pub snippet: String,
    /// Workspace-relative Markdown path.
    pub path: String,
    /// 1-based line of the entry header.
    pub line: u64,
    /// Entry id.
    pub entry_id: Option<String>,
    /// Entry tier.
    pub tier: Option<Tier>,
    /// Entry scope.
    pub scope: Option<Scope>,
    /// Fixed memory kind for the tier.
    pub memory_kind: Option<MemoryKind>,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: Option<String>,
    /// Full entry metadata.
    pub metadata: Metadata,
    /// Canonical tier JSON object (11 keys for `preferences`, 14 for `semantic`/`stm`).
    #[serde(default)]
    pub data: Value,
}

/// `data` of `POST /v1/memory/search`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResponse {
    /// Hits ordered by descending score.
    pub hits: Vec<SearchHit>,
}

/// `data` of `POST /v1/memory/get`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GetResponse {
    /// Workspace-relative Markdown path.
    pub path: String,
    /// File content (optionally a line window).
    pub content: String,
}

/// `data` of `POST /v1/memory/delete_by_path` and `POST /v1/memory/delete`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeleteResponse {
    /// Number of entries removed from Markdown and the index.
    pub deleted: u64,
}

/// `data` of `POST /v1/memory/stats`.
///
/// Every count comes from the workspace's SQLite index; no Markdown file is
/// scanned. Tier keys are the wire tier names; a tier without entries is absent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatsResponse {
    /// Total number of indexed entries.
    pub entries: u64,
    /// Entries per tier.
    pub by_tier: std::collections::BTreeMap<String, u64>,
    /// Entries per scope.
    pub by_scope: std::collections::BTreeMap<String, u64>,
    /// Entries per `memory_kind`.
    pub by_memory_kind: std::collections::BTreeMap<String, u64>,
    /// Number of Markdown files with at least one indexed entry.
    pub files: u64,
    /// Index facts.
    pub index: IndexStats,
}

/// Facts about one workspace's index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IndexStats {
    /// `true` when the index answers queries.
    pub ok: bool,
    /// Schema version of the index file.
    pub schema_version: i64,
    /// `true` when the vector backend is enabled for this service.
    pub vector_enabled: bool,
}

/// `data` of `POST /v1/memory/index/rebuild`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RebuildResponse {
    /// Number of entries re-indexed from the Markdown files.
    pub rebuilt: u64,
    /// Number of entries re-upserted into the vector backend (0 when disabled).
    pub vector_upserted: u64,
    /// `true` when the vector re-upsert was attempted but failed (fail-open).
    pub vector_failed: bool,
}

/// `data` of `POST /v1/memory/read`. The shape depends on the tier:
///
/// * `preferences` — object `{key: value}`, or a single value when `key` is given
/// * `stm` — array of 14-key canonical STM items, oldest last
/// * `semantic` — `422` (read through search)
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ReadData {
    /// `preferences` with a specific key: the raw stored value (or `null`).
    Value(Value),
    /// `preferences` listing: `{key: value}`.
    Map(serde_json::Map<String, Value>),
    /// `stm` items, latest last.
    List(Vec<Value>),
}

/// `data` of `POST /v1/memory/retrieve`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrieveResponse {
    /// One result per query, in request order.
    pub results: Vec<RetrieveResult>,
    /// Number of backend calls the request issued (one per query).
    pub backend_calls: usize,
}

/// One query's outcome.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetrieveResult {
    /// The query's `name`.
    pub name: String,
    /// The query's `kind`.
    pub kind: crate::contract::RetrieveKind,
    /// `true` when the query succeeded.
    pub ok: bool,
    /// The payload, shaped exactly like `data` of `/v1/memory/read` or
    /// `/v1/memory/search`. Absent when `ok` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    /// Why the query failed. Absent when `ok` is `true`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RetrieveError>,
    /// Measured wall time of this query in milliseconds. Absent when `ok` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<f64>,
}

/// Why one query of a retrieve request failed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrieveError {
    /// The original error message, or `timeout`.
    pub message: String,
    /// The original HTTP status as a string (`"422"`), or `timeout`.
    pub code: String,
}

/// `data` of `GET /v1/memory/status`.
///
/// The first block is the AMF status schema (all values derived from the
/// configuration and the environment, never a secret); the second block is the
/// service's own detail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StatusResponse {
    /// Always `byrag`.
    pub mode: String,
    /// Always `byrag` (the AMF profile this backend implements).
    pub profile: String,
    /// Always `byrag_memory`.
    pub backend: String,
    /// `true`: the service stores memory.
    pub store: bool,
    /// `true`: the service retrieves memory.
    pub retrieve: bool,
    /// `true`: `POST /v1/memory/retrieve` is available.
    pub bulk_retrieve: bool,
    /// `true`: lexical FTS retrieval is always available.
    pub fts: bool,
    /// `true` when the vector backend is enabled.
    pub vector: bool,
    /// `true` when `RERANK_BASE_URL` is configured.
    pub rerank: bool,
    /// `true` when `DECISION_API_URL` is configured.
    pub decision: bool,
    /// `true` when `LLM_BASE_URL` is configured.
    pub llm: bool,
    /// Always `false`: this service degrades per query, never as a whole.
    pub degraded: bool,
    /// Always `null`: this service is the upstream.
    pub upstream: Option<String>,
    /// `true` when the vector backend is enabled.
    pub vector_enabled: bool,
    /// `EMBEDDING_MODEL`, or `null` when unset.
    pub embedding_model: Option<String>,
    /// `RERANK_MODEL`, or `null` when unset.
    pub rerank_model: Option<String>,
    /// The decision router model this service reports.
    pub decision_model: String,
    /// `LLM_MODEL`, or `null` when unset.
    pub llm_model: Option<String>,
    /// Storage root of the per-tenant/workspace layout.
    pub file_root: String,
    /// Always `false`: the index is maintained on every write.
    pub index_rebuild_required: bool,

    /// Always `byrag-mem`.
    pub service: String,
    /// Crate version.
    pub version: String,
    /// Registered vector backend name (`noop` when none).
    pub vector_backend: String,
    /// Storage root of the per-tenant/workspace layout.
    pub data_root: String,
    /// Number of workspaces opened so far in this process.
    pub workspaces: usize,
    /// `true` when a service key is configured (the value is never returned).
    pub api_key_configured: bool,
    /// `true` when at least one tenant is allowed.
    pub tenants_configured: bool,
    /// Counters of the vector backend's query-vector cache, or `null` when the
    /// backend has none (no keys, no text, no tenant data).
    #[serde(default)]
    pub query_vector_cache: Option<crate::vector::QueryVectorCacheStats>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn write_response_field_shape() {
        let value = serde_json::to_value(SuccessEnvelope::new(WriteResponse {
            entry_id: "e".into(),
            path: "memory/2026-01-01.md".into(),
            line_start: 3,
            created_at: "2026-01-01T00:00:00+00:00".into(),
            superseded_entry_ids: Vec::new(),
            superseded: vec!["old-1".to_string()],
        }))
        .unwrap();
        assert_eq!(
            value,
            json!({
                "status": "success",
                "data": {
                    "entry_id": "e",
                    "path": "memory/2026-01-01.md",
                    "line_start": 3,
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "superseded": ["old-1"]
                }
            })
        );
    }

    #[test]
    fn search_hit_field_shape() {
        let mut metadata = Metadata::new();
        metadata.insert("memory_kind".into(), json!("semantic_fact"));
        let hit = SearchHit {
            score: 1.5,
            snippet: "s".into(),
            path: "memory/2026-01-01.md".into(),
            line: 1,
            entry_id: Some("e".into()),
            tier: Some(Tier::Semantic),
            scope: Some(Scope::Project),
            memory_kind: Some(MemoryKind::SemanticFact),
            created_at: Some("2026-01-01T00:00:00+00:00".into()),
            metadata,
            data: serde_json::json!({"text": "s"}),
        };
        let value =
            serde_json::to_value(SuccessEnvelope::new(SearchResponse { hits: vec![hit] })).unwrap();
        let hit_value = &value["data"]["hits"][0];
        for key in [
            "score",
            "snippet",
            "path",
            "line",
            "entry_id",
            "tier",
            "scope",
            "memory_kind",
            "created_at",
            "metadata",
            "data",
        ] {
            assert!(hit_value.get(key).is_some(), "missing key {key}");
        }
        assert_eq!(hit_value["tier"], json!("semantic"));
        assert_eq!(hit_value["memory_kind"], json!("semantic_fact"));
    }

    #[test]
    fn read_data_variants_serialize_untagged() {
        assert_eq!(
            serde_json::to_value(ReadData::Value(json!(null))).unwrap(),
            json!(null)
        );
        assert_eq!(
            serde_json::to_value(ReadData::List(vec![json!({"a": 1})])).unwrap(),
            json!([{"a": 1}])
        );
        let mut map = serde_json::Map::new();
        map.insert("k".into(), json!("v"));
        assert_eq!(
            serde_json::to_value(ReadData::Map(map)).unwrap(),
            json!({"k": "v"})
        );
    }

    #[test]
    fn stats_rebuild_and_status_shapes() {
        let stats = StatsResponse {
            entries: 3,
            by_tier: [("semantic".to_string(), 3)].into_iter().collect(),
            by_scope: [("project".to_string(), 3)].into_iter().collect(),
            by_memory_kind: [("semantic_fact".to_string(), 3)].into_iter().collect(),
            files: 1,
            index: IndexStats {
                ok: true,
                schema_version: 1,
                vector_enabled: false,
            },
        };
        assert_eq!(
            serde_json::to_value(SuccessEnvelope::new(stats)).unwrap(),
            json!({
                "status": "success",
                "data": {
                    "entries": 3,
                    "by_tier": {"semantic": 3},
                    "by_scope": {"project": 3},
                    "by_memory_kind": {"semantic_fact": 3},
                    "files": 1,
                    "index": {"ok": true, "schema_version": 1, "vector_enabled": false}
                }
            })
        );

        let rebuild = RebuildResponse {
            rebuilt: 2,
            vector_upserted: 0,
            vector_failed: false,
        };
        assert_eq!(
            serde_json::to_value(SuccessEnvelope::new(rebuild)).unwrap()["data"],
            json!({"rebuilt": 2, "vector_upserted": 0, "vector_failed": false})
        );

        let status = StatusResponse {
            mode: "byrag".into(),
            profile: "byrag".into(),
            backend: "byrag_memory".into(),
            store: true,
            retrieve: true,
            bulk_retrieve: true,
            fts: true,
            vector: false,
            rerank: false,
            decision: false,
            llm: false,
            degraded: false,
            upstream: None,
            vector_enabled: false,
            embedding_model: None,
            rerank_model: None,
            decision_model: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16".into(),
            llm_model: None,
            file_root: "/data".into(),
            index_rebuild_required: false,
            service: "byrag-mem".into(),
            version: "0.1.0".into(),
            vector_backend: "noop".into(),
            data_root: "/data".into(),
            workspaces: 0,
            api_key_configured: true,
            tenants_configured: true,
            query_vector_cache: None,
        };
        let value = serde_json::to_value(SuccessEnvelope::new(status)).unwrap();
        assert_eq!(value["status"], "success");
        let data = &value["data"];
        assert_eq!(data["service"], "byrag-mem");
        assert_eq!(data["vector"], false);
        assert_eq!(data["vector_backend"], "noop");
        assert_eq!(data["workspaces"], 0);
        assert_eq!(data["mode"], "byrag");
        assert_eq!(data["profile"], "byrag");
        assert_eq!(data["backend"], "byrag_memory");
        assert_eq!(data["upstream"], json!(null));
        assert_eq!(data["embedding_model"], json!(null));
    }

    #[test]
    fn retrieve_result_shape() {
        let ok = RetrieveResult {
            name: "semantic".into(),
            kind: crate::contract::RetrieveKind::Search,
            ok: true,
            data: Some(json!({"hits": []})),
            error: None,
            latency_ms: Some(0.58),
        };
        assert_eq!(
            serde_json::to_value(&ok).unwrap(),
            json!({
                "name": "semantic",
                "kind": "search",
                "ok": true,
                "data": {"hits": []},
                "latency_ms": 0.58
            })
        );

        let failed = RetrieveResult {
            name: "bad".into(),
            kind: crate::contract::RetrieveKind::Search,
            ok: false,
            data: None,
            error: Some(RetrieveError {
                message: "Unsupported tier: wm".into(),
                code: "422".into(),
            }),
            latency_ms: None,
        };
        assert_eq!(
            serde_json::to_value(&failed).unwrap(),
            json!({
                "name": "bad",
                "kind": "search",
                "ok": false,
                "error": {"message": "Unsupported tier: wm", "code": "422"}
            })
        );

        let response = RetrieveResponse {
            results: vec![ok, failed],
            backend_calls: 2,
        };
        let value = serde_json::to_value(SuccessEnvelope::new(response)).unwrap();
        assert_eq!(value["status"], "success");
        assert_eq!(value["data"]["backend_calls"], 2);
        assert_eq!(value["data"]["results"].as_array().unwrap().len(), 2);
    }
}
