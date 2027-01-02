//! Request bodies of the AMF memory service contract.
//!
//! Every body carries `tenant_id` + `workspace_id` (both required and non-empty).
//! Tier/scope stay plain strings here so the HTTP layer can answer with the
//! contract's own `422` envelope instead of a serde rejection.

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

/// Metadata object (`{string: any}`).
pub type Metadata = Map<String, Value>;

/// Fold the AMF top-level write fields into a copy of `metadata`.
///
/// A key already present in `metadata` (even with a `null` value) is kept, so
/// `metadata` keeps precedence over the top-level field. `user_id` is *not*
/// folded: it is an alternative caller identity, resolved by
/// [`write_owner_fallback`].
pub fn fold_write_metadata(request: &WriteRequest) -> Metadata {
    let mut metadata = request.metadata.clone();
    let mut insert = |key: &str, value: Option<Value>| {
        if let Some(value) = value {
            metadata.entry(key.to_string()).or_insert(value);
        }
    };
    insert("key", request.key.clone().map(Value::String));
    insert("value", request.value.clone());
    insert("task_id", request.task_id.clone().map(Value::String));
    insert("ttl_s", request.ttl_s.map(Value::from));
    insert("supersedes", request.supersedes.clone());
    if let Some(data) = &request.data {
        if let Some(obj) = data.as_object() {
            for (key, value) in obj {
                metadata.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
    }
    for (key, value) in [
        ("occurred_at", &request.occurred_at),
        ("occurred_from", &request.occurred_from),
        ("occurred_to", &request.occurred_to),
        ("valid_from", &request.valid_from),
        ("valid_until", &request.valid_until),
        ("expires_at", &request.expires_at),
    ] {
        if let Some(value) = value {
            metadata
                .entry(key.to_string())
                .or_insert_with(|| value.clone());
        }
    }
    metadata
}

/// Identity of the caller for a write: `actor_user_id`, else `user_id`.
///
/// `metadata.user_id` is handled by the tier planners on top of this: an
/// explicit `metadata.user_id` must equal the caller unless the caller is
/// privileged, in which case it names the owner.
pub fn write_owner_fallback(request: &WriteRequest) -> Option<&str> {
    fn non_empty(value: &Option<String>) -> Option<&str> {
        value
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
    }
    non_empty(&request.actor_user_id).or_else(|| non_empty(&request.user_id))
}

/// `POST /v1/memory/write`
#[derive(Debug, Clone, Deserialize)]
pub struct WriteRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// One of `preferences|semantic|stm` (`wm`/`graph` return 422).
    pub tier: String,
    /// `user|project|workspace`; defaults to `project`.
    #[serde(default)]
    pub scope: Option<String>,
    /// Entry body (Markdown / plain text / JSON code block).
    #[serde(default)]
    pub content: String,
    /// Free-form entry metadata.
    #[serde(default)]
    pub metadata: Metadata,
    /// Optional routing hint; must match the tier's canonical target when present.
    #[serde(default)]
    pub target: Option<String>,
    /// Required for `stm` (body or `metadata.conversation_id`).
    #[serde(default)]
    pub conversation_id: Option<String>,
    /// Legacy `wm` task id, kept for deserialization compatibility only
    /// (never routes to `wm`; folded into informational metadata).
    #[serde(default)]
    pub task_id: Option<String>,
    /// Caller identity; required for private tiers.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role; `admin`/`owner` may read other actors' private entries.
    #[serde(default)]
    pub actor_role: Option<String>,
    /// Owner to write on behalf of (AMF `WriteRequest.user_id`). Used only when
    /// `actor_user_id` is absent; `metadata.user_id` still wins over both.
    #[serde(default)]
    pub user_id: Option<String>,
    /// Preference key fallback when `metadata.key` is absent (`preferences`).
    #[serde(default)]
    pub key: Option<String>,
    /// Preference value fallback when `metadata.value` is absent (`preferences`).
    #[serde(default)]
    pub value: Option<Value>,
    /// Canonical structured payload for the tier (alias: `json`).
    #[serde(default, alias = "json")]
    pub data: Option<Value>,
    /// Event time (semantic / stm), ISO 8601 or unix epoch seconds.
    #[serde(default)]
    pub occurred_at: Option<Value>,
    /// Event span start (stm).
    #[serde(default)]
    pub occurred_from: Option<Value>,
    /// Event span end (stm).
    #[serde(default)]
    pub occurred_to: Option<Value>,
    /// Validity window start (preferences / semantic).
    #[serde(default)]
    pub valid_from: Option<Value>,
    /// Validity window end (preferences / semantic).
    #[serde(default)]
    pub valid_until: Option<Value>,
    /// Explicit expiry timestamp; takes precedence over `ttl_s`.
    #[serde(default)]
    pub expires_at: Option<Value>,
    /// Entry ids this memory explicitly supersedes (array of strings).
    #[serde(default)]
    pub supersedes: Option<Value>,
    /// When true on `semantic` with a single-valued `relationship`, older active
    /// facts with the same subject + relation and different object are superseded.
    #[serde(default)]
    pub auto_supersede: bool,
    /// Lifetime in seconds; stored as `metadata.expires_at_s = created_at + ttl_s`.
    #[serde(default, deserialize_with = "lenient_i64")]
    pub ttl_s: Option<i64>,
}

/// `POST /v1/memory/delete` (AMF `DeleteRequest`).
///
/// The AMF body always carries a `path` string (possibly empty) plus optional
/// `key` / `entry_id` selectors. It is handled with the same semantics as
/// [`DeleteByPathRequest`]; an empty `path` with an `entry_id` deletes by id,
/// an empty `path` without any selector is a `400`.
#[derive(Debug, Clone, Deserialize)]
pub struct DeleteRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Workspace-relative Markdown path; may be empty when `entry_id` is given.
    #[serde(default)]
    pub path: String,
    /// Preference key to delete inside `path` (AMF extension).
    #[serde(default)]
    pub key: Option<String>,
    /// Single entry id to delete.
    #[serde(default)]
    pub entry_id: Option<String>,
    /// Caller identity.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role.
    #[serde(default)]
    pub actor_role: Option<String>,
}

/// `POST /v1/memory/stats`
#[derive(Debug, Clone, Deserialize)]
pub struct StatsRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Caller identity (accepted for symmetry with the other bodies; unused).
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role (accepted for symmetry with the other bodies; unused).
    #[serde(default)]
    pub actor_role: Option<String>,
}

/// `POST /v1/memory/index/rebuild`
#[derive(Debug, Clone, Deserialize)]
pub struct RebuildRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
}

/// `GET /v1/memory/status`
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StatusRequest {
    /// Optional scope; the gateway sends none on a `GET`.
    #[serde(default)]
    pub tenant_id: Option<String>,
    /// Optional scope; the gateway sends none on a `GET`.
    #[serde(default)]
    pub workspace_id: Option<String>,
}

/// Maximum number of queries in one `POST /v1/memory/retrieve` request.
pub const MAX_RETRIEVE_QUERIES: usize = 16;
/// Default overall deadline of a retrieve request, in milliseconds.
pub const DEFAULT_RETRIEVE_TIMEOUT_MS: i64 = 4_500;
/// Upper bound of the overall retrieve deadline, in milliseconds.
pub const MAX_RETRIEVE_TIMEOUT_MS: i64 = 15_000;
/// Maximum length of a query `name`.
pub const MAX_RETRIEVE_NAME_LEN: usize = 64;

/// `POST /v1/memory/retrieve`: several reads and searches in one round trip.
///
/// `actor_user_id` / `actor_role` are the default caller identity of every
/// query. The server injects tenant, workspace and actor into each query, so a
/// query can never widen its own scope.
#[derive(Debug, Clone, Deserialize)]
pub struct RetrieveRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Default caller identity for every query.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Default caller role for every query.
    #[serde(default)]
    pub actor_role: Option<String>,
    /// The queries to run; at most [`MAX_RETRIEVE_QUERIES`], names unique.
    pub queries: Vec<RetrieveQuery>,
    /// Overall deadline in milliseconds (default 4500, capped at 15000).
    #[serde(default, deserialize_with = "lenient_i64")]
    pub timeout_ms: Option<i64>,
}

/// What a query item asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RetrieveKind {
    /// A tier read (`POST /v1/memory/read` semantics).
    Read,
    /// A retrieval search (`POST /v1/memory/search` semantics).
    Search,
}

/// One query of a [`RetrieveRequest`].
///
/// `params` holds the query's own fields exactly as `/v1/memory/read` or
/// `/v1/memory/search` would receive them; it is parsed with those request
/// types, so no business rule is duplicated. Unknown fields (for example
/// `max_queries`) are ignored.
#[derive(Debug, Clone, Deserialize)]
pub struct RetrieveQuery {
    /// Result label; `[A-Za-z0-9_-]{1,64}`, unique within the request.
    pub name: String,
    /// Read or search.
    pub kind: RetrieveKind,
    /// The per-query fields (see [`RetrieveKind`]).
    #[serde(flatten)]
    pub params: serde_json::Map<String, Value>,
}

impl RetrieveRequest {
    /// The overall deadline: the default when unset, capped at
    /// [`MAX_RETRIEVE_TIMEOUT_MS`].
    pub fn timeout(&self) -> std::time::Duration {
        let millis = self
            .timeout_ms
            .unwrap_or(DEFAULT_RETRIEVE_TIMEOUT_MS)
            .min(MAX_RETRIEVE_TIMEOUT_MS);
        std::time::Duration::from_millis(millis.max(1) as u64)
    }

    /// Validate the envelope: the query list is non-empty, within the size
    /// limit, every name is well formed and names are unique.
    ///
    /// The first violation is a `422`; the message names the offending query.
    pub fn validate(&self) -> crate::ApiResult<()> {
        if self.queries.is_empty() {
            return Err(crate::ApiError::unprocessable(
                "retrieve requires at least one query",
            ));
        }
        if self.timeout_ms.is_some_and(|millis| millis <= 0) {
            return Err(crate::ApiError::unprocessable(
                "timeout_ms must be a positive integer",
            ));
        }
        if self.queries.len() > MAX_RETRIEVE_QUERIES {
            return Err(crate::ApiError::unprocessable(format!(
                "retrieve accepts at most {MAX_RETRIEVE_QUERIES} queries, got {}",
                self.queries.len()
            )));
        }
        let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for query in &self.queries {
            if !is_valid_retrieve_name(&query.name) {
                return Err(crate::ApiError::unprocessable(format!(
                    "invalid query name {:?}: expected [A-Za-z0-9_-]{{1,{MAX_RETRIEVE_NAME_LEN}}}",
                    query.name
                )));
            }
            if !seen.insert(query.name.as_str()) {
                return Err(crate::ApiError::unprocessable(format!(
                    "duplicate query name {:?}",
                    query.name
                )));
            }
        }
        Ok(())
    }
}

/// `true` for `[A-Za-z0-9_-]{1,64}`.
pub fn is_valid_retrieve_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_RETRIEVE_NAME_LEN
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

/// `POST /v1/memory/search`
#[derive(Debug, Clone, Deserialize)]
pub struct SearchRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Free-text query (Chinese and English supported). Required key; may be ""
    /// when filtering purely by `entity` and/or `relation`.
    pub query: String,
    /// Maximum hits; defaults to 5 and is clamped to `1..=100`.
    #[serde(default, deserialize_with = "lenient_i64")]
    pub top_k: Option<i64>,
    /// Restrict to these tiers (`preferences`, `semantic`, `stm`).
    #[serde(default)]
    pub tiers: Option<Vec<String>>,
    /// Restrict to these scopes.
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
    /// Restrict to these `memory_kind` values.
    #[serde(default)]
    pub memory_kinds: Option<Vec<String>>,
    /// Restrict to entries whose workspace-relative path starts with one of these prefixes.
    #[serde(default)]
    pub path_prefixes: Option<Vec<String>>,
    /// Include superseded entries (default false).
    #[serde(default)]
    pub include_superseded: bool,
    /// Optional routing hint (`wm`/`graph` targets are rejected with 422).
    #[serde(default)]
    pub target: Option<String>,
    /// Filter hits whose `relationship.subject` or `relationship.object` matches (case-insensitive).
    #[serde(default)]
    pub entity: Option<String>,
    /// Filter hits whose canonical `relationship.relation` matches.
    #[serde(default)]
    pub relation: Option<String>,
    /// Record-time filter: keep entries with `recorded_at <= as_of` (ISO 8601 or epoch seconds).
    #[serde(default)]
    pub as_of: Option<Value>,
    /// Event/valid-time filter: entries true/occurred at `valid_at`.
    #[serde(default)]
    pub valid_at: Option<Value>,
    /// Caller identity.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role.
    #[serde(default)]
    pub actor_role: Option<String>,
}

/// `POST /v1/memory/read`
#[derive(Debug, Clone, Deserialize)]
pub struct ReadRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// One of `preferences|stm` (`semantic` is read via search; `wm`/`graph` return 422).
    pub tier: String,
    /// Conversation id (`stm`).
    #[serde(default)]
    pub conversation_id: Option<String>,
    /// Legacy `wm` task id, accepted for deserialization compatibility only.
    #[serde(default)]
    pub task_id: Option<String>,
    /// Owner to read on behalf of; defaults to the actor for non-privileged callers.
    #[serde(default)]
    pub user_id: Option<String>,
    /// Preference key (`preferences`).
    #[serde(default)]
    pub key: Option<String>,
    /// Legacy read query (ignored by remaining tiers).
    #[serde(default)]
    pub query: Option<String>,
    /// Optional routing hint (`wm`/`graph` targets are rejected with 422).
    #[serde(default)]
    pub target: Option<String>,
    /// Item cap (`stm`: default 15; `preferences`: default 50).
    #[serde(default, deserialize_with = "lenient_i64")]
    pub limit: Option<i64>,
    /// Alternative cap for `stm`.
    #[serde(default, deserialize_with = "lenient_i64")]
    pub top_k: Option<i64>,
    /// Scope filter.
    #[serde(default)]
    pub scopes: Option<Vec<String>>,
    /// Skip items overlapping the last N turns (`stm`; alias `skip_recent`).
    #[serde(default, alias = "skip_recent", deserialize_with = "lenient_i64")]
    pub exclude_recent_turns: Option<i64>,
    /// Return the selected preference versions as an array of entries for context assembly.
    #[serde(default)]
    pub include_provenance: bool,
    /// Include superseded or expired entries (`stm`/`preferences` read).
    #[serde(default)]
    pub include_superseded: bool,
    /// Record-time filter: keep entries with `recorded_at <= as_of` (ISO 8601 or epoch seconds).
    #[serde(default)]
    pub as_of: Option<Value>,
    /// Event/valid-time filter: event start and valid window at or before `valid_at`.
    #[serde(default)]
    pub valid_at: Option<Value>,
    /// Caller identity.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role.
    #[serde(default)]
    pub actor_role: Option<String>,
}

/// `POST /v1/memory/get`
#[derive(Debug, Clone, Deserialize)]
pub struct GetRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Workspace-relative Markdown path.
    pub path: String,
    /// 1-based first line to return.
    #[serde(default, deserialize_with = "lenient_i64")]
    pub start_line: Option<i64>,
    /// Maximum number of lines to return.
    #[serde(default, deserialize_with = "lenient_i64")]
    pub max_lines: Option<i64>,
    /// Caller identity.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role.
    #[serde(default)]
    pub actor_role: Option<String>,
}

impl DeleteRequest {
    /// The equivalent [`DeleteByPathRequest`]: a blank `path` becomes `None`.
    pub fn into_delete_by_path(self) -> DeleteByPathRequest {
        DeleteByPathRequest {
            tenant_id: self.tenant_id,
            workspace_id: self.workspace_id,
            path: Some(self.path).filter(|path| !path.trim().is_empty()),
            entry_id: self.entry_id,
            actor_user_id: self.actor_user_id,
            actor_role: self.actor_role,
        }
    }
}

/// `POST /v1/memory/delete_by_path`
#[derive(Debug, Clone, Deserialize)]
pub struct DeleteByPathRequest {
    /// Tenant that owns the data.
    pub tenant_id: String,
    /// Workspace inside the tenant.
    pub workspace_id: String,
    /// Workspace-relative Markdown path to compact.
    #[serde(default)]
    pub path: Option<String>,
    /// Single entry id to delete.
    #[serde(default)]
    pub entry_id: Option<String>,
    /// Caller identity.
    #[serde(default)]
    pub actor_user_id: Option<String>,
    /// Caller role.
    #[serde(default)]
    pub actor_role: Option<String>,
}

/// Canonical built-in scope labels. Open string scope labels (e.g. `conversation`) are also accepted.
pub const WRITE_SCOPES: [&str; 3] = ["user", "project", "workspace"];

/// Accept an integer, a numeric string, or `null` for optional integer fields.
fn lenient_i64<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<i64>, D::Error> {
    let value = Option::<Value>::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|f| f as i64))
            .map(Some)
            .ok_or_else(|| serde::de::Error::custom("expected an integer")),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            trimmed
                .parse::<i64>()
                .map(Some)
                .map_err(|_| serde::de::Error::custom("expected an integer"))
        }
        Some(_) => Err(serde::de::Error::custom("expected an integer")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn write_request_defaults() {
        let req: WriteRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "tier": "semantic", "content": "x"
        }))
        .unwrap();
        assert_eq!(req.scope, None);
        assert!(req.metadata.is_empty());
        assert_eq!(req.content, "x");
    }

    #[test]
    fn search_top_k_accepts_number_string_and_null() {
        let base = json!({"tenant_id":"t","workspace_id":"w","query":"q"});
        let mut with_number = base.clone();
        with_number["top_k"] = json!(7);
        let mut with_string = base.clone();
        with_string["top_k"] = json!("7");
        let mut with_null = base;
        with_null["top_k"] = json!(null);
        assert_eq!(
            serde_json::from_value::<SearchRequest>(with_number)
                .unwrap()
                .top_k,
            Some(7)
        );
        assert_eq!(
            serde_json::from_value::<SearchRequest>(with_string)
                .unwrap()
                .top_k,
            Some(7)
        );
        assert_eq!(
            serde_json::from_value::<SearchRequest>(with_null)
                .unwrap()
                .top_k,
            None
        );
    }

    #[test]
    fn search_rejects_non_integer_top_k() {
        let err = serde_json::from_value::<SearchRequest>(json!({
            "tenant_id":"t","workspace_id":"w","query":"q","top_k":[1]
        }));
        assert!(err.is_err());
    }

    #[test]
    fn write_request_accepts_the_amf_extension_fields() {
        let req: WriteRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "tier": "preferences",
            "user_id": "alice", "key": "k", "value": {"a": 1},
            "data": {"key": "k", "value": 2}, "occurred_at": "2027-01-01T00:00:00Z",
            "ttl_s": 60, "actor_role": "user", "task_id": "legacy-task"
        }))
        .unwrap();
        assert_eq!(req.user_id.as_deref(), Some("alice"));
        assert_eq!(req.key.as_deref(), Some("k"));
        assert_eq!(req.value, Some(json!({"a": 1})));
        assert_eq!(req.data, Some(json!({"key": "k", "value": 2})));
        assert_eq!(req.occurred_at, Some(json!("2027-01-01T00:00:00Z")));
        assert_eq!(req.ttl_s, Some(60));
        assert_eq!(req.task_id.as_deref(), Some("legacy-task"));
        assert_eq!(req.actor_user_id, None);
        let via_alias: WriteRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "tier": "semantic",
            "json": {"text": "hi"}
        }))
        .unwrap();
        assert_eq!(via_alias.data, Some(json!({"text": "hi"})));
    }

    #[test]
    fn write_request_extension_fields_default_to_none() {
        let req: WriteRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "tier": "semantic", "content": "x"
        }))
        .unwrap();
        assert_eq!(req.user_id, None);
        assert_eq!(req.key, None);
        assert_eq!(req.value, None);
        assert_eq!(req.data, None);
        assert_eq!(req.occurred_at, None);
        assert_eq!(req.occurred_from, None);
        assert_eq!(req.occurred_to, None);
        assert_eq!(req.valid_from, None);
        assert_eq!(req.valid_until, None);
        assert_eq!(req.expires_at, None);
        assert_eq!(req.supersedes, None);
        assert_eq!(req.ttl_s, None);
    }

    #[test]
    fn write_ttl_accepts_number_string_and_null() {
        let with = |ttl: Value| {
            serde_json::from_value::<WriteRequest>(json!({
                "tenant_id": "t", "workspace_id": "w", "tier": "stm", "ttl_s": ttl
            }))
            .unwrap()
            .ttl_s
        };
        assert_eq!(with(json!(30)), Some(30));
        assert_eq!(with(json!("30")), Some(30));
        assert_eq!(with(json!(null)), None);
        assert!(serde_json::from_value::<WriteRequest>(json!({
            "tenant_id": "t", "workspace_id": "w", "tier": "stm", "ttl_s": [1]
        }))
        .is_err());
    }

    #[test]
    fn delete_request_maps_onto_delete_by_path() {
        let by_path: DeleteRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "path": "memory/x.md",
            "key": "lang", "actor_user_id": "alice"
        }))
        .unwrap();
        assert_eq!(by_path.key.as_deref(), Some("lang"));
        let mapped = by_path.into_delete_by_path();
        assert_eq!(mapped.path.as_deref(), Some("memory/x.md"));
        assert_eq!(mapped.entry_id, None);
        assert_eq!(mapped.actor_user_id.as_deref(), Some("alice"));

        let by_id: DeleteRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "path": "", "entry_id": "e1"
        }))
        .unwrap();
        let mapped = by_id.into_delete_by_path();
        assert_eq!(mapped.path, None);
        assert_eq!(mapped.entry_id.as_deref(), Some("e1"));

        // A body without `path` at all is accepted too (it is still "required-ish":
        // the service answers 400 when neither path nor entry_id is given).
        let no_path: DeleteRequest =
            serde_json::from_value(json!({"tenant_id": "t", "workspace_id": "w"})).unwrap();
        assert_eq!(no_path.into_delete_by_path().path, None);
    }

    #[test]
    fn stats_rebuild_and_status_bodies_parse() {
        let stats: StatsRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "actor_user_id": "alice"
        }))
        .unwrap();
        assert_eq!(stats.workspace_id, "w");
        assert_eq!(stats.actor_user_id.as_deref(), Some("alice"));

        let rebuild: RebuildRequest =
            serde_json::from_value(json!({"tenant_id": "t", "workspace_id": "w"})).unwrap();
        assert_eq!(rebuild.tenant_id, "t");

        assert_eq!(StatusRequest::default().tenant_id, None);
        let status: StatusRequest = serde_json::from_value(json!({})).unwrap();
        assert_eq!(status.workspace_id, None);
        assert!(serde_json::from_value::<RebuildRequest>(json!({"tenant_id": "t"})).is_err());
    }
}
