//! Public data types exchanged with the core memory store.

use serde::{Deserialize, Serialize};

use crate::ids::{content_hash, truncate_chars};

/// Maximum number of characters of entry text stored in the Qdrant payload.
pub const MAX_PAYLOAD_TEXT_CHARS: usize = 2000;
/// Maximum number of documents sent to the reranker in one request.
///
/// Every rerank call costs a cross-encoder round trip whose latency grows with
/// the document count; 20 candidates are enough to re-order a `top_k` result.
pub const MAX_RERANK_DOCS: usize = 20;
/// Maximum number of characters per document sent to the reranker.
pub const MAX_RERANK_DOC_CHARS: usize = 3000;
/// Smallest accepted `top_k`.
pub const MIN_TOP_K: usize = 1;
/// Largest accepted `top_k`.
pub const MAX_TOP_K: usize = 100;
/// Over-fetch multiplier applied when path prefixes are filtered locally.
pub const PREFIX_OVERFETCH_FACTOR: usize = 4;
/// Extra candidates requested on top of the over-fetch multiplier.
pub const PREFIX_OVERFETCH_PAD: usize = 16;
/// Shared memory tier visible to every actor of a workspace.
pub const SHARED_TIERS: [&str; 1] = ["semantic"];
/// Generic tier visible only to its owner (and to workspace admins/owners).
pub const PRIVATE_TIER: &str = "private";
/// Every tier visible only to its owner (and to workspace admins/owners).
///
/// Besides the generic [`PRIVATE_TIER`] these are the memory-contract tiers
/// `stm` and `preferences`. Legacy `wm` is removed.
pub const PRIVATE_TIERS: [&str; 3] = ["private", "stm", "preferences"];
/// Allowlist of every tier `byrag-vector` may recall from Qdrant. Legacy
/// pre-existing `wm` / `graph` points in an old collection are never returned.
pub const ALLOWED_RECALL_TIERS: [&str; 4] = ["semantic", "private", "stm", "preferences"];
/// Roles that may see every entry of their workspace.
pub const PRIVILEGED_ROLES: [&str; 2] = ["admin", "owner"];

/// One memory entry to index.
///
/// `text` may hold the full entry text: [`MemoryPoint::normalized`] clips it to
/// [`MAX_PAYLOAD_TEXT_CHARS`] for the payload while `content_hash` always
/// covers the full text. Use [`MemoryPoint::new`] to get both right without
/// thinking about it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPoint {
    /// Stable entry identifier; the Qdrant point id is derived from it.
    pub entry_id: String,
    /// AMF tenant id. Required.
    pub amf_tenant_id: String,
    /// AMF workspace id. Required.
    pub amf_workspace_id: String,
    /// Owning user; empty for shared semantic entries.
    #[serde(default)]
    pub owner_user_id: String,
    /// Visibility tier (`preferences`, `semantic`, `stm`).
    #[serde(default)]
    pub tier: String,
    /// Entry scope.
    #[serde(default)]
    pub scope: String,
    /// Source path of the entry.
    #[serde(default)]
    pub path: String,
    /// Source line of the entry.
    #[serde(default)]
    pub line: i64,
    /// Kind of memory the entry holds.
    #[serde(default)]
    pub memory_kind: String,
    /// Creation timestamp (opaque string, as produced by the store).
    #[serde(default)]
    pub created_at: String,
    /// Entry text.
    #[serde(default)]
    pub text: String,
    /// Lower-case hex SHA-256 of the full entry text.
    #[serde(default)]
    pub content_hash: String,
}

impl MemoryPoint {
    /// Build a point for `entry_id` in a tenant/workspace, hashing `text`.
    pub fn new(
        entry_id: impl Into<String>,
        amf_tenant_id: impl Into<String>,
        amf_workspace_id: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        let text = text.into();
        Self {
            entry_id: entry_id.into(),
            amf_tenant_id: amf_tenant_id.into(),
            amf_workspace_id: amf_workspace_id.into(),
            owner_user_id: String::new(),
            tier: String::new(),
            scope: String::new(),
            path: String::new(),
            line: 0,
            memory_kind: String::new(),
            created_at: String::new(),
            content_hash: content_hash(&text),
            text,
        }
    }

    /// Set the owning user.
    pub fn with_owner(mut self, owner_user_id: impl Into<String>) -> Self {
        self.owner_user_id = owner_user_id.into();
        self
    }

    /// Set the visibility tier and scope.
    pub fn with_tier(mut self, tier: impl Into<String>, scope: impl Into<String>) -> Self {
        self.tier = tier.into();
        self.scope = scope.into();
        self
    }

    /// Set the source path and line.
    pub fn with_location(mut self, path: impl Into<String>, line: i64) -> Self {
        self.path = path.into();
        self.line = line;
        self
    }

    /// Set the memory kind.
    pub fn with_kind(mut self, memory_kind: impl Into<String>) -> Self {
        self.memory_kind = memory_kind.into();
        self
    }

    /// Set the creation timestamp.
    pub fn with_created_at(mut self, created_at: impl Into<String>) -> Self {
        self.created_at = created_at.into();
        self
    }

    /// Return the point as it is stored: text clipped to
    /// [`MAX_PAYLOAD_TEXT_CHARS`], `content_hash` computed when missing.
    pub fn normalized(&self) -> Self {
        let text = truncate_chars(&self.text, MAX_PAYLOAD_TEXT_CHARS).to_string();
        let content_hash = if self.content_hash.is_empty() {
            content_hash(&self.text)
        } else {
            self.content_hash.clone()
        };
        Self {
            text,
            content_hash,
            ..self.clone()
        }
    }
}

/// A vector recall request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VectorQuery {
    /// Natural-language query to embed.
    pub query_text: String,
    /// AMF tenant id. Required.
    pub tenant_id: String,
    /// AMF workspace id. Required.
    pub workspace_id: String,
    /// Number of hits to return; clamped to `1..=100`.
    pub top_k: usize,
    /// Keep only these tiers.
    pub tiers: Option<Vec<String>>,
    /// Keep only these scopes.
    pub scopes: Option<Vec<String>>,
    /// Keep only these memory kinds.
    pub memory_kinds: Option<Vec<String>>,
    /// Keep only entries whose path starts with one of these prefixes.
    pub path_prefixes: Option<Vec<String>>,
    /// User performing the query; required to see their own private entries.
    pub actor_user_id: Option<String>,
    /// Role of the actor; `admin` and `owner` see every entry of the workspace.
    pub actor_role: Option<String>,
}

impl VectorQuery {
    /// Build a query for a tenant/workspace with the default `top_k` of 10.
    pub fn new(
        query_text: impl Into<String>,
        tenant_id: impl Into<String>,
        workspace_id: impl Into<String>,
    ) -> Self {
        Self {
            query_text: query_text.into(),
            tenant_id: tenant_id.into(),
            workspace_id: workspace_id.into(),
            top_k: 10,
            ..Self::default()
        }
    }

    /// Set `top_k` (clamped when the query runs).
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Set the actor performing the query.
    pub fn with_actor(mut self, user_id: Option<String>, role: Option<String>) -> Self {
        self.actor_user_id = user_id;
        self.actor_role = role;
        self
    }

    /// Keep only entries whose path starts with one of `prefixes`.
    pub fn with_path_prefixes(mut self, prefixes: Vec<String>) -> Self {
        self.path_prefixes = Some(prefixes);
        self
    }

    /// `top_k` clamped to [`MIN_TOP_K`]..=[`MAX_TOP_K`].
    pub fn clamped_top_k(&self) -> usize {
        self.top_k.clamp(MIN_TOP_K, MAX_TOP_K)
    }

    /// Whether the actor may see every entry of the workspace.
    pub fn actor_is_privileged(&self) -> bool {
        self.actor_role
            .as_deref()
            .map(str::trim)
            .is_some_and(|role| {
                PRIVILEGED_ROLES
                    .iter()
                    .any(|r| role.eq_ignore_ascii_case(r))
            })
    }
}

/// One hit returned by Qdrant.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VectorHit {
    /// Entry identifier.
    pub entry_id: String,
    /// Source path of the entry.
    pub path: String,
    /// Source line of the entry.
    pub line: i64,
    /// Similarity score reported by Qdrant.
    pub score: f32,
    /// Visibility tier.
    pub tier: String,
    /// Entry scope.
    pub scope: String,
    /// Kind of memory.
    pub memory_kind: String,
    /// Owning user; empty for shared entries.
    pub owner_user_id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Entry text (clipped to [`MAX_PAYLOAD_TEXT_CHARS`]).
    pub text: String,
    /// Lower-case hex SHA-256 of the full entry text.
    pub content_hash: String,
}

/// One hit produced by the lexical (BM25 / keyword) recall path.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LexicalHit {
    /// Entry identifier; empty when the lexical index does not carry one.
    pub entry_id: String,
    /// Source path of the entry.
    pub path: String,
    /// Source line of the entry.
    pub line: i64,
    /// Lexical score.
    pub score: f32,
    /// Visibility tier.
    pub tier: String,
    /// Entry scope.
    pub scope: String,
    /// Kind of memory.
    pub memory_kind: String,
    /// Owning user; empty for shared entries.
    pub owner_user_id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Entry text.
    pub text: String,
    /// Lower-case hex SHA-256 of the full entry text.
    pub content_hash: String,
}

/// One entry of the fused ranking produced by
/// [`rrf_fuse`](crate::rrf_fuse).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct FusedHit {
    /// Entry identifier; empty when neither source carried one.
    pub entry_id: String,
    /// Source path of the entry.
    pub path: String,
    /// Source line of the entry.
    pub line: i64,
    /// Reciprocal-rank fusion score; higher is better.
    pub score: f64,
    /// Visibility tier.
    pub tier: String,
    /// Entry scope.
    pub scope: String,
    /// Kind of memory.
    pub memory_kind: String,
    /// Owning user; empty for shared entries.
    pub owner_user_id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Entry text.
    pub text: String,
    /// Lower-case hex SHA-256 of the full entry text.
    pub content_hash: String,
    /// Recall sources that found this entry (`"vector"` and/or `"lexical"`).
    pub sources: Vec<&'static str>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_hashes_full_text_and_normalized_clips_it() {
        let long = "记".repeat(MAX_PAYLOAD_TEXT_CHARS + 50);
        let point = MemoryPoint::new("e1", "t1", "w1", long.clone())
            .with_owner("u1")
            .with_tier("private", "user")
            .with_location("memory/a.md", 12)
            .with_kind("note")
            .with_created_at("2026-01-01T00:00:00Z");

        assert_eq!(point.content_hash, content_hash(&long));
        let normalized = point.normalized();
        assert_eq!(normalized.text.chars().count(), MAX_PAYLOAD_TEXT_CHARS);
        assert_eq!(normalized.content_hash, point.content_hash);
        assert_eq!(normalized.owner_user_id, "u1");
        assert_eq!(normalized.tier, "private");
        assert_eq!(normalized.scope, "user");
        assert_eq!(normalized.path, "memory/a.md");
        assert_eq!(normalized.line, 12);
        assert_eq!(normalized.memory_kind, "note");
        assert_eq!(normalized.created_at, "2026-01-01T00:00:00Z");
    }

    #[test]
    fn normalized_fills_missing_hash_from_full_text() {
        let long = "a".repeat(MAX_PAYLOAD_TEXT_CHARS + 10);
        let point = MemoryPoint {
            text: long.clone(),
            content_hash: String::new(),
            ..MemoryPoint::new("e1", "t1", "w1", "")
        };
        let normalized = point.normalized();
        assert_eq!(normalized.content_hash, content_hash(&long));
        assert_eq!(normalized.text.len(), MAX_PAYLOAD_TEXT_CHARS);
    }

    #[test]
    fn top_k_is_clamped() {
        assert_eq!(VectorQuery::new("q", "t", "w").clamped_top_k(), 10);
        assert_eq!(
            VectorQuery::new("q", "t", "w")
                .with_top_k(0)
                .clamped_top_k(),
            MIN_TOP_K
        );
        assert_eq!(
            VectorQuery::new("q", "t", "w")
                .with_top_k(5_000)
                .clamped_top_k(),
            MAX_TOP_K
        );
    }

    #[test]
    fn privileged_roles_are_case_insensitive() {
        let query = |role: Option<&str>| {
            VectorQuery::new("q", "t", "w").with_actor(Some("u1".into()), role.map(String::from))
        };
        assert!(query(Some("admin")).actor_is_privileged());
        assert!(query(Some(" Owner ")).actor_is_privileged());
        assert!(!query(Some("member")).actor_is_privileged());
        assert!(!query(None).actor_is_privileged());
    }
}
