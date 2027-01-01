//! Shared types for the BY_RAG memory service family.
//!
//! This crate is the contract layer: every other crate (memory service, vector
//! backend, gateway client, future workers) depends on these types instead of
//! re-declaring them.
//!
//! * [`tier`] — `Tier` / `Scope` / `MemoryKind` wire enums
//! * [`contract`] — request bodies
//! * [`response`] — success envelope and response payloads
//! * [`error`] — [`ApiError`] and the `{"status":"error","message","code"}` envelope
//! * [`entries`] — AMF-compatible `<!-- am:entry {json} -->` Markdown format
//! * [`paths`] — safe path validation for the tenant/workspace layout
//! * [`vector`] — [`VectorRecall`] hook, [`NoopVector`], and RRF fusion
//!
//! ```
//! use byrag_types::{Tier, MemoryKind, format_entry, iter_entries};
//! use serde_json::Map;
//!
//! let mut meta = Map::new();
//! meta.insert("id".into(), "abc".into());
//! let text = format_entry(&meta, "用户偏好使用中文回答");
//! assert!(text.starts_with("<!-- am:entry {"));
//! let entries = iter_entries(&text);
//! assert_eq!(entries[0].start_line, 1);
//! assert_eq!(entries[0].content, "用户偏好使用中文回答");
//! assert_eq!(Tier::Semantic.memory_kind(), MemoryKind::SemanticFact);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contract;
pub mod entries;
pub mod error;
pub mod paths;
pub mod response;
pub mod tier;
pub mod vector;

pub use contract::{
    fold_write_metadata, is_valid_retrieve_name, write_owner_fallback, DeleteByPathRequest,
    DeleteRequest, GetRequest, Metadata, ReadRequest, RebuildRequest, RetrieveKind, RetrieveQuery,
    RetrieveRequest, SearchRequest, StatsRequest, StatusRequest, WriteRequest,
    DEFAULT_RETRIEVE_TIMEOUT_MS, MAX_RETRIEVE_NAME_LEN, MAX_RETRIEVE_QUERIES,
    MAX_RETRIEVE_TIMEOUT_MS, WRITE_SCOPES,
};
pub use entries::{
    coerce_state_object, count_lines, epoch_seconds_from_iso, first_json_code_block, format_entry,
    is_expired, iso_from_epoch_seconds, iter_entries, normalize_metadata, now_epoch_seconds,
    now_iso, parse_entry_header, utc_date, ParsedEntry, ENTRY_PREFIX, ENTRY_SUFFIX,
};
pub use error::{ApiError, ApiResult};
pub use response::{
    DeleteResponse, GetResponse, IndexStats, ReadData, RebuildResponse, RetrieveError,
    RetrieveResponse, RetrieveResult, SearchHit, SearchResponse, StatsResponse, StatusResponse,
    SuccessEnvelope, WriteResponse,
};
pub use tier::{MemoryKind, ParseEnumError, Scope, Tier};
pub use vector::{
    normalize_query_text, rrf_fuse, NoopVector, QueryVectorCacheStats, QueryVectors, Ranked,
    RecallFilters, RecallQuery, VectorDoc, VectorHit, VectorRecall, RRF_K,
};
