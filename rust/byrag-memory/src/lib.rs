//! AMF-compatible memory service.
//!
//! Markdown files are the source of truth; a per-workspace SQLite FTS5 index makes
//! them searchable. [`MemoryService`] is the embeddable core, [`http::router`]
//! the Axum surface, and the `byrag-mem` binary wires both to the environment.
//!
//! ## Public surface for sibling crates
//!
//! | Item | Purpose |
//! |---|---|
//! | [`MemoryConfig`] / [`TenantAllowList`] | configuration (`from_env` or explicit) |
//! | [`MemoryService`] | `write` / `search` / `read` / `get` / `delete_by_path` |
//! | [`http::router`] | Axum router over a service |
//! | [`byrag_types::VectorRecall`] | optional vector backend (RRF-fused with FTS5) |
//! | [`byrag_types`] | request/response types, entry format, path rules, errors |
//!
//! ## Isolation model
//!
//! * one storage root and one SQLite index per `(tenant_id, workspace_id)`;
//! * `stm` and `preferences` are owner-scoped: only `actor_user_id == owner`
//!   (or an `admin` / `owner` / `system` / `service` role) may read them;
//! * `semantic` is shared inside the workspace;
//! * legacy `wm` and `graph` memory tiers are removed and rejected with `422`;
//! * visibility is applied inside SQL, before `top_k` truncation;
//! * search is pure retrieval: no LLM, embedding or groundedness call is made.
//!
//! ## Chinese recall
//!
//! Documents and queries are pre-tokenized into word tokens plus CJK unigrams and
//! bigrams ([`tokenizer`]); the token string is what FTS5 indexes with
//! `unicode61`. See [`search`] for the ordering and fusion rules.
//!
//! ```no_run
//! use std::sync::Arc;
//! use byrag_memory::{http, MemoryConfig, MemoryService};
//!
//! let service = Arc::new(MemoryService::new(MemoryConfig::from_env()));
//! let app = http::router(service);
//! # let _ = app;
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod actor;
pub mod auth;
pub mod config;
pub mod files;
pub mod http;
pub mod index;
pub mod lifecycle;
pub mod metrics;
pub mod path_id;
pub mod persist;
pub mod read;
pub mod retrieve;
pub mod search;
pub mod service;
pub mod storage;
pub mod tokenizer;
pub mod workspace;
pub mod write;

pub use actor::{normalize_pref_key, Actor, DEFAULT_ROLE, PRIVILEGED_ROLES};
pub use auth::{authorize, authorize_key, authorize_tenant, AuthDecision, SERVICE_KEY_HEADER};
pub use config::{MemoryConfig, TenantAllowList};
pub use index::{IndexError, IndexRow, SearchFilters, Viewer, WorkspaceIndex};
pub use metrics::Metrics;
pub use path_id::{encode_dir_component, MAX_ENCODED_COMPONENT_BYTES};
pub use retrieve::retrieve;
pub use service::{Capabilities, MemoryService, DECISION_MODEL};
pub use workspace::{WorkspaceRegistry, WorkspaceState};
pub use write::{plan_write, WriteMode, WritePlan};

/// Re-exported so downstream crates can depend on one version of the contract.
pub use byrag_types;
