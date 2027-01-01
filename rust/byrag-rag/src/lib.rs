//! BY_RAG_V2 document/graph Q&A service (Rust).
//!
//! This crate is the Rust rewrite of the RAG half of BY_RAG_V2: hybrid
//! retrieval (Qdrant question/document vector channels + SQLite FTS5/BM25),
//! Reciprocal Rank Fusion, optional cross-encoder reranking, decision-model
//! routing and groundedness, Neo4j knowledge-graph context, and answer
//! generation through an OpenAI Responses or Chat Completions endpoint.
//!
//! | Module | Purpose |
//! |---|---|
//! | [`config`] | every setting, read from the environment; secrets never print |
//! | [`state`] | shared clients, per-tenant corpus registry, auth store |
//! | [`http`] | the Axum router and handlers |
//! | [`pipeline`] / [`stream`] | `/api/query` and `/api/query/stream` |
//! | [`retrieval`] / [`fusion`] | the three channels and RRF |
//! | [`build`] / [`chunking`] / [`corpus`] | ingestion and the per-tenant store |
//! | [`graph`] | Neo4j client, queries, context and extraction |
//! | [`clients`] | LLM, embedding, rerank, decision and Qdrant clients |
//!
//! Nothing in the crate hardcodes a key, an endpoint or a credential. An
//! unconfigured optional service is skipped (fail-open), and the memory
//! service key is never accepted as a user JWT.
//!
//! ```no_run
//! use std::sync::Arc;
//! use byrag_rag::{http, AppState, Config};
//!
//! let state = AppState::new(Config::from_env())?;
//! let app = http::router(Arc::clone(&state));
//! # let _ = app;
//! # Ok::<(), byrag_rag::ApiError>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod auth;
pub mod auth_users;
pub mod build;
pub mod cache;
pub mod cache_tiered;
pub mod chunking;
pub mod clients;
pub mod config;
pub mod consistency;
pub mod corpus_extra;
pub mod corpus;
pub mod corpus_maintenance;
pub mod corpus_store;
pub mod decision_client;
pub mod error;
pub mod fusion;
pub mod graph;
pub mod grounding;
pub mod http;
pub mod http_binding;
pub mod http_compat;
pub mod http_graph_extra;
pub mod http_projection;
pub mod ingest_files;
pub mod ingest_pipeline;
pub mod jobs;
pub mod loader;
pub mod metrics;
pub mod pipeline;
pub mod query_models;
pub mod ontology;
pub mod rate_limit;
pub mod retrieval;
pub mod static_web;
pub mod state;
pub mod stream;
pub mod tenant_corpus;
pub mod tenant_oidc;
pub mod tenant_projection;
pub mod url_fetch;
pub mod tokenizer;
pub mod util;

pub use config::Config;
pub use error::{ApiError, ApiResult};
pub use state::AppState;
