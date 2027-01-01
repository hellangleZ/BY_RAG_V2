//! Async clients for the A102 model services used by the BY_RAG Rust rewrite.
//!
//! Every client is cheap to clone (an `Arc` plus one pooled `reqwest::Client`),
//! is configured exclusively from environment variables through
//! [`Config::from_env`], and never panics on network or payload failures.
//!
//! | Module | Service | Entry point |
//! |---|---|---|
//! | [`llm`] | OpenAI Responses / Chat Completions | [`LlmClient::complete`] |
//! | [`embedding`] | OpenAI-compatible `/embeddings` | [`EmbeddingClient::embed`] |
//! | [`rerank`] | Cross-encoder `/rerank` | [`RerankClient::rerank`] |
//! | [`decision`] | Nemotron decision router | [`DecisionClient::decide`] |
//! | [`qdrant`] | Qdrant vector database (direct or edge-proxied) | [`QdrantClient`] |
//! | [`neo4j`] | Neo4j HTTP transactional endpoint | [`Neo4jClient::tx_commit`] |

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod config;
pub mod decision;
pub mod embedding;
pub mod error;
pub mod llm;
pub mod neo4j;
pub mod qdrant;
pub mod rerank;

pub(crate) mod http;

pub use config::{
    Config, DecisionConfig, EmbeddingConfig, LlmConfig, LlmProvider, Neo4jConfig, QdrantConfig,
    RerankConfig, Secret,
};
pub use decision::{
    DecisionAnswer, DecisionClient, DecisionResult, DuplicateDecision, EntitySummary, Groundedness,
    RouteChoice, RouteDecision,
};
pub use embedding::EmbeddingClient;
pub use error::ModelError;
pub use llm::{is_reasoning_model, LlmClient, LlmMessage, LlmRole};
pub use neo4j::{
    CypherError, CypherResult, CypherResultSet, CypherStatement, GraphEntity, GraphRelation,
    Neo4jClient,
};
pub use qdrant::{
    filter_from, CollectionInfo, PointId, QdrantClient, QdrantHit, QdrantPoint, ScrollPage,
};
pub use rerank::{RerankClient, RerankHit};
