//! Qdrant + Jina vector recall for the AMF-compatible memory service.

mod batcher;
mod config;
mod embedding;
mod error;
mod filter;
mod fusion;
mod http;
mod ids;
mod index;
mod qdrant;
mod query_cache;
mod rerank;
mod types;

pub use config::{
    validate_collection, EmbeddingConfig, QdrantConfig, QueryVectorCacheConfig, RerankConfig,
    VectorConfig, COLLECTION_PREFIX, DEFAULT_COLLECTION, DEFAULT_EMBEDDING_COALESCE_MAX_BATCH,
    DEFAULT_EMBEDDING_COALESCE_WINDOW_MS, DEFAULT_EMBEDDING_MAX_CONCURRENCY,
    DEFAULT_EMBEDDING_MODEL, DEFAULT_EMBEDDING_QUERY_TIMEOUT_SECS,
    DEFAULT_EMBEDDING_WRITE_TIMEOUT_SECS, DEFAULT_QDRANT_TIMEOUT_SECS,
    DEFAULT_QDRANT_WRITE_TIMEOUT_SECS, DEFAULT_QUERY_VECTOR_CACHE_CAPACITY,
    DEFAULT_QUERY_VECTOR_CACHE_TTL_SECS, DEFAULT_RERANK_MODEL, DEFAULT_RERANK_TIMEOUT_SECS,
    DEFAULT_VECTOR_DIM, RESERVED_COLLECTIONS,
};
pub use error::VectorError;
pub use fusion::{rrf_fuse, rrf_fuse_default, RRF_DEFAULT_K};
pub use ids::{content_hash, point_id, truncate_chars, POINT_ID_NAMESPACE};
pub use index::MemoryVectorIndex;
pub use query_cache::{normalize_query_text, query_vector_cache_key, QueryVectorCacheStats};
pub use types::{
    FusedHit, LexicalHit, MemoryPoint, VectorHit, VectorQuery, ALLOWED_RECALL_TIERS,
    MAX_PAYLOAD_TEXT_CHARS, MAX_RERANK_DOCS, MAX_RERANK_DOC_CHARS, MAX_TOP_K, MIN_TOP_K,
    PRIVATE_TIER, PRIVATE_TIERS, PRIVILEGED_ROLES, SHARED_TIERS,
};
