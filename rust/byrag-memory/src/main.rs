//! `byrag-mem`: the memory service binary.
//!
//! Configuration comes from the environment only (see [`byrag_memory::MemoryConfig::from_env`]):
//!
//! | Variable | Meaning |
//! |---|---|
//! | `BYRAG_MEMORY_SERVICE_API_KEY` | service key (falls back to `MEMORY_SERVICE_API_KEY`, `AGENT_MEMORY_SERVICE_API_KEY`) |
//! | `BYRAG_MEMORY_ALLOWED_TENANTS` | comma separated tenant ids, or `*` |
//! | `TENANT_DATA_ROOT` | storage root (default `./tenant_data`) |
//! | `BYRAG_MEMORY_BIND` | bind address (default `127.0.0.1:8080`) |
//! | `BYRAG_MEMORY_INDEX_POOL_SIZE` | SQLite reader connections per workspace |
//! | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` | vector backend (optional) |
//! | `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` | embeddings (optional) |
//! | `RERANK_BASE_URL`, `RERANK_API_KEY`, `RERANK_MODEL` | reranker (optional) |
//! | `VECTOR_DIM` | embedding dimension (default 1024) |
//! | `QDRANT_TIMEOUT` | Qdrant search request timeout in seconds (default 0.8) |
//! | `QDRANT_WRITE_TIMEOUT` | Qdrant collection/upsert/delete timeout in seconds (default 10) |
//! | `EMBEDDING_QUERY_TIMEOUT` | timeout of embedding a search query in seconds (default 0.8) |
//! | `EMBEDDING_WRITE_TIMEOUT` | timeout of embedding entries on write in seconds (default 15) |
//! | `EMBEDDING_TIMEOUT` | legacy: sets both embedding timeouts when the specific ones are unset |
//! | `EMBEDDING_MAX_WORKERS` | max concurrent upstream `/embeddings` requests (also accepts `EMBEDDING_MAX_CONCURRENCY`, default 4) |
//! | `EMBEDDING_COALESCE_WINDOW_MS` | window (ms) merging concurrent query misses into one batched request (default 8; 0 disables, faster for high concurrency) |
//! | `EMBEDDING_COALESCE_MAX_BATCH` | max texts merged into one coalesced batch (default 16) |
//! | `EMBEDDING_PRIMING_TIMEOUT_MS` | priming budget for batch retrieve (default 60% of request timeout_ms, clamped 500-1200ms) |
//! | `QUERY_VECTOR_CACHE_CAPACITY` | cached query vectors (default 256; `0` disables) |
//! | `QUERY_VECTOR_CACHE_TTL_S` | seconds a cached query vector stays valid (default 60; `0` disables) |
//! | `VECTOR_RERANK_POLICY` | `all`, `semantic_or_large` (default) or `off` |
//!
//! With no key configured every `/v1/memory/*` endpoint answers `503`.

use std::sync::Arc;

use byrag_memory::{http, MemoryConfig, MemoryService};
use tokio::net::TcpListener;

#[tokio::main]
async fn main() {
    init_tracing();

    let config = MemoryConfig::from_env_with_vector().await;
    let bind = MemoryConfig::bind_addr();
    if config.api_key.is_none() {
        tracing::warn!("no service key configured; memory endpoints will answer 503");
    }
    if !config.allowed_tenants.is_configured() {
        tracing::warn!(
            "BYRAG_MEMORY_ALLOWED_TENANTS is unset; every tenant will be rejected with 403"
        );
    }
    tracing::info!(
        data_root = %config.data_root.display(),
        vector_backend = config.vector.name(),
        vector_enabled = config.vector.is_enabled(),
        "starting byrag-mem"
    );

    let service = Arc::new(MemoryService::new(config));
    let app = http::router(service);

    let listener = match TcpListener::bind(&bind).await {
        Ok(listener) => listener,
        Err(error) => {
            tracing::error!(error = %error, bind = %bind, "failed to bind");
            std::process::exit(1);
        }
    };
    tracing::info!(bind = %bind, "listening");

    let shutdown = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            tracing::warn!(error = %error, "failed to install shutdown handler");
        }
        tracing::info!("shutdown signal received");
    };

    if let Err(error) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
    {
        tracing::error!(error = %error, "server error");
        std::process::exit(1);
    }
}

fn init_tracing() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt().with_env_filter(filter).with_target(false).try_init();
}
