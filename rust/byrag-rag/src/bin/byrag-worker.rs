//! Standalone Redis-backed ingestion/graph worker (`JOB_BACKEND=redis REDIS_URL=... byrag-worker`).

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    byrag_rag::jobs::run_worker_from_env().await
}
