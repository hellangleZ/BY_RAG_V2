//! `byrag-rag-server`: serves the document/graph Q&A API.
//!
//! Configuration comes from the environment only (see `byrag_rag::config`).
//! On start-up the vector-store collections are created when they are missing,
//! unless `QDRANT_ENSURE_COLLECTIONS=0`; a failure there is logged and does
//! not stop the server.

use std::sync::Arc;

use byrag_rag::{http, AppState, Config};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

/// Read `RUST_LOG`; default to `info` for this crate.
fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("byrag_rag=info,info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

/// Best-effort creation of the vector-store collections.
async fn bootstrap_collections(state: &AppState) {
    let enabled = std::env::var("QDRANT_ENSURE_COLLECTIONS")
        .map(|value| value != "0")
        .unwrap_or(true);
    if !enabled || !state.qdrant.is_configured() {
        return;
    }
    if let Err(error) = state.qdrant.ensure_collections().await {
        tracing::warn!(error = %error, "could not verify the vector-store collections");
    }
}

/// Resolve when the process is asked to stop.
async fn shutdown_signal() {
    let interrupt = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(error) => {
                tracing::warn!(error = %error, "cannot listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = interrupt => {}
        _ = terminate => {}
    }
    tracing::info!("shutdown signal received");
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_tracing();
    let config = Config::from_env();
    let bind = config.bind.clone();
    let state = AppState::new(config)?;
    bootstrap_collections(&state).await;
    byrag_rag::http_compat::bootstrap_background(&state);

    let listener = TcpListener::bind(&bind).await?;
    tracing::info!(bind = %bind, "byrag-rag listening");
    let app = http::router(Arc::clone(&state)).into_make_service_with_connect_info::<std::net::SocketAddr>();
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}
