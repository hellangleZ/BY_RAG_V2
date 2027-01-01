//! MCP adapter for the BY_RAG services.
//!
//! One tool table ([`schema::TOOLS`]) and one request handler
//! ([`server::Server`]) behind two transports:
//!
//! * [`stdio`] — newline-delimited JSON-RPC 2.0 on stdin/stdout;
//! * [`http`] — `POST /mcp`, answered with a single JSON document.
//!
//! The memory tools speak the AMF-compatible `/v1/memory/*` contract of
//! `byrag-mem` and never call an LLM. `context_pack` combines `byrag-mem`
//! `/v1/memory/retrieve` with BY_RAG `/api/retrieve` concurrently — also with
//! no LLM. `rag_query` is the one tool whose answer is written by an LLM.
//!
//! Configuration comes from the environment only ([`config::Config::from_env`]);
//! secrets are masked in `Debug` output and redacted from every tool result.
//!
//! ```no_run
//! use std::sync::Arc;

//! use byrag_mcp::{config::Config, server::Server};
//!
//! # async fn example() -> std::io::Result<()> {
//! let server = Arc::new(Server::new(Config::from_env()));
//! byrag_mcp::stdio::run(server).await
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod caller;
pub mod config;
pub mod context;
pub mod context_pack;
pub mod http;
pub mod jsonrpc;
pub mod redact;
pub mod response;
pub mod schema;
pub mod server;
pub mod stdio;
pub mod text;
pub mod tools;
pub mod upstream;
pub mod validate;

pub use config::Config;
pub use schema::{ToolSpec, TOOLS};
pub use server::{Server, SharedServer, PROTOCOL_VERSION, SERVER_NAME, SERVER_VERSION};

use std::sync::Arc;

use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

/// Install the log subscriber. Logs go to stderr so stdout stays JSON-RPC only.
pub fn init_tracing() {
    use tracing_subscriber::fmt;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .try_init();
}

/// Serve the HTTP transport on `config.bind` until Ctrl-C.
pub async fn run_http(config: Config) -> std::io::Result<()> {
    let bind = config.bind.clone();
    let listener = TcpListener::bind(&bind).await?;
    let local = listener.local_addr()?;
    if !local.ip().is_loopback() {
        tracing::warn!(
            bind = %local,
            "the MCP port has no authentication of its own and is not on loopback"
        );
    }
    tracing::info!(bind = %local, tools = TOOLS.len(), "byrag-mcp listening (http)");

    let server: SharedServer = Arc::new(Server::new(config));
    let app = http::router(server);
    let shutdown = async {
        if let Err(error) = tokio::signal::ctrl_c().await {
            tracing::warn!(error = %error, "failed to install shutdown handler");
        }
        tracing::info!("shutdown signal received");
    };
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await
}
