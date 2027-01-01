//! `byrag-mcp`: the MCP adapter on stdio.
//!
//! Reads newline-delimited JSON-RPC 2.0 from stdin and writes one JSON response
//! per line to stdout. With `--http` it serves the same handler on
//! `BYRAG_MCP_BIND` instead. Configuration comes from the environment only
//! (see `byrag_mcp::config`).

use std::sync::Arc;

use byrag_mcp::{config::Config, server::Server};

#[tokio::main]
async fn main() {
    byrag_mcp::init_tracing();
    let config = Config::from_env();
    tracing::info!(
        memory_url = %config.memory_url,
        rag_url = %config.rag_url,
        context_url = config.context_url.is_some(),
        memory_key = config.memory_key.is_some(),
        rag_jwt = config.rag_jwt.is_some(),
        "starting byrag-mcp"
    );

    let result = if std::env::args().skip(1).any(|arg| arg == "--http") {
        byrag_mcp::run_http(Config::from_env_http()).await
    } else {
        byrag_mcp::stdio::run(Arc::new(Server::new(config))).await
    };
    if let Err(error) = result {
        tracing::error!(error = %error, "byrag-mcp stopped");
        std::process::exit(1);
    }
}
