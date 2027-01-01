//! `byrag-mcp-http`: the MCP adapter on `POST /mcp`.
//!
//! The same handler as the stdio binary, served over HTTP on `BYRAG_MCP_BIND`
//! (default `127.0.0.1:8099`). The port has no authentication of its own.

use byrag_mcp::config::Config;

#[tokio::main]
async fn main() {
    byrag_mcp::init_tracing();
    let config = Config::from_env_http();
    tracing::info!(
        memory_url = %config.memory_url,
        rag_url = %config.rag_url,
        context_url = config.context_url.is_some(),
        memory_key = config.memory_key.is_some(),
        rag_jwt = config.rag_jwt.is_some(),
        "starting byrag-mcp-http"
    );
    if let Err(error) = byrag_mcp::run_http(config).await {
        tracing::error!(error = %error, "byrag-mcp-http stopped");
        std::process::exit(1);
    }
}
