//! The stdio transport: newline-delimited JSON-RPC on stdin/stdout.
//!
//! One message per line, one response per line, flushed immediately. Nothing
//! but JSON-RPC is ever written to stdout; logs go to stderr.

use std::io;
use std::sync::Arc;

use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::server::Server;

/// Serve MCP on stdin/stdout until stdin reaches end of file.
pub async fn run(server: Arc<Server>) -> io::Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut stdout = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        if let Some(response) = server.handle_line(&line).await {
            stdout.write_all(response.as_bytes()).await?;
            stdout.write_all(b"\n").await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}
