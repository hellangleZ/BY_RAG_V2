//! Incremental corpus ingestion (JSON + multipart on `/api/build`) and shared ingestion for jobs/url fetch.
//! Owned exclusively by Worker B2. Public signatures below are frozen by the scaffold.
#![allow(missing_docs)]

use std::sync::Arc;
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use crate::error::ApiResult;
use crate::state::AppState;

/// One uploaded source file (original filename + raw bytes).
#[derive(Debug, Clone)]
pub struct IngestFile {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Shared incremental ingestion entry used by HTTP handlers, URL ingest and async jobs.
pub async fn ingest_files(
    _state: &Arc<AppState>,
    _tenant_id: &str,
    _files: Vec<IngestFile>,
    _chunk_sizes: Vec<usize>,
    _use_bm25: bool,
    _generate_questions: bool,
) -> ApiResult<Value> {
    unimplemented!("worker B2")
}

/// `POST /api/build` and `POST /api/build/upload` (multipart `files` per Python, or JSON `{documents, chunk_sizes, ...}` per Rust).
pub async fn build_endpoint(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    crate::error::ApiError::not_implemented("pending worker B2").into_response()
}
