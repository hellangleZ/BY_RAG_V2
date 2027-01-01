//! Async job queue (`local` tokio/thread pool or `redis` backend) and `byrag-worker` loop. Owned exclusively by Worker B2.
#![allow(missing_docs)]

use std::sync::Arc;
use axum::response::{IntoResponse, Response};
use serde_json::Value;

use crate::state::AppState;

#[derive(Clone, Debug)]
pub struct JobQueue;

impl JobQueue {
    pub fn from_env() -> Self { Self }
    pub fn active_backend(&self) -> &'static str { "local" }
}

/// `POST /api/jobs/build` (202 JSON).
pub async fn submit_build_endpoint(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    crate::error::ApiError::not_implemented("pending worker B2").into_response()
}
/// `POST /api/jobs/graph-build` (202 JSON).
pub async fn submit_graph_build_endpoint(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    crate::error::ApiError::not_implemented("pending worker B2").into_response()
}
/// `GET /api/jobs` (200 JSON `{jobs: [...]}`).
pub async fn list_jobs_endpoint(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    crate::error::ApiError::not_implemented("pending worker B2").into_response()
}
/// `GET /api/jobs/{job_id}` (200 JSON or 404).
pub async fn get_job_endpoint(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    crate::error::ApiError::not_implemented("pending worker B2").into_response()
}
/// `GET /api/cluster/status` helpers: active workers list.
pub async fn active_workers(_state: &AppState) -> Vec<Value> { Vec::new() }

/// Entry point for `byrag-worker` binary.
pub async fn run_worker_from_env() -> anyhow::Result<()> {
    anyhow::bail!("pending worker B2")
}
