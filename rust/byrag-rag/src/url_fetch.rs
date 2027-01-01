//! SSRF-protected URL fetching and `/api/build-url` endpoint. Owned exclusively by Worker B2.
#![allow(missing_docs)]

use std::sync::Arc;
use axum::response::{IntoResponse, Response};
use crate::state::AppState;

/// Validate URL scheme and block private/loopback/link-local/reserved addresses (DNS-resolved).
pub fn validate_public_url(_url: &str) -> Result<String, String> {
    unimplemented!("worker B2")
}

/// Fetch and extract `(title, text)` from a public URL.
pub async fn fetch_url_content(_url: &str) -> Result<(String, String), String> {
    unimplemented!("worker B2")
}

/// `POST /api/build-url` handler.
pub async fn build_url_endpoint(_state: axum::extract::State<Arc<AppState>>, _req: axum::extract::Request) -> Response {
    crate::error::ApiError::not_implemented("pending worker B2").into_response()
}
