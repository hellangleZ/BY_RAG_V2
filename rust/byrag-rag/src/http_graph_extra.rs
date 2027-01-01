//! All `/graph/*` handlers (owned exclusively by Worker A).
//! Mounted by `http::router` inside the authenticated (`require_auth`) router; callers already have a `Caller` extension.
#![allow(missing_docs)]
use axum::Router;
use std::sync::Arc;
use crate::state::AppState;

/// Routes for all 23 Python `/graph/*` endpoints (plus existing paths), WITHOUT the auth layer.
pub fn graph_routes(_state: &Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
}
