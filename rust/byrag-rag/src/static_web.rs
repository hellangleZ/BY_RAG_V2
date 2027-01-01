//! Static web console serving. Owned by Worker B.
use axum::{response::{IntoResponse, Response}, http::StatusCode};

/// Serve the web console `index.html`.
pub async fn serve_index() -> Response {
    (StatusCode::OK, "BY_RAG_V2").into_response()
}
/// Serve a file under `/static/`.
pub async fn serve_static(_path: axum::extract::Path<String>) -> Response {
    (StatusCode::NOT_FOUND, "not found").into_response()
}
