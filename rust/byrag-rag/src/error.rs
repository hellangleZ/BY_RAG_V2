//! HTTP-shaped error type.
//!
//! Every failure the API can produce is one [`ApiError`] variant with a status
//! code and a client-safe message. Internal failures keep their detailed cause
//! for the log only; the client receives a generic message plus a reference id.

use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use uuid::Uuid;

/// Result alias used across the crate.
pub type ApiResult<T> = Result<T, ApiError>;

/// A failure that can be rendered as an HTTP response.
#[derive(Debug, Clone, thiserror::Error)]
pub enum ApiError {
    /// 400 — the request is malformed or violates a business rule.
    #[error("{0}")]
    BadRequest(String),
    /// 401 — no valid credentials were presented.
    #[error("{0}")]
    Unauthorized(String),
    /// 403 — credentials are valid but not allowed to do this.
    #[error("{0}")]
    Forbidden(String),
    /// 404 — the addressed resource does not exist.
    #[error("{0}")]
    NotFound(String),
    /// 409 — the request conflicts with current state (e.g. corpus already bound).
    #[error("{0}")]
    Conflict(String),
    /// 422 — the payload failed validation (including unknown fields).
    #[error("{0}")]
    Unprocessable(String),
    /// 413 — the request body is larger than the route allows.
    #[error("{0}")]
    PayloadTooLarge(String),
    /// 415 — the request body is not in a format the route accepts.
    #[error("{0}")]
    UnsupportedMediaType(String),
    /// 429 — too many requests.
    #[error("{0}")]
    TooManyRequests(String),
    /// 501 — the route exists but the capability is not implemented.
    #[error("{0}")]
    NotImplemented(String),
    /// Upstream service failure (rendered as HTTP 500 with a reference id,
    /// matching original Python `_safe_error_response(500, ...)`; the cause is
    /// logged only and never sent to the client).
    #[error("{service} failed: {detail}")]
    BadGateway {
        /// Service label, e.g. `llm`.
        service: &'static str,
        /// Internal detail, never sent to the client.
        detail: String,
    },
    /// 503 — a required dependency is not configured or is unreachable.
    #[error("{0}")]
    ServiceUnavailable(String),
    /// 500 — an unexpected internal failure; the message is never sent to the client.
    #[error("{0}")]
    Internal(String),
}

impl ApiError {
    /// 400.
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::BadRequest(message.into())
    }

    /// 401.
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::Unauthorized(message.into())
    }

    /// 403.
    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::Forbidden(message.into())
    }

    /// 404.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::NotFound(message.into())
    }

    /// 409.
    pub fn conflict(message: impl Into<String>) -> Self {
        Self::Conflict(message.into())
    }

    /// 501.
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::NotImplemented(message.into())
    }

    /// 422.
    pub fn unprocessable(message: impl Into<String>) -> Self {
        Self::Unprocessable(message.into())
    }

    /// 413.
    pub fn payload_too_large(message: impl Into<String>) -> Self {
        Self::PayloadTooLarge(message.into())
    }

    /// 415.
    pub fn unsupported_media_type(message: impl Into<String>) -> Self {
        Self::UnsupportedMediaType(message.into())
    }

    /// 429.
    pub fn too_many_requests(message: impl Into<String>) -> Self {
        Self::TooManyRequests(message.into())
    }

    /// 503.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::ServiceUnavailable(message.into())
    }

    /// 502 from a service label and the underlying cause (logged, not returned).
    pub fn upstream(service: &'static str, cause: impl std::fmt::Display) -> Self {
        Self::BadGateway {
            service,
            detail: cause.to_string(),
        }
    }

    /// 500 from a context label and the underlying cause (logged, not returned).
    pub fn internal(context: &str, cause: impl std::fmt::Display) -> Self {
        Self::Internal(format!("{context}: {cause}"))
    }

    /// HTTP status for this error.
    pub fn status(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) => StatusCode::BAD_REQUEST,
            Self::Unauthorized(_) => StatusCode::UNAUTHORIZED,
            Self::Forbidden(_) => StatusCode::FORBIDDEN,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::Unprocessable(_) => StatusCode::UNPROCESSABLE_ENTITY,
            Self::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
            Self::UnsupportedMediaType(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
            Self::TooManyRequests(_) => StatusCode::TOO_MANY_REQUESTS,
            Self::NotImplemented(_) => StatusCode::NOT_IMPLEMENTED,
            Self::BadGateway { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            Self::ServiceUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// Client-visible message. Internal errors are replaced by a reference id.
    fn client_message(&self) -> String {
        match self {
            Self::Internal(_) => {
                let reference = Uuid::new_v4().simple().to_string();
                tracing::error!(reference = %reference, detail = %self, "internal error");
                format!("An internal error occurred (Reference: {reference})")
            }
            Self::BadGateway { service, .. } => {
                let reference = Uuid::new_v4().simple().to_string();
                tracing::error!(reference = %reference, service, detail = %self, "upstream failure");
                format!("The {service} service failed (Reference: {reference})")
            }
            other => other.to_string(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        let mut response =
            (status, Json(json!({ "detail": self.client_message() }))).into_response();
        if matches!(self, Self::Unauthorized(_)) {
            response.headers_mut().insert(
                header::WWW_AUTHENTICATE,
                header::HeaderValue::from_static("Bearer"),
            );
        }
        response
    }
}

impl From<rusqlite::Error> for ApiError {
    fn from(err: rusqlite::Error) -> Self {
        Self::internal("sqlite", err)
    }
}

impl From<reqwest::Error> for ApiError {
    fn from(err: reqwest::Error) -> Self {
        Self::internal("http client", err)
    }
}

impl From<serde_json::Error> for ApiError {
    fn from(err: serde_json::Error) -> Self {
        Self::internal("json", err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn internal_errors_do_not_leak_their_cause() {
        let error = ApiError::internal("qdrant", "connection refused to 10.0.0.1:6333");
        assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let message = error.client_message();
        assert!(message.starts_with("An internal error occurred (Reference: "));
        assert!(!message.contains("10.0.0.1"));
    }

    #[test]
    fn upstream_errors_name_the_service_but_not_the_cause() {
        let error =
            ApiError::upstream("llm", "POST http://10.0.0.1/v1/responses -> 500: sk-secret");
        assert_eq!(error.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let message = error.client_message();
        assert!(message.starts_with("The llm service failed (Reference: "));
        assert!(!message.contains("sk-secret"));
        assert!(!message.contains("10.0.0.1"));
    }

    #[test]
    fn client_errors_keep_their_message() {
        let error = ApiError::unprocessable("top_k must be between 1 and 20");
        assert_eq!(error.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(error.client_message(), "top_k must be between 1 and 20");
    }
}
