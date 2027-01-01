//! Error envelope shared by every BY_RAG service.
//!
//! Wire shape (frozen by the AMF gateway contract):
//!
//! ```json
//! {"status":"error","message":"…","code":403}
//! ```
//!
//! `code` mirrors the HTTP status. [`ApiError`] is transport agnostic; the HTTP
//! layer decides how to turn it into a response.

use serde::{Deserialize, Serialize};

/// An error that maps 1:1 onto an HTTP status plus the error envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("{message} (code {code})")]
pub struct ApiError {
    /// HTTP status code, repeated inside the body.
    pub code: u16,
    /// Human-readable message. Never contains secrets.
    pub message: String,
}

impl ApiError {
    /// Build an error with an explicit status code.
    pub fn new(code: u16, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// `400 Bad Request` — malformed body or missing scope.
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    /// `401 Unauthorized` — missing or wrong service key.
    pub fn unauthorized(message: impl Into<String>) -> Self {
        Self::new(401, message)
    }

    /// `403 Forbidden` — tenant not allowed, or another actor's private memory.
    pub fn forbidden(message: impl Into<String>) -> Self {
        Self::new(403, message)
    }

    /// `404 Not Found`.
    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(404, message)
    }

    /// `422 Unprocessable Entity` — semantically invalid request.
    pub fn unprocessable(message: impl Into<String>) -> Self {
        Self::new(422, message)
    }

    /// `500 Internal Server Error`.
    pub fn internal(message: impl Into<String>) -> Self {
        Self::new(500, message)
    }

    /// `503 Service Unavailable` — service not configured / index unavailable.
    pub fn unavailable(message: impl Into<String>) -> Self {
        Self::new(503, message)
    }

    /// Serialized envelope, identical to what the HTTP layer sends.
    pub fn to_envelope(&self) -> serde_json::Value {
        serde_json::json!({
            "status": "error",
            "message": self.message,
            "code": self.code,
        })
    }
}

impl From<std::io::Error> for ApiError {
    fn from(error: std::io::Error) -> Self {
        match error.kind() {
            std::io::ErrorKind::NotFound => ApiError::not_found("Not found"),
            std::io::ErrorKind::PermissionDenied => ApiError::forbidden("Permission denied"),
            _ => ApiError::internal("Storage I/O error"),
        }
    }
}

/// Convenience alias for fallible service operations.
pub type ApiResult<T> = Result<T, ApiError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_shape() {
        let err = ApiError::forbidden("memory user scope denied");
        assert_eq!(
            err.to_envelope(),
            serde_json::json!({
                "status": "error",
                "message": "memory user scope denied",
                "code": 403
            })
        );
        assert_eq!(err.code, 403);
    }

    #[test]
    fn io_errors_map_to_status_codes() {
        let not_found: ApiError = std::io::Error::new(std::io::ErrorKind::NotFound, "x").into();
        assert_eq!(not_found.code, 404);
        let other: ApiError = std::io::Error::other("x").into();
        assert_eq!(other.code, 500);
    }
}
