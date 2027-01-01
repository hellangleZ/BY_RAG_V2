//! Error type shared by every model client.

/// Failures returned by the model clients.
///
/// Client errors never carry credentials: HTTP bodies are truncated and no
/// request headers are included.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// The client was built without the environment variables it needs.
    #[error("{service} is not configured: {reason}")]
    NotConfigured {
        /// Logical service name (`"llm"`, `"embedding"`, ...).
        service: &'static str,
        /// What is missing, naming the environment variable.
        reason: String,
    },

    /// The HTTP client could not be constructed.
    #[error("failed to build the HTTP client: {0}")]
    ClientInit(String),

    /// The request never produced a response (DNS, TLS, connection, timeout).
    #[error("{service} request failed: {source}")]
    Transport {
        /// Logical service name.
        service: &'static str,
        /// Underlying `reqwest` error.
        #[source]
        source: reqwest::Error,
    },

    /// The service answered with a non-success status.
    #[error("{service} request failed with HTTP {status}: {body}")]
    Http {
        /// Logical service name.
        service: &'static str,
        /// HTTP status code.
        status: u16,
        /// Response body, truncated to a few hundred characters.
        body: String,
    },

    /// The response was well-formed HTTP but not usable.
    #[error("{service} returned an invalid response: {reason}")]
    InvalidResponse {
        /// Logical service name.
        service: &'static str,
        /// What was wrong with the payload.
        reason: String,
    },

    /// The request was refused locally, before touching the network.
    #[error("{service} refused the request: {reason}")]
    Rejected {
        /// Logical service name.
        service: &'static str,
        /// Why the request was refused.
        reason: String,
    },

    /// The model produced no final message text (typically all budget went to
    /// reasoning tokens).
    #[error("{service} returned no message text: {reason}")]
    EmptyOutput {
        /// Logical service name.
        service: &'static str,
        /// Hint on how to recover.
        reason: String,
    },

    /// One or more Cypher statements reported an error.
    #[error("Cypher execution failed: {0}")]
    Cypher(String),
}

impl ModelError {
    /// True when the failure happened before a response was received.
    pub fn is_transport(&self) -> bool {
        matches!(self, Self::Transport { .. })
    }

    /// True when the service answered with the given HTTP status.
    pub fn is_status(&self, status: u16) -> bool {
        matches!(self, Self::Http { status: s, .. } if *s == status)
    }
}

#[cfg(test)]
mod tests {
    use super::ModelError;

    #[test]
    fn status_matching_is_exact() {
        let err = ModelError::Http {
            service: "qdrant",
            status: 404,
            body: "not found".to_string(),
        };
        assert!(err.is_status(404));
        assert!(!err.is_status(409));
        assert!(!err.is_transport());
    }
}
