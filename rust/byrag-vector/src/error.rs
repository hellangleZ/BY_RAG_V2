//! Error type shared by every operation in this crate.

use thiserror::Error;

/// Errors returned by [`MemoryVectorIndex`](crate::MemoryVectorIndex).
///
/// Recoverable failures during [`search`](crate::MemoryVectorIndex::search) and
/// [`rerank`](crate::MemoryVectorIndex::rerank) never surface as errors: those
/// operations fail open. The variants below therefore describe configuration
/// mistakes, invalid arguments and hard write failures.
#[derive(Clone, Debug, Error)]
pub enum VectorError {
    /// The configured collection name is not an allowed memory collection.
    #[error("invalid collection name `{name}`: {reason}")]
    InvalidCollection {
        /// The rejected name.
        name: String,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// A caller supplied an argument that cannot produce a safe request.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// A required environment variable is missing.
    #[error("{0} is not configured")]
    NotConfigured(&'static str),
    /// The request never produced an HTTP response (DNS, connect, timeout, ...).
    #[error("{service} request failed: {message}")]
    Transport {
        /// Which upstream failed (`"embedding"`, `"qdrant"`, `"rerank"`).
        service: &'static str,
        /// Transport-level description. Never contains credentials.
        message: String,
    },
    /// The upstream answered with a non-success status.
    #[error("{service} returned HTTP {status}: {body}")]
    Status {
        /// Which upstream failed.
        service: &'static str,
        /// HTTP status code.
        status: u16,
        /// Response body, truncated.
        body: String,
    },
    /// The upstream answered with a body this crate cannot use.
    #[error("{service} returned an invalid response: {reason}")]
    Response {
        /// Which upstream failed.
        service: &'static str,
        /// Why the body was rejected.
        reason: String,
    },
}
