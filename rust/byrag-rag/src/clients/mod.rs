//! HTTP clients for the external services.
//!
//! Every client owns one shared [`reqwest::Client`] (connection pooling, fixed
//! timeout, proxies disabled so an ambient `HTTP_PROXY` cannot redirect traffic
//! to a model endpoint). An unconfigured optional service is never called.

pub mod decision;
pub mod embedding;
pub mod llm;
pub mod qdrant;
pub mod rerank;

use std::time::Duration;

use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};

use crate::config::Secret;
use crate::error::{ApiError, ApiResult};

/// Longest upstream error body snippet kept for the log.
pub(crate) const MAX_ERROR_BODY_CHARS: usize = 300;

/// Build a pooled client with a fixed request timeout and no proxy lookups.
pub(crate) fn build_client(timeout: Duration) -> ApiResult<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(timeout)
        .pool_idle_timeout(Duration::from_secs(60))
        .pool_max_idle_per_host(16)
        .no_proxy()
        .build()
        .map_err(|err| ApiError::internal("build http client", err))
}

/// `Content-Type: application/json` plus `Authorization: Bearer` when a key is set.
pub(crate) fn json_headers(api_key: &Secret) -> ApiResult<HeaderMap> {
    let mut headers = HeaderMap::new();
    headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if !api_key.is_empty() {
        let value = format!("Bearer {}", api_key.expose());
        let header = HeaderValue::from_str(&value)
            .map_err(|_| ApiError::internal("authorization header", "invalid characters"))?;
        headers.insert(AUTHORIZATION, header);
    }
    Ok(headers)
}

/// A short, log-safe snippet of an upstream error body.
pub(crate) fn body_snippet(body: &str) -> String {
    crate::util::truncate_chars(body.trim(), MAX_ERROR_BODY_CHARS).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_omit_authorization_without_a_key() {
        let headers = json_headers(&Secret::default()).unwrap();
        assert!(!headers.contains_key(AUTHORIZATION));
        assert_eq!(headers[CONTENT_TYPE], "application/json");
    }

    #[test]
    fn headers_carry_a_bearer_token() {
        let headers = json_headers(&Secret::new("k123")).unwrap();
        assert_eq!(headers[AUTHORIZATION], "Bearer k123");
    }

    #[test]
    fn error_snippets_are_bounded() {
        let snippet = body_snippet(&"x".repeat(5000));
        assert_eq!(snippet.chars().count(), MAX_ERROR_BODY_CHARS);
    }
}
