//! Small shared helpers: blocking offload, truncation, id validation, retries.

use std::time::Duration;

use rand::Rng;

use crate::error::{ApiError, ApiResult};

/// Largest accepted `top_k` on `/api/query`.
pub const MAX_TOP_K: u32 = 20;
/// Default `top_k` on `/api/query`.
pub const DEFAULT_TOP_K: u32 = 5;
/// Largest accepted question length, in characters.
pub const MAX_QUESTION_CHARS: usize = 4000;

/// Run a blocking (SQLite / CPU bound) closure on the blocking pool.
pub async fn blocking<T, F>(f: F) -> ApiResult<T>
where
    F: FnOnce() -> ApiResult<T> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|err| ApiError::internal("background task", err))?
}

/// Number of characters in `text`.
pub fn char_len(text: &str) -> usize {
    text.chars().count()
}

/// Prefix of `text` with at most `max_chars` characters.
pub fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_index, _)) => &text[..byte_index],
        None => text,
    }
}

/// Current UTC time as an RFC 3339 string.
pub fn now_rfc3339() -> String {
    chrono::Utc::now().to_rfc3339()
}

/// Tenant ids become directory names, so they must not be able to escape the
/// tenant data root or smuggle path separators.
pub fn validate_tenant_id(tenant_id: &str) -> ApiResult<()> {
    let valid = !tenant_id.is_empty()
        && tenant_id.len() <= 64
        && tenant_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');
    if valid {
        Ok(())
    } else {
        Err(ApiError::bad_request("Invalid tenant id"))
    }
}

/// Collection names are interpolated into Qdrant URL paths.
pub fn validate_collection_name(name: &str) -> ApiResult<()> {
    let valid = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-');
    if valid {
        Ok(())
    } else {
        Err(ApiError::internal(
            "configuration",
            format!("invalid Qdrant collection name: {name}"),
        ))
    }
}

/// Join a base URL and a path with exactly one slash between them.
pub fn join_url(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// Exponential backoff with full jitter, bounded by `max_ms`.
pub fn backoff_with_jitter(attempt: u32, base_ms: u64, max_ms: u64) -> Duration {
    let exponential = base_ms.saturating_mul(1u64 << attempt.min(6));
    let capped = exponential.min(max_ms);
    let jitter = rand::rng().random_range(0..=capped / 2 + 1);
    Duration::from_millis(capped / 2 + jitter)
}

/// Whether an HTTP status is worth retrying (rate limiting / transient server errors).
pub fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status.as_u16() == 429 || status.is_server_error()
}

/// Maximum uncompressed bytes allowed for a single `word/document.xml` inside a `.docx` file
/// (64 MiB uncompressed XML — prevents zip-bomb OOM).
pub const MAX_DOCX_XML_BYTES: usize = 64 * 1024 * 1024;

/// Maximum characters for plain-text extracted documents accepted from one file.
pub const MAX_EXTRACTED_TEXT_CHARS: usize = 10_000_000;

/// Unified node identifier shared by cluster status and job worker records
/// (`NODE_ID` env when non-empty, else `<hostname>-<pid>`).
pub fn node_id() -> String {
    if let Ok(raw) = std::env::var("NODE_ID") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let host = std::env::var("HOSTNAME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_string()))
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "byrag-node".to_string());
    format!("{host}-{}", std::process::id())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncate_respects_characters_not_bytes() {
        assert_eq!(truncate_chars("中文回答", 2), "中文");
        assert_eq!(truncate_chars("abc", 10), "abc");
        assert_eq!(truncate_chars("abc", 0), "");
    }

    #[test]
    fn tenant_ids_cannot_escape_the_data_root() {
        assert!(validate_tenant_id("anonymous").is_ok());
        assert!(validate_tenant_id("0123456789abcdef0123456789abcdef").is_ok());
        for bad in ["", "../etc", "a/b", "a\\b", "a b", "a.b", "x".repeat(65).as_str()] {
            assert!(validate_tenant_id(bad).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn collection_names_are_restricted() {
        assert!(validate_collection_name("byrag_documents").is_ok());
        assert!(validate_collection_name("byrag-documents-2").is_ok());
        for bad in ["", "a/b", "a?b", "../x", "a b"] {
            assert!(validate_collection_name(bad).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn join_url_normalizes_slashes() {
        assert_eq!(join_url("http://h/v1/", "/rerank"), "http://h/v1/rerank");
        assert_eq!(join_url("http://h/v1", "rerank"), "http://h/v1/rerank");
    }

    #[test]
    fn backoff_is_bounded() {
        for attempt in 0..8 {
            let delay = backoff_with_jitter(attempt, 100, 1000);
            assert!(delay <= Duration::from_millis(1001), "{delay:?}");
        }
    }

    #[test]
    fn retryable_statuses() {
        use reqwest::StatusCode;
        assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(!is_retryable_status(StatusCode::BAD_REQUEST));
        assert!(!is_retryable_status(StatusCode::UNPROCESSABLE_ENTITY));
    }
}
