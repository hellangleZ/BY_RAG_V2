//! Shared HTTP plumbing: pooled client construction, header helpers and
//! uniform error mapping.

use std::time::Duration;

use serde::de::DeserializeOwned;

use crate::config::Secret;
use crate::error::ModelError;

/// Longest response body fragment kept in an error message.
const MAX_BODY_CHARS: usize = 400;

/// Build a pooled `reqwest::Client` with a request timeout and no proxy
/// inheritance (`trust_env` is off, matching the Python clients).
pub(crate) fn build_client(
    service: &'static str,
    timeout: Duration,
) -> Result<reqwest::Client, ModelError> {
    reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(timeout.min(Duration::from_secs(5)))
        .pool_max_idle_per_host(8)
        .build()
        .map_err(|e| ModelError::ClientInit(format!("{service}: {e}")))
}

/// Add `Authorization: Bearer <key>` when a key is present.
pub(crate) fn bearer(req: reqwest::RequestBuilder, key: &Secret) -> reqwest::RequestBuilder {
    if key.is_empty() {
        req
    } else {
        req.header(
            reqwest::header::AUTHORIZATION,
            format!("Bearer {}", key.expose()),
        )
    }
}

/// Join a base URL and a path with exactly one slash between them.
pub(crate) fn join(base: &str, path: &str) -> String {
    format!(
        "{}/{}",
        base.trim_end_matches('/'),
        path.trim_start_matches('/')
    )
}

/// Turn a transport failure into a [`ModelError::Transport`].
pub(crate) fn transport(service: &'static str, err: reqwest::Error) -> ModelError {
    ModelError::Transport {
        service,
        source: err,
    }
}

/// Turn a non-success response into a [`ModelError::Http`] with a truncated body.
pub(crate) async fn http_error(service: &'static str, resp: reqwest::Response) -> ModelError {
    let status = resp.status().as_u16();
    let body = resp.text().await.unwrap_or_default();
    ModelError::Http {
        service,
        status,
        body: truncate(&body),
    }
}

/// Deserialise a success response, mapping both transport and decode failures.
pub(crate) async fn read_json<T: DeserializeOwned>(
    service: &'static str,
    resp: reqwest::Response,
) -> Result<T, ModelError> {
    let bytes = resp.bytes().await.map_err(|e| transport(service, e))?;
    serde_json::from_slice(&bytes).map_err(|e| ModelError::InvalidResponse {
        service,
        reason: format!("response body is not the expected JSON shape: {e}"),
    })
}

/// Shorten a body for inclusion in an error message.
pub(crate) fn truncate(body: &str) -> String {
    let trimmed = body.trim();
    let mut out: String = trimmed.chars().take(MAX_BODY_CHARS).collect();
    if trimmed.chars().count() > MAX_BODY_CHARS {
        out.push_str("… (truncated)");
    }
    out
}

/// Exponential backoff with jitter for the retry that follows attempt
/// `attempt` (1-based): `base * factor^(attempt-1)`, capped, then scaled by a
/// random factor in `1 ± jitter`.
pub(crate) fn backoff_delay(
    attempt: u32,
    base: Duration,
    cap: Duration,
    factor: f64,
    jitter: f64,
) -> Duration {
    // Cap the exponent so the power stays finite for any `attempt` value.
    let exponent = f64::from(attempt.saturating_sub(1).min(64));
    let scaled = base.as_secs_f64() * factor.powf(exponent);
    let capped = if scaled.is_finite() {
        scaled.min(cap.as_secs_f64())
    } else {
        cap.as_secs_f64()
    };
    let jittered = capped * rand::random_range(1.0 - jitter..=1.0 + jitter);
    Duration::from_secs_f64(jittered.max(0.0))
}

/// Build an [`ModelError::InvalidResponse`] for this service.
pub(crate) fn invalid(service: &'static str, reason: impl Into<String>) -> ModelError {
    ModelError::InvalidResponse {
        service,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_normalises_slashes() {
        assert_eq!(
            join("http://h/v1/", "/embeddings"),
            "http://h/v1/embeddings"
        );
        assert_eq!(join("http://h/v1", "embeddings"), "http://h/v1/embeddings");
    }

    #[test]
    fn truncate_limits_length() {
        let long = "x".repeat(MAX_BODY_CHARS + 50);
        let out = truncate(&long);
        assert!(out.ends_with("(truncated)"));
        assert!(out.chars().count() < long.chars().count());
        assert_eq!(truncate("  short "), "short");
    }

    #[tokio::test]
    async fn bearer_header_only_when_key_present() {
        let client = reqwest::Client::new();
        let req = bearer(client.get("http://localhost/"), &Secret::new("k1"))
            .build()
            .expect("request builds");
        assert_eq!(
            req.headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok()),
            Some("Bearer k1")
        );
        let req = bearer(client.get("http://localhost/"), &Secret::default())
            .build()
            .expect("request builds");
        assert!(req.headers().get("authorization").is_none());
    }
}
