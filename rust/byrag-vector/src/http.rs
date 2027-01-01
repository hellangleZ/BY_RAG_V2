//! Shared HTTP plumbing for the three upstreams (embedding, Qdrant, reranker).

use reqwest::StatusCode;
use serde_json::Value;

use crate::error::VectorError;
use crate::ids::truncate_chars;

/// Maximum number of characters of an upstream error body kept in errors.
const MAX_ERROR_BODY_CHARS: usize = 256;

/// Send `request` and read the body, without judging the status.
///
/// `secrets` are scrubbed from any error text so that a key echoed by an
/// upstream can never reach a log through this crate.
pub(crate) async fn send(
    request: reqwest::RequestBuilder,
    service: &'static str,
    secrets: &[Option<&str>],
) -> Result<(StatusCode, String), VectorError> {
    let response = request
        .send()
        .await
        .map_err(|error| VectorError::Transport {
            service,
            message: scrub(&error.to_string(), secrets),
        })?;
    let status = response.status();
    let body = response
        .text()
        .await
        .map_err(|error| VectorError::Transport {
            service,
            message: scrub(&error.to_string(), secrets),
        })?;
    Ok((status, body))
}

/// Turn a non-success response into an error with a scrubbed, clipped body.
///
/// Scrubbing runs first: clipping a body that still contains a key could leave
/// a recognizable prefix of it.
pub(crate) fn status_error(
    service: &'static str,
    status: StatusCode,
    body: &str,
    secrets: &[Option<&str>],
) -> VectorError {
    VectorError::Status {
        service,
        status: status.as_u16(),
        body: truncate_chars(&scrub(body, secrets), MAX_ERROR_BODY_CHARS).to_string(),
    }
}

/// Send `request`, require a success status and parse the body as JSON.
pub(crate) async fn send_json(
    request: reqwest::RequestBuilder,
    service: &'static str,
    secrets: &[Option<&str>],
) -> Result<Value, VectorError> {
    let (status, body) = send(request, service, secrets).await?;
    if !status.is_success() {
        return Err(status_error(service, status, &body, secrets));
    }
    serde_json::from_str(&body).map_err(|error| VectorError::Response {
        service,
        reason: error.to_string(),
    })
}

/// Replace every occurrence of every secret with `[redacted]`.
fn scrub(text: &str, secrets: &[Option<&str>]) -> String {
    secrets
        .iter()
        .flatten()
        .filter(|secret| !secret.is_empty())
        .fold(text.to_string(), |acc, secret| {
            acc.replace(secret, "[redacted]")
        })
}

/// Build the pooled HTTP client used by every upstream.
///
/// Environment proxies are ignored and redirects are not followed, so
/// credentials and request bodies are never replayed to another host.
pub(crate) fn build_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .user_agent(concat!("byrag-vector/", env!("CARGO_PKG_VERSION")))
        .build()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_removes_every_secret() {
        let text = "auth failed for key-abc (tried key-abc and key-xyz)";
        let scrubbed = scrub(text, &[Some("key-abc"), None, Some("key-xyz"), Some("")]);
        assert_eq!(
            scrubbed,
            "auth failed for [redacted] (tried [redacted] and [redacted])"
        );
    }

    #[test]
    fn scrub_without_secrets_keeps_text() {
        assert_eq!(scrub("plain", &[None]), "plain");
    }

    #[test]
    fn status_error_clips_and_scrubs_the_body() {
        let body = format!("key-abc rejected: {}", "x".repeat(1_000));
        let error = status_error("qdrant", StatusCode::BAD_REQUEST, &body, &[Some("key-abc")]);
        let rendered = error.to_string();
        assert!(rendered.contains("qdrant returned HTTP 400: [redacted] rejected: "));
        assert!(!rendered.contains("key-abc"));
        assert!(rendered.len() < 400);

        // A key straddling the clip boundary must not survive in part.
        let mut clipped = "x".repeat(MAX_ERROR_BODY_CHARS - 4);
        clipped.push_str("key-abc");
        let error = status_error(
            "qdrant",
            StatusCode::BAD_REQUEST,
            &clipped,
            &[Some("key-abc")],
        );
        assert!(!error.to_string().contains("key-abc"));
        assert!(!error.to_string().contains("key-"));
    }
}
