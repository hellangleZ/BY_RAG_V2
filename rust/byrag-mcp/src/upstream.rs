//! The HTTP client both upstreams are reached through.
//!
//! One [`Upstream`] serves the memory service, an optional AMF context gateway
//! and the RAG server. It owns no policy: the caller picks the target and the
//! deadline, the client attaches exactly one credential — the memory service key
//! on memory calls, the Bearer JWT on RAG and graph calls, never both — and
//! reports what came back.

use std::fmt;
use std::time::Duration;

use reqwest::header::{HeaderValue, AUTHORIZATION};
use reqwest::{Client, Method, Url};
use serde_json::Value;

use crate::caller::{
    RagAuth, ACTOR_USER_ID_HEADER, TENANT_ID_HEADER, TENANT_KEY_HEADER, WORKSPACE_ID_HEADER,
};
use crate::config::Config;
use crate::text::truncate_chars;

/// Header carrying the memory service key.
pub const SERVICE_KEY_HEADER: &str = "x-agent-memory-service-key";
/// Longest non-JSON upstream body kept, in characters.
const MAX_RAW_BODY_CHARS: usize = 2_000;

/// A failure that happened before an upstream status existed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpstreamError {
    /// The deadline passed before the response was complete.
    Timeout {
        /// HTTP method of the call.
        method: &'static str,
        /// Target URL, without any embedded credentials.
        url: String,
        /// The deadline, in milliseconds.
        timeout_ms: u128,
    },
    /// The configured base URL is not a usable HTTP URL.
    InvalidUrl(String),
    /// The request never produced a response (connection, TLS, body read).
    Transport(String),
}

impl fmt::Display for UpstreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Timeout {
                method,
                url,
                timeout_ms,
            } => write!(
                f,
                "timeout: {method} {url} did not answer within {timeout_ms} ms"
            ),
            Self::InvalidUrl(url) => write!(f, "invalid upstream URL: {url}"),
            Self::Transport(message) => write!(f, "upstream request failed: {message}"),
        }
    }
}

impl std::error::Error for UpstreamError {}

/// What an upstream answered.
#[derive(Debug, Clone, PartialEq)]
pub struct UpstreamResponse {
    /// HTTP status.
    pub status: u16,
    /// The body as JSON, or as a string when it is not JSON.
    pub body: Value,
}

/// Which credential a call carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Auth {
    /// `x-agent-memory-service-key`, when configured.
    MemoryKey,
    /// `Authorization: Bearer`, when configured.
    RagJwt,
}

/// A pooled HTTP client for the upstreams.
#[derive(Debug, Clone)]
pub struct Upstream {
    client: Client,
}

impl Upstream {
    /// Build the client. Connection pooling is the client's default.
    pub fn new() -> Self {
        let client = Client::builder().build().unwrap_or_else(|_| Client::new());
        Self { client }
    }

    /// `POST {memory_url}{path}` with the memory service key.
    pub async fn memory_post(
        &self,
        config: &Config,
        path: &str,
        body: Value,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.memory_url, &path_segments(path), &[])?;
        self.send(
            config,
            Method::POST,
            url,
            Auth::MemoryKey,
            Some(body),
            config.memory_timeout,
        )
        .await
    }

    /// `GET {memory_url}{path}` with the memory service key.
    pub async fn memory_get(
        &self,
        config: &Config,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.memory_url, &path_segments(path), query)?;
        self.send(
            config,
            Method::GET,
            url,
            Auth::MemoryKey,
            None,
            config.memory_timeout,
        )
        .await
    }

    /// `POST` to the configured AMF context URL, used verbatim, with the memory
    /// service key.
    pub async fn context_post(
        &self,
        config: &Config,
        url: &str,
        body: Value,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = parse_url(url)?;
        self.send(
            config,
            Method::POST,
            url,
            Auth::MemoryKey,
            Some(body),
            config.memory_timeout,
        )
        .await
    }

    /// `POST {rag_url}{path}` with the Bearer JWT.
    pub async fn rag_post(
        &self,
        config: &Config,
        path: &str,
        body: Value,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.rag_url, &path_segments(path), &[])?;
        self.send(
            config,
            Method::POST,
            url,
            Auth::RagJwt,
            Some(body),
            config.rag_timeout,
        )
        .await
    }

    /// `GET {rag_url}/{segments…}` with the Bearer JWT. Every segment is
    /// percent-encoded, so an entity name can contain any character.
    pub async fn rag_get(
        &self,
        config: &Config,
        segments: &[&str],
        query: &[(&str, &str)],
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.rag_url, segments, query)?;
        self.send(
            config,
            Method::GET,
            url,
            Auth::RagJwt,
            None,
            config.rag_timeout,
        )
        .await
    }

    async fn send(
        &self,
        config: &Config,
        method: Method,
        url: Url,
        auth: Auth,
        body: Option<Value>,
        timeout: Duration,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let mut request = self.client.request(method.clone(), url.clone());
        if let Some(header) = credential(auth, config)? {
            request = request.header(header.name, header.value);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        self.run_timed(request, method, url, timeout).await
    }
    /// `POST {rag_url}{path}` with explicit per-call [`RagAuth`] and timeout.
    pub async fn rag_post_auth(
        &self,
        config: &Config,
        path: &str,
        body: Value,
        auth: &RagAuth,
        timeout: Duration,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.rag_url, &path_segments(path), &[])?;
        let method = Method::POST;
        let request =
            self.request_with_rag_auth(config, method.clone(), url.clone(), Some(body), auth)?;
        self.run_timed(request, method, url, non_zero_timeout(timeout))
            .await
    }

    /// `GET {rag_url}/{segments…}` with explicit per-call [`RagAuth`] and timeout.
    pub async fn rag_get_auth(
        &self,
        config: &Config,
        segments: &[&str],
        query: &[(&str, &str)],
        auth: &RagAuth,
        timeout: Duration,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.rag_url, segments, query)?;
        let method = Method::GET;
        let request =
            self.request_with_rag_auth(config, method.clone(), url.clone(), None, auth)?;
        self.run_timed(request, method, url, non_zero_timeout(timeout))
            .await
    }

    /// `GET {rag_url}/api/me` with explicit per-call [`RagAuth`] and timeout.
    ///
    /// `byrag-rag` runs `require_auth` on `/api/me`, so a deactivated tenant or
    /// user (or an invalid credential) is rejected with `401`/`403`.
    pub async fn rag_me_auth(
        &self,
        config: &Config,
        auth: &RagAuth,
        timeout: Duration,
    ) -> Result<UpstreamResponse, UpstreamError> {
        self.rag_get_auth(config, &["api", "me"], &[], auth, timeout)
            .await
    }

    fn request_with_rag_auth(
        &self,
        config: &Config,
        method: Method,
        url: Url,
        body: Option<Value>,
        auth: &RagAuth,
    ) -> Result<reqwest::RequestBuilder, UpstreamError> {
        let mut request = self.client.request(method, url);
        match auth {
            RagAuth::ConfigJwt => {
                if let Some(cred) = credential(Auth::RagJwt, config)? {
                    request = request.header(cred.name, cred.value);
                }
            }
            RagAuth::Bearer(token) => {
                let mut value = header_value("bearer token", &format!("Bearer {token}"))?;
                value.set_sensitive(true);
                request = request.header(AUTHORIZATION, value);
            }
            RagAuth::Projection {
                key,
                tenant_id,
                workspace_id,
                actor_user_id,
            } => {
                for (name, val, sensitive) in [
                    (TENANT_KEY_HEADER, key.as_str(), true),
                    (TENANT_ID_HEADER, tenant_id.as_str(), false),
                    (
                        WORKSPACE_ID_HEADER,
                        workspace_id.as_deref().unwrap_or(""),
                        false,
                    ),
                    (
                        ACTOR_USER_ID_HEADER,
                        actor_user_id.as_deref().unwrap_or(""),
                        false,
                    ),
                ] {
                    if val.is_empty() {
                        continue;
                    }
                    let mut hv = header_value(name, val)?;
                    if sensitive {
                        hv.set_sensitive(true);
                    }
                    request = request.header(name, hv);
                }
            }
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        Ok(request)
    }

    /// `GET {rag_url}{path}` with an explicit Bearer token (e.g. `/api/me` check).
    pub async fn rag_get_bearer(
        &self,
        config: &Config,
        path: &str,
        query: &[(&str, &str)],
        token: &str,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let url = build_url(&config.rag_url, &path_segments(path), query)?;
        let method = Method::GET;
        let mut value = header_value("bearer token", &format!("Bearer {token}"))?;
        value.set_sensitive(true);
        let request = self
            .client
            .request(method.clone(), url.clone())
            .header(AUTHORIZATION, value);
        let timeout = config
            .rag_timeout
            .min(Duration::from_secs(5))
            .max(Duration::from_millis(100));
        self.run_timed(request, method, url, timeout).await
    }

    async fn run_timed(
        &self,
        request: reqwest::RequestBuilder,
        method: Method,
        url: Url,
        timeout: Duration,
    ) -> Result<UpstreamResponse, UpstreamError> {
        let method_label = method_label(&method);
        let display = display_url(&url);
        let call = async {
            let response = request
                .send()
                .await
                .map_err(|error| UpstreamError::Transport(error.to_string()))?;
            let status = response.status().as_u16();
            let bytes = response
                .bytes()
                .await
                .map_err(|error| UpstreamError::Transport(error.to_string()))?;
            Ok(UpstreamResponse {
                status,
                body: parse_body(&bytes),
            })
        };
        tokio::time::timeout(timeout, call)
            .await
            .map_err(|_| UpstreamError::Timeout {
                method: method_label,
                url: display,
                timeout_ms: timeout.as_millis(),
            })?
    }
}

impl Default for Upstream {
    fn default() -> Self {
        Self::new()
    }
}

/// A credential header for one call.
struct Credential {
    /// Header name.
    name: &'static str,
    /// Header value; marked sensitive so `Debug` output of a request hides it.
    value: HeaderValue,
}

/// The credential header of a call, or `None` when that credential is unset.
///
/// A memory call carries the service key, a RAG or graph call the Bearer JWT —
/// never both.
fn credential(auth: Auth, config: &Config) -> Result<Option<Credential>, UpstreamError> {
    let (name, what, secret) = match auth {
        Auth::MemoryKey => (
            SERVICE_KEY_HEADER,
            "memory service key",
            config.memory_key.as_deref(),
        ),
        Auth::RagJwt => (AUTHORIZATION.as_str(), "RAG JWT", config.rag_jwt.as_deref()),
    };
    let Some(secret) = secret else {
        return Ok(None);
    };
    // byrag-rag-server only accepts the `Bearer <token>` scheme.
    let raw = if auth == Auth::RagJwt {
        format!("Bearer {secret}")
    } else {
        secret.to_string()
    };
    let mut value = header_value(what, &raw)?;
    value.set_sensitive(true);
    Ok(Some(Credential { name, value }))
}

/// Split an absolute path such as `/v1/memory/write` into the segments to
/// append. Splitting here (instead of pushing the whole path as one segment)
/// keeps the separators out of the percent-encoding.
fn path_segments(path: &str) -> Vec<&str> {
    path.split('/')
        .filter(|segment| !segment.is_empty())
        .collect()
}

/// Append path segments and query parameters to a base URL.
///
/// Each segment is percent-encoded as one unit, so an entity name may contain
/// `/`, `?`, `#` or spaces.
fn build_url(base: &str, segments: &[&str], query: &[(&str, &str)]) -> Result<Url, UpstreamError> {
    let mut url = parse_url(base)?;
    if url.cannot_be_a_base() {
        return Err(UpstreamError::InvalidUrl(display_url(&url)));
    }
    {
        let mut path = url
            .path_segments_mut()
            .map_err(|_| UpstreamError::InvalidUrl(base.to_string()))?;
        // A base ending in `/` has one empty trailing segment; drop it so the
        // joined path has no `//`.
        path.pop_if_empty();
        for segment in segments {
            path.push(segment);
        }
    }
    for (key, value) in query {
        url.query_pairs_mut().append_pair(key, value);
    }
    Ok(url)
}

fn parse_url(raw: &str) -> Result<Url, UpstreamError> {
    let url = Url::parse(raw).map_err(|_| UpstreamError::InvalidUrl(raw.to_string()))?;
    if matches!(url.scheme(), "http" | "https") {
        Ok(url)
    } else {
        Err(UpstreamError::InvalidUrl(raw.to_string()))
    }
}

/// A URL as it may appear in a message: without any embedded user info.
fn display_url(url: &Url) -> String {
    let mut clean = url.clone();
    if !clean.username().is_empty() || clean.password().is_some() {
        let _ = clean.set_username("");
        let _ = clean.set_password(None);
    }
    clean.to_string()
}

fn header_value(what: &str, value: &str) -> Result<HeaderValue, UpstreamError> {
    HeaderValue::from_str(value).map_err(|_| {
        UpstreamError::Transport(format!(
            "the configured {what} is not a valid HTTP header value"
        ))
    })
}

fn non_zero_timeout(timeout: Duration) -> Duration {
    if timeout.is_zero() {
        Duration::from_millis(1)
    } else {
        timeout
    }
}

fn method_label(method: &Method) -> &'static str {
    if method == Method::GET {
        "GET"
    } else {
        "POST"
    }
}

/// The body as JSON, or as bounded text when it is not JSON.
fn parse_body(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap_or_else(|_| {
        let text = String::from_utf8_lossy(bytes);
        Value::String(truncate_chars(&text, MAX_RAW_BODY_CHARS).to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn urls_join_segments_and_encode_them() {
        let url = build_url(
            "http://127.0.0.1:8000",
            &["graph", "entity", "A B/C", "relations"],
            &[],
        )
        .expect("url");
        assert_eq!(url.path(), "/graph/entity/A%20B%2FC/relations");
        assert_eq!(url.query(), None);

        let url = build_url(
            "http://host/api/",
            &["v1", "memory", "status"],
            &[("tenant_id", "t 1")],
        )
        .expect("url");
        assert_eq!(url.path(), "/api/v1/memory/status");
        assert_eq!(url.query(), Some("tenant_id=t+1"));

        let url = build_url("http://host", &path_segments("/v1/memory/write"), &[]).expect("url");
        assert_eq!(url.path(), "/v1/memory/write");
        assert_eq!(
            path_segments("//v1//memory/status//"),
            vec!["v1", "memory", "status"]
        );

        let url = build_url("http://host/", &["a"], &[]).expect("url");
        assert_eq!(url.path(), "/a");

        // A segment is encoded as one unit: separators inside a name stay data.
        let url = build_url(
            "http://host",
            &["graph", "entity", "a/b?c#d e", "relations"],
            &[],
        )
        .expect("url");
        assert_eq!(url.path(), "/graph/entity/a%2Fb%3Fc%23d%20e/relations");
        assert_eq!(url.query(), None);
    }

    #[test]
    fn only_http_urls_are_accepted() {
        assert!(parse_url("http://host:1").is_ok());
        assert!(parse_url("https://host").is_ok());
        assert_eq!(
            parse_url("ftp://host").unwrap_err(),
            UpstreamError::InvalidUrl("ftp://host".to_string())
        );
        assert_eq!(
            parse_url("not a url").unwrap_err(),
            UpstreamError::InvalidUrl("not a url".to_string())
        );
        assert_eq!(
            build_url("mailto:a@b", &["x"], &[]).unwrap_err(),
            UpstreamError::InvalidUrl("mailto:a@b".to_string())
        );
    }

    #[test]
    fn display_urls_drop_embedded_credentials() {
        let url = parse_url("http://user:secret@host:9/v1").expect("url");
        let shown = display_url(&url);
        assert!(!shown.contains("secret"));
        assert!(!shown.contains("user"));
        assert_eq!(shown, "http://host:9/v1");
    }

    #[test]
    fn a_call_carries_exactly_one_credential() {
        let config = Config {
            memory_key: Some("key-1".to_string()),
            rag_jwt: Some("jwt-1".to_string()),
            ..Config::default()
        };
        let memory = credential(Auth::MemoryKey, &config)
            .unwrap()
            .expect("memory header");
        assert_eq!(memory.name, SERVICE_KEY_HEADER);
        assert_eq!(memory.value.to_str().unwrap(), "key-1");
        assert!(memory.value.is_sensitive());

        let rag = credential(Auth::RagJwt, &config)
            .unwrap()
            .expect("rag header");
        assert_eq!(rag.name, "authorization");
        assert_eq!(rag.value.to_str().unwrap(), "Bearer jwt-1");
        assert!(rag.value.is_sensitive());

        let none = Config::default();
        assert!(credential(Auth::MemoryKey, &none).unwrap().is_none());
        assert!(credential(Auth::RagJwt, &none).unwrap().is_none());
    }

    #[test]
    fn header_values_are_validated_without_echoing_them() {
        let error = header_value("memory service key", "bad\nvalue").unwrap_err();
        assert_eq!(
            error,
            UpstreamError::Transport(
                "the configured memory service key is not a valid HTTP header value".to_string()
            )
        );
        assert!(!error.to_string().contains("bad"));
        assert!(header_value("memory service key", "fine").is_ok());
    }

    #[test]
    fn bodies_parse_as_json_or_bounded_text() {
        assert_eq!(parse_body(br#"{"a":1}"#), json!({ "a": 1 }));
        assert_eq!(parse_body(b"plain"), json!("plain"));
        let long = "x".repeat(MAX_RAW_BODY_CHARS + 10);
        assert_eq!(
            parse_body(long.as_bytes()).as_str().map(str::len),
            Some(MAX_RAW_BODY_CHARS)
        );
        assert_eq!(parse_body(b""), json!(""));
    }

    #[test]
    fn error_messages() {
        assert_eq!(
            UpstreamError::Timeout {
                method: "POST",
                url: "http://h/v1".to_string(),
                timeout_ms: 15_000
            }
            .to_string(),
            "timeout: POST http://h/v1 did not answer within 15000 ms"
        );
        assert_eq!(
            UpstreamError::InvalidUrl("x".into()).to_string(),
            "invalid upstream URL: x"
        );
        assert_eq!(
            UpstreamError::Transport("refused".into()).to_string(),
            "upstream request failed: refused"
        );
        assert_eq!(method_label(&Method::GET), "GET");
        assert_eq!(method_label(&Method::POST), "POST");
    }
}
