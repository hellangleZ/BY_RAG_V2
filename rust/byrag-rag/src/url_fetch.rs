//! SSRF-protected URL fetching and `/api/build-url` endpoint. Owned exclusively by Worker B2.
//!
//! Python reference: `data_loader._validate_public_url`, `data_loader.fetch_url_content`
//! and `api.build_from_url_endpoint`.

#![allow(missing_docs)]

use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::chunking::parse_chunk_sizes;
use crate::error::{ApiError, ApiResult};
use crate::graph::ontology_prompt::{build_ontology_graph, OntologyGraphBuildOutcome};
use crate::ingest_files::decode_with_charset;
use crate::ingest_pipeline::{check_build_rate_limit, IngestFile};
use crate::state::AppState;

const MAX_URL_BYTES: usize = 5 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
const USER_AGENT: &str = "BY_RAG_V2/2.2 (+KnowledgeBaseFetcher)";

#[derive(Debug, Deserialize)]
struct UrlBuildRequest {
    url: String,
    #[serde(default = "default_url_chunk_sizes")]
    chunk_sizes: String,
    #[serde(default = "default_url_use_bm25")]
    use_bm25: bool,
    #[serde(default)]
    also_build_graph: bool,
}

fn default_url_chunk_sizes() -> String {
    "1000".to_string()
}
fn default_url_use_bm25() -> bool {
    true
}

/// Boxed graph builder hook (defaults to Worker A's `build_ontology_graph`, overridable in tests).
pub type GraphBuildFn = Arc<
    dyn Fn(
            Arc<AppState>,
            String,
            String,
            String,
            usize,
        ) -> Pin<Box<dyn Future<Output = ApiResult<OntologyGraphBuildOutcome>> + Send>>
        + Send
        + Sync,
>;

fn default_graph_builder() -> GraphBuildFn {
    Arc::new(|state, tenant_id, text, source, chunk_size| {
        Box::pin(async move {
            build_ontology_graph(&state, &tenant_id, &text, &source, chunk_size).await
        })
    })
}

/// Fetcher hook returning `(title, text)` (overridable in unit/integration tests).
pub type FetchFn = Arc<
    dyn Fn(String) -> Pin<Box<dyn Future<Output = Result<(String, String), String>> + Send>>
        + Send
        + Sync,
>;

fn default_fetcher() -> FetchFn {
    Arc::new(|url: String| Box::pin(async move { fetch_url_content(&url).await }))
}

fn is_forbidden_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4),
        IpAddr::V6(v6) => is_forbidden_ipv6(v6),
    }
}

fn is_forbidden_ipv4(ip: Ipv4Addr) -> bool {
    if ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_unspecified()
        || ip.is_broadcast()
        || ip.is_documentation()
    {
        return true;
    }
    let octets = ip.octets();
    let u = u32::from_be_bytes(octets);
    // 0.0.0.0/8 ("this network"), 100.64.0.0/10 (CGNAT), 192.0.0.0/24 (IETF protocol
    // assignments), 192.88.99.0/24 (6to4 relay anycast), 198.18.0.0/15 (benchmarking),
    // 240.0.0.0/4 (reserved).
    (u >> 24) == 0
        || (u & 0xffc0_0000) == 0x6440_0000
        || (u & 0xffff_ff00) == 0xc000_0000
        || (u & 0xffff_ff00) == 0xc058_6300
        || (u & 0xfffe_0000) == 0xc612_0000
        || (u & 0xf000_0000) == 0xf000_0000
}

fn is_forbidden_ipv6(ip: Ipv6Addr) -> bool {
    if ip.is_loopback() || ip.is_multicast() || ip.is_unspecified() {
        return true;
    }
    // Check IPv4-mapped / compatible addresses by their embedded IPv4.
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_forbidden_ipv4(v4);
    }
    if let Some(v4) = ip.to_ipv4() {
        return is_forbidden_ipv4(v4);
    }
    let segments = ip.segments();
    // fc00::/7 (unique local), fe80::/10 (link-local), 2001:db8::/32 (documentation),
    // 100::/64 (discard-only), 2001:0000::/32 (Teredo), 2002::/16 (6to4).
    (segments[0] & 0xfe00) == 0xfc00
        || (segments[0] & 0xffc0) == 0xfe80
        || (segments[0] == 0x2001 && segments[1] == 0x0db8)
        || (segments[0] == 0x0100 && segments[1] == 0 && segments[2] == 0 && segments[3] == 0)
        || (segments[0] == 0x2001 && segments[1] == 0x0000)
        || segments[0] == 0x2002
}

fn parse_integer_ip(host: &str) -> Option<IpAddr> {
    let cleaned = host.strip_suffix('.').unwrap_or(host);
    // Hex integer `0x7f000001`.
    if let Some(hex) = cleaned
        .strip_prefix("0x")
        .or_else(|| cleaned.strip_prefix("0X"))
    {
        if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            if let Ok(value) = u32::from_str_radix(hex, 16) {
                return Some(IpAddr::V4(Ipv4Addr::from(value)));
            }
        }
    }
    // Dotted quad with hex/octal parts, e.g. `0x7f.0.0.1` or `0177.0.0.1`.
    if cleaned.contains('.') {
        let parts: Vec<&str> = cleaned.split('.').collect();
        if parts.len() == 4 {
            let mut octets = [0u8; 4];
            for (idx, part) in parts.iter().enumerate() {
                if part.is_empty() {
                    return None;
                }
                let parsed =
                    if let Some(h) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
                        u32::from_str_radix(h, 16).ok()
                    } else if part.len() > 1
                        && part.starts_with('0')
                        && part.bytes().all(|b| (b'0'..=b'7').contains(&b))
                    {
                        u32::from_str_radix(part, 8).ok()
                    } else {
                        part.parse::<u32>().ok()
                    }?;
                if parsed > 255 {
                    return None;
                }
                octets[idx] = parsed as u8;
            }
            return Some(IpAddr::V4(Ipv4Addr::from(octets)));
        }
        // Fewer than 4 dotted components (`127.1` = 127.0.0.1) — let DNS handle or reject numeric below.
    }
    // Pure decimal (`2130706433`) or octal (`017700000001`).
    if cleaned.bytes().all(|b| b.is_ascii_digit()) {
        let parsed = if cleaned.len() > 1 && cleaned.starts_with('0') {
            u32::from_str_radix(cleaned, 8).ok()
        } else {
            cleaned.parse::<u32>().ok()
        };
        if let Some(value) = parsed {
            return Some(IpAddr::V4(Ipv4Addr::from(value)));
        }
    }
    None
}

fn validate_host_port(host: &str, port: u16) -> Result<(), String> {
    let host_lower = host.to_ascii_lowercase();
    if host_lower == "localhost"
        || host_lower == "localhost.localdomain"
        || host_lower.ends_with(".local")
    {
        return Err("Localhost / private network URLs are not allowed.".to_string());
    }

    // Direct IP literal (strip IPv6 brackets that `Url::host_str` may include).
    let unbracketed = host_lower
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&host_lower);
    let literal_ip = unbracketed
        .parse::<IpAddr>()
        .ok()
        .or_else(|| parse_integer_ip(unbracketed));
    if let Some(ip) = literal_ip {
        if is_forbidden_ip(ip) {
            return Err(format!("Refusing to fetch non-public IP address ({ip})."));
        }
        return Ok(());
    }

    // Hostname: resolve via DNS and verify EVERY resolved address is public.
    let addrs: Vec<SocketAddr> = (unbracketed, port)
        .to_socket_addrs()
        .map_err(|err| format!("Unable to resolve host '{unbracketed}': {err}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "Unable to resolve host '{unbracketed}': no addresses found"
        ));
    }
    for addr in addrs {
        if is_forbidden_ip(addr.ip()) {
            return Err(format!(
                "Refusing to fetch non-public IP address ({}).",
                addr.ip()
            ));
        }
    }
    Ok(())
}

/// Validate URL scheme and block private/loopback/link-local/reserved addresses (DNS-resolved).
pub fn validate_public_url(url: &str) -> Result<String, String> {
    let cleaned = url.trim();
    let parsed = reqwest::Url::parse(cleaned).map_err(|_| {
        "URL must start with http:// or https:// and include a valid hostname.".to_string()
    })?;
    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        return Err(
            "URL must start with http:// or https:// and include a valid hostname.".to_string(),
        );
    }
    let host = parsed.host_str().filter(|h| !h.is_empty()).ok_or_else(|| {
        "URL must start with http:// or https:// and include a valid hostname.".to_string()
    })?;
    let port = parsed
        .port_or_known_default()
        .unwrap_or(if parsed.scheme() == "https" { 443 } else { 80 });
    validate_host_port(host, port)?;
    Ok(cleaned.to_string())
}

/// Fetch and extract `(title, text)` from a public URL.
pub async fn fetch_url_content(url: &str) -> Result<(String, String), String> {
    fetch_url_inner(url, false).await
}

/// Internal fetcher; `allow_private_for_test = true` skips SSRF IP blocking (hermetic tests only).
pub async fn fetch_url_inner(
    url: &str,
    allow_private_for_test: bool,
) -> Result<(String, String), String> {
    let first_url = url.trim().to_string();
    if !allow_private_for_test {
        let check = first_url.clone();
        tokio::task::spawn_blocking(move || validate_public_url(&check))
            .await
            .map_err(|err| format!("URL validation failed: {err}"))??;
    }

    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(15))
        .user_agent(USER_AGENT)
        .build()
        .map_err(|err| format!("Unable to build HTTP client: {err}"))?;

    let mut current =
        reqwest::Url::parse(&first_url).map_err(|err| format!("Invalid URL: {err}"))?;
    let mut redirects = 0usize;

    loop {
        if !allow_private_for_test && redirects > 0 {
            let hop = current.to_string();
            tokio::task::spawn_blocking(move || validate_public_url(&hop))
                .await
                .map_err(|err| format!("Redirect URL validation failed: {err}"))??;
        }

        let response = client
            .get(current.clone())
            .send()
            .await
            .map_err(|err| format!("Failed to fetch URL: {err}"))?;
        let status = response.status();
        if matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308) {
            redirects += 1;
            if redirects > MAX_REDIRECTS {
                return Err(format!("Too many redirects (max {MAX_REDIRECTS})."));
            }
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .ok_or_else(|| "Redirect response missing Location header.".to_string())?;
            current = current
                .join(location)
                .map_err(|err| format!("Invalid redirect Location '{location}': {err}"))?;
            continue;
        }
        if !status.is_success() {
            return Err(format!("Failed to fetch URL (HTTP {status})."));
        }

        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_string();
        // Re-validate the final host (matches Python's post-redirect `_validate_public_url`).
        if !allow_private_for_test {
            let final_url = response.url().to_string();
            tokio::task::spawn_blocking(move || validate_public_url(&final_url))
                .await
                .map_err(|err| format!("Final URL validation failed: {err}"))??;
        }

        let mut raw: Vec<u8> = Vec::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|err| format!("Error reading response body: {err}"))?;
            let remaining = MAX_URL_BYTES.saturating_sub(raw.len());
            if remaining == 0 {
                break;
            }
            let take = chunk.len().min(remaining);
            raw.extend_from_slice(&chunk[..take]);
            if raw.len() >= MAX_URL_BYTES {
                break;
            }
        }
        let fallback_host = current
            .host_str()
            .unwrap_or("web_page")
            .trim_matches(['[', ']'])
            .to_string();
        return extract_readable_text(&fallback_host, &content_type, &raw);
    }
}

fn extract_charset(content_type: &str) -> Option<String> {
    for part in content_type.split(';').skip(1) {
        let part = part.trim();
        if let Some((key, value)) = part.split_once('=') {
            if key.trim().eq_ignore_ascii_case("charset") {
                let cleaned = value.trim().trim_matches('"').trim_matches('\'').trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_ascii_lowercase());
                }
            }
        }
    }
    None
}

fn regex_replace_all(pattern: &str, input: &str, replacement: &str) -> String {
    regex::Regex::new(pattern)
        .map(|re| re.replace_all(input, replacement).into_owned())
        .unwrap_or_else(|_| input.to_string())
}

/// Extract `(title, text)` from plain text, Markdown or HTML bytes.
pub fn extract_readable_text(
    fallback_host: &str,
    content_type: &str,
    raw: &[u8],
) -> Result<(String, String), String> {
    let ct_lower = content_type.to_ascii_lowercase();
    let charset = extract_charset(&ct_lower);
    let html = decode_with_charset(raw, charset.as_deref());

    if ct_lower.contains("text/plain") || ct_lower.contains("text/markdown") {
        let text = html.trim().to_string();
        if text.is_empty() {
            return Err("Fetched page contained no readable text.".to_string());
        }
        return Ok((fallback_host.to_string(), text));
    }

    let title = regex::Regex::new(r"(?is)<title[^>]*>(.*?)</title>")
        .ok()
        .and_then(|re| {
            re.captures(&html)
                .and_then(|c| c.get(1))
                .map(|m| m.as_str())
        })
        .map(|t| html_escape::decode_html_entities(t).trim().to_string())
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| fallback_host.to_string());

    let mut cleaned = html.clone();
    // Remove comments first.
    cleaned = regex_replace_all(r"(?s)<!--.*?-->", &cleaned, " ");
    for tag in [
        "script", "style", "noscript", "nav", "footer", "header", "title",
    ] {
        let pattern = format!(r"(?is)<{tag}\b[^>]*>.*?</{tag}\s*>");
        cleaned = regex_replace_all(&pattern, &cleaned, "\n");
    }
    // Block-level closing/opening tags become line breaks so paragraphs stay separate.
    for tag in [
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    ] {
        let pattern = format!(r"(?i)</?{tag}\b[^>]*>");
        cleaned = regex_replace_all(&pattern, &cleaned, "\n");
    }
    cleaned = regex_replace_all(r"(?s)<[^>]+>", &cleaned, " ");
    cleaned = html_escape::decode_html_entities(&cleaned).into_owned();

    let lines: Vec<String> = cleaned
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|line| !line.is_empty())
        .collect();
    let extracted = lines.join("\n");
    if extracted.trim().is_empty() {
        return Err("Unable to extract readable text from the provided URL.".to_string());
    }
    Ok((title, extracted))
}

pub(crate) fn url_slug(title: &str) -> String {
    let slug: String = title
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = slug.trim_matches('_');
    if trimmed.is_empty() {
        "webpage".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Parse chunk sizes the way Python endpoints do (positive integers separated by commas).
/// Returns `No valid chunk_sizes provided.` when none are valid, matching Python `api.py`.
pub(crate) fn parse_python_chunk_sizes(raw: &str) -> ApiResult<Vec<usize>> {
    let sizes: Vec<usize> = raw
        .split(',')
        .filter_map(|part| {
            let trimmed = part.trim();
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            trimmed.parse::<usize>().ok().filter(|n| *n > 0)
        })
        .collect();
    if sizes.is_empty() {
        return Err(ApiError::unprocessable("No valid chunk_sizes provided."));
    }
    // Deduplicate preserving order (also validate the 1..=10000 bounds when parse_chunk_sizes agrees).
    let mut deduped = Vec::new();
    for size in sizes {
        if !deduped.contains(&size) {
            deduped.push(size);
        }
    }
    Ok(deduped)
}

/// Testable core of `/api/build-url` with injected fetcher and graph builder.
#[allow(clippy::too_many_arguments)]
pub async fn build_url_with_hooks(
    state: &Arc<AppState>,
    tenant_id: &str,
    url: &str,
    chunk_sizes_raw: &str,
    use_bm25: bool,
    also_build_graph: bool,
    fetcher: FetchFn,
    graph_builder: GraphBuildFn,
) -> ApiResult<Value> {
    let chunk_sizes = if chunk_sizes_raw.split(',').all(|p| {
        let p = p.trim();
        !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit())
    }) {
        match parse_chunk_sizes(chunk_sizes_raw) {
            Ok(sizes) => sizes,
            Err(_) => parse_python_chunk_sizes(chunk_sizes_raw)?,
        }
    } else {
        parse_python_chunk_sizes(chunk_sizes_raw)?
    };
    check_build_rate_limit(state, tenant_id)?;

    let (title, extracted_text) = fetcher(url.to_string())
        .await
        .map_err(ApiError::bad_request)?;

    let safe_slug = url_slug(&title);
    let file_name = format!("{safe_slug}.txt");
    let content = format!("# {title}\nSource: {url}\n\n{extracted_text}");
    let bytes = content.into_bytes();

    // Python generates Q2Q questions by default; if LLM isn't configured skip generation
    // gracefully rather than failing a URL build (question generation is optional).
    let generate_questions = state.llm.is_configured();
    let result = crate::ingest_pipeline::ingest_files(
        state,
        tenant_id,
        vec![IngestFile {
            name: file_name.clone(),
            bytes,
        }],
        chunk_sizes,
        use_bm25,
        generate_questions,
    )
    .await?;

    let status = result
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("ok")
        .to_string();
    let mut detail = result;
    if let Some(obj) = detail.as_object_mut() {
        obj.insert("title".to_string(), Value::String(title.clone()));
        obj.insert("url".to_string(), Value::String(url.to_string()));
    }

    if also_build_graph {
        let graph_source = format!("{tenant_id}:{file_name}");
        let call = graph_builder(
            Arc::clone(state),
            tenant_id.to_string(),
            extracted_text.clone(),
            graph_source,
            4000,
        );
        match call.await {
            Ok(gres) => {
                if let Some(obj) = detail.as_object_mut() {
                    obj.insert(
                        "graph".to_string(),
                        json!({
                            "unique_entities": gres.unique_entities,
                            "unique_relations": gres.unique_relations,
                            "ontology": format!("{}@{}", gres.ontology_name, gres.ontology_version),
                        }),
                    );
                }
            }
            Err(err) => {
                tracing::warn!(
                    tenant = tenant_id,
                    "graph build after URL ingest failed (failing open)"
                );
                if let Some(obj) = detail.as_object_mut() {
                    // Sanitize error: do not leak internal hosts/credentials in error strings.
                    let sanitized = sanitize_graph_error(&err.to_string());
                    obj.insert("graph_error".to_string(), Value::String(sanitized));
                }
            }
        }
    }

    Ok(json!({
        "status": status,
        "detail": detail,
    }))
}

fn sanitize_graph_error(raw: &str) -> String {
    let cleaned = regex_replace_all(r"[A-Za-z]+://\S+", raw, "<redacted-url>");
    cleaned.chars().take(240).collect()
}

/// `POST /api/build-url` handler.
pub async fn build_url_endpoint(
    state: axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    match build_url_endpoint_inner(state.0, req).await {
        Ok(value) => (StatusCode::OK, Json(value)).into_response(),
        Err(error) => error.into_response(),
    }
}

async fn build_url_endpoint_inner(
    state: Arc<AppState>,
    req: axum::extract::Request,
) -> ApiResult<Value> {
    let principal = crate::http::principal_from_extensions(req.extensions())?;
    let ct = req
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if !ct
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("application/json")
    {
        return Err(ApiError::unsupported_media_type(
            "Expected request with `Content-Type: application/json`",
        ));
    }
    let (_parts, body) = req.into_parts();
    let bytes = axum::body::to_bytes(body, 1024 * 1024)
        .await
        .map_err(|_| ApiError::bad_request("Failed to read the request body"))?;
    let payload: UrlBuildRequest = serde_json::from_slice(&bytes).map_err(|err| {
        if err.is_syntax() || err.is_eof() {
            ApiError::bad_request(format!("Failed to parse the request body as JSON: {err}"))
        } else {
            ApiError::unprocessable(format!("Invalid request body: {err}"))
        }
    })?;

    if payload.url.chars().count() < 8 || payload.url.chars().count() > 2048 {
        return Err(ApiError::unprocessable(
            "url must be between 8 and 2048 characters.",
        ));
    }
    // Python UrlBuildRequest default use_bm25 = true, chunk_sizes = "1000", also_build_graph = false.
    build_url_with_hooks(
        &state,
        &principal.tenant_id,
        &payload.url,
        &payload.chunk_sizes,
        payload.use_bm25,
        payload.also_build_graph,
        default_fetcher(),
        default_graph_builder(),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_rejects_private_local_and_non_http() {
        for bad in [
            "http://127.0.0.1:8000/secret",
            "http://localhost/admin",
            "http://localhost.localdomain/",
            "http://foo.local/",
            "http://169.254.169.254/latest/meta-data/",
            "ftp://example.com/file.txt",
            "http://[::1]/",
            "http://10.0.0.1/",
            "http://192.168.1.1/",
            "http://172.16.5.4/",
            "http://0.0.0.0/",
            "http://[::]/",
            "http://[fc00::1]/",
            "http://[fe80::1]/",
            "http://100.64.1.2/",
            "http://192.0.2.1/",
            "http://198.51.100.5/",
            "http://203.0.113.9/",
            "http://198.18.1.1/",
            "http://224.0.0.1/",
            "http://2130706433/",
            "http://0x7f000001/",
            "http://017700000001/",
            "http://[::ffff:127.0.0.1]/",
            "file:///etc/passwd",
            "not a url",
        ] {
            assert!(
                validate_public_url(bad).is_err(),
                "{bad} should be rejected"
            );
        }
    }

    #[test]
    fn ssrf_accepts_public_ip_literals_without_dns() {
        for ok in [
            "http://93.184.216.34/page",
            "https://1.1.1.1/dns",
            "http://8.8.8.8/",
        ] {
            assert!(validate_public_url(ok).is_ok(), "{ok} should be accepted");
        }
    }

    #[test]
    fn html_extraction_strips_scripts_nav_and_decodes_entities() {
        let html = br#"<html><head><title>My &amp; Title</title><style>body{color:red}</style><script>alert(1)</script></head>
        <body><header>Top nav</header><nav>Menu</nav><h1>Heading</h1><p>Hello   world &amp; friends</p>
        <!-- secret comment --><footer>Footer stuff</footer></body></html>"#;
        let (title, text) =
            extract_readable_text("fallback.example", "text/html; charset=utf-8", html).unwrap();
        assert_eq!(title, "My & Title");
        assert!(text.contains("Heading"));
        assert!(text.contains("Hello world & friends"));
        assert!(!text.contains("alert(1)"));
        assert!(!text.contains("Top nav"));
        assert!(!text.contains("Menu"));
        assert!(!text.contains("Footer stuff"));
        assert!(!text.contains("secret comment"));
    }

    #[test]
    fn plain_text_and_empty_html_handling() {
        let (title, text) = extract_readable_text(
            "example.com",
            "text/plain; charset=utf-8",
            b"  hello world \n",
        )
        .unwrap();
        assert_eq!(title, "example.com");
        assert_eq!(text, "hello world");
        assert!(extract_readable_text("h", "text/plain", b"   ").is_err());
        assert!(extract_readable_text("h", "text/html", b"<script>x()</script>").is_err());
    }

    #[test]
    fn slugs_match_python_rules() {
        assert_eq!(url_slug("Hello, World!"), "Hello__World");
        assert_eq!(url_slug("模块与架构"), "模块与架构");
        assert_eq!(url_slug("!!!"), "webpage");
        assert_eq!(url_slug(&"a".repeat(100)).chars().count(), 48);
    }
}
