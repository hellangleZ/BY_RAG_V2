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
    // Check IPv4-mapped (`::ffff:a.b.c.d`) addresses by their embedded IPv4.
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_forbidden_ipv4(v4);
    }
    if let Some(v4) = ip.to_ipv4() {
        return is_forbidden_ipv4(v4);
    }
    let segments = ip.segments();
    // IPv4-translated IPv6 (`::ffff:0:a.b.c.d` = `::ffff:0:0/96`) and NAT64
    // (`64:ff9b::/96`) carry an embedded IPv4 in the trailing 32 bits; both are
    // IANA-reserved prefixes (Python `is_reserved == True`) and MUST be rejected
    // outright — embedded 127.0.0.1/169.254.169.254 would otherwise bypass checks.
    if segments[0..5] == [0, 0, 0, 0, 0xffff] && segments[5] == 0 {
        return true;
    }
    if segments[0] == 0x0064 && segments[1] == 0xff9b && segments[2..6].iter().all(|&s| s == 0) {
        return true;
    }
    let s0 = segments[0];
    let s1 = segments[1];
    // fc00::/7 (unique local), fe80::/10 (link-local), fec0::/10 (site-local, deprecated).
    if (s0 & 0xfe00) == 0xfc00 || (s0 & 0xffc0) == 0xfe80 || (s0 & 0xffc0) == 0xfec0 {
        return true;
    }
    // 2002::/16 (6to4 — carries an IPv4 in segments 1..2, never a safe direct peer).
    if s0 == 0x2002 {
        return true;
    }
    // Outside 2000::/3 (`2000::` .. `3fff:ffff:...`): `::/8`, `100::/8` (incl. discard-only
    // `100::/64` and IPv4-compatible `::a.b.c.d`), `200::/7`, `400::/6`, `800::/5`,
    // `1000::/4`, `4000::/3`, etc. — all `is_reserved` / `is_private` in Python.
    if !(0x2000..0x4000).contains(&s0) {
        return true;
    }
    // 2001::/23 reserved (IANA protocol assignments, Teredo `2001:0::/32`, benchmarking
    // `2001:2::/48`, etc.) with Python's narrow public exceptions carved out.
    if s0 == 0x2001 && s1 <= 0x01ff {
        let allowed_exception = (s1 == 0x0001
            && segments[2..7].iter().all(|&s| s == 0)
            && (segments[7] == 1 || segments[7] == 2))
            || s1 == 0x0003
            || (s1 == 0x0004 && segments[2] == 0x0112)
            || (s1 & 0xfff0) == 0x0020
            || (s1 & 0xfff0) == 0x0030;
        if !allowed_exception {
            return true;
        }
    }
    // 2001:db8::/32 (documentation).
    if s0 == 0x2001 && s1 == 0x0db8 {
        return true;
    }
    // 3fff::/20 (documentation, Python 3.12+ `is_private`).
    if (s0 & 0xfff0) == 0x3ff0 {
        return true;
    }
    false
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

fn validate_host(host: &str) -> Result<(), String> {
    // Strip trailing DNS root dot(s) ("localhost.", "foo.local.", "127.0.0.1.") before matching.
    let host = host.trim_end_matches('.');
    let host_lower = host.to_ascii_lowercase();
    if host_lower == "localhost"
        || host_lower == "localhost.localdomain"
        || host_lower.ends_with(".local")
    {
        return Err("Localhost / private network URLs are not allowed.".to_string());
    }
    Ok(())
}

fn unbracket_host(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host)
}

fn resolve_public_addrs(host: &str, port: u16) -> Result<Vec<SocketAddr>, String> {
    validate_host(host)?;
    let unbracketed = unbracket_host(host);
    let addrs: Vec<SocketAddr> = (unbracketed, port)
        .to_socket_addrs()
        .map_err(|err| format!("Unable to resolve host '{unbracketed}': {err}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "Unable to resolve host '{unbracketed}': no addresses found"
        ));
    }
    for addr in &addrs {
        if is_forbidden_ip(addr.ip()) {
            return Err(format!(
                "Refusing to fetch non-public IP address ({}).",
                addr.ip()
            ));
        }
    }
    Ok(addrs)
}

fn validate_host_port(host: &str, port: u16) -> Result<(), String> {
    validate_host(host)?;
    // Direct IP literal (strip IPv6 brackets that `Url::host_str` may include).
    let host_lower = host.to_ascii_lowercase();
    let unbracketed = unbracket_host(&host_lower);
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
    resolve_public_addrs(host, port).map(|_| ())
}

/// Custom reqwest DNS resolver that validates every resolved IP is public and
/// returns only those vetted `SocketAddr`s to the connector (no second unchecked
/// resolution, so a short-TTL DNS rebinding cannot swap in `127.0.0.1` at connect).
#[derive(Debug)]
struct PublicOnlyResolver;

impl reqwest::dns::Resolve for PublicOnlyResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let addrs = tokio::task::spawn_blocking(move || resolve_public_addrs(&host, 0))
                .await
                .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> {
                    Box::new(std::io::Error::other(format!(
                        "resolver task failed: {err}"
                    )))
                })?
                .map_err(|err| -> Box<dyn std::error::Error + Send + Sync> {
                    Box::new(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        err,
                    ))
                })?;
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

fn fetch_client_cache() -> &'static std::sync::Mutex<std::collections::HashMap<(u64, u64, bool), reqwest::Client>> {
    static CLIENTS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(u64, u64, bool), reqwest::Client>>> =
        std::sync::OnceLock::new();
    CLIENTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn build_fetch_client(allow_private_for_test: bool) -> Result<reqwest::Client, String> {
    let key = (15_000u64, 15_000u64, allow_private_for_test);
    if let Some(client) = fetch_client_cache().lock().ok().and_then(|m| m.get(&key).cloned()) {
        return Ok(client);
    }
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(15))
        .user_agent(USER_AGENT)
        // Never honor ambient HTTP_PROXY / HTTPS_PROXY / ALL_PROXY, which could
        // forward requests (including redirects) to internal targets unchecked.
        .no_proxy();
    if !allow_private_for_test {
        builder = builder.dns_resolver(Arc::new(PublicOnlyResolver));
    }
    let client = builder
        .build()
        .map_err(|err| format!("Unable to build HTTP client: {err}"))?;
    if let Ok(mut m) = fetch_client_cache().lock() {
        m.entry(key).or_insert_with(|| client.clone());
    }
    Ok(client)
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

    let client = build_fetch_client(allow_private_for_test)?;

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
        // TOCTOU DNS-rebinding guard: verify the actual peer IP we connected to
        // BEFORE reading status/headers/body on every hop (incl. redirects).
        if !allow_private_for_test {
            if let Some(remote) = response.remote_addr() {
                if is_forbidden_ip(remote.ip()) {
                    return Err(format!(
                        "Refusing to fetch from non-public peer IP address ({}).",
                        remote.ip()
                    ));
                }
            }
        }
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

fn regex_cache() -> &'static std::sync::Mutex<std::collections::HashMap<String, regex::Regex>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, regex::Regex>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let mut m = std::collections::HashMap::new();
        // Pre-populate the known HTML extraction patterns so steady-state requests never compile regexes.
        for pat in [
            r"(?is)<title[^>]*>(.*?)</title>",
            r"(?s)<!--.*?-->",
            r"(?is)<script\b[^>]*>.*?</script\s*>",
            r"(?is)<style\b[^>]*>.*?</style\s*>",
            r"(?is)<noscript\b[^>]*>.*?</noscript\s*>",
            r"(?is)<nav\b[^>]*>.*?</nav\s*>",
            r"(?is)<footer\b[^>]*>.*?</footer\s*>",
            r"(?is)<header\b[^>]*>.*?</header\s*>",
            r"(?is)<title\b[^>]*>.*?</title\s*>",
        ] {
            if let Ok(re) = regex::Regex::new(pat) {
                m.insert(pat.to_string(), re);
            }
        }
        std::sync::Mutex::new(m)
    })
}

fn cached_regex(pattern: &str) -> Option<regex::Regex> {
    if let Some(re) = regex_cache()
        .lock()
        .ok()
        .and_then(|m| m.get(pattern).cloned())
    {
        return Some(re);
    }
    let re = regex::Regex::new(pattern).ok()?;
    if let Ok(mut m) = regex_cache().lock() {
        if m.len() < 256 {
            m.insert(pattern.to_string(), re.clone());
        }
    }
    Some(re)
}

fn regex_replace_all(pattern: &str, input: &str, replacement: &str) -> String {
    cached_regex(pattern)
        .map(|re| re.replace_all(input, replacement).into_owned())
        .unwrap_or_else(|| input.to_string())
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

    let title = cached_regex(r"(?is)<title[^>]*>(.*?)</title>")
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
    if raw.chars().count() > 64 {
        return Err(ApiError::unprocessable(
            "chunk_sizes must be at most 64 characters.",
        ));
    }
    crate::chunking::parse_chunk_sizes(raw)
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
    #[test]
    fn trailing_dot_localhost_and_local_domains_are_rejected() {
        for bad in ["http://localhost./", "http://foo.local./", "http://127.0.0.1./admin"] {
            assert!(validate_public_url(bad).is_err(), "{bad}");
        }
    }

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
            "http://[64:ff9b::a9fe:a9fe]/",
            "http://[64:ff9b::7f00:1]/",
            "http://[::ffff:0:7f00:1]/",
            "http://[::ffff:0:a9fe:a9fe]/",
            "http://[::7f00:1]/",
            "http://[::a9fe:a9fe]/",
            "http://[fec0::1]/",
            "http://[2001:2::1]/",
            "http://[2001::1]/",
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
            "http://[2001:4860:4860::8888]/",
            "http://[2001:20::1]/",
        ] {
            assert!(validate_public_url(ok).is_ok(), "{ok} should be accepted");
        }
    }

    #[tokio::test]
    async fn ssrf_nat64_and_translated_ipv6_fail_closed_without_network_leak() {
        for bad in [
            "http://[64:ff9b::a9fe:a9fe]/",
            "http://[64:ff9b::7f00:1]/",
            "http://[::ffff:0:7f00:1]/",
        ] {
            assert!(
                fetch_url_inner(bad, false).await.is_err(),
                "{bad} must fail"
            );
        }
    }

    #[test]
    fn ipv6_forbidden_ranges_match_python_ipaddress_reserved_and_private() {
        let blocked = [
            "::ffff:0:7f00:1",
            "::ffff:0:a9fe:a9fe",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b::7f00:1",
            "::7f00:1",
            "::a9fe:a9fe",
            "2001:2::1",
            "2001:0::1",
            "2001:db8::1",
            "3fff::1",
            "fec0::1",
            "4000::1",
        ];
        for s in blocked {
            let ip: Ipv6Addr = s.parse().unwrap();
            assert!(is_forbidden_ipv6(ip), "{s} should be forbidden");
        }
        let public = ["2001:4860:4860::8888", "2001:20::1", "2606:4700:4700::1111"];
        for s in public {
            let ip: Ipv6Addr = s.parse().unwrap();
            assert!(!is_forbidden_ipv6(ip), "{s} should be public");
        }
    }

    #[test]
    fn parse_python_chunk_sizes_caps_at_3_valid_sizes() {
        assert_eq!(parse_python_chunk_sizes("100,200,50000").unwrap(), vec![100, 200, 50_000]);
        assert_eq!(parse_python_chunk_sizes("100,200,200").unwrap(), vec![100, 200]);
        for bad in ["100,200,300,400", "1", "99", "50001", "abc", "0", "-100", "100.5", "²"] {
            assert_eq!(parse_python_chunk_sizes(bad).unwrap_err().status(), StatusCode::UNPROCESSABLE_ENTITY, "{bad}");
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
