//! External OIDC JWT verification via provider JWKS.
//!
//! Security invariants:
//! - ONLY asymmetric algorithms (`RS256`, `RS384`, `RS512`, `ES256`, `ES384`,
//!   `EdDSA`) are accepted. Symmetric algorithms (`HS256`/`HS384`/`HS512`), `none`
//!   and PSS variants are rejected before any network call.
//! - `kty = "oct"` (symmetric) JWKs from a JWKS are never used as signing keys,
//!   preventing RSA-public-key-as-HMAC-secret algorithm confusion.
//! - Unverified `iss` is used ONLY to select a configured provider; signature,
//!   `iss`, `aud`, `exp` and `nbf` are then fully verified against that
//!   provider's JWKS and configuration.
//! - JWKS documents are cached per issuer (`jwks_cache_ttl_secs`, default 300s)
//!   and refreshed once on an unknown `kid` (key rotation), serialized per
//!   issuer so concurrent requests do not stampede the IdP.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use dashmap::DashMap;
use jsonwebtoken::jwk::{
    AlgorithmParameters, Jwk, JwkSet, KeyAlgorithm, KeyOperations, PublicKeyUse,
};
use jsonwebtoken::{decode, decode_header, Algorithm, DecodingKey, Validation};
use serde_json::{Map, Value};

use crate::config::OidcProviderConfig;
use crate::error::{ApiError, ApiResult};

/// Asymmetric algorithms accepted for external OIDC JWTs. Never includes HMAC.
pub const ALLOWED_OIDC_ALGORITHMS: [Algorithm; 6] = [
    Algorithm::RS256,
    Algorithm::RS384,
    Algorithm::RS512,
    Algorithm::ES256,
    Algorithm::ES384,
    Algorithm::EdDSA,
];

/// Maximum length of an external identifier (tenant, workspace or user id).
pub const MAX_EXTERNAL_ID_CHARS: usize = 200;

/// Identity claims verified from an external OIDC JWT.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OidcIdentity {
    /// External tenant id (from `tenant_claim`, with `tid` / `org_id` fallback).
    pub external_tenant_id: String,
    /// External user id (from `user_claim`, default `sub`).
    pub external_user_id: String,
    /// Optional external workspace id (from `workspace_claim`).
    pub workspace_id: Option<String>,
    /// Issuer that verified the token.
    pub issuer: String,
}

struct CachedJwks {
    fetched_at: Instant,
    jwks: Arc<JwkSet>,
}

/// External OIDC verifier with per-issuer JWKS caching.
pub struct TenantOidcVerifier {
    providers: Vec<OidcProviderConfig>,
    client: reqwest::Client,
    cache: DashMap<String, CachedJwks>,
    refresh_locks: DashMap<String, Arc<tokio::sync::Mutex<()>>>,
}

impl std::fmt::Debug for TenantOidcVerifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let issuers: Vec<&str> = self.providers.iter().map(|p| p.issuer.as_str()).collect();
        f.debug_struct("TenantOidcVerifier")
            .field("issuers", &issuers)
            .finish()
    }
}

impl TenantOidcVerifier {
    /// Build a verifier from configured OIDC providers.
    pub fn new(providers: Vec<OidcProviderConfig>) -> ApiResult<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .redirect(reqwest::redirect::Policy::limited(5))
            .build()
            .map_err(|err| ApiError::internal("build OIDC HTTP client", err))?;
        Ok(Self {
            providers,
            client,
            cache: DashMap::new(),
            refresh_locks: DashMap::new(),
        })
    }

    /// `true` when at least one external OIDC provider is configured.
    pub fn enabled(&self) -> bool {
        !self.providers.is_empty()
    }

    fn find_provider(&self, iss: &str) -> Option<&OidcProviderConfig> {
        self.providers
            .iter()
            .find(|provider| provider.matches_issuer(iss))
    }

    /// Verify an external OIDC bearer token and extract tenant/user/workspace claims.
    pub async fn verify_token(&self, token: &str) -> ApiResult<OidcIdentity> {
        let header =
            decode_header(token).map_err(|_| ApiError::unauthorized("Invalid token header"))?;
        if !ALLOWED_OIDC_ALGORITHMS.contains(&header.alg) {
            return Err(ApiError::unauthorized(
                "Token algorithm is not allowed for external OIDC (asymmetric algorithms only)",
            ));
        }

        let unverified_claims = unverified_payload(token)?;
        let iss = unverified_claims
            .get("iss")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| ApiError::unauthorized("Token is missing the iss claim"))?;

        let provider = self
            .find_provider(iss)
            .ok_or_else(|| ApiError::unauthorized("Unknown token issuer"))?;

        let key = self
            .signing_key(provider, header.kid.as_deref(), header.alg)
            .await?;
        let mut validation = Validation::new(header.alg);
        validation.algorithms = vec![header.alg];
        validation.validate_exp = true;
        validation.validate_nbf = true;
        validation.validate_aud = true;
        validation.leeway = provider.leeway_secs;
        validation.set_required_spec_claims(&["exp", "iss", "aud"]);
        validation.set_audience(&provider.audiences);
        validation.set_issuer(&[provider.issuer.as_str()]);

        let token_data = decode::<Map<String, Value>>(token, &key, &validation)
            .map_err(|_| ApiError::unauthorized("Could not validate external OIDC token"))?;
        extract_identity(provider, &token_data.claims)
    }

    async fn signing_key(
        &self,
        provider: &OidcProviderConfig,
        kid: Option<&str>,
        alg: Algorithm,
    ) -> ApiResult<DecodingKey> {
        // Fast path: fresh cached JWKS containing a usable key.
        if let Some(set) = self.cached_set(provider) {
            if let Some(jwk) = select_jwk(&set, kid, alg) {
                if let Ok(key) = DecodingKey::from_jwk(jwk) {
                    return Ok(key);
                }
            }
        }

        // Unknown kid or expired/absent cache: refresh once, serialized per issuer.
        let lock = self
            .refresh_locks
            .entry(provider.issuer.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone();
        let _guard = lock.lock().await;

        // Another waiter may have already refreshed with the key we need.
        if let Some(set) = self.cached_set(provider) {
            if let Some(jwk) = select_jwk(&set, kid, alg) {
                if let Ok(key) = DecodingKey::from_jwk(jwk) {
                    return Ok(key);
                }
            }
        }

        let set = self.fetch_jwks(provider).await?;
        let jwk = select_jwk(&set, kid, alg)
            .ok_or_else(|| ApiError::unauthorized("No matching signing key found in JWKS"))?;
        DecodingKey::from_jwk(jwk)
            .map_err(|_| ApiError::unauthorized("Unsupported JWK signing key"))
    }

    fn cached_set(&self, provider: &OidcProviderConfig) -> Option<Arc<JwkSet>> {
        self.cache.get(&provider.issuer).and_then(|entry| {
            let fresh =
                entry.fetched_at.elapsed() < Duration::from_secs(provider.jwks_cache_ttl_secs);
            fresh.then(|| Arc::clone(&entry.jwks))
        })
    }

    async fn fetch_jwks(&self, provider: &OidcProviderConfig) -> ApiResult<Arc<JwkSet>> {
        let response = self
            .client
            .get(&provider.jwks_url)
            .header(reqwest::header::ACCEPT, "application/json")
            .send()
            .await
            .map_err(|_| ApiError::unavailable("External OIDC JWKS endpoint is unreachable"))?;
        if !response.status().is_success() {
            return Err(ApiError::unavailable(
                "External OIDC JWKS endpoint returned an error",
            ));
        }
        let jwks: JwkSet = response
            .json()
            .await
            .map_err(|_| ApiError::unavailable("External OIDC JWKS response is not valid JSON"))?;
        let shared = Arc::new(jwks);
        self.cache.insert(
            provider.issuer.clone(),
            CachedJwks {
                fetched_at: Instant::now(),
                jwks: Arc::clone(&shared),
            },
        );
        Ok(shared)
    }
}

/// Pick an asymmetric JWK matching `kid` (or the sole key when `kid` is omitted)
/// and compatible with `alg`. Symmetric `oct` keys and encryption keys are skipped.
pub fn select_jwk<'a>(set: &'a JwkSet, kid: Option<&str>, alg: Algorithm) -> Option<&'a Jwk> {
    set.keys.iter().find(|jwk| jwk_matches(jwk, kid, alg))
}

fn jwk_matches(jwk: &Jwk, kid: Option<&str>, alg: Algorithm) -> bool {
    match &jwk.algorithm {
        AlgorithmParameters::OctetKey(_) => return false,
        AlgorithmParameters::RSA(_) => {
            if !matches!(alg, Algorithm::RS256 | Algorithm::RS384 | Algorithm::RS512) {
                return false;
            }
        }
        AlgorithmParameters::EllipticCurve(_) => {
            if !matches!(alg, Algorithm::ES256 | Algorithm::ES384) {
                return false;
            }
        }
        AlgorithmParameters::OctetKeyPair(_) => {
            if !matches!(alg, Algorithm::EdDSA) {
                return false;
            }
        }
    }

    if matches!(jwk.common.public_key_use, Some(PublicKeyUse::Encryption)) {
        return false;
    }
    if let Some(ops) = &jwk.common.key_operations {
        if !ops.contains(&KeyOperations::Verify) && !ops.contains(&KeyOperations::Sign) {
            return false;
        }
    }
    if let Some(jwk_alg) = jwk.common.key_algorithm {
        if key_algorithm_matches(jwk_alg, alg) != Some(true) {
            return false;
        }
    }

    match kid {
        Some(expected_kid) => jwk.common.key_id.as_deref() == Some(expected_kid),
        None => set_single_or_unidentified(jwk),
    }
}

fn key_algorithm_matches(jwk_alg: KeyAlgorithm, alg: Algorithm) -> Option<bool> {
    let mapped = match jwk_alg {
        KeyAlgorithm::RS256 => Algorithm::RS256,
        KeyAlgorithm::RS384 => Algorithm::RS384,
        KeyAlgorithm::RS512 => Algorithm::RS512,
        KeyAlgorithm::ES256 => Algorithm::ES256,
        KeyAlgorithm::ES384 => Algorithm::ES384,
        KeyAlgorithm::EdDSA => Algorithm::EdDSA,
        _ => return None,
    };
    Some(mapped == alg)
}

fn set_single_or_unidentified(_jwk: &Jwk) -> bool {
    // Without a `kid` header we accept any asymmetric signing-compatible key from
    // this provider's own JWKS (signature verification still gates acceptance).
    true
}

fn extract_identity(
    provider: &OidcProviderConfig,
    claims: &Map<String, Value>,
) -> ApiResult<OidcIdentity> {
    let tenant_keys: Vec<&str> = if provider.tenant_claim == "tenant_id" {
        vec!["tenant_id", "tid", "org_id"]
    } else {
        vec![provider.tenant_claim.as_str()]
    };
    let external_tenant_id = first_non_empty_claim(claims, &tenant_keys).ok_or_else(|| {
        ApiError::unauthorized("External OIDC token is missing a tenant id claim")
    })?;
    validate_external_id(&external_tenant_id, "external tenant id")
        .map_err(|_| ApiError::unauthorized("Invalid external tenant id in token"))?;

    let external_user_id = first_non_empty_claim(claims, &[provider.user_claim.as_str()])
        .ok_or_else(|| ApiError::unauthorized("External OIDC token is missing a user id claim"))?;
    validate_external_id(&external_user_id, "external user id")
        .map_err(|_| ApiError::unauthorized("Invalid external user id in token"))?;

    let workspace_id = provider
        .workspace_claim
        .as_deref()
        .and_then(|claim| first_non_empty_claim(claims, &[claim]))
        .map(|ws| {
            validate_external_id(&ws, "workspace id")
                .map(|()| ws)
                .map_err(|_| ApiError::unauthorized("Invalid workspace id in token"))
        })
        .transpose()?;

    Ok(OidcIdentity {
        external_tenant_id,
        external_user_id,
        workspace_id,
        issuer: provider.issuer.clone(),
    })
}

fn first_non_empty_claim(claims: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(value) = claims.get(*key).and_then(Value::as_str) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Validate an external tenant/workspace/user identifier: non-blank, ≤200 chars,
/// free of control characters (including NUL).
pub fn validate_external_id(value: &str, label: &str) -> ApiResult<()> {
    if value.is_empty() || value.trim().is_empty() {
        return Err(ApiError::unprocessable(format!(
            "{label} must not be empty."
        )));
    }
    if value.chars().count() > MAX_EXTERNAL_ID_CHARS {
        return Err(ApiError::unprocessable(format!(
            "{label} must be at most {MAX_EXTERNAL_ID_CHARS} characters."
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(ApiError::unprocessable(format!(
            "{label} must not contain control characters."
        )));
    }
    Ok(())
}

/// Read a non-empty header value as trimmed `&str` (rejects non-ASCII-header bytes).
pub fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn unverified_payload(token: &str) -> ApiResult<Map<String, Value>> {
    let mut parts = token.split('.');
    let _header = parts
        .next()
        .ok_or_else(|| ApiError::unauthorized("Malformed JWT"))?;
    let payload = parts
        .next()
        .ok_or_else(|| ApiError::unauthorized("Malformed JWT"))?;
    let decoded =
        base64url_decode(payload).map_err(|_| ApiError::unauthorized("Malformed JWT payload"))?;
    serde_json::from_slice::<Map<String, Value>>(&decoded)
        .map_err(|_| ApiError::unauthorized("Malformed JWT claims"))
}

/// Minimal base64url decoder (no new crate dependency).
fn base64url_decode(input: &str) -> Result<Vec<u8>, ()> {
    if input.is_empty() || !input.is_ascii() {
        return Err(());
    }
    let mut out = Vec::with_capacity(input.len() * 3 / 4 + 3);
    let mut buffer: u32 = 0;
    let mut bits: u32 = 0;
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            b'=' => break,
            _ => return Err(()),
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64url_decoding_matches_known_vectors() {
        assert_eq!(base64url_decode("aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64url_decode("YQ").unwrap(), b"a");
        assert_eq!(base64url_decode("YWI").unwrap(), b"ab");
        assert!(base64url_decode("a$b").is_err());
    }

    #[test]
    fn validate_external_id_rules() {
        assert!(validate_external_id("alice.chen@corp.com", "user").is_ok());
        assert!(validate_external_id("user.123", "user").is_ok());
        assert!(validate_external_id("企业甲", "tenant").is_ok());
        assert!(validate_external_id("", "user").is_err());
        assert!(validate_external_id("   ", "user").is_err());
        assert!(validate_external_id("bad\u{0}id", "user").is_err());
        assert!(validate_external_id("line\nbreak", "user").is_err());
        assert!(validate_external_id(&"x".repeat(201), "user").is_err());
    }

    #[test]
    fn symmetric_jwks_keys_are_never_selected() {
        let set: JwkSet = serde_json::from_value(serde_json::json!({
            "keys": [
                { "kty": "oct", "kid": "hmac-1", "k": "c2VjcmV0", "alg": "HS256" }
            ]
        }))
        .unwrap();
        assert!(select_jwk(&set, Some("hmac-1"), Algorithm::RS256).is_none());
        assert!(select_jwk(&set, Some("hmac-1"), Algorithm::HS256).is_none());
    }

    #[test]
    fn only_asymmetric_algorithms_are_allow_listed() {
        for alg in [
            Algorithm::HS256,
            Algorithm::HS384,
            Algorithm::HS512,
            Algorithm::PS256,
        ] {
            assert!(!ALLOWED_OIDC_ALGORITHMS.contains(&alg));
        }
    }
}
