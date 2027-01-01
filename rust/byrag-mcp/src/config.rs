//! Environment-only configuration of the adapter.
//!
//! [`Config::from_env`] is the only place that reads the process environment;
//! [`Config::from_lookup`] takes the same variables from any lookup function so
//! tests never touch the global environment. Secrets are never printed: the
//! manual `Debug` impl masks the memory service key and the RAG JWT.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

/// Base URL of `byrag-mem` (or an AMF-compatible memory service).
pub const ENV_MEMORY_URL: &str = "BYRAG_MCP_MEMORY_URL";
/// Service key sent as `x-agent-memory-service-key` on memory calls.
pub const ENV_MEMORY_KEY: &str = "BYRAG_MCP_MEMORY_KEY";
/// Base URL of `byrag-rag-server`.
pub const ENV_RAG_URL: &str = "BYRAG_MCP_RAG_URL";
/// Bearer JWT sent on RAG and graph calls.
pub const ENV_RAG_JWT: &str = "BYRAG_MCP_RAG_JWT";
/// Default tenant of every memory call.
pub const ENV_TENANT_ID: &str = "BYRAG_MCP_TENANT_ID";
/// Default workspace of every memory call.
pub const ENV_WORKSPACE_ID: &str = "BYRAG_MCP_WORKSPACE_ID";
/// Default caller identity of every memory call.
pub const ENV_ACTOR_USER_ID: &str = "BYRAG_MCP_ACTOR_USER_ID";
/// Default caller role of every memory call.
pub const ENV_ACTOR_ROLE: &str = "BYRAG_MCP_ACTOR_ROLE";
/// Full URL of an AMF gateway `POST /v1/memory/context` endpoint.
pub const ENV_CONTEXT_URL: &str = "BYRAG_MCP_CONTEXT_URL";
/// `host:port` the HTTP transport binds to.
pub const ENV_BIND: &str = "BYRAG_MCP_BIND";
/// Overall deadline of a memory call, in milliseconds.
pub const ENV_MEMORY_TIMEOUT_MS: &str = "BYRAG_MCP_MEMORY_TIMEOUT_MS";
/// Overall deadline of a RAG or graph call, in milliseconds.
pub const ENV_RAG_TIMEOUT_MS: &str = "BYRAG_MCP_RAG_TIMEOUT_MS";
/// Shared service-to-service tenant projection key for `byrag-rag` (`X-Byrag-Tenant-Key`).
pub const ENV_RAG_PROJECTION_KEY: &str = "BYRAG_MCP_RAG_PROJECTION_KEY";
/// JSON object mapping external `tenant_id` to its per-tenant MCP HTTP service key.
pub const ENV_TENANT_SERVICE_KEYS: &str = "BYRAG_MCP_TENANT_SERVICE_KEYS";
/// Allow tool arguments to override configured `tenant_id` / `workspace_id` / `actor_user_id` (stdio default true; HTTP default false).
pub const ENV_ALLOW_ACTOR_OVERRIDE: &str = "BYRAG_MCP_ALLOW_ACTOR_OVERRIDE";

/// Default memory base URL (`byrag-mem`).
pub const DEFAULT_MEMORY_URL: &str = "http://127.0.0.1:8080";
/// Default RAG base URL (`byrag-rag-server`).
pub const DEFAULT_RAG_URL: &str = "http://127.0.0.1:8000";
/// Default tenant.
pub const DEFAULT_TENANT_ID: &str = "tenant";
/// Default workspace.
pub const DEFAULT_WORKSPACE_ID: &str = "workspace";
/// Default caller role.
pub const DEFAULT_ACTOR_ROLE: &str = "user";
/// Default bind address of the HTTP transport.
pub const DEFAULT_BIND: &str = "127.0.0.1:8099";
/// Default deadline of a memory call.
pub const DEFAULT_MEMORY_TIMEOUT_MS: u64 = 45_000;
/// Default deadline of a RAG or graph call.
pub const DEFAULT_RAG_TIMEOUT_MS: u64 = 1_200_000;

/// Everything the adapter needs, read from the environment.
#[derive(Clone)]
pub struct Config {
    /// Base URL of the memory service, without a trailing slash.
    pub memory_url: String,
    /// Service key for `x-agent-memory-service-key`; `None` sends no header.
    pub memory_key: Option<String>,
    /// Base URL of the RAG server, without a trailing slash.
    pub rag_url: String,
    /// Bearer JWT for `/api/*` and `/graph/*`; `None` sends no header.
    pub rag_jwt: Option<String>,
    /// Tenant used when a tool call omits `tenant_id`.
    pub tenant_id: String,
    /// Workspace used when a tool call omits `workspace_id`.
    pub workspace_id: String,
    /// `actor_user_id` of every memory call; `None` sends no actor.
    pub actor_user_id: Option<String>,
    /// `actor_role` of every memory call.
    pub actor_role: String,
    /// When set, `memory_context` posts to this URL instead of composing
    /// `POST /v1/memory/retrieve`.
    pub context_url: Option<String>,
    /// Bind address of the HTTP transport.
    pub bind: String,
    /// Deadline of a memory call.
    pub memory_timeout: Duration,
    /// Deadline of a RAG or graph call.
    pub rag_timeout: Duration,
    /// Master tenant projection key sent as `X-Byrag-Tenant-Key` to `byrag-rag`.
    pub rag_projection_key: Option<String>,
    /// Per-tenant MCP HTTP service keys (`X-Byrag-Tenant-Key` -> tenant binding).
    pub tenant_service_keys: BTreeMap<String, String>,
    /// Whether unauthenticated callers may override configured tenant/workspace/actor via tool args.
    pub allow_actor_override: bool,
}

impl Config {
    /// Read the configuration from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Read the configuration from a variable lookup (blank values are unset).
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        Self {
            memory_url: base_url(&or(&lookup, ENV_MEMORY_URL, DEFAULT_MEMORY_URL)),
            memory_key: text(&lookup, ENV_MEMORY_KEY),
            rag_url: base_url(&or(&lookup, ENV_RAG_URL, DEFAULT_RAG_URL)),
            rag_jwt: text(&lookup, ENV_RAG_JWT),
            tenant_id: or(&lookup, ENV_TENANT_ID, DEFAULT_TENANT_ID),
            workspace_id: or(&lookup, ENV_WORKSPACE_ID, DEFAULT_WORKSPACE_ID),
            actor_user_id: text(&lookup, ENV_ACTOR_USER_ID),
            actor_role: or(&lookup, ENV_ACTOR_ROLE, DEFAULT_ACTOR_ROLE),
            context_url: text(&lookup, ENV_CONTEXT_URL),
            bind: or(&lookup, ENV_BIND, DEFAULT_BIND),
            memory_timeout: millis(&lookup, ENV_MEMORY_TIMEOUT_MS, DEFAULT_MEMORY_TIMEOUT_MS),
            rag_timeout: millis(&lookup, ENV_RAG_TIMEOUT_MS, DEFAULT_RAG_TIMEOUT_MS),
            rag_projection_key: text(&lookup, ENV_RAG_PROJECTION_KEY),
            tenant_service_keys: tenant_keys(&lookup),
            allow_actor_override: bool_flag(&lookup, ENV_ALLOW_ACTOR_OVERRIDE).unwrap_or(true),
        }
    }

    /// Configuration for the HTTP transport: tool-argument scope/actor overrides
    /// are disabled unless `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` was explicitly set.
    pub fn from_env_http() -> Self {
        let mut config = Self::from_env();
        if std::env::var(ENV_ALLOW_ACTOR_OVERRIDE)
            .ok()
            .and_then(|raw| parse_bool(&raw))
            .is_none()
        {
            config.allow_actor_override = false;
        }
        config
    }
}

impl Default for Config {
    /// The configuration of a process with none of the variables set.
    fn default() -> Self {
        Self::from_lookup(|_| None)
    }
}

impl fmt::Debug for Config {
    /// Prints the secrets masked, never in clear.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("memory_url", &self.memory_url)
            .field("memory_key", &self.memory_key.as_deref().map(mask_secret))
            .field("rag_url", &self.rag_url)
            .field("rag_jwt", &self.rag_jwt.as_deref().map(mask_secret))
            .field("tenant_id", &self.tenant_id)
            .field("workspace_id", &self.workspace_id)
            .field("actor_user_id", &self.actor_user_id)
            .field("actor_role", &self.actor_role)
            .field("context_url", &self.context_url)
            .field("bind", &self.bind)
            .field("memory_timeout", &self.memory_timeout)
            .field("rag_timeout", &self.rag_timeout)
            .field(
                "rag_projection_key",
                &self.rag_projection_key.as_deref().map(mask_secret),
            )
            .field(
                "tenant_service_keys",
                &self
                    .tenant_service_keys
                    .keys()
                    .cloned()
                    .collect::<Vec<String>>(),
            )
            .field("allow_actor_override", &self.allow_actor_override)
            .finish()
    }
}

/// Mask a secret for logs and `Debug` output: the first four characters plus an
/// ellipsis, or `***` when the secret is four characters or shorter.
pub fn mask_secret(secret: &str) -> String {
    let prefix: String = secret.chars().take(4).collect();
    if secret.chars().count() <= 4 {
        "***".to_string()
    } else {
        format!("{prefix}…")
    }
}

fn text(lookup: &impl Fn(&str) -> Option<String>, name: &str) -> Option<String> {
    lookup(name)
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn or(lookup: &impl Fn(&str) -> Option<String>, name: &str, default: &str) -> String {
    text(lookup, name).unwrap_or_else(|| default.to_string())
}

fn millis(lookup: &impl Fn(&str) -> Option<String>, name: &str, default: u64) -> Duration {
    text(lookup, name)
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|value| *value > 0)
        .map(Duration::from_millis)
        .unwrap_or_else(|| Duration::from_millis(default))
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn bool_flag(lookup: &impl Fn(&str) -> Option<String>, name: &str) -> Option<bool> {
    lookup(name).as_deref().and_then(parse_bool)
}

fn tenant_keys(lookup: &impl Fn(&str) -> Option<String>) -> BTreeMap<String, String> {
    let Some(raw) = text(lookup, ENV_TENANT_SERVICE_KEYS) else {
        return BTreeMap::new();
    };
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(&raw) {
        return map
            .into_iter()
            .filter_map(|(tenant, value)| {
                let tenant = tenant.trim().to_string();
                let key = value.as_str()?.trim().to_string();
                (!tenant.is_empty() && !key.is_empty()).then_some((tenant, key))
            })
            .collect();
    }
    // Also accept `tenant-a=key1,tenant-b=key2` for convenience.
    raw.split(',')
        .filter_map(|pair| {
            let (tenant, key) = pair.split_once('=')?;
            let tenant = tenant.trim().to_string();
            let key = key.trim().to_string();
            (!tenant.is_empty() && !key.is_empty()).then_some((tenant, key))
        })
        .collect()
}

fn base_url(raw: &str) -> String {
    raw.trim_end_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let pairs: Vec<(String, String)> = pairs
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect();
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.clone())
        }
    }

    #[test]
    fn defaults_match_the_documented_table() {
        let config = Config::default();
        assert_eq!(config.memory_url, DEFAULT_MEMORY_URL);
        assert_eq!(config.rag_url, DEFAULT_RAG_URL);
        assert_eq!(config.tenant_id, DEFAULT_TENANT_ID);
        assert_eq!(config.workspace_id, DEFAULT_WORKSPACE_ID);
        assert_eq!(config.actor_role, DEFAULT_ACTOR_ROLE);
        assert_eq!(config.bind, DEFAULT_BIND);
        assert_eq!(config.memory_key, None);
        assert_eq!(config.rag_jwt, None);
        assert_eq!(config.actor_user_id, None);
        assert_eq!(config.context_url, None);
        assert_eq!(config.memory_timeout, Duration::from_millis(45_000));
        assert_eq!(config.rag_timeout, Duration::from_millis(1_200_000));
        assert_eq!(config.rag_projection_key, None);
        assert!(config.tenant_service_keys.is_empty());
        assert!(config.allow_actor_override);
    }

    #[test]
    fn tenant_keys_and_projection_key_are_parsed_and_masked() {
        let config = Config::from_lookup(vars(&[
            (ENV_RAG_PROJECTION_KEY, "master-projection-secret"),
            (
                ENV_TENANT_SERVICE_KEYS,
                r#"{"acme-corp":"key-acme-secret","beta-corp":"key-beta-secret"}"#,
            ),
            (ENV_ALLOW_ACTOR_OVERRIDE, "false"),
        ]));
        assert_eq!(
            config.rag_projection_key.as_deref(),
            Some("master-projection-secret")
        );
        assert_eq!(
            config
                .tenant_service_keys
                .get("acme-corp")
                .map(String::as_str),
            Some("key-acme-secret")
        );
        assert!(!config.allow_actor_override);
        let debug = format!("{config:?}");
        assert!(!debug.contains("master-projection-secret"));
        assert!(!debug.contains("key-acme-secret"));
        assert!(!debug.contains("key-beta-secret"));
        assert!(debug.contains("acme-corp"));
    }

    #[test]
    fn every_variable_is_read_and_blank_values_are_unset() {
        let config = Config::from_lookup(vars(&[
            (ENV_MEMORY_URL, "http://mem:1/"),
            (ENV_MEMORY_KEY, " key-1 "),
            (ENV_RAG_URL, "http://rag:2///"),
            (ENV_RAG_JWT, "jwt-1"),
            (ENV_TENANT_ID, "t1"),
            (ENV_WORKSPACE_ID, "w1"),
            (ENV_ACTOR_USER_ID, "alice"),
            (ENV_ACTOR_ROLE, "admin"),
            (ENV_CONTEXT_URL, "http://gw/v1/memory/context"),
            (ENV_BIND, "0.0.0.0:9000"),
            (ENV_MEMORY_TIMEOUT_MS, "250"),
            (ENV_RAG_TIMEOUT_MS, "1000"),
        ]));
        assert_eq!(config.memory_url, "http://mem:1");
        assert_eq!(config.memory_key.as_deref(), Some("key-1"));
        assert_eq!(config.rag_url, "http://rag:2");
        assert_eq!(config.rag_jwt.as_deref(), Some("jwt-1"));
        assert_eq!(config.tenant_id, "t1");
        assert_eq!(config.workspace_id, "w1");
        assert_eq!(config.actor_user_id.as_deref(), Some("alice"));
        assert_eq!(config.actor_role, "admin");
        assert_eq!(
            config.context_url.as_deref(),
            Some("http://gw/v1/memory/context")
        );
        assert_eq!(config.bind, "0.0.0.0:9000");
        assert_eq!(config.memory_timeout, Duration::from_millis(250));
        assert_eq!(config.rag_timeout, Duration::from_millis(1000));

        let blank = Config::from_lookup(vars(&[
            (ENV_MEMORY_KEY, "   "),
            (ENV_RAG_JWT, ""),
            (ENV_TENANT_ID, " "),
            (ENV_MEMORY_TIMEOUT_MS, "0"),
            (ENV_RAG_TIMEOUT_MS, "soon"),
        ]));
        assert_eq!(blank.memory_key, None);
        assert_eq!(blank.rag_jwt, None);
        assert_eq!(blank.tenant_id, DEFAULT_TENANT_ID);
        assert_eq!(
            blank.memory_timeout,
            Duration::from_millis(DEFAULT_MEMORY_TIMEOUT_MS)
        );
        assert_eq!(
            blank.rag_timeout,
            Duration::from_millis(DEFAULT_RAG_TIMEOUT_MS)
        );
    }

    #[test]
    fn debug_masks_the_secrets() {
        let config = Config::from_lookup(vars(&[
            (ENV_MEMORY_KEY, "super-secret-key"),
            (ENV_RAG_JWT, "header.payload.signature"),
        ]));
        let rendered = format!("{config:?}");
        assert!(!rendered.contains("super-secret-key"));
        assert!(!rendered.contains("header.payload.signature"));
        assert!(rendered.contains("supe…"));
        assert!(rendered.contains("head…"));
    }

    #[test]
    fn short_secrets_are_fully_masked() {
        assert_eq!(mask_secret("abcd"), "***");
        assert_eq!(mask_secret(""), "***");
        assert_eq!(mask_secret("abcde"), "abcd…");
        assert_eq!(mask_secret("密钥很长很长"), "密钥很长…");
    }
}
