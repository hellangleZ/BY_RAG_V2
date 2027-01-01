//! Secret redaction for everything that leaves the adapter.
//!
//! Every tool result passes through [`redact`] before it reaches a client, so a
//! secret that an upstream happens to echo (or that ends up in a transport
//! error) is replaced instead of being handed to the model.

use crate::config::Config;

/// What replaces a secret.
pub const REDACTED: &str = "[redacted]";

/// Replace every occurrence of a configured secret in `text`.
///
/// Unset and blank secrets are ignored.
pub fn redact(text: &str, config: &Config) -> String {
    [&config.memory_key, &config.rag_jwt]
        .into_iter()
        .flatten()
        .map(String::as_str)
        .filter(|secret| !secret.trim().is_empty())
        .fold(text.to_string(), |text, secret| {
            if text.contains(secret) {
                text.replace(secret, REDACTED)
            } else {
                text
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(memory_key: Option<&str>, rag_jwt: Option<&str>) -> Config {
        Config {
            memory_key: memory_key.map(str::to_string),
            rag_jwt: rag_jwt.map(str::to_string),
            ..Config::default()
        }
    }

    #[test]
    fn every_occurrence_of_a_secret_is_replaced() {
        let config = config(Some("key-one"), Some("jwt-two"));
        assert_eq!(
            redact("key-one and jwt-two and key-one", &config),
            "[redacted] and [redacted] and [redacted]"
        );
    }

    #[test]
    fn text_without_secrets_is_unchanged() {
        let config = config(Some("key-one"), None);
        assert_eq!(redact("nothing to hide", &config), "nothing to hide");
    }

    #[test]
    fn unset_and_blank_secrets_are_ignored() {
        let config = config(None, Some("   "));
        assert_eq!(redact("   stays", &config), "   stays");
    }
}
