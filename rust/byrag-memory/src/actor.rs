//! Caller identity and the visibility rules derived from it.
//!
//! * `actor_role` defaults to `user` (fail closed to least privilege).
//! * `admin` / `owner` / `system` / `service` are privileged: they may read and
//!   write other actors' private entries.
//! * Private tiers (`stm`, `wm`, `preferences`) are visible only to their owner.

use byrag_types::{ApiError, ApiResult, Tier};

use crate::index::Viewer;

/// Roles that may see every actor's private entries.
pub const PRIVILEGED_ROLES: [&str; 4] = ["admin", "owner", "system", "service"];

/// Default role when the caller omits `actor_role`.
pub const DEFAULT_ROLE: &str = "user";

/// The caller of one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Actor {
    /// Trimmed `actor_user_id`; `None` when the caller did not send one.
    pub user_id: Option<String>,
    /// Lower-cased `actor_role` (defaults to `user`).
    pub role: String,
}

impl Actor {
    /// Build from raw request fields.
    pub fn new(user_id: Option<&str>, role: Option<&str>) -> Self {
        let user_id = user_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        let role = role
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| DEFAULT_ROLE.to_string());
        Self { user_id, role }
    }

    /// An anonymous, unprivileged actor.
    pub fn anonymous() -> Self {
        Self {
            user_id: None,
            role: DEFAULT_ROLE.to_string(),
        }
    }

    /// `true` for admin/owner/system/service.
    pub fn is_privileged(&self) -> bool {
        PRIVILEGED_ROLES.contains(&self.role.as_str())
    }

    /// Index-level visibility for this actor.
    pub fn viewer(&self) -> Viewer {
        if self.is_privileged() {
            Viewer::Privileged
        } else {
            Viewer::User(self.user_id.clone())
        }
    }

    /// `true` when this actor may read an entry owned by `owner`.
    pub fn can_read_private(&self, owner: &str) -> bool {
        if self.is_privileged() {
            return true;
        }
        match &self.user_id {
            Some(actor) => !owner.is_empty() && actor == owner,
            None => false,
        }
    }

    /// `true` when this actor may read a hit of `tier` owned by `owner`.
    pub fn can_read(&self, tier: Tier, owner: Option<&str>) -> bool {
        if !tier.is_private() || self.is_privileged() {
            return true;
        }
        self.can_read_private(owner.unwrap_or_default())
    }

    /// The actor id as a directory name, validated as a safe path part
    /// (no slashes, no dots, no control characters).
    pub fn path_part(&self) -> ApiResult<String> {
        let raw = self.user_id.as_deref().unwrap_or_default();
        crate::path_id::encode_dir_component(raw, "actor_user_id")
    }

    /// Resolve the owner of a private entry.
    ///
    /// * unprivileged: the owner is always the actor; a different `requested`
    ///   user id is a `403`; a missing actor is `403` on reads and `422` on writes.
    /// * privileged: `requested` wins, then the actor; without either it is `422`
    ///   on writes and `None` on reads (meaning "any owner").
    pub fn resolve_owner(
        &self,
        requested: Option<&str>,
        for_write: bool,
    ) -> ApiResult<Option<String>> {
        let requested = requested
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string);
        if !self.is_privileged() {
            let Some(actor) = self.user_id.clone() else {
                return Err(if for_write {
                    ApiError::unprocessable("actor_user_id required for private memory")
                } else {
                    ApiError::forbidden("memory user scope denied")
                });
            };
            if let Some(requested) = requested {
                if requested != actor {
                    return Err(ApiError::forbidden("memory user scope denied"));
                }
            }
            return Ok(Some(actor));
        }
        let owner = requested.or_else(|| self.user_id.clone());
        if owner.is_none() && for_write {
            return Err(ApiError::unprocessable(
                "actor_user_id required for private memory",
            ));
        }
        Ok(owner)
    }
}

/// Whitespace-normalize a preference key.
///
/// Only whitespace is touched (trim + collapse runs to one space): case, CJK and
/// punctuation are preserved so Chinese keys such as `语言 偏好` stay intact.
pub fn normalize_pref_key(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_defaults_to_user_and_is_case_insensitive() {
        assert_eq!(Actor::new(Some(" alice "), None).role, "user");
        assert_eq!(Actor::new(None, Some(" Admin ")).role, "admin");
        assert!(Actor::new(None, Some("ADMIN")).is_privileged());
        assert!(Actor::new(None, Some("owner")).is_privileged());
        assert!(!Actor::new(Some("alice"), Some("member")).is_privileged());
        assert_eq!(Actor::new(Some("  "), None).user_id, None);
    }

    #[test]
    fn private_visibility_is_owner_only_unless_privileged() {
        let alice = Actor::new(Some("alice"), None);
        let bob = Actor::new(Some("bob"), None);
        let admin = Actor::new(Some("root"), Some("admin"));
        let anon = Actor::anonymous();

        assert!(alice.can_read(Tier::Stm, Some("alice")));
        assert!(!bob.can_read(Tier::Stm, Some("alice")));
        assert!(!anon.can_read(Tier::Stm, Some("alice")));
        assert!(admin.can_read(Tier::Stm, Some("alice")));
        assert!(bob.can_read(Tier::Semantic, None));
        assert!(!bob.can_read(Tier::Preferences, None));
    }

    #[test]
    fn owner_resolution_enforces_least_privilege() {
        let alice = Actor::new(Some("alice"), None);
        assert_eq!(
            alice.resolve_owner(None, true).unwrap().as_deref(),
            Some("alice")
        );
        assert_eq!(
            alice
                .resolve_owner(Some("alice"), false)
                .unwrap()
                .as_deref(),
            Some("alice")
        );
        assert_eq!(
            alice.resolve_owner(Some("bob"), true).unwrap_err().code,
            403
        );
        assert_eq!(
            Actor::anonymous()
                .resolve_owner(None, true)
                .unwrap_err()
                .code,
            422
        );
        assert_eq!(
            Actor::anonymous()
                .resolve_owner(None, false)
                .unwrap_err()
                .code,
            403
        );

        let admin = Actor::new(Some("root"), Some("admin"));
        assert_eq!(
            admin.resolve_owner(Some("bob"), true).unwrap().as_deref(),
            Some("bob")
        );
        assert_eq!(
            admin.resolve_owner(None, false).unwrap().as_deref(),
            Some("root")
        );
        assert_eq!(
            Actor::new(None, Some("admin"))
                .resolve_owner(None, false)
                .unwrap(),
            None
        );
        assert_eq!(
            Actor::new(None, Some("service"))
                .resolve_owner(None, true)
                .unwrap_err()
                .code,
            422
        );
    }

    #[test]
    fn actor_path_part_rejects_traversal() {
        assert_eq!(
            Actor::new(Some("alice"), None).path_part().unwrap(),
            "alice"
        );
        assert_eq!(
            Actor::new(Some("user@example"), None).path_part().unwrap(),
            "user@example"
        );
        assert_eq!(
            Actor::new(Some("用户甲"), None).path_part().unwrap(),
            "用户甲"
        );
        // Dots and separators are percent-encoded so they can never form a
        // dot-segment or a nested path; emails and dotted ids are accepted.
        assert_eq!(
            Actor::new(Some("user@example.com"), None)
                .path_part()
                .unwrap(),
            "user@example%2Ecom"
        );
        assert_eq!(Actor::new(Some("a.b"), None).path_part().unwrap(), "a%2Eb");
        assert_eq!(Actor::new(Some(".."), None).path_part().unwrap(), "%2E%2E");
        assert_eq!(Actor::new(Some("a/b"), None).path_part().unwrap(), "a%2Fb");
        assert_eq!(Actor::new(Some("a\\b"), None).path_part().unwrap(), "a%5Cb");
        for bad in ["", "   "] {
            assert!(Actor::new(Some(bad), None).path_part().is_err(), "{bad:?}");
        }
    }

    #[test]
    fn preference_keys_keep_cjk_and_case() {
        assert_eq!(normalize_pref_key("  语言   偏好 "), "语言 偏好");
        assert_eq!(normalize_pref_key("Response_Language"), "Response_Language");
        assert_eq!(normalize_pref_key("   "), "");
    }
}
