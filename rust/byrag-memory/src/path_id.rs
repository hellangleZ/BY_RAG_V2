//! Reversible, collision-free filesystem component encoding for logical ids.
//!
//! Logical identifiers (`tenant_id`, `workspace_id`, `actor_user_id` / owner)
//! may legitimately contain dots (`zhang.san@corp.com`, `tenant.prod`) while
//! never being allowed to escape the storage root. Encoding happens **only**
//! when forming a path segment: metadata, SQLite `owner_user_id` / `logical_key`,
//! and Qdrant payload filters always keep the raw (trimmed) logical string.
//!
//! Rules:
//! * `%` -> `%25` (escaped first so decoding is unambiguous)
//! * `.` -> `%2E` (so `"."` and `".."` can never be produced)
//! * `/` -> `%2F`, `\` -> `%5C`
//! * control characters -> percent-encoded UTF-8 bytes `%XX`
//! * all other characters (CJK, `@`, `-`, `_`, spaces inside, …) stay verbatim
//!
//! Already-safe directory names (`alice`, `tenant-a`, `用户甲`) encode to
//! themselves unchanged, so existing on-disk layouts are untouched.

use byrag_types::{ApiError, ApiResult};

/// Upper bound in bytes of an encoded directory component (NAME_MAX margin).
pub const MAX_ENCODED_COMPONENT_BYTES: usize = 200;

/// Encode a logical id into one safe, reversible directory component.
///
/// Leading and trailing whitespace is trimmed; an empty result or an encoded
/// length above [`MAX_ENCODED_COMPONENT_BYTES`] is rejected with `422`.
pub fn encode_dir_component(raw: &str, field: &str) -> ApiResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::unprocessable(format!("Invalid {field}")));
    }
    let mut out = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        match ch {
            '%' => out.push_str("%25"),
            '.' => out.push_str("%2E"),
            '/' => out.push_str("%2F"),
            '\\' => out.push_str("%5C"),
            c if c.is_control() => {
                let mut buf = [0u8; 4];
                for byte in c.encode_utf8(&mut buf).as_bytes() {
                    out.push_str(&format!("%{byte:02X}"));
                }
            }
            other => out.push(other),
        }
    }
    if out.len() > MAX_ENCODED_COMPONENT_BYTES || out == "." || out == ".." {
        return Err(ApiError::unprocessable(format!("Invalid {field}")));
    }
    Ok(out)
}

/// `true` when `raw` contains no characters that change on the filesystem.
pub fn is_safe_plain_id(raw: &str) -> bool {
    encode_dir_component(raw, "id").is_ok_and(|encoded| encoded == raw.trim())
}

/// Decode a component previously produced by [`encode_dir_component`].
///
/// If the input is not valid percent-encoding, it is treated as literal raw text.
pub fn decode_dir_component(encoded: &str) -> String {
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return encoded.to_string();
            }
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            match u8::from_str_radix(hex, 16) {
                Ok(byte) => {
                    out.push(byte);
                    i += 3;
                }
                Err(_) => return encoded.to_string(),
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| encoded.to_string())
}

/// Canonical workspace-relative path for private-tier files so `/get` and
/// `/delete` accept BOTH the raw logical owner (`preferences/a.b.md`) and the
/// encoded path returned by `/write` (`preferences/a%2Eb.md`).
///
/// For non-private paths (and already-canonical private paths) the normalized
/// input is returned unchanged. Only the owner segment is encoded; conversation
/// and task file names stay verbatim (validated by `validate_opaque_id`).
pub fn canonical_private_path(relative: &str) -> ApiResult<String> {
    let parts: Vec<&str> = relative.split('/').collect();
    match parts.as_slice() {
        ["preferences", file] => {
            let stem = file
                .strip_suffix(".md")
                .ok_or_else(|| ApiError::unprocessable("Only .md files are allowed"))?;
            // Decoding then re-encoding is a fixed point on already-encoded
            // names (`a%2Eb` -> `a.b` -> `a%2Eb`) and maps raw dotted names
            // (`a.b` -> `a.b` -> `a%2Eb`) to the same canonical path.
            let owner = decode_dir_component(stem);
            let encoded = encode_dir_component(&owner, "actor_user_id")?;
            Ok(format!("preferences/{encoded}.md"))
        }
        ["stm", owner_seg, rest @ ..] | ["wm", owner_seg, rest @ ..] if !rest.is_empty() => {
            let owner = decode_dir_component(owner_seg);
            let encoded = encode_dir_component(&owner, "actor_user_id")?;
            let prefix = parts[0];
            Ok(format!("{prefix}/{encoded}/{}", rest.join("/")))
        }
        _ => Ok(relative.to_string()),
    }
}

/// Decode the owner directory segment back to the raw logical owner, if the
/// path is a private-tier path.
pub fn owner_from_private_path(relative: &str) -> Option<String> {
    let parts: Vec<&str> = relative.split('/').collect();
    match parts.as_slice() {
        ["preferences", file] => file
            .strip_suffix(".md")
            .map(decode_dir_component)
            .filter(|owner| !owner.is_empty()),
        ["stm", owner_seg, _, ..] | ["wm", owner_seg, _, ..] => {
            let owner = decode_dir_component(owner_seg);
            (!owner.is_empty()).then_some(owner)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_ids_are_unchanged() {
        for id in [
            "alice",
            "tenant-a",
            "ws_1",
            "用户甲",
            "user@example",
            "a-b_c",
        ] {
            assert_eq!(encode_dir_component(id, "id").unwrap(), id);
        }
    }

    #[test]
    fn dotted_and_traversal_ids_are_encoded_and_reversible() {
        assert_eq!(
            encode_dir_component("zhang.san@corp.com", "actor_user_id").unwrap(),
            "zhang%2Esan@corp%2Ecom"
        );
        assert_eq!(encode_dir_component("..", "tenant_id").unwrap(), "%2E%2E");
        assert_eq!(
            encode_dir_component("../escape", "tenant_id").unwrap(),
            "%2E%2E%2Fescape"
        );
        assert_eq!(encode_dir_component("a\\b\nc", "id").unwrap(), "a%5Cb%0Ac");
        for encoded in ["%2E%2E", "%2E%2E%2Fescape", "a%5Cb%0A"] {
            assert!(!encoded.split('/').any(|part| part == "." || part == ".."));
        }
    }

    #[test]
    fn percent_and_dot_do_not_collide() {
        let dotted = encode_dir_component("a.b", "id").unwrap();
        let literal = encode_dir_component("a%2Eb", "id").unwrap();
        assert_ne!(dotted, literal);
        assert_eq!(literal, "a%252Eb");
    }

    #[test]
    fn empty_and_overlong_ids_are_rejected() {
        assert_eq!(encode_dir_component("   ", "id").unwrap_err().code, 422);
        assert_eq!(
            encode_dir_component(&"a".repeat(201), "id")
                .unwrap_err()
                .code,
            422
        );
        // 67 dots encode to 201 bytes -> rejected rather than truncating (collision risk).
        assert_eq!(
            encode_dir_component(&".".repeat(67), "id")
                .unwrap_err()
                .code,
            422
        );
        assert!(encode_dir_component(&".".repeat(66), "id").is_ok());
    }

    #[test]
    fn canonical_private_path_is_idempotent_and_accepts_raw_and_encoded() {
        for raw in [
            "preferences/zhang.san@corp.com.md",
            "preferences/zhang%2Esan@corp%2Ecom.md",
        ] {
            let canon = canonical_private_path(raw).unwrap();
            assert_eq!(canon, "preferences/zhang%2Esan@corp%2Ecom.md");
            assert_eq!(canonical_private_path(&canon).unwrap(), canon);
            assert_eq!(
                owner_from_private_path(&canon).as_deref(),
                Some("zhang.san@corp.com")
            );
        }
        let stm = canonical_private_path("stm/zhang.san@corp.com/conv.1.md").unwrap();
        assert_eq!(stm, "stm/zhang%2Esan@corp%2Ecom/conv.1.md");
        assert_eq!(canonical_private_path(&stm).unwrap(), stm);
        assert_eq!(
            canonical_private_path("memory/2027-01-02.md").unwrap(),
            "memory/2027-01-02.md"
        );
    }

    #[test]
    fn decode_encode_roundtrips() {
        for raw in ["alice", "a.b", "a%2Eb", "../x", "用户甲.b"] {
            let enc = encode_dir_component(raw, "id").unwrap();
            assert_eq!(decode_dir_component(&enc), raw);
        }
    }
}
