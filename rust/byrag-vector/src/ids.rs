//! Deterministic identifiers, hashes and text clipping.

use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Namespace for point ids (the RFC 4122 DNS namespace).
pub const POINT_ID_NAMESPACE: Uuid = Uuid::from_bytes([
    0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4, 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8,
]);

/// Qdrant point id for a memory entry: UUIDv5(namespace, `entry_id`).
///
/// The id depends only on `entry_id`, so re-upserting an entry overwrites its
/// point instead of creating a duplicate.
pub fn point_id(entry_id: &str) -> String {
    Uuid::new_v5(&POINT_ID_NAMESPACE, entry_id.as_bytes()).to_string()
}

/// Lower-case hex SHA-256 of `text`.
pub fn content_hash(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

/// Borrow `text` clipped to at most `max_chars` Unicode scalar values.
///
/// Clipping never splits a multi-byte character, so CJK text stays valid UTF-8.
pub fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_index, _)) => &text[..byte_index],
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_id_matches_reference_uuid5() {
        // Cross-checked against Python `uuid.uuid5(uuid.UUID("6ba7b810-..."), name)`.
        assert_eq!(point_id("entry-1"), "9f8854c7-ac6c-5089-863a-8abf4d2842a4");
        assert_eq!(point_id("entry-2"), "862f5cc4-1eb9-580c-a7ee-5d0c610d76be");
        assert_eq!(point_id("记忆-1"), "95e472b2-ea70-5bfe-b14a-e80817f205e9");
    }

    #[test]
    fn content_hash_matches_reference_sha256() {
        assert_eq!(
            content_hash("hello"),
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        assert_eq!(
            content_hash("中文记忆"),
            "fa12380d32ffa9c27a471687be91df6167dc912f74a24cfe58a175fa2b3a41ec"
        );
    }

    #[test]
    fn truncate_chars_keeps_char_boundaries() {
        assert_eq!(truncate_chars("abc", 10), "abc");
        assert_eq!(truncate_chars("abc", 3), "abc");
        assert_eq!(truncate_chars("abcd", 3), "abc");
        assert_eq!(truncate_chars("记忆条目", 2), "记忆");
        assert_eq!(truncate_chars("", 5), "");
    }
}
