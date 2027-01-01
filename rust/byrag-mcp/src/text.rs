//! Small text helpers shared by the response and context renderers.

/// The longest prefix of `text` that is at most `max_chars` characters long.
///
/// The cut always lands on a character boundary.
pub fn truncate_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((index, _)) => &text[..index],
        None => text,
    }
}

/// The number of characters in `text`.
pub fn char_len(text: &str) -> usize {
    text.chars().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_counts_characters_not_bytes() {
        assert_eq!(truncate_chars("hello", 0), "");
        assert_eq!(truncate_chars("hello", 3), "hel");
        assert_eq!(truncate_chars("hello", 5), "hello");
        assert_eq!(truncate_chars("hello", 50), "hello");
        assert_eq!(truncate_chars("记忆很长", 2), "记忆");
        assert_eq!(truncate_chars("", 3), "");
        assert_eq!(char_len("记忆很长"), 4);
        assert_eq!(char_len("记忆很长"), "记忆很长".len() / 3);
    }
}
