//! Text tokenizer for the FTS5 index.
//!
//! SQLite's built-in `unicode61` tokenizer splits on non-alphanumeric characters,
//! which makes a whole Chinese sentence one token (or nothing at all) and kills
//! recall. Instead we pre-tokenize both documents and queries ourselves and store
//! the resulting token string in the indexed FTS5 column.
//!
//! Token rules:
//!
//! * **Latin / digits / other alphabetic scripts** — maximal runs of
//!   alphanumeric characters, lower-cased (one token per word).
//! * **CJK** (Han ideographs, kana, hangul) — every unigram **and** every bigram
//!   of each contiguous run. Bigrams give precision ("回答" matches "中文回答"),
//!   unigrams give recall for single-character queries.
//!
//! Queries are tokenized the same way and turned into an FTS5 `MATCH`
//! expression:
//!
//! 1. *primary*: words + CJK bigrams, joined with `OR` and ranked by `bm25()`
//!    (documents matching more / rarer tokens rank higher);
//! 2. *recall fallback* (only run when the primary query returns nothing):
//!    additionally the CJK unigrams.
//!
//! All tokens are quoted, so no user text can be interpreted as FTS5 syntax.

/// Upper bound on the number of tokens in one `MATCH` expression.
pub const MAX_QUERY_TOKENS: usize = 256;

/// Token classes produced by [`tokenize`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    /// A lower-cased word token (non-CJK alphanumeric run).
    Word(String),
    /// A single CJK character.
    Unigram(String),
    /// Two adjacent CJK characters.
    Bigram(String),
}

impl Token {
    /// The token text as stored in the index.
    pub fn text(&self) -> &str {
        match self {
            Token::Word(text) | Token::Unigram(text) | Token::Bigram(text) => text,
        }
    }

    /// `true` for word and bigram tokens (the high-precision set).
    pub fn is_primary(&self) -> bool {
        !matches!(self, Token::Unigram(_))
    }
}

/// `true` for scripts that must be indexed with character n-grams.
pub fn is_cjk(ch: char) -> bool {
    matches!(ch as u32,
        0x3400..=0x4DBF      // CJK Extension A
        | 0x4E00..=0x9FFF    // CJK Unified Ideographs
        | 0xF900..=0xFAFF    // CJK Compatibility Ideographs
        | 0x3040..=0x30FF   // Hiragana + Katakana
        | 0xAC00..=0xD7AF   // Hangul syllables
        | 0x20000..=0x2A6DF // CJK Extension B
    )
}

/// Split `text` into index tokens (order preserved, duplicates kept so that
/// `bm25()` still sees term frequencies).
pub fn tokenize(text: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut word = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    fn flush_word(word: &mut String, tokens: &mut Vec<Token>) {
        if !word.is_empty() {
            tokens.push(Token::Word(std::mem::take(word)));
        }
    }

    fn flush_cjk(run: &mut Vec<char>, tokens: &mut Vec<Token>) {
        for window in run.windows(2) {
            tokens.push(Token::Bigram(window.iter().collect()));
        }
        for ch in run.iter() {
            tokens.push(Token::Unigram(ch.to_string()));
        }
        run.clear();
    }

    for ch in text.chars() {
        if is_cjk(ch) {
            flush_word(&mut word, &mut tokens);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() {
            flush_cjk(&mut cjk_run, &mut tokens);
            for lowered in ch.to_lowercase() {
                word.push(lowered);
            }
        } else {
            flush_word(&mut word, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_word(&mut word, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

/// Render the indexed token string for a document.
pub fn tokenize_for_index(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for token in tokenize(text) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(token.text());
    }
    out
}

/// Build the ordered list of `MATCH` expressions for `query` (primary first).
///
/// Returns an empty vector when the query has no usable tokens.
pub fn build_match_queries(query: &str) -> Vec<String> {
    let tokens = tokenize(query);
    if tokens.is_empty() {
        return Vec::new();
    }

    let mut primary: Vec<String> = Vec::new();
    let mut all: Vec<String> = Vec::new();
    for token in &tokens {
        push_unique(&mut all, token.text());
        if token.is_primary() {
            push_unique(&mut primary, token.text());
        }
    }
    all.truncate(MAX_QUERY_TOKENS);
    primary.truncate(MAX_QUERY_TOKENS);

    let mut queries = Vec::new();
    if !primary.is_empty() {
        queries.push(match_expression(&primary));
    }
    let recall = match_expression(&all);
    if queries.last() != Some(&recall) {
        queries.push(recall);
    }
    queries
}

fn push_unique(list: &mut Vec<String>, value: &str) {
    if !list.iter().any(|existing| existing == value) {
        list.push(value.to_string());
    }
}

fn match_expression(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|token| format!("\"{}\"", token.replace('"', "")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

/// Substrings worth looking for when building a snippet: the raw words and CJK
/// bigrams of the query, longest first.
pub fn snippet_needles(query: &str) -> Vec<String> {
    let mut needles: Vec<String> = Vec::new();
    let mut cjk_run: Vec<char> = Vec::new();
    let mut word = String::new();

    fn flush_word(word: &mut String, needles: &mut Vec<String>) {
        if word.chars().count() >= 2 {
            needles.push(std::mem::take(word));
        } else {
            word.clear();
        }
    }

    for ch in query.chars() {
        if is_cjk(ch) {
            flush_word(&mut word, &mut needles);
            cjk_run.push(ch);
        } else if ch.is_alphanumeric() {
            if !cjk_run.is_empty() {
                for window in cjk_run.windows(2) {
                    needles.push(window.iter().collect());
                }
                cjk_run.clear();
            }
            word.push(ch);
        } else {
            flush_word(&mut word, &mut needles);
            cjk_run.clear();
        }
    }
    flush_word(&mut word, &mut needles);
    for window in cjk_run.windows(2) {
        needles.push(window.iter().collect());
    }

    needles.sort_by_key(|needle| std::cmp::Reverse(needle.chars().count()));
    needles.dedup();
    needles
}

/// Excerpt of `content` around the first query needle, at most `max_chars`
/// characters wide. Truncation is marked with `…`.
pub fn excerpt(content: &str, query: &str, max_chars: usize) -> String {
    let max_chars = max_chars.max(16);
    let chars: Vec<char> = content.chars().collect();
    if chars.len() <= max_chars {
        return content.trim().to_string();
    }

    let lowered: String = content.to_lowercase();
    let mut match_byte = None;
    for needle in snippet_needles(query) {
        let needle_lower = needle.to_lowercase();
        if let Some(byte_index) = lowered.find(&needle_lower) {
            match_byte = Some(byte_index);
            break;
        }
    }
    let match_char = match_byte
        .map(|byte_index| lowered[..byte_index].chars().count())
        .unwrap_or(0);

    let lead = max_chars / 3;
    let mut start = match_char.saturating_sub(lead);
    let mut end = start + max_chars;
    if end > chars.len() {
        end = chars.len();
        start = end.saturating_sub(max_chars);
    }

    let mut out = String::with_capacity(max_chars * 4);
    if start > 0 {
        out.push('…');
    }
    out.extend(chars[start..end].iter());
    if end < chars.len() {
        out.push('…');
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(tokens: &[Token]) -> Vec<&str> {
        tokens.iter().map(Token::text).collect()
    }

    #[test]
    fn cjk_run_yields_bigrams_and_unigrams() {
        let tokens = tokenize("中文回答");
        assert_eq!(
            texts(&tokens),
            vec!["中文", "文回", "回答", "中", "文", "回", "答"]
        );
    }

    #[test]
    fn words_are_lowercased_and_split_on_punctuation() {
        let tokens = tokenize("Hello, World_42! Rust-2024");
        assert_eq!(texts(&tokens), vec!["hello", "world", "42", "rust", "2024"]);
    }

    #[test]
    fn mixed_text_keeps_order() {
        let tokens = tokenize("use 中文 for 回答");
        assert_eq!(
            texts(&tokens),
            vec!["use", "中文", "中", "文", "for", "回答", "回", "答"]
        );
    }

    #[test]
    fn index_string_is_space_separated() {
        assert_eq!(tokenize_for_index("ab 中文"), "ab 中文 中 文");
    }

    #[test]
    fn primary_query_uses_bigrams_then_recall_adds_unigrams() {
        let queries = build_match_queries("中文回答 偏好");
        assert_eq!(queries.len(), 2);
        assert!(queries[0].contains("\"中文\""));
        assert!(queries[0].contains("\"回答\""));
        assert!(queries[0].contains("\"偏好\""));
        assert!(!queries[0].contains("\"中\" OR"));
        assert!(queries[1].contains("\"中\""));
        assert!(queries[1].contains("\"好\""));
        assert!(queries.iter().all(|q| !q.contains("OR OR")));
    }

    #[test]
    fn single_char_query_uses_the_recall_expression_only() {
        let queries = build_match_queries("中");
        assert_eq!(queries, vec!["\"中\"".to_string()]);
    }

    #[test]
    fn punctuation_only_query_has_no_match_expression() {
        assert!(build_match_queries("  -- !! ").is_empty());
    }

    #[test]
    fn query_tokens_are_quoted() {
        let queries = build_match_queries("a\"b OR x");
        assert!(queries[0].starts_with('"'));
        assert!(!queries[0].contains("\"\""));
    }

    #[test]
    fn excerpt_centers_on_the_match() {
        let content = format!("{}用户偏好使用中文回答，喜欢简洁格式", "前".repeat(300));
        let snippet = excerpt(&content, "中文回答", 60);
        assert!(snippet.contains("中文回答"));
        assert!(snippet.chars().count() <= 62);
        assert!(snippet.starts_with('…') || snippet.ends_with('…'));
    }

    #[test]
    fn short_content_is_returned_whole() {
        assert_eq!(excerpt("  短文本  ", "短", 200), "短文本");
    }

    #[test]
    fn excerpt_without_match_falls_back_to_the_head() {
        let content = "x".repeat(500);
        let snippet = excerpt(&content, "不存在的词", 50);
        assert!(snippet.chars().count() <= 52);
        assert!(snippet.starts_with('x'));
    }
}
