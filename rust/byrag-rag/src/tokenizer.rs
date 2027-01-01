//! Bilingual tokenizer for the SQLite FTS5 index.
//!
//! SQLite's built-in `unicode61` tokenizer treats a whole Chinese sentence as one
//! token, which destroys recall. Both indexed chunks and queries are therefore
//! pre-tokenized here, and the token string is what FTS5 indexes:
//!
//! * **Latin / digits** — maximal alphanumeric runs, lower-cased (one token per word);
//! * **CJK** — every unigram *and* every bigram of each contiguous run. Bigrams give
//!   precision ("回答" matches "中文回答"), unigrams give recall for single-character
//!   queries.
//!
//! A query is rendered as an FTS5 `MATCH` expression: the primary expression joins
//! words and CJK bigrams with `OR`; a recall expression that also contains the
//! unigrams is used only when the primary one returns nothing. Every token is
//! quoted, so no user text can be interpreted as FTS5 syntax.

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

/// Split `text` into index tokens (order preserved, duplicates kept so that
/// `bm25()` still sees term frequencies).
pub fn tokenize(text: &str) -> Vec<Token> {
    let mut tokens = Vec::new();
    let mut word = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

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

/// Render the indexed token string for a chunk.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(tokens: &[Token]) -> Vec<&str> {
        tokens.iter().map(Token::text).collect()
    }

    #[test]
    fn cjk_run_yields_bigrams_and_unigrams() {
        assert_eq!(
            texts(&tokenize("中文回答")),
            vec!["中文", "文回", "回答", "中", "文", "回", "答"]
        );
    }

    #[test]
    fn words_are_lowercased_and_split_on_punctuation() {
        assert_eq!(
            texts(&tokenize("Hello, World_42! Rust-2024")),
            vec!["hello", "world", "42", "rust", "2024"]
        );
    }

    #[test]
    fn mixed_text_keeps_order() {
        assert_eq!(
            texts(&tokenize("use 中文 for 回答")),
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
        assert!(queries.iter().all(|q| !q.contains("OR OR")));
    }

    #[test]
    fn single_char_query_uses_the_recall_expression_only() {
        assert_eq!(build_match_queries("中"), vec!["\"中\"".to_string()]);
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
}
