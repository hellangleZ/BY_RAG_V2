//! Deterministic benchmark corpus: mixed Chinese + English memory entries.

/// Number of distinct vocabulary items per language; every term occurs often
/// enough that a query for it matches many rows (a realistic recall load).
const VOCAB: usize = 64;

/// One generated entry.
pub struct Entry {
    /// Entry body.
    pub content: String,
}

/// English and Chinese vocabulary used to build entries and queries.
pub struct Corpus {
    /// English terms.
    pub english: Vec<String>,
    /// Chinese terms.
    pub chinese: Vec<String>,
}

impl Corpus {
    /// The fixed corpus.
    pub fn new() -> Self {
        let english = (0..VOCAB)
            .map(|index| format!("topic{index}"))
            .collect::<Vec<_>>();
        let chinese = (0..VOCAB)
            .map(|index| {
                // Two-character terms built from a fixed set of ideographs, so
                // bigram tokenization is exercised the way real queries are.
                let a = char::from_u32(0x4E00 + (index as u32 % 32)).unwrap_or('记');
                let b = char::from_u32(0x4E00 + ((index as u32 / 32) + 32)).unwrap_or('忆');
                format!("{a}{b}")
            })
            .collect::<Vec<_>>();
        Self { english, chinese }
    }

    /// Entry number `index` (deterministic, roughly 120–200 bytes).
    pub fn entry(&self, index: usize) -> Entry {
        let english = &self.english[index % VOCAB];
        let english2 = &self.english[(index * 7 + 3) % VOCAB];
        let chinese = &self.chinese[(index * 5 + 1) % VOCAB];
        let chinese2 = &self.chinese[(index * 11 + 7) % VOCAB];
        let content = format!(
            "semantic fact {index}: {english} relates to {english2}; \
             记忆条目{index}：{chinese}与{chinese2}相关，用户偏好使用中文回答。",
        );
        Entry { content }
    }

    /// A search query: English only, Chinese only, or mixed.
    pub fn query(&self, index: usize) -> String {
        match index % 3 {
            0 => self.english[index % VOCAB].clone(),
            1 => format!(
                "{} {}",
                self.chinese[index % VOCAB],
                self.chinese[(index + 9) % VOCAB]
            ),
            _ => format!(
                "{} {}",
                self.english[(index + 5) % VOCAB],
                self.chinese[index % VOCAB]
            ),
        }
    }
}
