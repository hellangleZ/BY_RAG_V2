//! Section-heading detection for Python's `_SECTION_HEADING_LINE_RE` in
//! `data_loader.py` (feat `85be72c` / `bf418cb`, snapshot `cf5edef`).
//!
//! ```text
//! ^\s*(?:#{1,6}\s+.+|第[一二三四五六七八九十百千0-9]+[章节条款回][^\n]{0,40}|Chapter\s+\d+[^\n]{0,60}|Section\s+\d+[^\n]{0,60})\s*$
//! ```
//! with `re.IGNORECASE | re.MULTILINE`.
//!
//! The matcher below reproduces Python's leftmost non-overlapping `finditer`
//! semantics, including greedy `\s*` crossing line breaks, `.` matching `\r`
//! (everything except `\n`), `$` matching before any `\n` in multiline mode,
//! Unicode `\s` (29 code points) and Unicode `\d` (680 code points).

/// `true` for the characters Python's `\s` matches (29 code points).
pub(super) fn is_space(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0009..=0x000D |
        0x001C..=0x0020 |
        0x0085..=0x0085 |
        0x00A0..=0x00A0 |
        0x1680..=0x1680 |
        0x2000..=0x200A |
        0x2028..=0x2029 |
        0x202F..=0x202F |
        0x205F..=0x205F |
        0x3000..=0x3000
    )
}

/// Trim the characters [`is_space`] accepts, like Python's `str.strip()`.
pub(super) fn strip_spaces(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// `true` for `[一二三四五六七八九十百千0-9]`.
fn is_cn_numeral(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0030..=0x0039 |
        0x4E00..=0x4E00 |
        0x4E03..=0x4E03 |
        0x4E09..=0x4E09 |
        0x4E5D..=0x4E5D |
        0x4E8C..=0x4E8C |
        0x4E94..=0x4E94 |
        0x516B..=0x516B |
        0x516D..=0x516D |
        0x5341..=0x5341 |
        0x5343..=0x5343 |
        0x56DB..=0x56DB |
        0x767E..=0x767E
    )
}

/// `true` for `[章节条款回]`.
fn is_cn_mark(ch: char) -> bool {
    matches!(
        ch as u32,
        0x56DE..=0x56DE | 0x6761..=0x6761 | 0x6B3E..=0x6B3E | 0x7AE0..=0x7AE0 | 0x8282..=0x8282
    )
}

/// Characters accepted by `\d` (Python `re` Unicode decimal digits).
fn is_decimal_digit(ch: char) -> bool {
    matches!(
        ch as u32,
        0x0030..=0x0039 |
        0x0660..=0x0669 |
        0x06F0..=0x06F9 |
        0x07C0..=0x07C9 |
        0x0966..=0x096F |
        0x09E6..=0x09EF |
        0x0A66..=0x0A6F |
        0x0AE6..=0x0AEF |
        0x0B66..=0x0B6F |
        0x0BE6..=0x0BEF |
        0x0C66..=0x0C6F |
        0x0CE6..=0x0CEF |
        0x0D66..=0x0D6F |
        0x0DE6..=0x0DEF |
        0x0E50..=0x0E59 |
        0x0ED0..=0x0ED9 |
        0x0F20..=0x0F29 |
        0x1040..=0x1049 |
        0x1090..=0x1099 |
        0x17E0..=0x17E9 |
        0x1810..=0x1819 |
        0x1946..=0x194F |
        0x19D0..=0x19D9 |
        0x1A80..=0x1A89 |
        0x1A90..=0x1A99 |
        0x1B50..=0x1B59 |
        0x1BB0..=0x1BB9 |
        0x1C40..=0x1C49 |
        0x1C50..=0x1C59 |
        0xA620..=0xA629 |
        0xA8D0..=0xA8D9 |
        0xA900..=0xA909 |
        0xA9D0..=0xA9D9 |
        0xA9F0..=0xA9F9 |
        0xAA50..=0xAA59 |
        0xABF0..=0xABF9 |
        0xFF10..=0xFF19 |
        0x104A0..=0x104A9 |
        0x10D30..=0x10D39 |
        0x11066..=0x1106F |
        0x110F0..=0x110F9 |
        0x11136..=0x1113F |
        0x111D0..=0x111D9 |
        0x112F0..=0x112F9 |
        0x11450..=0x11459 |
        0x114D0..=0x114D9 |
        0x11650..=0x11659 |
        0x116C0..=0x116C9 |
        0x11730..=0x11739 |
        0x118E0..=0x118E9 |
        0x11950..=0x11959 |
        0x11C50..=0x11C59 |
        0x11D50..=0x11D59 |
        0x11DA0..=0x11DA9 |
        0x11F50..=0x11F59 |
        0x16A60..=0x16A69 |
        0x16AC0..=0x16AC9 |
        0x16B50..=0x16B59 |
        0x1D7CE..=0x1D7FF |
        0x1E140..=0x1E149 |
        0x1E2F0..=0x1E2F9 |
        0x1E4F0..=0x1E4F9 |
        0x1E950..=0x1E959 |
        0x1FBF0..=0x1FBF9
    )
}

/// Accepted characters at each position of `Chapter` under `IGNORECASE`.
const CHAPTER_LETTERS: [&[char]; 7] = [
    &['\u{43}', '\u{63}'],
    &['\u{48}', '\u{68}'],
    &['\u{41}', '\u{61}'],
    &['\u{50}', '\u{70}'],
    &['\u{54}', '\u{74}'],
    &['\u{45}', '\u{65}'],
    &['\u{52}', '\u{72}'],
];

/// Accepted characters at each position of `Section` under `IGNORECASE`
/// (includes Python's extra case-fold mappings `ſ` for `s` and `İ`/`ı` for `i`).
const SECTION_LETTERS: [&[char]; 7] = [
    &['\u{53}', '\u{73}', '\u{17f}'],
    &['\u{45}', '\u{65}'],
    &['\u{43}', '\u{63}'],
    &['\u{54}', '\u{74}'],
    &['\u{49}', '\u{69}', '\u{130}', '\u{131}'],
    &['\u{4f}', '\u{6f}'],
    &['\u{4e}', '\u{6e}'],
];

fn next_char(text: &str, pos: usize) -> Option<(char, usize)> {
    text.get(pos..)?.chars().next().map(|ch| (ch, pos + ch.len_utf8()))
}

/// All positions reachable from `pos` by consuming `0..` whitespace chars,
/// ordered longest-first (greedy `\s*` backtracking order).
fn space_positions(text: &str, pos: usize) -> Vec<usize> {
    let mut out = vec![pos];
    let mut cur = pos;
    while let Some((ch, next)) = next_char(text, cur) {
        if !is_space(ch) {
            break;
        }
        out.push(next);
        cur = next;
    }
    out.reverse();
    out
}

/// Byte position just before the next `\n` at or after `pos`, or `text.len()`.
fn line_end(text: &str, pos: usize) -> usize {
    text[pos..].find('\n').map(|rel| pos + rel).unwrap_or(text.len())
}

/// `true` when Python's `$` (with `re.MULTILINE`) matches at byte offset `pos`.
fn dollar_at(text: &str, pos: usize) -> bool {
    pos == text.len() || (pos < text.len() && text.as_bytes()[pos] == b'\n')
}

/// Greedy `\s*$` from `start`: returns the end position Python would pick.
fn match_trailing_space_dollar(text: &str, start: usize) -> Option<usize> {
    space_positions(text, start)
        .into_iter()
        .find(|&p| dollar_at(text, p))
}

fn match_letter_word(text: &str, pos: usize, letters: &[&[char]]) -> Option<usize> {
    let mut rest = &text[pos..];
    for accepted in letters {
        let ch = rest.chars().next()?;
        if !accepted.contains(&ch) {
            return None;
        }
        rest = &rest[ch.len_utf8()..];
    }
    Some(text.len() - rest.len())
}

/// Position after `[^\n]{0,limit}` backtracking from `start` with `taken` characters already consumed.
fn not_newline_positions(text: &str, start: usize, limit: usize) -> Vec<usize> {
    let mut out = vec![start];
    let mut cur = start;
    for _ in 0..limit {
        match next_char(text, cur) {
            Some((ch, next)) if ch != '\n' => {
                out.push(next);
                cur = next;
            }
            _ => break,
        }
    }
    out.reverse();
    out
}

/// Try `_SECTION_HEADING_LINE_RE` anchored at `^` position `start`.
fn match_heading_at(text: &str, start: usize) -> Option<(usize, usize)> {
    for s in space_positions(text, start) {
        // Branch 1: `#{1,6}\s+.+` followed by `\s*$`.
        if text.as_bytes().get(s) == Some(&b'#') {
            let hashes = text[s..].bytes().take_while(|b| *b == b'#').count().min(6);
            if hashes >= 1 {
                let after_hashes = s + hashes;
                // `space_positions` is longest-first (greedy `\s+` backtracking).
                for w in space_positions(text, after_hashes) {
                    if w <= after_hashes {
                        continue;
                    }
                    let le = line_end(text, w);
                    if w >= le {
                        continue;
                    }
                    // Greedy `.+` consumes to `le`; `\s*$` then consumes to its match end.
                    if let Some(e) = match_trailing_space_dollar(text, le) {
                        return Some((start, e));
                    }
                }
            }
        }

        // Branch 2: `第[一二三四五六七八九十百千0-9]+[章节条款回][^\n]{0,40}`.
        if text[s..].starts_with('第') {
            let mut cur = s + '第'.len_utf8();
            while let Some((ch, next)) = next_char(text, cur) {
                if !is_cn_numeral(ch) {
                    break;
                }
                cur = next;
            }
            if cur > s + '第'.len_utf8() {
                if let Some((mark, after_mark)) = next_char(text, cur) {
                    if is_cn_mark(mark) {
                        for t in not_newline_positions(text, after_mark, 40) {
                            if let Some(e) = match_trailing_space_dollar(text, t) {
                                return Some((start, e));
                            }
                        }
                    }
                }
            }
        }

        // Branches 3 & 4: `Chapter\s+\d+[^\n]{0,60}` and `Section\s+\d+[^\n]{0,60}`.
        for word in [CHAPTER_LETTERS, SECTION_LETTERS] {
            let Some(after_word) = match_letter_word(text, s, &word) else {
                continue;
            };
            // `space_positions` is already longest-first with distinct positions.
            let ws: Vec<usize> = space_positions(text, after_word)
                .into_iter()
                .filter(|&w| w > after_word)
                .collect();
            for w in ws {
                let mut digits = Vec::new();
                let mut cur = w;
                while let Some((ch, next)) = next_char(text, cur) {
                    if !is_decimal_digit(ch) {
                        break;
                    }
                    digits.push(next);
                    cur = next;
                }
                digits.reverse();
                for d in digits {
                    for t in not_newline_positions(text, d, 60) {
                        if let Some(e) = match_trailing_space_dollar(text, t) {
                            return Some((start, e));
                        }
                    }
                }
            }
        }
    }
    None
}

/// Port of `re.compile(_SECTION_HEADING_LINE_RE, re.I | re.M).finditer(text)`:
/// returns non-overlapping `(start_byte, end_byte)` spans in ascending order.
pub(super) fn heading_line_matches(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut scan_from = 0usize;
    let mut pos = 0usize;
    while pos <= text.len() {
        let is_line_start = pos == 0 || (pos <= bytes.len() && bytes[pos - 1] == b'\n');
        if is_line_start && pos >= scan_from {
            if let Some((m_start, m_end)) = match_heading_at(text, pos) {
                if m_end >= scan_from {
                    out.push((m_start, m_end));
                    scan_from = m_end;
                    pos = m_end;
                    continue;
                }
            }
        }
        if pos == text.len() {
            break;
        }
        let step = text[pos..].chars().next().map(char::len_utf8).unwrap_or(1);
        pos += step;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_and_heading_matches_follow_python_semantics() {
        let m = heading_line_matches("# A\nbody");
        assert_eq!(m, vec![(0, 3)]);
        let m = heading_line_matches("a\n\n# B\nbody");
        assert_eq!(m, vec![(2, 6)]);
        assert_eq!(heading_line_matches("#\n"), vec![]);
        assert_eq!(heading_line_matches("#  \nfoo"), vec![(0, 7)]);
        assert_eq!(heading_line_matches("#\nfoo"), vec![(0, 5)]);
        assert_eq!(heading_line_matches("第一章 标题\r\n正文"), vec![(0, 17)]);
        assert_eq!(
            heading_line_matches("# A\n\n# B\nx"),
            vec![(0, 4), (4, 8)]
        );
        assert_eq!(
            heading_line_matches("# 1\n\n\n# 2\nx"),
            vec![(0, 5), (5, 9)]
        );
    }

    #[test]
    fn unicode_classes_are_exact() {
        assert!(is_space(' '));
        assert!(is_space('\u{1f}'));
        assert!(!is_space('\u{200b}'));
        assert!(is_decimal_digit('9'));
        assert!(is_decimal_digit('９'));
        assert!(!is_decimal_digit('²'));
        assert!(is_cn_numeral('十'));
        assert!(!is_cn_numeral('零'));
        assert!(is_cn_mark('回'));
    }
}
