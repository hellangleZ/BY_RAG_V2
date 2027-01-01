//! Contextual section-aware chunking (exact port of `data_loader.chunk_text`,
//! `split_into_sections` and `_chunk_plain_block` from feat `data_loader.py`).
//!
//! When chapter/section headings are detected (`# ...`, `第X章/节/条/款/回`,
//! `Chapter N`, `Section N`), text is split into `(section_title, section_body)`
//! pairs, preface text is labelled `序言/前言`, chunks never bleed across section
//! boundaries, and every chunk in a titled section is prefixed with
//! `[source_name | title]\n` (or `[title]\n` when `source_name` is `None`).
//!
//! Within one block, chunks end at the last paragraph/sentence separator in the
//! second half of the window and overlap by `min(chunk_size / 10, 200)` characters
//! (clamped to `0..=chunk_size / 2`), matching Python's character-count slicing.

use crate::error::{ApiError, ApiResult};

/// Smallest accepted chunk size.
pub const MIN_CHUNK_SIZE: usize = 100;
/// Largest accepted chunk size.
pub const MAX_CHUNK_SIZE: usize = 50_000;
/// Largest number of distinct chunk sizes accepted per request.
pub const MAX_CHUNK_SIZES: usize = 3;

/// Sentence separators, most preferred first (`_SENTENCE_SEPARATORS`).
const SENTENCE_SEPARATORS: [&str; 8] = ["\n\n", "。", "！", "？", "\n", ". ", "! ", "? "];

mod rules;
#[cfg(test)]
mod tests;

use rules::{heading_line_matches, strip_spaces};

/// Split `text` into `(section_title, section_body)` pairs
/// (port of `split_into_sections`).
pub fn split_into_sections(text: &str) -> Vec<(String, String)> {
    if strip_spaces(text).is_empty() {
        return Vec::new();
    }
    let matches = heading_line_matches(text);
    if matches.is_empty() {
        return vec![(String::new(), strip_spaces(text).to_string())];
    }

    let mut sections: Vec<(String, String)> = Vec::new();
    let preface = strip_spaces(&text[..matches[0].0]);
    if !preface.is_empty() {
        sections.push(("序言/前言".to_string(), preface.to_string()));
    }

    for (i, &(_, body_start)) in matches.iter().enumerate() {
        let title_start = matches[i].0;
        let raw_title = &text[title_start..body_start];
        let title = strip_spaces(strip_spaces(raw_title).trim_start_matches('#')).to_string();
        let body_end = matches.get(i + 1).map(|m| m.0).unwrap_or(text.len());
        let body = strip_spaces(&text[body_start..body_end]).to_string();
        if !body.is_empty() {
            sections.push((title, body));
        }
    }

    if sections.is_empty() {
        vec![(String::new(), strip_spaces(text).to_string())]
    } else {
        sections
    }
}

/// Port of `_chunk_plain_block(text, chunk_size, overlap)` (character counts).
fn chunk_plain_block(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    if chunk_size == 0 || strip_spaces(text).is_empty() {
        return Vec::new();
    }
    let char_len = text.chars().count();
    if char_len <= chunk_size {
        let stripped = strip_spaces(text);
        return if stripped.is_empty() {
            Vec::new()
        } else {
            vec![stripped.to_string()]
        };
    }

    let offsets: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
    let char_to_byte = |chars: usize| -> usize {
        offsets.get(chars).copied().unwrap_or(text.len())
    };
    let overlap = overlap.min(chunk_size / 2);

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < char_len {
        let mut end = (start + chunk_size).min(char_len);
        if end < char_len {
            let window = &text[char_to_byte(start)..char_to_byte(end)];
            let half = chunk_size / 2;
            for separator in SENTENCE_SEPARATORS {
                if let Some(position) = window.rfind(separator) {
                    let position_chars =
                        offsets.partition_point(|offset| *offset < char_to_byte(start) + position);
                    if position_chars > start + half {
                        end = position_chars + separator.chars().count();
                        break;
                    }
                }
            }
        }

        let chunk = strip_spaces(&text[char_to_byte(start)..char_to_byte(end)]);
        if !chunk.is_empty() {
            chunks.push(chunk.to_string());
        }
        if end >= char_len {
            break;
        }
        let next = end.saturating_sub(overlap);
        start = if next > start { next } else { end };
    }
    chunks
}

/// Split text into contextual chunks with an explicit optional `overlap`
/// (port of `data_loader.chunk_text(text, chunk_size, overlap, source_name)`).
///
/// `overlap = None` selects Python's default `min(chunk_size // 10, 200)` for
/// `chunk_size >= 100`, otherwise `0`, clamped to `chunk_size // 2`.
pub fn chunk_text_with_overlap(
    text: &str,
    chunk_size: usize,
    overlap: Option<usize>,
    source_name: Option<&str>,
) -> Vec<String> {
    if chunk_size == 0 || strip_spaces(text).is_empty() {
        return Vec::new();
    }
    let default_overlap = if chunk_size >= 100 {
        (chunk_size / 10).min(200)
    } else {
        0
    };
    let overlap = overlap.unwrap_or(default_overlap).min(chunk_size / 2);

    let sections = split_into_sections(text);
    let has_sections = sections.len() > 1 || sections.iter().any(|(title, _)| !title.is_empty());
    if !has_sections {
        return chunk_plain_block(text, chunk_size, overlap);
    }

    let mut chunks = Vec::new();
    for (title, body) in sections {
        let header = if title.is_empty() {
            String::new()
        } else {
            match source_name.filter(|name| !name.is_empty()) {
                Some(source) => format!("[{source} | {title}]\n"),
                None => format!("[{title}]\n"),
            }
        };
        let header_chars = header.chars().count();
        let effective_size = chunk_size.saturating_sub(header_chars).max(80);
        let effective_overlap = overlap.min(effective_size / 2);
        for piece in chunk_plain_block(&body, effective_size, effective_overlap) {
            if header.is_empty() {
                chunks.push(piece);
            } else {
                chunks.push(format!("{header}{piece}"));
            }
        }
    }
    chunks
}

/// Split `text` into contextual section-aware chunks with default overlap
/// (port of `data_loader.chunk_text(text, chunk_size)` with `source_name=None`).
///
/// Returns an empty vector for blank input or `chunk_size == 0`.
pub fn chunk_text(text: &str, chunk_size: usize) -> Vec<String> {
    chunk_text_with_overlap(text, chunk_size, None, None)
}

/// Like [`chunk_text`] with a source filename for `[source | section]` headers
/// (used by `data_loader.load_documents`).
pub fn chunk_text_for_source(text: &str, chunk_size: usize, source_name: &str) -> Vec<String> {
    chunk_text_with_overlap(text, chunk_size, None, Some(source_name))
}

/// Strictly parse a comma-separated `chunk_sizes` string.
///
/// Every entry must be an ASCII integer in `100..=50000`, and at most
/// [`MAX_CHUNK_SIZES`] entries are accepted; duplicates are collapsed while
/// preserving order. Anything else is a 422 — invalid entries are never
/// silently dropped.
pub fn parse_chunk_sizes(raw: &str) -> ApiResult<Vec<usize>> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).filter(|part| !part.is_empty()).collect();
    if parts.is_empty() {
        return Err(ApiError::unprocessable("No valid chunk_sizes provided."));
    }
    if parts.len() > MAX_CHUNK_SIZES {
        return Err(ApiError::unprocessable(format!(
            "At most {MAX_CHUNK_SIZES} chunk sizes are allowed (got {}).",
            parts.len()
        )));
    }
    let mut sizes: Vec<usize> = Vec::new();
    for part in parts {
        if part.len() > 9 || !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(ApiError::unprocessable(format!(
                "Invalid chunk size '{part}': must be a positive integer."
            )));
        }
        let size: usize = part.parse().map_err(|_| {
            ApiError::unprocessable(format!("Invalid chunk size '{part}': must be a positive integer."))
        })?;
        if !(MIN_CHUNK_SIZE..=MAX_CHUNK_SIZE).contains(&size) {
            return Err(ApiError::unprocessable(format!(
                "chunk size {size} is out of range [{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}]."
            )));
        }
        if !sizes.contains(&size) {
            sizes.push(size);
        }
    }
    Ok(sizes)
}
