//! Section- and sentence-boundary-aware chunking (port of `data_loader.chunk_text`).
//!
//! Chunk sizes are character counts. A chunk ends at a major section heading
//! when one sits in the second half of the window, otherwise at the last
//! paragraph / sentence separator in that half; otherwise at the window edge.
//! Consecutive chunks overlap by `min(chunk_size / 10, 200)` characters.

use crate::error::{ApiError, ApiResult};

/// Smallest accepted chunk size.
pub const MIN_CHUNK_SIZE: usize = 100;
/// Largest accepted chunk size.
pub const MAX_CHUNK_SIZE: usize = 50_000;
/// Largest number of distinct chunk sizes accepted per request.
pub const MAX_CHUNK_SIZES: usize = 3;

/// Sentence separators, most preferred first.
const SENTENCE_SEPARATORS: [&str; 8] = ["\n\n", "。", "！", "？", "\n", ". ", "! ", "? "];

mod rules;
#[cfg(test)]
mod tests;

use rules::{section_boundaries, section_follows, strip_spaces};

/// Split `text` into chunks of at most `chunk_size` characters with overlap.
///
/// Returns an empty vector for blank input. `chunk_size` must be positive.
pub fn chunk_text(text: &str, chunk_size: usize) -> Vec<String> {
    if chunk_size == 0 {
        return Vec::new();
    }
    if strip_spaces(text).is_empty() {
        return Vec::new();
    }
    if text.chars().count() <= chunk_size {
        return vec![strip_spaces(text).to_string()];
    }

    let overlap = if chunk_size >= 100 {
        (chunk_size / 10).min(200)
    } else {
        0
    };
    let boundaries = section_boundaries(text);
    // Byte offset of every character boundary, so a character count maps to bytes.
    let offsets: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
    let char_to_byte = |chars: usize| -> usize {
        offsets
            .get(chars)
            .copied()
            .unwrap_or(text.len())
    };
    let char_len = offsets.len();

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < char_len {
        let mut end = (start + chunk_size).min(char_len);
        if end < char_len {
            let window_start = char_to_byte(start);
            let window_end = char_to_byte(end);
            let half = chunk_size / 2;
            let mut snapped = false;

            // The last boundary in the window's second half. Boundaries are sorted,
            // so everything before `window_end` is a candidate and the walk stops as
            // soon as one falls into the first half. A candidate only counts if its
            // heading also starts inside the window.
            let candidates = boundaries.partition_point(|boundary| *boundary < window_end);
            for boundary in boundaries[..candidates].iter().rev() {
                let boundary_chars = offsets.partition_point(|offset| *offset < *boundary);
                if boundary_chars <= start + half {
                    break;
                }
                if !section_follows(text, *boundary + 1, window_end) {
                    continue;
                }
                end = boundary_chars;
                snapped = true;
                break;
            }

            if !snapped {
                let window = &text[window_start..window_end];
                for separator in SENTENCE_SEPARATORS {
                    if let Some(position) = window.rfind(separator) {
                        let position_chars = offsets.partition_point(|offset| *offset < window_start + position);
                        if position_chars > start + half {
                            end = position_chars + separator.chars().count();
                            break;
                        }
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

/// Strictly parse a comma-separated `chunk_sizes` string.
///
/// Every entry must be an ASCII integer in `1..=10000`, and at most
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
