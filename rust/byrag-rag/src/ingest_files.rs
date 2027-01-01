//! File extraction helpers (PDF/DOCX/CSV/TXT/MD). Owned by Worker B2.
//!
//! The implementation lives in [`crate::loader`] (shared with async job graph
//! extraction); this module re-exports the public surface and adds chunk-budget checks.

pub use crate::loader::{
    basename_of, check_extension_and_encoding, check_file_size, chunk_logical_documents,
    decode_with_charset, disambiguated_filename, extract_logical_documents, extract_plain_text,
    lowercase_extension, read_text_with_fallback, sha256_hex, validate_text_documents,
    LogicalDocument, SUPPORTED_EXTENSIONS,
};

use crate::chunking::chunk_text;
use crate::error::{ApiError, ApiResult};

/// Pre-compute total chunk count before any write (same budget rule as `build::validate`).
pub fn check_chunk_budget(
    texts: &[String],
    sizes: &[usize],
    max_chunks: usize,
) -> ApiResult<usize> {
    let total: usize = texts
        .iter()
        .map(|text| {
            sizes
                .iter()
                .map(|size| chunk_text(text, *size).len())
                .sum::<usize>()
        })
        .sum();
    if total > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "Upload would create {total} chunks, exceeding the limit of {max_chunks}. \
             Use larger chunk sizes or upload fewer/smaller documents."
        )));
    }
    Ok(total)
}
