//! File loading and chunking helpers — port of Python `data_loader.py`.
//! Owned by Worker B2.

use std::io::{Cursor, Read};
use std::path::Path;

use encoding_rs::{Encoding, GB18030, GBK, UTF_8};
use quick_xml::events::Event;
use quick_xml::Reader;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::build::document_id;
use crate::chunking::chunk_text_for_source;
use crate::corpus::Chunk;
use crate::error::{ApiError, ApiResult};
use crate::util::{char_len, MAX_DOCX_XML_BYTES, MAX_EXTRACTED_TEXT_CHARS};

/// Extensions natively supported by Python `data_loader.load_documents`.
pub const SUPPORTED_EXTENSIONS: [&str; 5] = [".csv", ".pdf", ".docx", ".txt", ".md"];
/// Binary archive / executable extensions that are always rejected (422).
const FORBIDDEN_BINARY_EXTENSIONS: [&str; 9] = [
    ".exe", ".zip", ".gz", ".png", ".jpg", ".jpeg", ".dll", ".msi", ".tar",
];

/// A logical document extracted from one input file (CSV expands to one per row).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LogicalDocument {
    /// Document id (`basename` or CSV row id).
    pub id: String,
    /// Extracted text.
    pub text: String,
    /// Source file basename (the stored filename).
    pub source: String,
}

/// SHA-256 hex digest of raw bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Basename of an uploaded filename (strips both `/` and `\` components).
pub fn basename_of(filename: &str) -> String {
    filename
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default()
        .trim()
        .to_string()
}

/// Lowercase file extension including the dot (e.g. `.TXT` → `.txt`).
pub fn lowercase_extension(filename: &str) -> String {
    let base = basename_of(filename);
    match base.rfind('.') {
        Some(pos) if pos > 0 => base[pos..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// Verify file byte size against `max_bytes`; returns 413 message on overflow.
pub fn check_file_size(
    name: &str,
    len: usize,
    max_bytes: usize,
    max_mb: usize,
) -> Result<(), String> {
    if len > max_bytes {
        return Err(format!("File {name} exceeds {max_mb}MB limit"));
    }
    Ok(())
}

/// Validate extension rules compatible with both Python (`Unsupported file type: …` for
/// explicit binary types like `.exe`) and Rust (`UTF-8` error for invalid binary `.bin`/extension-less data).
///
/// - `.csv`/`.pdf`/`.docx`/`.txt`/`.md` (case-insensitive) → accepted.
/// - Known binary extensions (`.exe`, `.zip`, `.png`, …) → `Unsupported file type: {name}`.
/// - Any other extension (including `.bin` or none): accepted when bytes are valid UTF-8
///   (after optional BOM); otherwise rejected with a message containing `UTF-8`.
pub fn check_extension_and_encoding(filename: &str, bytes: &[u8]) -> ApiResult<String> {
    let ext = lowercase_extension(filename);
    if SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
        return Ok(ext);
    }
    if FORBIDDEN_BINARY_EXTENSIONS.contains(&ext.as_str()) {
        return Err(ApiError::unprocessable(format!(
            "Unsupported file type: {filename}"
        )));
    }
    // Strip the optional UTF-8 BOM first, then require the remainder to be real UTF-8:
    // a BOM followed by arbitrary binary garbage must NOT bypass the UTF-8 check.
    let after_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if std::str::from_utf8(after_bom).is_ok() {
        return Ok(ext);
    }
    Err(ApiError::unprocessable(format!(
        "File {filename} is not valid UTF-8 text"
    )))
}

/// Port of `_read_text_with_fallback`: UTF-8 (strip BOM) → GB18030 → GBK → Latin-1.
pub fn read_text_with_fallback(bytes: &[u8]) -> String {
    let without_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if let Ok(text) = std::str::from_utf8(without_bom) {
        return text.to_string();
    }
    for encoding in [GB18030, GBK] {
        if let Some(text) = encoding.decode_without_bom_handling_and_without_replacement(bytes) {
            return strip_utf8_bom(&text).to_string();
        }
    }
    // Last-resort Latin-1 (ISO-8859-1) maps each byte to its code point, matching Python latin-1.
    bytes.iter().map(|&b| char::from(b)).collect()
}

fn strip_utf8_bom(text: &str) -> &str {
    text.strip_prefix('\u{FEFF}').unwrap_or(text)
}

/// Decode response bytes using an HTTP charset label (falls back to UTF-8 lossy).
pub fn decode_with_charset(bytes: &[u8], charset: Option<&str>) -> String {
    if let Some(label) = charset {
        if let Some(encoding) = Encoding::for_label(label.trim().as_bytes()) {
            if encoding == UTF_8 {
                return String::from_utf8_lossy(bytes).into_owned();
            }
            let (cow, _) = encoding.decode_without_bom_handling(bytes);
            return cow.into_owned();
        }
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// Maximum number of zip entries a `.docx` archive may declare before we reject it
/// defensively (prevents central-directory / entry-scan DoS on crafted archives).
const MAX_DOCX_ZIP_ENTRIES: usize = 10_000;
/// Total uncompressed byte budget across all entries read from one `.docx` archive.
const MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES: u64 = 2 * MAX_DOCX_XML_BYTES as u64;

/// Stream a bounded reader into `Vec<u8>`, never trusting header `size()` alone.
pub(crate) fn read_bounded<R: Read>(reader: R, cap: u64, message: &str) -> Result<Vec<u8>, String> {
    let mut limited = reader.take(cap.saturating_add(1));
    let mut out = Vec::new();
    limited
        .read_to_end(&mut out)
        .map_err(|err| format!("{message}: {err}"))?;
    if out.len() as u64 > cap {
        return Err(message.to_string());
    }
    Ok(out)
}

/// Read `word/document.xml` from a `.docx` archive under strict uncompressed limits.
///
/// Never trusts `ZipFile::size()` alone: actual decompression streams through
/// `.take(cap + 1)` so a forged header or high-ratio deflate stream cannot allocate
/// unbounded memory. `word/document.xml` is capped at `MAX_DOCX_XML_BYTES` and the
/// total uncompressed bytes read across all entries stay under `2 * MAX_DOCX_XML_BYTES`.
pub(crate) fn read_docx_document_xml(bytes: &[u8]) -> Result<Vec<u8>, String> {
    let cursor = Cursor::new(bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|err| format!("DOCX zip error: {err}"))?;
    if archive.len() > MAX_DOCX_ZIP_ENTRIES {
        return Err(format!(
            "DOCX archive exceeds maximum entry count ({MAX_DOCX_ZIP_ENTRIES})"
        ));
    }
    let mut total_read: u64 = 0;
    let entry = archive
        .by_name("word/document.xml")
        .map_err(|err| format!("DOCX file has no word/document.xml: {err}"))?;
    // Early header sanity check (actual `.take` bound below is still authoritative).
    if entry.size() > MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES {
        return Err("DOCX document.xml exceeds uncompressed size limit".to_string());
    }
    let per_entry_cap = (MAX_DOCX_XML_BYTES as u64).min(MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES);
    let xml = read_bounded(
        entry,
        per_entry_cap,
        "DOCX document.xml exceeds uncompressed size limit",
    )?;
    total_read = total_read.saturating_add(xml.len() as u64);
    if total_read > MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES {
        return Err("DOCX uncompressed size limit exceeded".to_string());
    }
    Ok(xml)
}

/// Reject extracted text whose character count exceeds `MAX_EXTRACTED_TEXT_CHARS`.
///
/// Uses `chars().take(max + 1).count()` so an ASCII string stops counting after
/// `max + 1` characters without scanning a giant buffer unnecessarily.
pub fn check_extracted_text_limit(text: &str) -> ApiResult<()> {
    if text.chars().take(MAX_EXTRACTED_TEXT_CHARS + 1).count() > MAX_EXTRACTED_TEXT_CHARS {
        return Err(ApiError::unprocessable(format!(
            "Extracted text exceeds the {MAX_EXTRACTED_TEXT_CHARS} character limit."
        )));
    }
    Ok(())
}

/// Truncate `text` in place to at most `MAX_EXTRACTED_TEXT_CHARS` characters.
pub fn cap_text_chars(text: &mut String) {
    if let Some((byte_idx, _)) = text.char_indices().nth(MAX_EXTRACTED_TEXT_CHARS) {
        text.truncate(byte_idx);
    }
}

/// Parse CSV bytes into logical documents (port of `load_documents_from_csv`).
pub fn load_documents_from_csv(filename: &str, bytes: &[u8]) -> ApiResult<Vec<LogicalDocument>> {
    let basename = basename_of(filename);
    let text = read_text_with_fallback(bytes);
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .trim(csv::Trim::None)
        .from_reader(text.as_bytes());

    let headers: Vec<String> = match reader.headers() {
        Ok(record) => record
            .iter()
            .enumerate()
            .map(|(idx, field)| {
                let trimmed = field.trim();
                if idx == 0 {
                    trimmed.trim_start_matches('\u{FEFF}').trim().to_string()
                } else {
                    trimmed.to_string()
                }
            })
            .collect(),
        Err(_) => return Ok(Vec::new()),
    };
    if headers.is_empty() || headers.iter().all(String::is_empty) {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    let mut total_chars: usize = 0;
    for (row_idx, record) in reader.records().enumerate() {
        let record = match record {
            Ok(record) => record,
            Err(_) => continue,
        };
        let mut pairs: Vec<(String, String)> = Vec::new();
        for (col_idx, key) in headers.iter().enumerate() {
            if key.is_empty() {
                continue;
            }
            let value = record.get(col_idx).unwrap_or("").trim().to_string();
            pairs.push((key.clone(), value));
        }
        if !pairs.iter().any(|(_, value)| !value.is_empty()) {
            continue;
        }
        let get_field = |name: &str| -> Option<&str> {
            pairs
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, value)| value.as_str())
        };
        // Feat `data_loader.load_documents_from_csv`: external CSV ids are not
        // globally unique, so every row id is `{basename}_row_{row_idx}`.
        let doc_id = format!("{basename}_row_{row_idx}");
        let body = match get_field("text") {
            Some(text) if !text.is_empty() => text.to_string(),
            _ => {
                let parts: Vec<String> = pairs
                    .iter()
                    .filter(|(key, value)| key != "id" && !value.is_empty())
                    .map(|(key, value)| format!("{key}: {value}"))
                    .collect();
                parts.join(" | ")
            }
        };
        if !body.trim().is_empty() {
            if total_chars >= MAX_EXTRACTED_TEXT_CHARS {
                break;
            }
            total_chars = total_chars.saturating_add(body.chars().count());
            out.push(LogicalDocument {
                id: doc_id,
                text: body,
                source: basename.clone(),
            });
        }
    }
    Ok(out)
}

/// Extract text from a PDF in memory (`lopdf`), joining non-empty pages with `\n\n`.
pub fn load_documents_from_pdf(filename: &str, bytes: &[u8]) -> ApiResult<Vec<LogicalDocument>> {
    let basename = basename_of(filename);
    let doc = lopdf::Document::load_mem(bytes).map_err(|err| {
        ApiError::unprocessable(format!("Unable to read PDF file {basename}: {err}"))
    })?;
    let pages: Vec<u32> = doc.get_pages().into_keys().collect();
    let mut texts = Vec::new();
    for page in pages {
        match doc.extract_text(&[page]) {
            Ok(text) => {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    texts.push(trimmed.to_string());
                }
            }
            Err(err) => {
                tracing::debug!(page, error = %err, "PDF page text extraction failed");
            }
        }
    }
    let mut text = texts.join("\n\n");
    cap_text_chars(&mut text);
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    check_extracted_text_limit(&text)?;
    Ok(vec![LogicalDocument {
        id: basename.clone(),
        text,
        source: basename,
    }])
}

#[derive(Default)]
struct ParaCollector {
    text: String,
    in_text_tag: bool,
}

impl ParaCollector {
    fn finish(&mut self) -> String {
        let out = self.text.trim().to_string();
        self.text.clear();
        self.in_text_tag = false;
        out
    }
}

/// Render `word/document.xml` into body paragraphs then table rows (port of python-docx order).
fn parse_docx_xml(xml: &[u8]) -> ApiResult<String> {
    let mut reader = Reader::from_reader(xml);
    reader.config_mut().trim_text(false);
    reader.config_mut().expand_empty_elements = false;

    let mut body_depth: usize = 0;
    let mut in_body = false;
    let mut table_depth: usize = 0;
    let mut row_depth: usize = 0;
    let mut cell_depth: usize = 0;

    let mut paragraphs: Vec<String> = Vec::new();
    let mut table_rows: Vec<String> = Vec::new();

    let mut para = ParaCollector::default();
    let mut in_para = false;
    let mut cell_text = String::new();
    let mut row_cells: Vec<String> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let local = e.local_name().into_inner().to_vec();
                if local.as_slice() == b"body" {
                    in_body = true;
                    body_depth = 1;
                } else if in_body {
                    body_depth += 1;
                    match local.as_slice() {
                        b"tbl" => table_depth += 1,
                        b"tr" if table_depth > 0 => {
                            row_depth += 1;
                            if row_depth == 1 {
                                row_cells.clear();
                            }
                        }
                        b"tc" if table_depth > 0 && row_depth > 0 => {
                            cell_depth += 1;
                            if cell_depth == 1 {
                                cell_text.clear();
                            }
                        }
                        b"p" => {
                            in_para = true;
                            para.text.clear();
                            para.in_text_tag = false;
                        }
                        b"t" if in_para => para.in_text_tag = true,
                        b"tab" if in_para => para.text.push(' '),
                        b"br" | b"cr" if in_para => para.text.push('\n'),
                        _ => {}
                    }
                }
            }
            Ok(Event::Empty(e)) if in_body && in_para => {
                let local = e.local_name().into_inner().to_vec();
                match local.as_slice() {
                    b"tab" => para.text.push(' '),
                    b"br" | b"cr" => para.text.push('\n'),
                    _ => {}
                }
            }
            Ok(Event::Text(t)) if in_para && para.in_text_tag => {
                if let Ok(text) = t.unescape() {
                    para.text.push_str(&text);
                }
            }
            Ok(Event::End(e)) => {
                let local = e.local_name().into_inner().to_vec();
                if !in_body {
                    continue;
                }
                match local.as_slice() {
                    b"t" if in_para => para.in_text_tag = false,
                    b"p" if in_para => {
                        let finished = para.finish();
                        in_para = false;
                        if !finished.is_empty() {
                            if table_depth > 0 && cell_depth > 0 {
                                if !cell_text.is_empty() {
                                    cell_text.push('\n');
                                }
                                cell_text.push_str(&finished);
                            } else if table_depth == 0 {
                                paragraphs.push(finished);
                            }
                        }
                    }
                    b"tc" if table_depth > 0 && cell_depth > 0 => {
                        cell_depth -= 1;
                        if cell_depth == 0 {
                            let trimmed = cell_text.trim().to_string();
                            if !trimmed.is_empty() {
                                row_cells.push(trimmed);
                            }
                        }
                    }
                    b"tr" if table_depth > 0 && row_depth > 0 => {
                        row_depth -= 1;
                        if row_depth == 0 && !row_cells.is_empty() {
                            table_rows.push(row_cells.join(" | "));
                        }
                    }
                    b"tbl" if table_depth > 0 => table_depth -= 1,
                    _ => {}
                }
                if local.as_slice() == b"body" {
                    in_body = false;
                    body_depth = 0;
                } else {
                    body_depth = body_depth.saturating_sub(1);
                }
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(ApiError::unprocessable(format!(
                    "Invalid DOCX document XML: {err}"
                )));
            }
            _ => {}
        }
    }

    let mut blocks = paragraphs;
    blocks.extend(table_rows);
    Ok(blocks.join("\n\n"))
}

/// Extract paragraphs and tables from a `.docx` archive (`word/document.xml`).
pub fn load_documents_from_docx(filename: &str, bytes: &[u8]) -> ApiResult<Vec<LogicalDocument>> {
    let basename = basename_of(filename);
    let xml = read_docx_document_xml(bytes)
        .map_err(|err| ApiError::unprocessable(format!("Unable to open DOCX file {basename}: {err}")))?;
    let mut text = parse_docx_xml(&xml)?;
    cap_text_chars(&mut text);
    if text.trim().is_empty() {
        return Ok(Vec::new());
    }
    check_extracted_text_limit(&text)?;
    Ok(vec![LogicalDocument {
        id: basename.clone(),
        text,
        source: basename,
    }])
}

/// Extract logical documents from raw file bytes (dispatches by extension).
///
/// Non-CSV documents get `id = document_id(source)` (sanitized basename, `..` stripped)
/// so chunk ids match `<source>_size_<n>_chunk_<i>` for normal filenames, while CSV
/// row documents keep Python's `{row_id}` / `{basename}_row_{idx}` ids.
pub fn extract_logical_documents(filename: &str, bytes: &[u8]) -> ApiResult<Vec<LogicalDocument>> {
    let source = basename_of(filename);
    if source.is_empty() {
        return Err(ApiError::unprocessable("Empty filename."));
    }
    let ext = check_extension_and_encoding(&source, bytes)?;
    match ext.as_str() {
        ".csv" => {
            let docs = load_documents_from_csv(&source, bytes)?;
            for doc in &docs {
                check_extracted_text_limit(&doc.text)?;
            }
            Ok(docs)
        }
        ".pdf" => load_documents_from_pdf(&source, bytes),
        ".docx" => load_documents_from_docx(&source, bytes),
        _ => {
            let mut text = read_text_with_fallback(bytes);
            cap_text_chars(&mut text);
            if text.trim().is_empty() {
                return Ok(Vec::new());
            }
            check_extracted_text_limit(&text)?;
            Ok(vec![LogicalDocument {
                id: source.clone(),
                text,
                source,
            }])
        }
    }
}

/// Extract plain text from a single non-CSV file (used by graph builds on staged files).
pub fn extract_plain_text(filename: &str, bytes: &[u8]) -> ApiResult<String> {
    let docs = extract_logical_documents(filename, bytes)?;
    let mut text = docs
        .into_iter()
        .map(|doc| doc.text)
        .collect::<Vec<_>>()
        .join("\n\n");
    cap_text_chars(&mut text);
    check_extracted_text_limit(&text)?;
    Ok(text)
}

/// Chunk logical documents across all chunk sizes (port of `load_documents` chunk loop).
///
/// Uses contextual section-aware `chunk_text` with `source_name = doc.source` so
/// section chunks carry `[source | section]` headers. Chunk ids are
/// `"{doc.id}_size_{size}_chunk_{idx}"` (deduplicated sizes, first-seen order, like
/// Python `dict.fromkeys(chunk_sizes)`); `source` is the source filename.
pub fn chunk_logical_documents(docs: &[LogicalDocument], sizes: &[usize]) -> Vec<Chunk> {
    let mut chunks = Vec::new();
    for doc in docs {
        let doc_id = if doc.id == doc.source {
            document_id(&doc.id).unwrap_or_else(|_| doc.id.clone())
        } else {
            doc.id.clone()
        };
        let mut seen_sizes: Vec<usize> = Vec::new();
        for &size in sizes {
            if seen_sizes.contains(&size) {
                continue;
            }
            seen_sizes.push(size);
            for (index, text) in chunk_text_for_source(&doc.text, size, &doc.source).into_iter().enumerate() {
                chunks.push(Chunk {
                    id: format!("{doc_id}_size_{size}_chunk_{index}"),
                    source: doc.source.clone(),
                    chunk_size: size,
                    text,
                });
            }
        }
    }
    chunks
}

/// Validate common text-document fields for JSON builds (`build::validate` rules).
pub fn validate_text_documents(
    docs: &[(String, String)],
    max_document_chars: usize,
) -> ApiResult<Vec<String>> {
    if docs.is_empty() {
        return Err(ApiError::unprocessable(
            "At least one document is required.",
        ));
    }
    if docs.len() > crate::build::MAX_DOCUMENTS {
        return Err(ApiError::unprocessable(format!(
            "At most {} documents are allowed per build (got {}).",
            crate::build::MAX_DOCUMENTS,
            docs.len()
        )));
    }
    let mut ids = Vec::with_capacity(docs.len());
    let mut seen = std::collections::HashSet::new();
    for (name, text) in docs {
        let doc_id = document_id(name)?;
        if !seen.insert(doc_id.clone()) {
            return Err(ApiError::unprocessable(format!(
                "Duplicate document name: {doc_id}"
            )));
        }
        if text.trim().is_empty() {
            return Err(ApiError::unprocessable(format!(
                "Document {doc_id} has no text."
            )));
        }
        if char_len(text) > max_document_chars {
            return Err(ApiError::unprocessable(format!(
                "Document {doc_id} exceeds the {max_document_chars} character limit."
            )));
        }
        ids.push(doc_id);
    }
    Ok(ids)
}

/// Path stem and extension helpers for `<stem>_<hash8><ext>` disambiguation.
pub fn disambiguated_filename(filename: &str, hash: &str) -> String {
    let base = basename_of(filename);
    let short = hash.get(..8).unwrap_or(hash);
    match Path::new(&base).file_stem().and_then(|s| s.to_str()) {
        Some(stem) if !stem.is_empty() && base.contains('.') => {
            let ext = lowercase_or_preserve_ext(&base);
            format!("{stem}_{short}{ext}")
        }
        _ => format!("{base}_{short}"),
    }
}

fn lowercase_or_preserve_ext(base: &str) -> String {
    match base.rfind('.') {
        Some(pos) if pos > 0 => base[pos..].to_string(),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_doc_ids_are_row_index_based_and_unique_across_files() {
        let docs = extract_logical_documents("a.csv", b"id,text\n1,alpha\n1,beta\n").unwrap();
        assert_eq!(docs[0].id, "a.csv_row_0");
        assert_eq!(docs[1].id, "a.csv_row_1");
        let docs_b = extract_logical_documents("b.csv", b"id,text\n1,gamma\n").unwrap();
        assert_eq!(docs_b[0].id, "b.csv_row_0");
    }

    #[test]
    fn chunk_ids_for_non_csv_strip_path_and_csv_uses_row_id() {
        let docs = vec![
            LogicalDocument {
                id: "passwd".into(),
                text: "hello world".into(),
                source: "passwd".into(),
            },
            LogicalDocument {
                id: "table.csv_row_0".into(),
                text: "csv cell text".into(),
                source: "table.csv".into(),
            },
        ];
        let chunks = chunk_logical_documents(&docs, &[100, 100]);
        let ids: Vec<&str> = chunks.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["passwd_size_100_chunk_0", "table.csv_row_0_size_100_chunk_0"]
        );
        assert_eq!(chunks[1].source, "table.csv");
    }

    #[test]
    fn charset_label_decoding_handles_case_and_labels() {
        let (gbk, _, _) = GBK.encode("中文");
        let decoded = decode_with_charset(&gbk, Some("GB2312"));
        assert_eq!(decoded, "中文");
        assert_eq!(decode_with_charset(b"hello", None), "hello");
    }
}
