//! Text extraction for `/graph/build-file` (`.txt`, `.md`, `.csv`, `.pdf`, `.docx`).
//!
//! Port of `api.build_graph_from_file` + `data_loader` encoding fallback, using
//! `lopdf` for PDF and `zip` + `quick-xml` for DOCX.

use std::io::Cursor;

use encoding_rs::{GB18030, GBK, UTF_8};
use quick_xml::events::Event;
use quick_xml::Reader;

use crate::error::{ApiError, ApiResult};

use crate::graph::ontology_prompt::build_ontology_graph;
use crate::state::AppState;
use axum::extract::Request;
use axum::extract::{FromRequest, Multipart};
use axum::http::header;
use axum::response::IntoResponse;
use serde_json::Value;
use std::sync::Arc;

/// Extensions accepted by `/graph/build-file` (case-insensitive).
pub const SUPPORTED_EXTENSIONS: [&str; 5] = [".txt", ".md", ".csv", ".pdf", ".docx"];

/// Return the lowercase file extension (including leading dot) of a basename.
pub fn file_extension(basename: &str) -> String {
    match basename.rfind('.') {
        Some(idx) if idx > 0 => basename[idx..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// Strip directory components (both Unix `/` and Windows `\`) from a client-supplied filename.
pub fn safe_basename(filename: &str) -> String {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        return "uploaded.txt".to_string();
    }
    let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    let cleaned = base.replace(['\0', '\n', '\r'], "");
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        "uploaded.txt".to_string()
    } else {
        cleaned
    }
}

fn decode_latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| char::from(byte)).collect()
}

/// Decode text bytes using Python's `("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")` chain.
pub fn decode_text_with_fallback(bytes: &[u8]) -> String {
    let without_bom = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    if let Some(text) = UTF_8.decode_without_bom_handling_and_without_replacement(without_bom) {
        return text.into_owned();
    }
    let (gb18030_text, _, had_errors) = GB18030.decode(bytes);
    if !had_errors {
        return gb18030_text.into_owned();
    }
    let (gbk_text, _, gbk_errors) = GBK.decode(bytes);
    if !gbk_errors {
        return gbk_text.into_owned();
    }
    // latin-1 is total on bytes and never fails.
    decode_latin1(bytes)
}

/// Extract text from PDF bytes using `lopdf`: non-empty pages trimmed and joined by `\n\n`.
///
/// Stops accumulating pages once `MAX_EXTRACTED_TEXT_CHARS` characters are reached so
/// pathological PDFs cannot allocate unbounded strings.
pub fn extract_pdf_text(bytes: &[u8]) -> Result<String, String> {
    let doc = lopdf::Document::load_mem(bytes).map_err(|err| format!("PDF parse error: {err}"))?;
    let page_numbers: Vec<u32> = doc.get_pages().keys().copied().collect();
    let mut pages: Vec<String> = Vec::new();
    let mut total_chars: usize = 0;
    let max_chars = crate::util::MAX_EXTRACTED_TEXT_CHARS;
    for page_number in page_numbers {
        if total_chars >= max_chars {
            break;
        }
        if let Ok(page_text) = doc.extract_text(&[page_number]) {
            let trimmed = page_text.trim();
            if !trimmed.is_empty() {
                total_chars = total_chars.saturating_add(trimmed.chars().count());
                pages.push(trimmed.to_string());
            }
        }
    }
    let mut joined = pages.join("\n\n");
    crate::loader::cap_text_chars(&mut joined);
    Ok(joined)
}

fn local_name(tag_name: &[u8]) -> &[u8] {
    match tag_name.iter().position(|&b| b == b':') {
        Some(pos) => &tag_name[pos + 1..],
        None => tag_name,
    }
}

struct TableCtx {
    depth: usize,
    rows: Vec<Vec<String>>,
    cur_row: Option<Vec<String>>,
    cur_cell: Option<String>,
    cur_cell_para: Option<String>,
    in_t_tag: bool,
}

impl TableCtx {
    fn flush_cell_para(&mut self) {
        if let Some(text) = self.cur_cell_para.take() {
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() {
                if let Some(cell) = self.cur_cell.as_mut() {
                    if !cell.is_empty() {
                        cell.push('\n');
                    }
                    cell.push_str(&trimmed);
                }
            }
        }
    }

    fn flush_cell(&mut self) {
        self.flush_cell_para();
        if let Some(cell) = self.cur_cell.take() {
            if let Some(row) = self.cur_row.as_mut() {
                row.push(cell.trim().to_string());
            }
        }
    }

    fn flush_row(&mut self) {
        if let Some(row) = self.cur_row.take() {
            self.rows.push(row);
        }
    }
}

type DocxTableRows = Vec<Vec<Vec<String>>>;

fn extract_docx_blocks(xml: &[u8]) -> Result<(Vec<String>, DocxTableRows), String> {
    let mut reader = Reader::from_reader(Cursor::new(xml));
    reader.config_mut().trim_text(false);
    let mut buf = Vec::new();

    let mut depth: usize = 0;
    let mut top_p_depth: Option<usize> = None;
    let mut cur_p = String::new();
    let mut top_in_t = false;
    let mut paragraphs: Vec<String> = Vec::new();
    let mut tables: Vec<Vec<Vec<String>>> = Vec::new();
    let mut table_stack: Vec<TableCtx> = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                depth += 1;
                let name = local_name(e.name().as_ref()).to_vec();
                match name.as_slice() {
                    b"tbl" => table_stack.push(TableCtx {
                        depth,
                        rows: Vec::new(),
                        cur_row: None,
                        cur_cell: None,
                        cur_cell_para: None,
                        in_t_tag: false,
                    }),
                    b"tr" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_row.is_none() {
                                top.cur_row = Some(Vec::new());
                            }
                        }
                    }
                    b"tc" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_row.is_some() && top.cur_cell.is_none() {
                                top.cur_cell = Some(String::new());
                            }
                        }
                    }
                    b"p" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_cell.is_some() && top.cur_cell_para.is_none() {
                                top.cur_cell_para = Some(String::new());
                            }
                        } else if top_p_depth.is_none() {
                            top_p_depth = Some(depth);
                            cur_p.clear();
                        }
                    }
                    b"t" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_cell_para.is_some() {
                                top.in_t_tag = true;
                            }
                        } else if top_p_depth.is_some() {
                            top_in_t = true;
                        }
                    }
                    _ => {}
                }
            }
            Ok(Event::Text(text)) => {
                let unescaped = text
                    .unescape()
                    .map_err(|err| format!("XML text error: {err}"))?;
                if let Some(top) = table_stack.last_mut() {
                    if top.in_t_tag {
                        if let Some(para) = top.cur_cell_para.as_mut() {
                            para.push_str(&unescaped);
                        }
                    }
                } else if top_in_t {
                    cur_p.push_str(&unescaped);
                }
            }
            Ok(Event::End(e)) => {
                let name = local_name(e.name().as_ref()).to_vec();
                match name.as_slice() {
                    b"t" => {
                        if let Some(top) = table_stack.last_mut() {
                            top.in_t_tag = false;
                        } else {
                            top_in_t = false;
                        }
                    }
                    b"p" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_cell_para.is_some() {
                                top.flush_cell_para();
                            }
                        } else if top_p_depth == Some(depth) {
                            top_p_depth = None;
                            let trimmed = cur_p.trim().to_string();
                            if !trimmed.is_empty() {
                                paragraphs.push(trimmed);
                            }
                        }
                    }
                    b"tc" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_cell.is_some() {
                                top.flush_cell();
                            }
                        }
                    }
                    b"tr" => {
                        if let Some(top) = table_stack.last_mut() {
                            if top.cur_row.is_some() {
                                top.flush_row();
                            }
                        }
                    }
                    b"tbl" if table_stack.last().map(|t| t.depth) == Some(depth) => {
                        if let Some(finished) = table_stack.pop() {
                            // python-docx `doc.tables` lists top-level tables; nested tables' rows
                            // are already part of cell text. Only push non-empty tables at outer level.
                            if table_stack.is_empty() || !finished.rows.is_empty() {
                                tables.push(finished.rows);
                            }
                        }
                    }
                    _ => {}
                }
                depth = depth.saturating_sub(1);
            }
            Ok(Event::Eof) => break,
            Err(err) => return Err(format!("DOCX XML error: {err}")),
            _ => {}
        }
        buf.clear();
    }

    Ok((paragraphs, tables))
}

/// Extract text from DOCX bytes: non-empty top-level paragraphs first, then table rows
/// joined with `" | "` (matching Python `load_documents_from_docx` / `build_graph_from_file`).
///
/// `word/document.xml` is decompressed under `MAX_DOCX_XML_BYTES` (and total uncompressed
/// budget) via [`crate::loader::read_docx_document_xml`], preventing zip-bomb OOM.
pub fn extract_docx_text(bytes: &[u8]) -> Result<String, String> {
    let xml = crate::loader::read_docx_document_xml(bytes)?;
    let (paragraphs, tables) = extract_docx_blocks(&xml)?;
    let max_chars = crate::util::MAX_EXTRACTED_TEXT_CHARS;
    let mut total_chars: usize = 0;
    let mut blocks: Vec<String> = Vec::new();
    for para in paragraphs {
        if total_chars >= max_chars {
            break;
        }
        total_chars = total_chars.saturating_add(para.chars().count());
        blocks.push(para);
    }
    for table in &tables {
        if total_chars >= max_chars {
            break;
        }
        for row in table {
            if total_chars >= max_chars {
                break;
            }
            let cells: Vec<String> = row
                .iter()
                .map(|cell| cell.trim().to_string())
                .filter(|cell| !cell.is_empty())
                .collect();
            if !cells.is_empty() {
                let joined = cells.join(" | ");
                total_chars = total_chars.saturating_add(joined.chars().count());
                blocks.push(joined);
            }
        }
    }
    let mut out = blocks.join("\n\n");
    crate::loader::cap_text_chars(&mut out);
    Ok(out)
}

/// Extract raw text from an uploaded graph-build file by filename extension.
///
/// Zip-bomb / uncompressed size violations are reported as 422 (`unprocessable`);
/// other unreadable PDF/DOCX payloads keep the existing 400 `"Unable to extract readable text from file."`.
pub fn extract_text_for_upload(basename: &str, bytes: &[u8]) -> ApiResult<String> {
    let ext = file_extension(basename);
    if !SUPPORTED_EXTENSIONS.contains(&ext.as_str()) {
        return Err(ApiError::unprocessable(format!(
            "Unsupported file extension '{ext}'. Supported extensions: {}",
            SUPPORTED_EXTENSIONS.join(", ")
        )));
    }
    let mut text = match ext.as_str() {
        ".pdf" => extract_pdf_text(bytes)
            .map_err(|_| ApiError::bad_request("Unable to extract readable text from file."))?,
        ".docx" => match extract_docx_text(bytes) {
            Ok(text) => text,
            Err(err) if err.contains("exceeds uncompressed size limit")
                || err.contains("maximum entry count")
                || err.contains("uncompressed size limit exceeded") =>
            {
                return Err(ApiError::unprocessable("DOCX document.xml exceeds uncompressed size limit"));
            }
            Err(_) => {
                return Err(ApiError::bad_request(
                    "Unable to extract readable text from file.",
                ));
            }
        },
        _ => decode_text_with_fallback(bytes),
    };
    crate::loader::cap_text_chars(&mut text);
    crate::loader::check_extracted_text_limit(&text)?;
    if text.trim().is_empty() {
        return Err(ApiError::bad_request(
            "Unable to extract readable text from file.",
        ));
    }
    Ok(text)
}
fn max_file_size_bytes(config: &crate::config::Config) -> usize {
    let mb = if config.compat.max_file_size_mb == 0 {
        30
    } else {
        config.compat.max_file_size_mb
    };
    mb.saturating_mul(1024 * 1024)
}

fn bounded_chunk_size(value: i64, min: i64, max: i64, name: &str) -> ApiResult<i64> {
    if (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(ApiError::unprocessable(format!(
            "{name} must be between {min} and {max} (got {value})"
        )))
    }
}

fn multipart_error_to_api(status: axum::http::StatusCode, context: &str) -> ApiError {
    if status == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
        ApiError::payload_too_large(format!("{context} exceeds the upload size limit"))
    } else {
        ApiError::bad_request(format!("Invalid multipart body: {context}"))
    }
}

/// HTTP entry for `POST /graph/build-file` (extracts multipart text and runs ontology-guided build).
pub async fn build_graph_from_file_endpoint(
    state: Arc<AppState>,
    request: Request,
) -> axum::response::Response {
    match build_file_inner(state, request).await {
        Ok(value) => (axum::http::StatusCode::OK, axum::Json(value)).into_response(),
        Err(err) => err.into_response(),
    }
}

async fn build_file_inner(state: Arc<AppState>, request: Request) -> ApiResult<Value> {
    let principal = crate::http::principal_from_extensions(request.extensions())?;
    let max_bytes = max_file_size_bytes(&state.config);
    let max_mb = max_bytes / (1024 * 1024);

    let content_type = request
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    if !content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .eq_ignore_ascii_case("multipart/form-data")
    {
        return Err(ApiError::unprocessable(
            "Expected multipart/form-data with a 'file' field.",
        ));
    }

    let mut multipart = Multipart::from_request(request, &state)
        .await
        .map_err(|_| {
            ApiError::unprocessable("Expected multipart/form-data with a 'file' field.")
        })?;

    let mut chunk_size_value: Option<i64> = None;
    let mut primary_file: Option<(Option<String>, Vec<u8>)> = None;
    let mut secondary_file: Option<(Option<String>, Vec<u8>)> = None;

    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(|err| multipart_error_to_api(err.status(), "multipart stream"))?
    {
        let field_name = field.name().unwrap_or_default().to_string();
        if field_name == "chunk_size" {
            let raw = field
                .text()
                .await
                .map_err(|err| multipart_error_to_api(err.status(), "chunk_size"))?;
            let parsed = raw
                .trim()
                .parse::<i64>()
                .map_err(|_| ApiError::unprocessable("chunk_size must be an integer"))?;
            chunk_size_value = Some(parsed);
        } else if field_name == "file" || field_name == "files" {
            let filename = field.file_name().map(str::to_string);
            let mut data: Vec<u8> = Vec::new();
            loop {
                let next = field
                    .chunk()
                    .await
                    .map_err(|err| multipart_error_to_api(err.status(), "file"))?;
                match next {
                    Some(bytes) => {
                        if data.len().saturating_add(bytes.len()) > max_bytes {
                            return Err(ApiError::payload_too_large(format!(
                                "File exceeds {max_mb}MB limit"
                            )));
                        }
                        data.extend_from_slice(&bytes);
                    }
                    None => break,
                }
            }
            if field_name == "file" {
                if primary_file.is_none() {
                    primary_file = Some((filename, data));
                }
            } else if secondary_file.is_none() {
                secondary_file = Some((filename, data));
            }
        }
    }

    let chunk_size =
        bounded_chunk_size(chunk_size_value.unwrap_or(4000), 100, 50_000, "chunk_size")? as usize;
    let (filename, bytes) = primary_file
        .or(secondary_file)
        .ok_or_else(|| ApiError::unprocessable("A file upload field 'file' is required."))?;
    let safe_name = safe_basename(filename.as_deref().unwrap_or("uploaded.txt"));

    // Offload CPU-heavy PDF/DOCX/encoding extraction and chunk fan-out pre-checks onto the
    // blocking pool so async tokio worker threads stay responsive under large uploads.
    let state_for_extract = Arc::clone(&state);
    let safe_for_extract = safe_name.clone();
    let text = crate::util::blocking(move || {
        let text = extract_text_for_upload(&safe_for_extract, &bytes)?;
        crate::graph::ontology_prompt::enforce_graph_chunk_limit(
            &state_for_extract,
            &text,
            chunk_size,
        )?;
        Ok(text)
    })
    .await?;

    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        ));
    };
    // Single rate-limit site for `/graph/build-file` (W1 removes the duplicate wrapper
    // charge in `http_graph_extra.rs`). PR #2 quota: `min(build_per_minute, 10)` per tenant.
    if !state.config.compat.disable_rate_limit && !state.rate_limiter.is_disabled() {
        let lim = state.config.rate_limit.build_per_minute.min(10);
        state.rate_limiter.check_key(
            "rate:/graph/build-file",
            &format!("tenant:{}", principal.tenant_id),
            lim,
        )?;
    }

    let source = format!("{}:{safe_name}", principal.tenant_id);
    let outcome =
        build_ontology_graph(&state, &principal.tenant_id, &text, &source, chunk_size).await?;
    serde_json::to_value(outcome)
        .map_err(|err| ApiError::internal("serialize graph build response", err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    #[test]
    fn utf8_bom_and_gbk_fallback_decode() {
        assert_eq!(decode_text_with_fallback(b"\xEF\xBB\xBFElvis"), "Elvis");
        // "田小娥" in GBK is CC EF, D0 A1, B6 F0.
        let gbk = [0xCC, 0xEF, 0xD0, 0xA1, 0xB6, 0xF0];
        assert_eq!(decode_text_with_fallback(&gbk), "田小娥");
        assert_eq!(
            decode_text_with_fallback("plain ascii".as_bytes()),
            "plain ascii"
        );
    }

    #[test]
    fn basename_strips_windows_and_unix_paths() {
        assert_eq!(safe_basename("C:\\Users\\alice\\notes.TXT"), "notes.TXT");
        assert_eq!(safe_basename("/tmp/dir/报告.PDF"), "报告.PDF");
        assert_eq!(safe_basename(""), "uploaded.txt");
        assert_eq!(file_extension("notes.TXT"), ".txt");
        assert_eq!(file_extension("noext"), "");
    }

    #[test]
    fn docx_extracts_paragraphs_then_tables() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>第一章 系统架构总览</w:t></w:r></w:p>
    <w:p><w:r><w:t xml:space="preserve">BY_RAG_V2 </w:t></w:r><w:r><w:t>支持混合检索与本体知识图谱。</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>模块</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>职责</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>检索</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>召回</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
        let mut zip_writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = SimpleFileOptions::default();
        zip_writer
            .start_file("[Content_Types].xml", options)
            .unwrap();
        zip_writer
            .write_all(b"<?xml version=\"1.0\"?><Types/>")
            .unwrap();
        zip_writer.start_file("word/document.xml", options).unwrap();
        zip_writer.write_all(xml.as_bytes()).unwrap();
        let cursor = zip_writer.finish().unwrap();
        let bytes = cursor.into_inner();

        let text = extract_docx_text(&bytes).unwrap();
        assert!(text.contains("第一章 系统架构总览"), "{text}");
        assert!(
            text.contains("BY_RAG_V2 支持混合检索与本体知识图谱。"),
            "{text}"
        );
        assert!(text.contains("模块 | 职责"), "{text}");
        assert!(text.contains("检索 | 召回"), "{text}");
        assert_eq!(
            text.matches("模块").count(),
            1,
            "table text must not be duplicated in paragraphs: {text}"
        );
        let table_pos = text.find("模块 | 职责").unwrap();
        assert!(text.find("第一章").unwrap() < table_pos);
        assert!(text.find("BY_RAG_V2").unwrap() < table_pos);
    }
}
