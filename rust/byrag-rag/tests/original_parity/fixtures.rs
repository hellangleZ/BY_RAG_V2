//! Pure-stdlib-equivalent binary fixture builders (`.docx` OOXML zip, `.pdf` xref)
//! and SSE / JWT helpers — no `python-docx` or `pypdf` required.

// ============================================================================
// Pure-stdlib-compatible binary fixture builders (no external crates needed)
// ============================================================================

/// Build a minimal valid OOXML `.docx` archive with paragraphs and a 2-col table.
use std::io::{Cursor, Write};

use serde_json::Value;
use zip::write::SimpleFileOptions;

pub fn build_docx(paragraphs: &[&str], table_rows: &[(&str, &str)]) -> Vec<u8> {
    let mut xml = String::from(
        r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>"#,
    );
    for p in paragraphs {
        xml.push_str(&format!("<w:p><w:r><w:t xml:space=\"preserve\">{}</w:t></w:r></w:p>", xml_escape(p)));
    }
    if !table_rows.is_empty() {
        xml.push_str("<w:tbl><w:tblPr><w:tblW w:w=\"0\" w:type=\"auto\"/></w:tblPr><w:tblGrid><w:gridCol w:w=\"2000\"/><w:gridCol w:w=\"2000\"/></w:tblGrid>");
        for (c0, c1) in table_rows {
            xml.push_str(&format!(
                "<w:tr><w:tc><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc></w:tr>",
                xml_escape(c0),
                xml_escape(c1)
            ));
        }
        xml.push_str("</w:tbl>");
    }
    xml.push_str(r#"<w:sectPr/></w:body></w:document>"#);

    let content_types = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#;
    let rels = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>"#;

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zipw = zip::ZipWriter::new(&mut cursor);
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        zipw.start_file("[Content_Types].xml", opts).expect("zip file");
        zipw.write_all(content_types.as_bytes()).expect("write");
        zipw.start_file("_rels/.rels", opts).expect("zip file");
        zipw.write_all(rels.as_bytes()).expect("write");
        zipw.start_file("word/document.xml", opts).expect("zip file");
        zipw.write_all(xml.as_bytes()).expect("write");
        zipw.finish().expect("zip finish");
    }
    cursor.into_inner()
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Build a minimal single-page PDF with a Helvetica text stream and correct xref offsets.
pub fn build_pdf(lines: &[&str]) -> Vec<u8> {
    let mut stream = String::new();
    for (i, line) in lines.iter().enumerate() {
        let y = 750 - (i * 20);
        let escaped = line.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)");
        stream.push_str(&format!("BT /F1 12 Tf 72 {y} Td ({escaped}) Tj ET\n"));
    }
    let stream_bytes = stream.as_bytes();

    let objs: Vec<String> = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
        format!("<< /Length {} >>\nstream\n{}endstream", stream_bytes.len(), stream),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];

    let mut out: Vec<u8> = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, obj).as_bytes());
    }
    let xref_offset = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n", objs.len() + 1).as_bytes());
    out
}

/// Parse SSE body into `(event, data_json)` tuples.
pub fn parse_sse_events(text: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    let normalized = text.replace("\r\n", "\n");
    for block in normalized.split("\n\n") {
        let mut ev = String::new();
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if line.starts_with(':') {
                continue;
            }
            if let Some(v) = line.strip_prefix("event:") {
                ev = v.trim().to_string();
            } else if let Some(v) = line.strip_prefix("data:") {
                data_lines.push(v.trim_start().to_string());
            }
        }
        if ev.is_empty() && data_lines.is_empty() {
            continue;
        }
        let data_str = data_lines.join("\n");
        let val = serde_json::from_str(&data_str).unwrap_or(Value::String(data_str));
        events.push((ev, val));
    }
    events
}

/// Verify an HS256 token decodes to `sub` under `secret`.
pub fn verify_jwt_sub(token: &str, secret: &str) -> Option<String> {
    let mut validation = jsonwebtoken::Validation::new(jsonwebtoken::Algorithm::HS256);
    validation.validate_exp = false;
    jsonwebtoken::decode::<Value>(token, &jsonwebtoken::DecodingKey::from_secret(secret.as_bytes()), &validation)
        .ok()
        .and_then(|d| d.claims.get("sub").and_then(Value::as_str).map(str::to_string))
}

