//! B2 parity tests: file loaders (encodings, CSV, PDF, DOCX), chunking, TieredCache L1 semantics.
//! Hermetic — no network calls at all.

mod common;

use std::io::{Cursor, Write};
use std::time::Duration;

use byrag_rag::cache_tiered::TieredCache;
use byrag_rag::ingest_files::{
    check_extension_and_encoding, check_file_size, chunk_logical_documents,
    extract_logical_documents, read_text_with_fallback,
};
use serde_json::json;

/// Build a valid multi-page PDF in memory using `lopdf` with Helvetica text per page.
fn build_pdf(pages: &[&str]) -> Vec<u8> {
    use lopdf::content::{Content, Operation};
    use lopdf::{dictionary, Document, Object, Stream};

    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = doc.add_object(dictionary! {
        "Font" => dictionary! {
            "F1" => font_id,
        },
    });

    let mut page_ids = Vec::new();
    for text in pages {
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 12.into()]),
                Operation::new("Td", vec![72.into(), 720.into()]),
                Operation::new("Tj", vec![Object::string_literal(*text)]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
        });
        page_ids.push(page_id);
    }

    let count = page_ids.len() as i64;
    let kids: Vec<Object> = page_ids.iter().map(|id| Object::Reference(*id)).collect();
    let pages_dict = dictionary! {
        "Type" => "Pages",
        "Kids" => kids,
        "Count" => count,
        "Resources" => resources_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
    };
    doc.objects.insert(pages_id, Object::Dictionary(pages_dict));
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut buf = Vec::new();
    doc.save_to(&mut buf).expect("save pdf to memory");
    buf
}

fn build_docx(document_xml: &str) -> Vec<u8> {
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    writer.start_file("[Content_Types].xml", opts).unwrap();
    writer
        .write_all(
            br#"<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>"#,
        )
        .unwrap();
    writer.start_file("word/document.xml", opts).unwrap();
    writer.write_all(document_xml.as_bytes()).unwrap();
    writer.finish().unwrap().into_inner()
}

#[test]
fn gbk_and_gbk18030_encoded_txt_files_decode() {
    let text = "中文GBK编码测试。第二句内容在这里！";
    let (bytes, _, _) = encoding_rs::GBK.encode(text);
    let docs = extract_logical_documents("NOTES.TXT", &bytes).expect("load NOTES.TXT");
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].source, "NOTES.TXT");
    assert_eq!(docs[0].id, "NOTES.TXT");
    assert!(docs[0].text.contains("中文GBK编码测试"), "{}", docs[0].text);
    assert!(docs[0].text.contains("第二句内容在这里！"));
}

#[test]
fn utf8_bom_is_stripped_and_uppercase_extensions_work() {
    let content = "\u{FEFF}# Heading\nMarkdown 内容。";
    let docs = extract_logical_documents("README.MD", content.as_bytes()).unwrap();
    assert_eq!(docs.len(), 1);
    assert!(!docs[0].text.starts_with('\u{FEFF}'));
    assert!(docs[0].text.starts_with("# Heading"));
}

#[test]
fn latin1_and_gb18030_fallback_never_fail() {
    // Lone continuation byte invalid in UTF-8 and unmapped single byte 0x80:
    let bytes = [0x63, 0x61, 0x66, 0xE9]; // "caf" + 0xE9 (é in Latin-1, incomplete GBK)
    let decoded = read_text_with_fallback(&bytes);
    assert!(!decoded.is_empty());
    assert!(!read_text_with_fallback(&[0x81]).is_empty());
}

#[test]
fn flexible_csv_without_id_or_text_columns() {
    let csv = "\u{FEFF}title,content\nIntro,Hello from flexible CSV\nNotes,Second row content\n";
    let docs = extract_logical_documents("table.CSV", csv.as_bytes()).unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].id, "table.CSV_row_0");
    assert_eq!(docs[0].source, "table.CSV");
    assert!(docs[0].text.contains("title: Intro"), "{}", docs[0].text);
    assert!(
        docs[0].text.contains("content: Hello from flexible CSV"),
        "{}",
        docs[0].text
    );
    assert!(docs[0].text.contains(" | "));
    assert_eq!(docs[1].id, "table.CSV_row_1");

    let chunks = chunk_logical_documents(&docs, &[50]);
    let ids: Vec<&str> = chunks.iter().map(|c| c.id.as_str()).collect();
    assert!(ids.contains(&"table.CSV_row_0_size_50_chunk_0"), "{ids:?}");
    assert!(ids.contains(&"table.CSV_row_1_size_50_chunk_0"), "{ids:?}");
    assert!(chunks.iter().all(|c| c.source == "table.CSV"));
}

#[test]
fn csv_with_id_and_text_columns_and_empty_rows() {
    let csv = "id,text,category\nr1,hello row,A\n,B,skip-empty? \n, , \nr3,,B2\n";
    // Note: row 1 has category B non-empty -> included with non-id non-empty fields; row 2 all empty -> skipped.
    let docs = extract_logical_documents("data.csv", csv.as_bytes()).unwrap();
    assert_eq!(docs[0].id, "data.csv_row_0");
    assert_eq!(docs[0].text, "hello row");
    assert!(
        docs.iter().any(|d| d.id == "data.csv_row_1"),
        "ids: {:?}",
        docs.iter().map(|d| &d.id).collect::<Vec<_>>()
    );
    let r3 = docs.iter().find(|d| d.id == "data.csv_row_3").expect("row 3");
    assert!(r3.text.contains("category: B2"), "{}", r3.text);

    let chunks = chunk_logical_documents(&docs, &[500]);
    assert!(chunks
        .iter()
        .any(|c| c.id.starts_with("data.csv_row_0_size_500_chunk_0")));
    assert!(chunks.iter().all(|c| c.source == "data.csv"));
}

#[test]
fn csv_handles_quoted_commas_and_newlines() {
    let csv = "id,text\na,\"line one, with comma\nand line two\"\n";
    let docs = extract_logical_documents("q.csv", csv.as_bytes()).unwrap();
    assert_eq!(docs.len(), 1);
    assert!(docs[0].text.contains("with comma"), "{}", docs[0].text);
    assert!(docs[0].text.contains("and line two"), "{}", docs[0].text);
}

#[test]
fn pdf_extraction_reads_pages_in_order_with_paragraph_breaks() {
    let pdf = build_pdf(&["Hello PDF world page one", "Second page content 123"]);
    let docs = extract_logical_documents("report.pdf", &pdf).expect("pdf extract");
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].source, "report.pdf");
    assert!(docs[0].text.contains("Hello PDF"), "{}", docs[0].text);
    assert!(
        docs[0].text.contains("Second page content"),
        "{}",
        docs[0].text
    );
    assert!(
        docs[0].text.contains("\n\n"),
        "pages joined with double newline: {:?}",
        docs[0].text
    );
    assert!(docs[0].text.find("Hello PDF").unwrap() < docs[0].text.find("Second page").unwrap());
}

#[test]
fn docx_extraction_reads_body_paragraphs_then_tables() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>第一章 系统架构总览</w:t></w:r></w:p>
    <w:p><w:r><w:t xml:space="preserve">本系统采用</w:t></w:r><w:r><w:tab/><w:t>混合检索架构 &amp; 向量库</w:t></w:r></w:p>
    <w:p><w:r><w:t>   </w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>模块</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>职责</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>检索</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>召回候选</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
    let bytes = build_docx(xml);
    let docs = extract_logical_documents("design.DOCX", &bytes).expect("docx extract");
    assert_eq!(docs.len(), 1);
    assert!(docs[0].text.contains("系统架构总览"), "{}", docs[0].text);
    assert!(
        docs[0].text.contains("本系统采用 混合检索架构 & 向量库"),
        "{}",
        docs[0].text
    );
    assert!(docs[0].text.contains("模块 | 职责"), "{}", docs[0].text);
    assert!(docs[0].text.contains("检索 | 召回候选"), "{}", docs[0].text);
    // Paragraphs precede tables (python-docx order).
    assert!(docs[0].text.find("系统架构总览").unwrap() < docs[0].text.find("模块 | 职责").unwrap());
}

#[test]
fn unsupported_extensions_and_binary_rules() {
    let err = check_extension_and_encoding("evil.exe", b"MZ").unwrap_err();
    assert_eq!(err.status(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        err.to_string().contains("Unsupported file type: evil.exe"),
        "{err}"
    );

    let err2 = check_extension_and_encoding("binary.bin", &[0xff, 0xfe, 0x00, 0x80]).unwrap_err();
    assert_eq!(err2.status(), axum::http::StatusCode::UNPROCESSABLE_ENTITY);
    assert!(err2.to_string().contains("UTF-8"), "{err2}");

    // Unknown extension with valid UTF-8 text is accepted (e.g. "../../etc/passwd" -> "passwd").
    assert!(check_extension_and_encoding("../../etc/passwd", b"x").is_ok());
    assert!(check_extension_and_encoding("a.bin", b"plain text").is_ok());
    assert_eq!(
        byrag_rag::ingest_files::basename_of("../../etc/passwd"),
        "passwd"
    );
    assert_eq!(
        byrag_rag::ingest_files::basename_of("C:\\Users\\a\\doc.txt"),
        "doc.txt"
    );
}

#[test]
fn file_size_check_respects_limit() {
    assert!(check_file_size("big.pdf", 30 * 1024 * 1024 + 1, 30 * 1024 * 1024, 30).is_err());
    let msg = check_file_size("big.pdf", 200, 100, 30).unwrap_err();
    assert_eq!(msg, "File big.pdf exceeds 30MB limit");
    assert!(check_file_size("small.pdf", 100, 100, 30).is_ok());
}

#[test]
fn disambiguation_keeps_stem_and_extension() {
    use byrag_rag::ingest_files::disambiguated_filename;
    assert_eq!(
        disambiguated_filename("notes.txt", "abcdef1234567890"),
        "notes_abcdef12.txt"
    );
    assert_eq!(
        disambiguated_filename("report.CSV", "12345678deadbeef"),
        "report_12345678.CSV"
    );
}

#[tokio::test]
async fn tiered_cache_l1_and_l2_behaviors_without_redis() {
    let dir = tempfile::tempdir().unwrap();
    let cache = TieredCache::new(Duration::from_secs(60), 64, dir.path().to_path_buf());
    assert_eq!(cache.backend_mode(), "l1_memory");
    assert_eq!(cache.stats()["backend"], "l1_memory");
    cache
        .insert("k1".to_string(), json!({"hello": "world"}))
        .await;
    assert_eq!(cache.get("k1").await, Some(json!({"hello": "world"})));
    let stats = cache.stats();
    assert_eq!(stats["query_cache"]["hits"], 1);
}
