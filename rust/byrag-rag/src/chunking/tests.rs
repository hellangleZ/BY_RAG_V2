//! Tests for contextual section-aware chunking and chunk-size validation.
//!
//! Expectations were generated directly from feat `data_loader.py` (`cf5edef`).

use super::*;

fn char_count(text: &str) -> usize {
    text.chars().count()
}

#[test]
fn short_text_is_a_single_trimmed_chunk() {
    assert_eq!(chunk_text("  hello world  ", 100), vec!["hello world"]);
    assert_eq!(chunk_text("中文回答", 4), vec!["中文回答"]);
}

#[test]
fn blank_text_produces_no_chunks() {
    assert!(chunk_text("   \n\t ", 100).is_empty());
    assert!(chunk_text("", 100).is_empty());
    assert!(chunk_text("abc", 0).is_empty());
}

#[test]
fn long_plain_text_is_split_with_overlap() {
    let text = "a".repeat(250);
    let chunks = chunk_text(&text, 100);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].len(), 100);
    assert_eq!(chunks[1].len(), 100);
    assert_eq!(chunks[2].len(), 70);
    assert!(chunks[0].starts_with('a') && !chunks[0].contains('['));
}

#[test]
fn plain_text_ends_at_sentence_boundaries_without_heading_snapping() {
    let text = format!("{}. {}。{}", "a".repeat(60), "b".repeat(30), "c".repeat(200));
    let chunks = chunk_text(&text, 100);
    let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
    assert_eq!(lengths, [93, 100, 100, 30]);
    assert!(chunks[0].ends_with('。'));
    assert!(chunks[1].starts_with("bbbbbbbbb。"));
}

#[test]
fn contextual_sections_prepend_source_and_title_headers() {
    // Exact `test_contextual_section_chunking_and_qdrant_plugin` case.
    let book = "第一章\n\n白嘉轩娶了七房女人。\n\n第二章\n\n鹿子霖与白嘉轩争地。";
    let chunks = chunk_text_for_source(book, 100, "bailuyuan.txt");
    assert_eq!(
        chunks,
        vec![
            "[bailuyuan.txt | 第一章]\n白嘉轩娶了七房女人。",
            "[bailuyuan.txt | 第二章]\n鹿子霖与白嘉轩争地。"
        ]
    );

    // Without a source name the header is `[title]\n`.
    assert_eq!(
        chunk_text(book, 100),
        vec!["[第一章]\n白嘉轩娶了七房女人。", "[第二章]\n鹿子霖与白嘉轩争地。"]
    );
}

#[test]
fn preface_and_markdown_headings_keep_provenance() {
    let text = format!(
        "序言内容\n# 第一章 起源\n{}\n## 第二节 细节\n{}",
        "正文。".repeat(50),
        "细节内容。".repeat(60)
    );
    let chunks = chunk_text_for_source(&text, 120, "book.txt");
    assert_eq!(chunks.len(), 7);
    assert_eq!(chunks[0], "[book.txt | 序言/前言]\n序言内容");
    assert!(chunks[1].starts_with("[book.txt | 第一章 起源]\n正文。"));
    assert!(chunks[2].starts_with("[book.txt | 第一章 起源]\n正文。"));
    for piece in &chunks[3..] {
        assert!(piece.starts_with("[book.txt | 第二节 细节]\n"), "{piece}");
    }
    let body_chars: Vec<usize> = chunks
        .iter()
        .map(|c| char_count(c.split_once('\n').unwrap().1))
        .collect();
    assert_eq!(body_chars, [4, 99, 63, 100, 97, 97, 42]);
}

#[test]
fn english_headings_and_crlf_are_detected() {
    assert_eq!(
        split_into_sections("Chapter 1 test\nbody\r\nSection 2 more\r\nother"),
        vec![
            ("Chapter 1 test".to_string(), "body".to_string()),
            ("Section 2 more".to_string(), "other".to_string())
        ]
    );
    let crlf = "第一章 标题\r\n正文第一段。\r\n第二章 标题\r\n正文第二段。";
    assert_eq!(
        chunk_text_for_source(crlf, 100, "a.txt"),
        vec![
            "[a.txt | 第一章 标题]\n正文第一段。",
            "[a.txt | 第二章 标题]\n正文第二段。"
        ]
    );
}

#[test]
fn overlapping_sections_never_bleed_across_boundaries() {
    let text = format!("{}\n## B\n{}", "alpha beta. ".repeat(30), "gamma delta. ".repeat(30));
    let chunks = chunk_text_for_source(&text, 100, "doc.md");
    assert!(chunks.len() > 2);
    let a = &chunks[0..chunks.iter().position(|c| c.contains("| B]")).unwrap()];
    assert!(a.iter().all(|c| c.contains("alpha beta") && !c.contains("gamma delta")));
}

#[test]
fn tiny_chunk_size_uses_eighty_char_floor_for_section_bodies() {
    let chunks = chunk_text_with_overlap("# H\nshort body", 10, None, None);
    assert_eq!(chunks, vec!["[H]\nshort body"]);
}

#[test]
fn python_edge_cases_match_reference() {
    assert_eq!(chunk_text("# 1\n\n\n# 2\nx", 100), vec!["[2]\nx"]);
    let long_heading = format!("第1章{}\nbody {}", "a".repeat(45), "x".repeat(200));
    let chunks = chunk_text(&long_heading, 50);
    assert_eq!(chunks.len(), 6);
    assert!(!chunks[0].starts_with('['));

    let small = chunk_text(&"abcdefghij".repeat(12), 25);
    assert_eq!(
        small,
        vec![
            "abcdefghijabcdefghijabcde",
            "fghijabcdefghijabcdefghij",
            "abcdefghijabcdefghijabcde",
            "fghijabcdefghijabcdefghij",
            "abcdefghijabcdefghij"
        ]
    );
}

#[test]
fn chunk_sizes_are_validated_strictly() {
    assert_eq!(parse_chunk_sizes("1000").unwrap(), vec![1000]);
    assert_eq!(parse_chunk_sizes(" 500, 1000 ,,500 ").unwrap(), vec![500, 1000]);
    assert_eq!(parse_chunk_sizes("100,50000").unwrap(), vec![100, 50_000]);
    for bad in ["", " , ", "0", "99", "50001", "abc", "12x", "-5", "1.5", "٣", "1000000000"] {
        assert!(parse_chunk_sizes(bad).is_err(), "{bad:?} must be rejected");
    }
    let four = "100,200,300,400";
    assert!(parse_chunk_sizes(four).is_err());
    assert_eq!(parse_chunk_sizes("100,200,300").unwrap(), vec![100, 200, 300]);
}
