//! Tests for chunking and chunk-size validation.
//!
//! The expectations were taken from the Python `data_loader.chunk_text`
//! reference, which the port was checked against on a generated corpus.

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
    fn long_text_is_split_with_overlap() {
        let text = "a".repeat(250);
        let chunks = chunk_text(&text, 100);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 100));
        assert_eq!(chunks[0].len(), 100);
        assert_eq!(chunks[1].len(), 100);
        assert_eq!(chunks[2].len(), 70);
    }

    #[test]
    fn chunks_end_at_sentence_boundaries_when_possible() {
        // Matches the Python reference exactly: the separator must lie in the second
        // half of the window, and the next chunk starts `overlap` characters earlier.
        let text = format!("{}. {}。{}", "a".repeat(60), "b".repeat(30), "c".repeat(200));
        let chunks = chunk_text(&text, 100);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [93, 100, 100, 30]);
        assert!(chunks[0].ends_with('。'));
        assert!(chunks.iter().all(|chunk| char_count(chunk) <= 100));
    }

    #[test]
    fn a_heading_in_the_first_half_is_not_a_boundary() {
        // The heading sits at character 71, the first half of a 100-character window,
        // so the window edge wins; the next chunk re-reads 10 characters of overlap.
        let body = "x".repeat(70);
        let text = format!("{body}\n## 第二章 标题\n{}", "y".repeat(300));
        let chunks = chunk_text(&text, 100);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [70, 100, 100, 100, 51]);
        assert_eq!(chunks[0], body);
        assert!(chunks[1].starts_with(&"x".repeat(10)));
        assert!(chunks[1].contains("## 第二章 标题"));
    }

    #[test]
    fn a_heading_in_the_second_half_ends_the_chunk() {
        // The heading starts at character 61, inside the second half, so the chunk
        // ends at the newline before it. The next chunk re-reads 10 characters.
        let body = "x".repeat(60);
        let text = format!("{body}\n## 第二章 标题\n{}", "y".repeat(300));
        let chunks = chunk_text(&text, 100);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [60, 100, 100, 100, 51]);
        assert_eq!(chunks[0], body);
        assert!(chunks[1].starts_with(&format!("{}\n## 第二章 标题", "x".repeat(10))));
    }

    #[test]
    fn only_headings_that_start_inside_the_window_are_boundaries() {
        // Both headings start inside the first window; the last one wins.
        let text = format!(
            "{}\n## 第一章\n{}\n## 第二章\n{}",
            "x".repeat(60),
            "y".repeat(10),
            "z".repeat(300)
        );
        let chunks = chunk_text(&text, 100);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [78, 100, 100, 100, 48]);
        assert!(chunks[0].ends_with("## 第一章\nyyyyyyyyyy"));

        // The second heading starts after the window: it must not cut this chunk.
        let text = format!(
            "{}\n## 第一章\n{}\n## 第二章\n{}",
            "x".repeat(60),
            "y".repeat(50),
            "z".repeat(300)
        );
        let chunks = chunk_text(&text, 100);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [60, 68, 100, 100, 100, 48]);
        assert_eq!(chunks[0], "x".repeat(60));
        assert!(chunks[1].starts_with(&format!("{}\n## 第一章", "x".repeat(10))));
    }

    #[test]
    fn a_heading_on_the_first_line_is_not_a_boundary() {
        let text = format!("# Title\n{}", "x".repeat(250));
        let chunks = chunk_text(&text, 100);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [100, 100, 78]);
        assert!(chunks[0].starts_with("# Title\n"));
    }

    #[test]
    fn the_half_window_threshold_is_exclusive() {
        // The newline is at character 50 == start + half: not a boundary, and the
        // heading itself is short enough to stay inside the window.
        let text = format!("{}\n## H\n{}", "x".repeat(50), "y".repeat(200));
        let lengths: Vec<usize> = chunk_text(&text, 100).iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [55, 100, 100, 30]);

        // One character later it is.
        let text = format!("{}\n## H\n{}", "x".repeat(51), "y".repeat(200));
        let lengths: Vec<usize> = chunk_text(&text, 100).iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [51, 100, 100, 36]);
    }

    #[test]
    fn mixed_text_matches_the_python_reference() {
        let text = format!(
            "Intro paragraph one. It has two sentences! {}\n\n# Chapter 1\nBody of chapter one. {}\n第三章 起源\n{}\n\nfinal paragraph",
            "z".repeat(40),
            "w".repeat(90),
            "中文内容。".repeat(12),
        );
        let chunks = chunk_text(&text, 80);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [42, 40, 79, 44, 67, 15]);
        assert_eq!(chunks[0], "Intro paragraph one. It has two sentences!");
        assert!(chunks[2].starts_with("# Chapter 1\nBody of chapter one."));
        assert!(chunks[4].starts_with("第三章 起源\n中文内容。"));
        assert_eq!(chunks[5], "final paragraph");
    }

    #[test]
    fn small_chunks_have_no_overlap() {
        let text = "abcdefghij".repeat(12);
        let chunks = chunk_text(&text, 25);
        let lengths: Vec<usize> = chunks.iter().map(|chunk| char_count(chunk)).collect();
        assert_eq!(lengths, [25, 25, 25, 25, 20]);
        assert!(chunks[0].ends_with("bcde"));
        assert!(chunks[1].starts_with("fghij"));
    }

    #[test]
    fn cjk_text_is_measured_in_characters() {
        let text = "中".repeat(120);
        let chunks = chunk_text(&text, 50);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 50));
        assert_eq!(chunks[0].chars().count(), 50);
    }

    #[test]
    fn chunk_sizes_are_validated_strictly() {
        assert_eq!(parse_chunk_sizes("1000").unwrap(), vec![1000]);
        assert_eq!(parse_chunk_sizes(" 500, 1000 ,,500 ").unwrap(), vec![500, 1000]);
        assert_eq!(parse_chunk_sizes("1,10000").unwrap(), vec![1, 10_000]);
        for bad in ["", " , ", "0", "10001", "abc", "12x", "-5", "1.5", "٣", "1000000000"] {
            assert!(parse_chunk_sizes(bad).is_err(), "{bad:?} must be rejected");
        }
        let many = (1..=21).map(|n| n.to_string()).collect::<Vec<_>>().join(",");
        assert!(parse_chunk_sizes(&many).is_err());
        let twenty = (1..=20).map(|n| n.to_string()).collect::<Vec<_>>().join(",");
        assert_eq!(parse_chunk_sizes(&twenty).unwrap().len(), 20);
    }
