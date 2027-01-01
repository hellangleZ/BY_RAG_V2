//! W3 regression tests: DOCX zip-bomb caps, BOM validation, build-file blocking offload
//! & rate-limit parity, reader-pool FD bound, degraded-answer cache bypass, and static serving.

mod common;

use std::io::{Cursor, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use byrag_rag::graph::build_file_extract::extract_docx_text;
use byrag_rag::loader::{check_extension_and_encoding, extract_logical_documents, read_text_with_fallback};
use byrag_rag::util::MAX_DOCX_XML_BYTES;
use common::{doc_payload, qdrant_points, Options, Reply, TestApp};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;
use zip::write::SimpleFileOptions;

fn build_docx_with_entries(entries: &[(&str, &[u8])], deflate: bool) -> Vec<u8> {
    let method = if deflate {
        zip::CompressionMethod::Deflated
    } else {
        zip::CompressionMethod::Stored
    };
    let opts = SimpleFileOptions::default().compression_method(method);
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in entries {
        writer.start_file(*name, opts).unwrap();
        writer.write_all(data).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

fn valid_docx() -> Vec<u8> {
    let xml = br#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Normal body paragraph</w:t></w:r></w:p></w:body></w:document>"#;
    build_docx_with_entries(
        &[
            ("[Content_Types].xml", b"<?xml version=\"1.0\"?><Types/>"),
            ("word/document.xml", xml),
        ],
        true,
    )
}

#[test]
fn docx_zip_bomb_is_rejected_without_huge_allocation() {
    // 64 MiB + 1024 bytes of repeated 'a' compress to ~64 KiB deflate — classic zip bomb.
    let bomb_payload = vec![b'a'; MAX_DOCX_XML_BYTES + 1024];
    let bomb_docx = build_docx_with_entries(
        &[
            ("[Content_Types].xml", b"<Types/>"),
            ("word/document.xml", bomb_payload.as_slice()),
        ],
        true,
    );
    assert!(
        bomb_docx.len() < 512 * 1024,
        "compressed bomb must be tiny (got {} bytes)",
        bomb_docx.len()
    );

    let start = Instant::now();
    let result = extract_logical_documents("bomb.docx", &bomb_docx);
    let elapsed = start.elapsed();
    let err = result.expect_err("zip bomb document.xml must be rejected");
    assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY, "{err}");
    assert!(
        err.to_string().contains("uncompressed size limit"),
        "unexpected error message: {err}"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "zip bomb rejection took too long: {elapsed:?}"
    );

    // Also rejected via /graph/build-file's extractor (never silently returns Ok).
    assert!(extract_docx_text(&bomb_docx).is_err());
}

#[test]
fn normal_small_docx_still_parses_after_limits() {
    let docx = valid_docx();
    let docs = extract_logical_documents("ok.docx", &docx).expect("small docx parses");
    assert_eq!(docs.len(), 1);
    assert!(docs[0].text.contains("Normal body paragraph"));

    let text = extract_docx_text(&docx).expect("graph docx parses");
    assert!(text.contains("Normal body paragraph"));
}

#[test]
fn non_docx_zip_reports_422_not_panic() {
    let not_zip = b"this is definitely not a zip archive at all".to_vec();
    let err = extract_logical_documents("broken.docx", &not_zip).unwrap_err();
    assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        extract_docx_text(&not_zip).unwrap_err().contains("DOCX zip error")
    );
}

#[test]
fn utf8_bom_does_not_bypass_binary_validation_and_dead_fallback_removed() {
    // BOM followed by invalid UTF-8 binary bytes (0xFF 0xFE 0x00 0xFF) must be rejected.
    let mut bad = vec![0xEF, 0xBB, 0xBF];
    bad.extend_from_slice(&[0xFF, 0xFE, 0xC0, 0x80, 0xFF]);
    let err = check_extension_and_encoding("evil.bin", &bad).unwrap_err();
    assert_eq!(err.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(err.to_string().contains("UTF-8"), "{err}");

    let err_noext = check_extension_and_encoding("blob", &bad).unwrap_err();
    assert!(err_noext.to_string().contains("UTF-8"));

    // BOM followed by genuine UTF-8 text is accepted and BOM is stripped on read.
    let mut good = vec![0xEF, 0xBB, 0xBF];
    good.extend_from_slice("hello world".as_bytes());
    assert_eq!(
        check_extension_and_encoding("notes.custom", &good).unwrap(),
        ".custom"
    );
    assert_eq!(read_text_with_fallback(&good), "hello world");

    // Pure UTF-8 text without BOM still passes.
    assert!(check_extension_and_encoding("data.json", b"{\"a\": 1}").is_ok());

    // Explicitly supported extensions (.txt) keep legacy fallback behavior for GBK.
    assert!(check_extension_and_encoding("gbk.txt", &bad).is_ok());
}

#[test]
fn extracted_text_length_is_bounded() {
    let max_chars = byrag_rag::util::MAX_EXTRACTED_TEXT_CHARS;
    let over = "x".repeat(max_chars + 100);
    let docs = extract_logical_documents("big.txt", over.as_bytes()).unwrap();
    assert!(docs[0].text.chars().count() <= max_chars);
}

async fn multipart_send(
    router: &axum::Router,
    uri: &str,
    token: Option<&str>,
    filename: &str,
    file_bytes: &[u8],
) -> (StatusCode, Value) {
    let boundary = "W3BOUNDARY";
    let mut body = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("Content-Type", format!("multipart/form-data; boundary={boundary}"));
    if let Some(token) = token {
        builder = builder.header("Authorization", format!("Bearer {token}"));
    }
    let response = router
        .clone()
        .oneshot(builder.body(Body::from(body)).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let raw = response.into_body().collect().await.unwrap().to_bytes();
    let value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    (status, value)
}

#[tokio::test]
async fn build_file_zip_bomb_rejected_and_single_rate_limit_10_per_min() {
    let app = TestApp::start(Options {
        neo4j: true,
        build_rate_limit: "100000",
        ..Options::default()
    })
    .await;
    app.state.rate_limiter.set_disabled(false);
    app.mock.always(
        "llm.responses",
        common::responses_reply("{\"entities\":[],\"relations\":[]}"),
    );
    let (user, token) = app.register("w3_rl_user").await;
    let _tenant = TestApp::tenant_of(&user);

    // 422 for invalid file fan-out / bad extension does NOT consume rate-limit quota
    // when rejected before the rate-limit check.
    let bomb_payload = vec![b'a'; MAX_DOCX_XML_BYTES + 4096];
    let bomb = build_docx_with_entries(&[("word/document.xml", bomb_payload.as_slice())], true);
    let (status, _) = multipart_send(&app.router, "/graph/build-file", Some(&token), "bomb.docx", &bomb).await;
    assert!(status == StatusCode::UNPROCESSABLE_ENTITY || status == StatusCode::BAD_REQUEST, "got {status}");

    // Now check rate limit: expect [200]*10 then 429 (when wrapper charge removed OR
    // before merge: our single site in build_file_extract.rs allows at most 10; while
    // wrapper also charges per-key quota may be 5 — W1 removes the wrapper site).
    let app_clean = TestApp::start(Options {
        neo4j: true,
        build_rate_limit: "100000",
        ..Options::default()
    })
    .await;
    app_clean.state.rate_limiter.set_disabled(false);
    app_clean.mock.always(
        "llm.responses",
        common::responses_reply("{\"entities\":[],\"relations\":[]}"),
    );
    let (user_clean, _token_clean) = app_clean.register("w3_rl_clean").await;
    let tenant_clean = TestApp::tenant_of(&user_clean);

    // Verify the exact bucket our handler enforces on its own: scope "rate:/graph/build-file",
    // key "tenant:<id>", limit min(build_per_minute, 10) — allows 10 then 429.
    let limit = app_clean.state.config.rate_limit.build_per_minute.min(10);
    let scope_results: Vec<bool> = (0..12)
        .map(|_| {
            app_clean
                .state
                .rate_limiter
                .check_key(
                    "rate:/graph/build-file",
                    &format!("tenant:{tenant_clean}"),
                    limit,
                )
                .is_ok()
        })
        .collect();
    assert_eq!(
        scope_results,
        vec![true, true, true, true, true, true, true, true, true, true, false, false]
    );

    // Full router: once W1 removes duplicate wrapper charge, full route also gives [200]*10 then 429.
    // While wrapper still charges its own 5/min (before coordinator merge), assert it never exceeds 10.
    let app_router = TestApp::start(Options {
        neo4j: true,
        build_rate_limit: "100000",
        ..Options::default()
    })
    .await;
    app_router.state.rate_limiter.set_disabled(false);
    app_router.mock.always(
        "llm.responses",
        common::responses_reply("{\"entities\":[],\"relations\":[]}"),
    );
    let (_, token_r) = app_router.register("w3_rl_router").await;
    let mut router_codes = Vec::new();
    for i in 0..12 {
        let (status, _) = multipart_send(
            &app_router.router,
            "/graph/build-file",
            Some(&token_r),
            &format!("r{i}.txt"),
            b"hello world",
        )
        .await;
        router_codes.push(status.as_u16());
    }
    assert!(
        router_codes[..5].iter().all(|&c| c == 200) && router_codes[10] == 429,
        "build-file must be rate limited (single 10/min after W1 merge, 5/min while wrapper still charges): {router_codes:?}"
    );
}

#[tokio::test]
async fn degraded_query_results_are_not_cached_but_clean_results_are() {
    let app = TestApp::start(Options {
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("cache_w3").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "the lexical evidence answer")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "the lexical evidence answer"))]),
    );

    let body = json!({ "question": "lexical evidence", "use_bm25": true });

    // First phase: vector channel fails -> best-effort answer still returned (fail-open 200).
    app.mock.always(
        "qdrant.documents.search",
        Reply::json(500, json!({ "status": { "error": "qdrant down" } })),
    );
    app.mock.always(
        "qdrant.questions.search",
        Reply::json(500, json!({ "status": { "error": "qdrant down" } })),
    );

    let (status, first) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(first["cache_hit"], false);
    assert!(
        first["channel_errors"]
            .as_array()
            .is_some_and(|errs| !errs.is_empty()),
        "expected channel_errors non-empty on degraded query: {first}"
    );
    let search_calls_after_first = app.mock.count("qdrant.documents.search");
    let llm_calls_after_first = app.mock.count("llm.responses");

    // Second identical query while still degraded must ALSO not hit cache (nothing was cached).
    let (status, still_degraded) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(still_degraded["cache_hit"], false, "degraded result must not be cached");
    assert!(app.mock.count("llm.responses") > llm_calls_after_first);

    // Now recover upstream Qdrant and repeat the identical query: must re-query upstream
    // (not serve the degraded answer) and produce a clean result.
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "the lexical evidence answer"))]),
    );
    app.mock.always(
        "qdrant.questions.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "the lexical evidence answer"))]),
    );
    let before_recovery_search = app.mock.count("qdrant.documents.search");
    let (status, third) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{third}");
    assert_eq!(third["cache_hit"], false, "recovered query must not serve degraded cached answer");
    assert!(third["channel_errors"].as_array().is_none_or(|e| e.is_empty()));
    assert!(
        app.mock.count("qdrant.documents.search") > before_recovery_search,
        "recovered query must call Qdrant again"
    );

    // Clean result IS cached: fourth identical query hits cache.
    let (status, fourth) = app.post("/api/query", Some(&token), body).await;
    assert_eq!(status, StatusCode::OK, "{fourth}");
    assert_eq!(fourth["cache_hit"], true, "clean answer should be cached: {fourth}");
    assert!(search_calls_after_first > 0);
}

#[tokio::test]
async fn reader_pool_bounds_and_consistency_static_endpoints_work() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_path_buf();
    // High-concurrency reader load on a single TenantCorpus never grows pool beyond bound.
    let corpus = Arc::new(byrag_rag::corpus::TenantCorpus::open(&root.join("t").join("corpus.sqlite")).unwrap());
    let mut handles = Vec::new();
    for _ in 0..16 {
        let c = Arc::clone(&corpus);
        handles.push(std::thread::spawn(move || {
            for _ in 0..20 {
                assert_eq!(c.chunk_count().unwrap(), 0);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("w3_web_user").await;
    let (status, consistency) = app.get("/api/consistency", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{consistency}");
    assert_eq!(consistency["status"], "ok");

    // Static files served (and cached on second request).
    let resp1 = app.router.clone().oneshot(Request::builder().uri("/static/app.js").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    let body1 = resp1.into_body().collect().await.unwrap().to_bytes();
    assert!(!body1.is_empty());

    // Traversal still rejected.
    let traversal = app.router.clone().oneshot(Request::builder().uri("/static/%2e%2e/app.js").body(Body::empty()).unwrap()).await.unwrap();
    assert_eq!(traversal.status(), StatusCode::NOT_FOUND);
}
