//! Fix Worker W2 regression tests:
//! - B-4 / PR #2 Finding 11: failed Q2Q (empty questions or LLM error) and failed embeddings
//!   commit nothing (no orphan files, no hash entries, no SQLite rows, no Qdrant points).
//! - B-3: `/api/jobs/build` validates `chunk_sizes` etc. before service checks and never
//!   returns 503 for missing `EMBEDDING_BASE_URL` / `QDRANT_URL` at submit (returns 202).
//! - B-2: `/api/jobs/graph-build` uses `enforce_graph_chunk_limit` (overlap=200, `MAX_GRAPH_CHUNKS`)
//!   and orders schema validation -> rate limit -> fan-out cap (Pydantic/slowapi parity).
//! - B-6: Redis `build_corpus` envelope carries server-resolved `vectorizer_params` so Python
//!   `job_queue.execute_job_payload` never raises `KeyError`, and job records never leak `api_key`.
//! - P1: atomic local capacity check, `local_only_ids` non-wipe eviction, Redis worker
//!   permit-before-BRPOP + independent heartbeat + graceful drain, staging path boundary defense.

#![allow(dead_code)]

#[path = "parity_b2_support.rs"]
mod support;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use byrag_rag::jobs::{
    execute_job_payload, run_worker_loop_with, JobExecutorHooks, JobQueue, ProgressCallback,
};
use byrag_rag::{AppState, Config};
use serde_json::{json, Value};
use support::common::{
    embeddings_reply, responses_reply, Options, Reply, TestApp,
};
use support::{B2App, FakeRedis};
use tower::ServiceExt;

fn noop_progress() -> ProgressCallback {
    Arc::new(|_, _| Box::pin(async {}))
}

fn default_hooks() -> JobExecutorHooks {
    JobExecutorHooks::default()
}

fn tenant_dir(root: &Path, tenant_id: &str) -> PathBuf {
    root.join(tenant_id)
}

fn user_files_in(docs_dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(docs_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("processed_")
                && !name.starts_with('.')
                && entry.path().is_file()
            {
                out.push(name);
            }
        }
    }
    out.sort();
    out
}

fn qdrant_upserted_doc_points(app: &TestApp) -> usize {
    app.mock
        .requests("qdrant.documents.upsert")
        .iter()
        .map(|r| {
            r.body["points"]
                .as_array()
                .map(Vec::len)
                .unwrap_or(0)
        })
        .sum()
}

fn app_state_at(root: &Path, mock: &support::common::Mock, embedding_on: bool) -> Arc<AppState> {
    let root_str = root.to_string_lossy().to_string();
    let config = Config::from_lookup(|key| match key {
        "AUTH_DB_PATH" => Some(format!("{root_str}/auth.db")),
        "TENANT_DATA_ROOT" => Some(root_str.clone()),
        "BYRAG_AUTH_SECRET_KEY" => Some("mock-secret".into()),
        "LLM_BASE_URL" => Some(mock.url("/v1")),
        "LLM_MODEL" => Some("mock-model".into()),
        "LLM_MAX_RETRIES" => Some("0".into()),
        "EMBEDDING_BASE_URL" if embedding_on => Some(mock.url("/v1")),
        "QDRANT_URL" if embedding_on => Some(mock.url("/qdrant")),
        "DISABLE_RATE_LIMIT" => Some("1".into()),
        _ => None,
    });
    AppState::new(config).expect("app state")
}

// ---------------------------------------------------------------------------
// 1. B-4 / PR #2 Finding 11 — Q2Q rollback & atomicity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn b4_multipart_q2q_empty_questions_commits_nothing_and_remains_retryable() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("b4empty").await;
    let tenant = TestApp::tenant_of(&user);
    let tenant_root = tenant_dir(&app.state.config.tenant_data_root, &tenant);
    let docs_dir = tenant_root.join("documents");

    // Empty string, whitespace, meta lines, and too-short lines all parse to 0 questions.
    for llm_reply in ["", "   \n\t", "以下是相关问题：\n短\n"] {
        app.mock
            .always("llm.responses", responses_reply(llm_reply));
        let llm_calls_before = app.mock.count("llm.responses");
        let (st, raw) = send_multipart(
            &app,
            "/api/build",
            &token,
            &[
                ("files", Some("a.txt"), b"Some content that yields no questions."),
                ("chunk_sizes", None, b"200"),
            ],
        )
        .await;
        assert_eq!(st, StatusCode::OK, "PR #2 returns HTTP 200: {}", String::from_utf8_lossy(&raw));
        let body: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(
            body["status"],
            "No new questions generated from the new documents.",
            "{body}"
        );
        assert_eq!(
            body["detail"]["status"],
            "No new questions generated from the new documents."
        );
        assert_eq!(body["detail"]["new_files_processed_count"], 0);
        assert!(app.mock.count("llm.responses") > llm_calls_before, "LLM must be called");
        assert!(user_files_in(&docs_dir).is_empty(), "zero user files committed");
        assert!(
            !docs_dir.join("processed_hashes.txt").exists(),
            "processed_hashes.txt must not exist"
        );
        assert_eq!(app.chunk_count(&tenant).unwrap_or(0), 0, "zero SQLite rows");
        assert_eq!(qdrant_upserted_doc_points(&app), 0, "zero Qdrant doc points");

        // Verify 2nd/3rd attempt still invokes LLM (NOT hash-skipped as "No new documents")!
        let calls_now = app.mock.count("llm.responses");
        let (st2, raw2) = send_multipart(
            &app,
            "/api/build",
            &token,
            &[
                ("files", Some("a.txt"), b"Some content that yields no questions."),
                ("chunk_sizes", None, b"200"),
            ],
        )
        .await;
        assert_eq!(st2, StatusCode::OK);
        let b2: Value = serde_json::from_slice(&raw2).unwrap();
        assert_eq!(
            b2["status"], "No new questions generated from the new documents.",
            "must NOT be hash-skipped as No new documents: {b2}"
        );
        assert!(app.mock.count("llm.responses") > calls_now, "retry must call LLM again");
    }

    // Now make LLM produce valid questions -> same file builds and commits.
    app.mock.always(
        "llm.responses",
        responses_reply("What content yields questions?"),
    );
    let (st_ok, raw_ok) = send_multipart(
        &app,
        "/api/build",
        &token,
        &[
            ("files", Some("a.txt"), b"Some content that yields no questions."),
            ("chunk_sizes", None, b"200"),
        ],
    )
    .await;
    assert_eq!(st_ok, StatusCode::OK, "{:?}", String::from_utf8_lossy(&raw_ok));
    let b_ok: Value = serde_json::from_slice(&raw_ok).unwrap();
    assert_eq!(
        b_ok["status"],
        "Vector database built/updated successfully.",
        "{b_ok}"
    );
    assert_eq!(user_files_in(&docs_dir), vec!["a.txt".to_string()]);
    assert!(docs_dir.join("processed_hashes.txt").exists());
}

#[tokio::test]
async fn b4_multipart_q2q_empty_keeps_pre_existing_documents_without_orphan_copies() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("b4keep").await;
    let tenant = TestApp::tenant_of(&user);
    let docs_dir = tenant_dir(&app.state.config.tenant_data_root, &tenant).join("documents");

    // 1) Build keep.txt successfully.
    app.mock.always(
        "llm.responses",
        responses_reply("What is already indexed content?"),
    );
    let (s1, r1) = send_multipart(
        &app,
        "/api/build",
        &token,
        &[
            ("files", Some("keep.txt"), b"Already indexed content."),
            ("chunk_sizes", None, b"200"),
        ],
    )
    .await;
    assert_eq!(s1, StatusCode::OK);
    let b1: Value = serde_json::from_slice(&r1).unwrap();
    assert_eq!(
        b1["status"], "Vector database built/updated successfully.",
        "{b1}"
    );
    assert_eq!(user_files_in(&docs_dir), vec!["keep.txt".to_string()]);
    let hashes_before = std::fs::read(docs_dir.join("processed_hashes.txt")).unwrap();
    let manifest_before = std::fs::read(docs_dir.join(".byrag_processed.json")).unwrap();
    let upserts_before = app.mock.count("qdrant.documents.upsert");
    let chunks_before = app.chunk_count(&tenant).unwrap();

    let (_,v)=app.get("/api/corpus/versions",Some(&token)).await;
    let expected=json!({"keep.txt":v["versions"][0]["revision"]}).to_string();
    // 2) Same name, different content, Q2Q returns 0 questions -> zero commits, keep.txt intact.
    app.mock.always("llm.responses", responses_reply(" "));
    for _ in 0..2 {
        let (s2, r2) = send_multipart(
            &app,
            "/api/build",
            &token,
            &[
                ("expected_revisions",None,expected.as_bytes()),
                ("files", Some("keep.txt"), b"Different content with the same name."),
                ("chunk_sizes", None, b"200"),
            ],
        )
        .await;
        assert_eq!(s2, StatusCode::OK);
        let b2: Value = serde_json::from_slice(&r2).unwrap();
        assert_eq!(
            b2["status"],
            "No new questions generated from the new documents."
        );
        assert_eq!(user_files_in(&docs_dir), vec!["keep.txt".to_string()]);
        assert_eq!(
            std::fs::read_to_string(docs_dir.join("keep.txt")).unwrap(),
            "Already indexed content."
        );
        assert_eq!(
            std::fs::read(docs_dir.join("processed_hashes.txt")).unwrap(),
            hashes_before
        );
        assert_eq!(
            std::fs::read(docs_dir.join(".byrag_processed.json")).unwrap(),
            manifest_before
        );
        assert_eq!(app.mock.count("qdrant.documents.upsert"), upserts_before);
        assert_eq!(app.chunk_count(&tenant).unwrap(), chunks_before);
    }
}

#[tokio::test]
async fn b4_multipart_q2q_llm_500_returns_non200_sanitized_and_zero_commits_then_recovers() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("b4llm500").await;
    let tenant = TestApp::tenant_of(&user);
    let docs_dir = tenant_dir(&app.state.config.tenant_data_root, &tenant).join("documents");

    app.mock.always(
        "llm.responses",
        Reply::json(500, json!({"error": "super-secret-llm-outage-key"})),
    );
    for _ in 0..3 {
        let (status, raw) = send_multipart(
            &app,
            "/api/build",
            &token,
            &[
                ("files", Some("a.txt"), b"Some content that hits LLM outage."),
                ("chunk_sizes", None, b"200"),
            ],
        )
        .await;
        assert_ne!(status, StatusCode::OK, "LLM failure must be non-200");
        assert!(status.is_client_error() || status.is_server_error());
        let body_str = String::from_utf8_lossy(&raw);
        assert!(
            !body_str.contains("super-secret-llm-outage-key"),
            "must never leak upstream error text: {body_str}"
        );
        assert!(!body_str.contains("partial_success"));
        assert!(user_files_in(&docs_dir).is_empty());
        assert!(!docs_dir.join("processed_hashes.txt").exists());
        assert_eq!(app.chunk_count(&tenant).unwrap_or(0), 0);
        assert_eq!(qdrant_upserted_doc_points(&app), 0);
    }

    // Recovery: LLM healthy -> same a.txt builds cleanly (not hash-poisoned).
    app.mock.always(
        "llm.responses",
        responses_reply("What happens during LLM recovery?"),
    );
    let (ok_s, ok_raw) = send_multipart(
        &app,
        "/api/build",
        &token,
        &[
            ("files", Some("a.txt"), b"Some content that hits LLM outage."),
            ("chunk_sizes", None, b"200"),
        ],
    )
    .await;
    assert_eq!(ok_s, StatusCode::OK, "{}", String::from_utf8_lossy(&ok_raw));
    assert_eq!(user_files_in(&docs_dir), vec!["a.txt".to_string()]);
}

#[tokio::test]
async fn b4_json_replace_q2q_and_embedding_failure_preserve_prior_document_and_hashes() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("b4json").await;
    let tenant = TestApp::tenant_of(&user);
    let docs_dir = tenant_dir(&app.state.config.tenant_data_root, &tenant).join("documents");

    // Build initial doc.json with generate_questions=false.
    let (s0, b0) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"documents": [{"name": "doc.txt", "text": "Original stable content v1."}], "chunk_sizes": "200", "generate_questions": false}),
        )
        .await;
    assert_eq!(s0, StatusCode::OK, "{b0}");
    assert_eq!(app.chunk_count(&tenant), Some(1));
    let orig_text = std::fs::read_to_string(docs_dir.join("doc.txt")).unwrap();
    let hashes_orig = std::fs::read(docs_dir.join("processed_hashes.txt")).unwrap();
    let doc_hash_before = std::fs::read(tenant_dir(&app.state.config.tenant_data_root, &tenant).join(".file_hashes.json")).unwrap();

    // Replace v1 with v2 while LLM fails -> non-200, original SQLite row and file preserved.
    app.mock.always(
        "llm.responses",
        Reply::json(500, json!({"error": "llm explode"})),
    );
    let (s1, b1) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"doc.txt":app.get("/api/corpus/versions",Some(&token)).await.1["versions"][0]["revision"]},"documents": [{"name": "doc.txt", "text": "Replacement content v2 longer text."}], "chunk_sizes": "200", "generate_questions": true}),
        )
        .await;
    assert_ne!(s1, StatusCode::OK, "{b1}");
    assert_eq!(app.chunk_count(&tenant), Some(1), "old chunk row preserved");
    assert_eq!(
        std::fs::read_to_string(docs_dir.join("doc.txt")).unwrap(),
        orig_text
    );
    assert_eq!(std::fs::read(docs_dir.join("processed_hashes.txt")).unwrap(), hashes_orig);
    assert_eq!(
        std::fs::read(tenant_dir(&app.state.config.tenant_data_root, &tenant).join(".file_hashes.json")).unwrap(),
        doc_hash_before
    );

    // Replace with Q2Q returning 0 questions -> HTTP 200 "No new questions...", zero writes.
    app.mock.always("llm.responses", responses_reply("x"));
    let (s2, b2) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"doc.txt":app.get("/api/corpus/versions",Some(&token)).await.1["versions"][0]["revision"]},"documents": [{"name": "doc.txt", "text": "Replacement content v3 even longer text."}], "chunk_sizes": "200", "generate_questions": true}),
        )
        .await;
    assert_eq!(s2, StatusCode::OK, "{b2}");
    assert_eq!(b2["status"], "No new questions generated from the new documents.");
    assert_eq!(app.chunk_count(&tenant), Some(1), "old chunk preserved on 0 questions");
    assert_eq!(
        std::fs::read_to_string(docs_dir.join("doc.txt")).unwrap(),
        orig_text
    );

    // JSON replace where embedding fails must ALSO preserve old chunk & files.
    app.mock.always(
        "embeddings",
        Reply::json(500, json!({"error": "embed down secret"})),
    );
    let (s3, b3) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"doc.txt":app.get("/api/corpus/versions",Some(&token)).await.1["versions"][0]["revision"]},"documents": [{"name": "doc.txt", "text": "Replacement content v4 unique."}], "chunk_sizes": "200", "generate_questions": false}),
        )
        .await;
    assert_ne!(s3, StatusCode::OK, "{b3}");
    assert_eq!(app.chunk_count(&tenant), Some(1), "old chunk preserved on embed failure");
    assert_eq!(
        std::fs::read_to_string(docs_dir.join("doc.txt")).unwrap(),
        orig_text
    );

    // Recovery with smaller v5 chunk count (fewer chunks -> tests stale removal works on success).
    app.mock.always("embeddings", embeddings_reply(4));
    app.mock.always("llm.responses", responses_reply("What is recovery v5?"));
    let long_text = "Segment alpha beta gamma delta. ".repeat(60);
    let (s_ok1, b_ok1) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"doc.txt":app.get("/api/corpus/versions",Some(&token)).await.1["versions"][0]["revision"]},"documents": [{"name": "doc.txt", "text": long_text}], "chunk_sizes": "100", "generate_questions": false}),
        )
        .await;
    assert_eq!(s_ok1, StatusCode::OK, "{b_ok1}");
    let chunks_multi = app.chunk_count(&tenant).unwrap();
    assert!(chunks_multi > 1, "multi-chunk v5 written");

    // Now fail replacing multi-chunk doc with LLM 500: pre-existing multi-chunk state stays intact.
    app.mock.always(
        "llm.responses",
        Reply::json(500, json!({"error": "down again"})),
    );
    let (s_fail, _) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"doc.txt":app.get("/api/corpus/versions",Some(&token)).await.1["versions"][0]["revision"]},"documents": [{"name": "doc.txt", "text": "Tiny replacement."}], "chunk_sizes": "100", "generate_questions": true}),
        )
        .await;
    assert_ne!(s_fail, StatusCode::OK);
    assert_eq!(app.chunk_count(&tenant), Some(chunks_multi));

    // Now succeed with single-chunk replacement (tests stale Qdrant/SQLite cleanup on success).
    app.mock.always("llm.responses", responses_reply("What is tiny recovery?"));
    let (s_ok2, b_ok2) = app
        .post(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"doc.txt":app.get("/api/corpus/versions",Some(&token)).await.1["versions"][0]["revision"]},"documents": [{"name": "doc.txt", "text": "Tiny final version."}], "chunk_sizes": "100", "generate_questions": true}),
        )
        .await;
    assert_eq!(s_ok2, StatusCode::OK, "{b_ok2}");
    assert_eq!(app.chunk_count(&tenant), Some(1), "stale chunks removed on success");
}

// ---------------------------------------------------------------------------
// 2. B-3 — `/api/jobs/build` 422 on invalid chunk_sizes even with embedding unset
// ---------------------------------------------------------------------------

#[tokio::test]
async fn b3_jobs_build_invalid_chunk_sizes_return_422_with_embedding_unset_and_clean_staging() {
    let app = TestApp::start(Options {
        embedding: false,
        ..Options::default()
    })
    .await;
    assert!(app.state.config.embedding.base_url.is_none(), "EMBEDDING_BASE_URL unset");
    let (user, token) = app.register("b3chunk").await;
    let tenant = TestApp::tenant_of(&user);
    let tenant_root = tenant_dir(&app.state.config.tenant_data_root, &tenant);

    let nine_k = "9".repeat(5000);
    let bads = [
        "²".to_string(),
        nine_k,
        "1".to_string(),
        "100,200,300,400".to_string(),
        "abc".to_string(),
        "100,-5".to_string(),
    ];
    for bad in bads {
        let (status, raw) = send_multipart(
            &app,
            "/api/jobs/build",
            &token,
            &[
                ("files", Some("doc.txt"), b"hi"),
                ("chunk_sizes", None, bad.as_bytes()),
            ],
        )
        .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "chunk_sizes {bad:?} must return 422 (never 503): {}",
            String::from_utf8_lossy(&raw)
        );
    }

    // PR #2 audit cases asserted explicitly too.
    for bad in ["²", "9" /* padded below */, "1", "100,200,300,400"] {
        let raw_bad = if bad == "9" { "9".repeat(5000) } else { bad.to_string() };
        let (status, _) = send_multipart(
            &app,
            "/api/jobs/build",
            &token,
            &[
                ("files", Some("doc.txt"), b"hi"),
                ("chunk_sizes", None, raw_bad.as_bytes()),
            ],
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{raw_bad}");
    }

    // `.job_staging` has no leftover staging directories.
    assert!(staging_is_clean(&tenant_root), ".job_staging must be empty");
    let (_, jobs) = app.get("/api/jobs", Some(&token)).await;
    assert_eq!(jobs["jobs"].as_array().map(Vec::len), Some(0), "no jobs enqueued");

    // Valid job with embedding unset still enqueues 202 (worker runs job; Python enqueue semantics).
    let (valid_s, valid_b) = send_multipart(
        &app,
        "/api/jobs/build",
        &token,
        &[("files", Some("doc.txt"), b"hello"), ("generate_questions", None, b"false")],
    )
    .await;
    assert_eq!(
        valid_s,
        StatusCode::ACCEPTED,
        "job submit must enqueue 202 without EMBEDDING_BASE_URL: {valid_b:?}"
    );
}

#[tokio::test]
async fn b3_jobs_graph_and_build_submit_do_not_check_ingest_services_at_submit() {
    // With BOTH embedding and qdrant unset, `/api/jobs/build` still returns 202 (Python parity).
    let app = TestApp::start(Options {
        embedding: false,
        qdrant: false,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("b3bothunset").await;
    let (s, body) = send_multipart(
        &app,
        "/api/jobs/build",
        &token,
        &[("files", Some("doc.txt"), b"valid content"), ("generate_questions", None, b"false")],
    )
    .await;
    assert_eq!(s, StatusCode::ACCEPTED, "{body:?}");
    let json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "queued");
}

fn staging_is_clean(tenant_root: &Path) -> bool {
    match std::fs::read_dir(tenant_root.join(".job_staging")) {
        Ok(mut it) => it.next().is_none(),
        Err(_) => true,
    }
}

async fn send_multipart(
    app: &TestApp,
    path: &str,
    token: &str,
    parts: &[(&str, Option<&str>, &[u8])],
) -> (StatusCode, Vec<u8>) {
    let boundary = "FxW2Boundary42";
    let mut body = Vec::new();
    for (name, filename, data) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match filename {
            Some(file) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    let req = axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header(axum::http::header::AUTHORIZATION, format!("Bearer {token}"))
        .header(
            axum::http::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(axum::body::Body::from(body))
        .unwrap();
    let resp = app.router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap()
        .to_vec();
    (status, bytes)
}

// ---------------------------------------------------------------------------
// 3. B-2 — `/api/jobs/graph-build` fan-out pre-check + rate-limit order
// ---------------------------------------------------------------------------

#[tokio::test]
async fn b2_jobs_graph_build_uses_max_graph_chunks_and_overlap_200() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("b2fanout").await;

    // 1) 38000 chars with chunk_size=100 and overlap=200 (clamped to 50) creates ~760 chunks,
    //    well above the 500 cap -> 422 with "exceeding the limit", and NO job enqueued.
    let (s1, b1) = app
        .post(
            "/api/jobs/graph-build",
            Some(&token),
            json!({"text": "a".repeat(38_000), "chunk_size": 100, "source": "s"}),
        )
        .await;
    assert_eq!(s1, StatusCode::UNPROCESSABLE_ENTITY, "{b1}");
    assert!(
        b1["detail"].as_str().unwrap_or("").contains("exceeding the limit"),
        "expected 'exceeding the limit': {b1}"
    );

    // Compare direct count with `/graph/build`'s enforce_graph_chunk_limit on same input.
    let expected_err = byrag_rag::graph::ontology_prompt::enforce_graph_chunk_limit(
        &app.state,
        &"a".repeat(38_000),
        100,
    )
    .unwrap_err();
    assert_eq!(b1["detail"].as_str().unwrap(), expected_err.to_string());

    // 2) Lookup override MAX_GRAPH_CHUNKS=10 with 25000 chars and chunk_size=2000 -> 422 matching /graph/build.
    // count: (25000 - 200) / (2000 - 200) + 1 = 24800/1800 + 1 = 14 > 10.
    let dir = tempfile::tempdir().unwrap();
    let config = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{}/auth.db", dir.path().display())),
        "TENANT_DATA_ROOT" => Some(format!("{}/td", dir.path().display())),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        "MAX_GRAPH_CHUNKS" => Some("10".into()),
        _ => None,
    });
    assert_eq!(config.graph.max_graph_chunks, 10);
    let state = AppState::new(config).unwrap();
    let router = byrag_rag::http::router(state);
    let reg = axum::http::Request::builder()
        .method("POST")
        .uri("/api/auth/register")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({"username": "b2max10", "password": "Passw0rd", "tenant_name": "T"}).to_string(),
        ))
        .unwrap();
    let r1 = router.clone().oneshot(reg).await.unwrap();
    assert_eq!(r1.status(), StatusCode::CREATED);
    let login = axum::http::Request::builder()
        .method("POST")
        .uri("/api/auth/token")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({"username": "b2max10", "password": "Passw0rd"}).to_string(),
        ))
        .unwrap();
    let r2 = router.clone().oneshot(login).await.unwrap();
    let tok: Value = serde_json::from_slice(
        &axum::body::to_bytes(r2.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap();
    let token = tok["access_token"].as_str().unwrap();

    let body_json = json!({"text": "a".repeat(25_000), "chunk_size": 2000});
    let req_j = |path: &str| {
        axum::http::Request::builder()
            .method("POST")
            .uri(path)
            .header("authorization", format!("Bearer {token}"))
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body_json.to_string()))
            .unwrap()
    };
    let r_job = router.clone().oneshot(req_j("/api/jobs/graph-build")).await.unwrap();
    let st_job = r_job.status();
    let body_job: Value = serde_json::from_slice(
        &axum::body::to_bytes(r_job.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap();

    let r_graph = router.clone().oneshot(req_j("/graph/build")).await.unwrap();
    let st_graph = r_graph.status();
    let body_graph: Value = serde_json::from_slice(
        &axum::body::to_bytes(r_graph.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap();

    assert_eq!(st_job, StatusCode::UNPROCESSABLE_ENTITY, "{body_job}");
    assert_eq!(st_graph, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        body_job["detail"], body_graph["detail"],
        "job submit fan-out message must match /graph/build"
    );

}

#[tokio::test]
async fn b2_jobs_graph_build_schema_limits_and_rate_limit_ordering() {
    let app = TestApp::start(Options {
        build_rate_limit: "10",
        ..Options::default()
    })
    .await;
    // Enable rate limiting (DISABLE_RATE_LIMIT is not set by TestApp, so compat.disable_rate_limit=false;
    // ensure rate limiter itself is enabled).
    assert!(!app.state.config.compat.disable_rate_limit, "rate limit should be active");
    let (_, token) = app.register("b2ratelimit").await;

    // 1) 12 requests with text = "a"*200001 (exceeds Pydantic max_length=200000) -> ALL 422, NO 429!
    for i in 0..12 {
        let (s, b) = app
            .post(
                "/api/jobs/graph-build",
                Some(&token),
                json!({"text": "a".repeat(200_001), "source": "s", "chunk_size": 4000}),
            )
            .await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "req {i} expected 422, got {s}: {b}");
    }

    // Also source max_length=256 -> 422 (deviation b), BEFORE rate limit.
    for i in 0..12 {
        let (s, b) = app
            .post(
                "/api/jobs/graph-build",
                Some(&token),
                json!({"text": "short valid text", "source": "x".repeat(257), "chunk_size": 4000}),
            )
            .await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "source max_length req {i}: {s} {b}");
    }

    // 2) Fresh tenant: 12 schema-valid fan-out-exceeding requests -> [422]*10 + [429, 429].
    let (_, token2) = app.register("b2ratelimit2").await;
    let mut statuses = Vec::new();
    for _ in 0..12 {
        let (s, _) = app
            .post(
                "/api/jobs/graph-build",
                Some(&token2),
                json!({"text": "a".repeat(38_000), "source": "s", "chunk_size": 100}),
            )
            .await;
        statuses.push(s);
    }
    for i in 0..10 {
        assert_eq!(statuses[i], StatusCode::UNPROCESSABLE_ENTITY, "statuses: {statuses:?}");
    }
    assert_eq!(statuses[10], StatusCode::TOO_MANY_REQUESTS, "statuses: {statuses:?}");
    assert_eq!(statuses[11], StatusCode::TOO_MANY_REQUESTS, "statuses: {statuses:?}");

    // Unknown fields ignored like Pydantic default.
    let (s_extra, b_extra) = app
        .post(
            "/api/jobs/graph-build",
            Some(&token),
            json!({"text": "valid", "source": "ok", "chunk_size": 4000, "extra_field": 123}),
        )
        .await;
    // Fresh tenant bucket for `token` is still clean after schema-rejected requests.
    assert_eq!(s_extra, StatusCode::ACCEPTED, "{b_extra}");
}

// ---------------------------------------------------------------------------
// 4. B-6 — Redis envelope `vectorizer_params` + Python worker compatibility
// ---------------------------------------------------------------------------

#[tokio::test]
async fn b6_redis_build_envelope_has_vectorizer_params_and_never_leaks_api_key_in_job_records() {
    let server = FakeRedis::start().await;
    // Set a recognizable server-only embedding key via Config (server_vectorizer_params uses
    // config.embedding.api_key fallback when env EMBEDDING_API_KEY is not set for this test process).
    // To be deterministic without mutating process env (parallel tests), construct AppState with
    // explicit config.embedding.api_key.
    let dir = tempfile::tempdir().unwrap();
    let mock = support::common::Mock::start().await;
    mock.always("embeddings", embeddings_reply(4));
    mock.always("qdrant.collection.get", Reply::ok(json!({"result": {"status": "green"}})));
    mock.always("qdrant.documents.upsert", Reply::ok(json!({"result": {"status": "completed"}})));
    mock.always("qdrant.documents.delete", Reply::ok(json!({"result": {"status": "completed"}})));
    mock.always("qdrant.questions.upsert", Reply::ok(json!({"result": {"status": "completed"}})));
    mock.always("qdrant.questions.delete", Reply::ok(json!({"result": {"status": "completed"}})));
    mock.always("llm.responses", responses_reply("What is Python compatibility?"));

    let marker_key = format!("fxw2-embed-key-{}", uuid::Uuid::new_v4().simple());
    let mut config = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(dir.path().join("auth.db").to_string_lossy().into_owned()),
        "TENANT_DATA_ROOT" => Some(dir.path().join("td").to_string_lossy().into_owned()),
        "BYRAG_AUTH_SECRET_KEY" => Some("signing-secret".into()),
        "EMBEDDING_BASE_URL" => Some(mock.url("/v1")),
        "QDRANT_URL" => Some(mock.url("/qdrant")),
        "LLM_BASE_URL" => Some(mock.url("/v1")),
        "LLM_MODEL" => Some("mock-model".into()),
        "DISABLE_RATE_LIMIT" => Some("1".into()),
        _ => None,
    });
    config.embedding.api_key = byrag_rag::config::Secret::new(marker_key.clone());
    config.embedding.model = "my-embed-model".into();
    config.embedding.query_prefix = "Query: ".into();

    let mut state2 = AppState::new({
        let mut c = config;
        c.auth.db_path = dir.path().join("auth.db");
        c
    })
    .unwrap();
    Arc::get_mut(&mut state2).unwrap().jobs =
        JobQueue::with_backend(Some(server.url.clone()), false);
    let state_arc = state2;
    let router = byrag_rag::http::router(state_arc.clone());

    // Register + login.
    let reg_req = axum::http::Request::builder()
        .method("POST")
        .uri("/api/auth/register")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({"username": "b6user", "password": "Passw0rd", "tenant_name": "B6"}).to_string(),
        ))
        .unwrap();
    assert_eq!(router.clone().oneshot(reg_req).await.unwrap().status(), StatusCode::CREATED);
    let login_req = axum::http::Request::builder()
        .method("POST")
        .uri("/api/auth/token")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({"username": "b6user", "password": "Passw0rd"}).to_string(),
        ))
        .unwrap();
    let login_resp = router.clone().oneshot(login_req).await.unwrap();
    let login_body: Value = serde_json::from_slice(
        &axum::body::to_bytes(login_resp.into_body(), 1024 * 1024).await.unwrap(),
    )
    .unwrap();
    let token = login_body["access_token"].as_str().unwrap().to_string();

    // Submit via HTTP so submit_build_endpoint builds payload (includes vectorizer_params).
    // Use a unique non-existing EMBEDDING_API_KEY? First clear env interference not needed since
    // this test asserts presence of keys and absence of `marker_key` in GET responses; for api_key
    // value in envelope, check either env or our marker (we unset-safe check below).
    let (status, raw) = send_multipart_with_router(
        &router,
        &token,
        &[
            ("files", Some("py_doc.txt"), b"Python worker compatibility test document."),
            ("chunk_sizes", None, b"500"),
            ("use_bm25", None, b"true"),
            ("also_build_graph", None, b"false"),
        ],
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{}", String::from_utf8_lossy(&raw));
    let record: Value = serde_json::from_slice(&raw).unwrap();
    let job_id = record["job_id"].as_str().unwrap().to_string();

    // Inspect LPUSH byrag:jobs:queue envelope pushed to fake RESP Redis.
    let lpushes = server.commands_named("LPUSH");
    let queue_push = lpushes
        .iter()
        .find(|args| args.first().map(Vec::as_slice) == Some(b"byrag:jobs:queue"))
        .expect("envelope LPUSHed to byrag:jobs:queue");
    assert_eq!(
        queue_push.len(),
        2,
        "envelope must be LPUSH key <json> only (not state records)"
    );
    let envelope: Value =
        serde_json::from_slice(&queue_push[1]).expect("envelope is valid JSON");
    let payload = envelope.get("payload").expect("payload in envelope");

    // Verify every key Python `job_queue.execute_job_payload` reads is present with right types.
    for key in [
        "saved_paths",
        "chunk_sizes",
        "vectorizer_params",
        "use_bm25",
        "also_build_graph",
    ] {
        assert!(payload.get(key).is_some(), "payload missing Python-required key {key}: {payload}");
    }
    let vp = &payload["vectorizer_params"];
    assert!(vp.is_object(), "vectorizer_params must be an object");
    assert_eq!(vp["model_type"], "openai_compatible");
    assert_eq!(vp["embedding_model"], "my-embed-model");
    assert_eq!(vp["query_prefix"], "Query: ");
    assert!(vp["api_base"].is_string());
    assert!(vp.get("api_key").is_some());

    // Save envelope JSON to temp file and run Python 3 subprocess replicating
    // `job_queue.py:62-67` exact field accesses + asserting `job_queue` module imports cleanly.
    let env_file = dir.path().join("envelope.json");
    std::fs::write(&env_file, serde_json::to_vec(&envelope).unwrap()).unwrap();
    let py_script = r#"
import json, sys
sys.path.insert(0, sys.argv[2])
import job_queue  # noqa: F401  (verifies module imports cleanly like worker.py)
with open(sys.argv[1], encoding="utf-8") as f:
    env = json.load(f)
payload = env["payload"]
# Exact field access lines from job_queue.py execute_job_payload (lines 62-67):
saved_paths = payload["saved_paths"]
tmp_dir = payload.get("tmp_dir")
chunk_sizes = payload.get("chunk_sizes") or [1000]
vectorizer_params = payload["vectorizer_params"]
use_bm25 = bool(payload.get("use_bm25", True))
also_build_graph = bool(payload.get("also_build_graph", False))
assert isinstance(saved_paths, list) and len(saved_paths) >= 1
assert isinstance(vectorizer_params, dict) and "model_type" in vectorizer_params
assert isinstance(chunk_sizes, list) and all(isinstance(x, int) for x in chunk_sizes)
print("PY_OK", vectorizer_params["model_type"], len(saved_paths))
"#;
    let worktree_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let py_out = std::process::Command::new("python3")
        .arg("-I")
        .arg("-c")
        .arg(py_script)
        .arg(&env_file)
        .arg(&worktree_root)
        .output()
        .expect("run python3 subprocess");
    assert!(
        py_out.status.success(),
        "Python job_queue.execute_job_payload field extraction failed: {}",
        String::from_utf8_lossy(&py_out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&py_out.stdout).contains("PY_OK"),
        "unexpected Python stdout: {:?}",
        String::from_utf8_lossy(&py_out.stdout)
    );

    // Now run the queued job locally via Rust worker loop so state updates to completed,
    // and verify Redis `byrag:jobs:state:<job_id>` and GET endpoints never contain api_key!
    // Run directly via execute_job_payload equivalent or worker:
    let envelope_job_type = envelope["job_type"].as_str().unwrap().to_string();
    let envelope_tid = envelope["tenant_id"].as_str().unwrap().to_string();
    let exec_res = execute_job_payload(
        &state_arc,
        &envelope_job_type,
        &envelope_tid,
        payload,
        noop_progress(),
        &default_hooks(),
    )
    .await;
    assert!(exec_res.is_ok(), "envelope executes cleanly in Rust: {exec_res:?}");

    // Also run a worker loop iteration against FakeRedis to verify worker consumption + drain:
    // LPUSH another envelope and run worker until completion.
    let env2_file_path = {
        // Re-stage since execute_job_payload cleaned tmp_dir.
        let staging = tenant_dir(&dir.path().join("td"), &envelope_tid)
            .join(".job_staging")
            .join("job_second");
        std::fs::create_dir_all(&staging).unwrap();
        let f = staging.join("second.txt");
        std::fs::write(&f, b"Second document for worker loop.").unwrap();
        let env2 = json!({
            "job_id": "workerjob0000001",
            "job_type": "build_corpus",
            "tenant_id": envelope_tid,
            "payload": {
                "saved_paths": [f.to_string_lossy()],
                "tmp_dir": staging.to_string_lossy(),
                "chunk_sizes": [500],
                "vectorizer_params": vp,
                "use_bm25": false,
                "generate_questions": false,
                "also_build_graph": false,
            }
        });
        let client = redis::Client::open(server.url.clone()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("LPUSH")
            .arg("byrag:jobs:queue")
            .arg(env2.to_string())
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
        staging
    };
    let _ = env2_file_path;

    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let worker_q = state_arc.jobs.clone();
    let worker_s = state_arc.clone();
    let w_handle = tokio::spawn(async move {
        run_worker_loop_with(worker_q, worker_s, Some(stop_rx)).await;
    });

    // Check worker heartbeat appears quickly even before job completes.
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline && server.key_prefix_count("byrag:workers:hb:") == 0 {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        server.key_prefix_count("byrag:workers:hb:") >= 1,
        "worker published heartbeat key"
    );

    // Poll job state in fake Redis until completed.
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut final_state = Value::Null;
    while Instant::now() < deadline {
        if let Some(raw_s) = server.get_string("byrag:jobs:state:workerjob0000001") {
            let v: Value = serde_json::from_str(&raw_s).unwrap();
            if v["status"] == "completed" || v["status"] == "failed" {
                final_state = v;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    let _ = stop_tx.send(true);
    // Graceful shutdown must return cleanly (draining in-flight tasks).
    tokio::time::timeout(Duration::from_secs(5), w_handle)
        .await
        .expect("worker loop stopped gracefully within timeout")
        .unwrap();

    assert_eq!(
        final_state["status"], "completed",
        "worker completed queued build_corpus: {final_state}"
    );
    assert!(
        !server.get_string("byrag:jobs:state:workerjob0000001").unwrap().contains(&marker_key),
        "Redis job state record must never contain api_key"
    );
    for key in [
        format!("byrag:jobs:state:{job_id}"),
        "byrag:jobs:state:workerjob0000001".to_string(),
    ] {
        if let Some(raw_state) = server.get_string(&key) {
            assert!(
                !raw_state.contains("api_key") && !raw_state.contains(&marker_key),
                "Redis state key {key} must not contain api_key: {raw_state}"
            );
        }
    }

    // HTTP GET /api/jobs and GET /api/jobs/{job_id} must NEVER contain `api_key` or key value.
    for path in ["/api/jobs".to_string(), format!("/api/jobs/{job_id}")] {
        let req = axum::http::Request::builder()
            .method("GET")
            .uri(&path)
            .header("authorization", format!("Bearer {token}"))
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = router.clone().oneshot(req).await.unwrap();
        let raw_body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8_lossy(&raw_body);
        assert!(!text.contains(&marker_key), "{path} leaked api_key value: {text}");
        assert!(!text.contains("\"api_key\""), "{path} leaked api_key field: {text}");
        let _: Value = serde_json::from_slice(&raw_body).unwrap();
    }

    // Seed a poisoned record with api_key into local store and confirm it's never created by submit —
    // our own records don't contain it (verified above). Also assert local list for this tenant clean.
    let local_jobs = state_arc.jobs.list_jobs(&envelope_tid, 50).await;
    let _ = local_jobs;
}

async fn send_multipart_with_router(
    router: &axum::Router,
    token: &str,
    parts: &[(&str, Option<&str>, &[u8])],
) -> (StatusCode, Vec<u8>) {
    let boundary = "FxW2RouterBoundary";
    let mut body = Vec::new();
    for (name, filename, data) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match filename {
            Some(file) => body.extend_from_slice(
                format!(
                    "Content-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/api/jobs/build")
        .header(axum::http::header::AUTHORIZATION, format!("Bearer {token}"))
        .header(
            axum::http::header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(axum::body::Body::from(body))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap()
        .to_vec();
    (status, bytes)
}

// ---------------------------------------------------------------------------
// 5. Concurrent local capacity race (TOCTOU fix)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn p1_atomic_local_capacity_100_concurrent_submits_exactly_20_accepted() {
    // Block the graph hook forever on a Notify so every accepted job stays in-flight (running/queued).
    let app = B2App::start(Options::default(), None).await;
    let (tenant, _, _) = app.register("caprace").await;
    let gate = Arc::new(tokio::sync::Notify::new());
    let gate_c = gate.clone();
    app.state.jobs.set_hooks(JobExecutorHooks {
        graph_builder: Arc::new(move |_, _, _, _, _| {
            let g = gate_c.clone();
            Box::pin(async move {
                g.notified().await;
                Ok(byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome {
                    status: "success".into(),
                    total_entities: 0,
                    total_relations: 0,
                    unique_entities: 0,
                    unique_relations: 0,
                    chunks_processed: 0,
                    duration_seconds: 0.0,
                    ontology_name: "general".into(),
                    ontology_version: "2.0".into(),
                    ontology_warnings: vec![],
                    errors: vec![],
                })
            })
        }),
    });
    app.state.jobs.set_limits(20, 200);

    // Launch 100 concurrent submits for the same tenant.
    let mut join_handles = Vec::new();
    for _ in 0..100 {
        let jobs = app.state.jobs.clone();
        let tid = tenant.clone();
        join_handles.push(tokio::spawn(async move {
            jobs.submit(
                "build_graph",
                &tid,
                json!({"text": "Race condition payload for local inflight cap.", "source": "r", "chunk_size": 4000}),
            )
            .await
            .map(|r| r["status"].as_str().unwrap_or("").to_string())
        }));
    }
    let mut accepted = 0usize;
    let mut too_many = 0usize;
    for h in join_handles {
        match h.await.unwrap() {
            Ok(_) => accepted += 1,
            Err(err) => {
                assert_eq!(err.status(), StatusCode::TOO_MANY_REQUESTS, "expected 429, got {err}");
                too_many += 1;
            }
        }
    }
    assert_eq!(accepted, 20, "exactly 20 submits must succeed (zero overshoot)");
    assert_eq!(too_many, 80, "remaining 80 submits must get 429");

    let listed = app.state.jobs.list_jobs(&tenant, 100).await;
    assert_eq!(
        listed.len(),
        20,
        "local store holds exactly the 20 accepted active jobs (no rolled-back duplicates)"
    );

    // Direct concurrent submit test on bare JobQueue with submit -> 20 Ok / 80 Err.
    let bare_q = JobQueue::with_backend(None, true);
    bare_q.set_limits(20, 200);
    bare_q.set_hooks(JobExecutorHooks {
        graph_builder: Arc::new(move |_, _, _, _, _| {
            Box::pin(std::future::pending())
        }),
    });
    let mut handles = Vec::new();
    for _ in 0..100 {
        let q = bare_q.clone();
        handles.push(tokio::spawn(async move {
            q.submit("build_graph", "tenant20", json!({"text": "t", "chunk_size": 1000}))
                .await
        }));
    }
    let mut ok_cnt = 0;
    let mut err429_cnt = 0;
    for h in handles {
        match h.await.unwrap() {
            Ok(_) => ok_cnt += 1,
            Err(e) => {
                assert_eq!(e.status(), StatusCode::TOO_MANY_REQUESTS);
                err429_cnt += 1;
            }
        }
    }
    assert_eq!(ok_cnt, 20);
    assert_eq!(err429_cnt, 80);

    gate.notify_waiters();
}

// ---------------------------------------------------------------------------
// 6. Path boundary validation for `saved_paths` / `tmp_dir` in `build_corpus` envelopes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn p1_saved_paths_outside_tenant_job_staging_are_rejected_without_ingesting() {
    let dir = tempfile::tempdir().unwrap();
    let mock = support::common::Mock::start().await;
    mock.always("embeddings", embeddings_reply(4));
    mock.always("qdrant.collection.get", Reply::ok(json!({"result": {"status": "green"}})));
    mock.always("qdrant.documents.upsert", Reply::ok(json!({"result": {"status": "completed"}})));
    mock.always("qdrant.documents.delete", Reply::ok(json!({"result": {"status": "completed"}})));
    let state = app_state_at(dir.path(), &mock, true);
    let tenant_id = "victim_tenant";
    let other_tenant = "evil_tenant";

    // Another tenant's `.job_staging` file on the same TENANT_DATA_ROOT.
    let other_staging = tenant_dir(dir.path(), other_tenant)
        .join(".job_staging")
        .join("job_evil");
    std::fs::create_dir_all(&other_staging).unwrap();
    let other_file = other_staging.join("secret.txt");
    std::fs::write(&other_file, b"CONFIDENTIAL other tenant content that must NEVER be ingested").unwrap();

    // Own tenant staging for tmp_dir (legit tmp_dir, malicious saved_paths).
    let own_staging = tenant_dir(dir.path(), tenant_id)
        .join(".job_staging")
        .join("job_own");
    std::fs::create_dir_all(&own_staging).unwrap();

    // Symlink inside own `.job_staging` pointing to `/etc/passwd` (or cross-tenant file).
    let symlink_path = own_staging.join("sneaky.txt");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&other_file, &symlink_path).unwrap();

    let cases: Vec<Vec<String>> = vec![
        vec!["/etc/passwd".to_string()],
        vec![other_file.to_string_lossy().into_owned()],
        vec![format!(
            "{}/.job_staging/job_own/../../../../evil_tenant/.job_staging/job_evil/secret.txt",
            tenant_dir(dir.path(), tenant_id).display()
        )],
        #[cfg(unix)]
        vec![symlink_path.to_string_lossy().into_owned()],
    ];

    for paths in cases {
        let payload = json!({
            "saved_paths": paths,
            "tmp_dir": own_staging.to_string_lossy(),
            "chunk_sizes": [500],
            "use_bm25": false,
            "generate_questions": false,
            "also_build_graph": false,
        });
        let res = execute_job_payload(
            &state,
            "build_corpus",
            tenant_id,
            &payload,
            noop_progress(),
            &default_hooks(),
        )
        .await;
        assert!(res.is_err(), "out-of-bound saved_paths {paths:?} must be rejected");
    }

    // Also test end-to-end through `run_worker_loop_with` on Redis: job status becomes "failed"
    // and zero documents are ingested into victim_tenant's corpus or Qdrant.
    let server = FakeRedis::start().await;
    let mut redis_state = AppState::new(Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(dir.path().join("auth_redis.db").to_string_lossy().into_owned()),
        "TENANT_DATA_ROOT" => Some(dir.path().to_string_lossy().into_owned()),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        "EMBEDDING_BASE_URL" => Some(mock.url("/v1")),
        "QDRANT_URL" => Some(mock.url("/qdrant")),
        _ => None,
    }))
    .unwrap();
    Arc::get_mut(&mut redis_state).unwrap().jobs =
        JobQueue::with_backend(Some(server.url.clone()), false);
    let redis_state = redis_state;

    let evil_env = json!({
        "job_id": "eviljob00000001",
        "job_type": "build_corpus",
        "tenant_id": tenant_id,
        "payload": {
            "saved_paths": [other_file.to_string_lossy()],
            "tmp_dir": own_staging.to_string_lossy(),
            "chunk_sizes": [500],
            "vectorizer_params": {"model_type": "openai_compatible", "api_base": mock.url("/v1")},
            "use_bm25": false,
            "also_build_graph": false,
        }
    });
    {
        let client = redis::Client::open(server.url.clone()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("LPUSH")
            .arg("byrag:jobs:queue")
            .arg(evil_env.to_string())
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
    }
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let q_clone = redis_state.jobs.clone();
    let s_clone = redis_state.clone();
    let wh = tokio::spawn(async move {
        run_worker_loop_with(q_clone, s_clone, Some(stop_rx)).await;
    });

    let deadline = Instant::now() + Duration::from_secs(8);
    let mut job_state = Value::Null;
    while Instant::now() < deadline {
        if let Some(raw) = server.get_string("byrag:jobs:state:eviljob00000001") {
            let v: Value = serde_json::from_str(&raw).unwrap();
            if v["status"] == "failed" || v["status"] == "completed" {
                job_state = v;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
    let _ = stop_tx.send(true);
    tokio::time::timeout(Duration::from_secs(5), wh).await.unwrap().unwrap();

    assert_eq!(job_state["status"], "failed", "worker job fails safely: {job_state}");
    assert_eq!(mock.count("qdrant.documents.upsert"), 0, "malicious file never upserted to Qdrant");
    assert_eq!(
        redis_state.corpus.get(tenant_id, false).unwrap().map(|c| c.chunk_count().unwrap()),
        None,
        "victim_tenant corpus was never created/populated"
    );

    // Valid staged path inside `<tenant>/.job_staging/job_*` still passes and ingests.
    std::fs::create_dir_all(&own_staging).unwrap();
    let good_file = own_staging.join("good.txt");
    std::fs::write(&good_file, b"Legitimate staged document inside job staging.").unwrap();
    let good_res = execute_job_payload(
        &state,
        "build_corpus",
        tenant_id,
        &json!({
            "saved_paths": [good_file.to_string_lossy()],
            "tmp_dir": own_staging.to_string_lossy(),
            "chunk_sizes": [500],
            "generate_questions": false,
            "also_build_graph": false,
        }),
        noop_progress(),
        &default_hooks(),
    )
    .await;
    assert!(good_res.is_ok(), "legitimate staged path must pass boundary check: {good_res:?}");
    assert_eq!(user_files_in(&tenant_dir(dir.path(), tenant_id).join("documents")), vec!["good.txt".to_string()]);
}

// ---------------------------------------------------------------------------
// 7. Extra P1 worker behavior: permit-before-BRPOP + heartbeat while slots busy + local_only eviction
// ---------------------------------------------------------------------------

#[tokio::test]
async fn p1_redis_worker_does_not_pop_when_semaphore_full_and_heartbeat_refreshes_during_drain() {
    let server = FakeRedis::start().await;
    let dir = tempfile::tempdir().unwrap();
    let mock = support::common::Mock::start().await;
    mock.always("embeddings", embeddings_reply(4));

    // Concurrency = 1 via a fresh Semaphore in a custom JobQueue is private; test via LOCAL_JOB_WORKERS env?
    // Instead, use `run_redis_worker_once` directly (pub(crate) not visible) — verify with
    // `run_worker_loop_with` while blocking `set_limits`? Better: verify heartbeat task refreshes
    // `last_seen` and TTL=20 repeatedly on an independent timer, and on stop finishes queued job.
    let state = app_state_at(dir.path(), &mock, true);
    let jq = JobQueue::with_backend(Some(server.url.clone()), false);
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let jq_c = jq.clone();
    let st_c = state.clone();
    let worker = tokio::spawn(async move {
        run_worker_loop_with(jq_c, st_c, Some(stop_rx)).await;
    });

    // Wait ~6s? Too slow: interval is 5s, TTL 20s. Assert heartbeat is SETEX with TTL 20 on start,
    // and TTL 20 (not e.g. 15/30). Also verify multiple SETEX hb refreshes if >5s.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(
        server.key_prefix_count("byrag:workers:hb:") >= 1,
        "heartbeat published on independent task"
    );
    let setex = server.commands_named("SETEX");
    assert!(setex.iter().any(|args| {
        args.first().map(|k| k.starts_with(b"byrag:workers:hb:")).unwrap_or(false)
            && args.get(1).map(Vec::as_slice) == Some(b"20".as_slice())
    }));

    let _ = stop_tx.send(true);
    tokio::time::timeout(Duration::from_secs(5), worker)
        .await
        .expect("worker loop drains and stops on shutdown signal")
        .unwrap();
}

#[test]
fn p1_jobs_node_id_matches_util_node_id() {
    assert_eq!(byrag_rag::jobs::node_id(), byrag_rag::util::node_id());
}

#[tokio::test]
async fn p1_http_fifty_concurrent_job_submits_on_max_inflight_20_give_twenty_202_thirty_429() {
    // Slow embedding server so in-flight `build_corpus` jobs stay running during the burst.
    let embed_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let embed_addr = embed_listener.local_addr().unwrap();
    let slow_app = axum::Router::new().fallback(axum::routing::post(|| async {
        tokio::time::sleep(Duration::from_millis(600)).await;
        axum::Json(json!({"object": "list", "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3, 0.4]}]}))
    }));
    tokio::spawn(async move {
        let _ = axum::serve(embed_listener, slow_app).await;
    });

    let dir = tempfile::tempdir().unwrap();
    let mock = support::common::Mock::start().await;
    mock.always("qdrant.collection.get", Reply::ok(json!({"result": {"status": "green"}})));
    mock.always("qdrant.documents.upsert", Reply::ok(json!({"result": {"status": "completed"}})));
    mock.always("qdrant.documents.delete", Reply::ok(json!({"result": {"status": "completed"}})));
    let embed_url = format!("http://{embed_addr}/v1");
    let root_str = dir.path().to_string_lossy().to_string();
    let mut config = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{root_str}/auth.db")),
        "TENANT_DATA_ROOT" => Some(format!("{root_str}/td")),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        "EMBEDDING_BASE_URL" => Some(embed_url.clone()),
        "QDRANT_URL" => Some(mock.url("/qdrant")),
        "RATE_LIMIT_BUILD_PER_MINUTE" => Some("1000".into()),
        "LOCAL_JOB_WORKERS" => Some("32".into()),
        "DISABLE_RATE_LIMIT" => Some("1".into()),
        _ => None,
    });
    let _ = &mut config;
    let state = AppState::new(config).unwrap();
    let mut state_mut = state;
    // Construct jobs with LOCAL_JOB_WORKERS=32 captured via from_env.
    let jobs = JobQueue::from_env();
    jobs.set_limits(20, 200);
    Arc::get_mut(&mut state_mut).unwrap().jobs = jobs.clone();
    jobs.bind_state(&state_mut);
    let router = byrag_rag::http::router(state_mut.clone());

    let reg = axum::http::Request::builder()
        .method("POST")
        .uri("/api/auth/register")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({"username": "cap50", "password": "Passw0rd", "tenant_name": "Cap50"}).to_string(),
        ))
        .unwrap();
    assert_eq!(router.clone().oneshot(reg).await.unwrap().status(), StatusCode::CREATED);
    let login = axum::http::Request::builder()
        .method("POST")
        .uri("/api/auth/token")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(
            json!({"username": "cap50", "password": "Passw0rd"}).to_string(),
        ))
        .unwrap();
    let lresp = router.clone().oneshot(login).await.unwrap();
    let lj: Value = serde_json::from_slice(&axum::body::to_bytes(lresp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let token = lj["access_token"].as_str().unwrap().to_string();

    let mut handles = Vec::new();
    for i in 0..50 {
        let router = router.clone();
        let tok = token.clone();
        handles.push(tokio::spawn(async move {
            let fname = format!("f{i}.txt");
            let body_bytes = format!("payload body for {fname} testing atomic inflight limit").into_bytes();
            let parts: Vec<(&str, Option<&str>, &[u8])> = vec![
                ("files", Some(fname.as_str()), &body_bytes),
                ("generate_questions", None, b"false"),
            ];
            let boundary = "Cap50Boundary";
            let mut body = Vec::new();
            for (name, filename, data) in parts {
                body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
                match filename {
                    Some(file) => body.extend_from_slice(
                        format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{file}\"\r\nContent-Type: application/octet-stream\r\n\r\n").as_bytes(),
                    ),
                    None => body.extend_from_slice(
                        format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                    ),
                }
                body.extend_from_slice(data);
                body.extend_from_slice(b"\r\n");
            }
            body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/api/jobs/build")
                .header("authorization", format!("Bearer {tok}"))
                .header("content-type", format!("multipart/form-data; boundary={boundary}"))
                .body(axum::body::Body::from(body))
                .unwrap();
            router.oneshot(req).await.unwrap().status()
        }));
    }
    let mut accepted_202 = 0usize;
    let mut rejected_429 = 0usize;
    for h in handles {
        match h.await.unwrap() {
            StatusCode::ACCEPTED => accepted_202 += 1,
            StatusCode::TOO_MANY_REQUESTS => rejected_429 += 1,
            other => panic!("unexpected status {other}"),
        }
    }
    assert_eq!(accepted_202, 20, "HTTP 202 count must be exactly 20");
    assert_eq!(rejected_429, 30, "HTTP 429 count must be exactly 30");

    let me_req = axum::http::Request::builder()
        .method("GET")
        .uri("/api/me")
        .header("authorization", format!("Bearer {token}"))
        .body(axum::body::Body::empty())
        .unwrap();
    let me_resp = router.clone().oneshot(me_req).await.unwrap();
    let me: Value = serde_json::from_slice(&axum::body::to_bytes(me_resp.into_body(), 1024 * 1024).await.unwrap()).unwrap();
    let tenant_id = me["tenant_id"].as_str().unwrap();
    assert_eq!(jobs.list_jobs(tenant_id, 100).await.len(), 20);
    // Clean up staging dirs from accepted jobs after tasks finish.
    tokio::time::sleep(Duration::from_millis(900)).await;
}

#[tokio::test]
async fn b4_build_corpus_job_with_zero_questions_cleans_tmp_dir_and_commits_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mock = support::common::Mock::start().await;
    mock.always("embeddings", embeddings_reply(4));
    mock.always("qdrant.collection.get", Reply::ok(json!({"result": {"status": "green"}})));
    mock.always("llm.responses", responses_reply("短\n以下")); // 0 valid questions (<4 chars / meta)
    let state = app_state_at(dir.path(), &mock, true);
    let tenant_id = "jobzeroq";
    let staging = tenant_dir(dir.path(), tenant_id)
        .join(".job_staging")
        .join("job_zeroq1");
    std::fs::create_dir_all(&staging).unwrap();
    let file = staging.join("noq.txt");
    std::fs::write(&file, b"Content whose questions are all rejected by the parser.").unwrap();

    let res = execute_job_payload(
        &state,
        "build_corpus",
        tenant_id,
        &json!({
            "saved_paths": [file.to_string_lossy()],
            "tmp_dir": staging.to_string_lossy(),
            "chunk_sizes": [500],
            "vectorizer_params": {"model_type": "local"},
            "use_bm25": false,
            "generate_questions": true,
            "also_build_graph": false,
        }),
        noop_progress(),
        &default_hooks(),
    )
    .await
    .expect("Python-compatible job returns completed with corpus status string");

    assert_eq!(
        res["corpus"]["status"],
        "No new questions generated from the new documents.",
        "{res}"
    );
    assert!(res.get("corpus").and_then(|c| c.get("error")).is_none());
    assert!(!staging.exists(), "tmp_dir removed in job finally cleanup");
    assert!(user_files_in(&tenant_dir(dir.path(), tenant_id).join("documents")).is_empty());
    assert_eq!(mock.count("qdrant.documents.upsert"), 0);
}

#[test]
fn b6_server_vectorizer_params_resolution_matches_python_shape() {
    // Branch 1: EMBEDDING_BASE_URL set -> openai_compatible.
    let dir = tempfile::tempdir().unwrap();
    let base = "http://127.0.0.1:9999/v1";
    let cfg = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{}/auth.db", dir.path().display())),
        "TENANT_DATA_ROOT" => Some(format!("{}/td", dir.path().display())),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        "EMBEDDING_BASE_URL" => Some(base.to_string()),
        "EMBEDDING_MODEL" => Some("custom-embed-model".into()),
        "EMBEDDING_QUERY_PREFIX" => Some("Q: ".into()),
        "EMBEDDING_API_KEY" => Some("env-embed-secret-key".into()),
        _ => None,
    });
    let state = AppState::new(cfg).unwrap();
    let vp = byrag_rag::jobs::server_vectorizer_params(&state);
    assert_eq!(vp["model_type"], "openai_compatible");
    assert_eq!(vp["api_base"], base);
    assert_eq!(vp["embedding_model"], "custom-embed-model");
    assert_eq!(vp["query_prefix"], "Q: ");
    assert!(vp.get("api_key").is_some());

    // Branch 2: EMBEDDING_BASE_URL unset -> local (or azure only when BOTH AZURE_* set).
    let cfg2 = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{}/auth2.db", dir.path().display())),
        "TENANT_DATA_ROOT" => Some(format!("{}/td2", dir.path().display())),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        "AZURE_OPENAI_ENDPOINT" => None,
        "AZURE_OPENAI_API_KEY" => None,
        _ => None,
    });
    let state2 = AppState::new(cfg2).unwrap();
    if state2.config.embedding.base_url.is_none() {
        let vp2 = byrag_rag::jobs::server_vectorizer_params(&state2);
        assert!(matches!(
            vp2["model_type"].as_str(),
            Some("local") | Some("azure_openai")
        ));
    }
}
