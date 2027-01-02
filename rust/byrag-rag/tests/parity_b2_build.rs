//! B2 integration tests: `/api/build`, `/api/build/upload`, `/api/build-url` and ingestion semantics.
//! Uses `state.auth.register` + `issue_token` directly so tests never depend on B1 auth HTTP stubs.

#[path = "parity_b2_support.rs"]
mod parity_b2_support;
use parity_b2_support::common;

use std::sync::Arc;

use axum::http::StatusCode;
use byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome;
use byrag_rag::ingest_pipeline::{ingest_files, IngestFile};
use byrag_rag::url_fetch::{build_url_with_hooks, validate_public_url, FetchFn, GraphBuildFn};
use common::{embeddings_reply, responses_reply, Options, Reply};
use parity_b2_support::B2App;
use serde_json::json;

const Q3_REPLY: &str = "1. 第一个问题是什么？\n2、第二个问题是什么？\n第三个问题是什么？";

#[tokio::test]
async fn json_build_replaces_documents_and_matches_rust_contract() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, token, _) = app.register("alice").await;

    let (status, res) = app
        .post_json(
            "/api/build",
            Some(&token),
            json!({"documents": [{"name": "notes.md", "text": "a".repeat(300)}], "chunk_sizes": "100"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{res}");
    assert_eq!(res["status"], "success");
    assert_eq!(res["detail"]["total_documents"], 4);
    assert_eq!(res["detail"]["question_points_upserted"], 0);
    assert_eq!(app.mock.count("llm.responses"), 0);

    let (_, stats) = app.get_json("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["bm25_available"], true, "JSON default use_bm25=true");

    // Re-posting identical content hash -> skipped with "No new documents to process.".
    let before_emb = app.mock.count("embeddings");
    let (status, dup) = app
        .post_json(
            "/api/build",
            Some(&token),
            json!({"documents": [{"name": "notes.md", "text": "a".repeat(300)}], "chunk_sizes": "100"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(dup["status"], "No new documents to process.", "{dup}");
    assert_eq!(app.mock.count("embeddings"), before_emb);

    let (_, v) = app.get_json("/api/corpus/versions", Some(&token)).await;
    // Changed text with same doc_id -> replace-by-name (stale chunks removed).
    let (status, second) = app
        .post_json(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"notes.md":v["versions"][0]["revision"]},"documents": [{"name": "notes.md", "text": "b".repeat(150)}], "chunk_sizes": "100"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(second["detail"]["total_documents"], 2);
    assert_eq!(second["detail"]["chunks_removed"], 2);
    let (_, stats2) = app.get_json("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats2["total_chunks"], 2);
    let files_dir = app.state.tenant_data.documents_dir(&tenant).unwrap();
    assert!(files_dir.join("notes.md").exists());
}

#[tokio::test]
async fn json_build_validates_inputs_exactly() {
    let app = B2App::start(Options::default(), None).await;
    let (_, token, _) = app.register("alice").await;
    for (body, expected) in [
        (json!({"documents": []}), "At least one document"),
        (
            json!({"documents": [{"name": "a.md", "text": "  "}]}),
            "has no text",
        ),
        (
            json!({"documents": [{"name": "", "text": "x"}]}),
            "must not be empty",
        ),
        (
            json!({"documents": [{"name": "a.md", "text": "x"}, {"name": "a.md", "text": "y"}]}),
            "Duplicate document name",
        ),
        (
            json!({"documents": [{"name": "a.md", "text": "x"}], "chunk_sizes": "0"}),
            "out of range",
        ),
        (
            json!({"documents": [{"name": "a.md", "text": "x"}], "chunk_sizes": "abc"}),
            "positive integer",
        ),
        (
            json!({"documents": [{"name": "a.md", "text": "x"}], "chunk_sizes": ""}),
            "No valid chunk_sizes",
        ),
    ] {
        let (status, res) = app
            .post_json("/api/build", Some(&token), body.clone())
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body} -> {res}");
        if !expected.is_empty() {
            assert!(
                res["detail"].as_str().unwrap().contains(expected),
                "{body} -> {res}"
            );
        }
    }
    assert_eq!(
        app.mock.total_requests(),
        0,
        "validation rejects before upstream calls"
    );

    // Python Pydantic `extra='ignore'` parity: unknown extra fields (including body `tenant_id`
    // and `vectorizer_params`) are IGNORED and never override the caller's JWT tenant.
    let (caller_tenant, token, _) = app.register("extra_field_tenant").await;
    let (status, extra_ok) = app
        .post_json(
            "/api/build",
            Some(&token),
            json!({
                "documents": [{"name": "extra_ignored.md", "text": "python parity extra field ignored"}],
                "vectorizer_params": {},
                "tenant_id": "attacker_controlled_tenant",
                "unexpected_field": true,
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{extra_ok}");
    let (_, stats) = app.get_json("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["tenant_id"], caller_tenant);
    assert_eq!(stats["total_chunks"], 1);
    assert_eq!(
        app.state
            .corpus
            .get("attacker_controlled_tenant", false)
            .ok()
            .flatten()
            .map(|c| c.chunk_count().unwrap_or(0))
            .unwrap_or(0),
        0,
        "body tenant_id must never receive chunks"
    );
}

#[tokio::test]
async fn multipart_build_generates_questions_by_default_and_uses_python_status() {
    let app = B2App::start(Options::default(), None).await;
    let (_, token, _) = app.register("alice").await;
    app.mock.always("llm.responses", responses_reply(Q3_REPLY));

    // 60 chars + chunk_size 30 -> multiple chunks per doc; use larger text for predictable chunk count.
    let text = "The system uses hybrid retrieval for questions and answers.";
    let (status, res) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("files", Some("first.txt"), text.as_bytes()),
                ("chunk_sizes", None, b"1000"),
                ("use_bm25", None, b"true"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{res}");
    assert!(
        res["status"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("successfully"),
        "{res}"
    );
    assert_eq!(res["detail"]["new_files_processed_count"], 1);
    assert_eq!(res["detail"]["total_questions"], 3, "{res}");
    assert_eq!(res["detail"]["question_points_upserted"], 3);
    assert_eq!(res["detail"]["bm25_enabled"], true);

    let q_payloads = app.upsert_payloads("questions");
    assert_eq!(q_payloads.len(), 3);
    assert!(q_payloads.iter().all(|p| p["tenant_id"].as_str().is_some()));
    // Qdrant upsert uses PUT /points?wait=true with {"points": [...]}.
    let q_upsert = app.mock.last("qdrant.questions.upsert").unwrap();
    assert_eq!(q_upsert.method, "PUT");
    assert_eq!(q_upsert.query.as_deref(), Some("wait=true"));
}

#[tokio::test]
async fn multipart_upload_route_defaults_and_reconcile() {
    let app = B2App::start(Options::default(), None).await;
    let (_, token, _) = app.register("alice").await;

    // `/api/build/upload` omitted chunk_sizes defaults to 500; use_bm25 defaults false.
    let long = "word ".repeat(400); // ~2000 chars
    let (status, res) = app
        .post_multipart(
            "/api/build/upload",
            Some(&token),
            &[
                ("files", Some("long.txt"), long.as_bytes()),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{res}");
    assert_eq!(
        res["status"], "success",
        "upload route keeps Rust status='success'"
    );
    let payloads = app.upsert_payloads("documents");
    assert!(
        payloads
            .iter()
            .all(|p| p["doc_id"].as_str().unwrap().contains("_size_500_")),
        "default chunk_size=500"
    );
    assert_eq!(res["detail"]["bm25_enabled"], false);
    let (_, stats) = app.get_json("/api/corpus/stats", Some(&token)).await;
    assert_eq!(
        stats["bm25_available"], false,
        "use_bm25=false disables bm25_available"
    );

    // Non-multipart to /api/build/upload -> 415.
    let (status, _) = app
        .post_json("/api/build/upload", Some(&token), json!({"documents": []}))
        .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Missing file part -> 422.
    let (status, _) = app
        .post_multipart(
            "/api/build/upload",
            Some(&token),
            &[("chunk_sizes", None, b"100")],
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Duplicate basenames (even with different directories) -> 422 "Duplicate filename".
    let (status, dup) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("files", Some("/tmp/a/a.txt"), b"one"),
                ("files", Some("b/a.txt"), b"two"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        dup["detail"]
            .as_str()
            .unwrap()
            .contains("Duplicate filename"),
        "{dup}"
    );

    // `.exe` -> 422 "Unsupported file type".
    let (status, exe) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[("files", Some("evil.exe"), b"MZ")],
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(exe["detail"]
        .as_str()
        .unwrap()
        .contains("Unsupported file type: evil.exe"));

    // `.bin` invalid UTF-8 -> 422 containing "UTF-8".
    let (status, bin) = app
        .post_multipart(
            "/api/build/upload",
            Some(&token),
            &[("files", Some("binary.bin"), &[0xff, 0xfe, 0x00, 0x80])],
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(bin["detail"].as_str().unwrap().contains("UTF-8"));

    // GBK `.TXT` + `.csv` + `.md` all ingest together.
    let (gbk_bytes, _, _) = encoding_rs::GBK.encode("中文GBK编码测试。第二句内容在这里！");
    let (status, mixed) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("files", Some("NOTES.TXT"), &gbk_bytes),
                (
                    "files",
                    Some("table.CSV"),
                    "title,content\nIntro,Hello from flexible CSV\n".as_bytes(),
                ),
                ("files", Some("guide.md"), b"# Heading\nMarkdown content."),
                ("chunk_sizes", None, b"100"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{mixed}");
    assert_eq!(mixed["detail"]["new_files_processed_count"], 3);
    let sources: Vec<String> = app
        .upsert_payloads("documents")
        .iter()
        .map(|p| p["source"].as_str().unwrap().to_string())
        .collect();
    assert!(sources.contains(&"NOTES.TXT".to_string()));
    assert!(sources.contains(&"table.CSV".to_string()));
    assert!(sources.contains(&"guide.md".to_string()));
}

#[tokio::test]
async fn incremental_hash_dedup_skips_identical_and_embeds_only_new() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, token, _) = app.register("inc").await;
    app.mock.always("embeddings", embeddings_reply(4));
    app.mock.always(
        "llm.responses",
        responses_reply("Only one distinct question?"),
    );

    let bytes1 = b"First document content for incremental test.";
    let (status, r1) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("files", Some("doc1.txt"), bytes1.as_slice()),
                ("chunk_sizes", None, b"1000"),
                ("use_bm25", None, b"true"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{r1}");
    assert_eq!(r1["detail"]["incremental"], false);
    assert_eq!(r1["detail"]["new_files_processed_count"], 1);

    // Exact same bytes again -> "No new documents to process." and zero new embedding calls!
    let emb_before = app.mock.count("embeddings");
    let (status, dup) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("files", Some("doc1.txt"), bytes1.as_slice()),
                ("chunk_sizes", None, b"1000"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        dup["status"].as_str().unwrap().contains("No new documents"),
        "{dup}"
    );
    assert_eq!(dup["detail"]["new_files_processed_count"], 0);
    assert_eq!(
        app.mock.count("embeddings"),
        emb_before,
        "no embedding calls on duplicate upload"
    );

    // Tenant documents dir still contains original doc1.txt untouched.
    let docs_dir = app.state.tenant_data.documents_dir(&tenant).unwrap();
    assert_eq!(std::fs::read(docs_dir.join("doc1.txt")).unwrap(), bytes1);

    // New doc2.txt -> incremental=true, total_documents=2, only 1 new chunk embedded.
    let (status, r2) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                (
                    "files",
                    Some("doc2.txt"),
                    b"Second document content is unique.".as_slice(),
                ),
                ("chunk_sizes", None, b"1000"),
                ("use_bm25", None, b"true"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{r2}");
    assert_eq!(r2["detail"]["incremental"], true);
    assert_eq!(r2["detail"]["total_documents"], 2);
    assert_eq!(r2["detail"]["faiss_documents_count"], 2);
    let last_emb = app.mock.last("embeddings").unwrap();
    assert_eq!(
        last_emb.body["input"].as_array().unwrap().len(),
        1,
        "only new chunk embedded"
    );

    let (_, v) = app
        .get_json("/api/corpus/versions?source=doc1.txt", Some(&token))
        .await;
    let expected = json!({"doc1.txt":v["versions"][0]["revision"]}).to_string();
    // Same source, new bytes. History is outside the live corpus.
    let (status, r3) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("expected_revisions", None, expected.as_bytes()),
                (
                    "files",
                    Some("doc1.txt"),
                    b"Changed content under the same filename.".as_slice(),
                ),
                ("chunk_sizes", None, b"1000"),
                ("use_bm25", None, b"false"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{r3}");
    assert_eq!(
        r3["detail"]["total_documents"], 2,
        "only the latest doc1 chunks are live"
    );
    assert_eq!(r3["detail"]["bm25_enabled"], false);
    let (_, stats) = app.get_json("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["bm25_available"], false);

    // processed_hashes.txt and processed_files.txt persisted.
    assert!(docs_dir.join("processed_hashes.txt").exists());
    assert!(docs_dir.join("processed_files.txt").exists());
}

#[tokio::test]
async fn build_rate_limit_and_embedding_failure_behave_like_tests_expect() {
    let opts = Options {
        build_rate_limit: "2",
        ..Options::default()
    };
    let app = B2App::start(opts, None).await;
    let (_, token, _) = app.register("rate_user").await;
    let body = json!({"documents": [{"name": "a.md", "text": "x"}]});
    assert_eq!(
        app.post_json("/api/build", Some(&token), body.clone())
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        app.post_json("/api/build", Some(&token), body.clone())
            .await
            .0,
        StatusCode::OK
    );
    assert_eq!(
        app.post_json("/api/build", Some(&token), body.clone())
            .await
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );

    // Embedding failure -> 502 "The embedding service failed" and nothing upserted to Qdrant docs.
    let app2 = B2App::start(Options::default(), None).await;
    let (_, token2, _) = app2.register("embfail").await;
    app2.mock
        .always("embeddings", Reply::json(500, json!({"error": "down"})));
    let (status, res) = app2
        .post_json(
            "/api/build",
            Some(&token2),
            json!({"documents": [{"name": "a.md", "text": "hello"}]}),
        )
        .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(res["detail"]
        .as_str()
        .unwrap()
        .starts_with("The embedding service failed"));
    assert_eq!(app2.mock.count("qdrant.documents.upsert"), 0);
}

#[tokio::test]
async fn build_unconfigured_embedding_service_returns_503() {
    let opts = Options {
        embedding: false,
        ..Options::default()
    };
    let app = B2App::start(opts, None).await;
    let (_, token, _) = app.register("user_one").await;
    let (status, res) = app
        .post_json(
            "/api/build",
            Some(&token),
            json!({"documents": [{"name": "a.md", "text": "x"}]}),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(res["detail"]
        .as_str()
        .unwrap()
        .contains("EMBEDDING_BASE_URL"));
}

#[tokio::test]
async fn multipart_llm_unconfigured_still_indexes_chunks() {
    // PR #2 Finding 11: LLM unconfigured makes question_generator return `[]`, and
    // `build_or_update_database` returns `"No new questions generated..."` with ZERO commits.
    let mock = common::Mock::start().await;
    let dir = tempfile::tempdir().unwrap();
    let config = byrag_rag::Config::from_lookup(|key| match key {
        "AUTH_DB_PATH" => Some(dir.path().join("auth.db").to_string_lossy().into_owned()),
        "TENANT_DATA_ROOT" => Some(dir.path().join("td").to_string_lossy().into_owned()),
        "BYRAG_AUTH_SECRET_KEY" => Some("mock-secret".into()),
        "EMBEDDING_BASE_URL" => Some(mock.url("/v1")),
        "QDRANT_URL" => Some(mock.url("/qdrant")),
        _ => None,
    });
    let state = byrag_rag::AppState::new(config).unwrap();
    assert!(!state.llm.is_configured());
    mock.always("embeddings", embeddings_reply(4));
    mock.always(
        "qdrant.collection.get",
        Reply::ok(json!({"result": {"status": "green"}})),
    );
    mock.always(
        "qdrant.documents.upsert",
        Reply::ok(json!({"result": {"status": "completed"}})),
    );
    let res = ingest_files(
        &state,
        "tenant_a",
        vec![IngestFile {
            name: "a.txt".into(),
            bytes: b"Hello world without LLM configured.".to_vec(),
        }],
        vec![1000],
        true,
        true, // generate_questions=true with LLM unconfigured -> [] -> PR #2 status, zero commits
    )
    .await
    .expect("unconfigured LLM mirrors Python returning no new questions (HTTP 200)");
    assert_eq!(
        res["status"],
        "No new questions generated from the new documents."
    );
    assert_eq!(res["total_questions"], 0);
    assert_eq!(res["total_documents"], 0);
    assert_eq!(
        mock.count("qdrant.documents.upsert"),
        0,
        "no Qdrant doc points committed"
    );
    let user_files: Vec<_> = std::fs::read_dir(dir.path().join("td/tenant_a/documents"))
        .map(|it| {
            it.filter_map(|e| e.ok())
                .map(|e| e.file_name())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    assert!(
        user_files.is_empty(),
        "no user files committed: {user_files:?}"
    );
}

#[tokio::test]
async fn ssrf_blocks_non_public_urls_in_handler_with_400() {
    let app = B2App::start(Options::default(), None).await;
    let (_, token, _) = app.register("ssrf").await;
    for url in [
        "http://127.0.0.1:8000/secret",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "ftp://example.com/file.txt",
        "http://[::1]/",
    ] {
        let (status, res) = app
            .post_json("/api/build-url", Some(&token), json!({"url": url}))
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{url} -> {res}");
    }
    assert!(validate_public_url("http://93.184.216.34/page").is_ok());
}

#[tokio::test]
async fn build_url_endpoint_validation_bounds() {
    let app = B2App::start(Options::default(), None).await;
    let (_, token, _) = app.register("url_val").await;
    let (status, _) = app
        .post_json("/api/build-url", Some(&token), json!({"url": "short"}))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = app
        .post_json(
            "/api/build-url",
            Some(&token),
            json!({"url": "https://example.com", "chunk_sizes": "abc"}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn build_url_with_hooks_full_orchestration_and_graph_fail_open() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, token, _) = app.register("urlmock2").await;
    app.mock.always("llm.responses", responses_reply(Q3_REPLY));

    let fetcher: FetchFn = Arc::new(|url: String| {
        Box::pin(async move {
            assert_eq!(url, "https://example.com/docs/page");
            Ok((
                "Architecture Overview".to_string(),
                "Body text about system architecture and modules.".to_string(),
            ))
        })
    });
    let expected_tenant = tenant.clone();
    let graph_builder: GraphBuildFn = Arc::new(move |_state, tid, text, source, chunk_size| {
        let expected = expected_tenant.clone();
        Box::pin(async move {
            assert_eq!(tid, expected);
            assert_eq!(source, format!("{expected}:Architecture_Overview.txt"));
            assert_eq!(chunk_size, 4000);
            assert!(text.contains("Body text about system"));
            Ok(OntologyGraphBuildOutcome {
                status: "success".into(),
                total_entities: 4,
                total_relations: 3,
                unique_entities: 2,
                unique_relations: 1,
                chunks_processed: 1,
                duration_seconds: 0.05,
                ontology_name: "general".into(),
                ontology_version: "2.0".into(),
                ontology_warnings: vec![],
                errors: vec![],
            })
        })
    });
    let res = build_url_with_hooks(
        &app.state,
        &tenant,
        "https://example.com/docs/page",
        "1000",
        true,
        true,
        fetcher.clone(),
        graph_builder,
    )
    .await
    .expect("url build ok");
    assert_eq!(res["detail"]["title"], "Architecture Overview");
    assert_eq!(res["detail"]["url"], "https://example.com/docs/page");
    assert_eq!(res["detail"]["graph"]["unique_entities"], 2);
    assert_eq!(res["detail"]["graph"]["unique_relations"], 1);
    assert_eq!(res["detail"]["graph"]["ontology"], "general@2.0");

    let docs_dir = app.state.tenant_data.documents_dir(&tenant).unwrap();
    let saved = std::fs::read_to_string(docs_dir.join("Architecture_Overview.txt")).unwrap();
    assert!(
        saved.starts_with("# Architecture Overview\nSource: https://example.com/docs/page\n\n"),
        "{saved}"
    );

    // Graph error fails open (ingest still succeeds, graph_error key added, no URL leaks).
    let failing_graph: GraphBuildFn = Arc::new(|_, _, _, _, _| {
        Box::pin(async {
            Err(byrag_rag::ApiError::internal(
                "neo4j",
                "bolt://secret-host:7687 auth failed",
            ))
        })
    });
    let res2 = build_url_with_hooks(
        &app.state,
        &tenant,
        "https://example.com/docs/page2",
        "500",
        false,
        true,
        Arc::new(|_: String| {
            Box::pin(async { Ok(("T2".to_string(), "Some page two body text.".to_string())) })
        }),
        failing_graph,
    )
    .await
    .expect("url build still ok on graph failure");
    assert_eq!(res2["detail"]["title"], "T2");
    assert!(res2["detail"].get("graph").is_none());
    assert!(!res2.to_string().contains("secret-host"), "{res2}");

    // Via HTTP endpoint with invalid ftp scheme (length >= 8) -> 400 from validate_public_url ValueError mapping.
    let (status, res3) = app
        .post_json(
            "/api/build-url",
            Some(&token),
            json!({"url": "ftp://example.com/file.txt"}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{res3}");
}

#[tokio::test]
async fn history_is_explicit_tenant_local_and_survives_failed_replacement() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, token, _) = app.register("publisher").await;
    let (_, other, _) = app.register("outsider").await;
    let url = "/api/corpus/versions?source=policy.md";
    let snapshot = format!("{url}&version=1");
    let mut initial = json!({"documents":[{"name":"policy.md","text":"retiredalpha"}]});
    let (s, _) = app
        .post_json("/api/build", Some(&token), initial.clone())
        .await;
    assert_eq!(s, StatusCode::OK);
    let corpus = app.state.corpus.get(&tenant, false).unwrap().unwrap();
    let (_, v) = app.get_json(url, Some(&token)).await;
    let expected = json!({"policy.md":v["versions"][0]["revision"]});
    let id = corpus.chunk_ids_for_document("policy.md").unwrap()[0].clone();
    let (s, _) = app
        .post_multipart(
            "/api/build",
            Some(&token),
            &[
                ("expected_revisions", None, expected.to_string().as_bytes()),
                ("files", Some("policy.md"), b"livebeta"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(s, StatusCode::OK);
    let (_, h) = app.get_json(url, Some(&token)).await;
    assert_eq!(h["versions"][0]["version"], 2);
    assert_eq!(h["versions"][0]["active"], true);
    assert_eq!(h["versions"][1]["active"], false);
    assert!(corpus.lexical_search("retiredalpha", 5).unwrap().is_empty());
    assert!(corpus.chunks_by_ids(&[id]).unwrap().is_empty());
    assert_eq!(
        app.get_json(&snapshot, Some(&token)).await.1["chunks"][0]["text"],
        "retiredalpha"
    );
    assert_eq!(
        app.get_json(&snapshot, Some(&other)).await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(app.get_json(url, None).await.0, StatusCode::UNAUTHORIZED);
    // Republish old bytes as a new revision. The historical hash must not suppress it.
    assert_eq!(
        app.post_json("/api/build", Some(&token), initial.clone())
            .await
            .0,
        StatusCode::CONFLICT
    );
    initial["expected_revisions"] = expected;
    assert_eq!(
        app.post_json("/api/build", Some(&token), initial.clone())
            .await
            .0,
        StatusCode::CONFLICT
    );
    initial["expected_revisions"] = json!({"policy.md":h["versions"][0]["revision"]});
    let (_, res) = app.post_json("/api/build", Some(&token), initial).await;
    let (_, v) = app.get_json(url, Some(&token)).await;
    assert_eq!(res["detail"]["new_files_processed_count"], 1);
    app.mock
        .always("embeddings", Reply::json(500, json!({"error":"offline"})));
    let (s, _) = app
        .post_json(
            "/api/build",
            Some(&token),
            json!({"expected_revisions":{"policy.md":v["versions"][0]["revision"]},"documents":[{"name":"policy.md","text":"notpublished"}]}),
        )
        .await;
    assert!(s.is_server_error());
    let (_, h) = app.get_json(url, Some(&token)).await;
    assert_eq!(h["versions"].as_array().unwrap().len(), 3);
    assert_eq!(corpus.lexical_search("retiredalpha", 5).unwrap().len(), 1);
}
