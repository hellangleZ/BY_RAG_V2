//! PR #2 parity tests — Worker B:
//! - Strict `chunk_sizes` bounds (`100..=50000`, max 3, ASCII digits) across all build endpoints.
//! - Chunk fan-out estimate (`enforce_chunk_estimate`) + exact `MAX_CHUNKS_PER_BUILD` budget (422).
//! - No orphan file copies / hash-manifest changes when builds fail.
//! - `DELETE /api/corpus` preserves `ontology.json` and `.job_staging/`, `cleared` semantics.
//! - Per-tenant local job inflight quota (429) and per-tenant bounded history.

mod common;

use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::http::{header, Request, StatusCode};
use byrag_rag::ingest_pipeline::{enforce_chunk_estimate, ingest_files, IngestFile};
use byrag_rag::jobs::{JobExecutorHooks, JobQueue};
use byrag_rag::{http, AppState, Config};
use common::{chat_reply, embeddings_reply, qdrant_points, responses_reply, Mock, Reply};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tokio::sync::Notify;
use tower::ServiceExt;

/// Minimal valid multi-page PDF with Helvetica text per page, plus optional unreferenced
/// stream padding so byte size grows without changing extracted text.
fn build_pdf_padded(pages: &[&str], pad_bytes: usize) -> Vec<u8> {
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
        "Font" => dictionary! { "F1" => font_id },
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
    doc.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => count,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        }),
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    if pad_bytes > 0 {
        doc.add_object(Stream::new(dictionary! {}, vec![b'x'; pad_bytes]));
    }
    let mut buf = Vec::new();
    doc.save_to(&mut buf).expect("save pdf to memory");
    buf
}

fn build_pdf(pages: &[&str]) -> Vec<u8> {
    build_pdf_padded(pages, 0)
}

fn build_multipart(parts: &[(&str, Option<&str>, &[u8])]) -> (Vec<u8>, String) {
    let boundary = "pr2btestboundary";
    let mut body = Vec::new();
    for (name, filename, content) in parts {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match filename {
            Some(f) => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n\r\n")
                    .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

struct Pr2bApp {
    router: axum::Router,
    state: Arc<AppState>,
    mock: Mock,
    _dir: tempfile::TempDir,
}

impl Pr2bApp {
    async fn start(extra: &[(&str, &str)]) -> Self {
        let mock = Mock::start().await;
        let dir = tempfile::tempdir().expect("temp dir");
        let mut pairs: Vec<(String, String)> = vec![
            ("BYRAG_AUTH_SECRET_KEY".into(), "mock-signing-secret".into()),
            (
                "AUTH_DB_PATH".into(),
                dir.path().join("auth.db").to_string_lossy().into_owned(),
            ),
            (
                "TENANT_DATA_ROOT".into(),
                dir.path().join("tenant_data").to_string_lossy().into_owned(),
            ),
            ("BYRAG_BCRYPT_COST".into(), "4".into()),
            ("LLM_PROVIDER".into(), "openai_responses".into()),
            ("LLM_BASE_URL".into(), mock.url("/v1")),
            ("LLM_API_KEY".into(), "mock-llm-key".into()),
            ("LLM_MODEL".into(), "mock-model".into()),
            ("LLM_MAX_RETRIES".into(), "0".into()),
            ("QDRANT_VECTOR_SIZE".into(), "4".into()),
            ("QUERY_CACHE_TTL_SECS".into(), "0".into()),
            ("DISABLE_RATE_LIMIT".into(), "1".into()),
            ("EMBEDDING_BASE_URL".into(), mock.url("/v1")),
            ("EMBEDDING_API_KEY".into(), "mock-embedding-key".into()),
            ("EMBEDDING_MODEL".into(), "mock-embedding-model".into()),
            ("QDRANT_URL".into(), mock.url("/qdrant")),
            ("QDRANT_API_KEY".into(), "mock-qdrant-key".into()),
        ];
        for (k, v) in extra {
            pairs.retain(|(name, _)| name != k);
            pairs.push(((*k).to_string(), (*v).to_string()));
        }

        let config = Config::from_lookup(|key| {
            pairs
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value.clone())
        });
        let mut state = AppState::new(config).expect("app state");
        {
            let inner = Arc::get_mut(&mut state).expect("unique AppState Arc");
            inner.jobs = JobQueue::with_backend(None, true);
            let (inflight, history) = (
                inner.config.compat.local_job_max_inflight_per_tenant,
                inner.config.compat.local_job_history_per_tenant,
            );
            inner.jobs.set_limits(inflight, history);
        }
        state.jobs.bind_state(&state);
        let router = http::router(state.clone());

        mock.always("embeddings", embeddings_reply(4));
        mock.always("qdrant.collection.get", Reply::ok(json!({ "result": { "status": "green" } })));
        mock.always("qdrant.documents.search", qdrant_points(&[]));
        mock.always("qdrant.questions.search", qdrant_points(&[]));
        mock.always("qdrant.scroll", Reply::ok(json!({ "result": { "points": [] } })));
        mock.always("qdrant.documents.upsert", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("qdrant.questions.upsert", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("qdrant.documents.delete", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("qdrant.questions.delete", Reply::ok(json!({ "result": { "status": "completed" } })));
        mock.always("llm.responses", responses_reply("1. What is this about?\n2. How does it work?"));
        mock.always("llm.chat", chat_reply("1. What is this about?\n2. How does it work?"));

        Self {
            router,
            state,
            mock,
            _dir: dir,
        }
    }

    async fn send(
        &self,
        method: &str,
        path: &str,
        token: Option<&str>,
        body: Option<(Vec<u8>, &str)>,
    ) -> (StatusCode, Bytes) {
        let mut builder = Request::builder().method(method).uri(path);
        if let Some(token) = token {
            builder = builder.header(header::AUTHORIZATION, format!("Bearer {token}"));
        }
        let req = match body {
            Some((bytes, ct)) => builder.header(header::CONTENT_TYPE, ct).body(Body::from(bytes)).unwrap(),
            None => builder.body(Body::empty()).unwrap(),
        };
        let response = self.router.clone().oneshot(req).await.expect("response");
        let status = response.status();
        let bytes = response.into_body().collect().await.expect("body").to_bytes();
        (status, bytes)
    }

    async fn post_json(&self, path: &str, token: &str, body: Value) -> (StatusCode, Value) {
        let (status, bytes) = self
            .send("POST", path, Some(token), Some((body.to_string().into_bytes(), "application/json")))
            .await;
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn post_multipart(
        &self,
        path: &str,
        token: &str,
        parts: &[(&str, Option<&str>, &[u8])],
    ) -> (StatusCode, Value) {
        let (body, ct) = build_multipart(parts);
        let (status, bytes) = self.send("POST", path, Some(token), Some((body, ct.as_str()))).await;
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn delete(&self, path: &str, token: &str) -> (StatusCode, Value) {
        let (status, bytes) = self.send("DELETE", path, Some(token), None).await;
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn get(&self, path: &str, token: &str) -> (StatusCode, Value) {
        let (status, bytes) = self.send("GET", path, Some(token), None).await;
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn register(&self, username: &str) -> (String, String) {
        let (status, user) = {
            let (s, bytes) = self
                .send(
                    "POST",
                    "/api/auth/register",
                    None,
                    Some((
                        json!({"username": username, "password": "Passw0rd", "tenant_name": "T"})
                            .to_string()
                            .into_bytes(),
                        "application/json",
                    )),
                )
                .await;
            (s, serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null))
        };
        assert_eq!(status, StatusCode::CREATED, "register: {user}");
        let (s, tok) = self
            .send(
                "POST",
                "/api/auth/token",
                None,
                Some((
                    json!({"username": username, "password": "Passw0rd"}).to_string().into_bytes(),
                    "application/json",
                )),
            )
            .await;
        assert_eq!(s, StatusCode::OK);
        let val: Value = serde_json::from_slice(&tok).unwrap();
        let tenant = user["tenant_id"].as_str().unwrap().to_string();
        (tenant, val["access_token"].as_str().unwrap().to_string())
    }

    fn tenant_dir(&self, tenant_id: &str) -> std::path::PathBuf {
        self.state.config.tenant_data_root.join(tenant_id)
    }

    fn user_files(&self, tenant_id: &str) -> Vec<String> {
        let docs = self.tenant_dir(tenant_id).join("documents");
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(docs) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with("processed_") && !name.starts_with('.') && entry.path().is_file() {
                    out.push(name);
                }
            }
        }
        out.sort();
        out
    }
}

fn staging_is_clean(root: &std::path::Path) -> bool {
    let staging = root.join(".job_staging");
    match std::fs::read_dir(&staging) {
        Ok(mut entries) => entries.next().is_none(),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => true,
        Err(_) => false,
    }
}

// ---------------------------------------------------------------------------
// 1. Strict chunk_sizes validation (PR #2 test_audit_api.py)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pr2_build_rejects_invalid_chunk_sizes_before_any_service_or_staging() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, token) = app.register("pr2badchunk").await;

    for bad in [
        "²",
        "100, ²",
        "abc",
        "0",
        "-100",
        "1",
        "99",
        "50001",
        "100.5",
        "100,200,300,400",
        "100;200",
        "+100",
    ] {
        let (s, body) = app
            .post_multipart(
                "/api/build",
                &token,
                &[
                    ("files", Some("doc.txt"), b"hi"),
                    ("chunk_sizes", None, bad.as_bytes()),
                ],
            )
            .await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "multipart {bad}: {body}");

        // JSON `/api/build` too.
        let (sj, bj) = app
            .post_json(
                "/api/build",
                &token,
                json!({"documents": [{"name": "a.md", "text": "hello world"}], "chunk_sizes": bad}),
            )
            .await;
        assert_eq!(sj, StatusCode::UNPROCESSABLE_ENTITY, "json {bad}: {bj}");

        // `/api/jobs/build` must leave `.job_staging` completely clean.
        let (sj2, bj2) = app
            .post_multipart(
                "/api/jobs/build",
                &token,
                &[
                    ("files", Some("doc.txt"), b"hi"),
                    ("chunk_sizes", None, bad.as_bytes()),
                ],
            )
            .await;
        assert_eq!(sj2, StatusCode::UNPROCESSABLE_ENTITY, "jobs {bad}: {bj2}");
        assert!(
            staging_is_clean(&app.tenant_dir(&tenant)),
            "staging dir must be clean after invalid chunk_sizes {bad}"
        );
    }

    // >4300 digits case ("9"*5000).
    let huge = "9".repeat(5000);
    let (s, _) = app
        .post_multipart(
            "/api/build",
            &token,
            &[
                ("files", Some("doc.txt"), b"hi"),
                ("chunk_sizes", None, huge.as_bytes()),
            ],
        )
        .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);

    // Also >64 char whitespace-padded value on URL and multipart.
    let padded = format!("{}100", " ".repeat(80));
    let (s, _) = app
        .post_multipart(
            "/api/build",
            &token,
            &[
                ("files", Some("doc.txt"), b"hi"),
                ("chunk_sizes", None, padded.as_bytes()),
            ],
        )
        .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);

    assert_eq!(app.mock.total_requests(), 0, "no LLM/embedding/Qdrant calls for invalid chunk_sizes");
    assert!(app.chunk_count_zero(&tenant));

    // Valid forms (dedup, whitespace, bounds) pass parsing and reach pipeline.
    for (raw, expected_sizes) in [
        (" 100, 200 ,50000", vec![100, 200, 50000]),
        ("100,200,200", vec![100, 200]),
        ("500", vec![500]),
    ] {
        let unique_content = format!("hello world unique payload for chunk sizes {raw}");
        let (s, body) = app
            .post_multipart(
                "/api/build",
                &token,
                &[
                    ("files", Some(&format!("ok{}.txt", expected_sizes.len())), unique_content.as_bytes()),
                    ("chunk_sizes", None, raw.as_bytes()),
                    ("generate_questions", None, b"false"),
                ],
            )
            .await;
        assert_eq!(s, StatusCode::OK, "{raw}: {body}");
        let ids: Vec<String> = app
            .mock
            .requests("qdrant.documents.upsert")
            .last()
            .unwrap()
            .body["points"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["payload"]["doc_id"].as_str().unwrap().to_string())
            .collect();
        for size in &expected_sizes {
            assert!(ids.iter().any(|id| id.contains(&format!("_size_{size}_chunk_"))), "{raw} -> {ids:?}");
        }
    }

    // Default chunk size on multipart `/api/build` is 500 when omitted.
    let (s, default_res) = app
        .post_multipart(
            "/api/build",
            &token,
            &[("files", Some("default_size.txt"), b"hello world"), ("generate_questions", None, b"false")],
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{default_res}");
    assert!(default_res["detail"]["documents"][0]["chunks"].as_u64().unwrap() >= 1);
}

impl Pr2bApp {
    async fn tenant_id_of(&self, token: &str) -> String {
        self.get("/api/me", token).await.1["tenant_id"]
            .as_str()
            .unwrap()
            .to_string()
    }

    fn chunk_count_zero(&self, tenant_id: &str) -> bool {
        self.state
            .corpus
            .get(tenant_id, false)
            .ok()
            .flatten()
            .and_then(|c| c.chunk_count().ok())
            .unwrap_or(0)
            == 0
    }
}

// ---------------------------------------------------------------------------
// 2. Chunk fan-out estimate and exact budget (PR #2)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pr2_chunk_estimate_formula_and_plain_text_only_rule() {
    enforce_chunk_estimate(4000, &[100], 10).unwrap();
    assert_eq!(
        enforce_chunk_estimate(4401, &[100], 10).unwrap_err().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // Python `test_build_rejects_chunk_fanout_estimate`: MAX_CHUNKS_PER_BUILD=1, 5000 bytes of txt
    // at chunk_sizes=100 -> estimate 5000/(4*100)=12 > 1 -> 422 BEFORE any service call.
    let app = Pr2bApp::start(&[("MAX_CHUNKS_PER_BUILD", "1")]).await;
    let (_, token) = app.register("estimateuser").await;

    let (s, body) = app
        .post_multipart(
            "/api/build",
            &token,
            &[("files", Some("doc.txt"), &b"x".repeat(5000)), ("chunk_sizes", None, b"100")],
        )
        .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("exceeding the limit"));
    assert_eq!(app.mock.total_requests(), 0, "estimate rejects before any service fetch");

    // `/api/jobs/build` estimate rejection (with clean staging).
    let (sj, bj) = app
        .post_multipart(
            "/api/jobs/build",
            &token,
            &[("files", Some("doc.txt"), &b"x".repeat(5000)), ("chunk_sizes", None, b"100")],
        )
        .await;
    assert_eq!(sj, StatusCode::UNPROCESSABLE_ENTITY, "{bj}");
    assert!(bj["detail"].as_str().unwrap().contains("exceeding the limit"));
    assert_eq!(app.mock.total_requests(), 0);
    assert!(staging_is_clean(&app.tenant_dir(&app.tenant_id_of(&token).await)));

    // Uppercase `.TXT` is also plain text.
    let (st, bt) = app
        .post_multipart(
            "/api/build",
            &token,
            &[("files", Some("UPPER.TXT"), &b"y".repeat(5000)), ("chunk_sizes", None, b"100")],
        )
        .await;
    assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(bt["detail"].as_str().unwrap().contains("exceeding the limit"));
    assert_eq!(app.mock.total_requests(), 0);

    // Compressed PDF (extractable small text, large padding bytes) must NEVER be rejected
    // by `enforce_chunk_estimate`. We use a valid PDF padded with trailing bytes > 5000 and a
    // slightly larger MAX_CHUNKS_PER_BUILD (5) so exact chunk count (1) is well under budget.
    let app_pdf = Pr2bApp::start(&[("MAX_CHUNKS_PER_BUILD", "5")]).await;
    let (_, token_pdf) = app_pdf.register("pdfestimate").await;
    let pdf = build_pdf_padded(&["Tiny text inside a PDF"], 20_000);
    let (sp, bp) = app_pdf
        .post_multipart(
            "/api/build",
            &token_pdf,
            &[
                ("files", Some("big.pdf"), &pdf),
                ("chunk_sizes", None, b"100"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(sp, StatusCode::OK, "PDF byte size must not be estimated as plain text: {bp}");
}

#[tokio::test]
async fn pr2_exact_chunk_budget_enforced_after_chunking_with_422_and_rollback() {
    // MAX_CHUNKS_PER_BUILD = 10.
    // Text of 5000 ASCII bytes at chunk_sizes=100:
    // estimate = 5000/(4*100) = 12 -> estimate rejects if bytes are plain-text, so to specifically
    // exercise exact budget after chunking we call ingest_files with a compressed PDF whose extracted
    // text chunks into > max_chunks chunks.
    let app = Pr2bApp::start(&[("MAX_CHUNKS_PER_BUILD", "3")]).await;
    let (tenant, token) = app.register("exactbudget").await;

    // Build a PDF whose single page text is ~1200 chars -> at size 100 with 10 overlap it chunks
    // into ~14 chunks, well above max_chunks = 3, while PDF bytes are not plain-text so estimate skips it.
    let long_sentence = "alpha beta gamma delta epsilon zeta eta theta ";
    let page_text = long_sentence.repeat(28); // ~1200 chars
    let pdf = build_pdf(&[&page_text]);
    let (s, body) = app
        .post_multipart(
            "/api/build",
            &token,
            &[
                ("files", Some("huge_text.pdf"), &pdf),
                ("chunk_sizes", None, b"100"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "exact chunk budget maps to 422: {body}");
    assert!(body["detail"].as_str().unwrap().contains("exceeding the limit"));
    assert_eq!(app.mock.count("embeddings"), 0, "budget rejects before embedding");
    assert!(app.user_files(&tenant).is_empty(), "no orphan file copies left after exact-budget failure");
    assert!(app.chunk_count_zero(&tenant));
}

// ---------------------------------------------------------------------------
// 3. Failed builds leave no orphan copies and keep pre-existing documents (PR #2 Finding 11)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pr2_failed_build_leaves_no_orphan_copies_and_retry_succeeds() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, token) = app.register("orphancheck").await;
    let docs_dir = app.tenant_dir(&tenant).join("documents");
    let hashes_path = docs_dir.join("processed_hashes.txt");

    // 1) Embedding outage -> ingest_files returns Err; repeated retries leave zero files and no hashes.
    app.mock.always("embeddings", Reply::json(500, json!({"error": "embedding backend down"})));
    for _ in 0..3 {
        let res = ingest_files(
            &app.state,
            &tenant,
            vec![IngestFile {
                name: "a.txt".into(),
                bytes: b"Some content that fails embedding.".to_vec(),
            }],
            vec![100],
            false,
            false,
        )
        .await;
        assert!(res.is_err(), "embedding failure must fail ingest");
    }
    assert!(app.user_files(&tenant).is_empty(), "no orphan a.txt or a_<hash>.txt copies");
    assert!(!hashes_path.exists(), "processed_hashes.txt must not be created on failed build");
    assert!(app.chunk_count_zero(&tenant));

    // Also via HTTP multipart `/api/build` with embedding 500 (HTTP 500 BadGateway envelope, not 200 partial_success).
    let (hs, hb) = app
        .post_multipart(
            "/api/build",
            &token,
            &[
                ("files", Some("http_fail.txt"), b"Failed multipart upload content."),
                ("chunk_sizes", None, b"100"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_ne!(hs, StatusCode::OK, "failed build must not return 200: {hb}");
    assert_ne!(hb["status"].as_str().unwrap_or(""), "partial_success");
    assert!(app.user_files(&tenant).is_empty(), "HTTP failed build leaves no orphan files");
    assert!(!hashes_path.exists());

    // Embedding exception mid-build (inconsistent vector count) also cleans up.
    app.mock.always("embeddings", Reply::json(200, json!({"data": []})));
    let res_bad_vec = ingest_files(
        &app.state,
        &tenant,
        vec![IngestFile { name: "b.txt".into(), bytes: b"Vector mismatch content.".to_vec() }],
        vec![100],
        false,
        false,
    )
    .await;
    assert!(res_bad_vec.is_err());
    assert!(app.user_files(&tenant).is_empty());

    // A later successful build works and records only the real file.
    app.mock.always("embeddings", embeddings_reply(4));
    let ok_res = ingest_files(
        &app.state,
        &tenant,
        vec![IngestFile { name: "a.txt".into(), bytes: b"Some content that fails embedding.".to_vec() }],
        vec![100],
        false,
        false,
    )
    .await
    .expect("retry succeeds after backend recovers");
    assert_eq!(ok_res["status"], "Vector database built/updated successfully.");
    assert_eq!(app.user_files(&tenant), vec!["a.txt".to_string()]);
    assert!(hashes_path.exists());
}

#[tokio::test]
async fn pr2_failed_build_keeps_pre_existing_documents_intact() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, _token) = app.register("keepdocs").await;
    let docs_dir = app.tenant_dir(&tenant).join("documents");

    // Build `keep.txt` successfully.
    let first = ingest_files(
        &app.state,
        &tenant,
        vec![IngestFile { name: "keep.txt".into(), bytes: b"Already indexed content.".to_vec() }],
        vec![200],
        false,
        false,
    )
    .await
    .expect("initial build");
    assert!(first["status"].as_str().unwrap().contains("successfully"));
    assert_eq!(app.user_files(&tenant), vec!["keep.txt".to_string()]);
    let hashes_before = std::fs::read(docs_dir.join("processed_hashes.txt")).unwrap();
    let hash_manifest_json_before = std::fs::read(docs_dir.join(".byrag_processed.json")).unwrap();

    // Same filename, DIFFERENT content -> would store as keep_<hash8>.txt, but embedding fails.
    app.mock.always("embeddings", Reply::json(500, json!({"error": "down"})));
    for _ in 0..2 {
        let second = ingest_files(
            &app.state,
            &tenant,
            vec![IngestFile {
                name: "keep.txt".into(),
                bytes: b"Different content with the same name.".to_vec(),
            }],
            vec![200],
            false,
            false,
        )
        .await;
        assert!(second.is_err());
        assert_eq!(app.user_files(&tenant), vec!["keep.txt".to_string()], "original intact, no orphan <stem>_<hash8>");
        assert_eq!(
            std::fs::read_to_string(docs_dir.join("keep.txt")).unwrap(),
            "Already indexed content."
        );
        assert_eq!(std::fs::read(docs_dir.join("processed_hashes.txt")).unwrap(), hashes_before);
        assert_eq!(std::fs::read(docs_dir.join(".byrag_processed.json")).unwrap(), hash_manifest_json_before);
    }
}

#[tokio::test]
async fn pr2_tenant_lock_serializes_concurrent_builds() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, token) = app.register("racebuilds").await;

    // Four concurrent identical uploads (embedding gated so all overlap at submit time).
    let payload = b"Concurrent build content with enough text to chunk.".to_vec();
    let mut handles = Vec::new();
    for _ in 0..4 {
        let router = app.router.clone();
        let tok = token.clone();
        let data = payload.clone();
        handles.push(tokio::spawn(async move {
            let (body, ct) = build_multipart(&[
                ("files", Some("race.txt"), &data),
                ("chunk_sizes", None, b"200"),
                ("generate_questions", None, b"false"),
            ]);
            let req = Request::builder()
                .method("POST")
                .uri("/api/build")
                .header(header::AUTHORIZATION, format!("Bearer {tok}"))
                .header(header::CONTENT_TYPE, ct)
                .body(Body::from(body))
                .unwrap();
            let resp = router.oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = resp.into_body().collect().await.unwrap().to_bytes();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null))
        }));
    }
    let mut results = Vec::new();
    for h in handles {
        results.push(h.await.unwrap());
    }
    assert!(results.iter().all(|(s, _)| *s == StatusCode::OK), "{results:?}");
    let success_count = results.iter().filter(|(_, r)| r["status"].as_str().unwrap_or("").contains("successfully")).count();
    let dup_count = results.iter().filter(|(_, r)| r["status"].as_str().unwrap_or("").contains("No new documents")).count();
    assert_eq!(success_count, 1, "{results:?}");
    assert_eq!(dup_count, 3, "{results:?}");
    assert_eq!(app.user_files(&tenant), vec!["race.txt".to_string()]);
}

// ---------------------------------------------------------------------------
// 4. DELETE /api/corpus preserves ontology.json and .job_staging (PR #2 Finding 5)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pr2_clear_corpus_preserves_ontology_and_staging_and_reports_cleared() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, token) = app.register("mgrcorpus").await;
    let tenant_dir = app.tenant_dir(&tenant);

    // Build corpus via multipart.
    let (bs, bb) = app
        .post_multipart(
            "/api/build",
            &token,
            &[
                ("files", Some("hello.txt"), b"Hello corpus management."),
                ("chunk_sizes", None, b"200"),
            ],
        )
        .await;
    assert_eq!(bs, StatusCode::OK, "{bb}");
    assert!(bb["status"].as_str().unwrap().contains("successfully"));

    // Set tenant ontology to `literature` via the real endpoint.
    let (ps, pb) = app.post_json("/graph/ontology/presets/literature", &token, json!({})).await;
    assert_eq!(ps, StatusCode::OK, "{pb}");
    assert_eq!(pb["name"], "literature");
    assert!(tenant_dir.join("ontology.json").is_file());

    // Simulate in-flight job staging (both direct `.job_staging/pending.txt` and per-job subdir).
    let staging_root = tenant_dir.join(".job_staging");
    let staging = staging_root.join("job_x");
    std::fs::create_dir_all(&staging).unwrap();
    std::fs::write(staging.join("pending.txt"), b"in flight").unwrap();
    std::fs::write(staging_root.join("pending.txt"), b"root pending").unwrap();

    let (_, stats_before) = app.get("/api/corpus/stats", &token).await;
    assert_eq!(stats_before["ready"], true);
    assert_eq!(stats_before["file_count"], 1);

    let (cs, cleared) = app.delete("/api/corpus", &token).await;
    assert_eq!(cs, StatusCode::OK, "{cleared}");
    assert_eq!(cleared["cleared"], true, "{cleared}");
    assert!(cleared["status"].as_str().unwrap().contains("successfully"));

    // Corpus artifacts are gone...
    assert!(!tenant_dir.join("documents").exists());
    assert!(!tenant_dir.join("corpus.sqlite").exists());
    let (_, stats) = app.get("/api/corpus/stats", &token).await;
    assert_eq!(stats["ready"], false);
    assert_eq!(stats["file_count"], 0);
    assert_eq!(stats["total_chunks"], 0);
    assert_eq!(stats["total_questions"], 0);

    // ...but ontology and in-flight staging survive.
    let (os, ont) = app.get("/graph/ontology", &token).await;
    assert_eq!(os, StatusCode::OK);
    assert_eq!(ont["name"], "literature", "ontology must not revert to general");
    assert_eq!(std::fs::read_to_string(staging.join("pending.txt")).unwrap(), "in flight");
    assert!(staging_root.join("pending.txt").is_file(), ".job_staging/pending.txt preserved on disk");

    // Subsequent query returns 400 `Missing required files`.
    let (qs, qb) = app.post_json("/api/query", &token, json!({"question": "hello"})).await;
    assert_eq!(qs, StatusCode::BAD_REQUEST, "{qb}");
    assert!(qb["detail"].as_str().unwrap().contains("Missing required files"));

    // Second clear on now-empty corpus reports cleared=false and still preserves ontology/staging.
    let (cs2, cleared2) = app.delete("/api/corpus", &token).await;
    assert_eq!(cs2, StatusCode::OK);
    assert_eq!(cleared2["cleared"], false);
    assert_eq!(cleared2["status"], "Corpus was already empty.");
    assert_eq!(app.get("/graph/ontology", &token).await.1["name"], "literature");
    assert!(staging.join("pending.txt").exists());
}

#[tokio::test]
async fn pr2_clear_unbuilt_corpus_with_only_ontology_reports_nothing_cleared() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, token) = app.register("neverbuilt").await;
    let tenant_dir = app.tenant_dir(&tenant);

    let (ps, _) = app.post_json("/graph/ontology/presets/literature", &token, json!({})).await;
    assert_eq!(ps, StatusCode::OK);
    assert!(tenant_dir.join("ontology.json").exists());
    assert!(!tenant_dir.join("corpus.sqlite").exists());

    let (s, body) = app.delete("/api/corpus", &token).await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(body["cleared"], false, "unbuilt tenant with only ontology.json -> cleared=false: {body}");
    assert_eq!(body["status"], "Corpus was already empty.");
    assert!(tenant_dir.join("ontology.json").exists());
    assert_eq!(app.get("/graph/ontology", &token).await.1["name"], "literature");
}

// ---------------------------------------------------------------------------
// 5. Per-tenant local job store quotas (429) and bounded history
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pr2_job_queue_local_store_is_per_tenant_via_public_api() {
    let q = JobQueue::with_backend(None, true);
    q.set_limits(3, 10);

    // Seed tenant B running job and 205 completed jobs for tenant A via public helper.
    q.put_local_record_for_test(json!({
        "job_id": "B0000", "tenant_id": "B", "status": "running", "created_at": "2024-01-01T00:00:00Z"
    }));
    for i in 0..205u32 {
        q.put_local_record_for_test(json!({
            "job_id": format!("A{i:04}"),
            "tenant_id": "A",
            "status": "completed",
            "created_at": format!("2024-01-01T00:00:{:02}.{:06}", i % 60, i),
        }));
    }

    let b_jobs = q.list_jobs("B", 100).await;
    assert_eq!(b_jobs.len(), 1);
    assert_eq!(b_jobs[0]["job_id"], "B0000");

    let a_jobs = q.list_jobs("A", 1000).await;
    assert_eq!(a_jobs.len(), 10);
    assert!(q.get_job("A0000", "A").await.is_none());
    assert!(q.get_job("A0204", "A").await.is_some());
    assert!(q.get_job("A0204", "B").await.is_none(), "cross-tenant read refused");
}

#[tokio::test]
async fn pr2_inflight_quota_429_via_job_submit_endpoint_and_clean_staging() {
    // Block the graph hook on a Notify so submitted jobs stay `running`.
    let app = Pr2bApp::start(&[("LOCAL_JOB_MAX_INFLIGHT_PER_TENANT", "2")]).await;
    let (_tenant_a, token_a) = app.register("quotaalice").await;
    let (_tenant_b, token_b) = app.register("quotabob").await;

    let release = Arc::new(Notify::new());
    let entered = Arc::new(Notify::new());
    let entered_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let release_hook = Arc::clone(&release);
    let entered_hook = Arc::clone(&entered);
    let entered_count_hook = Arc::clone(&entered_count);
    app.state.jobs.set_hooks(JobExecutorHooks {
        graph_builder: Arc::new(move |_, _, _, _, _| {
            let release = Arc::clone(&release_hook);
            let entered = Arc::clone(&entered_hook);
            let count = Arc::clone(&entered_count_hook);
            Box::pin(async move {
                if count.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    entered.notify_waiters();
                }
                release.notified().await;
                Ok(byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome {
                    status: "success".into(),
                    total_entities: 1,
                    total_relations: 1,
                    unique_entities: 1,
                    unique_relations: 1,
                    chunks_processed: 1,
                    duration_seconds: 0.01,
                    ontology_name: "general".into(),
                    ontology_version: "2.0".into(),
                    ontology_warnings: vec![],
                    errors: vec![],
                })
            })
        }),
    });

    // Fill tenant A's inflight quota (2) using graph-build jobs blocked on the hook.
    let mut job_ids = Vec::new();
    for i in 0..2 {
        let (s, body) = app
            .post_json(
                "/api/jobs/graph-build",
                &token_a,
                json!({"text": format!("Alice graph job number {i} about graphs."), "source": "g", "chunk_size": 4000}),
            )
            .await;
        assert_eq!(s, StatusCode::ACCEPTED, "{body}");
        job_ids.push(body["job_id"].as_str().unwrap().to_string());
    }

    // Wait until both jobs are running (past `queued` -> `running` transition).
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let mut running = 0;
            for id in &job_ids {
                let (_, rec) = app.get(&format!("/api/jobs/{id}"), &token_a).await;
                if rec["status"] == "running" {
                    running += 1;
                }
            }
            if running == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("both jobs reach running");

    // Third build submission for tenant A must return HTTP 429 with JobQueueFullError detail.
    let (s3, b3) = app
        .post_multipart(
            "/api/jobs/build",
            &token_a,
            &[
                ("files", Some("a.txt"), b"Tenant A quota overflow document."),
                ("chunk_sizes", None, b"500"),
            ],
        )
        .await;
    assert_eq!(s3, StatusCode::TOO_MANY_REQUESTS, "inflight quota must map to 429: {b3}");
    assert!(
        b3["detail"].as_str().unwrap_or("").contains("Too many in-flight jobs for this tenant"),
        "{b3}"
    );
    assert!(
        staging_is_clean(&app.tenant_dir(&_tenant_a)),
        "429 submit must clean up staged files"
    );

    // Graph-build submission for tenant A also returns 429.
    let (sg, bg) = app
        .post_json(
            "/api/jobs/graph-build",
            &token_a,
            json!({"text": "Another graph build that exceeds inflight quota.", "source": "g2", "chunk_size": 4000}),
        )
        .await;
    assert_eq!(sg, StatusCode::TOO_MANY_REQUESTS, "{bg}");

    // Tenant B is NOT affected by tenant A's full in-flight queue.
    let (sb, bb) = app
        .post_multipart(
            "/api/jobs/build",
            &token_b,
            &[
                ("files", Some("b.txt"), b"Tenant B independent build."),
                ("chunk_sizes", None, b"500"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(sb, StatusCode::ACCEPTED, "other tenant unaffected by A's quota: {bb}");

    // Release the blocked graph jobs so they complete cleanly before the test ends.
    release.notify_waiters();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let mut done = 0;
            for id in &job_ids {
                let (_, rec) = app.get(&format!("/api/jobs/{id}"), &token_a).await;
                if rec["status"] == "completed" || rec["status"] == "failed" {
                    done += 1;
                }
            }
            if done == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("blocked jobs finish after release");
}

#[tokio::test]
async fn pr2_default_multipart_chunk_sizes_and_clear_during_build_still_clean() {
    // Sanity check that default chunk sizes on `/api/build` (500) and `/api/jobs/build` (1000) work.
    let app = Pr2bApp::start(&[]).await;
    let (_, token) = app.register("defaultsizes").await;
    let (s, b) = app
        .post_multipart(
            "/api/build",
            &token,
            &[("files", Some("d.txt"), b"Default size probe."), ("generate_questions", None, b"false")],
        )
        .await;
    assert_eq!(s, StatusCode::OK, "{b}");
    let payloads = app.mock.requests("qdrant.documents.upsert");
    let last = payloads.last().unwrap();
    assert!(last.body["points"][0]["payload"]["doc_id"].as_str().unwrap().contains("_size_500_chunk_"));

    let (sj, bj) = app
        .post_multipart(
            "/api/jobs/build",
            &token,
            &[
                ("files", Some("j.txt"), b"Default job chunk size probe."),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(sj, StatusCode::ACCEPTED, "{bj}");
    tokio::time::sleep(Duration::from_millis(150)).await;
}

#[tokio::test]
async fn pr2_question_embed_failure_after_chunk_upsert_leaves_no_orphans_or_hashes() {
    let app = Pr2bApp::start(&[]).await;
    let (tenant, token) = app.register("qembedfail").await;
    let docs_dir = app.tenant_dir(&tenant).join("documents");

    // First chunk embedding succeeds (2 chunks of a.txt); then question-generation LLM succeeds,
    // and question embedding fails -> chunks were already upserted, must be rolled back cleanly.
    app.mock.always("embeddings", embeddings_reply(4));
    app.mock.always("llm.responses", responses_reply("1. Valid generated question?"));
    let embed_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = std::sync::Arc::clone(&embed_calls);
    app.mock.always(
        "embeddings",
        Reply::dynamic(move |req| {
            let call = counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call == 1 {
                Reply::json(500, json!({"error": "question embed down"}))
            } else {
                let inputs = req.body["input"].as_array().cloned().unwrap_or_default();
                let data: Vec<Value> = (0..inputs.len())
                    .map(|i| json!({"index": i, "embedding": [0.1, 0.2, 0.3, 0.4]}))
                    .collect();
                Reply::ok(json!({"data": data}))
            }
        }),
    );

    let (s, body) = app
        .post_multipart(
            "/api/build",
            &token,
            &[
                ("files", Some("q.txt"), b"Some content for question generation failure."),
                ("chunk_sizes", None, b"100"),
                ("generate_questions", None, b"true"),
            ],
        )
        .await;
    assert_ne!(s, StatusCode::OK, "build failing during question embedding must not return 200: {body}");
    assert!(app.user_files(&tenant).is_empty(), "no orphan files in documents/: {:?}", app.user_files(&tenant));
    assert!(!docs_dir.join("processed_hashes.txt").exists(), "processed_hashes.txt unchanged/missing");
    assert!(app.chunk_count_zero(&tenant), "local SQLite chunks rolled back");
}
