//! Ingestion (`/api/build`, `/api/build/upload`) and corpus statistics.
//!
//! Every test uses the scripted mock services and a temporary tenant data
//! directory; nothing is written outside the test's temporary directory.

mod common;

use axum::http::StatusCode;
use common::{
    doc_ids, doc_payload, embeddings_reply, multipart_body, qdrant_points, question_payload,
    responses_reply, Options, Reply, TestApp,
};
use serde_json::{json, Value};

/// Upsert requests recorded for a collection.
fn upserts(app: &TestApp, collection: &str) -> Vec<common::Recorded> {
    app.mock.requests(&format!("qdrant.{collection}.upsert"))
}

/// The payload objects of every upserted point.
fn upserted_payloads(app: &TestApp, collection: &str) -> Vec<Value> {
    upserts(app, collection)
        .iter()
        .flat_map(|request| {
            request.body["points"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|point| point["payload"].clone())
        })
        .collect()
}

#[tokio::test]
async fn build_chunks_documents_and_indexes_them() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    let text = format!("{}。{}", "第一段内容".repeat(40), "第二段内容".repeat(40));

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "notes.md", "text": text }], "chunk_sizes": "100" }),
        )
        .await;

    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["status"], "success");
    assert_eq!(response["detail"]["new_files_processed_count"], 1);
    assert_eq!(response["detail"]["documents"][0]["doc_id"], "notes.md");
    let total = response["detail"]["total_documents"].as_u64().unwrap();
    assert!(total >= 2, "{response}");
    assert_eq!(response["detail"]["chunk_points_upserted"], total);
    assert_eq!(response["detail"]["question_points_upserted"], 0);

    // Chunks are in the tenant's corpus with the Python id scheme.
    let (_, stats) = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["tenant_id"], tenant);
    assert_eq!(stats["ready"], true);
    assert_eq!(stats["total_chunks"], total);
    assert_eq!(stats["file_count"], 1);
    assert_eq!(stats["files"], json!(["notes.md"]));
    assert_eq!(stats["bm25_available"], true);

    // One Qdrant point per chunk, with the documented payload.
    let payloads = upserted_payloads(&app, "documents");
    assert_eq!(payloads.len() as u64, total);
    for payload in &payloads {
        assert_eq!(payload["tenant_id"], tenant);
        assert_eq!(payload["source"], "notes.md");
        let doc_id = payload["doc_id"].as_str().unwrap();
        assert!(doc_id.starts_with("notes.md_size_100_chunk_"), "{doc_id}");
        assert!(!payload["text"].as_str().unwrap().is_empty());
        assert!(payload["text"].as_str().unwrap().chars().count() <= 100);
    }
    let ids: Vec<&str> = payloads.iter().map(|payload| payload["doc_id"].as_str().unwrap()).collect();
    // 401 characters at size 100 with a 10-character overlap: five chunks.
    assert_eq!(
        ids,
        [
            "notes.md_size_100_chunk_0",
            "notes.md_size_100_chunk_1",
            "notes.md_size_100_chunk_2",
            "notes.md_size_100_chunk_3",
            "notes.md_size_100_chunk_4",
        ]
    );

    // Upsert is PUT /collections/<name>/points?wait=true with a {"points": [...]} body.
    let upsert = upserts(&app, "documents").pop().expect("upsert");
    assert_eq!(upsert.method, "PUT", "upsert must use PUT, not POST (batch update)");
    assert_eq!(upsert.path, "/qdrant/collections/byrag_documents/points");
    assert_eq!(upsert.query.as_deref(), Some("wait=true"));
    assert_eq!(upsert.body.as_object().map(|object| object.len()), Some(1));
    assert!(upsert.body.get("ids").is_none(), "batch-update field `ids` must not be sent");
    assert_eq!(upsert.body["points"][0]["vector"].as_array().unwrap().len(), 4);
    assert_eq!(upsert.header("authorization"), Some("Bearer mock-qdrant-key"));
    // No POST to /points ever reached the store.
    assert_eq!(app.mock.count("qdrant.documents.batch_update"), 0);

    // The collection was checked before the first write, and created when missing.
    assert!(app.mock.count("qdrant.collection.get") >= 1);
    assert_eq!(app.mock.count("qdrant.collection.create"), 0);

    // Ingested chunks are retrievable through the lexical channel.
    let (_, query) = app
        .post("/api/query", Some(&token), json!({ "question": "第一段内容", "use_bm25": true }))
        .await;
    assert!(!query["source_documents"].as_array().unwrap().is_empty());
    assert_eq!(query["source_documents"][0]["source"], "notes.md");
}

#[tokio::test]
async fn build_accepts_several_chunk_sizes() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    let text = "a".repeat(250);

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.txt", "text": text }], "chunk_sizes": "100,500,100" }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // 3 chunks at size 100 plus 1 at size 500; the duplicate size is collapsed.
    assert_eq!(response["detail"]["total_documents"], 4);
    let ids: Vec<String> = upserted_payloads(&app, "documents")
        .iter()
        .map(|payload| payload["doc_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        ids,
        [
            "a.txt_size_100_chunk_0",
            "a.txt_size_100_chunk_1",
            "a.txt_size_100_chunk_2",
            "a.txt_size_500_chunk_0"
        ]
    );
}

#[tokio::test]
async fn build_generates_questions_when_requested() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "llm.responses",
        responses_reply("1. 第一个问题是什么？\n2、第二个问题是什么？\n第三个问题是什么？"),
    );

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({
                "documents": [{ "name": "notes.md", "text": "The system uses hybrid retrieval. It fuses three channels." }],
                "chunk_sizes": "1000",
                "generate_questions": true
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["detail"]["total_documents"], 1);
    assert_eq!(response["detail"]["total_questions"], 3);
    assert_eq!(response["detail"]["question_points_upserted"], 3);
    assert_eq!(response["detail"]["documents"][0]["questions"], 3);

    let payloads = upserted_payloads(&app, "questions");
    assert_eq!(payloads.len(), 3);
    for payload in &payloads {
        assert_eq!(payload["tenant_id"], tenant);
        assert_eq!(payload["doc_ids"], json!(["notes.md_size_1000_chunk_0"]));
    }
    let questions: Vec<&str> = payloads.iter().map(|p| p["question"].as_str().unwrap()).collect();
    assert_eq!(questions, ["第一个问题是什么？", "第二个问题是什么？", "第三个问题是什么？"]);

    // The generator is asked for at most QUESTION_GEN_MAX_PER_CHUNK questions.
    let generation = app.mock.last("llm.responses").expect("generation request");
    assert!(generation.body["instructions"].as_str().unwrap().contains("生成3个"));

    // Questions are listed and counted.
    let (_, listed) = app.get("/api/questions", Some(&token)).await;
    assert_eq!(listed["total"], 3);
    assert_eq!(listed["questions"].as_array().unwrap().len(), 3);
    let (_, stats) = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["total_questions"], 3);
    assert_eq!(stats["sample_questions"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn generated_questions_feed_the_question_channel() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always("llm.responses", responses_reply("What does the system use?"));

    let (status, _) = app
        .post(
            "/api/build",
            Some(&token),
            json!({
                "documents": [{ "name": "notes.md", "text": "The system uses hybrid retrieval." }],
                "chunk_sizes": "1000",
                "generate_questions": true
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    // The vector store now answers with the points the build wrote.
    app.mock.always(
        "qdrant.questions.search",
        qdrant_points(&[(0.9, question_payload(&tenant, "What does the system use?", &["notes.md_size_1000_chunk_0"]))]),
    );
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.8, doc_payload(&tenant, "notes.md_size_1000_chunk_0", "The system uses hybrid retrieval."))]),
    );
    // Answer the next LLM call (the query itself) differently from the generation.
    app.mock.on("llm.responses", responses_reply("It uses hybrid retrieval."));
    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "What does the system use?" }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["answer"], "It uses hybrid retrieval.");
    assert_eq!(response["source_documents"][0]["id"], "notes.md_size_1000_chunk_0");
    assert_eq!(
        response["source_documents"][0]["matched_via"],
        json!(["question_vector", "document_vector"])
    );
    assert_eq!(response["related_questions"][0]["question"], "What does the system use?");
    assert_eq!(response["related_questions"][0]["doc_id"], "notes.md_size_1000_chunk_0");
    // The payload the question channel matched is the one the build wrote.
    let upserted = upserted_payloads(&app, "questions");
    assert_eq!(upserted[0]["tenant_id"], tenant);
}

#[tokio::test]
async fn question_generation_is_optional_and_fails_softly() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.mock.always("llm.responses", Reply::json(500, json!({ "error": "llm down" })));

    // Not requested: no LLM call at all.
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.md", "text": "some text" }] }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(app.mock.count("llm.responses"), 0);
    assert_eq!(response["detail"]["total_questions"], 0);

    // Requested but LLM failing: PR #2 raises -> sanitized non-200 and ZERO new commits
    // (pre-existing `a.md` from the first build remains intact, `b.md` is never persisted).
    let (_, me) = app.get("/api/me", Some(&token)).await;
    let tenant = TestApp::tenant_of(&me);
    let chunks_before = app.chunk_count(&tenant).unwrap_or(0);
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({
                "documents": [{ "name": "b.md", "text": "other text" }],
                "generate_questions": true
            }),
        )
        .await;
    assert_ne!(status, StatusCode::OK, "{response}");
    assert_ne!(response["status"], "partial_success", "{response}");
    assert!(!response.to_string().contains("llm down"), "{response}");
    assert_eq!(app.chunk_count(&tenant).unwrap_or(0), chunks_before, "failed Q2Q must commit zero new chunks");
    assert_eq!(app.mock.count("qdrant.documents.upsert"), 1, "b.md must never be upserted to Qdrant");
}

#[tokio::test]
async fn build_validates_its_input() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    for (body, expected) in [
        (json!({ "documents": [] }), "At least one document"),
        (json!({ "documents": [{ "name": "a.md", "text": "  " }] }), "has no text"),
        (json!({ "documents": [{ "name": "", "text": "x" }] }), "must not be empty"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }, { "name": "a.md", "text": "y" }] }), "Duplicate document name"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "0" }), "out of range"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "99" }), "out of range"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "50001" }), "out of range"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "abc" }), "positive integer"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "100,-5" }), "positive integer"),
        (json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "" }), "No valid chunk_sizes"),
        (
            json!({ "documents": [{ "name": "a.md", "text": "x" }], "chunk_sizes": "100,200,300,400" }),
            "At most 3 chunk sizes",
        ),
    ] {
        let (status, response) = app.post("/api/build", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body} -> {response}");
        assert!(
            response["detail"].as_str().unwrap().contains(expected),
            "{body} -> {response}"
        );
    }

    // Extra fields are ignored like Python Pydantic (`vectorizer_params`, `url`), never executed or spoofed.
    for body in [
        json!({ "documents": [{ "name": "a.md", "text": "x" }], "vectorizer_params": {} }),
        json!({ "documents": [{ "name": "a.md", "text": "x", "url": "http://attacker.invalid" }], "tenant_id": "attacker-tenant" }),
    ] {
        let (status, response) = app.post("/api/build", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{body} -> {response}");
        assert_eq!(response["detail"]["documents"][0]["doc_id"], "a.md", "{response}");
    }
    // All ingested chunks belong to the JWT caller's tenant, never body `tenant_id`.
    let me = app.get("/api/me", Some(&token)).await.1;
    let tenant = TestApp::tenant_of(&me);
    assert!(app.chunk_count(&tenant).unwrap_or(0) >= 1, "chunks written to caller tenant");
    assert_eq!(app.chunk_count("attacker-tenant"), None, "no chunks ever written to spoofed tenant");
    for req in app.mock.all_requests() {
        assert!(!req.body.to_string().contains("attacker-tenant"), "spoofed tenant_id must never reach any upstream request: {req:?}");
        assert!(!req.body.to_string().contains("attacker.invalid"), "spoofed document url field must never be fetched: {req:?}");
    }
}

#[tokio::test]
async fn build_enforces_the_chunk_budget() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    // PR #2 minimum chunk size is 100. Default cap is MAX_CHUNKS_PER_BUILD = 5000:
    // 500,000 ASCII chars at size 100 pass the estimate bound (500_000 / 400 = 1250 <= 5000)
    // but chunk into >5,500 overlapping chunks (90-char stride), exceeding the exact cap
    // after chunking and BEFORE any embedding/LLM call.
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "big.md", "text": "x".repeat(500_000) }], "chunk_sizes": "100" }),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{response}");
    assert!(response["detail"].as_str().unwrap().contains("exceeding the limit"));
    assert_eq!(app.mock.total_requests(), 0);
}

#[tokio::test]
async fn build_requires_the_embedding_service_and_the_vector_store() {
    let app = TestApp::start(Options {
        embedding: false,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.md", "text": "x" }] }),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
    assert!(response["detail"].as_str().unwrap().contains("EMBEDDING_BASE_URL"));

    let app = TestApp::start(Options {
        qdrant: false,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.md", "text": "x" }] }),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
    assert!(response["detail"].as_str().unwrap().contains("QDRANT_URL"));
}

#[tokio::test]
async fn an_embedding_failure_during_build_is_a_bad_gateway() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.mock.always("embeddings", Reply::json(500, json!({ "error": "embedding backend down" })));

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.md", "text": "x" }] }),
        )
        .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
    assert!(response["detail"].as_str().unwrap().starts_with("The embedding service failed"));
    assert!(!response.to_string().contains("embedding backend down"));
    assert_eq!(app.mock.count("qdrant.documents.upsert"), 0, "nothing is upserted without vectors");
}

#[tokio::test]
async fn an_inconsistent_embedding_response_is_rejected() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    // Two inputs, one vector.
    app.mock.always(
        "embeddings",
        Reply::ok(json!({ "data": [{ "index": 0, "embedding": [0.0, 0.0, 0.0, 0.0] }] })),
    );

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.md", "text": "x".repeat(300) }], "chunk_sizes": "100" }),
        )
        .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
    assert_eq!(app.mock.count("qdrant.documents.upsert"), 0);
}

#[tokio::test]
async fn re_ingesting_a_document_replaces_its_chunks() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    let (_, first) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "notes.md", "text": "a".repeat(300) }], "chunk_sizes": "100" }),
        )
        .await;
    // 300 characters at size 100 with a 10-character overlap: four chunks.
    assert_eq!(first["detail"]["total_documents"], 4);

    let (_, versions)=app.get("/api/corpus/versions",Some(&token)).await;
    // A shorter text: the last two chunks no longer exist.
    let (status, second) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "expected_revisions":{"notes.md":versions["versions"][0]["revision"]},"documents": [{ "name": "notes.md", "text": "b".repeat(150) }], "chunk_sizes": "100" }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    assert_eq!(second["detail"]["total_documents"], 2);
    assert_eq!(second["detail"]["chunks_removed"], 2);

    // The stale chunk was removed from the corpus and from the vector store.
    let (_, stats) = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["total_chunks"], 2);
    let delete = app.mock.last("qdrant.documents.delete").expect("delete request");
    let deleted = &delete.body["filter"]["must"][1]["match"]["any"];
    assert_eq!(
        deleted,
        &json!(["notes.md_size_100_chunk_0", "notes.md_size_100_chunk_1",
            "notes.md_size_100_chunk_2", "notes.md_size_100_chunk_3"])
    );
    assert_eq!(delete.body["filter"]["must"][0]["match"]["value"], stats["tenant_id"]);

    let (_, query) = app
        .post("/api/query", Some(&token), json!({ "question": "a", "use_bm25": true }))
        .await;
    assert!(query["source_documents"].as_array().unwrap().is_empty(), "old text is gone");
}

#[tokio::test]
async fn documents_are_isolated_per_tenant() {
    let app = TestApp::start(Options::default()).await;
    let (alice, alice_token) = app.register("alice").await;
    let (bob, bob_token) = app.register("bob").await;
    let body = json!({ "documents": [{ "name": "notes.md", "text": "alice private text" }] });

    let (status, _) = app.post("/api/build", Some(&alice_token), body.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = app.post("/api/build", Some(&bob_token), body).await;
    assert_eq!(status, StatusCode::OK);

    // Same document name, same point id scheme, different tenants: both sets exist.
    assert_eq!(app.chunk_count(&TestApp::tenant_of(&alice)), Some(1));
    assert_eq!(app.chunk_count(&TestApp::tenant_of(&bob)), Some(1));
    let tenants: Vec<String> = upserted_payloads(&app, "documents")
        .iter()
        .map(|payload| payload["tenant_id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(tenants, [TestApp::tenant_of(&alice), TestApp::tenant_of(&bob)]);

    let (_, alice_stats) = app.get("/api/corpus/stats", Some(&alice_token)).await;
    let (_, bob_stats) = app.get("/api/corpus/stats", Some(&bob_token)).await;
    assert_eq!(alice_stats["total_chunks"], 1);
    assert_eq!(bob_stats["total_chunks"], 1);
    assert_ne!(alice_stats["tenant_id"], bob_stats["tenant_id"]);
}

#[tokio::test]
async fn multipart_upload_is_ingested() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);

    let (body, content_type) = multipart_body(
        "byrag-boundary",
        &[
            ("files", Some("upload.txt"), "The uploaded document has enough text to be chunked into two parts."),
            ("files", Some("second.md"), "# Title\nmore text"),
            ("chunk_sizes", None, "100"),
            ("generate_questions", None, "false"),
        ],
    );
    let (status, bytes) = app
        .send_raw("POST", "/api/build/upload", Some(&token), Some((body, content_type.as_str())))
        .await;
    let response: Value = common::parse_json(&bytes);
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["status"], "success");
    assert_eq!(response["detail"]["new_files_processed_count"], 2);

    let (_, stats) = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["file_count"], 2);
    assert_eq!(stats["files"], json!(["second.md", "upload.txt"]));
    assert_eq!(stats["total_chunks"], response["detail"]["total_documents"]);
    let sources: Vec<String> = upserted_payloads(&app, "documents")
        .iter()
        .map(|payload| payload["source"].as_str().unwrap().to_string())
        .collect();
    assert!(sources.contains(&"upload.txt".to_string()));
    assert!(sources.contains(&"second.md".to_string()));
    for payload in upserted_payloads(&app, "documents") {
        assert_eq!(payload["tenant_id"], tenant);
    }
}

#[tokio::test]
async fn multipart_upload_validates_its_parts() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    // No file part.
    let (body, content_type) = multipart_body("b", &[("chunk_sizes", None, "1000")]);
    let (status, bytes) = app
        .send_raw("POST", "/api/build/upload", Some(&token), Some((body, content_type.as_str())))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{}", String::from_utf8_lossy(&bytes));

    // A file part without a filename.
    let (body, content_type) = multipart_body("b", &[("files", None, "text")]);
    let (status, _) = app
        .send_raw("POST", "/api/build/upload", Some(&token), Some((body, content_type.as_str())))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Invalid chunk sizes.
    let (body, content_type) = multipart_body("b", &[("files", Some("a.txt"), "text"), ("chunk_sizes", None, "0")]);
    let (status, bytes) = app
        .send_raw("POST", "/api/build/upload", Some(&token), Some((body, content_type.as_str())))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{}", String::from_utf8_lossy(&bytes));
    assert!(String::from_utf8_lossy(&bytes).contains("out of range"));

    // Not a multipart body at all.
    let (status, _) = app
        .send_raw(
            "POST",
            "/api/build/upload",
            Some(&token),
            Some((b"{\"documents\":[]}".to_vec(), "application/json")),
        )
        .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Uploads require a token.
    let (body, content_type) = multipart_body("b", &[("files", Some("a.txt"), "text")]);
    let (status, _) = app
        .send_raw("POST", "/api/build/upload", None, Some((body, content_type.as_str())))
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn multipart_upload_rejects_non_text_content() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    let mut body = Vec::new();
    body.extend_from_slice(b"--b\r\nContent-Disposition: form-data; name=\"files\"; filename=\"binary.bin\"\r\n\r\n");
    body.extend_from_slice(&[0xff, 0xfe, 0x00, 0x80]);
    body.extend_from_slice(b"\r\n--b--\r\n");
    let (status, bytes) = app
        .send_raw(
            "POST",
            "/api/build/upload",
            Some(&token),
            Some((body, "multipart/form-data; boundary=b")),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{}", String::from_utf8_lossy(&bytes));
    assert!(String::from_utf8_lossy(&bytes).contains("UTF-8"));
}

#[tokio::test]
async fn document_names_cannot_escape_the_tenant_directory() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "../../etc/passwd", "text": "x" }] }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // The path is stripped to a plain name; no file is written outside the tenant data.
    assert_eq!(response["detail"]["documents"][0]["doc_id"], "passwd");
    let (_, stats) = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(stats["files"], json!(["passwd"]));
}

#[tokio::test]
async fn corpus_stats_are_empty_before_any_build() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;

    let (status, stats) = app.get("/api/corpus/stats", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{stats}");
    assert_eq!(stats["tenant_id"], TestApp::tenant_of(&user));
    assert_eq!(stats["ready"], false);
    assert_eq!(stats["total_chunks"], 0);
    assert_eq!(stats["total_questions"], 0);
    assert_eq!(stats["file_count"], 0);
    assert_eq!(stats["files"], json!([]));
    assert_eq!(stats["bm25_available"], false);
    assert_eq!(stats["sample_questions"], json!([]));

    // Reading statistics must not create a corpus file.
    assert_eq!(app.chunk_count(&TestApp::tenant_of(&user)), None);

    let (_, questions) = app.get("/api/questions", Some(&token)).await;
    assert_eq!(questions, json!({ "questions": [], "total": 0 }));
}

#[tokio::test]
async fn a_build_invalidates_the_answer_cache() {
    let app = TestApp::start(Options {
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("pre_seed", "old corpus text")]);
    // Feat `core_logic.py` never caches no-evidence ("No relevant documents found...") answers;
    // script a real retrieved document so an LLM answer is generated and cached.
    let alice_tenant = TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1);
    app.mock
        .always("qdrant.documents.search", qdrant_points(&[(0.9, doc_payload(&alice_tenant, "pre_seed", "old corpus text"))]));

    let (status, first) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (_, cached) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(cached["cache_hit"], true);

    let (status, _) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "a.md", "text": "the answer is q" }] }),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    // Clear the pre-build scripted vector hits so only the newly built document is retrieved.
    app.mock.always("qdrant.documents.search", qdrant_points(&[]));

    let (_, after) = app.post("/api/query", Some(&token), json!({ "question": "q", "use_bm25": true })).await;
    assert_eq!(after["cache_hit"], false, "the cached answer for the old corpus is gone");
    assert_eq!(doc_ids(&after), ["a.md_size_1000_chunk_0"]);
}

#[tokio::test]
async fn builds_are_rate_limited_per_tenant() {
    let app = TestApp::start(Options {
        build_rate_limit: "2",
        ..Options::default()
    })
    .await;
    let (_, alice) = app.register("alice").await;
    let (_, bob) = app.register("bob").await;
    let body = json!({ "documents": [{ "name": "a.md", "text": "x" }] });

    for _ in 0..2 {
        assert_eq!(app.post("/api/build", Some(&alice), body.clone()).await.0, StatusCode::OK);
    }
    let (status, response) = app.post("/api/build", Some(&alice), body.clone()).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{response}");
    assert_eq!(app.post("/api/build", Some(&bob), body).await.0, StatusCode::OK);
}

#[tokio::test]
async fn embeddings_are_batched_for_large_documents() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.mock.always("embeddings", embeddings_reply(4));

    // PR #2 chunk size 100 (minimum allowed). Build text of 80 distinct paragraphs (~100 chars
    // each, separated by newlines) so chunking produces >= 70 distinct chunk texts and
    // embedding requests are split into batches of at most the default batch size (64).
    let text: String = (0..80u32)
        .map(|index| format!("block{:03} {}", index, "内容段落测试。".repeat(11)))
        .collect::<Vec<_>>()
        .join("\n");
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "big.md", "text": text }], "chunk_sizes": "100" }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let total = response["detail"]["total_documents"].as_u64().unwrap() as usize;
    assert!(total > 64, "expected more than one embedding batch, got {total}");
    let expected_batches = total.div_ceil(64);
    assert_eq!(app.mock.count("embeddings"), expected_batches);
    let mut sent_lengths: Vec<usize> = app
        .mock
        .requests("embeddings")
        .iter()
        .flat_map(|r| {
            r.body["input"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().chars().count())
                .collect::<Vec<_>>()
        })
        .collect();
    let mut expected_texts: Vec<usize> = byrag_rag::chunking::chunk_text(&text, 100)
        .iter()
        .map(|s| s.chars().count())
        .collect();
    sent_lengths.sort();
    expected_texts.sort();
    assert_eq!(sent_lengths, expected_texts);
    for r in app.mock.requests("embeddings") {
        assert!(r.body["input"].as_array().unwrap().len() <= 64);
    }
    let request = app.mock.last("embeddings").expect("embedding request");
    assert_eq!(request.body["model"], "mock-embedding-model");
}

#[tokio::test]
async fn identical_chunks_are_embedded_once_but_all_indexed() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    // Four chunks, but only two distinct texts (three of 100 x's and one of 30,
    // because of the 10-character overlap), so the embedding service is asked
    // for two inputs.
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({ "documents": [{ "name": "same.md", "text": "x".repeat(300) }], "chunk_sizes": "100" }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["detail"]["total_documents"], 4);
    let request = app.mock.last("embeddings").expect("embedding request");
    let inputs = request.body["input"].as_array().expect("inputs");
    assert_eq!(inputs.len(), 2);
    let lengths: Vec<usize> = inputs
        .iter()
        .map(|input| input.as_str().unwrap().chars().count())
        .collect();
    assert_eq!(lengths, [100, 30]);
    // Every chunk is still stored and indexed.
    assert_eq!(upserted_payloads(&app, "documents").len(), 4);
}

#[tokio::test]
async fn build_upserts_chunks_and_questions_with_put_in_batches() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    // Generate many distinct chunks (>64) at the PR #2 minimum chunk size 100.
    let text: String = (0..80u32)
        .map(|index| format!("seg{:03} {}", index, "测试文本内容。".repeat(24)))
        .collect::<Vec<_>>()
        .join("\n");
    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({
                "documents": [{ "name": "many.md", "text": text }],
                "chunk_sizes": "100",
                "generate_questions": false
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let total = response["detail"]["total_documents"].as_u64().unwrap();
    assert!(total > 64, "expected more than one upsert batch, got {total} chunks");
    let total = total as usize;

    let upserts = upserts(&app, "documents");
    let batch_sizes: Vec<usize> = upserts
        .iter()
        .map(|request| {
            assert_eq!(request.method, "PUT", "upsert must be a PUT");
            assert_eq!(request.path, "/qdrant/collections/byrag_documents/points");
            assert_eq!(request.query.as_deref(), Some("wait=true"));
            assert_eq!(request.body.as_object().map(|object| object.len()), Some(1));
            assert!(request.body.get("ids").is_none());
            request.body["points"].as_array().expect("points").len()
        })
        .collect();
    let expected_batches = total.div_ceil(64);
    assert_eq!(batch_sizes.len(), expected_batches, "{batch_sizes:?}");
    assert!(batch_sizes[..expected_batches - 1].iter().all(|&size| size == 64), "{batch_sizes:?}");
    assert_eq!(batch_sizes.iter().sum::<usize>(), total);

    assert_eq!(app.mock.count("qdrant.documents.batch_update"), 0);
}

#[tokio::test]
async fn build_question_upserts_use_put() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.mock.always(
        "llm.responses",
        responses_reply("What is question one?\nWhat is question two?"),
    );

    let (status, response) = app
        .post(
            "/api/build",
            Some(&token),
            json!({
                "documents": [{ "name": "q.md", "text": "Some text to generate questions from." }],
                "generate_questions": true
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");

    let question_upserts = upserts(&app, "questions");
    assert!(!question_upserts.is_empty(), "questions were upserted");
    for request in &question_upserts {
        assert_eq!(request.method, "PUT");
        assert_eq!(request.path, "/qdrant/collections/byrag_questions/points");
        assert_eq!(request.query.as_deref(), Some("wait=true"));
        assert!(request.body.get("points").is_some());
        assert!(request.body.get("ids").is_none());
    }
    assert_eq!(app.mock.count("qdrant.questions.batch_update"), 0);
}
