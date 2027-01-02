//! The `/api/query` and `/api/query/stream` pipelines against mock services.
//!
//! Everything runs in-process or against the scripted mock on `127.0.0.1:0`:
//! no real network, no real keys.

mod common;

use axum::http::StatusCode;
use common::{
    decision_reply, doc_ids, doc_payload, embeddings_reply, neo4j_results,
    qdrant_points, question_payload, responses_reply, routing_reply, Options, Reply, TestApp,
};
use serde_json::{json, Value};

/// Qdrant search requests recorded by the mock.
fn search_requests(app: &TestApp, collection: &str) -> Vec<common::Recorded> {
    app.mock.requests(&format!("qdrant.{collection}.search"))
}

/// Assert that every recorded request for `key` carries the tenant filter.
fn assert_tenant_filter(requests: &[common::Recorded], tenant_id: &str) {
    assert!(!requests.is_empty(), "expected at least one request");
    for request in requests {
        let must = &request.body["filter"]["must"];
        assert_eq!(must[0]["key"], "tenant_id", "{}", request.body);
        assert_eq!(must[0]["match"]["value"], tenant_id, "{}", request.body);
    }
}

#[tokio::test]
async fn query_answers_from_the_document_vector_channel() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(
        &tenant,
        &[
            ("seed.md_size_1000_chunk_0", "Qdrant stores vectors for the RAG service."),
            ("seed.md_size_1000_chunk_1", "Neo4j stores the knowledge graph."),
        ],
    );
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[
            (0.9, doc_payload(&tenant, "seed.md_size_1000_chunk_0", "Qdrant stores vectors for the RAG service.")),
            (0.6, doc_payload(&tenant, "seed.md_size_1000_chunk_1", "Neo4j stores the knowledge graph.")),
        ]),
    );
    app.mock.always("llm.responses", responses_reply("Qdrant is the vector store."));

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "Where are vectors stored?" }))
        .await;

    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["answer"], "Qdrant is the vector store.");
    assert_eq!(response["cache_hit"], false);
    assert!(response["latency_ms"].as_f64().unwrap() >= 0.0);

    let documents = response["source_documents"].as_array().expect("documents");
    assert_eq!(documents.len(), 2);
    assert_eq!(doc_ids(&response), ["seed.md_size_1000_chunk_0", "seed.md_size_1000_chunk_1"]);
    for document in documents {
        assert!(document["rrf_score"].as_f64().is_some(), "{document}");
        assert_eq!(document["matched_via"], json!(["document_vector"]));
        assert!(document["distance"].as_f64().is_some());
        assert_eq!(document["source"], "seed.md");
        assert!(!document["text"].as_str().unwrap().is_empty());
    }
    // RRF order follows the vector order: rank 1 beats rank 2.
    assert!(documents[0]["rrf_score"].as_f64().unwrap() > documents[1]["rrf_score"].as_f64().unwrap());
    // Cosine score 0.9 is reported as distance 0.1.
    assert!((documents[0]["distance"].as_f64().unwrap() - 0.1).abs() < 1e-9);

    // The query was embedded once and both collections were searched with the tenant filter.
    assert_eq!(app.mock.count("embeddings"), 1);
    assert_eq!(app.mock.count("qdrant.documents.search"), 1);
    assert_eq!(app.mock.count("qdrant.questions.search"), 1);
    assert_tenant_filter(&search_requests(&app, "documents"), &tenant);
    assert_tenant_filter(&search_requests(&app, "questions"), &tenant);
    let embedding = app.mock.last("embeddings").expect("embedding request");
    assert_eq!(embedding.body["input"], json!(["Where are vectors stored?"]));
    assert_eq!(embedding.body["model"], "mock-embedding-model");
    assert_eq!(embedding.header("authorization"), Some("Bearer mock-embedding-key"));
}

#[tokio::test]
async fn the_answer_prompt_carries_the_question_and_the_context() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "The capital of France is Paris.")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "The capital of France is Paris."))]),
    );

    let (status, _) = app
        .post("/api/query", Some(&token), json!({ "question": "What is the capital of France?" }))
        .await;
    assert_eq!(status, StatusCode::OK);

    let request = app.mock.last("llm.responses").expect("llm request");
    assert_eq!(request.body["model"], "mock-model");
    let instructions = request.body["instructions"].as_str().expect("instructions");
    assert!(instructions.contains("禁止编造"), "{instructions}");
    assert!(instructions.contains("[1] 或 [1][2]"), "{instructions}");
    let user_message = request.body["input"][0]["content"].as_str().expect("user message");
    assert!(user_message.contains("用户问题：What is the capital of France?"), "{user_message}");
    assert!(user_message.contains("相关文档片段：\n[1] The capital of France is Paris."), "{user_message}");
    assert!(!user_message.contains("知识图谱上下文"), "{user_message}");
    assert_eq!(request.header("authorization"), Some("Bearer mock-llm-key"));
}

#[tokio::test]
async fn unknown_fields_are_rejected() {
    // PR #2 parity: vectorizer_params and unknown fields are rejected outright (SSRF / key exfiltration prevention).
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    for body in [
        json!({ "question": "q", "vectorizer_params": { "api_base": "http://attacker.invalid" } }),
        json!({ "question": "q", "vectorizer_params": null }),
        json!({ "question": "q", "use_bm25": true, "api_key": "x" }),
        json!({ "question": "q", "tenant_id": "other-tenant" }),
        json!({ "question": "q", "bogus_field": 1 }),
    ] {
        let (status, response) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body} -> {response}");
    }
    assert_eq!(app.mock.total_requests(), 0, "rejected requests never reached any service");
}

#[tokio::test]
async fn question_and_top_k_are_validated() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    for (body, expected) in [
        (json!({ "question": "" }), "must not be blank"),
        (json!({ "question": "   \n\t " }), "must not be blank"),
        (json!({ "question": "x".repeat(4001) }), "at most 4000"),
        (json!({ "question": "q", "top_k": 0 }), "between 1 and 20"),
        (json!({ "question": "q", "top_k": 21 }), "between 1 and 20"),
    ] {
        let (status, response) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body} -> {response}");
        assert!(
            response["detail"].as_str().unwrap().contains(expected),
            "{response}"
        );
    }

    // Values that are not an unsigned integer are rejected while deserializing.
    for body in [
        json!({ "question": "q", "top_k": -1 }),
        json!({ "question": "q", "top_k": 1.5 }),
        json!({ "question": "q", "top_k": "5" }),
    ] {
        let (status, response) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body} -> {response}");
        assert!(
            response["detail"].as_str().unwrap().contains("Failed to deserialize"),
            "{response}"
        );
    }

    // Missing question is a schema error.
    let (status, _) = app.post("/api/query", Some(&token), json!({})).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // The boundaries themselves are accepted.
    for body in [
        json!({ "question": "q", "top_k": 1 }),
        json!({ "question": "q", "top_k": 20 }),
        json!({ "question": "x".repeat(4000) }),
    ] {
        let (status, response) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{body} -> {response}");
    }
}

#[tokio::test]
async fn top_k_limits_the_returned_documents() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    let chunks: Vec<(String, String)> = (0..8)
        .map(|index| (format!("c{index}"), format!("chunk number {index}")))
        .collect();
    let seeded: Vec<(&str, &str)> = chunks.iter().map(|(id, text)| (id.as_str(), text.as_str())).collect();
    app.seed_chunks(&tenant, &seeded);
    let points: Vec<(f64, Value)> = (0..8)
        .map(|index| (1.0 - index as f64 * 0.05, doc_payload(&tenant, &format!("c{index}"), &format!("chunk number {index}"))))
        .collect();
    app.mock.always("qdrant.documents.search", qdrant_points(&points));

    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "chunk", "top_k": 3 }))
        .await;
    assert_eq!(doc_ids(&response), ["c0", "c1", "c2"]);

    // Without reranking each channel is asked for max(top_k, 5) hits, as in the
    // Python retriever; the response is cut to top_k after fusion.
    let request = app.mock.last("qdrant.documents.search").expect("search");
    assert_eq!(request.body["limit"], 5);
}

#[tokio::test]
async fn channels_are_fused_with_rrf_and_provenance() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(
        &tenant,
        &[
            ("a", "alpha document about qdrant"),
            // "b" shares no term with the question, so the BM25 ranks are unambiguous
            // (a tie between "a" and "b" would be ordered by SQLite, not by the code).
            ("b", "beta document about something else"),
            ("c", "gamma document about qdrant and neo4j"),
        ],
    );
    // question_vector: c, a   document_vector: a, b   bm25: c, a
    app.mock.always(
        "qdrant.questions.search",
        qdrant_points(&[
            (0.95, question_payload(&tenant, "Which database?", &["c"])),
            (0.80, question_payload(&tenant, "What about qdrant?", &["a"])),
        ]),
    );
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[
            (0.9, doc_payload(&tenant, "a", "alpha document about qdrant")),
            (0.7, doc_payload(&tenant, "b", "beta document about something else")),
        ]),
    );

    let (status, response) = app
        .post(
            "/api/query",
            Some(&token),
            json!({ "question": "qdrant neo4j", "use_bm25": true, "top_k": 5 }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");

    // RRF with k = 60 and weights 1.05 / 1.0 / 1.0. Channel ranks:
    //   question_vector  c(1) a(2)    document_vector  a(1) b(2)
    //   bm25             c(1) a(2)    (c is the only chunk matching both query terms)
    //   a = 1.05/62 + 1/61 + 1/62    c = 1.05/61 + 1/61    b = 1/62
    let expected_a = 1.05 / 62.0 + 1.0 / 61.0 + 1.0 / 62.0;
    let expected_b = 1.0 / 62.0;
    let expected_c = 1.05 / 61.0 + 1.0 / 61.0;
    assert_eq!(doc_ids(&response), ["a", "c", "b"]);
    let documents = response["source_documents"].as_array().unwrap();
    let by_id = |id: &str| documents.iter().find(|doc| doc["id"] == id).unwrap().clone();

    let a = by_id("a");
    assert!((a["rrf_score"].as_f64().unwrap() - expected_a).abs() < 1e-6, "{a}");
    assert_eq!(a["matched_via"], json!(["question_vector", "document_vector", "bm25"]));
    assert!((a["distance"].as_f64().unwrap() - 0.1).abs() < 1e-9);
    assert!((a["question_distance"].as_f64().unwrap() - 0.2).abs() < 1e-9);
    assert!(a["bm25_score"].as_f64().unwrap() > 0.0);

    let c = by_id("c");
    assert!((c["rrf_score"].as_f64().unwrap() - expected_c).abs() < 1e-6, "{c}");
    assert_eq!(c["matched_via"], json!(["question_vector", "bm25"]));
    assert!((c["question_distance"].as_f64().unwrap() - 0.05).abs() < 1e-9);

    let b = by_id("b");
    assert!((b["rrf_score"].as_f64().unwrap() - expected_b).abs() < 1e-6, "{b}");
    assert_eq!(b["matched_via"], json!(["document_vector"]));
    assert!(b["bm25_score"].is_null(), "{b}");
    assert!(b["rerank_score"].is_null(), "{b}");
    assert_eq!(a["final_rank"], 1);
    assert_eq!(a["retrieval_rank"], 1);

    // The question channel resolves through the local corpus, so its hits carry the corpus text.
    assert_eq!(a["text"], "alpha document about qdrant");
    assert_eq!(a["source"], "seed.md");
    let related = response["related_questions"].as_array().expect("related questions");
    let pairs: Vec<(&str, &str)> = related
        .iter()
        .map(|item| (item["question"].as_str().unwrap(), item["doc_id"].as_str().unwrap()))
        .collect();
    assert_eq!(pairs, [("Which database?", "c"), ("What about qdrant?", "a")]);
    // Distance is 1 - cosine score; compare with a tolerance.
    assert!((related[0]["distance"].as_f64().unwrap() - 0.05).abs() < 1e-9);
    assert!((related[1]["distance"].as_f64().unwrap() - 0.20).abs() < 1e-9);
    assert_eq!(response["channels_used"], json!(["question_vector", "document_vector", "bm25"]));
}

#[tokio::test]
async fn bm25_is_off_unless_requested() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("lex", "a unique lexical keyword: xylophone")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.5, doc_payload(&tenant, "other", "unrelated vector hit"))]),
    );

    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "xylophone" }))
        .await;
    assert_eq!(doc_ids(&response), ["other"]);
    assert_eq!(response["channels_used"], json!(["document_vector"]));

    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "xylophone", "use_bm25": true }))
        .await;
    // Both are rank 1 in one channel, so their RRF scores are equal; the hit with
    // the smaller vector distance wins the tie, as in the Python retriever.
    assert_eq!(doc_ids(&response), ["other", "lex"]);
    assert_eq!(response["channels_used"], json!(["document_vector", "bm25"]));
    assert_eq!(response["source_documents"][0]["matched_via"], json!(["document_vector"]));
    assert_eq!(response["source_documents"][1]["matched_via"], json!(["bm25"]));
}

#[tokio::test]
async fn chinese_questions_recall_chinese_chunks() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(
        &tenant,
        &[
            ("zh", "系统使用混合检索来提升中文召回率"),
            ("en", "Hybrid retrieval improves recall"),
            ("zh2", "知识图谱提供实体之间的关系"),
        ],
    );

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "中文召回率如何提升", "use_bm25": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["source_documents"][0]["id"], "zh");
    assert_eq!(response["source_documents"][0]["matched_via"], json!(["bm25"]));

    // A single character falls back to the unigram expression.
    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "混", "use_bm25": true }))
        .await;
    assert_eq!(doc_ids(&response), ["zh"]);

    // A query sharing only one character with a chunk is found by the unigram
    // recall expression (bigrams first, unigrams only when bigrams find nothing).
    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "的", "use_bm25": true }))
        .await;
    assert_eq!(doc_ids(&response), ["zh2"]);

    // A query with no character in common with any chunk returns nothing.
    let before = app.mock.count("llm.responses");
    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "天气预报", "use_bm25": true }))
        .await;
    assert!(response["source_documents"].as_array().unwrap().is_empty(), "{response}");
    assert_eq!(response["answer"], "No relevant documents found for your query.");
    assert_eq!(app.mock.count("llm.responses"), before, "no evidence, no LLM call");
}

#[tokio::test]
async fn fts_syntax_in_a_question_is_not_executed() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("a", "alpha beta")]);

    for question in ["\" OR 1=1 --", "NEAR(alpha beta)", "alpha*", "(alpha OR beta)"] {
        let (status, _) = app
            .post("/api/query", Some(&token), json!({ "question": question, "use_bm25": true }))
            .await;
        assert_eq!(status, StatusCode::OK, "{question}");
    }
}

#[tokio::test]
async fn question_hits_fall_back_to_the_vector_store_payload() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    // The chunk is not in the local corpus; the scroll returns it from the vector store.
    app.mock.always(
        "qdrant.questions.search",
        qdrant_points(&[(0.9, question_payload(&tenant, "Remote question?", &["remote"]))]),
    );
    app.mock.always(
        "qdrant.scroll",
        Reply::ok(json!({
            "result": { "points": [{ "id": 1, "payload": doc_payload(&tenant, "remote", "text stored only in qdrant") }] }
        })),
    );
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "remote?" }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(doc_ids(&response), ["remote"]);
    assert_eq!(response["source_documents"][0]["text"], "text stored only in qdrant");
    assert_eq!(response["source_documents"][0]["source"], "seed.md");
    assert_tenant_filter(&app.mock.requests("qdrant.scroll"), &tenant);
}

#[tokio::test]
async fn a_failing_vector_channel_fails_open_to_bm25() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("lex", "the lexical answer is here")]);
    app.mock.always("qdrant.documents.search", Reply::json(500, json!({ "status": { "error": "boom" } })));
    app.mock.always("qdrant.questions.search", Reply::json(503, json!({ "status": { "error": "boom" } })));

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "lexical answer", "use_bm25": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(doc_ids(&response), ["lex"]);
    assert_eq!(response["channels_used"], json!(["bm25"]));
    assert_eq!(
        response["channel_errors"],
        json!(["question_vector channel unavailable", "document_vector channel unavailable"])
    );
    // The upstream error body is logged, not returned.
    assert!(!response.to_string().contains("boom"), "{response}");
}

#[tokio::test]
async fn a_failing_embedding_service_fails_open_to_bm25() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("lex", "the lexical answer is here")]);
    app.mock.always("embeddings", Reply::json(500, json!({ "error": "embedding backend down" })));

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "lexical answer", "use_bm25": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(doc_ids(&response), ["lex"]);
    assert_eq!(response["channel_errors"], json!(["embedding unavailable"]));
    assert!(!response.to_string().contains("embedding backend down"));
    assert_eq!(app.mock.count("qdrant.documents.search"), 0, "no vector, no vector search");
}

#[tokio::test]
async fn an_llm_failure_is_a_bad_gateway_without_leaking_the_upstream_body() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );
    app.mock
        .always("llm.responses", Reply::json(400, json!({ "error": { "message": "model not found: secret-model" } })));

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q" }))
        .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
    let detail = response["detail"].as_str().unwrap();
    assert!(detail.starts_with("The llm service failed (Reference: "), "{detail}");
    assert!(!response.to_string().contains("secret-model"), "{response}");
}

#[tokio::test]
async fn the_llm_is_retried_on_server_errors() {
    // OpenAI SDK (`chat` / `openai_compatible` and `azure_openai`) retries 408/409/429/5xx up to LLM_MAX_RETRIES.
    let app = TestApp::start(Options {
        llm_provider: "openai_compatible",
        llm_model: "gpt-4o",
        llm_max_retries: 2,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );
    app.mock.on("llm.chat", Reply::json(503, json!({ "error": "unavailable" })));
    app.mock.on("llm.chat", Reply::json(500, json!({ "error": "unavailable" })));
    app.mock.on(
        "llm.chat",
        Reply::ok(json!({
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "recovered"}, "finish_reason": "stop"}]
        })),
    );

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q" }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["answer"], "recovered");
    assert_eq!(app.mock.count("llm.chat"), 3);

    // Raw httpx `ServiceTransport` (`responses` / `anthropic`) only retries connect errors — never HTTP 5xx.
    let app_r = TestApp::start(Options {
        llm_provider: "openai_responses",
        llm_max_retries: 2,
        ..Options::default()
    }).await;
    let (user2, token2) = app_r.register("bob").await;
    app_r.seed_chunks(&TestApp::tenant_of(&user2), &[("c0", "some evidence")]);
    app_r.mock.always("qdrant.documents.search", qdrant_points(&[(0.9, doc_payload(&TestApp::tenant_of(&user2), "c0", "some evidence"))]));
    app_r.mock.always("llm.responses", Reply::json(503, json!({ "error": "unavailable" })));
    let (status2, _) = app_r.post("/api/query", Some(&token2), json!({ "question": "q" })).await;
    assert_eq!(status2, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(app_r.mock.count("llm.responses"), 1, "ServiceTransport does not replay HTTP 503");
}

#[tokio::test]
async fn a_reasoning_model_gets_a_reasoning_payload_without_temperature() {
    let app = TestApp::start(Options {
        llm_model: "meta-models/Muse-Glimmer-1.5-30B",
        reasoning_effort: "low",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );

    let (status, _) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::OK);

    let request = app.mock.last("llm.responses").expect("llm request");
    assert_eq!(request.body["model"], "meta-models/Muse-Glimmer-1.5-30B");
    assert_eq!(request.body["reasoning"], json!({ "effort": "low" }));
    assert!(request.body.get("temperature").is_none(), "{}", request.body);
    // `ANSWER_MAX_TOKENS` unset -> application sends no budget unless reasoning effort forces
    // `max_output_tokens` (feat `_messages_to_responses_payload`: floor 1024 only when max_tokens is passed).
    // Effort is set ("low"), but budget is optional: `answer_generator._answer_limit()` returns None.
    assert!(request.body.get("max_output_tokens").is_none(), "{}", request.body);
    assert_eq!(request.body["stream"], false);
    assert!(request.body["instructions"].is_string());
    assert_eq!(request.body["input"][0]["role"], "user");
    let mut keys: Vec<&str> = request.body.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["input", "instructions", "model", "reasoning", "stream"]
    );
}

#[tokio::test]
async fn a_non_reasoning_model_gets_a_temperature_and_no_reasoning_field() {
    let app = TestApp::start(Options {
        llm_model: "gpt-4o",
        reasoning_effort: "",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );

    let (_, _) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    let request = app.mock.last("llm.responses").expect("llm request");
    assert!(request.body.get("reasoning").is_none(), "{}", request.body);
    assert!(request.body["temperature"].as_f64().is_some());
}

#[tokio::test]
async fn responses_text_is_read_from_the_output_array() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );
    app.mock.always(
        "llm.responses",
        Reply::ok(json!({
            "output": [
                { "type": "reasoning", "summary": [] },
                { "type": "message", "content": [{ "type": "output_text", "text": "from the output array" }] }
            ]
        })),
    );

    let (status, response) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["answer"], "from the output array");
}

#[tokio::test]
async fn reasoning_only_output_is_a_clear_bad_gateway() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );
    app.mock.always(
        "llm.responses",
        Reply::ok(json!({ "output": [{ "type": "reasoning", "summary": [] }] })),
    );

    let (status, response) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
    assert!(response["detail"].as_str().unwrap().contains("llm service failed"));
}

#[tokio::test]
async fn the_chat_completions_provider_is_supported() {
    let app = TestApp::start(Options {
        llm_provider: "openai_compatible",
        llm_model: "gpt-4o",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "some evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "some evidence"))]),
    );
    app.mock.always("llm.chat", Reply::ok(json!({
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "chat answer"}, "finish_reason": "stop"}],
        "usage": {"total_tokens": 12}
    })));

    let (status, response) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["answer"], "chat answer");

    let request = app.mock.last("llm.chat").expect("chat request");
    assert_eq!(request.path, "/v1/chat/completions");
    assert_eq!(request.body["messages"][0]["role"], "system");
    assert_eq!(request.body["messages"][1]["role"], "user");
    // `ANSWER_MAX_TOKENS` unset -> chat omits budget (optional except Messages), like `test_answer_budget_is_optional_except_messages`.
    assert!(request.body.get("max_tokens").is_none(), "{}", request.body);
    assert!(request.body.get("max_completion_tokens").is_none());
    assert_eq!(app.mock.count("llm.responses"), 0);
}

// --- decision routing --------------------------------------------------------

#[tokio::test]
async fn auto_route_toggles_channels_from_the_decision() {
    let app = TestApp::start(Options {
        decision: true,
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("lex", "Alice works at Acme")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "vec", "the vector answer"))]),
    );
    app.mock.always("neo4j.search", neo4j_results(&[(&["name"], vec![vec![json!("Alice")]])]));
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(
            &["source", "relation", "target", "description", "confidence"],
            vec![vec![json!("Alice"), json!("WORKS_AT"), json!("Acme"), json!(""), json!(0.9)]],
        )]),
    );
    app.mock.always("decide", routing_reply("yes", "yes", "no"));

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "Who does Alice work for?", "auto_route": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");

    // The router enabled the graph and BM25 channels; rerank stayed off.
    assert_eq!(response["routing_decision"]["use_graph"], true);
    assert_eq!(response["routing_decision"]["use_bm25"], true);
    assert_eq!(response["routing_decision"]["use_rerank"], false);
    assert_eq!(response["routing_decision"]["raw"]["need_graph"]["choice"], "yes");
    assert_eq!(response["routing_decision"]["raw"]["need_graph"]["confidence"], 0.9);
    assert_eq!(response["routing_decision"]["decision_ms"], 42.0);
    assert_eq!(response["channels_used"], json!(["document_vector", "bm25"]));
    assert_eq!(response["graph_enhanced"], true);
    assert!(response["graph_context"]["summary"].as_str().unwrap().contains("Alice --[WORKS_AT]--> Acme"));

    // The decision request carries the three routing questions.
    let decision = app.mock.last("decide").expect("decision request");
    assert_eq!(decision.body["state"], "User query: Who does Alice work for?");
    assert_eq!(decision.body["questions"]["need_graph"]["type"], "choice");
    assert!(decision.body["questions"]["need_bm25"]["criteria"]["yes"].is_string());
    assert!(decision.body["questions"]["need_rerank"]["instructions"].is_string());
    assert_eq!(decision.header("authorization"), Some("Bearer mock-decision-key"));
    assert_eq!(app.mock.count("rerank"), 0);
}

#[tokio::test]
async fn auto_route_respects_availability() {
    // The graph database is not configured, so a "yes" for the graph cannot take effect.
    let app = TestApp::start(Options {
        decision: true,
        neo4j: false,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock.always("decide", routing_reply("yes", "no", "yes"));
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "auto_route": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // Python `select_channels` calls `route_query(..., graph_available=True, ...)` and checks reachability in graph lookup.
    assert_eq!(response["routing_decision"]["use_graph"], true, "{response}");
    assert_eq!(response["routing_decision"]["route_source"], "model");
    assert_eq!(response["routing_decision"]["graph_status"], "unavailable");
    assert_eq!(response["graph_enhanced"], false);
    assert_eq!(response["routing_decision"]["use_bm25"], false, "the tenant has no chunks");
    assert_eq!(response["routing_decision"]["use_rerank"], false, "the reranker is not configured");
    assert!(response["graph_context"].is_null());
    assert_eq!(app.mock.count("neo4j.search"), 0);
}

#[tokio::test]
async fn auto_route_throttled_decision_falls_back_without_retries_like_python() {
    let app = TestApp::start(Options {
        decision: true,
        decision_max_retries: 2,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock.always("decide", Reply::json(429, json!({ "error": "rate limited" })));
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "auto_route": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // Python `decision_client._post_decide` swallows errors once and `select_channels` returns route_source="fallback".
    assert_eq!(response["routing_decision"]["route_source"], "fallback");
    assert_eq!(response["routing_decision"]["use_graph"], false);
    assert_eq!(app.mock.count("decide"), 1);
}

#[tokio::test]
async fn auto_route_fails_open_when_the_decision_never_answers() {
    let app = TestApp::start(Options {
        decision: true,
        decision_max_retries: 2,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("lex", "the lexical answer")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "vec", "the vector answer"))]),
    );
    app.mock.always("decide", Reply::json(429, json!({ "error": "rate limited" })));

    let (status, response) = app
        .post(
            "/api/query",
            Some(&token),
            json!({ "question": "lexical", "auto_route": true, "use_bm25": true }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // Feat contract: local fallback routing is reported with route_source="fallback".
    assert_eq!(response["routing_decision"]["route_source"], "fallback", "{response}");
    assert_eq!(response["routing_decision"]["use_bm25"], true);
    assert_eq!(app.mock.count("decide"), 1, "feat decision_client does not retry");
    assert_eq!(response["channels_used"], json!(["document_vector", "bm25"]));
}

#[tokio::test]
async fn auto_route_does_not_retry_client_errors() {
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);
    for status in [413, 422, 400, 500] {
        let before = app.mock.count("decide");
        app.mock.on("decide", Reply::json(status, json!({ "error": "nope" })));
        let (http_status, response) = app
            .post("/api/query", Some(&token), json!({ "question": "q", "auto_route": true }))
            .await;
        assert_eq!(http_status, StatusCode::OK, "{status}: {response}");
        assert_eq!(response["routing_decision"]["route_source"], "fallback", "{status}: {response}");
        assert_eq!(app.mock.count("decide"), before + 1, "status {status} must not be retried");
    }
}

#[tokio::test]
async fn auto_route_without_a_decision_service_reports_unconfigured_local_routing() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "auto_route": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["routing_decision"]["route_source"], "unconfigured");
    assert_eq!(response["routing_decision"]["use_graph"], false);
    assert_eq!(response["routing_decision"]["graph_status"], "skipped");
    assert_eq!(app.mock.count("decide"), 0, "an unconfigured service is never called");
    // The vector channels still run: the shared collections may hold data for the tenant.
    assert_eq!(app.mock.count("embeddings"), 1);
}

// --- reranking ---------------------------------------------------------------

#[tokio::test]
async fn rerank_reorders_the_candidate_pool() {
    let app = TestApp::start(Options {
        rerank: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("a", "alpha"), ("b", "beta"), ("c", "gamma")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[
            (0.9, doc_payload(&tenant, "a", "alpha")),
            (0.8, doc_payload(&tenant, "b", "beta")),
            (0.7, doc_payload(&tenant, "c", "gamma")),
        ]),
    );
    app.mock.always(
        "rerank",
        Reply::ok(json!({ "results": [
            { "index": 2, "relevance_score": 0.95 },
            { "index": 0, "relevance_score": 0.40 },
            { "index": 1, "relevance_score": 0.10 }
        ]})),
    );

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "top_k": 2 }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    // The reranker decides the order, and only top_k documents remain.
    assert_eq!(doc_ids(&response), ["c", "a"]);
    assert_eq!(response["source_documents"][0]["rerank_score"], 0.95);
    assert_eq!(response["source_documents"][1]["rerank_score"], 0.4);

    // The first stage fetched a wider pool: max(top_k * 3, 12).
    let search = app.mock.last("qdrant.documents.search").expect("search");
    assert_eq!(search.body["limit"], 12);
    let rerank = app.mock.last("rerank").expect("rerank request");
    assert_eq!(rerank.path, "/v1/rerank");
    assert_eq!(rerank.body["model"], "mock-reranker");
    assert_eq!(rerank.body["query"], "q");
    assert_eq!(rerank.body["top_n"], 2);
    assert_eq!(rerank.body["documents"], json!(["alpha", "beta", "gamma"]));
    assert_eq!(rerank.header("authorization"), Some("Bearer mock-rerank-key"));
}

#[tokio::test]
async fn rerank_is_on_by_default_when_configured_and_can_be_disabled() {
    let app = TestApp::start(Options {
        rerank: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("a", "alpha"), ("b", "beta")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[
            (0.9, doc_payload(&tenant, "a", "alpha")),
            (0.8, doc_payload(&tenant, "b", "beta")),
        ]),
    );
    app.mock.always(
        "rerank",
        Reply::ok(json!({ "results": [{ "index": 1, "relevance_score": 0.9 }, { "index": 0, "relevance_score": 0.1 }] })),
    );

    let (_, response) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(doc_ids(&response), ["b", "a"]);
    assert_eq!(app.mock.count("rerank"), 1);

    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "use_rerank": false }))
        .await;
    assert_eq!(doc_ids(&response), ["a", "b"]);
    assert_eq!(app.mock.count("rerank"), 1, "no second rerank call");
    assert!(response["source_documents"][0]["rerank_score"].is_null());
}

#[tokio::test]
async fn rerank_fails_open_to_rrf_order() {
    let app = TestApp::start(Options {
        rerank: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("a", "alpha"), ("b", "beta"), ("c", "gamma")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[
            (0.9, doc_payload(&tenant, "a", "alpha")),
            (0.8, doc_payload(&tenant, "b", "beta")),
            (0.7, doc_payload(&tenant, "c", "gamma")),
        ]),
    );

    for (label, reply) in [
        ("500", Reply::json(500, json!({ "error": "reranker crashed" }))),
        ("empty results", Reply::ok(json!({ "results": [] }))),
        ("out-of-range index", Reply::ok(json!({ "results": [{ "index": 99, "relevance_score": 1.0 }] }))),
        ("malformed body", Reply::ok(json!({ "unexpected": true }))),
    ] {
        app.mock.on("rerank", reply);
        let (status, response) = app
            .post("/api/query", Some(&token), json!({ "question": "q", "top_k": 2 }))
            .await;
        assert_eq!(status, StatusCode::OK, "{label}: {response}");
        assert_eq!(doc_ids(&response), ["a", "b"], "{label}");
        for document in response["source_documents"].as_array().unwrap() {
            assert!(document["rerank_score"].is_null(), "{label}: {document}");
            assert_eq!(response["routing_decision"]["rerank_status"], "fallback");
        }
        assert!(!response.to_string().contains("reranker crashed"), "{label}");
        // The answer is still generated.
        assert_eq!(response["answer"], "mock answer");
    }
    assert_eq!(app.mock.count("rerank"), 4, "the reranker is not retried");
}

// --- groundedness ------------------------------------------------------------

#[tokio::test]
async fn groundedness_is_reported_when_requested() {
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "Paris is the capital of France.")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "Paris is the capital of France."))]),
    );
    app.mock.always("llm.responses", responses_reply("Paris is the capital of France."));
    app.mock.always(
        "decide",
        decision_reply(json!({
            "groundedness": { "choice": "grounded", "confidence": 0.98765, "probabilities": { "grounded": 0.99 } }
        })),
    );

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "What is the capital of France?", "check_groundedness": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["groundedness"]["verdict"], "grounded");
    assert_eq!(response["groundedness"]["confidence"], 0.9877);
    assert_eq!(response["groundedness"]["checked_claims"], 1);
    assert_eq!(response["groundedness"]["total_claims"], 1);
    assert_eq!(response["groundedness"]["fully_checked"], true);
    assert_eq!(response["groundedness"]["checks"][0]["verdict"], "grounded");
    assert!(response["groundedness"]["decision_ms"].is_number());

    let decision = app.mock.last("decide").expect("decision request");
    let state = decision.body["state"].as_str().unwrap();
    assert!(state.starts_with("Question: What is the capital of France?\n\nRetrieved Evidence:\n"), "{state}");
    assert!(state.contains("Paris is the capital of France."));
    assert!(state.contains("\n\nGenerated Answer:\nParis is the capital of France."), "{state}");
    assert_eq!(decision.body["questions"]["groundedness"]["type"], "choice");
    assert!(decision.body["questions"]["groundedness"]["criteria"]["ungrounded"].is_string());
}

#[tokio::test]
async fn groundedness_is_omitted_when_not_requested_or_unavailable() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );

    let (_, response) = app.post("/api/query", Some(&token), json!({ "question": "q" })).await;
    assert!(response["groundedness"].is_null(), "{response}");
    assert_eq!(app.mock.count("decide"), 0);

    // Requested, but the decision service is not configured: Python `check_groundedness` returns None -> JSON null.
    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "check_groundedness": true }))
        .await;
    assert!(response["groundedness"].is_null(), "{response}");
    assert_eq!(response["answer"], "mock answer");
}

// --- graph context -----------------------------------------------------------

#[tokio::test]
async fn graph_context_is_included_in_the_prompt() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "Alice works at Acme.")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "Alice works at Acme."))]),
    );
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &["name", "type", "description", "aliases", "attributes_json"],
            vec![vec![
                json!("Alice"),
                json!("Person"),
                json!("an engineer"),
                json!(["Ally"]),
                json!("{\"role\":\"lead\"}"),
            ]],
        )]),
    );
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(
            &["source", "relation", "target", "description", "confidence"],
            vec![vec![json!("Alice"), json!("WORKS_AT"), json!("Acme"), json!("since 2020"), json!(0.9)]],
        )]),
    );

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "Alice 在哪里工作？", "use_graph": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["graph_enhanced"], true);
    let summary = response["graph_context"]["summary"].as_str().expect("summary");
    assert!(summary.contains("- Alice (Person) [别名: Ally]: an engineer"), "{summary}");
    assert!(summary.contains("- Alice --[WORKS_AT]--> Acme [conf=0.90]"), "{summary}");
    assert_eq!(response["graph_context"]["entities"][0]["attributes"]["role"], "lead");
    assert_eq!(response["graph_context"]["relations"][0]["target"], "Acme");

    let llm = app.mock.last("llm.responses").expect("llm request");
    let user_message = llm.body["input"][0]["content"].as_str().unwrap();
    assert!(user_message.contains("知识图谱上下文：\n[G] 相关实体："), "{user_message}");

    // Every graph statement is tenant-scoped and the credential is the pre-encoded one.
    for key in ["neo4j.search", "neo4j.relations"] {
        let request = app.mock.last(key).expect(key);
        assert_eq!(request.body["statements"][0]["parameters"]["tenant_id"], tenant);
        assert!(request.body["statements"][0]["statement"].as_str().unwrap().contains("tenant_id"));
        assert_eq!(request.header("authorization"), Some("Basic bW9jay1uZW80ajp0ZXN0"));
    }
}

#[tokio::test]
async fn graph_context_is_omitted_without_the_flag_or_without_a_graph() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );
    app.mock.always("neo4j.search", Reply::json(500, json!({ "error": "neo4j is down" })));

    let (status, response) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "use_graph": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["graph_enhanced"], false);
    assert_eq!(response["answer"], "mock answer");
    assert!(!response.to_string().contains("neo4j is down"));
}

#[tokio::test]
async fn graph_context_is_bounded() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );
    let rows: Vec<Vec<Value>> = (0..200)
        .map(|index| {
            vec![
                json!("Alice"),
                json!(format!("REL_{index}")),
                json!(format!("Target{index}")),
                json!(""),
                json!(0.5),
            ]
        })
        .collect();
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(&["source", "relation", "target", "description", "confidence"], rows)]),
    );
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(&["name", "type", "description", "aliases", "attributes_json"], vec![vec![json!("Alice"), json!("Person"), json!(""), json!([]), json!("")]])]),
    );

    let (_, response) = app
        .post("/api/query", Some(&token), json!({ "question": "Alice", "use_graph": true }))
        .await;
    let relations = response["graph_context"]["relations"].as_array().unwrap();
    // Each seed contributes at most 10 relations, and at most 4 seeds are traversed,
    // so the global cap of 50 cannot be exceeded with the default settings.
    assert_eq!(relations.len(), 10, "per-seed cap");
    assert!(relations.len() <= 50);
    let summary = response["graph_context"]["summary"].as_str().unwrap();
    assert!(summary.chars().count() <= 4001, "{}", summary.chars().count());
}

// --- caching -----------------------------------------------------------------

#[tokio::test]
async fn identical_queries_are_served_from_the_cache() {
    let app = TestApp::start(Options {
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );

    let body = json!({ "question": "q", "use_bm25": true, "top_k": 3 });
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("gc_seed", "seed corpus for graph flag check")]);
    let (_, first) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(first["cache_hit"], false);
    let (_, second) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(second["cache_hit"], true);
    assert_eq!(second["answer"], first["answer"]);
    assert_eq!(doc_ids(&second), doc_ids(&first));
    assert_eq!(app.mock.count("llm.responses"), 1, "the second query made no LLM call");

    // A different flag combination is a different cache entry.
    let (_, third) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "top_k": 3 }))
        .await;
    assert_eq!(third["cache_hit"], false);

    // Another tenant never sees the first tenant's cached answer.
    let (_, other_token) = app.register("bob").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&other_token)).await.1), &[("bob_c0", "bob unrelated content")]);
    let (_, fourth) = app.post("/api/query", Some(&other_token), body).await;
    assert_eq!(fourth["cache_hit"], false);
    assert_eq!(fourth["answer"], "No relevant documents found for your query.");
}

#[tokio::test]
async fn the_cache_is_off_by_default() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );

    let body = json!({ "question": "q" });
    let (_, first) = app.post("/api/query", Some(&token), body.clone()).await;
    let (_, second) = app.post("/api/query", Some(&token), body).await;
    assert_eq!(first["cache_hit"], false);
    assert_eq!(second["cache_hit"], false);
    assert_eq!(app.mock.count("llm.responses"), 2);
}

// --- rate limiting -----------------------------------------------------------

#[tokio::test]
async fn queries_are_rate_limited_per_tenant() {
let app = TestApp::start(Options {
        query_rate_limit: "60",
        ..Options::default()
    })
    .await;
    let (_, alice) = app.register("alice").await;
    let (_, bob) = app.register("bob").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&alice)).await.1), &[("seed_a", "quota seed")]);
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&bob)).await.1), &[("seed_b", "quota seed")]);
    // Exhaust alice's quota (60 per minute).
    for _ in 0..60 {
        let (status, _) = app.post("/api/query", Some(&alice), json!({ "question": "q" })).await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, body) = app.post("/api/query", Some(&alice), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("Rate limit exceeded"));

    // Bob's quota is separate.
    let (status, _) = app.post("/api/query", Some(&bob), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::OK);

    // Streaming shares the quota.
    let (status, _) = app
        .send("POST", "/api/query/stream", Some(&alice), Some(json!({ "question": "q" })))
        .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
}

// --- streaming ---------------------------------------------------------------

#[tokio::test]
async fn streaming_emits_meta_deltas_and_done() {
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "Paris is the capital of France.")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "Paris is the capital of France."))]),
    );
    app.mock.always(
        "llm.responses",
        Reply::text(
            200,
            concat!(
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"巴黎\"}\n\n",
                ": keep-alive\n\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"是法国的首都。\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"total_tokens\":7}}}\n\n",
                "data: [DONE]\n\n"
            ),
            "text/event-stream",
        ),
    );
    app.mock.always(
        "decide",
        decision_reply(json!({ "groundedness": { "choice": "grounded", "confidence": 0.9 } })),
    );

    let (status, bytes) = app
        .send(
            "POST",
            "/api/query/stream",
            Some(&token),
            Some(json!({ "question": "法国的首都是哪里？", "check_groundedness": true })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let body = String::from_utf8(bytes.to_vec()).expect("utf-8");
    let events = byrag_rag::stream::parse_sse(&body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["meta", "delta", "delta", "verifying", "done"], "{body}");

    let meta = &events[0].1;
    assert_eq!(doc_ids(meta), ["c0"]);
    assert!(meta["source_documents"][0]["rrf_score"].as_f64().is_some());
    assert_eq!(meta["channels_used"], json!(["document_vector"]));

    assert_eq!(events[1].1["content"], "巴黎");
    assert_eq!(events[2].1["content"], "是法国的首都。");
    assert!(events[3].1["timings_ms"].is_object());

    let done = &events[4].1;
    assert_eq!(done["answer"], "巴黎是法国的首都。");
    assert_eq!(done["groundedness"]["verdict"], "grounded");
    assert_eq!(done["groundedness"]["checked_claims"], 1);
    assert!(done["timings_ms"]["generation"].is_number());
    assert!(done["timings_ms"]["first_text"].is_number());
    assert!(done["latency_ms"].as_f64().is_some());

    // The upstream request asked for a stream.
    let request = app.mock.last("llm.responses").expect("llm request");
    assert_eq!(request.body["stream"], true);
}

#[tokio::test]
async fn streaming_validation_errors_are_json_before_the_stream_starts() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, bytes) = app
        .send("POST", "/api/query/stream", Some(&token), Some(json!({ "question": "" })))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(String::from_utf8_lossy(&bytes).contains("must not be blank"));

    // PR #2 parity: `vectorizer_params` is rejected (422), and invalid `top_k` -> 422.
    let (status, _) = app
        .send(
            "POST",
            "/api/query/stream",
            Some(&token),
            Some(json!({ "question": "q", "vectorizer_params": {} })),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (status, _) = app
        .send(
            "POST",
            "/api/query/stream",
            Some(&token),
            Some(json!({ "question": "q", "top_k": 0 })),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (status, _) = app.send("POST", "/api/query/stream", None, Some(json!({ "question": "q" }))).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn streaming_without_evidence_returns_the_no_results_message() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, bytes) = app
        .send("POST", "/api/query/stream", Some(&token), Some(json!({ "question": "q" })))
        .await;
    assert_eq!(status, StatusCode::OK);
    let events = byrag_rag::stream::parse_sse(&String::from_utf8_lossy(&bytes));
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["meta", "delta", "done"]);
    assert_eq!(events[2].1["answer"], "No relevant documents found for your query.");
    assert_eq!(app.mock.count("llm.responses"), 0);
}

#[tokio::test]
async fn an_upstream_stream_failure_becomes_an_error_event() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );

    // The connection is accepted but the body is not a valid SSE stream.
    app.mock.always("llm.responses", Reply::text(200, "not an event stream", "text/plain"));
    let (status, bytes) = app
        .send("POST", "/api/query/stream", Some(&token), Some(json!({ "question": "q" })))
        .await;
    assert_eq!(status, StatusCode::OK);
    let body = String::from_utf8_lossy(&bytes);
    let events = byrag_rag::stream::parse_sse(&body);
    let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["meta", "error"], "{body}");
    assert_eq!(events[1].1["code"], "interrupted", "{body}");
    assert_eq!(events[1].1["detail"], "回答生成中断，请重新提问。");

    // A rejected connection fails before any frame is sent.
    app.mock.on("llm.responses", Reply::json(401, json!({ "error": "bad key" })));
    let (status, bytes) = app
        .send("POST", "/api/query/stream", Some(&token), Some(json!({ "question": "q" })))
        .await;
    assert_eq!(status, StatusCode::OK);
    let events = byrag_rag::stream::parse_sse(&String::from_utf8_lossy(&bytes));
    assert_eq!(events.last().unwrap().0, "error");
    assert_eq!(events.last().unwrap().1["code"], "interrupted");
    assert!(!String::from_utf8_lossy(&bytes).contains("bad key"));
}

#[tokio::test]
async fn the_chat_provider_streams_too() {
    let app = TestApp::start(Options {
        llm_provider: "openai_compatible",
        llm_model: "gpt-4o",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );
    app.mock.always(
        "llm.chat",
        Reply::text(
            200,
            concat!(
                "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            ),
            "text/event-stream",
        ),
    );

    let (status, bytes) = app
        .send("POST", "/api/query/stream", Some(&token), Some(json!({ "question": "q" })))
        .await;
    assert_eq!(status, StatusCode::OK);
    let events = byrag_rag::stream::parse_sse(&String::from_utf8_lossy(&bytes));
    assert_eq!(events.last().unwrap().1["answer"], "hello world");
    let request = app.mock.last("llm.chat").expect("chat request");
    assert_eq!(request.body["stream"], true);
}

// --- cross-cutting -----------------------------------------------------------

#[tokio::test]
async fn tenants_only_see_their_own_evidence() {
    let app = TestApp::start(Options::default()).await;
    let (alice, alice_token) = app.register("alice").await;
    let (bob, bob_token) = app.register("bob").await;
    let alice_tenant = TestApp::tenant_of(&alice);
    let bob_tenant = TestApp::tenant_of(&bob);
    assert_ne!(alice_tenant, bob_tenant);
    app.seed_chunks(&alice_tenant, &[("secret", "alice confidential material")]);
    app.seed_chunks(&bob_tenant, &[("bob_chunk", "bob own non-secret text")]);
    // The vector store returns alice's chunk to everybody (a misconfigured store).
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&alice_tenant, "secret", "alice confidential material"))]),
    );

    let (_, response) = app.post("/api/query", Some(&alice_token), json!({ "question": "q" })).await;
    assert_eq!(doc_ids(&response), ["secret"]);

    let (_, response) = app.post("/api/query", Some(&bob_token), json!({ "question": "q" })).await;
    assert!(response["source_documents"].as_array().unwrap().is_empty());
    // Each request carried its own tenant filter, and the foreign point was dropped.
    let searches = search_requests(&app, "documents");
    assert_eq!(searches.len(), 2);
    assert_eq!(searches[0].body["filter"]["must"][0]["match"]["value"], alice_tenant);
    assert_eq!(searches[1].body["filter"]["must"][0]["match"]["value"], bob_tenant);
    assert!(!response.to_string().contains("confidential"), "another tenant's text must not leak");
    assert_eq!(response["answer"], "No relevant documents found for your query.");
}

#[tokio::test]
async fn no_secret_reaches_the_client_in_a_successful_response() {
    let app = TestApp::start_all().await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c0", "evidence")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "c0", "evidence"))]),
    );
    app.mock.always("decide", routing_reply("no", "no", "no"));

    let (_, bytes) = app
        .send("POST", "/api/query", Some(&token), Some(json!({ "question": "q", "auto_route": true })))
        .await;
    let rendered = String::from_utf8_lossy(&bytes);
    for secret in ["mock-llm-key", "mock-embedding-key", "mock-qdrant-key", "mock-decision-key", "mock-signing-secret"] {
        assert!(!rendered.contains(secret), "response leaked {secret}");
    }
}

#[tokio::test]
async fn embedding_batches_are_sent_for_long_queries_only_once() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    app.mock.always("embeddings", embeddings_reply(4));
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&token)).await.1), &[("seed_chunk_0", "seed corpus content for retrieval and routing")]);

    let (status, _) = app
        .post("/api/query", Some(&token), json!({ "question": "a long question ".repeat(200) }))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(app.mock.count("embeddings"), 1);
    let request = app.mock.last("embeddings").expect("embedding request");
    assert_eq!(request.body["input"].as_array().unwrap().len(), 1);
    assert_eq!(request.body["model"], "mock-embedding-model");
}

#[tokio::test]
async fn evidence_reports_failures_and_keeps_versioned_lexical_hits() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    app.seed_chunks(
        &TestApp::tenant_of(&user),
        &[("memo_size_500_chunk_3", "the lexical answer is here")],
    );
    app.mock
        .always("embeddings", Reply::json(500, json!({"error":"offline"})));
    for (with_bm25, expected) in [(true, "partial"), (false, "unavailable")] {
        let before = app.mock.count("embeddings");
        let (status, data) = app
            .post(
                "/api/retrieve",
                Some(&token),
                json!({
                    "question":"lexical answer", "use_bm25":with_bm25, "auto_route":false,
                    "use_graph": false, "use_rerank":false
                }),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{data}");
        assert_eq!(app.mock.count("embeddings") - before, 1);
        assert_eq!(data["evidence_status"], expected);
        assert_eq!(data["channel_errors"], json!(["embedding unavailable"]));
        if with_bm25 {
            let hit = &data["source_documents"][0];
            assert_eq!(hit["document_id"], "memo");
            assert_eq!(hit["chunk_index"], 3);
            assert_eq!(hit["passage_revision"].as_str().unwrap().len(), 64);
            let reference = json!({"id":hit["id"],"passage_revision":hit["passage_revision"]});
            let (status, text) = app
                .post("/api/passage", Some(&token), reference.clone())
                .await;
            assert_eq!(status, 200, "{text}");
            assert_eq!(text["text"], hit["text"]);
            let (_, other) = app.register("otherspace").await;
            assert_eq!(
                app.post("/api/passage", Some(&other), reference.clone())
                    .await
                    .0,
                404
            );
            app.seed_chunks(
                &TestApp::tenant_of(&user),
                &[("memo_size_500_chunk_3", "changed passage")],
            );
            let (status, error) = app.post("/api/passage", Some(&token), reference).await;
            assert_eq!(status, 409, "{error}");
            assert!(!error.to_string().contains("changed passage"));
        }
    }
}

#[tokio::test]
async fn graph_neighbors_resolve_only_real_tenant_passages() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("graph_documents").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(
        &tenant,
        &[("ops_size_500_chunk_0", "EastCluster freezes every Friday")],
    );
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(&["name"], vec![vec![json!("OrcaPay")]])]),
    );
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(
            &["source", "relation", "target", "description", "confidence"],
            vec![vec![
                json!("OrcaPay"),
                json!("DEPLOYED_IN"),
                json!("EastCluster"),
                json!("unverified detail"),
                json!(1.0),
            ]],
        )]),
    );
    for graph in [false, true] {
        let (status,data)=app.post("/api/retrieve",Some(&token),json!({
            "question":"OrcaPay","auto_route":false,"use_graph":graph,"use_bm25":true,"use_rerank":false
        })).await;
        assert_eq!(status, 200, "{data}");
        if graph {
            let hit = &data["source_documents"][0];
            assert_eq!(hit["text"], "EastCluster freezes every Friday", "{data}");
            assert_eq!(hit["matched_via"], json!(["graph"]));
            assert_eq!(hit["channel_ranks"]["graph"], 1);
            assert_eq!(hit["document_id"], "ops");
            assert_eq!(data["evidence_status"], "complete");
        } else {
            assert_eq!(data["evidence_status"], "empty", "{data}");
        }
    }
    assert_eq!(app.mock.count("llm.responses"), 0);
}
