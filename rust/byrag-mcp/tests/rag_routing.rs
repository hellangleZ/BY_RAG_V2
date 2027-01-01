//! Routing tests for the RAG and graph tools: the Bearer JWT is sent, the
//! memory key is not, and every argument reaches the right route.

mod common;

use common::{call, config, is_error, server, stdio_request, text_of, Mock, Reply, RAG_JWT};
use serde_json::json;

async fn harness(routes: &[(&str, Reply)]) -> (Mock, Mock, byrag_mcp::SharedServer) {
    let memory = Mock::start(routes).await;
    let rag = Mock::start(routes).await;
    let server = server(config(&memory, &rag));
    (memory, rag, server)
}

/// Assert the RAG credential is present and the memory one is not.
fn assert_rag_headers(request: &common::Recorded) {
    assert_eq!(
        request.header("authorization"),
        Some(&format!("Bearer {RAG_JWT}")[..])
    );
    assert_eq!(request.header("x-agent-memory-service-key"), None);
}

// --- RAG and graph ----------------------------------------------------------

#[tokio::test]
async fn rag_query_forwards_the_body_with_the_bearer_jwt() {
    let (memory, rag, server) = harness(&[(
        "POST /api/query",
        Reply::ok(json!({ "answer": "42", "source_documents": [], "latency_ms": 1.5 })),
    )])
    .await;
    let response = stdio_request(
        &server,
        call(
            20,
            "rag_query",
            json!({
                "question": "what is the answer?",
                "top_k": 7,
                "use_bm25": true,
                "use_graph": false,
                "use_rerank": false,
                "auto_route": true,
                "check_groundedness": true,
                "tenant_id": "ignored-by-the-server"
            }),
        ),
    )
    .await;
    assert!(!is_error(&response));
    assert!(text_of(&response).contains("\"answer\": \"42\""));

    let request = rag.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/api/query");
    assert_rag_headers(&request);
    assert_eq!(
        request.body,
        json!({
            "question": "what is the answer?",
            "top_k": 7,
            "use_bm25": true,
            "use_graph": false,
            "use_rerank": false,
            "auto_route": true,
            "check_groundedness": true
        }),
        "the server rejects unknown fields, so tenant_id is not forwarded"
    );
    assert_eq!(memory.count(), 0);
}

#[tokio::test]
async fn rag_query_sends_only_the_question_when_nothing_else_is_given() {
    let (_memory, rag, server) = harness(&[]).await;
    stdio_request(&server, call(21, "rag_query", json!({ "question": "q" }))).await;
    assert_eq!(rag.only().body, json!({ "question": "q" }));
}

#[tokio::test]
async fn rag_build_accepts_documents_or_a_single_name_and_text() {
    let (_memory, rag, server) = harness(&[(
        "POST /api/build",
        Reply::ok(json!({ "status": "success", "detail": "ok" })),
    )])
    .await;

    let documents = stdio_request(
        &server,
        call(
            22,
            "rag_build",
            json!({
                "documents": [{ "name": "a.md", "text": "A" }, { "name": "b.md", "text": "B" }],
                "chunk_sizes": [500, 1000],
                "generate_questions": true
            }),
        ),
    )
    .await;
    assert!(!is_error(&documents));

    let single = stdio_request(
        &server,
        call(
            23,
            "rag_build",
            json!({ "name": "c.md", "text": "C", "chunk_sizes": "800" }),
        ),
    )
    .await;
    assert!(!is_error(&single));

    let requests = rag.recorded();
    assert_eq!(requests[0].path, "/api/build");
    assert_rag_headers(&requests[0]);
    assert_eq!(
        requests[0].body,
        json!({
            "documents": [{ "name": "a.md", "text": "A" }, { "name": "b.md", "text": "B" }],
            "chunk_sizes": "500,1000",
            "generate_questions": true
        })
    );
    assert_eq!(
        requests[1].body,
        json!({ "documents": [{ "name": "c.md", "text": "C" }], "chunk_sizes": "800" })
    );
}

#[tokio::test]
async fn graph_tools_hit_their_get_routes() {
    let (_memory, rag, server) = harness(&[]).await;

    stdio_request(
        &server,
        call(24, "graph_search", json!({ "query": "rust 内存" })),
    )
    .await;
    stdio_request(
        &server,
        call(25, "graph_search", json!({ "name": "Rust 语言/编译器" })),
    )
    .await;
    stdio_request(
        &server,
        call(
            26,
            "graph_neighbors",
            json!({ "name": "Alice", "depth": 2 }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(27, "graph_neighbors", json!({ "name": "Alice" })),
    )
    .await;
    stdio_request(
        &server,
        call(
            28,
            "graph_path",
            json!({ "from": "Alice", "to": "Bob", "max_depth": 3 }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(29, "graph_path", json!({ "from": "Alice", "to": "Bob" })),
    )
    .await;

    let requests = rag.recorded();
    for request in &requests {
        assert_eq!(request.method, "GET");
        assert_rag_headers(request);
    }
    assert_eq!(requests[0].path, "/graph/search");
    assert_eq!(requests[0].query_param("q").as_deref(), Some("rust 内存"));

    assert_eq!(
        requests[1].path,
        "/graph/entity/Rust%20%E8%AF%AD%E8%A8%80%2F%E7%BC%96%E8%AF%91%E5%99%A8/relations"
    );
    assert_eq!(requests[1].query, "");

    assert_eq!(requests[2].path, "/graph/entity/Alice/neighbors");
    assert_eq!(requests[2].query_param("depth").as_deref(), Some("2"));
    assert_eq!(requests[3].path, "/graph/entity/Alice/neighbors");
    assert_eq!(requests[3].query, "");

    assert_eq!(requests[4].path, "/graph/path");
    assert_eq!(requests[4].query_param("from").as_deref(), Some("Alice"));
    assert_eq!(requests[4].query_param("to").as_deref(), Some("Bob"));
    assert_eq!(requests[4].query_param("max_depth").as_deref(), Some("3"));
    assert_eq!(requests[5].query_param("max_depth"), None);
}

#[tokio::test]
async fn a_graph_name_with_a_query_string_stays_in_the_path() {
    let (_memory, rag, server) = harness(&[]).await;
    stdio_request(
        &server,
        call(30, "graph_neighbors", json!({ "name": "a?b=c&d" })),
    )
    .await;
    // `?` is encoded, so the name cannot start a query string. (`=` and `&`
    // are legal inside a path segment and are left as they are.)
    let request = rag.only();
    assert_eq!(request.path, "/graph/entity/a%3Fb=c&d/neighbors");
    assert_eq!(request.query, "");
    assert_eq!(request.query_pairs(), Vec::<(String, String)>::new());
}
