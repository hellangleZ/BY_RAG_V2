//! Failure and secret tests: upstream errors, timeouts and transport problems
//! become tool errors, and no configured secret ever reaches a client.

mod common;

use common::{
    call, config, is_error, server, stdio_request, text_of, Mock, Reply, MEMORY_KEY, RAG_JWT,
};
use serde_json::json;
use std::time::Duration;

async fn harness(routes: &[(&str, Reply)]) -> (Mock, Mock, byrag_mcp::SharedServer) {
    let memory = Mock::start(routes).await;
    let rag = Mock::start(routes).await;
    let server = server(config(&memory, &rag));
    (memory, rag, server)
}

// --- failures ---------------------------------------------------------------

#[tokio::test]
async fn upstream_403_and_422_become_tool_errors_with_status_and_message() {
    let (memory, rag, server) = harness(&[
        (
            "POST /v1/memory/search",
            Reply::memory_error(403, "tenant is not allowed to use this service"),
        ),
        (
            "POST /v1/memory/write",
            Reply::memory_error(422, "Unsupported tier: nope"),
        ),
        (
            "POST /api/query",
            Reply::rag_error(422, "top_k must be between 1 and 20."),
        ),
        (
            "GET /graph/search",
            Reply::rag_error(401, "Could not validate credentials"),
        ),
    ])
    .await;

    let forbidden =
        stdio_request(&server, call(31, "memory_search", json!({ "query": "q" }))).await;
    assert!(is_error(&forbidden));
    assert_eq!(
        text_of(&forbidden),
        "upstream error 403: tenant is not allowed to use this service"
    );
    assert!(
        forbidden.get("error").is_none(),
        "a tool error is not a JSON-RPC error"
    );

    let unprocessable = stdio_request(
        &server,
        call(
            32,
            "memory_write",
            json!({ "tier": "nope", "content": "c" }),
        ),
    )
    .await;
    assert!(is_error(&unprocessable));
    assert_eq!(
        text_of(&unprocessable),
        "upstream error 422: Unsupported tier: nope"
    );

    let rag_422 = stdio_request(&server, call(33, "rag_query", json!({ "question": "q" }))).await;
    assert!(is_error(&rag_422));
    assert_eq!(
        text_of(&rag_422),
        "upstream error 422: top_k must be between 1 and 20."
    );

    let unauthorized =
        stdio_request(&server, call(34, "graph_search", json!({ "query": "k" }))).await;
    assert!(is_error(&unauthorized));
    assert_eq!(
        text_of(&unauthorized),
        "upstream error 401: Could not validate credentials"
    );
    assert_eq!(memory.count(), 2);
    assert_eq!(rag.count(), 2);
}

#[tokio::test]
async fn a_json_rpc_error_from_an_upstream_is_a_tool_error() {
    let (memory, _rag, server) = harness(&[(
        "POST /v1/memory/search",
        Reply::ok(json!({ "jsonrpc": "2.0", "id": 1, "error": { "code": -32602, "message": "bad params" } })),
    )])
    .await;
    let response = stdio_request(&server, call(35, "memory_search", json!({ "query": "q" }))).await;
    assert!(is_error(&response));
    assert_eq!(
        text_of(&response),
        "upstream JSON-RPC error -32602: bad params"
    );
    assert_eq!(memory.count(), 1);
}

#[tokio::test]
async fn a_slow_upstream_times_out() {
    // A listener that accepts the connection and never answers.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept().await {
            held.push(stream);
        }
    });

    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.memory_url = format!("http://{address}");
    settings.rag_url = format!("http://{address}");
    settings.memory_timeout = Duration::from_millis(150);
    settings.rag_timeout = Duration::from_millis(150);
    let server = server(settings);

    let started = std::time::Instant::now();
    let slow = stdio_request(&server, call(36, "memory_search", json!({ "query": "q" }))).await;
    assert!(is_error(&slow));
    assert!(text_of(&slow).starts_with("timeout"), "{}", text_of(&slow));
    assert!(started.elapsed() < Duration::from_secs(5));

    let slow_rag = stdio_request(&server, call(37, "rag_query", json!({ "question": "q" }))).await;
    assert!(is_error(&slow_rag));
    assert!(
        text_of(&slow_rag).starts_with("timeout"),
        "{}",
        text_of(&slow_rag)
    );

    let slow_context =
        stdio_request(&server, call(38, "memory_context", json!({ "query": "q" }))).await;
    assert!(is_error(&slow_context));
    assert!(text_of(&slow_context).starts_with("timeout"));
}

#[tokio::test]
async fn an_unreachable_upstream_is_a_tool_error() {
    // Bind, then drop the listener, so the port refuses connections.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);

    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.memory_url = format!("http://{address}");
    let server = server(settings);

    let response = stdio_request(&server, call(39, "memory_status", json!({}))).await;
    assert!(is_error(&response));
    assert!(
        text_of(&response).starts_with("upstream request failed:"),
        "{}",
        text_of(&response)
    );
}

#[tokio::test]
async fn an_invalid_base_url_is_a_tool_error() {
    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.rag_url = "not a url".to_string();
    let server = server(settings);

    let response = stdio_request(&server, call(40, "rag_query", json!({ "question": "q" }))).await;
    assert!(is_error(&response));
    assert_eq!(text_of(&response), "invalid upstream URL: not a url");
}

// --- secrets ----------------------------------------------------------------

#[tokio::test]
async fn secrets_never_appear_in_a_tool_result() {
    let (memory, rag, server) = harness(&[
        (
            "POST /v1/memory/search",
            Reply::memory_error(500, &format!("boom while sending key {MEMORY_KEY}")),
        ),
        (
            "POST /api/query",
            Reply::rag_error(502, &format!("upstream rejected token {RAG_JWT}")),
        ),
    ])
    .await;

    let from_memory =
        stdio_request(&server, call(41, "memory_search", json!({ "query": "q" }))).await;
    assert!(is_error(&from_memory));
    assert!(!text_of(&from_memory).contains(MEMORY_KEY));
    assert!(text_of(&from_memory).contains("[redacted]"));

    let from_rag = stdio_request(&server, call(42, "rag_query", json!({ "question": "q" }))).await;
    assert!(is_error(&from_rag));
    assert!(!text_of(&from_rag).contains(RAG_JWT));
    assert!(text_of(&from_rag).contains("[redacted]"));

    // The credentials did reach the upstreams.
    assert_eq!(
        memory.only().header("x-agent-memory-service-key"),
        Some(MEMORY_KEY)
    );
    assert_eq!(
        rag.only().header("authorization"),
        Some(&format!("Bearer {RAG_JWT}")[..])
    );
}

#[tokio::test]
async fn a_secret_in_a_transport_error_is_never_echoed() {
    // A header value with a newline cannot be sent; the message must name the
    // problem without quoting the value.
    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.memory_key = Some("bad\nkey-value".to_string());
    let server = server(settings);

    let response = stdio_request(&server, call(43, "memory_status", json!({}))).await;
    assert!(is_error(&response));
    assert!(
        !text_of(&response).contains("key-value"),
        "{}",
        text_of(&response)
    );
    assert!(text_of(&response).contains("not a valid HTTP header value"));
    assert_eq!(memory.count(), 0);
}
