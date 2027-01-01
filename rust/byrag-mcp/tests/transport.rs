//! Transport parity: the stdio line handler and the HTTP handler answer the
//! same request identically, and the stdio binary really speaks the protocol.

mod common;

use std::process::Stdio;

use common::{
    call, config, post, rpc, server, stdio, Mock, Reply, ACTOR, MEMORY_KEY, RAG_JWT, TENANT,
    WORKSPACE,
};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// Every kind of request the adapter answers, as one JSON line.
fn requests() -> Vec<String> {
    let mut requests = vec![
        rpc(1, "initialize", json!({})).to_string(),
        rpc(2, "ping", json!({})).to_string(),
        rpc(3, "tools/list", json!({})).to_string(),
        rpc(4, "no/such/method", json!({})).to_string(),
        rpc(5, "tools/call", json!({ "name": "memory_nope" })).to_string(),
        rpc(
            6,
            "tools/call",
            json!({ "name": "memory_search", "arguments": {} }),
        )
        .to_string(),
        rpc(7, "tools/call", json!("not an object")).to_string(),
        json!({ "jsonrpc": "2.0", "id": 8 }).to_string(),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }).to_string(),
    ];
    let calls = [
        (
            "memory_context",
            json!({ "query": "q", "conversation_id": "c1" }),
        ),
        (
            "memory_write",
            json!({ "tier": "semantic", "content": "c" }),
        ),
        ("memory_search", json!({ "query": "q" })),
        ("memory_read", json!({ "tier": "preferences" })),
        ("memory_get", json!({ "path": "memory/x.md" })),
        ("memory_delete", json!({ "path": "memory/x.md" })),
        ("memory_stats", json!({})),
        ("memory_status", json!({})),
        ("rag_query", json!({ "question": "q" })),
        ("rag_build", json!({ "name": "a", "text": "t" })),
        ("graph_search", json!({ "query": "k" })),
        ("graph_neighbors", json!({ "name": "n" })),
        ("graph_path", json!({ "from": "a", "to": "b" })),
    ];
    for (index, (name, arguments)) in calls.into_iter().enumerate() {
        requests.push(call(100 + index as u32, name, arguments).to_string());
    }
    requests
}

async fn harness() -> (Mock, Mock, byrag_mcp::SharedServer) {
    let memory = Mock::start_with_default(
        &[],
        Reply::status(
            503,
            json!({ "status": "error", "message": "scripted", "code": 503 }),
        ),
    )
    .await;
    let rag =
        Mock::start_with_default(&[], Reply::status(500, json!({ "detail": "scripted" }))).await;
    let server = server(config(&memory, &rag));
    (memory, rag, server)
}

#[tokio::test]
async fn both_transports_answer_every_request_identically() {
    let (_memory, _rag, server) = harness().await;
    for line in requests() {
        let request: Value = serde_json::from_str(&line).expect("a JSON line");

        let over_stdio = server.handle_line(&line).await;
        let (status, content_type, over_http) =
            common::http_raw(&server, post(request.clone())).await;

        let is_notification = request.get("id").is_none() && request.get("method").is_some();
        if is_notification {
            assert_eq!(over_stdio, None, "{line}");
            assert_eq!(status, axum::http::StatusCode::ACCEPTED, "{line}");
            assert!(over_http.is_empty(), "{line}");
            continue;
        }

        let over_stdio = over_stdio.expect("a stdio response");
        assert_eq!(status, axum::http::StatusCode::OK, "{line}");
        assert!(content_type.starts_with("application/json"), "{line}");
        assert_eq!(over_stdio, over_http, "transports disagree on {line}");
        assert!(
            !over_stdio.contains('\n'),
            "one response is one line: {line}"
        );
    }
}

#[tokio::test]
async fn the_response_bytes_are_identical_not_just_the_values() {
    let (_memory, _rag, server) = harness().await;
    for line in requests() {
        let request: Value = serde_json::from_str(&line).expect("a JSON line");
        if request.get("id").is_none() && request.get("method").is_some() {
            continue;
        }
        let over_stdio = server.handle_line(&line).await.expect("a stdio response");
        let (_status, _content_type, over_http) = common::http_raw(&server, post(request)).await;
        assert_eq!(over_stdio, over_http, "{line}");
    }
}

#[tokio::test]
async fn both_transports_reach_the_same_upstream_once_per_call() {
    let (memory, rag, server) = harness().await;
    let line = call(1, "memory_search", json!({ "query": "q" })).to_string();
    let request: Value = serde_json::from_str(&line).unwrap();

    stdio(&server, &line).await;
    common::http_request(&server, request).await;

    assert_eq!(memory.count(), 2, "one upstream call per transport");
    assert_eq!(rag.count(), 0);
    for recorded in memory.recorded() {
        assert_eq!(
            recorded.header("x-agent-memory-service-key"),
            Some(MEMORY_KEY)
        );
        assert_eq!(recorded.form()["tenant_id"], json!(TENANT));
    }
}

/// Run the stdio binary against the mocks and return its stdout lines.
async fn run_binary(memory: &Mock, rag: &Mock, input: &str) -> Vec<String> {
    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_byrag-mcp"))
        .env("BYRAG_MCP_MEMORY_URL", &memory.base_url)
        .env("BYRAG_MCP_MEMORY_KEY", MEMORY_KEY)
        .env("BYRAG_MCP_RAG_URL", &rag.base_url)
        .env("BYRAG_MCP_RAG_JWT", RAG_JWT)
        .env("BYRAG_MCP_TENANT_ID", TENANT)
        .env("BYRAG_MCP_WORKSPACE_ID", WORKSPACE)
        .env("BYRAG_MCP_ACTOR_USER_ID", ACTOR)
        .env("RUST_LOG", "off")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn byrag-mcp");

    let mut stdin = child.stdin.take().expect("stdin");
    stdin
        .write_all(input.as_bytes())
        .await
        .expect("write stdin");
    stdin.flush().await.expect("flush stdin");
    drop(stdin);

    let stdout = child.stdout.take().expect("stdout");
    let mut lines = BufReader::new(stdout).lines();
    let mut out = Vec::new();
    while let Some(line) = lines.next_line().await.expect("read stdout") {
        out.push(line);
    }
    let status = child.wait().await.expect("wait");
    assert!(status.success(), "byrag-mcp exited with {status}");
    out
}

#[tokio::test]
async fn the_stdio_binary_answers_one_line_per_request_and_exits_on_eof() {
    let (memory, rag, server) = harness().await;
    let requests = requests();

    // Interleave blank lines and a notification, which must produce no output.
    let mut input = String::new();
    let mut expected = Vec::new();
    for line in &requests {
        input.push_str(line);
        input.push('\n');
        input.push('\n');
        if let Some(response) = server.handle_line(line).await {
            expected.push(response);
        }
    }
    assert!(!expected.is_empty());

    let lines = run_binary(&memory, &rag, &input).await;
    assert_eq!(lines, expected);
    for line in &lines {
        let value: Value = serde_json::from_str(line).expect("every stdout line is JSON-RPC");
        assert_eq!(value["jsonrpc"], json!("2.0"));
    }
}

#[tokio::test]
async fn the_stdio_binary_does_a_write_and_search_roundtrip() {
    let memory = Mock::start(&common::roundtrip_replies()).await;
    let rag = Mock::start(&[]).await;

    let input = format!(
        "{}\n{}\n{}\n",
        rpc(1, "initialize", json!({})),
        call(
            2,
            "memory_write",
            json!({ "tier": "semantic", "content": "hello rust" })
        ),
        call(3, "memory_search", json!({ "query": "hello" })),
    );
    let lines = run_binary(&memory, &rag, &input).await;
    assert_eq!(lines.len(), 3);

    let responses: Vec<Value> = lines
        .iter()
        .map(|line| serde_json::from_str(line).expect("JSON"))
        .collect();
    assert_eq!(
        responses[0]["result"]["serverInfo"]["name"],
        json!("byrag-mcp")
    );
    assert_eq!(responses[1]["result"]["isError"], json!(false));
    assert!(common::text_of(&responses[1]).contains("\"entry_id\": \"e1\""));
    assert_eq!(responses[2]["result"]["isError"], json!(false));
    assert!(common::text_of(&responses[2]).contains("hello"));

    let recorded = memory.recorded();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].path, "/v1/memory/write");
    assert_eq!(recorded[1].path, "/v1/memory/search");
    for request in &recorded {
        assert_eq!(
            request.header("x-agent-memory-service-key"),
            Some(MEMORY_KEY)
        );
        assert_eq!(request.header("authorization"), None);
    }
    assert_eq!(rag.count(), 0);
}

#[tokio::test]
async fn the_stdio_binary_writes_no_secret_to_stdout_or_stderr() {
    let memory = Mock::start(&[(
        "POST /v1/memory/search",
        Reply::memory_error(500, &format!("failed with {MEMORY_KEY} and {RAG_JWT}")),
    )])
    .await;
    let rag = Mock::start(&[]).await;

    let mut child = tokio::process::Command::new(env!("CARGO_BIN_EXE_byrag-mcp"))
        .env("BYRAG_MCP_MEMORY_URL", &memory.base_url)
        .env("BYRAG_MCP_MEMORY_KEY", MEMORY_KEY)
        .env("BYRAG_MCP_RAG_URL", &rag.base_url)
        .env("BYRAG_MCP_RAG_JWT", RAG_JWT)
        .env("RUST_LOG", "debug")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .expect("spawn byrag-mcp");
    let mut stdin = child.stdin.take().expect("stdin");
    stdin
        .write_all(format!("{}\n", call(1, "memory_search", json!({ "query": "q" }))).as_bytes())
        .await
        .expect("write");
    drop(stdin);
    let output = child.wait_with_output().await.expect("wait");
    assert!(output.status.success());

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("[redacted]"), "{stdout}");
    for stream in [&stdout, &stderr] {
        assert!(!stream.contains(MEMORY_KEY), "service key leaked: {stream}");
        assert!(!stream.contains(RAG_JWT), "jwt leaked: {stream}");
    }
}
