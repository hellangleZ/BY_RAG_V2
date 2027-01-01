//! Protocol-level tests: initialize, notifications, ping, tools/list,
//! unknown methods and bad params.

mod common;

use common::{call, http_raw, http_request, post, rpc, server, stdio, stdio_request, Mock, Reply};
use serde_json::json;

async fn harness() -> (Mock, Mock, byrag_mcp::SharedServer) {
    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let server = server(common::config(&memory, &rag));
    (memory, rag, server)
}

#[tokio::test]
async fn initialize_reports_the_protocol_tools_capability_and_server_info() {
    let (_memory, _rag, server) = harness().await;
    let response = stdio_request(&server, rpc(1, "initialize", json!({}))).await;
    assert_eq!(response["jsonrpc"], json!("2.0"));
    assert_eq!(response["id"], json!(1));
    assert_eq!(response["result"]["protocolVersion"], json!("2024-11-05"));
    assert_eq!(response["result"]["capabilities"]["tools"], json!({}));
    assert_eq!(response["result"]["serverInfo"]["name"], json!("byrag-mcp"));
    assert!(response["result"]["serverInfo"]["version"].is_string());
    assert!(response.get("error").is_none());
}

#[tokio::test]
async fn initialized_notification_is_never_answered() {
    let (_memory, _rag, server) = harness().await;
    let line = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
    assert_eq!(server.handle_line(line).await, None);

    let (status, _content_type, body) =
        http_raw(&server, post(serde_json::from_str(line).unwrap())).await;
    assert_eq!(status, axum::http::StatusCode::ACCEPTED);
    assert!(body.is_empty(), "a notification has no body: {body}");
}

#[tokio::test]
async fn ping_is_an_empty_result() {
    let (_memory, _rag, server) = harness().await;
    let response = stdio_request(&server, rpc(2, "ping", json!({}))).await;
    assert_eq!(response["result"], json!({}));
    assert_eq!(
        http_request(&server, rpc(2, "ping", json!({}))).await,
        response
    );
}

#[tokio::test]
async fn tools_list_returns_the_fourteen_tools_with_valid_schemas() {
    let (_memory, _rag, server) = harness().await;
    let response = stdio_request(&server, rpc(3, "tools/list", json!({}))).await;
    let tools = response["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 14);

    let names: Vec<&str> = tools
        .iter()
        .map(|tool| tool["name"].as_str().expect("name"))
        .collect();
    assert_eq!(
        names,
        vec![
            "context_pack",
            "memory_context",
            "memory_write",
            "memory_search",
            "memory_read",
            "memory_get",
            "memory_delete",
            "memory_stats",
            "memory_status",
            "rag_query",
            "rag_build",
            "graph_search",
            "graph_neighbors",
            "graph_path",
        ]
    );

    for tool in tools {
        let name = tool["name"].as_str().unwrap();
        let schema = &tool["inputSchema"];
        assert_eq!(schema["type"], json!("object"), "{name}");
        assert_eq!(schema["additionalProperties"], json!(false), "{name}");
        let properties = schema["properties"].as_object().expect("properties");
        assert!(
            tool["description"].as_str().is_some_and(|d| !d.is_empty()),
            "{name}"
        );

        // Every advertised argument is well typed and documented.
        for (argument, spec) in properties {
            let kind = spec.get("type").and_then(|t| t.as_str());
            let typed = matches!(
                kind,
                Some("string" | "integer" | "boolean" | "array" | "object")
            ) || (spec.get("oneOf").is_some()
                && name == "rag_build"
                && argument == "chunk_sizes")
                || (kind.is_none()
                    && name == "memory_write"
                    && (argument == "value" || argument == "data"));
            assert!(typed, "{name}.{argument} has no type: {spec}");
            assert!(
                spec["description"].as_str().is_some_and(|d| !d.is_empty()),
                "{name}.{argument}"
            );
        }
        // Every required argument is declared and typed.
        for required in schema["required"].as_array().into_iter().flatten() {
            let required = required.as_str().unwrap();
            let spec = properties
                .get(required)
                .unwrap_or_else(|| panic!("{name}.{required} undeclared"));
            assert!(spec.get("type").is_some(), "{name}.{required} untyped");
        }
        assert!(
            schema["required"].is_array(),
            "{name} always lists `required` as an array"
        );
    }

    // The listing is the table itself, not a copy that can drift.
    for tool in byrag_mcp::TOOLS {
        let listed = tools
            .iter()
            .find(|listed| listed["name"] == json!(tool.name))
            .expect("listed");
        assert_eq!(listed, &tool.descriptor(), "{}", tool.name);
    }
}

#[tokio::test]
async fn the_listing_matches_the_documented_bounds() {
    let (_memory, _rag, server) = harness().await;
    let response = stdio_request(&server, rpc(4, "tools/list", json!({}))).await;
    let schema = |name: &str| -> serde_json::Value {
        response["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == json!(name))
            .expect("tool")["inputSchema"]
            .clone()
    };
    let query = schema("rag_query");
    assert_eq!(query["properties"]["top_k"]["minimum"], json!(1));
    assert_eq!(query["properties"]["top_k"]["maximum"], json!(20));
    assert_eq!(query["required"], json!(["question"]));

    let status = schema("memory_status");
    let mut keys: Vec<String> = status["properties"]
        .as_object()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    keys.sort();
    assert_eq!(
        keys,
        vec!["actor_role", "actor_user_id", "tenant_id", "workspace_id"]
    );
    assert_eq!(status["required"], json!([]));
    assert_eq!(schema("memory_delete")["required"], json!([]));
    assert_eq!(schema("memory_stats")["required"], json!([]));
    assert_eq!(schema("memory_search")["required"], json!(["query"]));
    assert_eq!(schema("memory_write")["required"], json!(["tier"]));
    assert_eq!(
        schema("memory_write")["properties"]["tier"]["enum"],
        json!(["preferences", "semantic", "stm"])
    );
    assert_eq!(schema("graph_path")["required"], json!(["from", "to"]));
    assert_eq!(schema("graph_neighbors")["required"], json!(["name"]));
    assert_eq!(
        schema("memory_context")["properties"]["max_chars"]["type"],
        json!("integer")
    );
    assert_eq!(
        schema("rag_build")["properties"]["documents"]["items"]["required"],
        json!(["name", "text"])
    );
}

#[tokio::test]
async fn an_unknown_method_is_method_not_found() {
    let (_memory, _rag, server) = harness().await;
    for method in ["resources/list", "tools/list/extra", ""] {
        let response = stdio_request(&server, rpc(5, method, json!({}))).await;
        assert_eq!(response["error"]["code"], json!(-32601), "{method}");
        assert!(response["result"].is_null(), "{method}");
        assert_eq!(
            http_request(&server, rpc(5, method, json!({}))).await,
            response,
            "{method}"
        );
    }
}

#[tokio::test]
async fn a_missing_required_argument_is_invalid_params() {
    let (memory, rag, server) = harness().await;
    let cases = [
        ("memory_search", json!({})),
        ("memory_write", json!({ "tier": "semantic" })),
        ("memory_write", json!({ "content": "x" })),
        ("memory_context", json!({ "conversation_id": "c1" })),
        ("memory_get", json!({})),
        ("memory_read", json!({})),
        ("rag_query", json!({})),
        ("rag_build", json!({ "name": "only-name" })),
        ("graph_search", json!({})),
        ("graph_neighbors", json!({})),
        ("graph_path", json!({ "from": "a" })),
    ];
    for (name, arguments) in cases {
        let response = stdio_request(&server, call(6, name, arguments.clone())).await;
        assert_eq!(
            response["error"]["code"],
            json!(-32602),
            "{name} {arguments}"
        );
        assert!(response["result"].is_null(), "{name} {arguments}");
        assert_eq!(
            http_request(&server, call(6, name, arguments.clone())).await,
            response,
            "{name} {arguments}"
        );
    }
    assert_eq!(memory.count(), 0, "invalid params never reach the upstream");
    assert_eq!(rag.count(), 0, "invalid params never reach the upstream");
}

#[tokio::test]
async fn a_wrongly_typed_argument_is_invalid_params() {
    let (memory, _rag, server) = harness().await;
    let cases = [
        ("memory_search", json!({ "query": 7 })),
        ("memory_search", json!({ "query": "q", "top_k": "5" })),
        (
            "memory_search",
            json!({ "query": "q", "tiers": "semantic" }),
        ),
        (
            "memory_write",
            json!({ "tier": "stm", "content": "c", "metadata": "x" }),
        ),
        ("rag_query", json!({ "question": "q", "top_k": 21 })),
        ("rag_query", json!({ "question": "q", "top_k": 0 })),
        ("rag_query", json!({ "question": "q", "use_bm25": "true" })),
        ("rag_build", json!({ "documents": [{ "name": "a" }] })),
        ("rag_build", json!({ "documents": [] })),
        ("memory_context", json!({ "query": "q", "max_chars": 0 })),
        ("memory_status", json!({ "tenant_id": 7 })),
    ];
    for (name, arguments) in cases {
        let response = stdio_request(&server, call(7, name, arguments.clone())).await;
        assert_eq!(
            response["error"]["code"],
            json!(-32602),
            "{name} {arguments}"
        );
    }
    assert_eq!(memory.count(), 0);
}

#[tokio::test]
async fn every_memory_tool_accepts_optional_actor_arguments() {
    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let server = server(common::config(&memory, &rag));

    // Required sets (`memory_write` accepts `content` or `data`, so only `tier` is schema-required).
    let required: &[(&str, &[&str])] = &[
        ("memory_context", &["query"]),
        ("memory_write", &["tier"]),
        ("memory_search", &["query"]),
        ("memory_read", &["tier"]),
        ("memory_get", &["path"]),
        ("memory_delete", &[]),
        ("memory_stats", &[]),
        ("memory_status", &[]),
    ];
    let listed = stdio_request(&server, rpc(50, "tools/list", json!({}))).await;
    let tools = listed["result"]["tools"].as_array().unwrap();
    for (name, req) in required {
        let tool = tools
            .iter()
            .find(|t| t["name"] == json!(name))
            .expect("listed");
        assert_eq!(
            &tool["inputSchema"]["required"],
            &json!(req),
            "{name} required"
        );
        assert_eq!(
            tool["inputSchema"]["properties"]["actor_user_id"]["type"],
            json!("string")
        );
        assert_eq!(
            tool["inputSchema"]["properties"]["actor_role"]["type"],
            json!("string")
        );

        // Wrong types on the actor arguments are -32602 and never hit upstream.
        let bad = stdio_request(
            &server,
            call(
                51,
                name,
                json!({ "query": "q", "tier": "stm", "path": "p.md", "actor_user_id": 9 }),
            ),
        )
        .await;
        assert_eq!(bad["error"]["code"], json!(-32602), "{name}");
    }

    assert_eq!(memory.count(), 0);
}

#[tokio::test]
async fn tools_call_needs_a_tool_name() {
    let (_memory, _rag, server) = harness().await;
    for params in [
        json!({}),
        json!({ "name": 3 }),
        json!("memory_status"),
        json!([1]),
    ] {
        let response = stdio_request(&server, rpc(8, "tools/call", params.clone())).await;
        assert_eq!(response["error"]["code"], json!(-32602), "{params}");
    }
}

#[tokio::test]
async fn an_unknown_tool_is_a_tool_error_not_a_protocol_error() {
    let (memory, rag, server) = harness().await;
    let response = stdio_request(&server, call(9, "memory_nope", json!({}))).await;
    assert!(response.get("error").is_none());
    assert_eq!(response["result"]["isError"], json!(true));
    assert_eq!(common::text_of(&response), "Unknown tool: memory_nope");
    assert_eq!(
        http_request(&server, call(9, "memory_nope", json!({}))).await,
        response
    );
    assert_eq!(memory.count(), 0);
    assert_eq!(rag.count(), 0);
}

#[tokio::test]
async fn malformed_json_is_a_parse_error_on_both_transports() {
    let (_memory, _rag, server) = harness().await;
    let response = stdio(&server, "{not json").await;
    assert_eq!(response["error"]["code"], json!(-32700));
    assert_eq!(response["id"], serde_json::Value::Null);

    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("content-type", "application/json")
        .body(axum::body::Body::from("{not json"))
        .unwrap();
    let (status, content_type, body) = http_raw(&server, request).await;
    assert_eq!(status, axum::http::StatusCode::OK);
    assert!(content_type.starts_with("application/json"));
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap(),
        response
    );
}

#[tokio::test]
async fn every_listed_tool_answers_without_a_protocol_error() {
    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let server = server(common::config(&memory, &rag));
    let minimal: &[(&str, serde_json::Value)] = &[
        ("context_pack", json!({ "query": "q" })),
        ("memory_context", json!({ "query": "q" })),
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
        (
            "rag_build",
            json!({ "documents": [{ "name": "a", "text": "t" }] }),
        ),
        ("graph_search", json!({ "query": "k" })),
        ("graph_neighbors", json!({ "name": "n" })),
        ("graph_path", json!({ "from": "a", "to": "b" })),
    ];
    assert_eq!(minimal.len(), byrag_mcp::TOOLS.len());
    for (name, arguments) in minimal {
        let response = stdio_request(&server, call(10, name, arguments.clone())).await;
        assert!(response.get("error").is_none(), "{name}: {response}");
        assert_eq!(
            response["result"]["isError"],
            json!(false),
            "{name}: {response}"
        );
    }
    // Eight memory calls (context, write, search, read, get, delete, stats,
    // status) and five RAG calls (query, build, graph search, neighbors, path).
    assert_eq!(memory.count(), 9);
    assert_eq!(rag.count(), 6);
}

#[tokio::test]
async fn a_batch_is_answered_in_order() {
    let (_memory, _rag, server) = harness().await;
    let batch = json!([
        { "jsonrpc": "2.0", "id": 1, "method": "ping" },
        { "jsonrpc": "2.0", "method": "notifications/initialized" },
        { "jsonrpc": "2.0", "id": "two", "method": "nope" }
    ]);
    let response = stdio_request(&server, batch.clone()).await;
    let items = response.as_array().expect("batch response");
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["id"], json!(1));
    assert_eq!(items[1]["error"]["code"], json!(-32601));
    assert_eq!(http_request(&server, batch).await, response);
}

#[tokio::test]
async fn the_health_route_reports_the_server() {
    let (_memory, _rag, server) = harness().await;
    let request = axum::http::Request::builder()
        .method("GET")
        .uri("/mcp/health")
        .body(axum::body::Body::empty())
        .unwrap();
    let (status, _content_type, body) = http_raw(&server, request).await;
    assert_eq!(status, axum::http::StatusCode::OK);
    let value: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(value["status"], json!("ok"));
    assert_eq!(value["server"], json!("byrag-mcp"));
    assert_eq!(value["tools"], json!(14));
}

#[tokio::test]
async fn get_on_the_mcp_route_is_not_allowed() {
    let (_memory, _rag, server) = harness().await;
    let request = axum::http::Request::builder()
        .method("GET")
        .uri("/mcp")
        .body(axum::body::Body::empty())
        .unwrap();
    let (status, _content_type, _body) = http_raw(&server, request).await;
    assert_eq!(status, axum::http::StatusCode::METHOD_NOT_ALLOWED);
}

#[tokio::test]
async fn a_reply_without_a_service_key_is_still_a_valid_tool_result() {
    let memory = Mock::start(&[(
        "GET /v1/memory/status",
        Reply::success(json!({ "mode": "byrag" })),
    )])
    .await;
    let rag = Mock::start(&[]).await;
    let mut config = common::config(&memory, &rag);
    config.memory_key = None;
    config.rag_jwt = None;
    let server = server(config);
    let response = stdio_request(&server, call(11, "memory_status", json!({}))).await;
    assert!(!common::is_error(&response));
    assert_eq!(memory.only().header("x-agent-memory-service-key"), None);
}
