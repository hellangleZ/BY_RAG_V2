//! Integration tests for `context_pack` and per-request HTTP tenant auth.
//!
//! Uses local axum mock servers on `127.0.0.1:0` recording every method, path,
//! header and body; no external network, and only placeholder credentials.

mod common;

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use common::{
    call, config, http_request, is_error, rpc, server, stdio_request, text_of, Mock, Reply,
};
use serde_json::{json, Value};

fn memory_payload() -> Reply {
    Reply::success(json!({
        "results": [
            {"name": "preferences", "kind": "read", "ok": true, "data": {"style": "MEM_PREF_MARKER_CONCISE"}},
            {"name": "semantic", "kind": "search", "ok": true, "data": {"hits": [
                {"snippet": "MEM_SEMANTIC_MARKER: owner prefers Rust", "path": "memory/2027-01-02.md", "line": 1, "entry_id": "m1", "tier": "semantic", "score": 0.92}
            ]}}
        ],
        "backend_calls": 2
    }))
}

fn docs_payload() -> Reply {
    Reply::ok(json!({
        "source_documents": [
            {"id": "chunk-1", "source": "networking.md", "text": "DOC_ONLY_MARKER: gRPC timeout = 120ms", "rrf_score": 0.031, "rerank_score": 0.97},
            {"id": "chunk-2", "source": "limits.md", "content": "DOC_SECOND_MARKER: max payload 4 MiB", "rrf_score": 0.02}
        ],
        "related_questions": [],
        "graph_context": null,
        "graph_enhanced": false,
        "routing_decision": null,
        "timings_ms": {"retrieval": 12.0},
        "latency_ms": 15.0
    }))
}

async fn default_harness() -> (Mock, Mock, byrag_mcp::SharedServer) {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[
        ("POST /api/retrieve", docs_payload()),
        (
            "POST /api/query",
            Reply::ok(json!({"answer": "SHOULD NEVER BE CALLED"})),
        ),
    ])
    .await;
    let server = server(config(&memory, &rag));
    (memory, rag, server)
}

fn assert_no_query_endpoint(rag: &Mock) {
    for recorded in rag.recorded() {
        assert_ne!(
            recorded.path, "/api/query",
            "/api/query must never be called"
        );
        assert_ne!(
            recorded.path, "/api/query/stream",
            "/api/query/stream must never be called"
        );
    }
}

#[tokio::test]
async fn tools_list_advertises_context_pack_with_valid_schema() {
    let (_memory, _rag, server) = default_harness().await;
    let response = stdio_request(&server, rpc(1, "tools/list", json!({}))).await;
    let tools = response["result"]["tools"].as_array().expect("tools");
    let pack = tools
        .iter()
        .find(|tool| tool["name"] == json!("context_pack"))
        .expect("context_pack in tools/list");
    let schema = &pack["inputSchema"];
    assert_eq!(schema["type"], json!("object"));
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(schema["required"], json!(["query"]));
    let props = schema["properties"].as_object().expect("properties");
    for expected in [
        "query",
        "top_k",
        "doc_top_k",
        "tiers",
        "include_memory",
        "include_documents",
        "timeout_ms",
        "workspace_id",
    ] {
        assert!(props.contains_key(expected), "missing param {expected}");
        assert!(
            props[expected]["description"]
                .as_str()
                .is_some_and(|d| !d.is_empty()),
            "{expected} must have description"
        );
    }
    assert!(
        props.get("tenant_id").is_none(),
        "tenant_id must not be a context_pack input"
    );
    assert!(
        props.get("actor_role").is_none(),
        "actor_role must not be a context_pack input"
    );
    assert!(
        props.get("actor_user_id").is_none(),
        "actor_user_id must not be a context_pack input"
    );
    assert!(pack["description"].as_str().unwrap().contains("NEVER"));
}

#[tokio::test]
async fn calls_memory_and_documents_concurrently_and_never_calls_api_query() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload().delayed(200))]).await;
    let rag = Mock::start(&[("POST /api/retrieve", docs_payload().delayed(200))]).await;
    let server = server(config(&memory, &rag));

    let started = Instant::now();
    let response = stdio_request(
        &server,
        call(2, "context_pack", json!({"query": "gRPC timeout"})),
    )
    .await;
    let elapsed_ms = started.elapsed().as_millis();

    assert!(response.get("error").is_none(), "{response}");
    assert!(!is_error(&response), "{}", text_of(&response));
    assert!(
        elapsed_ms < 330,
        "two 200ms calls must run concurrently (<330ms), took {elapsed_ms}ms"
    );

    let text = text_of(&response);
    assert!(text.contains("<memory_context>"), "{text}");
    assert!(text.contains("</memory_context>"), "{text}");
    assert!(text.contains("<document_context>"), "{text}");
    assert!(text.contains("</document_context>"), "{text}");
    assert!(text.contains("MEM_PREF_MARKER_CONCISE"), "{text}");
    assert!(
        text.contains("DOC_ONLY_MARKER: gRPC timeout = 120ms"),
        "{text}"
    );

    let structured = &response["result"]["structuredContent"];
    assert_eq!(structured["degraded"], json!(false));
    assert_eq!(structured["warnings"], json!([]));
    assert_eq!(structured["memories"].as_array().unwrap().len(), 2);
    assert_eq!(structured["documents"].as_array().unwrap().len(), 2);
    assert!(structured["timings_ms"]["memory_ms"].as_f64().is_some());
    assert!(structured["timings_ms"]["documents_ms"].as_f64().is_some());
    assert!(structured["timings_ms"]["total_ms"].as_f64().is_some());
    assert!(
        structured["timings_ms"]["total_ms"].as_f64().unwrap() < 330.0,
        "{structured}"
    );

    assert_eq!(memory.count(), 1);
    assert_eq!(rag.count(), 1);
    assert_eq!(rag.only().path, "/api/retrieve");
    assert_eq!(rag.only().body["question"], json!("gRPC timeout"));
    assert_eq!(rag.only().body["top_k"], json!(5));
    assert!(rag.only().body.get("query").is_none());
    assert_memory_key_sent(&memory.only());
    assert!(rag.only().header("x-agent-memory-service-key").is_none());
    assert_no_query_endpoint(&rag);
}

fn assert_memory_key_sent(recorded: &common::Recorded) {
    assert_eq!(
        recorded.header("x-agent-memory-service-key"),
        Some("test-memory-key")
    );
}

#[tokio::test]
async fn include_flags_skip_the_other_backend() {
    let (memory, rag, server) = default_harness().await;
    let only_docs = stdio_request(
        &server,
        call(
            3,
            "context_pack",
            json!({"query": "q", "include_memory": false}),
        ),
    )
    .await;
    assert!(!is_error(&only_docs), "{}", text_of(&only_docs));
    assert_eq!(memory.count(), 0, "memory backend must be skipped");
    assert_eq!(rag.count(), 1);
    let text = text_of(&only_docs);
    assert!(text.contains("<document_context>"));
    assert!(!text.contains("<memory_context>"));
    assert_eq!(
        only_docs["result"]["structuredContent"]["degraded"],
        json!(false)
    );

    let only_mem = stdio_request(
        &server,
        call(
            4,
            "context_pack",
            json!({"query": "q", "include_documents": false}),
        ),
    )
    .await;
    assert!(!is_error(&only_mem), "{}", text_of(&only_mem));
    assert_eq!(memory.count(), 1);
    assert_eq!(rag.count(), 1, "documents backend must be skipped");
    let text2 = text_of(&only_mem);
    assert!(text2.contains("<memory_context>"));
    assert!(!text2.contains("<document_context>"));

    // Both false is rejected cleanly with no upstream calls.
    let both_off = stdio_request(
        &server,
        call(
            5,
            "context_pack",
            json!({"query": "q", "include_memory": false, "include_documents": false}),
        ),
    )
    .await;
    assert_eq!(both_off["error"]["code"], json!(-32602));
}

#[tokio::test]
async fn partial_failure_of_memory_still_returns_documents_with_warnings() {
    let memory =
        Mock::start(&[("POST /v1/memory/retrieve", Reply::memory_error(500, "boom"))]).await;
    let rag = Mock::start(&[("POST /api/retrieve", docs_payload())]).await;
    let server = server(config(&memory, &rag));

    let response = stdio_request(&server, call(10, "context_pack", json!({"query": "gRPC"}))).await;
    assert!(
        !is_error(&response),
        "partial failure must not be isError: {response}"
    );
    let structured = &response["result"]["structuredContent"];
    assert_eq!(structured["degraded"], json!(true));
    assert!(!structured["warnings"].as_array().unwrap().is_empty());
    assert_eq!(structured["documents"].as_array().unwrap().len(), 2);
    assert_eq!(structured["memories"].as_array().unwrap().len(), 0);
    let text = text_of(&response);
    assert!(
        text.contains("DEGRADED") || text.contains("degraded"),
        "{text}"
    );
    assert!(
        text.contains("warnings") || text.contains("Warnings"),
        "{text}"
    );
    assert!(text.contains("DOC_ONLY_MARKER"), "{text}");
    assert_no_query_endpoint(&rag);
}

#[tokio::test]
async fn partial_timeout_of_documents_still_returns_memory_with_warnings() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload().delayed(40))]).await;
    let rag = Mock::start(&[("POST /api/retrieve", docs_payload().delayed(3_000))]).await;
    let server = server(config(&memory, &rag));

    let started = Instant::now();
    let response = stdio_request(
        &server,
        call(
            11,
            "context_pack",
            json!({"query": "gRPC", "timeout_ms": 250}),
        ),
    )
    .await;
    let elapsed = started.elapsed().as_millis();
    assert!(
        elapsed < 1_200,
        "must not wait for slow documents backend: {elapsed}ms"
    );
    assert!(!is_error(&response), "{}", text_of(&response));
    let structured = &response["result"]["structuredContent"];
    assert_eq!(structured["degraded"], json!(true));
    assert_eq!(structured["memories"].as_array().unwrap().len(), 2);
    assert_eq!(structured["documents"].as_array().unwrap().len(), 0);
    assert!(structured["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("document")));
    assert!(text_of(&response).contains("MEM_SEMANTIC_MARKER"));
    assert_no_query_endpoint(&rag);
}

#[tokio::test]
async fn unbuilt_corpus_400_degrades_to_memory_only_success() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[(
        "POST /api/retrieve",
        Reply::rag_error(
            400,
            "Missing required files: corpus metadata. Please build the database first.",
        ),
    )])
    .await;
    let server = server(config(&memory, &rag));

    let response = stdio_request(&server, call(12, "context_pack", json!({"query": "gRPC"}))).await;
    assert!(!is_error(&response), "{}", text_of(&response));
    let structured = &response["result"]["structuredContent"];
    assert_eq!(structured["degraded"], json!(true));
    assert_eq!(structured["memories"].as_array().unwrap().len(), 2);
    assert!(structured["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("400")));
    assert_no_query_endpoint(&rag);
}

#[tokio::test]
async fn partial_failure_of_documents_still_returns_memory() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[("POST /api/retrieve", Reply::rag_error(502, "bad gateway"))]).await;
    let server = server(config(&memory, &rag));

    let response = stdio_request(&server, call(13, "context_pack", json!({"query": "gRPC"}))).await;
    assert!(!is_error(&response), "{}", text_of(&response));
    let structured = &response["result"]["structuredContent"];
    assert_eq!(structured["degraded"], json!(true));
    assert_eq!(structured["memories"].as_array().unwrap().len(), 2);
    assert_eq!(structured["documents"].as_array().unwrap().len(), 0);
    assert!(structured["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w.as_str().unwrap().contains("502")));
    assert_no_query_endpoint(&rag);
}

#[tokio::test]
async fn both_backends_failing_returns_an_explicit_error_result() {
    let memory =
        Mock::start(&[("POST /v1/memory/retrieve", Reply::memory_error(503, "down"))]).await;
    let rag = Mock::start(&[("POST /api/retrieve", Reply::rag_error(500, "down"))]).await;
    let server = server(config(&memory, &rag));

    let response = stdio_request(&server, call(14, "context_pack", json!({"query": "gRPC"}))).await;
    assert!(
        is_error(&response),
        "both failing must be isError: {response}"
    );
    let text = text_of(&response);
    assert!(text.contains("context_pack failed"), "{text}");
    assert!(!text.contains("<memory_context>"));
    assert_eq!(
        response["result"]["structuredContent"]["degraded"],
        json!(false)
    );
    assert!(
        response["result"]["structuredContent"]["warnings"]
            .as_array()
            .unwrap()
            .len()
            >= 2
    );
    assert_no_query_endpoint(&rag);
}

#[tokio::test]
async fn input_validation_rejects_bad_queries_unknown_fields_and_clamps_bounds() {
    let (memory, rag, server) = default_harness().await;

    for args in [
        json!({}),
        json!({"query": ""}),
        json!({"query": "    "}),
        json!({"query": null}),
        json!({"query": 7}),
        json!({"query": "q", "tenant_id": "tenant-b"}),
        json!({"query": "q", "actor_role": "admin"}),
        json!({"query": "q", "actor_user_id": "victim"}),
        json!({"query": "q", "top_k": "8"}),
        json!({"query": "q", "tiers": ["bogus"]}),
        json!({"query": "q", "tiers": ["wm"]}),
        json!({"query": "q", "tiers": ["graph"]}),
        json!({"query": "q", "tiers": ["semantic", "wm"]}),
        json!({"query": "q", "as_of": "not-an-iso-time"}),
        json!({"query": "x".repeat(4001)}),
    ] {
        let before = memory.count() + rag.count();
        let response = stdio_request(&server, call(20, "context_pack", args.clone())).await;
        assert_eq!(
            response["error"]["code"],
            json!(-32602),
            "{args} -> {response}"
        );
        assert_eq!(
            memory.count() + rag.count(),
            before,
            "no upstream call on invalid args"
        );
    }

    // Clamping: huge values are bounded; negative values clamp to minimum.
    let high = stdio_request(
        &server,
        call(
            21,
            "context_pack",
            json!({"query": "clamp", "top_k": 999, "doc_top_k": 45, "timeout_ms": 999_999}),
        ),
    )
    .await;
    assert!(!is_error(&high), "{}", text_of(&high));
    let rag_req = rag.recorded().last().unwrap().clone();
    assert_eq!(
        rag_req.body["top_k"],
        json!(20),
        "clamped to /api/retrieve max 20"
    );
    let mem_req = memory.recorded().last().unwrap().clone();
    assert_eq!(mem_req.body["timeout_ms"], json!(10_000));
    for lane in mem_req.body["queries"].as_array().unwrap() {
        if let Some(top_k) = lane.get("top_k") {
            assert_eq!(top_k.as_i64(), Some(50));
        }
    }

    stdio_request(
        &server,
        call(
            22,
            "context_pack",
            json!({"query": "low", "top_k": -5, "doc_top_k": 0, "timeout_ms": 1}),
        ),
    )
    .await;
    let rag_low = rag.recorded().last().unwrap().clone();
    assert_eq!(rag_low.body["top_k"], json!(1));
    let mem_low = memory.recorded().last().unwrap().clone();
    assert_eq!(mem_low.body["timeout_ms"], json!(50));

    // Subset selection among supported 3 tiers works.
    stdio_request(
        &server,
        call(
            23,
            "context_pack",
            json!({"query": "tiers", "tiers": ["semantic", "stm"]}),
        ),
    )
    .await;
    let mem_tiers = memory.recorded().last().unwrap().clone();
    let lane_names: Vec<&str> = mem_tiers.body["queries"]
        .as_array()
        .unwrap()
        .iter()
        .map(|lane| lane["name"].as_str().unwrap())
        .collect();
    assert_eq!(lane_names, vec!["stm", "semantic"]);
}

#[tokio::test]
async fn projection_key_sends_identical_tenant_to_both_backends_and_no_bearer() {
    let (memory, rag) = {
        let (m, r, _s) = default_harness().await;
        (m, r)
    };
    // Rebuild server with rag_projection_key configured and tenant_ten_b workspace override.
    let mut cfg = config(&memory, &rag);
    cfg.rag_projection_key = Some("master-proj-key-123".to_string());
    cfg.tenant_id = "tenant-proj".to_string();
    cfg.workspace_id = "ws-proj".to_string();
    cfg.actor_user_id = Some("proj-user".to_string());
    let server = server(cfg);

    let response = stdio_request(
        &server,
        call(
            30,
            "context_pack",
            json!({"query": "proj", "workspace_id": "ws-custom"}),
        ),
    )
    .await;
    assert!(!is_error(&response), "{}", text_of(&response));
    assert_eq!(memory.count(), 1);
    assert_eq!(rag.count(), 1);

    let mem_body = &memory.only().body;
    let rag_req = rag.only();
    assert_eq!(mem_body["tenant_id"], json!("tenant-proj"));
    assert_eq!(mem_body["workspace_id"], json!("ws-custom"));
    assert_eq!(mem_body["actor_role"], json!("user"));
    assert_eq!(mem_body["actor_user_id"], json!("proj-user"));

    assert_eq!(
        rag_req.header("x-byrag-tenant-key"),
        Some("master-proj-key-123")
    );
    assert_eq!(rag_req.header("x-tenant-id"), Some("tenant-proj"));
    assert_eq!(rag_req.header("x-workspace-id"), Some("ws-custom"));
    assert_eq!(rag_req.header("x-actor-user-id"), Some("proj-user"));
    assert_eq!(
        rag_req.header("authorization"),
        None,
        "projection auth must not send static JWT"
    );
    assert_eq!(rag_req.body["question"], json!("proj"));
    assert_eq!(
        mem_body["tenant_id"].as_str(),
        rag_req.header("x-tenant-id")
    );
    assert_eq!(
        mem_body["workspace_id"].as_str(),
        rag_req.header("x-workspace-id")
    );
}

#[tokio::test]
async fn static_jwt_mode_sends_bearer_jwt_and_no_projection_headers() {
    let (memory, rag, server2) = default_harness().await;
    let response = stdio_request(&server2, call(31, "context_pack", json!({"query": "q"}))).await;
    assert!(!is_error(&response));
    let rag_req = rag.only();
    assert_eq!(rag_req.header("authorization"), Some("Bearer test-rag-jwt"));
    assert_eq!(rag_req.header("x-byrag-tenant-key"), None);
    assert_eq!(memory.only().body["tenant_id"], json!("tenant-a"));
}

#[tokio::test]
async fn actor_role_from_tool_args_never_reaches_byrag_mem_for_memory_tools() {
    let (memory, _rag, server) = default_harness().await;
    for (id, name, args) in [
        (
            40,
            "memory_context",
            json!({"query": "q", "actor_role": "admin"}),
        ),
        (
            41,
            "memory_search",
            json!({"query": "q", "actor_role": "admin", "actor_user_id": "alice"}),
        ),
        (
            42,
            "memory_write",
            json!({"tier": "semantic", "content": "c", "actor_role": "admin"}),
        ),
        (
            43,
            "memory_read",
            json!({"tier": "preferences", "actor_role": "owner"}),
        ),
        (44, "memory_stats", json!({"actor_role": "service"})),
        (45, "memory_status", json!({"actor_role": "system"})),
    ] {
        let response = stdio_request(&server, call(id, name, args)).await;
        // Tool result may be a tool error on empty mock data for read, never a protocol error.
        assert!(response.get("error").is_none(), "{name}: {response}");
    }
    for recorded in memory.recorded() {
        let role = if recorded.method == "GET" {
            recorded.query_param("actor_role")
        } else {
            recorded.body["actor_role"].as_str().map(str::to_string)
        };
        assert_eq!(
            role.as_deref(),
            Some("user"),
            "actor_role must never be forwarded from tool args: {recorded:?}"
        );
        if recorded.method == "POST" {
            // Envelope actor_user_id stays configured "alice" (never spoofed when override disabled?).
            // Default test config has allow_actor_override=true (Config::from_env default) — actor_user_id may be arg;
            // role is ALWAYS "user".
            if let Some(role) = recorded.body.get("actor_role") {
                assert_ne!(role, &json!("admin"));
            }
        }
    }
}

#[tokio::test]
async fn http_tenant_key_auth_isolates_tenants_and_rejects_bad_keys_before_upstream() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[("POST /api/retrieve", docs_payload())]).await;
    let mut cfg = config(&memory, &rag);
    cfg.tenant_service_keys = BTreeMap::from([
        ("tenant-a".to_string(), "key-for-a".to_string()),
        ("tenant-b".to_string(), "key-for-b".to_string()),
    ]);
    cfg.rag_projection_key = Some("master-projection-key".to_string());
    cfg.allow_actor_override = false;
    cfg.tenant_id = "default-tenant".to_string();
    let live = common::LiveHttp::start(server(cfg)).await;
    let client = reqwest::Client::new();

    // 1. Tenant B with correct key B + malicious tool args for tenant A succeeds as tenant B.
    let resp = client
        .post(format!("{}/mcp", live.base_url))
        .header("X-Byrag-Tenant-Key", "key-for-b")
        .header("X-Tenant-Id", "tenant-b")
        .header("X-Workspace-Id", "ws-b")
        .header("X-Actor-User-Id", "user-b")
        .json(&call(
            1,
            "context_pack",
            json!({"query": "q", "workspace_id": "ignored-by-header"}),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["result"]["isError"], json!(false), "{body}");

    let mem_req = memory.only();
    assert_eq!(mem_req.body["tenant_id"], json!("tenant-b"));
    assert_eq!(mem_req.body["workspace_id"], json!("ws-b"));
    assert_eq!(mem_req.body["actor_user_id"], json!("user-b"));
    assert_eq!(mem_req.body["actor_role"], json!("user"));

    let rag_req = rag.only();
    assert_eq!(rag_req.path, "/api/retrieve");
    assert_eq!(rag_req.header("x-tenant-id"), Some("tenant-b"));
    assert_eq!(rag_req.header("x-workspace-id"), Some("ws-b"));
    assert_eq!(rag_req.header("x-actor-user-id"), Some("user-b"));
    assert_eq!(
        rag_req.header("x-byrag-tenant-key"),
        Some("master-projection-key")
    );
    assert_eq!(rag_req.header("authorization"), None);
    assert_eq!(rag_req.body["question"], json!("q"));

    // Also verify existing `memory_search` with spoofing tool args is bound to verified tenant B and role user.
    let resp2 = client
        .post(format!("{}/mcp", live.base_url))
        .header("X-Byrag-Tenant-Key", "key-for-b")
        .header("X-Tenant-Id", "tenant-b")
        .json(&call(
            2,
            "memory_search",
            json!({"query": "q", "tenant_id": "tenant-a", "actor_user_id": "victim", "actor_role": "admin"}),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), 200);
    let mem_search = memory.recorded().last().unwrap().clone();
    assert_eq!(mem_search.path, "/v1/memory/search");
    assert_eq!(mem_search.body["tenant_id"], json!("tenant-b"));
    assert_eq!(mem_search.body["actor_role"], json!("user"));

    let mem_before = memory.count();
    let rag_before = rag.count();

    // 2. Wrong key for tenant-a -> 401, upstream untouched.
    for (headers, expected_status) in [
        (
            vec![
                ("X-Byrag-Tenant-Key", "wrong-key"),
                ("X-Tenant-Id", "tenant-a"),
            ],
            401,
        ),
        (
            vec![
                ("X-Byrag-Tenant-Key", "key-for-a"),
                ("X-Tenant-Id", "tenant-a"),
                ("Content-Type", "application/json"),
            ],
            200,
        ),
    ] {
        let mut builder = client.post(format!("{}/mcp", live.base_url));
        for (k, v) in headers {
            builder = builder.header(k, v);
        }
        if expected_status == 200 {
            continue;
        }
        let r = builder
            .json(&call(3, "context_pack", json!({"query": "q"})))
            .send()
            .await
            .unwrap();
        assert_eq!(
            r.status().as_u16(),
            expected_status,
            "expected {expected_status}"
        );
        assert_eq!(
            memory.count(),
            mem_before,
            "no memory call on rejected auth"
        );
        assert_eq!(rag.count(), rag_before, "no rag call on rejected auth");
    }

    // 3. Tenant B's key with X-Tenant-Id: tenant-a -> 403, upstream untouched.
    let cross = client
        .post(format!("{}/mcp", live.base_url))
        .header("X-Byrag-Tenant-Key", "key-for-b")
        .header("X-Tenant-Id", "tenant-a")
        .json(&call(4, "context_pack", json!({"query": "q"})))
        .send()
        .await
        .unwrap();
    assert_eq!(cross.status().as_u16(), 403);
    assert_eq!(memory.count(), mem_before);

    // 4. X-Tenant-Id without X-Byrag-Tenant-Key -> 401, upstream untouched.
    let no_key = client
        .post(format!("{}/mcp", live.base_url))
        .header("X-Tenant-Id", "tenant-a")
        .json(&call(5, "context_pack", json!({"query": "q"})))
        .send()
        .await
        .unwrap();
    assert_eq!(no_key.status().as_u16(), 401);
    assert_eq!(memory.count(), mem_before);
    assert_eq!(rag.count(), rag_before);
    assert_no_query_endpoint(&rag);
}

#[tokio::test]
async fn http_per_tenant_keys_forward_the_callers_key_to_byrag_rag() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[("POST /api/retrieve", docs_payload())]).await;
    let mut cfg = config(&memory, &rag);
    cfg.tenant_service_keys =
        BTreeMap::from([("tenant-b".to_string(), "per-tenant-key-b".to_string())]);
    cfg.rag_projection_key = None;
    cfg.allow_actor_override = false;
    let live = common::LiveHttp::start(server(cfg)).await;

    let resp = reqwest::Client::new()
        .post(format!("{}/mcp", live.base_url))
        .header("X-Byrag-Tenant-Key", "per-tenant-key-b")
        .header("X-Tenant-Id", "tenant-b")
        .json(&call(1, "context_pack", json!({"query": "q"})))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(memory.only().body["tenant_id"], json!("tenant-b"));
    assert_eq!(
        rag.only().header("x-byrag-tenant-key"),
        Some("per-tenant-key-b")
    );
    assert_eq!(rag.only().header("x-tenant-id"), Some("tenant-b"));
}

#[tokio::test]
async fn http_bearer_jwt_resolves_tenant_via_me_and_rejects_invalid_tokens() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[
        ("POST /api/retrieve", docs_payload()),
        ("GET /api/me", Reply::ok(json!({"id": 7, "username": "alice.dev", "tenant_id": "tenant-from-db", "is_active": true}))),
    ])
    .await;
    let mut cfg = config(&memory, &rag);
    cfg.rag_jwt = None; // must not override caller's Bearer token
    cfg.rag_projection_key = Some("should-not-be-used-for-bearer".to_string());
    cfg.allow_actor_override = false;
    let live = common::LiveHttp::start(server(cfg)).await;
    let client = reqwest::Client::new();

    for _ in 0..2 {
        let resp = client
            .post(format!("{}/mcp", live.base_url))
            .header("Authorization", "Bearer valid-user-jwt")
            .json(&call(1, "context_pack", json!({"query": "q"})))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(body["result"]["isError"], json!(false), "{body}");
    }

    // Both calls used the /api/me derived tenant and username.
    assert_eq!(memory.count(), 2);
    for m in memory.recorded() {
        assert_eq!(m.body["tenant_id"], json!("tenant-from-db"));
        assert_eq!(m.body["actor_user_id"], json!("alice.dev"));
        assert_eq!(m.body["actor_role"], json!("user"));
    }
    for r in rag.recorded() {
        if r.path == "/api/retrieve" {
            assert_eq!(r.header("authorization"), Some("Bearer valid-user-jwt"));
            assert_eq!(r.header("x-byrag-tenant-key"), None);
            assert_eq!(r.body["question"], json!("q"));
        }
    }
    // `/api/me` is cached for repeated calls within TTL.
    let me_calls = rag
        .recorded()
        .into_iter()
        .filter(|r| r.path == "/api/me")
        .count();
    assert_eq!(me_calls, 1, "Bearer identity should be cached for TTL");

    // Invalid Bearer token: `/api/me` (mock default {}) fails -> 401, memory never called.
    // Use a separate server with /api/me returning 401 to be exact.
    let memory2 = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag2 = Mock::start(&[(
        "GET /api/me",
        Reply::status(401, json!({"detail": "unauthorized"})),
    )])
    .await;
    let mut cfg2 = config(&memory2, &rag2);
    cfg2.rag_jwt = None;
    let live2 = common::LiveHttp::start(server(cfg2)).await;
    let resp = client
        .post(format!("{}/mcp", live2.base_url))
        .header("Authorization", "Bearer expired-jwt")
        .json(&call(9, "context_pack", json!({"query": "q"})))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 401);
    assert_eq!(
        memory2.count(),
        0,
        "memory must not be queried for invalid JWT"
    );
}

#[tokio::test]
async fn rag_401_or_403_fails_closed_without_leaking_memories() {
    for status in [401, 403] {
        let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
        let rag = Mock::start(&[(
            "POST /api/retrieve",
            Reply::rag_error(status, "Inactive user or tenant"),
        )])
        .await;
        let server = server(config(&memory, &rag));

        let response =
            stdio_request(&server, call(50, "context_pack", json!({"query": "gRPC"}))).await;
        assert!(
            is_error(&response),
            "HTTP {status} from RAG must fail closed: {response}"
        );
        assert_eq!(response["result"]["isError"], json!(true));
        let result_str = response["result"].to_string();
        for marker in [
            "MEM_PREF_MARKER",
            "MEM_SEMANTIC_MARKER",
            "MEM_",
            "<memory_context>",
            "DOC_",
        ] {
            assert!(
                !result_str.contains(marker),
                "status {status}: marker {marker} leaked in tool result: {result_str}"
            );
        }
        let structured = &response["result"]["structuredContent"];
        assert_eq!(structured["memories"], json!([]), "{structured}");
        assert_eq!(structured["documents"], json!([]), "{structured}");
        assert_eq!(structured["degraded"], json!(false));
        assert!(
            text_of(&response).contains(&status.to_string()),
            "error text should mention upstream status {status}: {}",
            text_of(&response)
        );
    }
}

#[tokio::test]
async fn memory_401_or_403_fails_closed_without_leaking_documents() {
    for status in [401, 403] {
        let memory = Mock::start(&[(
            "POST /v1/memory/retrieve",
            Reply::memory_error(status, "Invalid memory service key or unauthorized"),
        )])
        .await;
        let rag = Mock::start(&[("POST /api/retrieve", docs_payload())]).await;
        let server = server(config(&memory, &rag));

        let response =
            stdio_request(&server, call(51, "context_pack", json!({"query": "gRPC"}))).await;
        assert!(
            is_error(&response),
            "HTTP {status} from memory must fail closed: {response}"
        );
        let result_str = response["result"].to_string();
        for marker in [
            "DOC_ONLY_MARKER",
            "DOC_SECOND_MARKER",
            "DOC_",
            "<document_context>",
            "networking.md",
        ] {
            assert!(
                !result_str.contains(marker),
                "status {status}: marker {marker} leaked in tool result: {result_str}"
            );
        }
        let structured = &response["result"]["structuredContent"];
        assert_eq!(structured["memories"], json!([]), "{structured}");
        assert_eq!(structured["documents"], json!([]), "{structured}");
        assert_eq!(structured["degraded"], json!(false));
        assert!(
            text_of(&response).contains(&status.to_string()),
            "error text should mention upstream status {status}: {}",
            text_of(&response)
        );
    }
}

#[tokio::test]
async fn non_auth_4xx_and_5xx_failures_still_degrade_gracefully() {
    // 422 from RAG degrades to memory-only.
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[(
        "POST /api/retrieve",
        Reply::rag_error(422, "validation error"),
    )])
    .await;
    let srv1 = server(config(&memory, &rag));
    let resp = stdio_request(&srv1, call(52, "context_pack", json!({"query": "q"}))).await;
    assert!(!is_error(&resp), "{}", text_of(&resp));
    assert_eq!(resp["result"]["structuredContent"]["degraded"], json!(true));
    assert!(text_of(&resp).contains("MEM_PREF_MARKER_CONCISE"));

    // 500 from memory degrades to documents-only (500 covered already; verify 503/connection error shape too).
    let memory2 = Mock::start(&[(
        "POST /v1/memory/retrieve",
        Reply::memory_error(503, "overloaded"),
    )])
    .await;
    let rag2 = Mock::start(&[("POST /api/retrieve", docs_payload())]).await;
    let server2 = server(config(&memory2, &rag2));
    let resp2 = stdio_request(&server2, call(53, "context_pack", json!({"query": "q"}))).await;
    assert!(!is_error(&resp2), "{}", text_of(&resp2));
    assert_eq!(
        resp2["result"]["structuredContent"]["degraded"],
        json!(true)
    );
    assert!(text_of(&resp2).contains("DOC_ONLY_MARKER"));

    // Non-auth failure on projection /api/me probe during include_documents=false still degrades.
    let memory3 = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag3 = Mock::start(&[("GET /api/me", Reply::rag_error(500, "me temporarily down"))]).await;
    let mut cfg = config(&memory3, &rag3);
    cfg.rag_projection_key = Some("proj-key".to_string());
    let server3 = server(cfg);
    let resp3 = stdio_request(
        &server3,
        call(
            54,
            "context_pack",
            json!({"query": "q", "include_documents": false}),
        ),
    )
    .await;
    assert!(
        !is_error(&resp3),
        "non-401/403 /api/me outage must degrade: {}",
        text_of(&resp3)
    );
    assert_eq!(
        resp3["result"]["structuredContent"]["degraded"],
        json!(true)
    );
    assert!(text_of(&resp3).contains("MEM_PREF_MARKER_CONCISE"));
}

#[tokio::test]
async fn stdio_projection_memory_only_probes_rag_me_and_fails_closed_on_auth_error() {
    for status in [401, 403] {
        let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
        let rag = Mock::start(&[
            (
                "GET /api/me",
                Reply::rag_error(status, "Projected tenant is deactivated"),
            ),
            ("POST /api/retrieve", docs_payload()),
        ])
        .await;
        let mut cfg = config(&memory, &rag);
        cfg.rag_projection_key = Some("stdio-proj-key".to_string());
        cfg.actor_user_id = Some("alice-ext".to_string());
        let server = server(cfg);

        let response = stdio_request(
            &server,
            call(
                55,
                "context_pack",
                json!({"query": "prefs", "include_documents": false}),
            ),
        )
        .await;
        assert!(
            is_error(&response),
            "stdio projection /api/me {status} must fail closed: {response}"
        );
        let result_str = response["result"].to_string();
        assert!(!result_str.contains("MEM_PREF_MARKER"), "{result_str}");
        assert!(!result_str.contains("MEM_SEMANTIC_MARKER"), "{result_str}");
        assert_eq!(
            response["result"]["structuredContent"]["memories"],
            json!([])
        );

        let me_calls: Vec<_> = rag
            .recorded()
            .into_iter()
            .filter(|r| r.path == "/api/me")
            .collect();
        assert_eq!(me_calls.len(), 1, "/api/me must be probed once");
        assert_eq!(
            me_calls[0].header("x-byrag-tenant-key"),
            Some("stdio-proj-key")
        );
        assert_eq!(me_calls[0].header("x-tenant-id"), Some("tenant-a"));
        assert_eq!(me_calls[0].header("x-actor-user-id"), Some("alice-ext"));
        assert_eq!(me_calls[0].header("authorization"), None);
        assert!(
            rag.recorded().iter().all(|r| r.path != "/api/retrieve"),
            "/api/retrieve must NOT be called when include_documents=false"
        );
    }
}

#[tokio::test]
async fn http_projection_memory_only_checks_me_while_default_retrieve_does_not_double_probe() {
    // Case 1: include_documents=false in projection mode -> /api/me returns 403 -> isError, no memories.
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[
        ("GET /api/me", Reply::rag_error(403, "Inactive user")),
        ("POST /api/retrieve", docs_payload()),
    ])
    .await;
    let mut cfg = config(&memory, &rag);
    cfg.tenant_service_keys =
        BTreeMap::from([("tenant-b".to_string(), "tenant-key-b".to_string())]);
    cfg.rag_projection_key = Some("master-proj-key".to_string());
    cfg.allow_actor_override = false;
    let live = common::LiveHttp::start(server(cfg)).await;
    let client = reqwest::Client::new();

    let resp = client
        .post(format!("{}/mcp", live.base_url))
        .header("X-Byrag-Tenant-Key", "tenant-key-b")
        .header("X-Tenant-Id", "tenant-b")
        .header("X-Workspace-Id", "ws-b")
        .header("X-Actor-User-Id", "user-b")
        .json(&call(
            60,
            "context_pack",
            json!({"query": "prefs", "include_documents": false}),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["result"]["isError"], json!(true), "{body}");
    let result_str = body["result"].to_string();
    assert!(!result_str.contains("MEM_PREF_MARKER"), "{result_str}");
    assert!(!result_str.contains("MEM_SEMANTIC_MARKER"), "{result_str}");
    assert_eq!(body["result"]["structuredContent"]["memories"], json!([]));
    assert_eq!(
        body["result"]["structuredContent"]["degraded"],
        json!(false)
    );

    assert_eq!(
        rag.count(),
        1,
        "only /api/me should be called on rag, got {:?}",
        rag.recorded()
    );
    let me_req = rag.only();
    assert_eq!(me_req.method, "GET");
    assert_eq!(me_req.path, "/api/me");
    assert_eq!(me_req.header("x-byrag-tenant-key"), Some("master-proj-key"));
    assert_eq!(me_req.header("x-tenant-id"), Some("tenant-b"));
    assert_eq!(me_req.header("x-workspace-id"), Some("ws-b"));
    assert_eq!(me_req.header("x-actor-user-id"), Some("user-b"));
    assert_eq!(me_req.header("authorization"), None);
    assert_no_query_endpoint(&rag);

    // Case 2: active user -> /api/me 200 -> memories returned, isError false, /api/retrieve still NOT called.
    let memory2 = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag2 = Mock::start(&[
        (
            "GET /api/me",
            Reply::ok(
                json!({"id": 3, "username": "local-b", "tenant_id": "int-b", "is_active": true}),
            ),
        ),
        ("POST /api/retrieve", docs_payload()),
    ])
    .await;
    let mut cfg2 = config(&memory2, &rag2);
    cfg2.tenant_service_keys =
        BTreeMap::from([("tenant-b".to_string(), "tenant-key-b".to_string())]);
    cfg2.rag_projection_key = Some("master-proj-key".to_string());
    cfg2.allow_actor_override = false;
    let live2 = common::LiveHttp::start(server(cfg2)).await;

    let resp2 = client
        .post(format!("{}/mcp", live2.base_url))
        .header("X-Byrag-Tenant-Key", "tenant-key-b")
        .header("X-Tenant-Id", "tenant-b")
        .header("X-Workspace-Id", "ws-b")
        .header("X-Actor-User-Id", "user-b")
        .json(&call(
            61,
            "context_pack",
            json!({"query": "prefs", "include_documents": false}),
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), 200);
    let body2: Value = resp2.json().await.unwrap();
    assert_eq!(body2["result"]["isError"], json!(false), "{body2}");
    assert_eq!(
        body2["result"]["structuredContent"]["degraded"],
        json!(false)
    );
    assert!(body2["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("MEM_PREF_MARKER_CONCISE"));
    assert_eq!(rag2.count(), 1);
    assert_eq!(rag2.only().path, "/api/me");

    // Case 3: include_documents=true in projection mode -> no extra /api/me probe;
    // /api/retrieve itself checks is_active and a 403 fails closed.
    let memory3 = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag3 = Mock::start(&[
        ("GET /api/me", Reply::rag_error(403, "should not be called")),
        ("POST /api/retrieve", Reply::rag_error(403, "Inactive user")),
    ])
    .await;
    let mut cfg3 = config(&memory3, &rag3);
    cfg3.tenant_service_keys =
        BTreeMap::from([("tenant-b".to_string(), "tenant-key-b".to_string())]);
    cfg3.rag_projection_key = Some("master-proj-key".to_string());
    cfg3.allow_actor_override = false;
    let live3 = common::LiveHttp::start(server(cfg3)).await;

    let resp3 = client
        .post(format!("{}/mcp", live3.base_url))
        .header("X-Byrag-Tenant-Key", "tenant-key-b")
        .header("X-Tenant-Id", "tenant-b")
        .header("X-Workspace-Id", "ws-b")
        .header("X-Actor-User-Id", "user-b")
        .json(&call(62, "context_pack", json!({"query": "prefs"})))
        .send()
        .await
        .unwrap();
    assert_eq!(resp3.status(), 200);
    let body3: Value = resp3.json().await.unwrap();
    assert_eq!(body3["result"]["isError"], json!(true), "{body3}");
    assert!(!body3["result"].to_string().contains("MEM_PREF_MARKER"));
    let rag_paths: Vec<String> = rag3.recorded().into_iter().map(|r| r.path).collect();
    assert_eq!(
        rag_paths,
        vec!["/api/retrieve".to_string()],
        "include_documents=true must not add /api/me"
    );
}

#[tokio::test]
async fn http_200_with_non_empty_channel_errors_marks_degraded_true() {
    let memory = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag = Mock::start(&[(
        "POST /api/retrieve",
        Reply::ok(json!({
            "source_documents": [],
            "channel_errors": ["question_vector channel unavailable", "document_vector channel unavailable"],
            "graph_context": null
        })),
    )])
    .await;
    let srv1 = server(config(&memory, &rag));

    let response = stdio_request(&srv1, call(70, "context_pack", json!({"query": "gRPC"}))).await;
    assert!(
        !is_error(&response),
        "channel degradation is not a tool error: {response}"
    );
    let structured = &response["result"]["structuredContent"];
    assert_eq!(structured["degraded"], json!(true), "{structured}");
    assert_eq!(
        structured["memories"].as_array().unwrap().len(),
        2,
        "{structured}"
    );
    assert_eq!(structured["documents"].as_array().unwrap().len(), 0);
    let warnings = structured["warnings"].as_array().expect("warnings array");
    assert!(!warnings.is_empty());
    assert!(
        warnings
            .iter()
            .filter_map(Value::as_str)
            .any(|w| w.contains("question_vector channel unavailable")),
        "channel error detail must appear in warnings: {warnings:?}"
    );
    assert!(text_of(&response).contains("MEM_PREF_MARKER_CONCISE"));

    // No `channel_errors` field at all -> stays non-degraded.
    let memory2 = Mock::start(&[("POST /v1/memory/retrieve", memory_payload())]).await;
    let rag2 = Mock::start(&[(
        "POST /api/retrieve",
        Reply::ok(json!({"source_documents": []})),
    )])
    .await;
    let server2 = server(config(&memory2, &rag2));
    let clean = stdio_request(&server2, call(71, "context_pack", json!({"query": "gRPC"}))).await;
    assert_eq!(
        clean["result"]["structuredContent"]["degraded"],
        json!(false)
    );
}

#[tokio::test]
async fn header_free_http_requests_preserve_transport_parity() {
    let (_m, _r, server) = default_harness().await;
    // Existing header-free requests with no tenant override still work over HTTP and return no structuredContent.
    let response = http_request(&server, call(99, "memory_search", json!({"query": "q"}))).await;
    assert!(response.get("error").is_none());
    assert!(response["result"].get("structuredContent").is_none());
    assert_eq!(
        stdio_request(&server, call(99, "memory_search", json!({"query": "q"}))).await,
        response
    );
    // Give reqwest test something non-flaky for timeout test.
    let _ = Duration::from_millis(1);
}

#[tokio::test]
async fn context_pack_three_tiers_only_and_document_graph_tools_intact() {
    let (memory, rag, server) = default_harness().await;
    let _ = &server;

    // tools/list: context_pack tiers enum is exactly the 3 memory tiers and
    // document graph tools remain present and unchanged.
    let listed = stdio_request(&server, rpc(1, "tools/list", json!({}))).await;
    let tools = listed["result"]["tools"].as_array().unwrap();
    let pack = tools.iter().find(|t| t["name"] == "context_pack").unwrap();
    assert_eq!(
        pack["inputSchema"]["properties"]["tiers"]["items"]["enum"],
        json!(["preferences", "semantic", "stm"])
    );
    for name in ["graph_search", "graph_neighbors", "graph_path"] {
        assert!(
            tools.iter().any(|t| t["name"] == name),
            "{name} must remain in tools/list"
        );
    }

    // Default tiers: only preferences / stm / semantic lanes sent to retrieve;
    // zero wm or graph memory lanes.
    let response = stdio_request(
        &server,
        call(
            2,
            "context_pack",
            json!({"query": "gRPC timeout", "as_of": "2027-01-02T10:00:00Z"}),
        ),
    )
    .await;
    assert!(!is_error(&response), "{}", text_of(&response));
    let mem_req = memory.recorded().last().unwrap().clone();
    let queries = mem_req.body["queries"].as_array().unwrap();
    assert_eq!(queries.len(), 3);
    for q in queries {
        let name = q["name"].as_str().unwrap();
        assert!(
            ["preferences", "stm", "semantic"].contains(&name),
            "unexpected lane {name}"
        );
        assert_eq!(q["as_of"], json!("2027-01-02T10:00:00Z"));
    }
    // retrieve envelope never carries `as_of` (only inside queries[]).
    assert!(mem_req.body.get("as_of").is_none());

    // exclude_recent_turns reaches the STM read lane when conversation_id is set.
    let _ = stdio_request(
        &server,
        call(3, "context_pack", json!({"query": "q", "conversation_id": "c1", "exclude_recent_turns": 4, "entity": "billing-service"})),
    )
    .await;
    let mem_req2 = memory.recorded().last().unwrap().clone();
    let qs = mem_req2.body["queries"].as_array().unwrap();
    let stm_lane = qs.iter().find(|q| q["name"] == "stm").unwrap();
    assert_eq!(stm_lane["exclude_recent_turns"], json!(4));
    let sem_lane = qs.iter().find(|q| q["name"] == "semantic").unwrap();
    assert_eq!(sem_lane["entity"], json!("billing-service"));

    // context_pack with tiers: ["wm"] or ["graph"] over stdio is rejected (-32602)
    // and makes ZERO upstream calls.
    for bad_tier in ["wm", "graph"] {
        let before = (memory.count(), rag.count());
        let res = stdio_request(
            &server,
            call(
                4,
                "context_pack",
                json!({"query": "q", "tiers": [bad_tier]}),
            ),
        )
        .await;
        assert_eq!(res["error"]["code"], json!(-32602), "{bad_tier}: {res}");
        assert!(res["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Unsupported memory tier"));
        assert_eq!(
            (memory.count(), rag.count()),
            before,
            "zero upstream calls on wm/graph tiers"
        );
    }

    // Document graph tools (Neo4j in byrag-rag) still work and are completely untouched.
    // Start a mock with /graph/search registered.
    let rag2 = Mock::start(&[(
        "GET /graph/search",
        Reply::ok(json!({"entities": [{"name": "AuthService"}], "relations": []})),
    )])
    .await;
    let server2 = common::server(config(&memory, &rag2));
    let graph_res = stdio_request(
        &server2,
        call(5, "graph_search", json!({"query": "AuthService"})),
    )
    .await;
    assert!(!is_error(&graph_res), "graph_search must work: {graph_res}");
    let doc_hits = rag2.recorded();
    assert_eq!(doc_hits.len(), 1);
    assert!(
        doc_hits[0].path.starts_with("/graph/search"),
        "calls byrag-rag /graph/search: {}",
        doc_hits[0].path
    );
}
