//! Routing tests for the memory tools: each one hits the right upstream path
//! with the right headers and body, and scope comes from the call or the defaults.

mod common;

use common::{
    call, config, is_error, server, stdio_request, text_of, Mock, Reply, ACTOR, MEMORY_KEY, TENANT,
    WORKSPACE,
};
use serde_json::{json, Value};

async fn harness(routes: &[(&str, Reply)]) -> (Mock, Mock, byrag_mcp::SharedServer) {
    let memory = Mock::start(routes).await;
    let rag = Mock::start(routes).await;
    let server = server(config(&memory, &rag));
    (memory, rag, server)
}

/// Assert the memory credential is present and the RAG one is not.
fn assert_memory_headers(request: &common::Recorded) {
    assert_eq!(
        request.header("x-agent-memory-service-key"),
        Some(MEMORY_KEY)
    );
    assert_eq!(request.header("authorization"), None);
}

fn retrieve_reply() -> Reply {
    Reply::success(json!({
        "results": [
            { "name": "preferences", "kind": "read", "ok": true, "data": { "lang": "zh" } },
            { "name": "stm", "kind": "read", "ok": true, "data": [{ "content": "hi" }] },
            { "name": "semantic", "kind": "search", "ok": true,
              "data": { "hits": [{ "snippet": "a fact", "path": "memory/x.md", "line": 3 }] } },
            { "name": "graph", "kind": "search", "ok": true, "data": { "hits": [] } }
        ],
        "backend_calls": 4
    }))
}
// --- memory tools -----------------------------------------------------------

#[tokio::test]
async fn memory_context_posts_the_standard_lanes_to_retrieve() {
    let (memory, rag, server) = harness(&[("POST /v1/memory/retrieve", retrieve_reply())]).await;
    let response = stdio_request(
        &server,
        call(
            1,
            "memory_context",
            json!({ "query": "rust", "conversation_id": "c1" }),
        ),
    )
    .await;

    assert!(!is_error(&response), "{}", text_of(&response));
    assert_eq!(
        text_of(&response),
        "# Memory context\n\
         \n## preferences\n- lang: zh\n\
         \n## stm\n- {\"content\":\"hi\"}\n\
         \n## semantic\n- a fact (memory/x.md:3)\n\
         \n## graph\n(no hits)\n"
    );

    let request = memory.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/memory/retrieve");
    assert_memory_headers(&request);
    assert_eq!(
        request.body,
        json!({
            "tenant_id": TENANT,
            "workspace_id": WORKSPACE,
            "actor_user_id": ACTOR,
            "actor_role": "user",
            "queries": [
                { "name": "preferences", "kind": "read", "tier": "preferences", "limit": 50, "user_id": ACTOR },
                { "name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1", "limit": 2 },
                { "name": "semantic", "kind": "search", "query": "rust", "top_k": 5, "tiers": ["semantic"] },
                { "name": "graph", "kind": "search", "query": "rust", "top_k": 5, "tiers": ["graph"] }
            ]
        })
    );
    assert_eq!(rag.count(), 0);
}

#[tokio::test]
async fn memory_context_never_calls_anything_but_retrieve() {
    // The only route that answers is the retrieve endpoint; any other call
    // (an LLM, an embedding service, another memory endpoint) would hit the
    // fallback and be recorded.
    let memory = Mock::start_with_default(
        &[("POST /v1/memory/retrieve", retrieve_reply())],
        Reply::status(500, json!({ "message": "unexpected upstream call" })),
    )
    .await;
    let rag =
        Mock::start_with_default(&[], Reply::status(500, json!({ "message": "unexpected" }))).await;
    let server = server(config(&memory, &rag));

    let response = stdio_request(&server, call(2, "memory_context", json!({ "query": "q" }))).await;
    assert!(!is_error(&response));
    let requests = memory.recorded();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].path, "/v1/memory/retrieve");
    assert_eq!(
        rag.count(),
        0,
        "the RAG server (the LLM path) is never called"
    );
}

#[tokio::test]
async fn memory_context_truncates_to_max_chars() {
    let long = "x".repeat(9_000);
    let reply = Reply::success(json!({
        "results": [{ "name": "semantic", "kind": "search", "ok": true,
                      "data": { "hits": [{ "snippet": long, "path": "memory/x.md", "line": 1 }] } }]
    }));
    let (memory, _rag, server) = harness(&[("POST /v1/memory/retrieve", reply)]).await;

    let explicit = stdio_request(
        &server,
        call(
            3,
            "memory_context",
            json!({ "query": "q", "max_chars": 50 }),
        ),
    )
    .await;
    let text = text_of(&explicit);
    assert_eq!(text.chars().count(), 50);
    assert!(text.ends_with("\n…[truncated]"));

    let defaulted =
        stdio_request(&server, call(4, "memory_context", json!({ "query": "q" }))).await;
    let text = text_of(&defaulted);
    assert_eq!(text.chars().count(), 6_000);
    assert!(text.ends_with("\n…[truncated]"));
    assert_eq!(memory.count(), 2);
}

#[tokio::test]
async fn memory_context_counts_max_chars_in_characters() {
    let reply = Reply::success(json!({
        "results": [{ "name": "semantic", "kind": "search", "ok": true,
                      "data": { "hits": [{ "snippet": "记忆".repeat(100), "path": "p", "line": 1 }] } }]
    }));
    let (_memory, _rag, server) = harness(&[("POST /v1/memory/retrieve", reply)]).await;
    let response = stdio_request(
        &server,
        call(
            5,
            "memory_context",
            json!({ "query": "q", "max_chars": 20 }),
        ),
    )
    .await;
    let text = text_of(&response);
    assert_eq!(text.chars().count(), 20);
    assert!(
        text.chars().all(|ch| ch != '\u{fffd}'),
        "no broken characters"
    );
}

#[tokio::test]
async fn memory_context_uses_the_gateway_url_verbatim_when_configured() {
    let memory = Mock::start(&[(
        "POST /v1/memory/context",
        Reply::success(json!({
            "messages": [{ "role": "system", "content": "unused when content is set" }],
            "content": "gateway context",
            "backend_calls": 4,
            "prefix_stable": true,
            "prompt_chars": 15,
            "degraded": false
        })),
    )])
    .await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.context_url = Some(format!("{}/v1/memory/context", memory.base_url));
    let server = server(settings);

    let response = stdio_request(
        &server,
        call(
            6,
            "memory_context",
            json!({
                "query": "rust",
                "conversation_id": "c1",
                "user_id": "bob",
                "max_chars": 100,
                "top_k": 8,
                "tiers": ["semantic", "preferences"],
                "scopes": ["project"],
                "memory_kinds": ["semantic_fact"],
                "path_prefixes": ["memory/"],
                "actor_user_id": "carol",
                "actor_role": "admin",
                "tenant_id": "tenant-b",
                "workspace_id": "workspace-b"
            }),
        ),
    )
    .await;
    assert!(!is_error(&response), "{}", text_of(&response));
    assert_eq!(text_of(&response), "gateway context");

    let request = memory.only();
    assert_eq!(request.path, "/v1/memory/context");
    assert_memory_headers(&request);
    assert_eq!(
        request.body,
        json!({
            "query": "rust",
            "conversation_id": "c1",
            "user_id": "bob",
            "max_chars": 100,
            "top_k": 8,
            "tiers": ["semantic", "preferences"],
            "scopes": ["project"],
            "memory_kinds": ["semantic_fact"],
            "path_prefixes": ["memory/"],
            "tenant_id": "tenant-b",
            "workspace_id": "workspace-b",
            "actor_user_id": "carol",
            "actor_role": "admin"
        })
    );
}

#[tokio::test]
async fn gateway_mode_renders_messages_fallback_and_clamps_to_max_chars() {
    let long = "记".repeat(200);
    let memory = Mock::start(&[(
        "POST /context",
        Reply::success(json!({
            "messages": [{ "role": "system", "content": long }],
            "backend_calls": 2,
            "degraded": false
        })),
    )])
    .await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.context_url = Some(format!("{}/context", memory.base_url));
    let server = server(settings);

    let response = stdio_request(
        &server,
        call(
            60,
            "memory_context",
            json!({ "query": "q", "max_chars": 30 }),
        ),
    )
    .await;
    assert!(!is_error(&response));
    assert_eq!(text_of(&response).chars().count(), 30);
    assert!(text_of(&response).ends_with("\n…[truncated]"));

    let request = memory.only();
    assert_eq!(request.path, "/context", "context_url is used verbatim");
    let body = request.body;
    // Omitted actor fields fall back to the configured actor, not `null`.
    assert_eq!(body["actor_user_id"], json!(ACTOR));
    assert_eq!(body["actor_role"], json!("user"));
    assert!(
        body.get("top_k").is_none(),
        "unpassed optionals are omitted"
    );
}

#[tokio::test]
async fn retrieve_mode_actor_override_reaches_the_envelope() {
    let (memory, _rag, server) = harness(&[("POST /v1/memory/retrieve", retrieve_reply())]).await;
    let response = stdio_request(
        &server,
        call(
            61,
            "memory_context",
            json!({
                "query": "q",
                "actor_user_id": "dave",
                "actor_role": "service",
                "top_k": 99,
                "tiers": ["wm"]
            }),
        ),
    )
    .await;
    assert!(!is_error(&response), "{}", text_of(&response));
    let body = memory.only().body;
    assert_eq!(body["actor_user_id"], json!("dave"));
    assert_eq!(body["actor_role"], json!("service"));
    assert_eq!(body["queries"][0]["user_id"], json!("dave"));
    assert_eq!(
        body["queries"][1]["tiers"],
        json!(["semantic"]),
        "retrieve mode keeps standard lanes"
    );
}

#[tokio::test]
async fn memory_write_maps_every_argument_and_folds_the_selectors_into_metadata() {
    let (memory, _rag, server) = harness(&[(
        "POST /v1/memory/write",
        Reply::success(
            json!({ "entry_id": "e1", "path": "p.md", "line_start": 1, "created_at": "now" }),
        ),
    )])
    .await;

    let response = stdio_request(
        &server,
        call(
            7,
            "memory_write",
            json!({
                "tier": "preferences",
                "content": "body",
                "key": "lang",
                "value": "zh",
                "subject": "s",
                "relation": "r",
                "obj": "o",
                "conversation_id": "c1",
                "task_id": "t1",
                "scope": "user",
                "metadata": { "source": "test" },
                "user_id": "bob"
            }),
        ),
    )
    .await;
    assert!(!is_error(&response), "{}", text_of(&response));
    assert!(text_of(&response).contains("\"entry_id\": \"e1\""));

    let request = memory.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/memory/write");
    assert_memory_headers(&request);
    assert_eq!(
        request.body,
        json!({
            "tier": "preferences",
            "content": "body",
            "key": "lang",
            "value": "zh",
            "subject": "s",
            "relation": "r",
            "obj": "o",
            "conversation_id": "c1",
            "task_id": "t1",
            "scope": "user",
            "user_id": "bob",
            "metadata": {
                "source": "test",
                "key": "lang",
                "value": "zh",
                "subject": "s",
                "relation": "r",
                "obj": "o",
                "conversation_id": "c1",
                "task_id": "t1"
            },
            "tenant_id": TENANT,
            "workspace_id": WORKSPACE,
            "actor_user_id": ACTOR,
            "actor_role": "user"
        })
    );
}

#[tokio::test]
async fn memory_write_lets_explicit_metadata_win_over_the_folded_fields() {
    let (memory, _rag, server) = harness(&[]).await;
    stdio_request(
        &server,
        call(
            8,
            "memory_write",
            json!({ "tier": "preferences", "content": "c", "key": "top", "metadata": { "key": "inner" } }),
        ),
    )
    .await;
    let body = memory.only().body;
    assert_eq!(body["key"], json!("top"));
    assert_eq!(body["metadata"]["key"], json!("inner"));
}

#[tokio::test]
async fn memory_search_forwards_conversation_task_and_actor_arguments() {
    let (memory, _rag, server) = harness(&[(
        "POST /v1/memory/search",
        Reply::success(json!({ "hits": [] })),
    )])
    .await;
    let response = stdio_request(
        &server,
        call(
            62,
            "memory_search",
            json!({
                "query": "rust",
                "conversation_id": "conv-9",
                "task_id": "task-7",
                "actor_user_id": "erin",
                "actor_role": "owner"
            }),
        ),
    )
    .await;
    assert!(!is_error(&response));

    let request = memory.only();
    assert_eq!(request.path, "/v1/memory/search");
    assert_memory_headers(&request);
    assert_eq!(
        request.body,
        json!({
            "query": "rust",
            "conversation_id": "conv-9",
            "task_id": "task-7",
            "actor_user_id": "erin",
            "actor_role": "owner",
            "tenant_id": TENANT,
            "workspace_id": WORKSPACE
        })
    );
}

#[tokio::test]
async fn memory_search_forwards_every_filter() {
    let (memory, _rag, server) = harness(&[(
        "POST /v1/memory/search",
        Reply::success(json!({ "hits": [] })),
    )])
    .await;
    let response = stdio_request(
        &server,
        call(
            9,
            "memory_search",
            json!({
                "query": "rust",
                "top_k": 3,
                "tiers": ["semantic", "graph"],
                "scopes": ["project"],
                "memory_kinds": ["semantic_fact"],
                "path_prefixes": ["memory/"],
                "user_id": "bob"
            }),
        ),
    )
    .await;
    assert!(!is_error(&response));
    assert_eq!(text_of(&response), "{\n  \"hits\": []\n}");

    let request = memory.only();
    assert_eq!(request.path, "/v1/memory/search");
    assert_memory_headers(&request);
    assert_eq!(
        request.body,
        json!({
            "query": "rust",
            "top_k": 3,
            "tiers": ["semantic", "graph"],
            "scopes": ["project"],
            "memory_kinds": ["semantic_fact"],
            "path_prefixes": ["memory/"],
            "user_id": "bob",
            "tenant_id": TENANT,
            "workspace_id": WORKSPACE,
            "actor_user_id": ACTOR,
            "actor_role": "user"
        })
    );
}

#[tokio::test]
async fn memory_read_get_delete_and_stats_hit_their_paths() {
    let (memory, _rag, server) = harness(&[]).await;

    stdio_request(
        &server,
        call(
            10,
            "memory_read",
            json!({ "tier": "stm", "conversation_id": "c1", "user_id": "bob", "limit": 5, "top_k": 2, "key": "k", "task_id": "t", "query": "q" }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(
            11,
            "memory_get",
            json!({ "path": "memory/x.md", "start_line": 2, "max_lines": 10 }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(
            12,
            "memory_delete",
            json!({ "path": "memory/x.md", "key": "lang", "actor_user_id": "frank", "actor_role": "admin" }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(13, "memory_delete", json!({ "entry_id": "e1" })),
    )
    .await;
    stdio_request(&server, call(14, "memory_stats", json!({}))).await;

    let requests = memory.recorded();
    let paths: Vec<&str> = requests
        .iter()
        .map(|request| request.path.as_str())
        .collect();
    assert_eq!(
        paths,
        vec![
            "/v1/memory/read",
            "/v1/memory/get",
            "/v1/memory/delete",
            "/v1/memory/delete",
            "/v1/memory/stats"
        ]
    );
    for request in &requests {
        assert_eq!(request.method, "POST");
        assert_memory_headers(request);
        assert_eq!(request.form()["tenant_id"], json!(TENANT));
        assert_eq!(request.form()["workspace_id"], json!(WORKSPACE));
    }
    assert_eq!(requests[0].form()["actor_user_id"], json!(ACTOR));
    assert_eq!(requests[0].form()["actor_role"], json!("user"));
    assert_eq!(requests[1].form()["actor_user_id"], json!(ACTOR));
    // The third call (the first delete) overrode the actor; the rest use defaults.
    assert_eq!(requests[2].form()["actor_user_id"], json!("frank"));
    assert_eq!(requests[2].form()["actor_role"], json!("admin"));
    assert_eq!(requests[3].form()["actor_user_id"], json!(ACTOR));

    assert_eq!(
        requests[0].body,
        json!({
            "tier": "stm", "conversation_id": "c1", "user_id": "bob", "limit": 5, "top_k": 2, "key": "k", "task_id": "t", "query": "q",
            "tenant_id": TENANT, "workspace_id": WORKSPACE, "actor_user_id": ACTOR, "actor_role": "user"
        })
    );
    assert_eq!(
        requests[1].body,
        json!({
            "path": "memory/x.md", "start_line": 2, "max_lines": 10,
            "tenant_id": TENANT, "workspace_id": WORKSPACE, "actor_user_id": ACTOR, "actor_role": "user"
        })
    );
    assert_eq!(requests[2].form()["path"], json!("memory/x.md"));
    assert_eq!(requests[2].form()["key"], json!("lang"));
    assert_eq!(
        requests[3].form()["path"],
        json!(""),
        "an omitted path is sent as \"\" for AMF compatibility"
    );
    assert_eq!(requests[3].form()["entry_id"], json!("e1"));
    assert_eq!(
        requests[4].body,
        json!({ "tenant_id": TENANT, "workspace_id": WORKSPACE, "actor_user_id": ACTOR, "actor_role": "user" })
    );
}

#[tokio::test]
async fn memory_delete_with_an_empty_path_or_no_arguments_sends_path_empty_string() {
    let (memory, _rag, server) = harness(&[]).await;
    for (id, args) in [
        (70, json!({})),
        (71, json!({ "path": "", "entry_id": "e9" })),
        (72, json!({ "path": "stm/alice/c1.md" })),
    ] {
        let response = stdio_request(&server, call(id, "memory_delete", args)).await;
        assert!(!is_error(&response), "{response}");
    }
    let requests = memory.recorded();
    assert_eq!(requests[0].path, "/v1/memory/delete");
    assert_eq!(requests[0].body["path"], json!(""));
    assert_eq!(requests[1].body["path"], json!(""));
    assert_eq!(requests[1].body["entry_id"], json!("e9"));
    assert_eq!(requests[2].body["path"], json!("stm/alice/c1.md"));
}

#[tokio::test]
async fn actor_overrides_reach_read_get_and_stats() {
    let (memory, _rag, server) = harness(&[]).await;
    for (id, name, args) in [
        (
            73,
            "memory_read",
            json!({ "tier": "preferences", "actor_user_id": "gina", "actor_role": "service" }),
        ),
        (
            74,
            "memory_get",
            json!({ "path": "memory/x.md", "actor_user_id": "gina" }),
        ),
        (
            75,
            "memory_stats",
            json!({ "actor_user_id": "gina", "actor_role": "service" }),
        ),
    ] {
        let response = stdio_request(&server, call(id, name, args)).await;
        assert!(!is_error(&response), "{name}: {response}");
    }
    for request in memory.recorded() {
        assert_eq!(request.form()["actor_user_id"], json!("gina"));
    }
    assert_eq!(memory.recorded()[0].form()["actor_role"], json!("service"));
    // `actor_role` omitted on memory_get falls back to the configured role.
    assert_eq!(memory.recorded()[1].form()["actor_role"], json!("user"));
}

#[tokio::test]
async fn memory_status_is_a_get_without_required_scope() {
    let (memory, rag, server) = harness(&[(
        "GET /v1/memory/status",
        Reply::success(json!({ "mode": "byrag", "llm": false })),
    )])
    .await;
    let response = stdio_request(&server, call(15, "memory_status", json!({}))).await;
    assert!(!is_error(&response));
    assert!(text_of(&response).contains("\"llm\": false"));

    let request = memory.only();
    assert_eq!(request.method, "GET");
    assert_eq!(request.path, "/v1/memory/status");
    assert_eq!(request.query_param("tenant_id").as_deref(), Some(TENANT));
    assert_eq!(
        request.query_param("workspace_id").as_deref(),
        Some(WORKSPACE)
    );
    assert_eq!(request.query_param("actor_user_id").as_deref(), Some(ACTOR));
    assert_eq!(request.query_param("actor_role").as_deref(), Some("user"));
    assert_eq!(request.body, Value::Null);
    assert_memory_headers(&request);
    assert_eq!(rag.count(), 0);

    // Optional scope/actor arguments are accepted on `memory_status` too.
    stdio_request(
        &server,
        call(
            76,
            "memory_status",
            json!({ "tenant_id": "tenant-z", "actor_user_id": "hank", "actor_role": "admin" }),
        ),
    )
    .await;
    let second = memory.recorded().into_iter().nth(1).unwrap();
    assert_eq!(second.path, "/v1/memory/status");
    assert_eq!(second.query_param("tenant_id").as_deref(), Some("tenant-z"));
    assert_eq!(second.query_param("actor_user_id").as_deref(), Some("hank"));
    assert_eq!(second.query_param("actor_role").as_deref(), Some("admin"));
}

// --- scope ------------------------------------------------------------------

#[tokio::test]
async fn tenant_and_workspace_arguments_override_the_defaults() {
    let (memory, _rag, server) = harness(&[]).await;
    stdio_request(
        &server,
        call(
            16,
            "memory_search",
            json!({ "query": "q", "tenant_id": "tenant-b", "workspace_id": "workspace-b" }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(
            17,
            "memory_search",
            json!({ "query": "q", "tenant_id": "  " }),
        ),
    )
    .await;
    stdio_request(
        &server,
        call(18, "memory_stats", json!({ "tenant_id": "tenant-c" })),
    )
    .await;

    let requests = memory.recorded();
    assert_eq!(requests[0].form()["tenant_id"], json!("tenant-b"));
    assert_eq!(requests[0].form()["workspace_id"], json!("workspace-b"));
    // A blank override falls back to the configured default.
    assert_eq!(requests[1].form()["tenant_id"], json!(TENANT));
    assert_eq!(requests[1].form()["workspace_id"], json!(WORKSPACE));
    assert_eq!(requests[2].form()["tenant_id"], json!("tenant-c"));
    assert_eq!(requests[2].form()["workspace_id"], json!(WORKSPACE));
}

#[tokio::test]
async fn the_configured_defaults_are_applied_when_nothing_is_given() {
    let memory = Mock::start(&[]).await;
    let rag = Mock::start(&[]).await;
    let mut settings = config(&memory, &rag);
    settings.tenant_id = "t-default".to_string();
    settings.workspace_id = "w-default".to_string();
    settings.actor_user_id = Some("actor-default".to_string());
    settings.actor_role = "admin".to_string();
    let server = server(settings);

    stdio_request(&server, call(19, "memory_search", json!({ "query": "q" }))).await;
    let body = memory.only().body;
    assert_eq!(body["tenant_id"], json!("t-default"));
    assert_eq!(body["workspace_id"], json!("w-default"));
    assert_eq!(body["actor_user_id"], json!("actor-default"));
    assert_eq!(body["actor_role"], json!("admin"));
}
