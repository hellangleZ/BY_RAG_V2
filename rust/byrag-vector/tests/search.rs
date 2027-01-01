//! Search: filter shape, top-k clamping, path prefixes, fail-open behavior.

mod common;

use std::sync::Arc;
use std::time::Duration;

use byrag_vector::{VectorHit, VectorQuery};
use common::*;
use serde_json::{json, Value};

fn member_query() -> VectorQuery {
    VectorQuery::new("查询", TENANT, WORKSPACE)
        .with_actor(Some(OWNER.into()), Some("member".into()))
}

fn must(request: &RecordedRequest) -> Vec<Value> {
    request.body["filter"]["must"]
        .as_array()
        .expect("filter.must")
        .clone()
}

fn query_requests(server: &MockServer) -> Vec<RecordedRequest> {
    server.state.requests_for("POST", &query_path())
}

#[tokio::test]
async fn search_posts_the_query_vector_limit_and_flags() {
    let server = MockServer::start().await;
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![scored("entry-1", 0.9, json!({}))]),
    );
    let index = index(&server, &[]);

    let hits = index.search(member_query().with_top_k(7)).await;

    assert_eq!(hits.len(), 1);
    let requests = query_requests(&server);
    assert_eq!(requests.len(), 1);
    let body = &requests[0].body;
    assert_eq!(
        f32_vector(&body["query"]),
        vector_for("查询", DIM),
        "the query text is embedded without a prefix by default"
    );
    assert_eq!(body["limit"], 7);
    assert_eq!(body["with_payload"], true);
    assert_eq!(body["with_vector"], false);

    assert_eq!(
        hits[0],
        VectorHit {
            entry_id: "entry-1".to_string(),
            path: "memory/entry-1.md".to_string(),
            line: 1,
            score: 0.9,
            tier: "semantic".to_string(),
            scope: "workspace".to_string(),
            memory_kind: "note".to_string(),
            owner_user_id: String::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            text: "text of entry-1".to_string(),
            content_hash: "hash-of-entry-1".to_string(),
        }
    );
}

#[tokio::test]
async fn search_filter_always_has_tenant_and_workspace() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    for query in [
        member_query(),
        VectorQuery::new("q", TENANT, WORKSPACE),
        VectorQuery::new("q", TENANT, WORKSPACE)
            .with_actor(Some(OWNER.into()), Some("admin".into())),
    ] {
        index.search(query).await;
    }

    let requests = query_requests(&server);
    assert_eq!(requests.len(), 3);
    for request in &requests {
        let must = must(request);
        assert_eq!(
            must[0],
            json!({"key": "amf_tenant_id", "match": {"value": TENANT}})
        );
        assert_eq!(
            must[1],
            json!({"key": "amf_workspace_id", "match": {"value": WORKSPACE}})
        );
    }
}

#[tokio::test]
async fn search_filter_carries_the_actor_visibility_clause() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index.search(member_query()).await;

    let requests = query_requests(&server);
    let must = must(&requests[0]);
    assert_eq!(must.len(), 3);
    assert_eq!(
        must[2],
        json!({"should": [
            {"key": "tier", "match": {"any": ["semantic"]}},
            {"must": [
                {"key": "tier", "match": {"any": ["private", "stm", "preferences"]}},
                {"key": "owner_user_id", "match": {"value": OWNER}},
            ]},
        ]}),
        "shared tiers, or the actor's own private entries"
    );
}

#[tokio::test]
async fn anonymous_actor_sees_only_shared_tiers() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index.search(VectorQuery::new("q", TENANT, WORKSPACE)).await;

    let must = must(&query_requests(&server)[0]);
    assert_eq!(must.len(), 3);
    assert_eq!(
        must[2],
        json!({"should": [{"key": "tier", "match": {"any": ["semantic"]}}]})
    );
}

#[tokio::test]
async fn admin_and_owner_skip_the_visibility_clause() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    for role in ["admin", "owner"] {
        index
            .search(
                VectorQuery::new("q", TENANT, WORKSPACE)
                    .with_actor(Some(OWNER.into()), Some(role.into())),
            )
            .await;
    }

    for request in query_requests(&server) {
        let must = must(&request);
        assert_eq!(must.len(), 3, "{must:?}");
        assert!(must
            .iter()
            .all(|condition| condition.get("should").is_none()));
        assert_eq!(must[2]["key"], "tier");
    }
}

#[tokio::test]
async fn optional_filters_are_combined_with_must() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let mut query = member_query();
    query.tiers = Some(vec!["semantic".into(), "stm".into()]);
    query.scopes = Some(vec!["workspace".into()]);
    query.memory_kinds = Some(vec!["note".into(), "fact".into()]);

    index.search(query).await;

    let must = must(&query_requests(&server)[0]);
    assert_eq!(must.len(), 6);
    assert_eq!(
        must[3],
        json!({"key": "tier", "match": {"any": ["semantic", "stm"]}})
    );
    assert_eq!(
        must[4],
        json!({"key": "scope", "match": {"any": ["workspace"]}})
    );
    assert_eq!(
        must[5],
        json!({"key": "memory_kind", "match": {"any": ["note", "fact"]}})
    );
}

#[tokio::test]
async fn top_k_is_clamped_to_1_and_100() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    for (top_k, expected) in [(0, 1), (1, 1), (50, 50), (101, 100), (usize::MAX, 100)] {
        let hits = index.search(member_query().with_top_k(top_k)).await;
        assert!(hits.is_empty());
        let requests = query_requests(&server);
        assert_eq!(
            requests.last().expect("query request").body["limit"],
            expected,
            "top_k {top_k}"
        );
    }
}

#[tokio::test]
async fn results_are_truncated_to_top_k() {
    let server = MockServer::start().await;
    let points: Vec<Value> = (0..8)
        .map(|i| scored(&format!("entry-{i}"), 1.0 - i as f64 / 10.0, json!({})))
        .collect();
    server
        .state
        .on_responder("POST", &query_path(), query_responder(points));
    let index = index(&server, &[]);

    let hits = index.search(member_query().with_top_k(3)).await;

    let ids: Vec<&str> = hits.iter().map(|hit| hit.entry_id.as_str()).collect();
    assert_eq!(ids, vec!["entry-0", "entry-1", "entry-2"]);
}

#[tokio::test]
async fn path_prefixes_over_fetch_and_filter_locally() {
    let server = MockServer::start().await;
    let points = vec![
        scored("entry-0", 0.9, json!({"path": "other/a.md"})),
        scored("entry-1", 0.8, json!({"path": "memory/b.md"})),
        scored("entry-2", 0.7, json!({"path": "docs/c.md"})),
        scored("entry-3", 0.6, json!({"path": "memory/d.md"})),
        scored("entry-4", 0.5, json!({"path": "memory-notes/e.md"})),
    ];
    server
        .state
        .on_responder("POST", &query_path(), query_responder(points));
    let index = index(&server, &[]);
    let query = member_query()
        .with_top_k(2)
        .with_path_prefixes(vec!["memory/".into(), "docs/".into()]);

    let hits = index.search(query).await;

    let ids: Vec<&str> = hits.iter().map(|hit| hit.entry_id.as_str()).collect();
    assert_eq!(
        ids,
        vec!["entry-1", "entry-2"],
        "prefix order is kept, results capped at top_k"
    );

    let requests = query_requests(&server);
    assert_eq!(requests[0].body["limit"], 2 * 4 + 16);
    let must = must(&requests[0]);
    assert!(
        must.iter().all(|condition| condition["key"] != "path"),
        "path prefixes are not sent to Qdrant: {must:?}"
    );
}

#[tokio::test]
async fn path_prefix_over_fetch_never_exceeds_the_server_cap() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index
        .search(
            member_query()
                .with_top_k(100)
                .with_path_prefixes(vec!["memory/".into()]),
        )
        .await;

    assert_eq!(query_requests(&server)[0].body["limit"], 100);
}

#[tokio::test]
async fn a_prefix_matching_nothing_returns_no_hits() {
    let server = MockServer::start().await;
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![scored("entry-1", 0.9, json!({"path": "memory/a.md"}))]),
    );
    let index = index(&server, &[]);

    let hits = index
        .search(member_query().with_path_prefixes(vec!["archive/".into()]))
        .await;

    assert!(hits.is_empty());
}

#[tokio::test]
async fn an_empty_optional_list_matches_nothing_without_a_request() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let mut query = member_query();
    query.tiers = Some(Vec::new());

    assert!(index.search(query).await.is_empty());
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn hits_of_another_tenant_workspace_or_owner_are_dropped() {
    let server = MockServer::start().await;
    let points = vec![
        scored("foreign-tenant", 0.99, json!({"amf_tenant_id": "tenant-2"})),
        scored(
            "foreign-workspace",
            0.98,
            json!({"amf_workspace_id": "workspace-2"}),
        ),
        scored(
            "foreign-private",
            0.97,
            json!({"tier": "stm", "owner_user_id": "user-2"}),
        ),
        scored(
            "own-private",
            0.5,
            json!({"tier": "stm", "owner_user_id": OWNER}),
        ),
        scored(
            "legacy-wm",
            0.45,
            json!({"tier": "wm", "owner_user_id": OWNER}),
        ),
        scored("legacy-graph", 0.43, json!({"tier": "graph"})),
    ];
    server
        .state
        .on_responder("POST", &query_path(), query_responder(points));
    let index = index(&server, &[]);

    let hits = index.search(member_query()).await;

    let ids: Vec<&str> = hits.iter().map(|hit| hit.entry_id.as_str()).collect();
    assert_eq!(
        ids,
        vec!["own-private"],
        "a server that ignores the filter must not leak entries"
    );

    let admin_hits = index
        .search(
            VectorQuery::new("q", TENANT, WORKSPACE)
                .with_actor(Some(OWNER.into()), Some("admin".into())),
        )
        .await;
    let admin_ids: Vec<&str> = admin_hits.iter().map(|hit| hit.entry_id.as_str()).collect();
    assert_eq!(
        admin_ids,
        vec!["foreign-private", "own-private"],
        "admins still never see other tenants or workspaces"
    );
}

#[tokio::test]
async fn search_fails_open_on_upstream_errors() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    server
        .state
        .on("POST", EMBEDDINGS_PATH, |_| MockResponse::status(500));
    assert!(index.search(member_query()).await.is_empty());

    server.state.on("POST", EMBEDDINGS_PATH, |_| {
        MockResponse::raw(200, "not json")
    });
    assert!(index.search(member_query()).await.is_empty());

    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server
        .state
        .on("POST", &query_path(), |_| MockResponse::status(500));
    assert!(index.search(member_query()).await.is_empty());

    server.state.on("POST", &query_path(), |_| {
        MockResponse::raw(200, r#"{"status":"ok"}"#)
    });
    assert!(index.search(member_query()).await.is_empty());

    server
        .state
        .on("POST", &query_path(), |_| MockResponse::raw(200, "[]"));
    assert!(index.search(member_query()).await.is_empty());

    server
        .state
        .on_responder("POST", &query_path(), embeddings(8, false));
    assert!(
        index.search(member_query()).await.is_empty(),
        "a wrong embedding dimension must not surface as an error"
    );
}

#[tokio::test]
async fn search_fails_open_on_timeouts_and_unreachable_upstreams() {
    let server = MockServer::start().await;
    let index = index(
        &server,
        &[
            ("EMBEDDING_TIMEOUT", "0.2"),
            ("QDRANT_TIMEOUT", "0.2"),
            ("RERANK_TIMEOUT", "0.2"),
        ],
    );

    server.state.on("POST", EMBEDDINGS_PATH, |_| {
        MockResponse::ok(json!({"data": []})).delayed(Duration::from_secs(3))
    });
    assert!(index.search(member_query()).await.is_empty());

    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server.state.on("POST", &query_path(), |_| {
        MockResponse::ok(json!({"result": {"points": []}})).delayed(Duration::from_secs(3))
    });
    assert!(index.search(member_query()).await.is_empty());

    let offline = index_for(
        &server,
        &[
            ("EMBEDDING_BASE_URL", "http://127.0.0.1:1/v1"),
            ("QDRANT_URL", "http://127.0.0.1:1"),
        ],
    );
    assert!(offline.search(member_query()).await.is_empty());
}

#[tokio::test]
async fn search_requires_a_tenant_workspace_and_query_text() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    let cases = [
        VectorQuery::new("q", "", WORKSPACE),
        VectorQuery::new("q", TENANT, ""),
        VectorQuery::new("  ", TENANT, WORKSPACE),
    ];
    for query in cases {
        assert!(index.search(query).await.is_empty());
    }
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn search_uses_the_query_prefix_and_keeps_chinese_text_unchanged() {
    let server = MockServer::start().await;
    // Cache off: every search embeds, so the prefix is checked on the wire.
    let index = index(
        &server,
        &[
            ("EMBEDDING_QUERY_PREFIX", "Query: "),
            ("QUERY_VECTOR_CACHE_TTL_S", "0"),
        ],
    );
    let query = "如何配置向量召回？";

    index
        .search(VectorQuery::new(query, TENANT, WORKSPACE))
        .await;

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed.len(), 1);
    assert_eq!(embed[0].inputs(), vec![format!("Query: {query}")]);
    assert_eq!(
        f32_vector(&query_requests(&server)[0].body["query"]),
        vector_for(&format!("Query: {query}"), DIM)
    );

    server.state.requests();
    let hits = index
        .search(VectorQuery::new(
            format!("Query: {query}"),
            TENANT,
            WORKSPACE,
        ))
        .await;
    assert!(hits.is_empty());
    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed.len(), 2);
    assert_eq!(
        embed[1].inputs(),
        vec![format!("Query: {query}")],
        "no double prefix"
    );
}

#[tokio::test]
async fn query_embeddings_pass_through_unchanged_without_a_prefix() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let query = "记忆条目 memory entry";

    index
        .search(VectorQuery::new(query, TENANT, WORKSPACE))
        .await;

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed[0].inputs(), vec![query]);
    assert_eq!(
        embed[0].body["model"],
        "jinaai/jina-embeddings-v5-omni-small"
    );
}

#[tokio::test]
async fn a_repeated_query_is_embedded_once() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let embeds = || server.state.requests_for("POST", EMBEDDINGS_PATH).len();

    let first = index.search(member_query()).await;
    let second = index.search(member_query()).await;
    let third = index
        .search(VectorQuery::new("  查询\t", TENANT, WORKSPACE))
        .await;
    assert_eq!(embeds(), 1, "whitespace does not change the key");
    assert_eq!(first, second);
    assert_eq!(first, third);
    assert_eq!(server.state.requests_for("POST", &query_path()).len(), 3);

    // A different text is a different entry; a disabled cache embeds again.
    index
        .search(VectorQuery::new("别的", TENANT, WORKSPACE))
        .await;
    assert_eq!(embeds(), 2);
    let uncached = index_for(&server, &[("QUERY_VECTOR_CACHE_TTL_S", "0")]);
    uncached.search(member_query()).await;
    uncached.search(member_query()).await;
    assert_eq!(embeds(), 4);

    let stats = index.query_vector_cache_stats();
    assert_eq!((stats.entries, stats.hits, stats.misses), (2, 2, 2));
}

#[tokio::test]
async fn the_query_prefix_is_applied_consistently_to_cached_and_fresh_texts() {
    let server = MockServer::start().await;
    let index = index(&server, &[("EMBEDDING_QUERY_PREFIX", "Query: ")]);
    let query = "向量召回";

    let bare = index.embed_query(query).await.unwrap();
    let prefixed = index.embed_query(&format!("Query: {query}")).await.unwrap();
    let again = index.embed_query(query).await.unwrap();
    assert_eq!(bare, vector_for(&format!("Query: {query}"), DIM));
    assert_eq!(prefixed, bare, "the prefix is never doubled");
    assert_eq!(again, bare);

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed.len(), 1, "one embedding for both spellings");
    assert_eq!(embed[0].inputs(), vec![format!("Query: {query}")]);
}

#[tokio::test]
async fn concurrent_searches_of_one_query_embed_it_once() {
    let server = MockServer::start().await;
    server.state.on_responder(
        "POST",
        EMBEDDINGS_PATH,
        Arc::new(|_| {
            MockResponse::ok(json!({"data": [{"index": 0, "embedding": vector_for("查询", DIM)}]}))
                .delayed(Duration::from_millis(80))
        }),
    );
    let index = index(&server, &[]);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let mut tasks = Vec::new();
    for _ in 0..6 {
        let index = index.clone();
        let calls = Arc::clone(&calls);
        tasks.push(tokio::spawn(async move {
            let hits = index.search(member_query()).await;
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            hits
        }));
    }
    for task in tasks {
        task.await.unwrap();
    }
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 6);
    assert_eq!(server.state.requests_for("POST", EMBEDDINGS_PATH).len(), 1);
    assert_eq!(server.state.requests_for("POST", &query_path()).len(), 6);
    let stats = index.query_vector_cache_stats();
    assert_eq!((stats.misses, stats.inflight), (1, 0));
    assert_eq!(
        (stats.hits, stats.coalesced),
        (0, 5),
        "one miss, five waiters served by the embedding in flight"
    );
}

#[tokio::test]
async fn a_failed_query_embedding_is_not_cached() {
    let server = MockServer::start().await;
    server
        .state
        .on("POST", EMBEDDINGS_PATH, |_| MockResponse::status(500));
    let index = index(&server, &[]);

    assert!(index.search(member_query()).await.is_empty());
    assert!(index.search(member_query()).await.is_empty());
    assert_eq!(server.state.requests_for("POST", EMBEDDINGS_PATH).len(), 2);
    assert_eq!(index.query_vector_cache_stats().entries, 0);
    assert!(server.state.requests_for("POST", &query_path()).is_empty());
}

#[tokio::test]
async fn search_authenticates_to_qdrant_through_the_proxy_path() {
    let server = MockServer::start().await;
    let index = index(
        &server,
        &[
            ("QDRANT_URL", &server.qdrant_proxy_url()),
            ("QDRANT_API_KEY", TEST_KEY),
        ],
    );

    index.search(member_query()).await;

    let requests = server
        .state
        .requests_for("POST", &format!("/qdrant{}", query_path()));
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].header("authorization"),
        Some("Bearer test-key-not-a-secret")
    );
    assert_eq!(requests[0].header("api-key"), None);
}
