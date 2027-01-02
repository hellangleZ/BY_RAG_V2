//! Integration tests of [`QdrantVectorBackend`] against local mock embedding and
//! Qdrant servers (`127.0.0.1:0`). No network, no credentials, no fixed ports.

mod common;

use std::collections::HashMap;
use std::sync::Arc;

use byrag_types::{MemoryKind, Metadata, RecallFilters, RecallQuery, Scope, Tier, VectorRecall};
use byrag_vector_adapter::{QdrantVectorBackend, RerankPolicy};
use common::*;
use serde_json::json;

/// Small dimension so the mock vectors stay readable.
const DIM: usize = 8;

fn backend(server: &MockServer, overrides: &[(&str, &str)]) -> QdrantVectorBackend {
    let mut env = HashMap::from([
        ("EMBEDDING_BASE_URL".to_string(), server.openai_url()),
        ("QDRANT_URL".to_string(), server.qdrant_url()),
        ("VECTOR_DIM".to_string(), DIM.to_string()),
    ]);
    for (key, value) in overrides {
        env.insert((*key).to_string(), (*value).to_string());
    }
    QdrantVectorBackend::from_lookup(move |key| env.get(key).cloned()).expect("memory collection")
}

fn doc(entry_id: &str, content: &str) -> byrag_types::VectorDoc {
    byrag_types::VectorDoc {
        tenant_id: TENANT.into(),
        workspace_id: WORKSPACE.into(),
        entry_id: entry_id.into(),
        content: content.into(),
        path: format!("stm/alice/{entry_id}.md"),
        line: 3,
        tier: Tier::Stm,
        scope: Scope::User,
        memory_kind: MemoryKind::StmSummary,
        owner_user_id: Some(OWNER.into()),
        created_at: "2026-01-01T00:00:00+00:00".into(),
        metadata: Metadata::new(),
    }
}

fn query(text: &str) -> RecallQuery {
    RecallQuery {
        tenant_id: TENANT.into(),
        workspace_id: WORKSPACE.into(),
        query: text.into(),
        top_k: 5,
        filters: RecallFilters::default(),
        viewer_user_id: Some(OWNER.into()),
        viewer_privileged: false,
    }
}

#[tokio::test]
async fn upsert_writes_a_point_with_tenant_workspace_and_owner() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    let backend = backend(&server, &[]);
    assert!(backend.is_enabled());

    backend.upsert(&doc("entry-1", "记忆条目")).await;

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed.len(), 1);
    assert_eq!(embed[0].inputs(), vec!["记忆条目".to_string()]);

    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 1);
    let payload = &upserts[0].body["points"][0]["payload"];
    assert_eq!(payload["entry_id"], "entry-1");
    assert_eq!(payload["amf_tenant_id"], TENANT);
    assert_eq!(payload["amf_workspace_id"], WORKSPACE);
    assert_eq!(payload["owner_user_id"], OWNER);
    assert_eq!(payload["tier"], "stm");
    assert_eq!(payload["scope"], "user");
    assert_eq!(payload["memory_kind"], "stm_summary");
    assert_eq!(payload["path"], "stm/alice/entry-1.md");
    assert_eq!(payload["line"], 3);
    assert_eq!(payload["created_at"], "2026-01-01T00:00:00+00:00");
    assert_eq!(payload["text"], "记忆条目");
    assert_eq!(
        payload["content_hash"],
        byrag_vector::content_hash("记忆条目")
    );
}

#[tokio::test]
async fn upsert_many_batches_into_one_qdrant_request() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    let backend = backend(&server, &[]);

    let docs = [
        doc("entry-1", "一"),
        doc("entry-2", "二"),
        doc("entry-3", "三"),
    ];
    assert_eq!(backend.try_upsert_many(&docs).await, Ok(3));

    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 1);
    let points = upserts[0].body["points"].as_array().expect("points");
    assert_eq!(points.len(), 3);
    let ids: Vec<&str> = points
        .iter()
        .map(|point| point["payload"]["entry_id"].as_str().expect("entry_id"))
        .collect();
    assert_eq!(ids, ["entry-1", "entry-2", "entry-3"]);
}

#[tokio::test]
async fn search_sends_tenant_and_workspace_in_the_qdrant_filter() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![
            scored(
                "entry-1",
                0.9,
                json!({"tier": "stm", "owner_user_id": OWNER}),
            ),
            scored("entry-2", 0.4, json!({"tier": "semantic"})),
        ]),
    );
    let backend = backend(&server, &[]);

    let hits = backend.search(&query("中文回答")).await;

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed[0].inputs(), vec!["中文回答".to_string()]);
    let queries = server.state.requests_for("POST", &query_path());
    assert_eq!(queries.len(), 1);
    let must = &queries[0].body["filter"]["must"];
    assert_eq!(
        must[0],
        json!({"key": "amf_tenant_id", "match": {"value": TENANT}})
    );
    assert_eq!(
        must[1],
        json!({"key": "amf_workspace_id", "match": {"value": WORKSPACE}})
    );
    assert_eq!(queries[0].body["limit"], 5);
    assert_eq!(queries[0].body["with_payload"], true);

    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].entry_id, "entry-1");
    assert!((hits[0].score - 0.9).abs() < 1e-6);
    assert_eq!(hits[1].entry_id, "entry-2");
}

#[tokio::test]
async fn search_translates_filters_and_privileged_viewers() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    let backend = backend(&server, &[]);

    let mut filtered = query("q");
    filtered.filters = RecallFilters {
        tiers: Some(vec![Tier::Semantic]),
        scopes: Some(vec![Scope::Project]),
        memory_kinds: Some(vec![MemoryKind::SemanticFact]),
        path_prefixes: Some(vec!["memory/".into()]),
    };
    backend.search(&filtered).await;
    let requests = server.state.requests_for("POST", &query_path());
    let must = requests[0].body["filter"]["must"].as_array().expect("must");
    assert!(must
        .iter()
        .any(|condition| condition == &json!({"key": "tier", "match": {"any": ["semantic"]}})));
    assert!(must
        .iter()
        .any(|condition| condition == &json!({"key": "scope", "match": {"any": ["project"]}})));
    assert!(must.iter().any(|condition| condition
        == &json!({"key": "memory_kind", "match": {"any": ["semantic_fact"]}})));

    // An unprivileged viewer gets a visibility clause; a privileged one does not.
    backend.search(&query("q")).await;
    let requests = server.state.requests_for("POST", &query_path());
    let must = requests[1].body["filter"]["must"].as_array().expect("must");
    assert!(must
        .iter()
        .any(|condition| condition.get("should").is_some()));

    let admin = RecallQuery {
        viewer_privileged: true,
        ..query("q")
    };
    backend.search(&admin).await;
    let requests = server.state.requests_for("POST", &query_path());
    let must = requests[2].body["filter"]["must"].as_array().expect("must");
    assert!(must
        .iter()
        .all(|condition| condition.get("should").is_none()));
}

#[tokio::test]
async fn delete_scoped_removes_ids_in_one_scoped_request() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    let backend = backend(&server, &[]);

    backend
        .delete_scoped(TENANT, WORKSPACE, &["entry-1".into(), "entry-2".into()])
        .await;

    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(deletes.len(), 1);
    assert_eq!(
        deletes[0].body,
        json!({"filter": {"must": [
            {"key": "amf_tenant_id", "match": {"value": TENANT}},
            {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
            {"key": "entry_id", "match": {"any": ["entry-1", "entry-2"]}},
        ]}})
    );

    // An unscoped delete never reaches Qdrant (several tenants share a collection).
    backend.delete(&["entry-1".into()]).await;
    assert_eq!(server.state.requests_for("POST", &delete_path()).len(), 1);

    // Nothing to delete is not a request either.
    backend.delete_scoped(TENANT, WORKSPACE, &[]).await;
    assert_eq!(server.state.requests_for("POST", &delete_path()).len(), 1);
}

#[tokio::test]
async fn search_fails_open_when_qdrant_returns_500() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server
        .state
        .on("POST", &query_path(), |_| MockResponse::status(500));
    let backend = backend(&server, &[]);

    assert!(backend.search(&query("q")).await.is_empty());
    assert_eq!(server.state.requests_for("POST", &query_path()).len(), 1);
}

#[tokio::test]
async fn search_fails_open_when_the_embedding_service_returns_500() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on("POST", EMBEDDINGS_PATH, |_| MockResponse::status(500));
    let backend = backend(&server, &[]);

    assert!(backend.search(&query("q")).await.is_empty());
    assert!(server.state.requests_for("POST", &query_path()).is_empty());
}

#[tokio::test]
async fn write_and_delete_fail_open_when_qdrant_returns_500() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server
        .state
        .on("PUT", &points_path(), |_| MockResponse::status(500));
    server
        .state
        .on("POST", &delete_path(), |_| MockResponse::status(500));
    let backend = backend(&server, &[]);

    // Neither call panics or propagates an error.
    backend.upsert(&doc("entry-1", "x")).await;
    assert!(backend
        .try_upsert_many(&[doc("entry-1", "x")])
        .await
        .is_err());
    backend
        .delete_scoped(TENANT, WORKSPACE, &["entry-1".into()])
        .await;
}

#[tokio::test]
async fn rerank_reorders_hits_when_a_reranker_is_configured() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![
            scored("entry-1", 0.9, json!({"tier": "semantic"})),
            scored("entry-2", 0.5, json!({"tier": "semantic"})),
            scored("entry-3", 0.4, json!({"tier": "semantic"})),
        ]),
    );
    // The reranker prefers document 2 (entry-3), then document 1 (entry-2).
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [
            {"index": 2, "relevance_score": 0.95},
            {"index": 1, "relevance_score": 0.50},
            {"index": 0, "relevance_score": 0.10},
        ]}))
    });
    let backend = backend(&server, &[("RERANK_BASE_URL", &server.openai_url())]);

    // An unfiltered lane can return semantic entries, so it is reranked. (A set
    // of fewer than three hits would not be; see the policy tests.)
    let hits = backend.search(&query("q")).await;

    let ids: Vec<&str> = hits.iter().map(|hit| hit.entry_id.as_str()).collect();
    assert_eq!(ids, ["entry-3", "entry-2", "entry-1"]);
    let reranks = server.state.requests_for("POST", RERANK_PATH);
    assert_eq!(reranks.len(), 1);
    assert_eq!(reranks[0].body["query"], "q");
    assert_eq!(reranks[0].body["documents"].as_array().unwrap().len(), 3);
}

#[tokio::test]
async fn the_default_policy_skips_rerank_for_small_graph_and_tiny_lanes() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![
            scored(
                "entry-1",
                0.9,
                json!({"tier": "preferences", "owner_user_id": OWNER}),
            ),
            scored(
                "entry-2",
                0.5,
                json!({"tier": "preferences", "owner_user_id": OWNER}),
            ),
            scored(
                "entry-3",
                0.4,
                json!({"tier": "preferences", "owner_user_id": OWNER}),
            ),
        ]),
    );
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [
            {"index": 2, "relevance_score": 0.95},
            {"index": 1, "relevance_score": 0.50},
            {"index": 0, "relevance_score": 0.10},
        ]}))
    });
    let backend = backend(&server, &[("RERANK_BASE_URL", &server.openai_url())]);
    let ids = |hits: Vec<byrag_types::VectorHit>| -> Vec<String> {
        hits.into_iter().map(|hit| hit.entry_id).collect()
    };
    let non_semantic_lane = |top_k: usize| {
        let mut lane = query("q");
        lane.top_k = top_k;
        lane.filters = RecallFilters {
            tiers: Some(vec![Tier::Preferences]),
            ..RecallFilters::default()
        };
        lane
    };
    let reranks = || server.state.requests_for("POST", RERANK_PATH).len();

    // A non-semantic-only lane asking for 5 hits: the cross-encoder is not called.
    assert_eq!(ids(backend.search(&non_semantic_lane(5)).await).len(), 3);
    assert_eq!(reranks(), 0);

    // The same lane asking for more is reranked.
    assert_eq!(
        ids(backend.search(&non_semantic_lane(6)).await),
        ["entry-3", "entry-2", "entry-1"]
    );
    assert_eq!(reranks(), 1);

    // A lane that can return semantic entries is reranked.
    let mut semantic = query("q");
    semantic.filters = RecallFilters {
        tiers: Some(vec![Tier::Semantic]),
        ..RecallFilters::default()
    };
    assert_eq!(
        ids(backend.search(&semantic).await),
        ["entry-3", "entry-2", "entry-1"]
    );
    assert_eq!(reranks(), 2);

    // `all` restores reranking for every lane, `off` removes it.
    let all = backend.clone().with_rerank_policy(RerankPolicy::All);
    assert_eq!(
        ids(all.search(&non_semantic_lane(5)).await),
        ["entry-3", "entry-2", "entry-1"]
    );
    assert_eq!(reranks(), 3);
    let off = backend.with_rerank_policy(RerankPolicy::Off);
    assert_eq!(ids(off.search(&semantic).await).len(), 3);
    assert_eq!(reranks(), 3);
}

#[tokio::test]
async fn tiny_result_sets_are_never_reranked() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![scored("entry-1", 0.9, json!({"tier": "semantic"}))]),
    );
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [{"index": 0, "relevance_score": 1.0}]}))
    });
    let backend = backend(&server, &[("RERANK_BASE_URL", &server.openai_url())]);

    assert_eq!(backend.search(&query("q")).await.len(), 1);
    assert!(server.state.requests_for("POST", RERANK_PATH).is_empty());
}

#[tokio::test]
async fn priming_embeds_each_distinct_query_once_and_lanes_share_it() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    server.state.on_responder(
        "POST",
        &query_path(),
        query_responder(vec![scored("entry-1", 0.9, json!({"tier": "semantic"}))]),
    );
    let backend = backend(&server, &[]);
    let embeds = || server.state.requests_for("POST", EMBEDDINGS_PATH).len();

    let primed = backend
        .prime_query_vectors(&["  中文  回答 ".to_string(), "中文 回答".to_string()])
        .await
        .expect("primed");
    assert_eq!(primed.len(), 1);
    assert_eq!(
        primed.get("中文 回答"),
        Some(vector_for("中文 回答", DIM).as_slice())
    );
    assert_eq!(embeds(), 1);

    // Two lanes, one embedding: both lanes send the same vector to Qdrant.
    let mut lane = query("中文 回答");
    lane.filters = RecallFilters {
        tiers: Some(vec![Tier::Semantic]),
        ..RecallFilters::default()
    };
    let hits = backend.search_primed(&lane, Some(&primed)).await;
    let hits2 = backend
        .search_primed(&query("中文 回答"), Some(&primed))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits2.len(), 1);
    assert_eq!(embeds(), 1, "the primed vector is reused");
    let queries = server.state.requests_for("POST", &query_path());
    assert_eq!(queries.len(), 2);
    assert_eq!(
        f32_vector(&queries[0].body["query"]),
        vector_for("中文 回答", DIM)
    );
    assert_eq!(
        f32_vector(&queries[1].body["query"]),
        vector_for("中文 回答", DIM)
    );

    // An unprimed query on a primed backend still searches, embedding on its own.
    assert_eq!(
        backend
            .search_primed(&query("other"), Some(&primed))
            .await
            .len(),
        1
    );
    assert_eq!(embeds(), 2);
}

#[tokio::test]
async fn a_failed_primed_embedding_fails_open_without_a_second_call() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on("POST", EMBEDDINGS_PATH, |_| MockResponse::status(500));
    let backend = backend(&server, &[]);

    let primed = backend
        .prime_query_vectors(&["q".to_string()])
        .await
        .expect("primed");
    assert!(primed.is_failed("q"));
    assert_eq!(server.state.requests_for("POST", EMBEDDINGS_PATH).len(), 1);

    assert!(backend
        .search_primed(&query("q"), Some(&primed))
        .await
        .is_empty());
    assert!(backend
        .search_primed(&query("q"), Some(&primed))
        .await
        .is_empty());
    assert_eq!(
        server.state.requests_for("POST", EMBEDDINGS_PATH).len(),
        1,
        "the lanes do not retry a failed embedding"
    );
    assert!(server.state.requests_for("POST", &query_path()).is_empty());
}

#[tokio::test]
async fn prune_workspace_deletes_everything_but_the_kept_ids() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    let backend = backend(&server, &[]);

    assert_eq!(
        backend
            .prune_workspace(TENANT, WORKSPACE, &["entry-1".into(), " entry-2 ".into()])
            .await,
        Ok(0)
    );
    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(deletes.len(), 1);
    assert_eq!(
        deletes[0].body["filter"],
        json!({"must": [
            {"key": "amf_tenant_id", "match": {"value": TENANT}},
            {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
        ], "must_not": [
            {"key": "entry_id", "match": {"any": ["entry-1", "entry-2"]}},
        ]})
    );

    // Nothing to keep: only `must`, never an empty `any`.
    assert_eq!(backend.prune_workspace(TENANT, WORKSPACE, &[]).await, Ok(0));
    assert_eq!(
        backend
            .prune_workspace(TENANT, WORKSPACE, &[" ".into()])
            .await,
        Ok(0)
    );
    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(deletes.len(), 3);
    for request in &deletes[1..] {
        assert_eq!(
            request.body["filter"],
            json!({"must": [
                {"key": "amf_tenant_id", "match": {"value": TENANT}},
                {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
            ]})
        );
    }

    // A blank scope is refused before any request.
    assert!(backend.prune_workspace("", WORKSPACE, &[]).await.is_err());
    assert_eq!(server.state.requests_for("POST", &delete_path()).len(), 3);
}

#[tokio::test]
async fn cache_stats_are_reported_and_never_contain_text() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    let backend = backend(&server, &[]);

    let stats = backend.query_vector_cache_stats().expect("stats");
    assert_eq!(
        (stats.capacity, stats.entries, stats.hits, stats.misses),
        (256, 0, 0, 0)
    );
    assert_eq!(stats.ttl_s, 60.0);

    backend.search(&query("q")).await;
    backend.search(&query("q")).await;
    let stats = backend.query_vector_cache_stats().expect("stats");
    assert_eq!((stats.entries, stats.hits, stats.misses), (1, 1, 1));
    let rendered = format!("{stats:?}");
    assert!(!rendered.contains('q'));
}

#[tokio::test]
async fn an_unconfigured_backend_makes_no_request() {
    let server = MockServer::start().await;
    let backend = backend(&server, &[("EMBEDDING_BASE_URL", ""), ("QDRANT_URL", "")]);
    assert!(!backend.is_enabled());

    backend.upsert(&doc("entry-1", "x")).await;
    assert!(backend.search(&query("q")).await.is_empty());
    backend
        .delete_scoped(TENANT, WORKSPACE, &["entry-1".into()])
        .await;
    backend.prepare().await;

    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn prepare_creates_the_collection_and_tolerates_failure() {
    let server = MockServer::start().await;
    server
        .state
        .on("GET", &collection_path(""), |_| MockResponse::status(404));
    server.state.on("PUT", &collection_path(""), |_| {
        MockResponse::ok(json!({"result": true}))
    });
    let backend = backend(&server, &[]);

    backend.prepare().await;

    assert_eq!(
        server.state.requests_for("GET", &collection_path("")).len(),
        1
    );
    let created = server.state.requests_for("PUT", &collection_path(""));
    assert_eq!(created.len(), 1);
    assert_eq!(
        created[0].body,
        json!({"vectors": {"size": DIM, "distance": "Cosine"}})
    );

    // An unreachable Qdrant never propagates out of `prepare`.
    let unreachable = QdrantVectorBackend::from_lookup(|key| {
        (key == "QDRANT_URL").then(|| "http://127.0.0.1:1".to_string())
    })
    .expect("collection");
    unreachable.prepare().await;
}

#[tokio::test]
async fn the_backend_is_usable_as_a_trait_object() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(DIM);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, false));
    let backend: Arc<dyn VectorRecall> = Arc::new(backend(&server, &[]));
    assert_eq!(backend.name(), "qdrant");
    assert!(backend.is_enabled());
    backend.upsert(&doc("entry-1", "x")).await;
    assert_eq!(server.state.requests_for("PUT", &points_path()).len(), 1);
}
