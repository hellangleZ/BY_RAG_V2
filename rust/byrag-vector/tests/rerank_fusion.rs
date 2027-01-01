//! Reranking, embedding helpers, fusion and the disabled mode.

mod common;

use std::time::Duration;

use byrag_vector::{
    content_hash, rrf_fuse, rrf_fuse_default, LexicalHit, MemoryVectorIndex, VectorConfig,
    VectorError, VectorHit, VectorQuery, RRF_DEFAULT_K,
};
use common::*;
use serde_json::json;

fn hits(ids: &[&str]) -> Vec<VectorHit> {
    ids.iter()
        .map(|id| VectorHit {
            entry_id: (*id).to_string(),
            path: format!("memory/{id}.md"),
            line: 1,
            ..VectorHit::default()
        })
        .collect()
}

fn ids(hits: &[VectorHit]) -> Vec<&str> {
    hits.iter().map(|hit| hit.entry_id.as_str()).collect()
}

#[tokio::test]
async fn rerank_reorders_hits_by_relevance() {
    let server = MockServer::start().await;
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [
            {"index": 0, "relevance_score": 0.10},
            {"index": 1, "relevance_score": 0.95},
            {"index": 2, "relevance_score": 0.50},
        ]}))
    });
    let index = index(&server, &[]);

    let ranked = index.rerank("查询", hits(&["a", "b", "c"]), None).await;

    assert_eq!(ids(&ranked), vec!["b", "c", "a"]);

    let requests = server.state.requests_for("POST", RERANK_PATH);
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].body["model"], "jinaai/jina-reranker-v3.5");
    assert_eq!(requests[0].body["query"], "查询");
    assert_eq!(
        requests[0].body["documents"],
        json!(["", "", ""]),
        "documents are the hit texts"
    );
    assert_eq!(requests[0].body["top_n"], 3);
}

#[tokio::test]
async fn rerank_sends_hit_text_clipped_to_3000_chars() {
    let server = MockServer::start().await;
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [{"index": 0, "relevance_score": 1.0}]}))
    });
    let index = index(&server, &[("RERANK_API_KEY", TEST_KEY)]);
    let mut candidates = hits(&["a", "b"]);
    candidates[0].text = "记".repeat(3_500);
    candidates[1].text = "短".to_string();

    index.rerank("q", candidates, None).await;

    let requests = server.state.requests_for("POST", RERANK_PATH);
    let documents = requests[0].body["documents"].as_array().expect("documents");
    assert_eq!(
        documents[0].as_str().expect("document").chars().count(),
        3000
    );
    assert_eq!(documents[1], "短");
    assert_eq!(
        requests[0].header("authorization"),
        Some("Bearer test-key-not-a-secret")
    );
}

#[tokio::test]
async fn rerank_respects_top_n() {
    let server = MockServer::start().await;
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [
            {"index": 0, "relevance_score": 0.1},
            {"index": 1, "relevance_score": 0.9},
            {"index": 2, "relevance_score": 0.5},
        ]}))
    });
    let index = index(&server, &[]);

    let ranked = index.rerank("q", hits(&["a", "b", "c"]), Some(2)).await;

    assert_eq!(ids(&ranked), vec!["b", "c"]);
    let requests = server.state.requests_for("POST", RERANK_PATH);
    assert_eq!(requests[0].body["top_n"], 2);
}

#[tokio::test]
async fn rerank_caps_the_request_at_the_documented_document_count() {
    let server = MockServer::start().await;
    server.state.on("POST", RERANK_PATH, |request| {
        let count = request.body["documents"].as_array().map_or(0, Vec::len);
        let results: Vec<_> = (0..count)
            .map(|i| json!({"index": i, "relevance_score": i as f64}))
            .collect();
        MockResponse::ok(json!({"results": results}))
    });
    let index = index(&server, &[]);
    let candidates: Vec<VectorHit> = (0..150)
        .map(|i| VectorHit {
            entry_id: format!("e{i}"),
            ..VectorHit::default()
        })
        .collect();

    let ranked = index.rerank("q", candidates, None).await;

    let requests = server.state.requests_for("POST", RERANK_PATH);
    let sent = requests[0].body["documents"]
        .as_array()
        .expect("documents")
        .len();
    assert_eq!(sent, byrag_vector::MAX_RERANK_DOCS);
    assert_eq!(sent, 20, "20 candidates are scored per rerank call");
    assert_eq!(ranked.len(), 150);
    assert_eq!(ranked[0].entry_id, "e19");
    assert_eq!(ranked[19].entry_id, "e0");
    assert_eq!(ranked[20].entry_id, "e20", "unscored hits keep their order");
    assert_eq!(ranked[149].entry_id, "e149");
}

#[tokio::test]
async fn rerank_is_not_called_for_fewer_than_two_hits() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    assert!(index.rerank("q", Vec::new(), None).await.is_empty());
    let single = index.rerank("q", hits(&["a"]), None).await;
    assert_eq!(ids(&single), vec!["a"]);
    let single_truncated = index.rerank("q", hits(&["a"]), Some(0)).await;
    assert!(single_truncated.is_empty());

    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn rerank_fails_open_on_errors_timeouts_and_garbage() {
    let server = MockServer::start().await;
    let index = index(&server, &[("RERANK_TIMEOUT", "0.2")]);
    let input = hits(&["a", "b", "c"]);

    server
        .state
        .on("POST", RERANK_PATH, |_| MockResponse::status(500));
    assert_eq!(
        ids(&index.rerank("q", input.clone(), None).await),
        vec!["a", "b", "c"]
    );

    server
        .state
        .on("POST", RERANK_PATH, |_| MockResponse::raw(200, "not json"));
    assert_eq!(
        ids(&index.rerank("q", input.clone(), None).await),
        vec!["a", "b", "c"]
    );

    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": []}))
    });
    assert_eq!(
        ids(&index.rerank("q", input.clone(), None).await),
        vec!["a", "b", "c"]
    );

    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [{"index": 7, "relevance_score": 1.0}]}))
    });
    assert_eq!(
        ids(&index.rerank("q", input.clone(), None).await),
        vec!["a", "b", "c"]
    );

    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [{"index": 1, "relevance_score": 1.0}]}))
            .delayed(Duration::from_secs(3))
    });
    assert_eq!(
        ids(&index.rerank("q", input.clone(), None).await),
        vec!["a", "b", "c"]
    );

    let offline = index_for(&server, &[("RERANK_BASE_URL", "http://127.0.0.1:1/v1")]);
    assert_eq!(
        ids(&offline.rerank("q", input.clone(), None).await),
        vec!["a", "b", "c"]
    );

    assert_eq!(
        ids(&index.rerank("q", input, Some(2)).await),
        vec!["a", "b"],
        "the fallback still honors top_n"
    );
}

#[tokio::test]
async fn rerank_keeps_hits_the_reranker_did_not_score() {
    let server = MockServer::start().await;
    server.state.on("POST", RERANK_PATH, |_| {
        MockResponse::ok(json!({"results": [{"index": 2, "relevance_score": 0.9}]}))
    });
    let index = index(&server, &[]);

    let ranked = index.rerank("q", hits(&["a", "b", "c"]), None).await;

    assert_eq!(ids(&ranked), vec!["c", "a", "b"]);
}

#[tokio::test]
async fn embed_texts_batches_and_preserves_order() {
    let server = MockServer::start().await;
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, true));
    let index = index(&server, &[("EMBEDDING_BATCH_SIZE", "2")]);
    let texts = ["第一条", "second", "第三条", "4", "第五条"];

    let vectors = index.embed_texts(&texts).await.expect("embeddings");

    assert_eq!(vectors.len(), 5);
    for (vector, text) in vectors.iter().zip(texts) {
        assert_eq!(*vector, vector_for(text, DIM));
    }
    assert_eq!(server.state.requests_for("POST", EMBEDDINGS_PATH).len(), 3);
    assert!(index
        .embed_texts::<String>(&[])
        .await
        .expect("empty")
        .is_empty());
}

#[tokio::test]
async fn embed_query_applies_the_prefix_once() {
    let server = MockServer::start().await;
    // Cache off: both spellings embed, so the wire carries the prefix once each.
    let index = index(
        &server,
        &[
            ("EMBEDDING_QUERY_PREFIX", "Query: "),
            ("QUERY_VECTOR_CACHE_TTL_S", "0"),
        ],
    );
    let query = "向量召回";

    assert_eq!(
        index.embed_query(query).await.expect("query embedding"),
        vector_for("Query: 向量召回", DIM)
    );
    assert_eq!(
        index
            .embed_query("Query: 向量召回")
            .await
            .expect("query embedding"),
        vector_for("Query: 向量召回", DIM)
    );

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed[0].inputs(), vec!["Query: 向量召回"]);
    assert_eq!(embed[1].inputs(), vec!["Query: 向量召回"]);
}

#[tokio::test]
async fn embedding_helpers_report_bad_responses() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    server.state.on("POST", EMBEDDINGS_PATH, |_| {
        MockResponse::raw(200, r#"{"data":[{"index":0,"embedding":[0.1,0.2]}]}"#)
    });
    let error = index
        .embed_query("q")
        .await
        .expect_err("dimension mismatch");
    assert!(
        matches!(
            error,
            VectorError::Response {
                service: "embedding",
                ..
            }
        ),
        "{error}"
    );
    assert!(
        error.to_string().contains("expected dimension 1024, got 2"),
        "{error}"
    );

    server.state.on("POST", EMBEDDINGS_PATH, |_| {
        MockResponse::raw(200, r#"{"data":[{"index":0,"embedding":[0.1,0.2]}]}"#)
    });
    let error = index
        .embed_texts(&["a", "b"])
        .await
        .expect_err("count mismatch");
    assert!(
        error.to_string().contains("expected 2 embeddings, got 1"),
        "{error}"
    );

    let mut non_finite = vec![0.1; DIM];
    non_finite[DIM - 1] = 1e300;
    server.state.on("POST", EMBEDDINGS_PATH, move |_| {
        MockResponse::ok(json!({"data": [{"index": 0, "embedding": non_finite}]}))
    });
    let error = index
        .embed_query("q")
        .await
        .expect_err("non-finite component");
    assert!(error.to_string().contains("NaN or infinite"), "{error}");

    server.state.on("POST", EMBEDDINGS_PATH, |_| {
        MockResponse::raw(200, r#"{"data":[]}"#)
    });
    let error = index.embed_texts(&["a"]).await.expect_err("count mismatch");
    assert!(
        error.to_string().contains("expected 1 embeddings, got 0"),
        "{error}"
    );

    server
        .state
        .on("POST", EMBEDDINGS_PATH, |_| MockResponse::status(401));
    let error = index.embed_query("q").await.expect_err("401");
    assert!(
        matches!(
            error,
            VectorError::Status {
                service: "embedding",
                status: 401,
                ..
            }
        ),
        "{error}"
    );
}

#[tokio::test]
async fn embedding_helpers_require_a_configured_endpoint() {
    let server = MockServer::start().await;
    let index =
        MemoryVectorIndex::new(config(&server, &[("EMBEDDING_BASE_URL", "")])).expect("index");

    let error = index.embed_query("q").await.expect_err("not configured");
    assert!(
        matches!(error, VectorError::NotConfigured("EMBEDDING_BASE_URL")),
        "{error}"
    );
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn disabled_index_is_a_no_op() {
    let server = MockServer::start().await;
    let empty = VectorConfig::from_lookup(|_| None);
    let index = MemoryVectorIndex::new(empty).expect("default collection");

    assert!(!index.enabled());
    assert!(!index.qdrant_configured());
    assert!(!index.rerank_enabled());
    assert_eq!(index.collection(), "byrag_amf_memory");
    assert_eq!(index.vector_dim(), 1024);
    assert_eq!(
        index
            .upsert(vec![point("entry-1", "a")])
            .await
            .expect("upsert"),
        0
    );
    assert_eq!(
        index
            .upsert_with_vectors(vec![point("entry-1", "a")], vec![vec![0.0; 1024]])
            .await
            .expect("upsert"),
        0
    );
    index.ensure_collection().await.expect("ensure");
    index
        .delete(TENANT, WORKSPACE, Some("entry-1"), None)
        .await
        .expect("delete");
    assert!(index
        .search(VectorQuery::new("q", TENANT, WORKSPACE))
        .await
        .is_empty());
    assert_eq!(
        ids(&index.rerank("q", hits(&["a", "b"]), None).await),
        vec!["a", "b"]
    );
    assert!(server.state.requests().is_empty());

    // A disabled index still refuses an unsafe delete.
    assert!(index.delete(TENANT, WORKSPACE, None, None).await.is_err());
}

#[tokio::test]
async fn index_without_qdrant_still_embeds() {
    let server = MockServer::start().await;
    let index = index(&server, &[("QDRANT_URL", "")]);

    assert!(!index.enabled());
    assert!(!index.qdrant_configured());
    assert_eq!(
        index.embed_query("q").await.expect("embedding"),
        vector_for("q", DIM)
    );
    assert_eq!(
        index
            .upsert(vec![point("entry-1", "a")])
            .await
            .expect("upsert"),
        0
    );
    assert!(index
        .search(VectorQuery::new("q", TENANT, WORKSPACE))
        .await
        .is_empty());
}

#[tokio::test]
async fn index_without_reranker_returns_its_input() {
    let server = MockServer::start().await;
    let index = index(&server, &[("RERANK_BASE_URL", "")]);

    assert!(index.enabled());
    assert!(!index.rerank_enabled());
    assert_eq!(
        ids(&index.rerank("q", hits(&["a", "b", "c"]), Some(2)).await),
        vec!["a", "b"]
    );
    assert!(server.state.requests_for("POST", RERANK_PATH).is_empty());
}

#[tokio::test]
async fn configuration_debug_output_has_no_keys() {
    let server = MockServer::start().await;
    let index = index(
        &server,
        &[
            ("EMBEDDING_API_KEY", TEST_KEY),
            ("RERANK_API_KEY", TEST_KEY),
            ("QDRANT_API_KEY", TEST_KEY),
        ],
    );

    let rendered = format!("{:?} {:?}", index, index.config());

    assert!(!rendered.contains(TEST_KEY), "{rendered}");
    assert_eq!(rendered.matches("<redacted>").count(), 6);
}

#[test]
fn rrf_fuse_merges_both_sources() {
    let vector = vec![
        VectorHit {
            entry_id: "a".into(),
            path: "memory/a.md".into(),
            line: 1,
            text: "vector text".into(),
            tier: "semantic".into(),
            ..VectorHit::default()
        },
        VectorHit {
            entry_id: "b".into(),
            path: "memory/b.md".into(),
            line: 2,
            ..VectorHit::default()
        },
    ];
    let lexical = vec![
        LexicalHit {
            entry_id: "b".into(),
            path: "memory/b.md".into(),
            line: 2,
            scope: "workspace".into(),
            ..LexicalHit::default()
        },
        LexicalHit {
            entry_id: "c".into(),
            path: "memory/c.md".into(),
            line: 3,
            ..LexicalHit::default()
        },
    ];

    let fused = rrf_fuse(vector.clone(), lexical.clone(), RRF_DEFAULT_K);

    let order: Vec<&str> = fused.iter().map(|hit| hit.entry_id.as_str()).collect();
    assert_eq!(order, vec!["b", "a", "c"]);
    let by_id = |id: &str| fused.iter().find(|hit| hit.entry_id == id).expect("hit");
    assert_eq!(by_id("b").sources, vec!["vector", "lexical"]);
    assert_eq!(by_id("a").sources, vec!["vector"]);
    assert_eq!(by_id("c").sources, vec!["lexical"]);
    assert_eq!(by_id("b").score, 1.0 / 62.0 + 1.0 / 61.0);
    assert_eq!(by_id("a").score, 1.0 / 61.0);
    assert_eq!(by_id("c").score, 1.0 / 62.0);
    assert_eq!(by_id("a").text, "vector text");
    assert_eq!(by_id("a").tier, "semantic");
    assert_eq!(by_id("b").scope, "workspace");
    assert_eq!(rrf_fuse_default(vector, lexical), fused);
    assert!(rrf_fuse(Vec::new(), Vec::new(), RRF_DEFAULT_K).is_empty());
}

#[test]
fn rrf_fuse_deduplicates_by_path_and_line_without_an_entry_id() {
    let vector = vec![VectorHit {
        path: "memory/x.md".into(),
        line: 7,
        text: "vector text".into(),
        content_hash: content_hash("vector text"),
        ..VectorHit::default()
    }];
    let lexical = vec![
        LexicalHit {
            path: "memory/x.md".into(),
            line: 7,
            text: "lexical text".into(),
            ..LexicalHit::default()
        },
        LexicalHit {
            path: "memory/y.md".into(),
            line: 1,
            ..LexicalHit::default()
        },
    ];

    let fused = rrf_fuse(vector, lexical, RRF_DEFAULT_K);

    assert_eq!(fused.len(), 2);
    assert_eq!(fused[0].path, "memory/x.md");
    assert_eq!(fused[0].line, 7);
    assert_eq!(fused[0].sources, vec!["vector", "lexical"]);
    assert_eq!(fused[0].text, "vector text");
    assert_eq!(fused[0].content_hash, content_hash("vector text"));
    assert_eq!(fused[1].path, "memory/y.md");
    assert_eq!(fused[1].sources, vec!["lexical"]);
}
