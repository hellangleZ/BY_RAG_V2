//! Embedding and rerank integration tests against a local mock server.

mod common;

use std::time::Duration;

use byrag_models::config::Secret;
use byrag_models::{EmbeddingClient, EmbeddingConfig, RerankClient, RerankConfig};
use common::{json, text, MockServer};
use serde_json::{json, Value};

fn embedding_config(server: &MockServer, batch_size: usize, query_prefix: &str) -> EmbeddingConfig {
    EmbeddingConfig {
        base_url: Some(format!("{}/v1", server.base_url)),
        api_key: Secret::new("test-embedding-key"),
        model: "jinaai/jina-embeddings-v5-omni-small".into(),
        timeout: Duration::from_secs(5),
        batch_size,
        query_prefix: query_prefix.into(),
    }
}

/// Build an embeddings response whose `index` values are deliberately shuffled.
///
/// Each vector encodes the global text id taken from the `text-N` input, so
/// the test can tell both within-batch and across-batch ordering apart.
fn shuffled_embeddings(inputs: &[String], dim: usize) -> Value {
    let data: Vec<Value> = inputs
        .iter()
        .enumerate()
        .rev()
        .map(|(position, text)| {
            let id: usize = text
                .rsplit_once('-')
                .and_then(|(_, n)| n.parse().ok())
                .unwrap_or(position);
            json!({
                "index": position,
                "embedding": (0..dim).map(|d| (id * 10 + d) as f32).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({ "data": data })
}

fn texts(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("text-{i}")).collect()
}

/// The `input` array of a recorded embeddings request.
fn input_texts(recorded: &common::Recorded) -> Vec<String> {
    recorded.body["input"]
        .as_array()
        .expect("input array")
        .iter()
        .map(|v| v.as_str().expect("string input").to_string())
        .collect()
}

#[tokio::test]
async fn batches_preserve_input_order() {
    // Return each batch's vectors in reverse index order; the client must
    // restore both the within-batch and the across-batch order.
    let server = MockServer::start(|recorded, _| {
        let inputs = input_texts(recorded);
        json(200, shuffled_embeddings(&inputs, 3))
    })
    .await;
    let client = EmbeddingClient::new(embedding_config(&server, 2, "")).expect("client");

    let vectors = client.embed(&texts(5), false).await.expect("embeddings");

    assert_eq!(vectors.len(), 5);
    assert_eq!(server.count(), 3, "5 texts in batches of 2");
    for (i, vector) in vectors.iter().enumerate() {
        assert_eq!(vector.len(), 3);
        assert_eq!(vector[0], (i * 10) as f32, "text {i} is out of order");
    }

    let first = &server.requests()[0];
    assert_eq!(first.method, "POST");
    assert_eq!(first.path, "/v1/embeddings");
    assert_eq!(
        first.header("authorization"),
        Some("Bearer test-embedding-key")
    );
    assert_eq!(first.body["model"], "jinaai/jina-embeddings-v5-omni-small");
    assert_eq!(first.body["input"], json!(["text-0", "text-1"]));
    assert_eq!(
        server.requests()[1].body["input"],
        json!(["text-2", "text-3"])
    );
    assert_eq!(server.requests()[2].body["input"], json!(["text-4"]));
}

#[tokio::test]
async fn query_prefix_is_applied_only_to_queries() {
    let server = MockServer::start(|recorded, _| {
        let inputs = input_texts(recorded);
        json(200, shuffled_embeddings(&inputs, 2))
    })
    .await;
    let client = EmbeddingClient::new(embedding_config(&server, 64, "query: ")).expect("client");

    client
        .embed(&texts(2), true)
        .await
        .expect("query embeddings");
    assert_eq!(
        server.last().body["input"],
        json!(["query: text-0", "query: text-1"])
    );

    client
        .embed(&texts(2), false)
        .await
        .expect("passage embeddings");
    assert_eq!(server.last().body["input"], json!(["text-0", "text-1"]));

    // Already-prefixed text is not prefixed twice; blank text is replaced by a
    // single space first and then prefixed, as the Python vectorizer does.
    client
        .embed(&["query: keep".to_string(), "   ".to_string()], true)
        .await
        .expect("query embeddings");
    assert_eq!(
        server.last().body["input"],
        json!(["query: keep", "query:  "])
    );
}

#[tokio::test]
async fn empty_input_makes_no_request() {
    let server = MockServer::json(200, json!({"data": []})).await;
    let client = EmbeddingClient::new(embedding_config(&server, 64, "")).expect("client");
    assert!(client.embed(&[], false).await.expect("empty").is_empty());
    assert_eq!(server.count(), 0);
}

#[tokio::test]
async fn dimension_mismatch_across_batches_is_an_error() {
    // The first batch answers with 3-dim vectors, the second with 4-dim ones.
    let server = MockServer::start(|_, index| {
        if index == 0 {
            json(200, shuffled_embeddings(&["text-0".to_string()], 3))
        } else {
            json(200, shuffled_embeddings(&["text-1".to_string()], 4))
        }
    })
    .await;
    let client = EmbeddingClient::new(embedding_config(&server, 1, "")).expect("client");

    let err = client.embed(&texts(2), false).await.expect_err("must fail");
    let message = err.to_string();
    assert!(message.contains("dimension mismatch"), "{message}");
    assert!(message.contains("3 dimensions"), "{message}");
    assert!(message.contains("4"), "{message}");
}

#[tokio::test]
async fn dimension_mismatch_within_a_batch_is_an_error() {
    let server = MockServer::json(
        200,
        json!({"data": [
            {"index": 0, "embedding": [1.0, 2.0, 3.0]},
            {"index": 1, "embedding": [1.0, 2.0]}
        ]}),
    )
    .await;
    let client = EmbeddingClient::new(embedding_config(&server, 64, "")).expect("client");

    let err = client.embed(&texts(2), false).await.expect_err("must fail");
    assert!(err.to_string().contains("dimension mismatch"));
}

#[tokio::test]
async fn wrong_vector_count_is_an_error() {
    let server = MockServer::json(200, shuffled_embeddings(&["text-0".to_string()], 3)).await;
    let client = EmbeddingClient::new(embedding_config(&server, 64, "")).expect("client");

    let err = client.embed(&texts(2), false).await.expect_err("must fail");
    assert!(err.to_string().contains("sent 2 texts but received 1"));
}

#[tokio::test]
async fn http_error_is_reported_with_status() {
    let server = MockServer::start(|_, _| text(500, "embedding backend exploded")).await;
    let client = EmbeddingClient::new(embedding_config(&server, 64, "")).expect("client");

    let err = client.embed(&texts(1), false).await.expect_err("must fail");
    assert!(err.is_status(500), "{err}");
    assert!(err.to_string().contains("embedding backend exploded"));
    assert!(!err.is_transport());
}

#[tokio::test]
async fn unconfigured_embedding_client_reports_the_variable() {
    let err = EmbeddingClient::new(EmbeddingConfig {
        base_url: None,
        api_key: Secret::default(),
        model: "m".into(),
        timeout: Duration::from_secs(1),
        batch_size: 1,
        query_prefix: String::new(),
    })
    .expect_err("must fail");
    assert!(err.to_string().contains("EMBEDDING_BASE_URL"));
}

fn rerank_config(server: &MockServer) -> RerankConfig {
    RerankConfig {
        base_url: Some(format!("{}/v1", server.base_url)),
        api_key: Secret::new("test-rerank-key"),
        model: "jinaai/jina-reranker-v3.5".into(),
        timeout: Duration::from_secs(5),
    }
}

fn docs() -> Vec<String> {
    vec!["alpha".into(), "beta".into(), "gamma".into()]
}

#[tokio::test]
async fn rerank_returns_hits_sorted_by_descending_score() {
    let server = MockServer::json(
        200,
        json!({"results": [
            {"index": 0, "relevance_score": 0.1},
            {"index": 2, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.5}
        ]}),
    )
    .await;
    let client = RerankClient::new(rerank_config(&server)).expect("client");

    let hits = client.rerank("q", &docs(), None).await.expect("rerank");

    let order: Vec<usize> = hits.iter().map(|h| h.index).collect();
    assert_eq!(order, vec![2, 1, 0]);
    let scores: Vec<f64> = hits.iter().map(|h| h.score).collect();
    assert_eq!(scores, vec![0.9, 0.5, 0.1]);

    let request = server.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/rerank");
    assert_eq!(
        request.header("authorization"),
        Some("Bearer test-rerank-key")
    );
    assert_eq!(request.body["model"], "jinaai/jina-reranker-v3.5");
    assert_eq!(request.body["query"], "q");
    assert_eq!(request.body["documents"], json!(["alpha", "beta", "gamma"]));
    assert_eq!(request.body["top_n"], 3);
}

#[tokio::test]
async fn rerank_top_n_is_sent_and_applied() {
    let server = MockServer::json(
        200,
        json!({"results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.5},
            {"index": 0, "relevance_score": 0.1}
        ]}),
    )
    .await;
    let client = RerankClient::new(rerank_config(&server)).expect("client");

    let hits = client.rerank("q", &docs(), Some(2)).await.expect("rerank");

    assert_eq!(hits.len(), 2);
    assert_eq!(server.only().body["top_n"], 2);
}

#[tokio::test]
async fn rerank_fail_open_returns_original_order_on_500() {
    let server = MockServer::start(|_, _| text(500, "reranker down")).await;
    let client = RerankClient::new(rerank_config(&server)).expect("client");

    assert_eq!(
        client.rerank_fail_open("q", &docs(), None).await,
        vec![0, 1, 2]
    );
    assert_eq!(
        client.rerank_fail_open("q", &docs(), Some(2)).await,
        vec![0, 1]
    );
    assert_eq!(server.count(), 2);
}

#[tokio::test]
async fn rerank_fail_open_returns_original_order_on_transport_failure() {
    let url = common::closed_port_url().await;
    let client = RerankClient::new(RerankConfig {
        base_url: Some(format!("{url}/v1")),
        api_key: Secret::default(),
        model: "m".into(),
        timeout: Duration::from_millis(500),
    })
    .expect("client");

    assert_eq!(
        client.rerank_fail_open("q", &docs(), None).await,
        vec![0, 1, 2]
    );
}

#[tokio::test]
async fn rerank_fail_open_uses_reranked_order_on_success() {
    let server = MockServer::json(
        200,
        json!({"results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.5}
        ]}),
    )
    .await;
    let client = RerankClient::new(rerank_config(&server)).expect("client");

    assert_eq!(
        client.rerank_fail_open("q", &docs(), None).await,
        vec![2, 0]
    );
}

#[tokio::test]
async fn rerank_empty_results_fall_back_to_original_order() {
    let server = MockServer::json(200, json!({"results": []})).await;
    let client = RerankClient::new(rerank_config(&server)).expect("client");

    assert_eq!(
        client.rerank_fail_open("q", &docs(), None).await,
        vec![0, 1, 2]
    );
}

#[tokio::test]
async fn rerank_empty_docs_make_no_request() {
    let server = MockServer::json(200, json!({"results": []})).await;
    let client = RerankClient::new(rerank_config(&server)).expect("client");

    assert!(client
        .rerank("q", &[], None)
        .await
        .expect("empty")
        .is_empty());
    assert!(client.rerank_fail_open("q", &[], None).await.is_empty());
    assert_eq!(server.count(), 0);
}
