//! The four benchmark scenarios.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::Request;
use byrag_memory::{http, MemoryConfig, MemoryService, TenantAllowList};
use byrag_types::{SearchRequest, WriteRequest};
use http_body_util::BodyExt;
use serde_json::json;
use tower::ServiceExt;

use crate::corpus::Corpus;
use crate::mock;
use crate::report::Scenario;
use crate::{service, tenant, workspace};

/// Hits requested per search.
const TOP_K: i64 = 5;

fn write_request(content: &str) -> WriteRequest {
    serde_json::from_value(json!({
        "tenant_id": tenant(),
        "workspace_id": workspace(),
        "tier": "semantic",
        "content": content,
    }))
    .expect("write request")
}

fn search_request(query: &str) -> SearchRequest {
    serde_json::from_value(json!({
        "tenant_id": tenant(),
        "workspace_id": workspace(),
        "query": query,
        "top_k": TOP_K,
    }))
    .expect("search request")
}

/// (a) Write latency for small entries, through the service API.
pub async fn write_latency(entries: usize, pool_size: usize) -> Scenario {
    let dir = tempfile::tempdir().expect("temp dir");
    let service = service(dir.path(), pool_size);
    let corpus = Corpus::new();

    let mut samples = Vec::with_capacity(entries);
    let started = Instant::now();
    for index in 0..entries {
        let request = write_request(&corpus.entry(index).content);
        let at = Instant::now();
        service.write(request).await.expect("write");
        samples.push(at.elapsed().as_micros() as u64);
    }
    Scenario {
        name: "write",
        detail: format!("{entries} small semantic entries (service API, one workspace)"),
        operations: entries,
        samples_us: samples,
        elapsed: started.elapsed(),
        throughput: false,
        hits: 0,
    }
}

/// A workspace pre-filled with the search corpus.
pub struct SearchFixture {
    _dir: tempfile::TempDir,
    service: Arc<MemoryService>,
    corpus: Corpus,
    entries: usize,
    seed: Duration,
}

impl SearchFixture {
    /// Build the corpus (not timed).
    pub async fn build(entries: usize, pool_size: usize) -> Self {
        let dir = tempfile::tempdir().expect("temp dir");
        let service = service(dir.path(), pool_size);
        let corpus = Corpus::new();
        let started = Instant::now();
        for index in 0..entries {
            service
                .write(write_request(&corpus.entry(index).content))
                .await
                .expect("seed write");
        }
        Self {
            _dir: dir,
            service,
            corpus,
            entries,
            seed: started.elapsed(),
        }
    }

    /// Wall time spent seeding the corpus.
    pub fn seed_elapsed(&self) -> Duration {
        self.seed
    }

    /// (b) Sequential FTS-only search latency over Chinese + English queries.
    pub async fn latency(&self, queries: usize) -> Scenario {
        let mut samples = Vec::with_capacity(queries);
        let mut hits = 0;
        let started = Instant::now();
        for index in 0..queries {
            let request = search_request(&self.corpus.query(index));
            let at = Instant::now();
            let response = self.service.search(request).await.expect("search");
            samples.push(at.elapsed().as_micros() as u64);
            hits += response.hits.len();
        }
        Scenario {
            name: "search",
            detail: format!(
                "{} entries, {queries} sequential FTS-only queries (zh/en/mixed)",
                self.entries
            ),
            operations: queries,
            samples_us: samples,
            elapsed: started.elapsed(),
            throughput: false,
            hits,
        }
    }

    /// (c) Throughput with concurrent clients.
    pub async fn concurrent(&self, clients: usize, per_client: usize) -> Scenario {
        let mut handles = Vec::with_capacity(clients);
        let started = Instant::now();
        for client in 0..clients {
            let service = Arc::clone(&self.service);
            let corpus = Corpus::new();
            handles.push(tokio::spawn(async move {
                let mut samples = Vec::with_capacity(per_client);
                let mut hits = 0;
                for index in 0..per_client {
                    let request = search_request(&corpus.query(client * 13 + index));
                    let at = Instant::now();
                    let response = service.search(request).await.expect("search");
                    samples.push(at.elapsed().as_micros() as u64);
                    hits += response.hits.len();
                }
                (samples, hits)
            }));
        }
        let mut samples = Vec::with_capacity(clients * per_client);
        let mut hits = 0;
        for handle in handles {
            let (client_samples, client_hits) = handle.await.expect("client task");
            samples.extend(client_samples);
            hits += client_hits;
        }
        let elapsed = started.elapsed();
        Scenario {
            name: "concurrent",
            detail: format!(
                "{clients} concurrent clients x {per_client} searches ({} entries)",
                self.entries
            ),
            operations: clients * per_client,
            samples_us: samples,
            elapsed,
            throughput: true,
            hits,
        }
    }

    /// (d) HTTP round trip through the Axum router (in-process, no socket).
    pub async fn http(&self, requests: usize) -> Scenario {
        let router = http::router(Arc::clone(&self.service));
        let mut samples = Vec::with_capacity(requests);
        let mut hits = 0;
        let started = Instant::now();
        for index in 0..requests {
            let body = json!({
                "tenant_id": tenant(),
                "workspace_id": workspace(),
                "query": self.corpus.query(index),
                "top_k": TOP_K,
            });
            let request = Request::builder()
                .method("POST")
                .uri("/v1/memory/search")
                .header("content-type", "application/json")
                .header("x-agent-memory-service-key", "bench-service-key")
                .body(Body::from(body.to_string()))
                .expect("request");
            let at = Instant::now();
            let response = router.clone().oneshot(request).await.expect("response");
            let bytes = response
                .into_body()
                .collect()
                .await
                .expect("body")
                .to_bytes();
            samples.push(at.elapsed().as_micros() as u64);
            let value: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
            hits += value["data"]["hits"].as_array().map_or(0, Vec::len);
        }
        Scenario {
            name: "http",
            detail: format!(
                "{requests} POST /v1/memory/search round trips (axum router, oneshot, no socket)"
            ),
            operations: requests,
            samples_us: samples,
            elapsed: started.elapsed(),
            throughput: true,
            hits,
        }
    }
}

/// One bulk retrieve whose three lanes share a query text, against a local
/// mock embedding service that takes 100 ms per request.
///
/// Round 1 is cold: the batch makes one embedding request (~100 ms) instead of
/// one per lane. The lanes run concurrently, so without the dedupe the wall
/// time would still be about one delay — what the dedupe removes is the two
/// extra calls on the embedding service, which is what queues up under load.
/// Later rounds repeat the same batch with the same mock and show the
/// query-vector cache at work (~0 ms of embedding). The seed entry's own
/// embedding is not timed.
pub async fn dedupe_latency(rounds: usize) -> Scenario {
    const EMBED_DELAY: Duration = Duration::from_millis(100);
    let dir = tempfile::tempdir().expect("temp dir");
    let server = mock::MockServer::start(EMBED_DELAY).await;
    let backend = byrag_vector_adapter::QdrantVectorBackend::from_lookup(|key| match key {
        "EMBEDDING_BASE_URL" => Some(format!("{}/v1", server.base_url)),
        "QDRANT_URL" => Some(server.base_url.clone()),
        "VECTOR_DIM" => Some(mock::DIM.to_string()),
        _ => None,
    })
    .expect("memory collection");
    let mut config = MemoryConfig::new(
        dir.path(),
        Some("bench-service-key".to_string()),
        TenantAllowList::parse("*"),
    );
    config.vector = Arc::new(backend);
    let service = Arc::new(MemoryService::new(config));

    // Seeding writes one entry, which embeds once (not timed).
    service
        .write(write_request("seed entry for the dedupe scenario"))
        .await
        .expect("seed write");
    let seeded = server.embedded_texts();

    let batch = json!({
        "tenant_id": tenant(),
        "workspace_id": workspace(),
        "actor_user_id": "bench-user",
        "queries": [
            {"name": "semantic", "kind": "search", "query": "共享 查询", "tiers": ["semantic"]},
            {"name": "semantic2", "kind": "search", "query": "共享 查询", "tiers": ["semantic"]},
            {"name": "stm", "kind": "search", "query": " 共享  查询 ", "tiers": ["stm"]},
        ]
    });

    let mut samples = Vec::with_capacity(rounds);
    let mut embedded = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let request = serde_json::from_value(batch.clone()).expect("retrieve request");
        let before = server.embedded_texts();
        let at = Instant::now();
        let response = service.retrieve(request).await.expect("retrieve");
        samples.push(at.elapsed().as_micros() as u64);
        embedded.push(server.embedded_texts() - before);
        assert!(response.results.iter().all(|result| result.ok));
    }

    assert_eq!(seeded, 1, "the seed entry was embedded once");
    assert_eq!(
        embedded[0], 1,
        "three lanes over one query text: one embedding"
    );
    assert!(
        embedded[1..].iter().all(|count| *count == 0),
        "warm batches embed nothing: {embedded:?}"
    );
    assert!(
        samples[0] < 200_000,
        "the cold batch must be about one embedding, not three: {}us",
        samples[0]
    );
    assert!(
        samples[1..].iter().all(|sample| *sample < 50_000),
        "a warm batch must not wait for an embedding: {samples:?}"
    );
    assert_eq!(server.queries(), rounds * 3, "every lane queries Qdrant");

    Scenario {
        name: "dedupe",
        detail: format!(
            "1 cold + {} warm batches of 3 same-query lanes (mock embedding 100ms; the seed entry took {seeded} embedding, not timed)",
            rounds - 1
        ),
        operations: rounds,
        samples_us: samples,
        elapsed: EMBED_DELAY,
        throughput: false,
        hits: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same mock embedding service the scenario uses, driven through one
    /// bulk retrieve: two same-query lanes take one embedding (~100 ms), and a
    /// second identical retrieve embeds nothing (~0 ms of embedding).
    #[tokio::test]
    async fn same_query_lanes_embed_once_and_a_warm_batch_embeds_nothing() {
        let server = mock::MockServer::start(Duration::from_millis(100)).await;
        let backend = byrag_vector_adapter::QdrantVectorBackend::from_lookup(|key| match key {
            "EMBEDDING_BASE_URL" => Some(format!("{}/v1", server.base_url)),
            "QDRANT_URL" => Some(server.base_url.clone()),
            "VECTOR_DIM" => Some(mock::DIM.to_string()),
            _ => None,
        })
        .expect("memory collection");
        let dir = tempfile::tempdir().expect("temp dir");
        let mut config = MemoryConfig::new(
            dir.path(),
            Some("bench-service-key".to_string()),
            TenantAllowList::parse("*"),
        );
        config.vector = Arc::new(backend);
        let service = Arc::new(MemoryService::new(config));

        let batch = json!({
            "tenant_id": tenant(),
            "workspace_id": workspace(),
            "queries": [
                {"name": "semantic", "kind": "search", "query": "同一个问题", "tiers": ["semantic"]},
                {"name": "semantic_dup", "kind": "search", "query": " 同一个问题 ", "tiers": ["semantic"]},
            ]
        });
        let server = &server;
        let run = || async {
            let request = serde_json::from_value(batch.clone()).expect("retrieve request");
            let before = server.embedded_texts();
            let at = Instant::now();
            let response = service.retrieve(request).await.expect("retrieve");
            (at.elapsed(), server.embedded_texts() - before, response)
        };

        let (cold, cold_embedded, response) = run().await;
        assert!(response.results.iter().all(|result| result.ok));
        assert_eq!(cold_embedded, 1, "one embedding for two lanes");
        assert!(
            cold >= Duration::from_millis(100) && cold < Duration::from_millis(200),
            "about one embedding, not two: {cold:?}"
        );

        let (warm, warm_embedded, response) = run().await;
        assert!(response.results.iter().all(|result| result.ok));
        assert_eq!(warm_embedded, 0, "the warm batch embeds nothing");
        assert!(
            warm < Duration::from_millis(50),
            "no embedding wait on the warm batch: {warm:?}"
        );
        assert_eq!(
            server.queries(),
            4,
            "both lanes of both batches queried Qdrant"
        );
    }

    /// Without the cache the cold number is one embedding per lane; the
    /// scenario asserts exactly that difference.
    #[tokio::test]
    async fn a_disabled_cache_makes_every_lane_embed_its_query() {
        let server = mock::MockServer::start(Duration::from_millis(20)).await;
        let backend = byrag_vector_adapter::QdrantVectorBackend::from_lookup(|key| match key {
            "EMBEDDING_BASE_URL" => Some(format!("{}/v1", server.base_url)),
            "QDRANT_URL" => Some(server.base_url.clone()),
            "VECTOR_DIM" => Some(mock::DIM.to_string()),
            "QUERY_VECTOR_CACHE_TTL_S" => Some("0".to_string()),
            _ => None,
        })
        .expect("memory collection");
        let dir = tempfile::tempdir().expect("temp dir");
        let mut config = MemoryConfig::new(
            dir.path(),
            Some("bench-service-key".to_string()),
            TenantAllowList::parse("*"),
        );
        config.vector = Arc::new(backend);
        let service = Arc::new(MemoryService::new(config));

        let batch = json!({
            "tenant_id": tenant(),
            "workspace_id": workspace(),
            "queries": [
                {"name": "semantic", "kind": "search", "query": "同一个问题", "tiers": ["semantic"]},
                {"name": "semantic_dup", "kind": "search", "query": "同一个问题", "tiers": ["semantic"]},
            ]
        });
        let before = server.embedded_texts();
        service
            .retrieve(serde_json::from_value(batch.clone()).expect("retrieve request"))
            .await
            .expect("retrieve");
        assert_eq!(
            server.embedded_texts() - before,
            1,
            "the per-request dedupe does not depend on the cache"
        );
        service
            .retrieve(serde_json::from_value(batch).expect("retrieve request"))
            .await
            .expect("retrieve");
        assert_eq!(
            server.embedded_texts() - before,
            2,
            "without the cache the second batch embeds once more"
        );
    }
}
