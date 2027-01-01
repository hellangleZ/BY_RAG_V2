//! Concurrency gate and cross-request query-embedding batching tests.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use byrag_vector::VectorQuery;
use common::*;
use serde_json::json;

#[tokio::test]
async fn concurrent_queries_merge_into_batched_requests_and_are_fast() {
    let server = MockServer::start().await;
    let calls = Arc::new(AtomicUsize::new(0));
    // Simulate A102 behavior: one global mutex serializes each HTTP batch, each batch takes ~60ms per request + 4ms per text.
    let lock = Arc::new(std::sync::Mutex::new(()));
    let cur = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));

    server.state.on("POST", EMBEDDINGS_PATH, {
        let lock = Arc::clone(&lock);
        let calls = Arc::clone(&calls);
        let cur = Arc::clone(&cur);
        let peak = Arc::clone(&peak);
        move |req: &RecordedRequest| {
            let now_in = cur.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now_in, Ordering::SeqCst);
            let _guard = lock.lock().unwrap();
            calls.fetch_add(1, Ordering::SeqCst);
            let inputs = req.body["input"].as_array().cloned().unwrap_or_default();
            // Under lock: simulate GPU forward cost (~12ms base + 3ms per text)
            std::thread::sleep(Duration::from_millis(12 + 3 * inputs.len() as u64));
            cur.fetch_sub(1, Ordering::SeqCst);
            let data: Vec<_> = inputs.iter().enumerate().map(|(i, t)| {
                json!({"index": i, "embedding": vector_for(t.as_str().unwrap_or(""), DIM)})
            }).collect();
            MockResponse::ok(json!({"data": data}))
        }
    });

    // Disable query cache so all 8 queries actually hit embedding
    let idx = index(&server, &[
        ("QUERY_VECTOR_CACHE_CAPACITY", "0"),
        ("EMBEDDING_COALESCE_WINDOW_MS", "20"),
    ]);
    assert_eq!(idx.max_concurrency(), 4, "default concurrency must be 4");

    server.state.on_responder("POST", &query_path(), query_responder(vec![]));
    let t0 = std::time::Instant::now();
    let handles: Vec<_> = (0..8).map(|i| {
        let c = idx.clone();
        tokio::spawn(async move {
            c.search(VectorQuery::new(format!("question {i}"), TENANT, WORKSPACE)).await
        })
    }).collect();
    for h in handles { h.await.unwrap(); }
    let merged_elapsed = t0.elapsed().as_millis();
    let merged_calls = calls.load(Ordering::SeqCst);

    // With 8 queries coalesced into 1 batch, there should be ~1 HTTP batch (or <=2 if split by timing),
    // and wall time should be way below 8 * (12 + 3) = 120ms serial + lock overhead.
    assert!(merged_calls <= 3, "expected coalesced batches (<=3 calls for 8 concurrent queries), got {merged_calls} calls");

    // Now compare with coalescing DISABLED (window=0) on a fresh index:
    calls.store(0, Ordering::SeqCst);
    let idx_nobatch = index(&server, &[
        ("QUERY_VECTOR_CACHE_CAPACITY", "0"),
        ("EMBEDDING_COALESCE_WINDOW_MS", "0"),
    ]);
    let t1 = std::time::Instant::now();
    let handles: Vec<_> = (0..8).map(|i| {
        let c = idx_nobatch.clone();
        tokio::spawn(async move {
            c.search(VectorQuery::new(format!("other question {i}"), TENANT, WORKSPACE)).await
        })
    }).collect();
    for h in handles { h.await.unwrap(); }
    let unbatched_elapsed = t1.elapsed().as_millis();
    let unbatched_calls = calls.load(Ordering::SeqCst);

    println!("coalesced: {} ms, {} HTTP calls; unbatched: {} ms, {} HTTP calls",
             merged_elapsed, merged_calls, unbatched_elapsed, unbatched_calls);
    assert_eq!(unbatched_calls, 8, "unbatched mode should make 8 separate HTTP calls");
    assert!(unbatched_elapsed > merged_elapsed + 40,
            "batching should be substantially faster than serial queueing ({merged_elapsed}ms vs {unbatched_elapsed}ms)");
}

#[tokio::test]
async fn max_concurrency_gate_is_configurable_via_env_and_method() {
    // Env config default and override
    let mut env = std::collections::HashMap::new();
    env.insert("EMBEDDING_MAX_WORKERS".to_string(), "7".to_string());
    let cfg = byrag_vector::VectorConfig::from_lookup(|k| env.get(k).cloned());
    assert_eq!(cfg.embedding.max_concurrency, 7);

    env.insert("EMBEDDING_MAX_WORKERS".to_string(), "0".to_string());
    let cfg_zero = byrag_vector::VectorConfig::from_lookup(|k| env.get(k).cloned());
    assert_eq!(cfg_zero.embedding.max_concurrency, 1, "concurrency clamped to >= 1");

    // Default is 4
    let cfg_default = byrag_vector::VectorConfig::from_lookup(|_| None);
    assert_eq!(cfg_default.embedding.max_concurrency, 4);

    // Programmatic override
    let server = MockServer::start().await;
    let idx = index(&server, &[]).with_max_concurrency(9).unwrap();
    assert_eq!(idx.max_concurrency(), 9);
}

#[tokio::test]
async fn batch_failure_falls_back_to_individual_items() {
    let server = MockServer::start().await;
    let fail_batch = Arc::new(AtomicUsize::new(0));
    let single_ok = Arc::new(AtomicUsize::new(0));
    server.state.on("POST", EMBEDDINGS_PATH, {
        let fail_batch = Arc::clone(&fail_batch);
        let single_ok = Arc::clone(&single_ok);
        move |req: &RecordedRequest| {
            let inputs = req.body["input"].as_array().cloned().unwrap_or_default();
            if inputs.len() > 1 {
                fail_batch.fetch_add(1, Ordering::SeqCst);
                return MockResponse::status(500);
            }
            single_ok.fetch_add(1, Ordering::SeqCst);
            MockResponse::ok(json!({"data": [{"index": 0, "embedding": vector_for(inputs[0].as_str().unwrap_or(""), DIM)}]}))
        }
    });
    server.state.on_responder("POST", &query_path(), query_responder(vec![]));
    let idx = index(&server, &[
        ("QUERY_VECTOR_CACHE_CAPACITY", "0"),
        ("EMBEDDING_COALESCE_WINDOW_MS", "20"),
    ]);
    // 4 concurrent distinct searches -> batched once (500) -> fallback to 4 individual OK calls
    let handles: Vec<_> = (0..4).map(|i| {
        let c = idx.clone();
        tokio::spawn(async move {
            c.search(VectorQuery::new(format!("fallback test q{i}"), TENANT, WORKSPACE)).await
        })
    }).collect();
    for h in handles { h.await.unwrap(); }
    // Qdrant mock returns empty hits -> verify via embed_queries directly to inspect vector success
    let res = idx.embed_queries(&["embed fallback a".into(), "embed fallback b".into(), "embed fallback c".into()]).await;
    assert_eq!(res.len(), 3);
    for (_, r) in res {
        assert!(r.is_ok(), "fallback single-item embedding must succeed: {r:?}");
    }
    assert!(fail_batch.load(Ordering::SeqCst) >= 1);
    assert!(single_ok.load(Ordering::SeqCst) >= 4);
}
