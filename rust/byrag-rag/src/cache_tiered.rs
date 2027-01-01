//! L1 LRU + optional Redis L2 cache and corpus versions.
//! Owned by Worker B2. Public signatures below are FROZEN — `pipeline.rs` and `state.rs` call them.
#![allow(missing_docs)]

use std::path::PathBuf;
use std::time::Duration;
use serde_json::Value;

pub struct TieredCache;

impl TieredCache {
    /// Construct from configured TTL/capacity and a local persistence dir; Redis enabled via `REDIS_URL` env.
    pub fn new(ttl: Duration, capacity: usize, root: PathBuf) -> Self {
        Self::with_redis(ttl, capacity, root, std::env::var("REDIS_URL").ok().filter(|s| !s.trim().is_empty()))
    }

    /// Construct with an explicit Redis URL (used by hermetic tests).
    pub fn with_redis(_ttl: Duration, _capacity: usize, _root: PathBuf, _redis_url: Option<String>) -> Self { Self }

    pub fn is_enabled(&self) -> bool { false }

    pub async fn get(&self, _key: &str) -> Option<Value> { None }

    pub async fn insert(&self, _key: String, _body: Value) {}

    pub fn invalidate_tenant(&self, _tenant_id: &str) {}

    pub fn stats(&self) -> Value {
        serde_json::json!({"backend": self.backend_mode(), "query_cache": {"size":0,"max_size":0,"hits":0,"misses":0,"hit_rate":0.0}, "embedding_cache": {"size":0,"max_size":0,"hits":0,"misses":0,"hit_rate":0.0}})
    }

    pub fn backend_mode(&self) -> String { "l1_memory".to_string() }

    pub async fn get_embedding(&self, _key: &str) -> Option<Vec<f32>> { None }

    pub async fn set_embedding(&self, _key: &str, _vector: &[f32], _ttl_secs: u64) {}

    pub fn make_query_key(tenant_id: &str, corpus_version: u64, question: &str, flags: &str) -> String {
        format!("byrag:q:{tenant_id}:v{corpus_version}:{question}:{flags}")
    }

    pub fn make_embedding_key(model_tag: &str, text: &str) -> String {
        format!("byrag:emb:{model_tag}:{text}")
    }
}

/// Per-tenant monotonic corpus versions (in-memory + optional Redis `byrag:ver:<tenant>`).
#[derive(Clone, Debug)]
pub struct CorpusVersions;

impl CorpusVersions {
    pub fn new(_root: PathBuf) -> Self { Self }

    pub fn with_redis(_root: PathBuf, _redis_url: Option<String>) -> Self { Self }

    pub fn get(&self, _tenant_id: &str) -> u64 { 0 }

    pub async fn get_async(&self, _tenant_id: &str) -> u64 { 0 }

    pub fn bump(&self, _tenant_id: &str) -> u64 { 0 }

    pub async fn bump_async(&self, _tenant_id: &str) -> u64 { 0 }
}
