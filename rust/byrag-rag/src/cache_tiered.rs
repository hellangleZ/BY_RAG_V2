//! L1 LRU + optional Redis L2 cache and corpus versions. Owned by Worker B2 (shared with B1 via frozen signatures).
#![allow(dead_code)]
#![allow(unused_variables)]
#![allow(missing_docs)]
use std::path::PathBuf;

#[derive(Debug)]
pub struct TieredCache;
impl TieredCache {
    pub fn new(_dir: PathBuf) -> Self { Self }
    /// Cache summary for `/api/cluster/status` (`{"backend": ..., "query_cache": {...}, "embedding_cache": {...}}`).
    pub fn stats(&self) -> serde_json::Value { serde_json::json!({"backend": "l1_memory"}) }
    /// Backend mode string: `"l1_memory"` or `"l1+redis"`.
    pub fn backend_mode(&self) -> String { "l1_memory".to_string() }
    /// Invalidate local cached query results of one tenant.
    pub fn invalidate_tenant(&self, _tenant_id: &str) {}
}

/// Per-tenant monotonic corpus versions (in-memory + optional Redis `byrag:ver:<tenant>`).
#[derive(Clone, Debug)]
pub struct CorpusVersions;
impl CorpusVersions {
    pub fn new(_root: PathBuf) -> Self { Self }
    pub fn get(&self, _tenant_id: &str) -> u64 { 0 }
    pub async fn get_async(&self, _tenant_id: &str) -> u64 { 0 }
    pub fn bump(&self, _tenant_id: &str) -> u64 { 0 }
    pub async fn bump_async(&self, _tenant_id: &str) -> u64 { 0 }
}
