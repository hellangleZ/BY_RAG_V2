//! Original Python BY_RAG black-box acceptance suite (Worker C — independent verifier).
//!
//! Ports all 76 original Python test functions (`test_api.py` 36, `test_auth.py` 15,
//! `test_core_logic.py` 13, `test_unified_ontology_perf.py` 12) plus explicit
//! Python-specific regression tests to Rust `#[tokio::test]` functions driving
//! the real Axum HTTP router over TCP against stateful mock Qdrant / Neo4j / LLM /
//! embedding / rerank / decision upstreams.
//!
//! This target deliberately does NOT use `mod common;` (shared `tests/common/mod.rs`);
//! its self-contained harness lives in `tests/original_parity/harness.rs`.

#[path = "original_parity/harness.rs"]
mod harness;

#[path = "original_parity/neo4j_engine.rs"]
mod neo4j_engine;

#[path = "original_parity/test_app.rs"]
mod test_app;

#[path = "original_parity/fixtures.rs"]
mod fixtures;

#[path = "original_parity/test_api.rs"]
mod test_api;

#[path = "original_parity/test_auth.rs"]
mod test_auth;

#[path = "original_parity/test_core_logic.rs"]
mod test_core_logic;

#[path = "original_parity/test_ontology_perf.rs"]
mod test_ontology_perf;

#[path = "original_parity/harness_selftest.rs"]
mod harness_selftest;

#[path = "original_parity/redis_mock.rs"]
mod redis_mock;

#[path = "original_parity/test_jobs_redis.rs"]
mod test_jobs_redis;

#[path = "original_parity/test_graph_extra.rs"]
mod test_graph_extra;
