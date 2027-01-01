//! Process-wide counters, exposed as Prometheus text on `/metrics` and JSON on
//! `/api/metrics`. No labels carry tenant ids or user data.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde_json::json;

/// Counters are only ever incremented; this keeps call sites free of `Ordering` noise.
pub trait Counter {
    /// Add `amount` to the counter.
    fn add(&self, amount: u64);
    /// Add one to the counter.
    fn inc(&self);
    /// Subtract one from the counter (gauges).
    fn dec(&self);
}

impl Counter for AtomicU64 {
    fn add(&self, amount: u64) {
        self.fetch_add(amount, Ordering::Relaxed);
    }

    fn inc(&self) {
        self.fetch_add(1, Ordering::Relaxed);
    }

    fn dec(&self) {
        self.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Monotonic counters and point-in-time gauges.
#[derive(Debug, Default)]
pub struct Metrics {
    /// Requests started, by route.
    pub requests_total: AtomicU64,
    /// Requests that ended with a 4xx/5xx.
    pub request_errors_total: AtomicU64,
    /// Requests currently in flight.
    pub active_requests: AtomicU64,
    /// Successful `/api/query` and `/api/query/stream` completions.
    pub queries_total: AtomicU64,
    /// Query answers served from the cache.
    pub cache_hits_total: AtomicU64,
    /// Retrieval calls that returned at least one chunk.
    pub retrieval_results_total: AtomicU64,
    /// Documents ingested.
    pub documents_indexed_total: AtomicU64,
    /// Chunks ingested.
    pub chunks_indexed_total: AtomicU64,
    /// LLM completion calls.
    pub llm_calls_total: AtomicU64,
    /// LLM calls that failed.
    pub llm_errors_total: AtomicU64,
    /// LLM tokens reported by the provider.
    pub llm_tokens_total: AtomicU64,
    /// Embedding batches sent.
    pub embedding_calls_total: AtomicU64,
    /// Rerank calls.
    pub rerank_calls_total: AtomicU64,
    /// Rerank calls that fell back to RRF ordering.
    pub rerank_failures_total: AtomicU64,
    /// Decision calls that returned a verdict.
    pub decision_calls_total: AtomicU64,
    /// Decision calls that failed open.
    pub decision_failures_total: AtomicU64,
    /// Graph context lookups that produced context.
    pub graph_context_total: AtomicU64,
    /// Requests rejected by the rate limiter.
    pub rate_limited_total: AtomicU64,
    /// Completed HTTP requests observed for duration histogram (microseconds sum).
    pub request_duration_count: AtomicU64,
    /// Sum of completed HTTP request durations in microseconds.
    pub request_duration_sum_us: AtomicU64,
}

impl Metrics {
    /// A fresh, shared instance.
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Prometheus text exposition (format version 0.0.4).
    pub fn to_prometheus(&self) -> String {
        let mut out = String::new();
        let counters: [(&str, &str, &AtomicU64); 16] = [
            ("byrag_requests_total", "Requests started", &self.requests_total),
            ("byrag_request_errors_total", "Requests that failed", &self.request_errors_total),
            ("byrag_queries_total", "Completed queries", &self.queries_total),
            ("byrag_cache_hits_total", "Query answers served from cache", &self.cache_hits_total),
            ("byrag_retrieval_results_total", "Chunks returned by retrieval", &self.retrieval_results_total),
            ("byrag_documents_indexed_total", "Documents ingested", &self.documents_indexed_total),
            ("byrag_chunks_indexed_total", "Chunks ingested", &self.chunks_indexed_total),
            ("byrag_llm_calls_total", "LLM completion calls", &self.llm_calls_total),
            ("byrag_llm_errors_total", "Failed LLM calls", &self.llm_errors_total),
            ("byrag_llm_tokens_total", "LLM tokens reported by the provider", &self.llm_tokens_total),
            ("byrag_embedding_calls_total", "Embedding batches", &self.embedding_calls_total),
            ("byrag_rerank_calls_total", "Rerank calls", &self.rerank_calls_total),
            ("byrag_rerank_failures_total", "Rerank calls that fell back", &self.rerank_failures_total),
            ("byrag_decision_calls_total", "Decision calls that answered", &self.decision_calls_total),
            ("byrag_decision_failures_total", "Decision calls that failed open", &self.decision_failures_total),
            ("byrag_graph_context_total", "Graph lookups that produced context", &self.graph_context_total),
        ];
        for (name, help, value) in counters {
            out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} counter\n{name} {}\n", value.load(Ordering::Relaxed)));
        }
        let gauges: [(&str, &str, &AtomicU64); 2] = [
            ("byrag_active_requests", "Requests in flight", &self.active_requests),
            ("byrag_rate_limited_total", "Requests rejected by the rate limiter", &self.rate_limited_total),
        ];
        for (name, help, value) in gauges {
            out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} gauge\n{name} {}\n", value.load(Ordering::Relaxed)));
        }
        out
    }

    /// The same values as JSON.
    pub fn to_json(&self) -> serde_json::Value {
        let value = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        json!({
            "requests_total": value(&self.requests_total),
            "request_errors_total": value(&self.request_errors_total),
            "active_requests": value(&self.active_requests),
            "queries_total": value(&self.queries_total),
            "cache_hits_total": value(&self.cache_hits_total),
            "retrieval_results_total": value(&self.retrieval_results_total),
            "documents_indexed_total": value(&self.documents_indexed_total),
            "chunks_indexed_total": value(&self.chunks_indexed_total),
            "llm_calls_total": value(&self.llm_calls_total),
            "llm_errors_total": value(&self.llm_errors_total),
            "llm_tokens_total": value(&self.llm_tokens_total),
            "embedding_calls_total": value(&self.embedding_calls_total),
            "rerank_calls_total": value(&self.rerank_calls_total),
            "rerank_failures_total": value(&self.rerank_failures_total),
            "decision_calls_total": value(&self.decision_calls_total),
            "decision_failures_total": value(&self.decision_failures_total),
            "graph_context_total": value(&self.graph_context_total),
            "rate_limited_total": value(&self.rate_limited_total),
            "rag_request_total": {"type": "counter", "value": value(&self.requests_total)},
            "rag_request_errors_total": {"type": "counter", "value": value(&self.request_errors_total)},
            "rag_active_requests": {"type": "gauge", "value": value(&self.active_requests)},
            "rag_request_duration_seconds": {
                "type": "histogram",
                "count": value(&self.request_duration_count),
                "sum": (value(&self.request_duration_sum_us) as f64) / 1_000_000.0,
                "mean": if value(&self.request_duration_count) > 0 {
                    (value(&self.request_duration_sum_us) as f64) / 1_000_000.0 / value(&self.request_duration_count) as f64
                } else { 0.0 },
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_output_has_one_line_per_metric() {
        let metrics = Metrics::default();
        metrics.requests_total.add(3);
        metrics.llm_tokens_total.add(42);
        let text = metrics.to_prometheus();
        assert!(text.contains("byrag_requests_total 3\n"));
        assert!(text.contains("byrag_llm_tokens_total 42\n"));
        assert!(text.contains("# TYPE byrag_active_requests gauge"));
        for line in text.lines().filter(|line| !line.starts_with('#') && !line.is_empty()) {
            let parts: Vec<&str> = line.split(' ').collect();
            assert_eq!(parts.len(), 2, "{line}");
            assert!(parts[1].parse::<u64>().is_ok(), "{line}");
        }
    }

    #[test]
    fn json_output_matches_the_counters() {
        let metrics = Metrics::default();
        metrics.queries_total.add(2);
        metrics.rate_limited_total.add(1);
        let json = metrics.to_json();
        assert_eq!(json["queries_total"], 2);
        assert_eq!(json["rate_limited_total"], 1);
        assert_eq!(json["requests_total"], 0);
    }
}
