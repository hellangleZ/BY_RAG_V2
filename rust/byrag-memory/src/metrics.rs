//! Process-wide request counters exposed at `GET /metrics` (Prometheus text format).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use dashmap::DashMap;

/// Latency buckets in milliseconds for the search histogram.
pub const SEARCH_LATENCY_BUCKETS_MS: [u64; 8] = [1, 5, 10, 25, 50, 100, 250, 1000];

/// Monotonic counters for one service instance.
#[derive(Debug, Default)]
pub struct Metrics {
    requests_total: AtomicU64,
    requests_failed: AtomicU64,
    writes_total: AtomicU64,
    searches_total: AtomicU64,
    reads_total: AtomicU64,
    gets_total: AtomicU64,
    deletes_total: AtomicU64,
    entries_deleted: AtomicU64,
    search_hits_total: AtomicU64,
    vector_searches_total: AtomicU64,
    search_latency_sum_us: AtomicU64,
    search_latency_max_us: AtomicU64,
    search_latency_buckets: [AtomicU64; SEARCH_LATENCY_BUCKETS_MS.len()],
    errors_by_code: DashMap<u16, AtomicU64>,
}

impl Metrics {
    /// New, zeroed counters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Count one HTTP request.
    pub fn inc_requests(&self) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one failed request with its HTTP status.
    pub fn inc_error(&self, code: u16) {
        self.requests_failed.fetch_add(1, Ordering::Relaxed);
        self.errors_by_code
            .entry(code)
            .or_default()
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Count one successful write.
    pub fn inc_writes(&self) {
        self.writes_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one read.
    pub fn inc_reads(&self) {
        self.reads_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one get.
    pub fn inc_gets(&self) {
        self.gets_total.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one delete call and the number of entries it removed.
    pub fn inc_deletes(&self, deleted: u64) {
        self.deletes_total.fetch_add(1, Ordering::Relaxed);
        self.entries_deleted.fetch_add(deleted, Ordering::Relaxed);
    }

    /// Record one search: latency and number of hits returned.
    pub fn observe_search(&self, elapsed: Duration, hits: usize, used_vector: bool) {
        self.searches_total.fetch_add(1, Ordering::Relaxed);
        self.search_hits_total
            .fetch_add(hits as u64, Ordering::Relaxed);
        if used_vector {
            self.vector_searches_total.fetch_add(1, Ordering::Relaxed);
        }
        let micros = u64::try_from(elapsed.as_micros()).unwrap_or(u64::MAX);
        self.search_latency_sum_us
            .fetch_add(micros, Ordering::Relaxed);
        self.search_latency_max_us
            .fetch_max(micros, Ordering::Relaxed);
        let millis = micros / 1000;
        for (index, bound) in SEARCH_LATENCY_BUCKETS_MS.iter().enumerate() {
            if millis <= *bound {
                self.search_latency_buckets[index].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Snapshot of the counters as Prometheus exposition text.
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("# TYPE byrag_memory_requests_total counter\n");
        out.push_str(&format!(
            "byrag_memory_requests_total {}\n",
            self.requests_total.load(Ordering::Relaxed)
        ));
        out.push_str("# TYPE byrag_memory_requests_failed_total counter\n");
        out.push_str(&format!(
            "byrag_memory_requests_failed_total {}\n",
            self.requests_failed.load(Ordering::Relaxed)
        ));
        out.push_str("# TYPE byrag_memory_errors_total counter\n");
        let mut codes: Vec<(u16, u64)> = self
            .errors_by_code
            .iter()
            .map(|entry| (*entry.key(), entry.value().load(Ordering::Relaxed)))
            .collect();
        codes.sort_by_key(|(code, _)| *code);
        for (code, count) in codes {
            out.push_str(&format!(
                "byrag_memory_errors_total{{code=\"{code}\"}} {count}\n"
            ));
        }
        for (name, counter) in [
            ("byrag_memory_writes_total", &self.writes_total),
            ("byrag_memory_reads_total", &self.reads_total),
            ("byrag_memory_gets_total", &self.gets_total),
            ("byrag_memory_deletes_total", &self.deletes_total),
            ("byrag_memory_entries_deleted_total", &self.entries_deleted),
            ("byrag_memory_searches_total", &self.searches_total),
            ("byrag_memory_search_hits_total", &self.search_hits_total),
            (
                "byrag_memory_vector_searches_total",
                &self.vector_searches_total,
            ),
        ] {
            out.push_str(&format!("# TYPE {name} counter\n"));
            out.push_str(&format!("{name} {}\n", counter.load(Ordering::Relaxed)));
        }

        out.push_str("# TYPE byrag_memory_search_ms histogram\n");
        for (index, bound) in SEARCH_LATENCY_BUCKETS_MS.iter().enumerate() {
            out.push_str(&format!(
                "byrag_memory_search_ms_bucket{{le=\"{bound}\"}} {}\n",
                self.search_latency_buckets[index].load(Ordering::Relaxed)
            ));
        }
        out.push_str(&format!(
            "byrag_memory_search_ms_bucket{{le=\"+Inf\"}} {}\n",
            self.searches_total.load(Ordering::Relaxed)
        ));
        let sum_ms = self.search_latency_sum_us.load(Ordering::Relaxed) as f64 / 1000.0;
        out.push_str(&format!("byrag_memory_search_ms_sum {sum_ms:.3}\n"));
        out.push_str(&format!(
            "byrag_memory_search_ms_count {}\n",
            self.searches_total.load(Ordering::Relaxed)
        ));
        out.push_str("# TYPE byrag_memory_search_ms_max gauge\n");
        out.push_str(&format!(
            "byrag_memory_search_ms_max {:.3}\n",
            self.search_latency_max_us.load(Ordering::Relaxed) as f64 / 1000.0
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_and_histogram_render() {
        let metrics = Metrics::new();
        metrics.inc_requests();
        metrics.inc_error(401);
        metrics.inc_error(401);
        metrics.observe_search(Duration::from_micros(2_500), 3, false);
        metrics.observe_search(Duration::from_micros(20_000), 1, true);
        metrics.inc_writes();
        metrics.inc_deletes(2);

        let text = metrics.render_prometheus();
        assert!(text.contains("byrag_memory_requests_total 1"));
        assert!(text.contains("byrag_memory_errors_total{code=\"401\"} 2"));
        assert!(text.contains("byrag_memory_searches_total 2"));
        assert!(text.contains("byrag_memory_search_hits_total 4"));
        assert!(text.contains("byrag_memory_vector_searches_total 1"));
        assert!(text.contains("byrag_memory_entries_deleted_total 2"));
        assert!(text.contains("byrag_memory_search_ms_bucket{le=\"5\"} 1"));
        assert!(text.contains("byrag_memory_search_ms_bucket{le=\"25\"} 2"));
        assert!(text.contains("byrag_memory_search_ms_bucket{le=\"+Inf\"} 2"));
        assert!(text.contains("byrag_memory_search_ms_max 20.000"));
    }
}
