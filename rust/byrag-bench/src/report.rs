//! Percentiles, the printed table and the JSON summary.

use std::time::Duration;

/// Latency summary of one scenario.
#[derive(Debug, Clone)]
pub struct Scenario {
    /// Scenario name.
    pub name: &'static str,
    /// What is measured.
    pub detail: String,
    /// Number of operations timed.
    pub operations: usize,
    /// Individual latencies in microseconds.
    pub samples_us: Vec<u64>,
    /// Total wall time.
    pub elapsed: Duration,
    /// `true` when the scenario reports throughput instead of latency.
    pub throughput: bool,
    /// Number of hits returned in total (search scenarios).
    pub hits: usize,
}

impl Scenario {
    /// 50th percentile in microseconds.
    pub fn p50(&self) -> u64 {
        self.percentile(0.50)
    }

    /// 95th percentile in microseconds.
    pub fn p95(&self) -> u64 {
        self.percentile(0.95)
    }

    /// 99th percentile in microseconds.
    pub fn p99(&self) -> u64 {
        self.percentile(0.99)
    }

    /// Arithmetic mean in microseconds.
    pub fn mean(&self) -> f64 {
        if self.samples_us.is_empty() {
            return 0.0;
        }
        self.samples_us.iter().sum::<u64>() as f64 / self.samples_us.len() as f64
    }

    /// Nearest-rank percentile over the sorted samples.
    fn percentile(&self, quantile: f64) -> u64 {
        if self.samples_us.is_empty() {
            return 0;
        }
        let mut sorted = self.samples_us.clone();
        sorted.sort_unstable();
        let rank = (quantile * sorted.len() as f64).ceil() as usize;
        sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
    }

    /// Operations per second over the scenario's wall time.
    pub fn ops_per_second(&self) -> f64 {
        let seconds = self.elapsed.as_secs_f64();
        if seconds <= 0.0 {
            return 0.0;
        }
        self.operations as f64 / seconds
    }
}

/// The whole benchmark run.
pub struct Report {
    /// Number of entries in the search corpus.
    pub entries: usize,
    /// Wall time spent seeding the search corpus (not part of any scenario).
    pub seed: Duration,
    /// SQLite reader connections per workspace.
    pub pool: usize,
    /// Concurrent clients of the throughput scenario.
    pub clients: usize,
    /// Total wall time of the run.
    pub elapsed: Duration,
    /// One entry per scenario.
    pub scenarios: Vec<Scenario>,
}

impl Report {
    /// Print the table.
    pub fn print(&self) {
        println!(
            "byrag-bench: {} entries in the search corpus (seeded in {:.2}s), \
             {} reader connections per workspace, {} concurrent clients, total {:.2}s",
            self.entries,
            self.seed.as_secs_f64(),
            self.pool,
            self.clients,
            self.elapsed.as_secs_f64()
        );
        println!();
        println!(
            "{:<12} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "scenario", "ops", "p50", "p95", "p99", "mean", "max", "ops/s"
        );
        println!("{}", "-".repeat(88));
        for scenario in &self.scenarios {
            let max = scenario.samples_us.iter().copied().max().unwrap_or(0);
            println!(
                "{:<12} {:>8} {:>9}us {:>9}us {:>9}us {:>9}us {:>9}us {:>10.1}",
                scenario.name,
                scenario.operations,
                scenario.p50(),
                scenario.p95(),
                scenario.p99(),
                scenario.mean().round() as u64,
                max,
                scenario.ops_per_second(),
            );
        }
        println!();
        for scenario in &self.scenarios {
            let hits = if scenario.hits > 0 {
                format!(", {} hits", scenario.hits)
            } else {
                String::new()
            };
            println!("{:<12} {}{}", scenario.name, scenario.detail, hits);
        }
        println!();
        for scenario in &self.scenarios {
            if scenario.throughput {
                println!(
                    "{:<12} {:.1} searches/s with the wall time above",
                    scenario.name,
                    scenario.ops_per_second()
                );
            }
        }
    }

    /// The same numbers as one JSON object.
    pub fn to_json(&self) -> String {
        let scenarios: Vec<serde_json::Value> = self
            .scenarios
            .iter()
            .map(|scenario| {
                serde_json::json!({
                    "name": scenario.name,
                    "detail": scenario.detail,
                    "operations": scenario.operations,
                    "p50_us": scenario.p50(),
                    "p95_us": scenario.p95(),
                    "p99_us": scenario.p99(),
                    "mean_us": scenario.mean(),
                    "max_us": scenario.samples_us.iter().copied().max().unwrap_or(0),
                    "elapsed_ms": scenario.elapsed.as_secs_f64() * 1000.0,
                    "ops_per_second": scenario.ops_per_second(),
                    "hits": scenario.hits,
                })
            })
            .collect();
        serde_json::json!({
            "entries": self.entries,
            "pool_size": self.pool,
            "concurrent_clients": self.clients,
            "seed_s": self.seed.as_secs_f64(),
            "elapsed_s": self.elapsed.as_secs_f64(),
            "scenarios": scenarios,
        })
        .to_string()
    }
}
