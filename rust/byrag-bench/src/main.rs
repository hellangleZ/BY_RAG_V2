//! Latency and throughput benchmark of the memory service.
//!
//! Run with `cargo run --release --bin byrag-bench`:
//!
//! * `-- --json` prints a machine-readable summary after the table;
//! * `-- --quick` runs a tenth of every workload;
//! * `-- --only=<write|search|concurrent|http>` runs one scenario;
//! * `-- --clients=N --per-client=M` size the concurrency scenario;
//! * `-- --pool=N` sets the SQLite reader pool size;
//! * `-- --only=dedupe` times one bulk retrieve whose lanes share a query
//!   against a local mock embedding service.
//!
//! All data is generated in a temporary directory that is removed when the
//! process exits; nothing is written to the repository.
//!
//! | Scenario | What is measured |
//! |---|---|
//! | `write` | service-level write latency for 1,000 small entries |
//! | `search` | FTS-only search latency over 10,000 entries (Chinese + English queries) |
//! | `concurrent` | search throughput with 64 concurrent clients |
//! | `http` | full HTTP round trip through the Axum router (in-process, `oneshot`) |

mod corpus;
mod mock;
mod report;
mod scenarios;

use std::time::Instant;

use byrag_memory::{MemoryConfig, MemoryService, TenantAllowList};

use report::{Report, Scenario};

const TENANT: &str = "bench-tenant";
const WORKSPACE: &str = "bench-workspace";
/// Number of small entries written in the write scenario.
const WRITE_ENTRIES: usize = 1_000;
/// Number of entries in the search corpus.
const SEARCH_ENTRIES: usize = 10_000;
/// Number of search queries timed in the search scenario.
const SEARCH_QUERIES: usize = 2_000;
/// Concurrent clients in the throughput scenario.
const CONCURRENT_CLIENTS: usize = 64;
/// SQLite reader connections per workspace: the service default, so the
/// concurrency scenario measures the shipped configuration. `--pool=N` varies it.
const POOL_SIZE: usize = byrag_memory::config::DEFAULT_POOL_SIZE;
/// Searches issued per concurrent client.
const SEARCHES_PER_CLIENT: usize = 100;
/// HTTP round trips timed in the HTTP scenario.
const HTTP_REQUESTS: usize = 1_000;
/// Rounds of the dedupe scenario (one cold batch, then warm batches).
const DEDUPE_ROUNDS: usize = 4;

fn main() {
    let json = std::env::args().any(|arg| arg == "--json");
    let quick = std::env::args().any(|arg| arg == "--quick");
    let scale = if quick { 10 } else { 1 };
    let only = std::env::args().find_map(|arg| arg.strip_prefix("--only=").map(str::to_string));
    let wanted = |name: &str| only.as_deref().is_none_or(|only| only == name);
    let number = |flag: &str, default: usize| {
        std::env::args()
            .find_map(|arg| arg.strip_prefix(flag).and_then(|v| v.parse().ok()))
            .unwrap_or(default)
    };
    let clients = number("--clients=", CONCURRENT_CLIENTS);
    let per_client = number("--per-client=", SEARCHES_PER_CLIENT / scale);
    let pool = number("--pool=", POOL_SIZE);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    let started = Instant::now();
    let (scenarios, seed) = runtime.block_on(async {
        let mut out: Vec<Scenario> = Vec::new();
        if wanted("write") {
            out.push(scenarios::write_latency(WRITE_ENTRIES / scale, pool).await);
        }
        let search = scenarios::SearchFixture::build(SEARCH_ENTRIES / scale, pool).await;
        let seed = search.seed_elapsed();
        if wanted("search") {
            out.push(search.latency(SEARCH_QUERIES / scale).await);
        }
        if wanted("concurrent") {
            out.push(search.concurrent(clients, per_client).await);
        }
        if wanted("http") {
            out.push(search.http(HTTP_REQUESTS / scale).await);
        }
        if wanted("dedupe") {
            out.push(scenarios::dedupe_latency(DEDUPE_ROUNDS.max(2)).await);
        }
        (out, seed)
    });

    let report = Report {
        entries: SEARCH_ENTRIES / scale,
        seed,
        pool,
        clients,
        elapsed: started.elapsed(),
        scenarios,
    };
    report.print();
    if json {
        println!("{}", report.to_json());
    }
}

/// A service over a fresh temporary data root.
pub fn service(root: &std::path::Path, pool_size: usize) -> std::sync::Arc<MemoryService> {
    let mut config = MemoryConfig::new(
        root,
        Some("bench-service-key".to_string()),
        TenantAllowList::parse("*"),
    );
    config.index_pool_size = pool_size;
    std::sync::Arc::new(MemoryService::new(config))
}

pub const fn tenant() -> &'static str {
    TENANT
}

pub const fn workspace() -> &'static str {
    WORKSPACE
}
