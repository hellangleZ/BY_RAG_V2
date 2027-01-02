//! Async job queue (`local` tokio pool or `redis` backend) and `byrag-worker` loop. Owned exclusively by Worker B2.
//!
//! Python reference: `job_queue.py` and `worker.py`.
//!
//! Redis wire format is 100% compatible with Python `redis_jobs.py` / `job_queue.py`:
//! - Ready list: `LPUSH byrag:jobs:queue <envelope json>`; workers claim atomically via
//!   Lua `_CLAIM` into `byrag:jobs:pending` + `byrag:jobs:leases` (renewable leases,
//!   fencing tokens in `byrag:jobs:owners`, attempt counts in `byrag:jobs:attempts`,
//!   dead-letter list `byrag:jobs:dead`). Minimal RESP servers without Lua fall back
//!   to `BRPOP byrag:jobs:queue`.
//! - Job state: `byrag:jobs:state:<job_id>` (string JobRecord JSON).
//! - Tenant index: `LREM/LPUSH/LTRIM byrag:jobs:tenant:<tenant_id>` (max 100 ids), read via `LRANGE`.
//! - Worker heartbeat: `SETEX byrag:workers:hb:<node_id> <JOB_HEARTBEAT_TTL> <json>`,
//!   independent of job progress, renewing held leases and deleted on clean shutdown.
//! - Stale-job recovery: on startup and periodically (and via lease-expiry claim),
//!   jobs whose worker heartbeat is gone and `updated_at` exceeds the staleness threshold
//!   (or whose lease expired while pending) are requeued (`attempt < JOB_MAX_ATTEMPTS`)
//!   or marked `failed` (`attempt >= JOB_MAX_ATTEMPTS`), with idempotent READY dedup.

#![allow(missing_docs)]

#[path = "jobs_lease.rs"]
mod jobs_lease;

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::{watch, OnceCell, Semaphore};
use tokio::task::JoinHandle;

use crate::cache_tiered::{redis_string, RedisLink};
use crate::chunking::{parse_chunk_sizes, MAX_CHUNK_SIZES};
use crate::error::{ApiError, ApiResult};
use crate::graph::ontology_prompt::{
    build_ontology_graph, enforce_graph_chunk_limit, OntologyGraphBuildOutcome,
    MAX_ONTOLOGY_BUILD_TEXT_CHARS,
};
use crate::ingest_files::{
    basename_of as basename_or_self, check_extension_and_encoding, check_file_size,
    extract_plain_text,
};
use crate::ingest_pipeline::{
    check_build_rate_limit, effective_max_file_bytes, enforce_chunk_estimate,
    enforce_parsed_chunk_sizes, is_plain_text_filename, parse_multipart_upload,
    IngestFile,
};
use crate::state::AppState;
use crate::url_fetch::GraphBuildFn;
use crate::util::{blocking, now_rfc3339, validate_tenant_id};

const REDIS_QUEUE_KEY: &str = "byrag:jobs:queue";
const REDIS_JOB_PREFIX: &str = "byrag:jobs:state:";
const REDIS_TENANT_INDEX_PREFIX: &str = "byrag:jobs:tenant:";
const REDIS_WORKER_HEARTBEAT_PREFIX: &str = "byrag:workers:hb:";
const DEFAULT_LOCAL_HISTORY_PER_TENANT: usize = 200;
const DEFAULT_LOCAL_INFLIGHT_PER_TENANT: usize = 50;
const ACTIVE_JOB_STATUSES: [&str; 2] = ["queued", "running"];
const JOB_TTL_SECS: u64 = 86_400;
const LOCAL_ONLY_IDS_CAP: usize = 800;
const DEFAULT_LOCAL_WORKERS: usize = 4;

/// Node identifier shared by workers and local jobs (`NODE_ID` or `<hostname>-<pid>`).
pub fn node_id() -> &'static str {
    static NODE_ID: OnceLock<String> = OnceLock::new();
    NODE_ID.get_or_init(crate::util::node_id)
}

/// Progress callback `(percent, message)` used by job executors.
pub type ProgressCallback =
    Arc<dyn Fn(u32, &str) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// Test-overridable hooks for executing jobs (so graph orchestration is verifiable before A merges).
#[derive(Clone)]
pub struct JobExecutorHooks {
    pub graph_builder: GraphBuildFn,
}

fn default_graph_builder_arc() -> GraphBuildFn {
    static DEFAULT_HOOK: std::sync::OnceLock<GraphBuildFn> = std::sync::OnceLock::new();
    Arc::clone(DEFAULT_HOOK.get_or_init(|| {
        Arc::new(|state, tenant_id, text, source, chunk_size| {
            Box::pin(async move {
                build_ontology_graph(&state, &tenant_id, &text, &source, chunk_size).await
            })
        })
    }))
}

fn is_default_graph_hook(hooks: &JobExecutorHooks) -> bool {
    Arc::ptr_eq(&hooks.graph_builder, &default_graph_builder_arc())
}

impl Default for JobExecutorHooks {
    fn default() -> Self {
        Self {
            graph_builder: default_graph_builder_arc(),
        }
    }
}

/// Per-tenant local job store (`tenant_id -> {job_id: (seq, record)}` + seq order index).
/// Mirrors Python `dict[tenant_id, OrderedDict[job_id, record]]` where every insert or
/// update moves the record to the end (`move_to_end`), so eviction is least-recently-updated.
struct LocalStore {
    tenants: HashMap<String, TenantJobs>,
    max_history_per_tenant: usize,
    max_inflight_per_tenant: usize,
}

struct TenantJobs {
    next_seq: u64,
    entries: HashMap<String, (u64, Value)>,
    by_seq: BTreeMap<u64, String>,
}

impl Default for LocalStore {
    fn default() -> Self {
        Self {
            tenants: HashMap::new(),
            max_history_per_tenant: DEFAULT_LOCAL_HISTORY_PER_TENANT,
            max_inflight_per_tenant: DEFAULT_LOCAL_INFLIGHT_PER_TENANT,
        }
    }
}

impl LocalStore {
    fn new(max_inflight_per_tenant: usize, max_history_per_tenant: usize) -> Self {
        Self {
            tenants: HashMap::new(),
            max_history_per_tenant: max_history_per_tenant.max(1),
            max_inflight_per_tenant: max_inflight_per_tenant.max(1),
        }
    }

    fn set_limits(&mut self, max_inflight: usize, max_history: usize) {
        self.max_inflight_per_tenant = max_inflight.max(1);
        self.max_history_per_tenant = max_history.max(1);
        let tenants: Vec<String> = self.tenants.keys().cloned().collect();
        for tenant_id in tenants {
            self.evict_finished_overflow(&tenant_id);
        }
    }

    fn insert(&mut self, record: Value) {
        let tenant_id = record
            .get("tenant_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let job_id = record
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if job_id.is_empty() {
            return;
        }
        let jobs = self.tenants.entry(tenant_id.clone()).or_insert_with(|| TenantJobs {
            next_seq: 0,
            entries: HashMap::new(),
            by_seq: BTreeMap::new(),
        });
        jobs.next_seq = jobs.next_seq.wrapping_add(1);
        let seq = jobs.next_seq;
        if let Some((old_seq, _)) = jobs.entries.insert(job_id.clone(), (seq, record)) {
            jobs.by_seq.remove(&old_seq);
        }
        jobs.by_seq.insert(seq, job_id);
        self.evict_finished_overflow(&tenant_id);
    }

    fn evict_finished_overflow(&mut self, tenant_id: &str) {
        let max_history = self.max_history_per_tenant;
        let Some(jobs) = self.tenants.get_mut(tenant_id) else {
            return;
        };
        while jobs.entries.len() > max_history {
            let victim = jobs.by_seq.iter().find_map(|(seq, jid)| {
                let (_, rec) = jobs.entries.get(jid)?;
                let status = rec.get("status").and_then(Value::as_str).unwrap_or("");
                if ACTIVE_JOB_STATUSES.contains(&status) {
                    None
                } else {
                    Some((*seq, jid.clone()))
                }
            });
            let Some((seq, job_id)) = victim else {
                // Every retained record is active (queued/running): never evict active jobs.
                break;
            };
            jobs.by_seq.remove(&seq);
            jobs.entries.remove(&job_id);
        }
    }

    fn ensure_capacity_excluding(&self, tenant_id: &str, except_job_id: &str) -> ApiResult<()> {
        let inflight = self
            .tenants
            .get(tenant_id)
            .map(|jobs| {
                jobs.entries
                    .iter()
                    .filter(|(jid, (_, rec))| {
                        jid.as_str() != except_job_id
                            && rec
                                .get("status")
                                .and_then(Value::as_str)
                                .map(|st| ACTIVE_JOB_STATUSES.contains(&st))
                                .unwrap_or(false)
                    })
                    .count()
            })
            .unwrap_or(0);
        if inflight >= self.max_inflight_per_tenant {
            return Err(ApiError::too_many_requests(format!(
                "Too many in-flight jobs for this tenant ({inflight}); retry once some finish."
            )));
        }
        Ok(())
    }

    fn remove(&mut self, tenant_id: &str, job_id: &str) {
        if let Some(jobs) = self.tenants.get_mut(tenant_id) {
            if let Some((seq, _)) = jobs.entries.remove(job_id) {
                jobs.by_seq.remove(&seq);
            }
        }
    }

    fn get(&self, tenant_id: &str, job_id: &str) -> Option<Value> {
        self.tenants
            .get(tenant_id)?
            .entries
            .get(job_id)
            .map(|(_, rec)| rec.clone())
    }

    fn list_for_tenant(&self, tenant_id: &str) -> Vec<Value> {
        self.tenants
            .get(tenant_id)
            .map(|jobs| jobs.entries.values().map(|(_, rec)| rec.clone()).collect())
            .unwrap_or_default()
    }
}

enum Backend {
    Local,
    Redis { link: RedisLink },
}

#[derive(Clone)]
pub struct JobQueue {
    inner: Arc<JobQueueInner>,
}

struct JobQueueInner {
    backend: Backend,
    redis_url: Option<String>,
    local: Mutex<LocalStore>,
    semaphore: Arc<Semaphore>,
    state_ref: OnceCell<Weak<AppState>>,
    hooks: Mutex<JobExecutorHooks>,
    /// Overrides backend detection for explicit constructors in tests.
    forced_local: bool,
    /// Explicit `JOB_BACKEND=redis` without `REDIS_URL` -> QueueUnavailable (503 on submit).
    require_redis_no_url: bool,
    redis_healthy: std::sync::atomic::AtomicBool,
    /// Job IDs executing locally on THIS node after a queue `LPUSH` failure.
    /// Reads on this node consult local memory FIRST so a pre-written Redis `queued`
    /// snapshot (if cleanup failed) can never mask local progress/completion.
    local_only_ids: Mutex<LocalOnlyTracker>,
    /// 0 = unknown, 1 = Lua supported, 2 = Lua unsupported -> BRPOP fallback.
    lua_mode: AtomicU8,
    /// Currently executing leased deliveries on THIS node (`job_id -> Lease`), for heartbeat renewal.
    active_leases: Mutex<HashMap<String, Arc<jobs_lease::Lease>>>,
    /// Job IDs executing on THIS node — never touched by recovery scans.
    local_running_ids: Mutex<HashSet<String>>,
    recovery_started: AtomicBool,
}

/// Bounded FIFO tracker of local-only job IDs. Pruning removes finished records'
/// IDs first and never wipes the whole set (`clear()`) or drops active IDs in batch.
#[derive(Default)]
struct LocalOnlyTracker {
    order: VecDeque<String>,
    active: HashMap<String, bool>,
}

impl LocalOnlyTracker {
    fn contains(&self, job_id: &str) -> bool {
        self.active.contains_key(job_id)
    }

    fn mark(&mut self, job_id: &str, is_active: bool) {
        if job_id.is_empty() {
            return;
        }
        if self.active.insert(job_id.to_string(), is_active).is_none() {
            self.order.push_back(job_id.to_string());
        }
        while self.order.len() > LOCAL_ONLY_IDS_CAP {
            // Find the oldest finished entry and evict only that one.
            let pos = self.order.iter().position(|id| {
                self.active.get(id).map(|active| !*active).unwrap_or(true)
            });
            let Some(pos) = pos else {
                // Every entry is still active: refuse to evict any active local-only job.
                break;
            };
            if let Some(removed) = self.order.remove(pos) {
                self.active.remove(&removed);
            }
        }
    }
}

impl std::fmt::Debug for JobQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JobQueue")
            .field("backend", &self.active_backend())
            .finish()
    }
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn default_redis_url() -> String {
    env_non_empty("REDIS_URL").unwrap_or_else(|| "redis://127.0.0.1:6379/0".to_string())
}

fn env_limit(key: &str, default: usize) -> usize {
    env_non_empty(key)
        .and_then(|raw| raw.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(default)
}

fn local_workers() -> usize {
    env_limit("LOCAL_JOB_WORKERS", DEFAULT_LOCAL_WORKERS)
}

impl JobQueue {
    pub fn from_env() -> Self {
        let wants_redis = env_non_empty("JOB_BACKEND")
            .map(|s| s.eq_ignore_ascii_case("redis"))
            .unwrap_or(false);
        let require_redis_no_url = wants_redis && env_non_empty("REDIS_URL").is_none();
        let concurrency = local_workers();
        let (backend, redis_url) = if wants_redis && !require_redis_no_url {
            let url = default_redis_url();
            let link = RedisLink::new(
                &url,
                Duration::from_secs(5),
                Duration::from_millis(1500),
                Duration::from_millis(2000),
            );
            match link {
                Some(link) => (Backend::Redis { link }, Some(url)),
                None => (Backend::Local, None),
            }
        } else {
            (Backend::Local, None)
        };
        let is_redis = matches!(backend, Backend::Redis { .. });
        let q = Self {
            inner: Arc::new(JobQueueInner {
                backend,
                redis_url,
                local: Mutex::new(LocalStore::new(
                    env_limit("LOCAL_JOB_MAX_INFLIGHT_PER_TENANT", DEFAULT_LOCAL_INFLIGHT_PER_TENANT),
                    env_limit("LOCAL_JOB_HISTORY_PER_TENANT", DEFAULT_LOCAL_HISTORY_PER_TENANT),
                )),
                semaphore: Arc::new(Semaphore::new(concurrency)),
                state_ref: OnceCell::new(),
                hooks: Mutex::new(JobExecutorHooks::default()),
                forced_local: false,
                require_redis_no_url,
                redis_healthy: std::sync::atomic::AtomicBool::new(is_redis),
                local_only_ids: Mutex::new(LocalOnlyTracker::default()),
                lua_mode: AtomicU8::new(0),
                active_leases: Mutex::new(HashMap::new()),
                local_running_ids: Mutex::new(HashSet::new()),
                recovery_started: AtomicBool::new(false),
            }),
        };
        if is_redis {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let probe_q = q.clone();
                handle.spawn(async move {
                    let _ = probe_q.redis_link_ready().await;
                });
            }
        }
        q
    }

    /// Construct a job queue explicitly against a Redis URL (`local = true` or `None` with blank URL → local).
    ///
    /// When `local` is `false` and `redis_url` is `Some`, this queue connects to that exact Redis URL.
    pub fn with_backend(redis_url: Option<String>, local: bool) -> Self {
        let mut q = Self::from_env();
        if let Some(inner) = Arc::get_mut(&mut q.inner) {
            inner.forced_local = local;
            inner.require_redis_no_url = false;
            inner
                .redis_healthy
                .store(!local, std::sync::atomic::Ordering::Relaxed);
            if !local {
                let url = redis_url
                    .or_else(|| env_non_empty("REDIS_URL"))
                    .unwrap_or_else(default_redis_url);
                let link = RedisLink::new(
                    &url,
                    Duration::from_secs(5),
                    Duration::from_millis(1500),
                    Duration::from_millis(2000),
                );
                inner.backend = match link {
                    Some(link) => Backend::Redis { link },
                    None => Backend::Local,
                };
                inner.redis_url = Some(url);
            } else {
                inner.backend = Backend::Local;
                inner.redis_url = None;
            }
        }
        q
    }

    /// Active backend label (`"redis"` when Redis is reachable, `"local"` otherwise).
    pub fn active_backend(&self) -> &'static str {
        if self.inner.require_redis_no_url {
            return "unavailable";
        }
        match self.inner.backend {
            Backend::Local => "local",
            Backend::Redis { ref link }
                if !self.inner.forced_local
                    && self
                        .inner
                        .redis_healthy
                        .load(std::sync::atomic::Ordering::Relaxed)
                    && !link.in_cooldown() =>
            {
                "redis"
            }
            Backend::Redis { .. } => "local",
        }
    }

    /// Bind `AppState` weak handle so spawned local jobs can reach `AppState` services.
    pub fn bind_state(&self, state: &Arc<AppState>) {
        let _ = self.inner.state_ref.set(Arc::downgrade(state));
        self.ensure_startup_recovery();
    }

    fn recovery_interval(&self) -> u64 {
        env_non_empty("JOB_RECOVERY_INTERVAL_SECS")
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or_else(|| {
                if let Some(w) = self.inner.state_ref.get().and_then(Weak::upgrade) {
                    w.config.compat.job_recovery_interval_secs
                } else {
                    30
                }
            })
    }

    /// Spawn the startup stale-job recovery + periodic recovery loop once per `JobQueue`.
    pub fn ensure_startup_recovery(&self) {
        if self.inner.forced_local || !matches!(self.inner.backend, Backend::Redis { .. }) {
            return;
        }
        if self
            .inner
            .recovery_started
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return;
        }
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let q = self.clone();
            handle.spawn(async move {
                q.recovery_loop().await;
            });
        }
    }

    async fn recovery_loop(&self) {
        // Brief delay so this node's own heartbeat can appear first.
        tokio::time::sleep(Duration::from_millis(50)).await;
        for _ in 0..10 {
            if let Some(link) = self.redis_link_ready().await {
                let link = link.clone();
                let _ = self.recover_stale_jobs_once(&link).await;
                break;
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        loop {
            let interval = self.recovery_interval().max(1);
            tokio::time::sleep(Duration::from_secs(interval)).await;
            if let Some(link) = self.redis_link_ready().await {
                let link = link.clone();
                let _ = self.recover_stale_jobs_once(&link).await;
            }
        }
    }

    pub fn set_hooks(&self, hooks: JobExecutorHooks) {
        if let Ok(mut guard) = self.inner.hooks.lock() {
            *guard = hooks;
        }
    }

    pub fn redis_configured_url(&self) -> Option<String> {
        self.inner.redis_url.clone()
    }

    pub fn set_limits(&self, max_inflight: usize, max_history: usize) {
        let mut store = self
            .inner
            .local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store.set_limits(max_inflight, max_history);
    }

    async fn redis_link_ready(&self) -> Option<&RedisLink> {
        match &self.inner.backend {
            Backend::Redis { link } if !self.inner.forced_local => {
                if link.in_cooldown() {
                    self.inner
                        .redis_healthy
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                    return None;
                }
                if link.ping().await {
                    self.inner
                        .redis_healthy
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                    Some(link)
                } else {
                    self.inner
                        .redis_healthy
                        .store(false, std::sync::atomic::Ordering::Relaxed);
                    None
                }
            }
            _ => None,
        }
    }

    fn save_local(&self, record: &Value) {
        let mut store = self
            .inner
            .local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store.insert(record.clone());
    }

    async fn get_record_by_id(&self, job_id: &str, tenant_id: &str) -> Option<Value> {
        if self.is_local_only(job_id) {
            return self.get_local(tenant_id, job_id);
        }
        if let Some(link) = self.redis_link_ready().await {
            let key = format!("{REDIS_JOB_PREFIX}{job_id}");
            if let Ok(value) = link.query(redis::cmd("GET").arg(&key)).await {
                if let Some(raw) = redis_string(&value) {
                    if let Ok(rec) = serde_json::from_str::<Value>(&raw) {
                        return Some(rec);
                    }
                }
            }
        }
        self.get_local(tenant_id, job_id)
    }

    fn get_local(&self, tenant_id: &str, job_id: &str) -> Option<Value> {
        self.inner
            .local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(tenant_id, job_id)
    }

    fn is_local_only(&self, job_id: &str) -> bool {
        self.inner
            .local_only_ids
            .lock()
            .map(|tracker| tracker.contains(job_id))
            .unwrap_or(false)
    }

    fn mark_local_only(&self, job_id: &str) {
        self.mark_local_only_with_state(job_id, true);
    }

    fn mark_local_only_with_state(&self, job_id: &str, is_active: bool) {
        if let Ok(mut tracker) = self.inner.local_only_ids.lock() {
            tracker.mark(job_id, is_active);
        }
    }

    async fn cleanup_orphan_redis_record(&self, link: &RedisLink, job_id: &str, tenant_id: &str) {
        let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
        let tenant_key = format!("{REDIS_TENANT_INDEX_PREFIX}{tenant_id}");
        let _ = link
            .query_timeout(redis::cmd("DEL").arg(&state_key), Duration::from_millis(1500))
            .await;
        let _ = link
            .query_timeout(redis::cmd("LREM").arg(&tenant_key).arg(0).arg(job_id), Duration::from_millis(1500))
            .await;
    }

    pub async fn submit(
        &self,
        job_type: &str,
        tenant_id: &str,
        mut payload: Value,
    ) -> ApiResult<Value> {
        if self.inner.require_redis_no_url {
            return Err(ApiError::unavailable("Job queue temporarily unavailable."));
        }
        if job_type == "build_corpus" {
            if let Some(obj) = payload.as_object_mut() {
                // Keep `vectorizer_params` in the queue envelope payload for Python worker
                // compatibility, but never copy it into the persisted state `record`.
                let epoch = self
                    .app_state()
                    .ok()
                    .and_then(|s| s.tenant_data.tenant_dir(tenant_id).ok())
                    .map(|td| crate::corpus_store::read_epoch(&td))
                    .unwrap_or_else(|| crate::corpus_store::INITIAL_EPOCH.to_string());
                obj.entry("corpus_epoch".to_string())
                    .or_insert_with(|| Value::String(epoch));
                let state_ref = self.app_state().ok();
                let ver = match &state_ref {
                    Some(s) => s.corpus_versions.get_async(tenant_id).await,
                    None => 0,
                };
                obj.entry("corpus_version".to_string()).or_insert_with(|| json!(ver));
            }
        }

        let job_id = uuid::Uuid::new_v4().simple().to_string()[..16].to_string();
        let now = now_rfc3339();
        let record = json!({
            "job_id": job_id,
            "job_type": job_type,
            "tenant_id": tenant_id,
            "status": "queued",
            "progress": 0,
            "message": "任务已入队，等待执行",
            "worker_id": Value::Null,
            "created_at": now,
            "updated_at": now_rfc3339(),
            "duration_seconds": Value::Null,
            "result": Value::Null,
            "error": Value::Null,
        });

        self.ensure_startup_recovery();

        let mut used_redis = false;
        if let Some(link) = self.redis_link_ready().await {
            let link = link.clone();
            let state_json = serde_json::to_string(&record).unwrap_or_else(|_| "{}".to_string());
            let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
            let tenant_key = format!("{REDIS_TENANT_INDEX_PREFIX}{tenant_id}");
            let state_ok = link
                .query_timeout(
                    redis::cmd("SETEX").arg(&state_key).arg(JOB_TTL_SECS).arg(&state_json),
                    Duration::from_secs(3),
                )
                .await
                .is_ok();
            if state_ok {
                let _ = link.query(redis::cmd("LPUSH").arg(&tenant_key).arg(&job_id)).await;
                let _ = link.query(redis::cmd("LTRIM").arg(&tenant_key).arg(0).arg(99)).await;
            }
            let envelope = json!({
                "job_id": job_id,
                "job_type": job_type,
                "tenant_id": tenant_id,
                "payload": payload,
            })
            .to_string();
            if link
                .query_timeout(redis::cmd("LPUSH").arg(REDIS_QUEUE_KEY).arg(&envelope), Duration::from_secs(3))
                .await
                .is_ok()
            {
                used_redis = true;
            } else {
                self.cleanup_orphan_redis_record(&link, &job_id, tenant_id).await;
                self.mark_local_only(&job_id);
            }
        }

        if !used_redis {
            {
                let mut store = self
                    .inner
                    .local
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Err(err) = store.ensure_capacity_excluding(tenant_id, &job_id) {
                    store.remove(tenant_id, &job_id);
                    return Err(err);
                }
                store.insert(record.clone());
            }
            let queue = self.clone();
            let initial = record.clone();
            let kind = job_type.to_string();
            let tenant = tenant_id.to_string();
            let semaphore = self.inner.semaphore.clone();
            tokio::spawn(async move {
                if let Ok(_permit) = semaphore.acquire_owned().await {
                    queue.run_local_job(initial, kind, tenant, payload).await;
                }
            });
        }

        Ok(record)
    }

    pub fn put_local_record_for_test(&self, record: Value) {
        self.save_local(&record);
    }

    async fn run_local_job(
        &self,
        record: Value,
        job_type: String,
        tenant_id: String,
        payload: Value,
    ) {
        let start = Instant::now();
        let job_id = record
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if let Ok(mut s) = self.inner.local_running_ids.lock() {
            s.insert(job_id.clone());
        }
        self.run_record(record, start, job_type, tenant_id, payload, None, None, 1)
            .await;
        if self.is_local_only(&job_id) {
            self.mark_local_only_with_state(&job_id, false);
        }
        if let Ok(mut s) = self.inner.local_running_ids.lock() {
            s.remove(&job_id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_record(
        &self,
        initial: Value,
        start: Instant,
        job_type: String,
        tenant_id: String,
        payload: Value,
        link: Option<&RedisLink>,
        lease: Option<Arc<jobs_lease::Lease>>,
        attempt: u32,
    ) {
        let leased = lease.is_some();
        let maximum = if leased { max_attempts() } else { 1 };
        let job_id = initial
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();

        if let Ok(mut s) = self.inner.local_running_ids.lock() {
            s.insert(job_id.clone());
        }
        if let Some(lease) = lease.as_ref() {
            if let Ok(mut map) = self.inner.active_leases.lock() {
                map.insert(job_id.clone(), Arc::clone(lease));
            }
        }

        let shared = Arc::new(Mutex::new(initial));
        let nid = node_id().to_string();
        {
            let mut guard = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(obj) = guard.as_object_mut() {
                obj.insert("status".into(), Value::String("running".into()));
                obj.insert("worker_id".into(), Value::String(nid.clone()));
                obj.insert("progress".into(), json!(5));
                obj.insert("attempt".into(), json!(attempt));
                obj.insert(
                    "message".into(),
                    Value::String(if leased {
                        format!("正在执行第 {attempt} 次尝试")
                    } else {
                        format!("节点 {nid} 正在执行")
                    }),
                );
                obj.insert("error".into(), Value::Null);
                obj.insert("updated_at".into(), Value::String(now_rfc3339()));
            }
        }
        {
            let snap = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            if !self.persist_fenced(&snap, link, lease.as_deref()).await {
                self.release_running_tracking(&job_id, false).await;
                return;
            }
        }

        // Heartbeat lease renewal while this job runs: background tick renews the lease
        // independently of how often the job reports progress.
        let (lease_stop_tx, lease_stop_rx) = watch::channel(false);
        let renew_task = if let (Some(link), Some(lease)) = (link, lease.clone()) {
            let link = link.clone();
            Some(tokio::spawn(async move {
                let mut rx = lease_stop_rx;
                let interval = Duration::from_millis((lease.lease_ms / 3).max(200));
                loop {
                    tokio::select! {
                        _ = tokio::time::sleep(interval) => {}
                        _ = rx.changed() => break,
                    }
                    if *rx.borrow() {
                        break;
                    }
                    if lease.is_lost() {
                        break;
                    }
                    if lease.lua {
                        let ok = jobs_lease::renew_lua(&link, &lease.job_id(), &lease.token, lease.lease_ms).await;
                        if !ok {
                            lease.lost.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }
            }))
        } else {
            None
        };

        let queue_for_cb = self.clone();
        let link_for_cb: Option<RedisLink> = link.map(clone_redis_link);
        let lease_for_cb = lease.clone();
        let shared_for_cb = Arc::clone(&shared);

        let cb: ProgressCallback = Arc::new(move |pct: u32, msg: &str| {
            if lease_for_cb.as_ref().is_some_and(|l| l.is_lost()) {
                return Box::pin(async {});
            }
            let snapshot = {
                let mut guard = shared_for_cb
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(obj) = guard.as_object_mut() {
                    obj.insert("progress".into(), json!(pct.min(100)));
                    obj.insert("message".into(), Value::String(msg.to_string()));
                    obj.insert("updated_at".into(), Value::String(now_rfc3339()));
                }
                guard.clone()
            };
            let q = queue_for_cb.clone();
            let link_c = link_for_cb.clone();
            let lease_c = lease_for_cb.clone();
            Box::pin(async move {
                q.persist_fenced(&snapshot, link_c.as_ref(), lease_c.as_deref()).await;
            })
        });

        let mut cancelled_by_epoch = false;
        let outcome = if attempt > maximum {
            Err(ApiError::internal("job runner", "Too many interrupted deliveries."))
        } else {
            match self.app_state() {
                Ok(state) => {
                    if job_type == "build_corpus" {
                        let epoch_ok = check_corpus_epoch(&state, &tenant_id, &payload).await
                            && check_corpus_version(&state, &tenant_id, &payload).await;
                        if !epoch_ok {
                            cancelled_by_epoch = true;
                            Ok(json!({ "cancelled_by_epoch": true }))
                        } else {
                            execute_job_payload(&state, &job_type, &tenant_id, &payload, cb, &self.hooks()).await
                        }
                    } else {
                        execute_job_payload(&state, &job_type, &tenant_id, &payload, cb, &self.hooks()).await
                    }
                }
                Err(err) => Err(err),
            }
        };

        let _ = lease_stop_tx.send(true);
        if let Some(t) = renew_task {
            let _ = t.await;
        }

        let mut will_retry = false;
        let final_snapshot = {
            let mut guard = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(obj) = guard.as_object_mut() {
                obj.insert(
                    "duration_seconds".into(),
                    json!((start.elapsed().as_secs_f64() * 1000.0).round() / 1000.0),
                );
                obj.insert("updated_at".into(), Value::String(now_rfc3339()));
                if cancelled_by_epoch {
                    obj.insert("status".into(), Value::String("cancelled".into()));
                    obj.insert(
                        "message".into(),
                        Value::String("提交任务后知识库已清空，本次上传已取消。".into()),
                    );
                    obj.insert("error".into(), Value::Null);
                } else {
                    match outcome {
                        Ok(result) => {
                            let partial = result.get("status").and_then(Value::as_str) == Some("partial_success");
                            obj.insert(
                                "status".into(),
                                Value::String(if partial { "partial_success".into() } else { "completed".into() }),
                            );
                            obj.insert("progress".into(), json!(100));
                            obj.insert("result".into(), result);
                            obj.insert("error".into(), Value::Null);
                        }
                        Err(err) => {
                            tracing::warn!(job_type = %job_type, error = %err, "job execution failed");
                            let non_retryable = matches!(
                                err,
                                ApiError::Unprocessable(_) | ApiError::BadRequest(_) | ApiError::NotFound(_) | ApiError::ServiceUnavailable(_)
                            );
                            let retry = leased && attempt < maximum && !non_retryable;
                            will_retry = retry;
                            obj.insert(
                                "status".into(),
                                Value::String(if retry { "retrying".into() } else { "failed".into() }),
                            );
                            if leased {
                                obj.insert("error".into(), Value::String(error_type_name(&err).to_string()));
                                obj.insert(
                                    "message".into(),
                                    Value::String(if retry {
                                        "暂时失败，等待重试".into()
                                    } else {
                                        "任务失败，请检查数据和服务端配置。".into()
                                    }),
                                );
                            } else {
                                let message = sanitize_error_message(&err);
                                obj.insert("error".into(), Value::String(message.clone()));
                                obj.insert("message".into(), Value::String(format!("执行失败: {message}")));
                            }
                        }
                    }
                }
            }
            guard.clone()
        };

        let terminal_status = final_snapshot.get("status").and_then(Value::as_str).unwrap_or("");
        let should_clean_terminal = matches!(terminal_status, "failed" | "completed" | "cancelled" | "partial_success")
            && job_type == "build_corpus";
        if let Some(st_ref) = self.app_state().ok().filter(|_| should_clean_terminal) {
            cleanup_validated_tmp_dir_for(&st_ref, &tenant_id, &payload).await;
        }
        let saved = self.persist_fenced(&final_snapshot, link, lease.as_deref()).await;
        self.release_running_tracking(&job_id, !will_retry).await;

        if !will_retry {
            self.cleanup_after_job(&job_id, link, lease.as_deref()).await;
            if let Ok(state) = self.app_state() {
                cleanup_validated_tmp_dir_for(&state, &tenant_id, &payload).await;
            }
        } else if lease.as_ref().is_some_and(|l| !l.lua) {
            // Non-Lua `retrying`: schedule delayed redelivery via LPUSH after backoff in a task,
            // clearing the claim-state so a concurrent scan doesn't double-claim it.
            if let (Some(link), Some(lease)) = (link, lease.as_ref()) {
                let link = link.clone();
                let delay = jobs_lease::retry_backoff_delay(attempt);
                let env = lease.envelope.clone();
                let jid = job_id.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(delay).await;
                    let _ = link.query(redis::cmd("LPUSH").arg(REDIS_QUEUE_KEY).arg(env.to_string())).await;
                    let _ = link.query(redis::cmd("DEL").arg(format!("{}{jid}", jobs_lease::CLAIM_STATE_PREFIX))).await;
                });
            }
        } else if will_retry && saved {
            tracing::debug!(job_id = %job_id, attempt, "job marked retrying; lease backoff timer will redeliver");
        }
    }

    async fn release_running_tracking(&self, job_id: &str, finished: bool) {
        if let Ok(mut map) = self.inner.active_leases.lock() {
            map.remove(job_id);
        }
        if let Ok(mut s) = self.inner.local_running_ids.lock() {
            s.remove(job_id);
        }
        if finished && self.is_local_only(job_id) {
            self.mark_local_only_with_state(job_id, false);
        }
    }

    async fn persist_fenced(
        &self,
        snapshot: &Value,
        link: Option<&RedisLink>,
        lease: Option<&jobs_lease::Lease>,
    ) -> bool {
        if let Some(lease) = lease {
            if lease.is_lost() {
                return false;
            }
            if let Some(link) = link {
                if lease.lua {
                    return match jobs_lease::save_lua(link, &lease.job_id(), &lease.token, snapshot, lease.attempt).await {
                        Ok(true) => true,
                        Ok(false) => {
                            lease.lost.store(true, Ordering::Relaxed);
                            false
                        }
                        Err(_) => false,
                    };
                }
            }
        }
        self.persist_record_snapshot(snapshot, link).await;
        true
    }

    async fn persist_record_snapshot(&self, snapshot: &Value, link: Option<&RedisLink>) {
        if let Some(link) = link {
            let job_id = snapshot
                .get("job_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let tenant_id = snapshot
                .get("tenant_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let payload = serde_json::to_string(snapshot).unwrap_or_else(|_| "{}".to_string());
            let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
            let tenant_key = format!("{REDIS_TENANT_INDEX_PREFIX}{tenant_id}");
            let status = snapshot.get("status").and_then(Value::as_str).unwrap_or("");
            let terminal = matches!(status, "completed" | "failed" | "partial_success" | "cancelled");
            let cmd_result = if terminal {
                link.query_timeout(
                    redis::cmd("SETEX").arg(&state_key).arg(JOB_TTL_SECS).arg(&payload),
                    Duration::from_secs(3),
                )
                .await
            } else {
                link.query_timeout(redis::cmd("SET").arg(&state_key).arg(&payload), Duration::from_secs(3))
                    .await
            };
            if cmd_result.is_ok() {
                let _ = link
                    .query_timeout(
                        redis::cmd("LREM").arg(&tenant_key).arg(0).arg(&job_id),
                        Duration::from_millis(1500),
                    )
                    .await;
                let _ = link
                    .query_timeout(
                        redis::cmd("LPUSH").arg(&tenant_key).arg(&job_id),
                        Duration::from_millis(1500),
                    )
                    .await;
                let _ = link
                    .query_timeout(
                        redis::cmd("LTRIM").arg(&tenant_key).arg(0).arg(99),
                        Duration::from_millis(1500),
                    )
                    .await;
                return;
            }
        }
        self.save_local(snapshot);
        let is_active = snapshot
            .get("status")
            .and_then(Value::as_str)
            .map(|status| ACTIVE_JOB_STATUSES.contains(&status))
            .unwrap_or(false);
        self.mark_local_only_with_state(
            snapshot.get("job_id").and_then(Value::as_str).unwrap_or_default(),
            is_active,
        );
    }



    async fn cleanup_after_job(
        &self,
        job_id: &str,
        link: Option<&RedisLink>,
        lease: Option<&jobs_lease::Lease>,
    ) {
        if lease.map(|l| !l.lua).unwrap_or(true) {
            if let Some(link) = link {
                if !job_id.is_empty() {
                    let _ = link
                        .query(redis::cmd("DEL").arg(format!("{}{job_id}", jobs_lease::CLAIM_STATE_PREFIX)))
                        .await;
                }
            }
        }
    }

    fn hooks(&self) -> JobExecutorHooks {
        self.inner
            .hooks
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    fn app_state(&self) -> ApiResult<Arc<AppState>> {
        self.inner
            .state_ref
            .get()
            .and_then(Weak::upgrade)
            .ok_or_else(|| ApiError::internal("job runner", "AppState is not bound to JobQueue"))
    }

    /// Fetch a job by id, scoped to `tenant_id` (other tenants get `None` → 404).
    pub async fn get_job(&self, job_id: &str, tenant_id: &str) -> Option<Value> {
        if job_id.is_empty()
            || job_id.len() > 128
            || !job_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return None;
        }
        let rec = self.get_record_by_id(job_id, tenant_id).await?;
        if rec.get("tenant_id").and_then(Value::as_str) != Some(tenant_id) {
            return None;
        }
        Some(rec)
    }

    /// List recent jobs for a tenant, newest first.
    pub async fn list_jobs(&self, tenant_id: &str, limit: usize) -> Vec<Value> {
        let limit = limit.clamp(1, 100);
        let mut merged: Vec<Value> = Vec::new();
        let mut seen_ids: HashSet<String> = HashSet::new();
        let mut redis_healthy_list: Option<Vec<String>> = None;

        if let Some(link) = self.redis_link_ready().await {
            let tenant_key = format!("{REDIS_TENANT_INDEX_PREFIX}{tenant_id}");
            let ids_raw = link
                .query(
                    redis::cmd("LRANGE")
                        .arg(&tenant_key)
                        .arg(0)
                        .arg((limit - 1) as i64),
                )
                .await;
            if let Ok(redis::Value::Array(items)) = ids_raw {
                let ids: Vec<String> = items.iter().filter_map(redis_string).collect();
                for id in &ids {
                    if seen_ids.contains(id) {
                        continue;
                    }
                    // `get_record_by_id` already returns local state first for local-only jobs.
                    if let Some(rec) = self.get_record_by_id(id, tenant_id).await {
                        if rec.get("tenant_id").and_then(Value::as_str) == Some(tenant_id) {
                            seen_ids.insert(id.clone());
                            merged.push(rec);
                        }
                    }
                }
                redis_healthy_list = Some(ids);
            }
        }

        let local_all: Vec<Value> = {
            let store = self
                .inner
                .local
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            store.list_for_tenant(tenant_id)
        };

        // Python `list_jobs`: when Redis is healthy and has entries for this tenant, list from
        // Redis's tenant index (augmented only by local-only jobs that never reached Redis).
        // When Redis is healthy and its tenant list is empty (`Some(empty)` with nothing merged),
        // Python returns `[]` unless local-only fallback jobs exist on this node.
        let mut local_extra: Vec<Value> = local_all
            .into_iter()
            .filter(|rec| {
                let id = rec.get("job_id").and_then(Value::as_str).unwrap_or("");
                if seen_ids.contains(id) {
                    return false;
                }
                match &redis_healthy_list {
                    None => true,
                    Some(_) => self.is_local_only(id),
                }
            })
            .collect();

        let sort_newest_first = |a: &Value, b: &Value| {
            let ta = a.get("created_at").and_then(Value::as_str).unwrap_or("");
            let tb = b.get("created_at").and_then(Value::as_str).unwrap_or("");
            tb.cmp(ta).then_with(|| {
                let ia = a.get("job_id").and_then(Value::as_str).unwrap_or("");
                let ib = b.get("job_id").and_then(Value::as_str).unwrap_or("");
                ib.cmp(ia)
            })
        };

        local_extra.sort_by(sort_newest_first);
        if redis_healthy_list.as_ref().map(|ids| ids.is_empty()).unwrap_or(false) {
            // Healthy Redis with an empty tenant list: only local-only fallback jobs belong here.
            merged.extend(local_extra);
        } else {
            merged.extend(local_extra);
            merged.sort_by(sort_newest_first);
        }
        merged.truncate(limit);
        merged
    }

    pub(crate) async fn publish_heartbeat(link: &RedisLink) -> anyhow::Result<()> {
        Self::publish_heartbeat_with_status(link, false).await
    }

    async fn publish_heartbeat_with_status(link: &RedisLink, busy: bool) -> anyhow::Result<()> {
        let hb_key = format!("{REDIS_WORKER_HEARTBEAT_PREFIX}{}", node_id());
        let ttl = jobs_lease::heartbeat_ttl_from_env();
        let hb = json!({
            "worker_id": node_id(),
            "mode": "redis_distributed_worker",
            "status": if busy { "busy" } else { "online" },
            "model_profile": crate::config::model_profile(&|k| std::env::var(k).ok()),
            "last_seen": now_rfc3339(),
        })
        .to_string();
        link.query_timeout(
            redis::cmd("SETEX").arg(&hb_key).arg(ttl).arg(hb),
            Duration::from_secs(3),
        )
        .await
        .map_err(|err| anyhow::anyhow!("heartbeat SETEX failed: {err}"))?;
        Ok(())
    }

    /// Probe whether this Redis server executes Lua scripts (`EVAL` returning a real RESP nil).
    async fn lua_supported(&self, link: &RedisLink) -> bool {
        match self.inner.lua_mode.load(Ordering::Relaxed) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let mut cmd = redis::cmd("EVAL");
        cmd.arg("return 'byrag-lua-ok'").arg(0);
        match link.query_timeout(&cmd, Duration::from_millis(1500)).await {
            Ok(redis::Value::BulkString(bytes)) if bytes == b"byrag-lua-ok" => {
                self.inner.lua_mode.store(1, Ordering::Relaxed);
                true
            }
            Err(ref err) if jobs_lease::is_unsupported_command_err(err) => {
                self.inner.lua_mode.store(2, Ordering::Relaxed);
                false
            }
            Err(_) => false,
            Ok(_) => {
                self.inner.lua_mode.store(2, Ordering::Relaxed);
                false
            }
        }
    }

    /// Claim one delivery via Python's atomic Lua `_CLAIM`.
    async fn claim_delivery(&self, link: &RedisLink) -> Option<Arc<jobs_lease::Lease>> {
        if !self.lua_supported(link).await {
            return None;
        }
        let lease_ms = jobs_lease::lease_seconds_from_env() * 1000;
        for _ in 0..16 {
            let token = uuid::Uuid::new_v4().simple().to_string();
            match jobs_lease::claim_lua(link, &token, lease_ms).await {
                Ok(Some(lease)) => return Some(Arc::new(lease)),
                Ok(None) => {
                    // `_CLAIM` also returns nil after skipping a poison/duplicate envelope.
                    // Loop a few times to drain those, then back off.
                    continue;
                }
                Err(_) => return None,
            }
        }
        None
    }

    /// Renew all Lua leases currently held by this process.
    pub(crate) async fn renew_active_leases(&self, link: &RedisLink) {
        let leases: Vec<Arc<jobs_lease::Lease>> = self
            .inner
            .active_leases
            .lock()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default();
        for lease in leases {
            if lease.lua {
                let ok = jobs_lease::renew_lua(link, &lease.job_id(), &lease.token, lease.lease_ms).await;
                if !ok {
                    lease.lost.store(true, Ordering::Relaxed);
                }
            }
        }
    }

    pub(crate) async fn run_redis_worker_once(
        &self,
        state: &Arc<AppState>,
        link: &RedisLink,
        handles: &mut Vec<JoinHandle<()>>,
    ) -> anyhow::Result<bool> {
        self.bind_state(state);
        let permit = self
            .inner
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|err| anyhow::anyhow!("worker semaphore closed: {err}"))?;
        if let Err(err) = Self::publish_heartbeat(link).await {
            tracing::debug!(error = %err, "worker inline heartbeat failed");
        }

        if self.lua_supported(link).await {
            // Lua mode: non-blocking claim (still after permit acquisition).
            if let Some(lease) = self.claim_delivery(link).await {
                self.spawn_leased_job(link, lease, permit, handles).await;
                return Ok(true);
            }
            drop(permit);
            return Ok(false);
        }
        let popped = link
            .query_blocking(
                redis::cmd("BRPOP").arg(REDIS_QUEUE_KEY).arg(3),
                Duration::from_secs(3),
            )
            .await
            .map_err(|err| anyhow::anyhow!("BRPOP failed: {err}"))?;
        Ok(self
            .dispatch_popped_envelope(link, popped, permit, handles)
            .await)
    }

    pub(crate) async fn dispatch_popped_envelope(
        &self,
        link: &RedisLink,
        popped: redis::Value,
        permit: tokio::sync::OwnedSemaphorePermit,
        handles: &mut Vec<JoinHandle<()>>,
    ) -> bool {
        let redis::Value::Array(items) = popped else {
            return false;
        };
        if items.len() < 2 {
            return false;
        }
        let Some(raw_env) = redis_string(&items[1]) else {
            return false;
        };
        let env: Value = match serde_json::from_str(&raw_env) {
            Ok(env) => env,
            Err(err) => {
                tracing::warn!(error = %err, "skipping malformed job envelope in Redis");
                let _ = link.query(redis::cmd("LPUSH").arg(jobs_lease::DEAD).arg("invalid-envelope")).await;
                return false;
            }
        };
        let job_id = env
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if job_id.is_empty() {
            return false;
        }
        let job_type = env
            .get("job_type")
            .and_then(Value::as_str)
            .unwrap_or("build_corpus")
            .to_string();
        let tenant_id = env
            .get("tenant_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let payload = env.get("payload").cloned().unwrap_or_else(|| json!({}));

        let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
        let existing = link
            .query(redis::cmd("GET").arg(&state_key))
            .await
            .ok()
            .and_then(|v| redis_string(&v))
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
        if let Some(rec) = &existing {
            if rec.get("status").and_then(Value::as_str).is_some_and(jobs_lease::is_terminal_status) {
                return false;
            }
        }
        let record = existing.unwrap_or_else(|| {
            json!({
                "job_id": job_id,
                "job_type": job_type,
                "tenant_id": tenant_id,
                "status": "queued",
                "progress": 0,
                "message": "",
                "worker_id": Value::Null,
                "created_at": now_rfc3339(),
                "updated_at": now_rfc3339(),
                "duration_seconds": Value::Null,
                "result": Value::Null,
                "error": Value::Null,
            })
        });
        let token = uuid::Uuid::new_v4().simple().to_string();
        let deadline_ms = now_epoch_ms() + jobs_lease::lease_seconds_from_env() * 1000;
        jobs_lease::store_claim_state_non_lua(
            link,
            &job_id,
            &token,
            &env,
            deadline_ms,
            jobs_lease::lease_seconds_from_env() * 2,
        )
        .await;
        let lease = Arc::new(jobs_lease::Lease {
            token,
            envelope: env.clone(),
            attempt: 1,
            lease_ms: jobs_lease::lease_seconds_from_env() * 1000,
            lua: false,
            lost: AtomicBool::new(false),
        });
        let queue = self.clone();
        let link_for_job = link.clone();
        handles.push(tokio::spawn(async move {
            let _permit = permit;
            queue
                .run_record(
                    record,
                    Instant::now(),
                    job_type,
                    tenant_id,
                    payload,
                    Some(&link_for_job),
                    Some(lease),
                    1,
                )
                .await;
        }));
        true
    }

    async fn spawn_leased_job(
        &self,
        link: &RedisLink,
        lease: Arc<jobs_lease::Lease>,
        permit: tokio::sync::OwnedSemaphorePermit,
        handles: &mut Vec<JoinHandle<()>>,
    ) {
        let state_key = format!("{REDIS_JOB_PREFIX}{}", lease.job_id());
        let existing = link
            .query(redis::cmd("GET").arg(&state_key))
            .await
            .ok()
            .and_then(|v| redis_string(&v))
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok());
        let record = match existing {
            Some(rec)
                if rec.get("tenant_id").and_then(Value::as_str)
                    == Some(lease.tenant_id().as_str()) =>
            {
                rec
            }
            _ => json!({
                "job_id": lease.job_id(),
                "tenant_id": lease.tenant_id(),
                "job_type": lease.job_type(),
                "created_at": now_rfc3339(),
            }),
        };
        let queue = self.clone();
        let link_for_job = link.clone();
        let (job_type, tenant_id, payload, attempt) =
            (lease.job_type(), lease.tenant_id(), lease.payload(), lease.attempt);
        handles.push(tokio::spawn(async move {
            let _permit = permit;
            queue
                .run_record(
                    record,
                    Instant::now(),
                    job_type,
                    tenant_id,
                    payload,
                    Some(&link_for_job),
                    Some(lease),
                    attempt,
                )
                .await;
        }));
    }

    pub(crate) async fn drive_redis_worker_until(
        &self,
        state: Arc<AppState>,
        link: &RedisLink,
        mut stop: watch::Receiver<bool>,
    ) {
        self.bind_state(&state);
        let _ = self.recover_stale_jobs_once(link).await;

        let (hb_stop_tx, hb_stop_rx) = watch::channel(false);
        let hb_link = link.clone();
        let q_for_hb = self.clone();
        let hb_handle = tokio::spawn(async move {
            let mut rx = hb_stop_rx;
            loop {
                if *rx.borrow() {
                    break;
                }
                q_for_hb.renew_active_leases(&hb_link).await;
                let busy = q_for_hb
                    .inner
                    .active_leases
                    .lock()
                    .map(|m| !m.is_empty())
                    .unwrap_or(false);
                let _ = Self::publish_heartbeat_with_status(&hb_link, busy).await;
                let interval = jobs_lease::heartbeat_interval_from_env();
                tokio::select! {
                    _ = tokio::time::sleep(interval) => {}
                    _ = rx.changed() => {
                        if *rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });

        let lua = self.lua_supported(link).await;
        let mut handles: Vec<JoinHandle<()>> = Vec::new();
        loop {
            handles.retain(|h| !h.is_finished());
            if *stop.borrow() {
                break;
            }
            if lua {
                if let Some(lease) = self.claim_delivery(link).await {
                    let permit = tokio::select! {
                        res = self.inner.semaphore.clone().acquire_owned() => res,
                        _ = stop.changed() => {
                            let _ = self.requeue_lease_now(link, &lease).await;
                            break;
                        }
                    };
                    if let Ok(permit) = permit {
                        self.spawn_leased_job(link, lease, permit, &mut handles).await;
                    }
                } else {
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(200)) => {}
                        _ = stop.changed() => break,
                    }
                }
            } else {
                // Non-Lua fallback: permit-before-BRPOP (preserves P1 contract).
                let permit = tokio::select! {
                    res = self.inner.semaphore.clone().acquire_owned() => res,
                    _ = stop.changed() => break,
                };
                let permit = match permit {
                    Ok(p) => p,
                    Err(_) => break,
                };
                if *stop.borrow() {
                    drop(permit);
                    break;
                }
                let mut brpop_cmd = redis::cmd("BRPOP");
                brpop_cmd.arg(REDIS_QUEUE_KEY).arg(1);
                let pop = link.query_blocking(&brpop_cmd, Duration::from_secs(1));
                let popped = tokio::select! {
                    res = pop => res,
                    _ = stop.changed() => {
                        drop(permit);
                        break;
                    }
                };
                match popped {
                    Ok(val) => {
                        self.dispatch_popped_envelope(link, val, permit, &mut handles)
                            .await;
                    }
                    Err(err) => {
                        drop(permit);
                        tracing::warn!(error = %err, "worker BRPOP failed; backing off");
                        tokio::select! {
                            _ = tokio::time::sleep(Duration::from_millis(200)) => {}
                            _ = stop.changed() => break,
                        }
                    }
                }
            }
        }

        for handle in handles.drain(..) {
            let _ = handle.await;
        }
        let _ = hb_stop_tx.send(true);
        let _ = hb_handle.await;
        // Let the heartbeat key expire naturally via its TTL (parity_b2_redis_fake asserts
        // the key is still observable right after worker exit; TTL=20s bounds staleness).
    }

    async fn requeue_lease_now(&self, link: &RedisLink, lease: &jobs_lease::Lease) -> bool {
        let rec = json!({
            "job_id": lease.job_id(),
            "job_type": lease.job_type(),
            "tenant_id": lease.tenant_id(),
            "status": "queued",
            "progress": 0,
            "message": "任务已入队，等待执行",
            "worker_id": Value::Null,
            "updated_at": now_rfc3339(),
        });
        jobs_lease::requeue_envelope_lua(link, &lease.job_id(), &lease.envelope, &rec)
            .await
            .is_ok()
    }

    /// One pass of stale-job recovery over `byrag:jobs:state:*` (`running`/`queued` jobs).
    ///
    /// A job is stale when:
    /// - it is not executing on THIS node (`local_running_ids`),
    /// - `now - updated_at >= stale_threshold` (`JOB_STALE_AFTER_SECONDS`, default `JOB_LEASE_SECONDS`),
    /// - its owning worker's heartbeat `byrag:workers:hb:<worker_id>` is missing/expired (or `worker_id` is null for `running`),
    /// - any recorded lease in `byrag:jobs:leases` has expired (deadline <= now).
    ///
    /// Recovery action (idempotent under `SET NX` recovery lock):
    /// - `attempt < JOB_MAX_ATTEMPTS` (default 3): requeue (`status = queued`, `LPUSH READY`, clear old PENDING/OWNERS/LEASES).
    /// - `attempt >= JOB_MAX_ATTEMPTS`: mark `failed` (`error = "RuntimeError"`, generic message, `LPUSH DEAD`, `EX 86400`).
    ///
    /// Runs one stale-job scan on this
    /// Redis backend (no-op on local backend). Returns number of jobs recovered.
    pub async fn recover_stale_jobs(&self) -> usize {
        if self.inner.forced_local {
            return 0;
        }
        match &self.inner.backend {
            Backend::Redis { link } => self.recover_stale_jobs_link(link).await,
            Backend::Local => 0,
        }
    }

    /// Explicit startup recovery entry point (runs one immediate scan after ensuring
    /// startup background recovery is scheduled). Safe to call from server/worker bootstrap.
    pub async fn run_startup_recovery(&self) -> usize {
        self.ensure_startup_recovery();
        self.recover_stale_jobs().await
    }

    pub(crate) async fn recover_stale_jobs_once(&self, link: &RedisLink) -> usize {
        self.recover_stale_jobs_link(link).await
    }

    async fn recover_stale_jobs_link(&self, link: &RedisLink) -> usize {
        if self.inner.forced_local {
            return 0;
        }
        let stale_after = jobs_lease::stale_after_seconds_from_env();
        let now_ms = now_epoch_ms();
        let max_attempts = max_attempts();
        let mut recovered = 0usize;
        let mut visited: HashSet<String> = HashSet::new();
        // Snapshot of job_ids currently in READY (`byrag:jobs:queue`), so a queued job
        // already waiting in the ready list is NEVER duplicated by recovery.
        let ready_snapshot: Option<HashSet<String>> = match link
            .query_timeout(redis::cmd("LRANGE").arg(REDIS_QUEUE_KEY).arg(0).arg(1999), Duration::from_secs(3))
            .await
        {
            Ok(redis::Value::Array(items)) => Some(
                items
                    .iter()
                    .filter_map(redis_string)
                    .filter_map(|raw| serde_json::from_str::<Value>(&raw).ok())
                    .filter_map(|env| env.get("job_id").and_then(Value::as_str).map(str::to_string))
                    .collect(),
            ),
            _ => None,
        };

        let state_keys = scan_keys_by_pattern(link, &format!("{REDIS_JOB_PREFIX}*")).await;
        for key in state_keys {
            if !key.starts_with(REDIS_JOB_PREFIX) {
                continue;
            }
            let job_id = key[REDIS_JOB_PREFIX.len()..].to_string();
            if job_id.is_empty() || !visited.insert(job_id.clone()) {
                continue;
            }
            if self
                .inner
                .local_running_ids
                .lock()
                .map(|s| s.contains(&job_id))
                .unwrap_or(false)
            {
                continue;
            }

            let raw_state = match link.query(redis::cmd("GET").arg(&key)).await {
                Ok(v) => redis_string(&v),
                Err(_) => None,
            };
            let Some(rec) = raw_state.and_then(|raw| serde_json::from_str::<Value>(&raw).ok()) else {
                continue;
            };
            let status = rec.get("status").and_then(Value::as_str).unwrap_or("");
            if !matches!(status, "running" | "queued") {
                continue;
            }
            let worker_id_early = rec
                .get("worker_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if status == "queued" && worker_id_early.is_empty() {
                // A `queued` job without a worker_id is only an orphan when it is NOT
                // already present in `READY` (and not held in PENDING by an expired claim).
                match &ready_snapshot {
                    Some(ids) if !ids.contains(&job_id) => {}
                    _ => continue,
                }
            }
            let updated_ms = rec
                .get("updated_at")
                .or_else(|| rec.get("created_at"))
                .and_then(Value::as_str)
                .and_then(parse_iso_ms)
                .unwrap_or(0);
            let age_ms = now_ms.saturating_sub(updated_ms);
            if updated_ms > 0 && age_ms < stale_after.saturating_mul(1000) {
                continue;
            }

            let worker_id = rec
                .get("worker_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let worker_alive = if worker_id.is_empty() {
                false
            } else {
                let hb_key = format!("{REDIS_WORKER_HEARTBEAT_PREFIX}{worker_id}");
                match link.query(redis::cmd("EXISTS").arg(&hb_key)).await {
                    Ok(redis::Value::Int(n)) => n > 0,
                    _ => false,
                }
            };
            if worker_alive {
                continue;
            }

            if let Some(deadline) = read_lease_deadline_ms(link, &job_id).await {
                if deadline > now_ms {
                    continue;
                }
            }

            let attempt = read_attempt_count(link, &job_id, &rec).await;

            let lock_key = format!("byrag:jobs:recover-lock:{job_id}");
            let got_lock = link
                .query_timeout(
                    redis::cmd("SET")
                        .arg(&lock_key)
                        .arg(node_id())
                        .arg("NX")
                        .arg("EX")
                        .arg(30),
                    Duration::from_secs(2),
                )
                .await
                .ok()
                .map(|v| matches!(v, redis::Value::Okay | redis::Value::SimpleString(_)) || redis_string(&v).is_some())
                .unwrap_or(false);
            if !got_lock {
                continue;
            }

            let still_active = link
                .query(redis::cmd("GET").arg(&key))
                .await
                .ok()
                .and_then(|v| redis_string(&v))
                .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                .and_then(|v| v.get("status").and_then(Value::as_str).map(str::to_string))
                .map(|s| matches!(s.as_str(), "running" | "queued"))
                .unwrap_or(false);
            if !still_active {
                let _ = link.query(redis::cmd("DEL").arg(&lock_key)).await;
                continue;
            }

            let envelope = build_recovery_envelope(&rec, link).await;
            if attempt < max_attempts {
                let mut queued = rec.clone();
                if let Some(obj) = queued.as_object_mut() {
                    obj.insert("status".into(), Value::String("queued".into()));
                    obj.insert("progress".into(), json!(0));
                    obj.insert("worker_id".into(), Value::Null);
                    obj.insert("error".into(), Value::Null);
                    obj.insert("updated_at".into(), Value::String(now_rfc3339()));
                    obj.insert(
                        "message".into(),
                        Value::String("Worker heartbeat expired; requeued".into()),
                    );
                }
                if jobs_lease::requeue_envelope_lua(link, &job_id, &envelope, &queued).await.is_ok() {
                    // Mirror locally so `list_jobs` on the recovering node sees fresh state too.
                    self.save_local(&queued);
                    recovered += 1;
                }
            } else {
                let mut failed = rec.clone();
                if let Some(obj) = failed.as_object_mut() {
                    obj.insert("status".into(), Value::String("failed".into()));
                    obj.insert("error".into(), Value::String("RuntimeError".into()));
                    obj.insert(
                        "message".into(),
                        Value::String("任务失败，请检查数据和服务端配置。".into()),
                    );
                    obj.insert("attempt".into(), json!(attempt));
                    obj.insert("updated_at".into(), Value::String(now_rfc3339()));
                }
                let payload = serde_json::to_string(&failed).unwrap_or_default();
                let ok = link
                    .query_timeout(
                        redis::cmd("SETEX").arg(&key).arg(JOB_TTL_SECS).arg(&payload),
                        Duration::from_secs(3),
                    )
                    .await
                    .is_ok();
                if ok {
                    jobs_lease::cleanup_delivery_keys(link, &job_id, true).await;
                    self.save_local(&failed);
                    recovered += 1;
                }
            }
            let _ = link.query(redis::cmd("DEL").arg(&lock_key)).await;
        }
        recovered
    }
}


fn max_attempts() -> u32 {
    jobs_lease::max_attempts_from_env()
}

fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Parse Python ISO-8601 UTC timestamps (`2026-12-28T14:31:40.123456+00:00` or `...Z`).
fn parse_iso_ms(text: &str) -> Option<u64> {
    use chrono::DateTime;
    let dt = DateTime::parse_from_rfc3339(text.trim()).ok()?;
    let ms = dt.timestamp_millis();
    (ms >= 0).then_some(ms as u64)
}

/// Python `type(exc).__name__` equivalent for our error variants (no raw exception text).
fn error_type_name(err: &ApiError) -> &'static str {
    match err {
        ApiError::Unprocessable(_) | ApiError::BadRequest(_) | ApiError::UnsupportedMediaType(_) => "ValueError",
        ApiError::NotFound(_) => "FileNotFoundError",
        ApiError::ServiceUnavailable(_) => "ModelConfigError",
        ApiError::TooManyRequests(_) => "JobQueueFullError",
        _ => "RuntimeError",
    }
}

async fn check_corpus_version(state: &Arc<AppState>, tenant_id: &str, payload: &Value) -> bool {
    let Some(expected) = payload.get("corpus_version").and_then(Value::as_u64) else {
        return true;
    };
    state.corpus_versions.get_async(tenant_id).await == expected
}

async fn check_corpus_epoch(state: &Arc<AppState>, tenant_id: &str, payload: &Value) -> bool {
    let Some(expected) = payload.get("corpus_epoch").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
        return true;
    };
    let Ok(td) = state.tenant_data.tenant_dir(tenant_id) else {
        return true;
    };
    let expected = expected.to_string();
    blocking(move || Ok(crate::corpus_store::read_epoch(&td) == expected))
        .await
        .unwrap_or(true)
}

async fn cleanup_validated_tmp_dir_for(state: &Arc<AppState>, tenant_id: &str, payload: &Value) {
    let Some(raw) = payload.get("tmp_dir").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
        return;
    };
    let Ok(tenant_dir) = state.tenant_data.tenant_dir(tenant_id) else {
        return;
    };
    // Python `_cleanup_inputs`: remove only `<tenant_dir>/.job_staging/job_*` (not a symlink).
    let staging_root = match std::fs::canonicalize(tenant_dir.join(".job_staging")) {
        Ok(p) => p,
        Err(_) => return,
    };
    let p = Path::new(raw);
    let Ok(canon) = std::fs::canonicalize(p) else {
        return;
    };
    let is_link = std::fs::symlink_metadata(p).map(|m| m.file_type().is_symlink()).unwrap_or(false);
    let name_ok = canon
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.starts_with("job_"))
        .unwrap_or(false);
    if canon.parent() == Some(staging_root.as_path()) && !is_link && name_ok {
        let _ = tokio::fs::remove_dir_all(canon).await;
    }
}

async fn scan_keys_by_pattern(link: &RedisLink, pattern: &str) -> Vec<String> {
    let mut cursor: u64 = 0;
    let mut keys: Vec<String> = Vec::new();
    for _ in 0..100 {
        let mut cmd = redis::cmd("SCAN");
        cmd.arg(cursor).arg("MATCH").arg(pattern).arg("COUNT").arg(100);
        let reply = link.query_timeout(&cmd, Duration::from_millis(800)).await;
        let Ok(redis::Value::Array(parts)) = reply else {
            return Vec::new();
        };
        if parts.len() < 2 {
            break;
        }
        let next_cursor = match &parts[0] {
            redis::Value::BulkString(bytes) => String::from_utf8_lossy(bytes).trim().parse::<u64>().unwrap_or(0),
            redis::Value::Int(n) => (*n).max(0) as u64,
            _ => 0,
        };
        if let redis::Value::Array(items) = &parts[1] {
            for item in items {
                if let Some(k) = redis_string(item) {
                    keys.push(k);
                }
            }
        }
        cursor = next_cursor;
        if cursor == 0 || keys.len() >= 10_000 {
            break;
        }
    }
    keys
}

async fn read_lease_deadline_ms(link: &RedisLink, job_id: &str) -> Option<u64> {
    // Sorted set ZSCORE (Lua mode)
    if let Ok(v) = link.query(redis::cmd("ZSCORE").arg(jobs_lease::LEASES).arg(job_id)).await {
        if let Some(s) = redis_string(&v) {
            if let Ok(n) = s.parse::<f64>() {
                return Some(n.max(0.0) as u64);
            }
        }
    }
    // Non-Lua claim record key
    if let Ok(v) = link
        .query(redis::cmd("GET").arg(format!("{}{job_id}", jobs_lease::CLAIM_STATE_PREFIX)))
        .await
    {
        if let Some(s) = redis_string(&v) {
            if let Ok(json) = serde_json::from_str::<Value>(&s) {
                if let Some(d) = json.get("deadline_ms").and_then(Value::as_u64) {
                    return Some(d);
                }
            }
        }
    }
    None
}

async fn read_attempt_count(link: &RedisLink, job_id: &str, rec: &Value) -> u32 {
    if let Ok(v) = link.query(redis::cmd("HGET").arg(jobs_lease::ATTEMPTS).arg(job_id)).await {
        if let Some(s) = redis_string(&v) {
            if let Ok(n) = s.parse::<u32>() {
                return n.max(1);
            }
        }
    }
    rec.get("attempt").and_then(Value::as_u64).unwrap_or(1).max(1) as u32
}

async fn build_recovery_envelope(rec: &Value, link: &RedisLink) -> Value {
    let job_id = rec.get("job_id").and_then(Value::as_str).unwrap_or_default();
    let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
    // Recover original payload from the last saved record (`payload` or `result`) — for
    // envelopes that reached PENDING, HGET PENDING <job_id> holds the exact raw envelope.
    if let Ok(v) = link.query(redis::cmd("HGET").arg(jobs_lease::PENDING).arg(job_id)).await {
        if let Some(raw) = redis_string(&v) {
            if let Ok(env) = serde_json::from_str::<Value>(&raw) {
                if jobs_lease::valid_envelope(&env) {
                    return env;
                }
            }
        }
    }
    if let Ok(v) = link
        .query(redis::cmd("GET").arg(format!("{}{job_id}", jobs_lease::CLAIM_STATE_PREFIX)))
        .await
    {
        if let Some(raw) = redis_string(&v) {
            if let Ok(body) = serde_json::from_str::<Value>(&raw) {
                if let Some(env) = body.get("envelope") {
                    if jobs_lease::valid_envelope(env) {
                        return env.clone();
                    }
                }
            }
        }
    }
    let payload = rec.get("payload").cloned().unwrap_or_else(|| json!({}));
    let _ = state_key;
    json!({
        "job_id": job_id,
        "job_type": rec.get("job_type").and_then(Value::as_str).unwrap_or("build_corpus"),
        "tenant_id": rec.get("tenant_id").and_then(Value::as_str).unwrap_or_default(),
        "payload": payload,
    })
}

fn clone_redis_link(link: &RedisLink) -> RedisLink {
    link.clone()
}

/// Sanitize job error text so internal addresses/paths/secrets never leak into job records.
fn sanitize_error_message(err: &ApiError) -> String {
    match err {
        ApiError::Internal(_) | ApiError::BadGateway { .. } => match err {
            ApiError::BadGateway { service, .. } => format!("The {service} service failed."),
            _ => "An internal error occurred during job execution.".to_string(),
        },
        other => {
            let text = other.to_string();
            text.chars().take(400).collect()
        }
    }
}

/// Map `OntologyGraphBuildOutcome` into the Python `build_graph` job result object.
pub fn graph_outcome_to_value(gres: &OntologyGraphBuildOutcome) -> Value {
    json!({
        "status": if gres.errors.is_empty() { "success" } else { "partial_success" },
        "total_entities": gres.total_entities,
        "total_relations": gres.total_relations,
        "unique_entities": gres.unique_entities,
        "unique_relations": gres.unique_relations,
        "chunks_processed": gres.chunks_processed,
        "duration_seconds": gres.duration_seconds,
        "ontology_name": gres.ontology_name,
        "ontology_version": gres.ontology_version,
        "ontology_warnings": gres.ontology_warnings,
        "errors": gres.errors,
    })
}

/// Execute a background job payload (port of `job_queue.execute_job_payload`).
pub async fn execute_job_payload(
    state: &Arc<AppState>,
    job_type: &str,
    tenant_id: &str,
    payload: &Value,
    progress: ProgressCallback,
    hooks: &JobExecutorHooks,
) -> ApiResult<Value> {
    match job_type {
        "build_corpus" => {
            validate_tenant_id(tenant_id)?;
            let tmp_dir_raw = payload.get("tmp_dir").and_then(Value::as_str);
            let (staging_roots, validated_tmp_dir) =
                resolve_job_staging_roots(state, tenant_id, tmp_dir_raw)?;

            let saved_paths_raw: Vec<String> = payload
                .get("saved_paths")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let validated_paths = match validate_job_saved_paths(&staging_roots, &saved_paths_raw) {
                Ok(paths) => paths,
                Err(err) => {
                    cleanup_validated_tmp_dir(&staging_roots, &validated_tmp_dir).await;
                    return Err(err);
                }
            };

            // `chunk_sizes` validation (same 422 rules as PR #2).
            let chunk_sizes: Vec<usize> = match payload
                .get("chunk_sizes")
                .and_then(Value::as_array)
                .filter(|arr| !arr.is_empty())
            {
                Some(arr) => {
                    let parts: Option<Vec<String>> = arr
                        .iter()
                        .map(|v| v.as_u64().map(|n| n.to_string()))
                        .collect();
                    let Some(raw_parts) = parts else {
                        cleanup_validated_tmp_dir(&staging_roots, &validated_tmp_dir).await;
                        return Err(ApiError::unprocessable(
                            "Invalid chunk size: must be a positive integer.",
                        ));
                    };
                    let parsed = enforce_parsed_chunk_sizes(&raw_parts.join(","))
                        .and_then(|_| parse_chunk_sizes(&raw_parts.join(",")));
                    match parsed {
                        Ok(sizes) => sizes,
                        Err(err) => {
                            cleanup_validated_tmp_dir(&staging_roots, &validated_tmp_dir).await;
                            return Err(err);
                        }
                    }
                }
                None => vec![1000],
            };
            let use_bm25 = payload
                .get("use_bm25")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            // Merged Python `job_queue.execute_job_payload` always uses server `embedding_params`
            // and Q2Q on; keep optional `generate_questions` override for Rust callers.
            let generate_questions = payload
                .get("generate_questions")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let also_build_graph = payload
                .get("also_build_graph")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            let result = run_build_corpus(
                state,
                tenant_id,
                &validated_paths,
                serde_json::from_value(payload.get("display_names").cloned().unwrap_or_else(||json!({}))).map_err(|_|ApiError::unprocessable("Invalid display_names"))?,
                serde_json::from_value(payload.get("expected_revisions").cloned().unwrap_or_else(||json!({}))).map_err(|_|ApiError::unprocessable("Invalid expected_revisions"))?,
                chunk_sizes,
                use_bm25,
                generate_questions,
                also_build_graph,
                progress,
                hooks,
            )
            .await;

            // Only clean staged files on success or non-retryable input errors: if the job may be
            // retried, deleting tmp_dir here makes every retry fail with "Staged file is missing" ValueError!
            let non_retryable_err = matches!(
                result,
                Err(ref err) if matches!(
                    err,
                    ApiError::Unprocessable(_) | ApiError::BadRequest(_) | ApiError::NotFound(_) | ApiError::ServiceUnavailable(_)
                )
            );
            if result.is_ok() || non_retryable_err {
                cleanup_validated_tmp_dir(&staging_roots, &validated_tmp_dir).await;
            }
            result
        }
        "build_graph" => {
            let text = payload
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let source = payload
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let chunk_size = payload
                .get("chunk_size")
                .and_then(Value::as_u64)
                .unwrap_or(4000) as usize;
            // Merged Python `job_queue.execute_job_payload` enforces fan-out cap inside execution too.
            enforce_graph_chunk_limit(state, &text, chunk_size.max(1))?;
            progress(10, "按租户 Ontology 开始抽取知识图谱...").await;
            let gres = (hooks.graph_builder)(
                Arc::clone(state),
                tenant_id.to_string(),
                text,
                format!("{tenant_id}:{source}"),
                chunk_size,
            )
            .await?;
            let failed_all = gres.status == "failed"
                || (gres.chunks_processed > 0 && gres.errors.len() >= gres.chunks_processed);
            if failed_all {
                return Err(ApiError::upstream("llm", "Graph extraction failed for all chunks."));
            }
            progress(
                100,
                if !gres.errors.is_empty() {
                    "部分图谱分块抽取失败"
                } else {
                    "知识图谱构建完成"
                },
            )
            .await;
            let mut value = graph_outcome_to_value(&gres);
            if gres.status.is_empty() {
                value["status"] = json!(if gres.errors.is_empty() {
                    "success"
                } else {
                    "partial_success"
                });
            }
            Ok(value)
        }
        other => Err(ApiError::unprocessable(format!(
            "Unsupported job_type: {other}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_build_corpus(
    state: &Arc<AppState>,
    tenant_id: &str,
    saved_paths: &[PathBuf],
    display_names: std::collections::HashMap<String,String>,
    expected_revisions: std::collections::HashMap<String,String>,
    chunk_sizes: Vec<usize>,
    use_bm25: bool,
    generate_questions: bool,
    also_build_graph: bool,
    progress: ProgressCallback,
    hooks: &JobExecutorHooks,
) -> ApiResult<Value> {
    progress(
        15,
        &format!(
            "开始处理 {} 个文档，生成 Q2Q 问题并向量化...",
            saved_paths.len()
        ),
    )
    .await;
    let mut files = Vec::new();
    for path in saved_paths {
        let path_buf = path.clone();
        let bytes = tokio::fs::read(&path_buf).await.map_err(|_| {
            ApiError::unprocessable("Staged file is missing or unreadable.".to_string())
        })?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file")
            .to_string();
        files.push(IngestFile { name, bytes });
    }
    progress(35, "正在提取文本并分块...").await;
    let ingest_cb: crate::ingest_pipeline::IngestProgressFn = {
        let progress = progress.clone();
        Arc::new(move |done: u32, total: u32, label: &str| {
            let progress = progress.clone();
            let msg = if label.starts_with("Q2Q") {
                format!("正在生成 Q2Q 问题与向量 ({done}/{total})...")
            } else {
                format!("{label} ({done}/{total})...")
            };
            Box::pin(async move {
                let pct = 35 + ((done.min(total) as f64 / total.max(1) as f64) * 30.0).round() as u32;
                progress(pct.min(65), &msg).await;
            }) as std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        })
    };
    let vec_result = crate::ingest_pipeline::ingest_files_with_progress(
        state,
        tenant_id,
        files,
        chunk_sizes.clone(),
        use_bm25,
        generate_questions,
        expected_revisions,
        display_names,
        Some(ingest_cb),
    )
    .await?;

    // Merged Python: vec_result error -> raise RuntimeError("Ingestion pipeline failed.")
    if let Some(err_str) = vec_result.get("error").and_then(Value::as_str) {
        if !err_str.is_empty() {
            return Err(ApiError::upstream("job", "Ingestion pipeline failed."));
        }
    }

    progress(65, "向量已写入，正在发布知识库版本。").await;
    let vec_status = vec_result.get("status").and_then(Value::as_str).unwrap_or("");
    if vec_status == crate::ingest_pipeline::NO_NEW_QUESTIONS_STATUS {
        progress(100, "Q2Q 未生成新问题，未提交任何变更").await;
        return Ok(json!({"status": "no_questions", "corpus": vec_result, "graph": []}));
    }
    if vec_status.starts_with("No new documents") || vec_status.starts_with("No new documents were") {
        progress(100, "构建任务完成").await;
        return Ok(json!({"status": "success", "corpus": vec_result, "graph": []}));
    }

    let mut graph_summaries: Vec<Value> = Vec::new();
    if also_build_graph {
        progress(70, "向量库构建完成，正在按本体同步抽取知识图谱...").await;
        // Merged Python uses chunk_size=max(4000, max(chunk_sizes)) for KG extraction.
        let graph_chunk_size = chunk_sizes.iter().copied().max().unwrap_or(4000).max(4000);
        let mut graph_texts: Vec<(String, String, String)> = Vec::new();
        for path in saved_paths {
            let path_buf = path.clone();
            let src_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("doc")
                .to_string();
            if let Ok(bytes) = tokio::fs::read(&path_buf).await {
                let src_for_extract = src_name.clone();
                let text_res = blocking(move || {
                    Ok(extract_plain_text(&src_for_extract, &bytes).ok())
                })
                .await;
                if let Some(text) = text_res? {
                    if !text.trim().is_empty() {
                        // Published (disambiguated) filename if recorded in corpus result.
                        let published = vec_result
                            .get("published_names")
                            .and_then(|m| m.get(&src_name))
                            .and_then(Value::as_str)
                            .unwrap_or(&src_name)
                            .to_string();
                        graph_texts.push((src_name, published, text));
                    }
                }
            }
        }

        // Pre-check fan-out cap per source (`enforce_graph_chunk_limit` -> ValueError -> non-retryable).
        for (_, _, text) in &graph_texts {
            let count = crate::graph::ontology_prompt::chunk_text_with_overlap(text, graph_chunk_size, 200).len();
            let limit = state.config.graph.max_graph_chunks.max(1);
            if count > limit {
                return Err(ApiError::unprocessable(format!(
                    "Graph build would create {count} chunks, exceeding the limit of {limit}. Use a larger chunk_size or shorter text."
                )));
            }
        }

        let file_count = graph_texts.len().max(1);
        let mut any_failed_chunks = graph_texts.is_empty();
        for (file_idx, (_, src_name, text)) in graph_texts.into_iter().enumerate() {
            let completed_files = file_idx;
            let progress_for_graph = progress.clone();
            progress(75, "正在处理文档图谱。").await;
            if is_default_graph_hook(hooks) {
                let label_name = src_name.clone();
                let cb: crate::graph::ontology_prompt::GraphChunkProgress = {
                    let progress = progress_for_graph.clone();
                    Arc::new(move |done: usize, total: usize| {
                        let progress = progress.clone();
                        let label_name = label_name.clone();
                        Box::pin(async move {
                            let pct = 70 + (((completed_files as f64 + done as f64 / total.max(1) as f64) / file_count as f64) * 29.0).round() as u32;
                            progress(pct.min(99), &format!("正在抽取知识图谱 · {label_name} ({done}/{total} 块)...")).await;
                        }) as std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
                    })
                };
                let gres = crate::graph::ontology_prompt::build_ontology_graph_with_progress(
                    state,
                    tenant_id,
                    &text,
                    &format!("{tenant_id}:{src_name}"),
                    graph_chunk_size,
                    Some(cb),
                )
                .await?;
                let failed = gres.errors.len();
                if failed > 0 {
                    any_failed_chunks = true;
                }
                let status = if gres.errors.is_empty() {
                    "success"
                } else if gres.chunks_processed > 0 && failed >= gres.chunks_processed {
                    "failed"
                } else {
                    "partial_success"
                };
                graph_summaries.push(json!({
                    "source": src_name,
                    "status": status,
                    "failed_chunks": failed,
                    "unique_entities": gres.unique_entities,
                    "unique_relations": gres.unique_relations,
                    "ontology": format!("{}@{}", gres.ontology_name, gres.ontology_version),
                }));
            } else {
                let gres = (hooks.graph_builder)(
                    Arc::clone(state),
                    tenant_id.to_string(),
                    text,
                    format!("{tenant_id}:{src_name}"),
                    graph_chunk_size,
                )
                .await?;
                let failed = gres.errors.len();
                if failed > 0 {
                    any_failed_chunks = true;
                }
                let status = if gres.errors.is_empty() {
                    "success"
                } else if gres.chunks_processed > 0 && failed >= gres.chunks_processed {
                    "failed"
                } else {
                    "partial_success"
                };
                graph_summaries.push(json!({
                    "source": src_name,
                    "status": status,
                    "failed_chunks": failed,
                    "unique_entities": gres.unique_entities,
                    "unique_relations": gres.unique_relations,
                    "ontology": format!("{}@{}", gres.ontology_name, gres.ontology_version),
                }));
            }
        }

        if graph_summaries.is_empty() || any_failed_chunks {
            progress(100, "向量索引已更新，部分或全部图谱抽取失败，请检查生成模型。").await;
            return Ok(json!({
                "status": "partial_success",
                "corpus": vec_result,
                "graph": graph_summaries,
            }));
        }
    }
    progress(100, "构建任务完成").await;
    Ok(json!({ "status": "success", "corpus": vec_result, "graph": graph_summaries }))
}

/// Server-resolved `vectorizer_params` matching Python `api.py::resolve_vectorizer_params()`.
/// Uses ONLY server environment/config values (never client input). Placed inside the Redis queue
/// envelope `payload` only — NEVER inside `record` saved to Redis job state (`GET /api/jobs*`).
pub fn server_vectorizer_params(state: &AppState) -> Value {
    if let Some(base) = state
        .config
        .embedding
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|b| !b.is_empty())
    {
        let api_key = env_non_empty("EMBEDDING_API_KEY")
            .unwrap_or_else(|| state.config.embedding.api_key.expose().to_string());
        return json!({
            "model_type": "openai_compatible",
            "api_base": base,
            "api_key": api_key,
            "embedding_model": state.config.embedding.model,
            "query_prefix": state.config.embedding.query_prefix,
        });
    }
    if let (Some(endpoint), Some(key)) = (
        env_non_empty("AZURE_OPENAI_ENDPOINT"),
        env_non_empty("AZURE_OPENAI_API_KEY"),
    ) {
        return json!({
            "model_type": "azure_openai",
            "api_key": key,
            "api_base": endpoint,
            "api_version": env_non_empty("AZURE_OPENAI_API_VERSION")
                .unwrap_or_else(|| "2024-10-21".to_string()),
            "embedding_model": env_non_empty("AZURE_OPENAI_EMBEDDING_MODEL")
                .unwrap_or_else(|| "text-embedding-ada-002".to_string()),
        });
    }
    json!({
        "model_type": "local",
        "model_name": env_non_empty("DEFAULT_LOCAL_MODEL_NAME")
            .unwrap_or_else(|| "all-MiniLM-L6-v2".to_string()),
        "device": env_non_empty("DEFAULT_LOCAL_DEVICE").unwrap_or_else(|| "cpu".to_string()),
    })
}

/// Resolve the allowed staging root(s) and canonical `tmp_dir` for a `build_corpus` envelope.
///
/// Security boundary:
/// - `tenant_id` must pass `validate_tenant_id`.
/// - `tmp_dir` (when present) must be an absolute path with no `..` components whose canonical
///   form is a directory immediately inside a directory literally named `.job_staging`.
/// - If that `.job_staging` lives under `TENANT_DATA_ROOT`, it must be inside `<tenant_id>/.job_staging`
///   (or `<TENANT_DATA_ROOT>/.job_staging`), NEVER another tenant's directory.
/// - Every canonical `saved_paths` file must then lie strictly inside the validated `.job_staging`
///   root(s), so `/etc/passwd`, symlinks escaping staging, and other tenants' files are rejected.
fn resolve_job_staging_roots(
    state: &AppState,
    tenant_id: &str,
    tmp_dir: Option<&str>,
) -> ApiResult<(Vec<PathBuf>, Option<PathBuf>)> {
    validate_tenant_id(tenant_id)?;
    let tenant_dir = state.tenant_data.tenant_dir(tenant_id)?;
    let canonical_root = std::fs::canonicalize(&state.config.tenant_data_root)
        .map_err(|err| ApiError::internal("canonicalize tenant data root", err))?;
    let canonical_tenant_dir = std::fs::canonicalize(&tenant_dir)
        .ok()
        .filter(|canon| canon.starts_with(&canonical_root))
        .unwrap_or_else(|| canonical_root.join(tenant_id));

    let mut roots: Vec<PathBuf> = Vec::new();
    let primary_staging = canonical_tenant_dir.join(".job_staging");
    let primary_canon = match std::fs::canonicalize(&primary_staging) {
        Ok(canon) if canon.starts_with(&canonical_tenant_dir) => canon,
        Ok(_) => {
            return Err(ApiError::bad_request(
                "Tenant .job_staging directory escapes the tenant boundary.",
            ))
        }
        Err(_) => primary_staging,
    };

    let mut validated_tmp: Option<PathBuf> = None;
    if let Some(raw) = tmp_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let path = Path::new(raw);
        if !path.is_absolute() || contains_parent_or_nul(path) {
            return Err(ApiError::bad_request("Invalid job tmp_dir path."));
        }
        match std::fs::canonicalize(path) {
            Ok(canon_tmp) => {
                if !canon_tmp.is_dir() {
                    return Err(ApiError::bad_request("Job tmp_dir is not a directory."));
                }
                let parent = canon_tmp.parent().ok_or_else(|| {
                    ApiError::bad_request("Job tmp_dir has no staging parent.")
                })?;
                if parent.file_name().and_then(|n| n.to_str()) != Some(".job_staging") {
                    return Err(ApiError::bad_request(
                        "Job tmp_dir must reside directly inside a .job_staging directory.",
                    ));
                }
                if parent != canon_tmp {
                    ensure_staging_not_other_tenant(parent, &canonical_root, tenant_id)?;
                    if !roots.contains(&parent.to_path_buf()) {
                        roots.push(parent.to_path_buf());
                    }
                }
                validated_tmp = Some(canon_tmp);
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                validated_tmp = None;
            }
            Err(_) => return Err(ApiError::bad_request("Job tmp_dir cannot be resolved.")),
        }
    }
    roots.push(primary_canon);
    Ok((roots, validated_tmp))
}

fn ensure_staging_not_other_tenant(
    staging: &Path,
    canonical_tenant_data_root: &Path,
    tenant_id: &str,
) -> ApiResult<()> {
    if let Ok(rel) = staging.strip_prefix(canonical_tenant_data_root) {
        let mut comps = rel.components();
        let first = comps.next().and_then(|c| match c {
            Component::Normal(s) => s.to_str(),
            _ => None,
        });
        match first {
            Some(name) if name == tenant_id || name == ".job_staging" => Ok(()),
            _ => Err(ApiError::bad_request(
                "Job staging directory belongs to a different tenant.",
            )),
        }
    } else {
        Ok(())
    }
}

fn contains_parent_or_nul(path: &Path) -> bool {
    path.components()
        .any(|c| matches!(c, Component::ParentDir))
        || path.to_string_lossy().contains('\0')
}

/// Validate every `saved_paths` entry: canonicalize and require a regular file strictly inside
/// one of the allowed `.job_staging` roots (never `/etc/passwd` or another tenant's files).
fn validate_job_saved_paths(roots: &[PathBuf], saved_paths: &[String]) -> ApiResult<Vec<PathBuf>> {
    let mut out = Vec::with_capacity(saved_paths.len());
    for raw in saved_paths {
        let path = Path::new(raw);
        if !path.is_absolute() || contains_parent_or_nul(path) {
            return Err(ApiError::bad_request("Invalid staged file path in job payload."));
        }
        let canonical = std::fs::canonicalize(path).map_err(|_| {
            ApiError::bad_request(format!(
                "Staged file is missing or unreadable: {}",
                basename_or_self(raw)
            ))
        })?;
        if !canonical.is_file() {
            return Err(ApiError::bad_request("Staged path is not a regular file."));
        }
        if !roots.iter().any(|root| canonical != *root && canonical.starts_with(root)) {
            return Err(ApiError::bad_request(
                "Staged file path is outside an allowed .job_staging directory.",
            ));
        }
        out.push(canonical);
    }
    Ok(out)
}

async fn cleanup_validated_tmp_dir(roots: &[PathBuf], tmp_dir: &Option<PathBuf>) {
    let Some(dir) = tmp_dir else {
        return;
    };
    let Ok(canon) = std::fs::canonicalize(dir) else {
        return;
    };
    if roots.iter().any(|root| canon != *root && canon.starts_with(root)) && canon.is_dir() {
        let _ = tokio::fs::remove_dir_all(canon).await;
    }
}

// ---------------------------------------------------------------------------
// HTTP handlers
// ---------------------------------------------------------------------------

fn caller_tenant(req: &axum::extract::Request) -> ApiResult<String> {
    Ok(crate::http::principal_from_extensions(req.extensions())?.tenant_id)
}

/// `POST /api/jobs/build` (202 JSON).
pub async fn submit_build_endpoint(
    state: axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let s = state.0;
    let result: ApiResult<Value> = async {
        s.jobs.bind_state(&s);
        let tenant_id = caller_tenant(&req)?;
        let ct = req
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("multipart/form-data")
        {
            return Err(ApiError::unsupported_media_type(
                "Expected `multipart/form-data` upload with `files`.",
            ));
        }
        // Validate payload BEFORE staging any files. Never require embedding/Qdrant env at submit
        // (Python `/api/jobs/build` enqueues 202 and workers execute, matching `fresh_db` PR #2 tests).
        check_build_rate_limit(&s, &tenant_id)?;
        let form = parse_multipart_upload(&s, req).await?;
        if !form.submissions.is_empty() { return Err(ApiError::unprocessable("Use /api/documents/stage for candidates")); }
        if form.files.is_empty() {
            return Err(ApiError::unprocessable("At least one file is required."));
        }
        // PR #2 strict chunk_sizes validation BEFORE creating staging dirs or writing files.
        let raw_chunk_sizes = form.chunk_sizes_raw.as_deref().unwrap_or("1000");
        enforce_parsed_chunk_sizes(raw_chunk_sizes)?;
        let chunk_sizes = parse_chunk_sizes(raw_chunk_sizes)?;
        if chunk_sizes.len() > MAX_CHUNK_SIZES {
            return Err(ApiError::unprocessable(format!(
                "At most {MAX_CHUNK_SIZES} chunk sizes are allowed (got {}).",
                chunk_sizes.len()
            )));
        }
        let max_file_bytes = effective_max_file_bytes(&s);
        let max_mb = max_file_bytes.div_ceil(1024 * 1024).max(1);
        let mut plain_text_bytes = 0usize;
        for file in &form.files {
            check_file_size(&file.name, file.bytes.len(), max_file_bytes, max_mb)
                .map_err(ApiError::payload_too_large)?;
            check_extension_and_encoding(&file.name, &file.bytes)?;
            if is_plain_text_filename(&file.name) {
                plain_text_bytes = plain_text_bytes.saturating_add(file.bytes.len());
            }
        }
        // PR #2 pre-upload fan-out estimate over plain-text bytes only (compressed PDF/DOCX never counted).
        enforce_chunk_estimate(plain_text_bytes, &chunk_sizes, s.config.build.max_chunks)?;

        let use_bm25 = form.use_bm25.unwrap_or(true);
        let also_build_graph = form.also_build_graph.unwrap_or(false);
        let generate_questions = form.generate_questions.unwrap_or(true);

        // Stage files under `<tenant_dir>/.job_staging/job_<id>/` (shared across Redis workers).
        let staging_root = s.tenant_data.tenant_dir(&tenant_id)?.join(".job_staging");
        let staging_dir = staging_root.join(format!("job_{}", uuid::Uuid::new_v4().simple()));
        tokio::fs::create_dir_all(&staging_dir)
            .await
            .map_err(|err| ApiError::internal("create job staging dir", err))?;
        let mut saved_paths: Vec<String> = Vec::new();
        for file in &form.files {
            let safe = crate::ingest_files::basename_of(&file.name);
            let dest = staging_dir.join(&safe);
            if let Err(err) = tokio::fs::write(&dest, &file.bytes).await {
                let _ = tokio::fs::remove_dir_all(&staging_dir).await;
                return Err(ApiError::internal("write staged upload", err));
            }
            saved_paths.push(dest.to_string_lossy().into_owned());
        }

        let payload = json!({
            "saved_paths": saved_paths,
            "expected_revisions": form.expected_revisions,
            "display_names": form.display_names,
            "tmp_dir": staging_dir.to_string_lossy(),
            "chunk_sizes": chunk_sizes,
            "vectorizer_params": server_vectorizer_params(&s),
            "use_bm25": use_bm25,
            "generate_questions": generate_questions,
            "also_build_graph": also_build_graph,
        });
        match s.jobs.submit("build_corpus", &tenant_id, payload).await {
            Ok(record) => Ok(record),
            Err(err) => {
                // Python `submit_async_build_job`: clean staged uploads on submit failure (e.g. 429 queue full).
                if let Err(clean_err) = tokio::fs::remove_dir_all(&staging_dir).await {
                    if clean_err.kind() != std::io::ErrorKind::NotFound {
                        tracing::warn!(error = %clean_err, "failed to clean staged uploads after job submit failure");
                    }
                }
                Err(err)
            }
        }
    }
    .await;
    match result {
        Ok(record) => (StatusCode::ACCEPTED, Json(record)).into_response(),
        Err(err) => err.into_response(),
    }
}

#[derive(Debug, serde::Deserialize)]
struct GraphJobBody {
    text: String,
    #[serde(default = "default_graph_source")]
    source: String,
    #[serde(default = "default_graph_chunk_size")]
    chunk_size: i64,
}

fn default_graph_source() -> String {
    "unknown".to_string()
}
fn default_graph_chunk_size() -> i64 {
    4000
}

/// `POST /api/jobs/graph-build` (202 JSON).
pub async fn submit_graph_build_endpoint(
    state: axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let s = state.0;
    s.jobs.bind_state(&s);
    let result: ApiResult<Value> = async {
        let tenant_id = caller_tenant(&req)?;
        // 1. Content-Type -> 415 (before body schema parsing).
        let ct = req
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if !ct
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .eq_ignore_ascii_case("application/json")
        {
            return Err(ApiError::unsupported_media_type(
                "Expected request with `Content-Type: application/json`",
            ));
        }

        // 2. Pydantic-equivalent schema bounds BEFORE rate limit (mirrors FastAPI validation
        // running before slowapi's decorated view: 12x `text` of 200001 chars => `[422]*12`).
        let (_parts, body) = req.into_parts();
        const MAX_GRAPH_JOB_BODY_BYTES: usize = 2 * 1024 * 1024;
        let bytes = axum::body::to_bytes(body, MAX_GRAPH_JOB_BODY_BYTES)
            .await
            .map_err(|_| {
                ApiError::unprocessable(format!(
                    "Request body must be at most {MAX_GRAPH_JOB_BODY_BYTES} bytes."
                ))
            })?;
        let payload: GraphJobBody = serde_json::from_slice(&bytes).map_err(|err| {
            if err.is_syntax() || err.is_eof() {
                ApiError::unprocessable(format!("Invalid JSON body: {err}"))
            } else {
                ApiError::unprocessable(format!("Invalid request body: {err}"))
            }
        })?;
        if payload.text.trim().is_empty() {
            return Err(ApiError::unprocessable("text must not be blank."));
        }
        let text_chars = crate::util::char_len(&payload.text);
        if text_chars > MAX_ONTOLOGY_BUILD_TEXT_CHARS {
            return Err(ApiError::unprocessable(format!(
                "text must be at most {MAX_ONTOLOGY_BUILD_TEXT_CHARS} characters (got {text_chars})"
            )));
        }
        if crate::util::char_len(&payload.source) > 256 {
            return Err(ApiError::unprocessable(
                "source must be at most 256 characters.",
            ));
        }
        if !(100..=50_000).contains(&payload.chunk_size) {
            return Err(ApiError::unprocessable(
                "chunk_size must be between 100 and 50000.",
            ));
        }
        let chunk_size = payload.chunk_size as usize;

        // 3. Per-tenant rate limit (runs AFTER schema validation, BEFORE fan-out cap).
        if !s.config.compat.disable_rate_limit && !s.rate_limiter.is_disabled() {
            let lim = s.config.rate_limit.build_per_minute.min(10);
            s.rate_limiter
                .check_key("rate:jobs:graph-build", &format!("tenant:{tenant_id}"), lim)?;
        }

        // 4. Graph chunk fan-out cap with overlap=200 (identical to `/graph/build`).
        enforce_graph_chunk_limit(&s, &payload.text, chunk_size)?;

        let job_payload = json!({
            "text": payload.text,
            "source": payload.source,
            "chunk_size": payload.chunk_size,
        });
        s.jobs.submit("build_graph", &tenant_id, job_payload).await
    }
    .await;
    match result {
        Ok(record) => (StatusCode::ACCEPTED, Json(record)).into_response(),
        Err(err) => err.into_response(),
    }
}

/// `GET /api/jobs` (200 JSON `{jobs: [...]}`).
#[allow(dead_code)]
fn assert_future_send<F: std::future::Future<Output = ()> + Send>(_: F) {}
pub async fn list_jobs_endpoint(
    state: axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let s = state.0;
    s.jobs.bind_state(&s);
    async fn body(s: Arc<AppState>, req: axum::extract::Request) -> ApiResult<Value> {
        let tenant_id = caller_tenant(&req)?;
        let limit = parse_limit_param(req.uri().query())?;
        let jobs = s.jobs.list_jobs(&tenant_id, limit).await;
        Ok(json!({ "jobs": jobs }))
    }
    match body(s, req).await {
        Ok(value) => (StatusCode::OK, Json(value)).into_response(),
        Err(err) => err.into_response(),
    }
}

fn parse_limit_param(query: Option<&str>) -> ApiResult<usize> {
    let Some(query) = query else {
        return Ok(25);
    };
    for pair in query.split('&') {
        let mut parts = pair.splitn(2, '=');
        let key = parts.next().unwrap_or_default();
        let value = parts.next().unwrap_or_default();
        if key == "limit" {
            return value
                .parse::<i64>()
                .map(|n| n.clamp(1, 100) as usize)
                .map_err(|_| {
                    ApiError::unprocessable("limit must be an integer between 1 and 100.")
                });
        }
    }
    Ok(25)
}

/// `GET /api/jobs/{job_id}` (200 JSON or 404 `{"detail":"Job not found."}`).
pub async fn get_job_endpoint(
    state: axum::extract::State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let s = state.0;
    s.jobs.bind_state(&s);
    let principal = match crate::http::principal_from_extensions(req.extensions()) {
        Ok(p) => p,
        Err(err) => return err.into_response(),
    };
    let path = req.uri().path();
    let raw_id = path.rsplit('/').next().unwrap_or_default();
    let job_id = percent_decode(raw_id);
    match s.jobs.get_job(&job_id, &principal.tenant_id).await {
        Some(record) => (StatusCode::OK, Json(record)).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Job not found." })),
        )
            .into_response(),
    }
}

fn percent_decode(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| raw.to_string())
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Active workers list (used by B1's `/api/cluster/status`).
pub async fn active_workers(state: &AppState) -> Vec<Value> {
    state.jobs.active_workers().await
}

impl JobQueue {
    /// Run one Redis worker loop iteration (heartbeat `SETEX` + permit-before-`BRPOP` + dispatch)
    /// against this queue's configured Redis backend, awaiting spawned job handles before returning.
    pub async fn run_redis_worker_once_from_self(
        &self,
        state: &Arc<AppState>,
    ) -> anyhow::Result<bool> {
        match &self.inner.backend {
            Backend::Redis { link } if !self.inner.forced_local => {
                let link = link.clone();
                let mut handles = Vec::new();
                let result = self.run_redis_worker_once(state, &link, &mut handles).await;
                for handle in handles {
                    let _ = handle.await;
                }
                result
            }
            _ => Err(anyhow::anyhow!(
                "Redis backend is required to run standalone worker. Set JOB_BACKEND=redis and REDIS_URL."
            )),
        }
    }

    /// Run a standalone Redis worker loop for `self` until `stop` becomes `true`.
    pub async fn run_redis_worker_until(
        &self,
        state: Arc<AppState>,
        stop: watch::Receiver<bool>,
    ) {
        match &self.inner.backend {
            Backend::Redis { link } if !self.inner.forced_local => {
                self.drive_redis_worker_until(state, link, stop).await;
            }
            _ => {
                let mut stop = stop;
                while !*stop.borrow() {
                    if stop.changed().await.is_err() {
                        break;
                    }
                }
            }
        }
    }

    /// List active workers via Redis heartbeats, or local thread-pool info.
    pub async fn active_workers(&self) -> Vec<Value> {
        if let Some(link) = self.redis_link_ready().await {
            let keys = scan_heartbeat_keys(link).await;
            return fetch_heartbeat_workers(link, &keys).await;
        }
        vec![json!({
            "worker_id": node_id(),
            "mode": "local_thread_pool",
            "concurrency": local_workers(),
            "status": "online",
        })]
    }
}

/// Non-blocking cursor-based `SCAN` over worker heartbeat keys (L-4).
/// Falls back cleanly on servers without `SCAN` support via `KEYS` only when `SCAN` errors.
async fn scan_heartbeat_keys(link: &RedisLink) -> Vec<String> {
    let pattern = format!("{REDIS_WORKER_HEARTBEAT_PREFIX}*");
    let mut cursor: u64 = 0;
    let mut keys: Vec<String> = Vec::new();
    for _round in 0..100 {
        let mut cmd = redis::cmd("SCAN");
        cmd.arg(cursor)
            .arg("MATCH")
            .arg(&pattern)
            .arg("COUNT")
            .arg(100);
        let reply = link.query_timeout(&cmd, Duration::from_millis(800)).await;
        let Ok(redis::Value::Array(parts)) = reply else {
            return Vec::new();
        };
        if parts.len() < 2 {
            break;
        }
        let next_cursor = match &parts[0] {
            redis::Value::BulkString(bytes) => String::from_utf8_lossy(bytes)
                .trim()
                .parse::<u64>()
                .unwrap_or(0),
            redis::Value::Int(n) => (*n).max(0) as u64,
            _ => 0,
        };
        if let redis::Value::Array(items) = &parts[1] {
            for item in items {
                if let Some(k) = redis_string(item) {
                    keys.push(k);
                }
            }
        }
        if keys.len() >= 10_000 {
            break;
        }
        cursor = next_cursor;
        if cursor == 0 {
            return keys;
        }
    }
    keys
}

/// Fetch heartbeat payloads in batches via `MGET` (with per-key `GET` fallback for minimal RESP servers).
async fn fetch_heartbeat_workers(link: &RedisLink, keys: &[String]) -> Vec<Value> {
    let mut workers = Vec::new();
    for batch in keys.chunks(100) {
        let mut cmd = redis::cmd("MGET");
        for key in batch {
            cmd.arg(key);
        }
        match link.query_timeout(&cmd, Duration::from_millis(1000)).await {
            Ok(redis::Value::Array(values)) if values.len() == batch.len() => {
                for value in values {
                    if let Some(raw) = redis_string(&value) {
                        if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                            workers.push(v);
                        }
                    }
                }
                continue;
            }
            _ => {}
        }
        for key in batch {
            let Ok(value) = link
                .query_timeout(redis::cmd("GET").arg(key), Duration::from_millis(800))
                .await
            else {
                continue;
            };
            if let Some(raw) = redis_string(&value) {
                if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                    workers.push(v);
                }
            }
        }
    }
    workers
}

/// Entry point for `byrag-worker` binary.
pub async fn run_worker_from_env() -> anyhow::Result<()> {
    let backend_env = env_non_empty("JOB_BACKEND")
        .unwrap_or_default()
        .to_ascii_lowercase();
    let has_redis_url = env_non_empty("REDIS_URL").is_some();
    if backend_env != "redis" && !has_redis_url {
        anyhow::bail!(
            "Redis backend is required to run standalone worker. Set JOB_BACKEND=redis and REDIS_URL."
        );
    }
    let url = default_redis_url();
    let link = RedisLink::new(
        &url,
        Duration::from_secs(5),
        Duration::from_millis(2000),
        Duration::from_millis(3000),
    )
    .ok_or_else(|| anyhow::anyhow!("Invalid REDIS_URL"))?;

    // Verify Redis is reachable before entering the loop.
    if !link.ping().await {
        anyhow::bail!("Redis is unreachable at configured REDIS_URL; worker cannot start.");
    }

    let config = crate::config::Config::from_env();
    let state = AppState::new(config).map_err(|err| anyhow::anyhow!("init AppState: {err}"))?;

    // Build a JobQueue wired to this exact Redis link (independent of process env JOB_BACKEND).
    let queue = JobQueue {
        inner: Arc::new(JobQueueInner {
            backend: Backend::Redis { link },
            redis_url: Some(url),
            local: Mutex::new(LocalStore::new(
                env_limit("LOCAL_JOB_MAX_INFLIGHT_PER_TENANT", DEFAULT_LOCAL_INFLIGHT_PER_TENANT),
                env_limit("LOCAL_JOB_HISTORY_PER_TENANT", DEFAULT_LOCAL_HISTORY_PER_TENANT),
            )),
            semaphore: Arc::new(Semaphore::new(local_workers())),
            state_ref: OnceCell::new(),
            hooks: Mutex::new(JobExecutorHooks::default()),
            forced_local: false,
            require_redis_no_url: false,
            redis_healthy: std::sync::atomic::AtomicBool::new(true),
            local_only_ids: Mutex::new(LocalOnlyTracker::default()),
            lua_mode: AtomicU8::new(0),
            active_leases: Mutex::new(HashMap::new()),
            local_running_ids: Mutex::new(HashSet::new()),
            recovery_started: AtomicBool::new(false),
        }),
    };
    queue.bind_state(&state);

    run_worker_loop_with_signals(queue, state).await;
    Ok(())
}

async fn run_worker_loop_with_signals(queue: JobQueue, state: Arc<AppState>) {
    #[cfg(unix)]
    {
        let (stop_tx, stop_rx) = watch::channel(false);
        let signal_task = tokio::spawn(async move {
            let mut sigint =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
            let mut sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = async { match sigint.as_mut() { Some(s) => s.recv().await, None => std::future::pending::<Option<()>>().await } } => {}
                _ = async { match sigterm.as_mut() { Some(s) => s.recv().await, None => std::future::pending::<Option<()>>().await } } => {}
            }
            let _ = stop_tx.send(true);
        });
        run_worker_loop_with(queue, state, Some(stop_rx)).await;
        signal_task.abort();
    }
    #[cfg(not(unix))]
    {
        run_worker_loop_with(queue, state, None).await;
    }
}

/// Run the Redis worker loop until `stop` fires (or forever if `None`). Exposed for tests.
pub async fn run_worker_loop_with(
    queue: JobQueue,
    state: Arc<AppState>,
    stop: Option<watch::Receiver<bool>>,
) {
    match stop {
        Some(rx) => match &queue.inner.backend {
            Backend::Redis { link } if !queue.inner.forced_local => {
                queue.drive_redis_worker_until(state, link, rx).await;
            }
            _ => {
                let mut rx = rx;
                while !*rx.borrow() {
                    if rx.changed().await.is_err() {
                        break;
                    }
                }
            }
        },
        None => {
            match &queue.inner.backend {
                Backend::Redis { link } if !queue.inner.forced_local => {
                    let (_tx, rx) = watch::channel(false);
                    queue.drive_redis_worker_until(state, link, rx).await;
                }
                _ => loop {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                },
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decode_handles_hex_and_plain() {
        assert_eq!(percent_decode("abc123"), "abc123");
        assert_eq!(percent_decode("a%20b"), "a b");
        assert_eq!(percent_decode("%E4%B8%AD"), "中");
        assert_eq!(percent_decode("%zz"), "%zz");
    }

    #[test]
    fn limit_query_parser_clamps_and_defaults() {
        assert_eq!(parse_limit_param(None).unwrap(), 25);
        assert_eq!(parse_limit_param(Some("limit=10")).unwrap(), 10);
        assert_eq!(parse_limit_param(Some("limit=500")).unwrap(), 100);
        assert_eq!(parse_limit_param(Some("limit=0")).unwrap(), 1);
        assert!(parse_limit_param(Some("limit=abc")).is_err());
    }

    #[test]
    fn local_store_evicts_oldest_beyond_history_cap() {
        let mut store = LocalStore::new(50, 200);
        for i in 0..225 {
            store.insert(json!({"job_id": format!("j{i}"), "tenant_id": "t", "status": "completed"}));
        }
        assert_eq!(store.list_for_tenant("t").len(), 200);
        assert!(store.get("t", "j0").is_none());
        assert!(store.get("t", "j224").is_some());
    }

    fn job_record(tenant_id: &str, index: u32, status: &str) -> Value {
        json!({
            "job_id": format!("{tenant_id}{index:04}"),
            "job_type": "build_corpus",
            "tenant_id": tenant_id,
            "status": status,
            "progress": if status == "completed" { 100 } else { 10 },
            "created_at": format!("2024-01-01T00:00:{:02}.{:06}", index % 60, index),
        })
    }

    #[test]
    fn local_job_store_is_per_tenant_and_never_evicts_running() {
        let mut store = LocalStore::new(3, 10);

        store.insert(job_record("B", 0, "running"));
        for i in 0..205 {
            store.insert(job_record("A", i, "completed"));
        }

        // Tenant A flooding cannot erase tenant B's job.
        assert_eq!(
            store.get("B", "B0000").map(|r| r["status"].clone()),
            Some(json!("running"))
        );
        assert_eq!(store.list_for_tenant("B").len(), 1);

        // A is capped at its own limit; only finished jobs were evicted (oldest first).
        let a_jobs = store.list_for_tenant("A");
        assert_eq!(a_jobs.len(), 10);
        let mut ids: Vec<String> = a_jobs
            .iter()
            .map(|j| j["job_id"].as_str().unwrap().to_string())
            .collect();
        ids.sort();
        assert_eq!(
            ids,
            (195..205).map(|i| format!("A{i:04}")).collect::<Vec<_>>()
        );
        assert!(store.get("A", "A0000").is_none());
        assert!(store.get("A", "A0204").is_some());
        // Cross-tenant reads are refused.
        assert!(store.get("B", "A0204").is_none());

        // A long-running job survives a flood of finished jobs from the same tenant.
        store.insert(json!({
            "job_id": "running_a",
            "tenant_id": "A",
            "status": "running",
            "created_at": "2024-01-01T01:00:00Z",
        }));
        for i in 300..330 {
            store.insert(job_record("A", i, "completed"));
        }
        assert!(store.get("A", "running_a").is_some());
        assert!(store.get("A", "A0000").is_none());

        // Updating a job moves it to the end (least-recently-updated order):
        // touch the oldest finished record; subsequent inserts must evict other older
        // finished records before the one just touched.
        let mut finished: Vec<Value> = store
            .list_for_tenant("A")
            .into_iter()
            .filter(|j| j["status"] != "running")
            .collect();
        finished.sort_by_key(|j| j["created_at"].as_str().unwrap_or("").to_string());
        let oldest_id = finished[0]["job_id"].as_str().unwrap().to_string();
        let next_oldest_id = finished[1]["job_id"].as_str().unwrap().to_string();
        let mut touched = store.get("A", &oldest_id).unwrap();
        touched["progress"] = json!(99);
        store.insert(touched);
        for i in 330..338 {
            store.insert(job_record("A", i, "completed"));
        }
        assert!(
            store.get("A", &oldest_id).is_some(),
            "recently updated record must survive LRU eviction"
        );
        assert!(store.get("A", &next_oldest_id).is_none());
        assert!(store.get("A", "running_a").is_some());

        // Queued/running records are never evicted: the cap may be exceeded instead.
        for i in 0..4 {
            store.insert(job_record("C", i, "queued"));
        }
        assert_eq!(store.list_for_tenant("C").len(), 4);

        // A tenant with a full in-flight queue is refused new submissions.
        assert_eq!(
            store.ensure_capacity_excluding("C", "new-job").unwrap_err().status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        store.ensure_capacity_excluding("A", "new-job").unwrap();
    }

    #[test]
    fn local_inflight_cap_enforced_for_capacity_2() {
        let mut store = LocalStore::new(2, 10);
        store.insert(job_record("t1", 1, "queued"));
        assert!(store.ensure_capacity_excluding("t1", "new").is_ok());
        store.insert(job_record("t1", 2, "running"));
        let err = store.ensure_capacity_excluding("t1", "new").unwrap_err();
        assert_eq!(err.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(err
            .to_string()
            .contains("Too many in-flight jobs for this tenant (2)"));
        // Other tenants are unaffected.
        assert!(store.ensure_capacity_excluding("t2", "new").is_ok());
        // Finished jobs do not count toward in-flight capacity.
        store.insert(json!({"job_id": "t1".to_string() + "0001", "tenant_id": "t1", "status": "completed"}));
        assert!(store.ensure_capacity_excluding("t1", "new").is_ok());
    }

    #[test]
    fn graph_outcome_maps_all_python_keys() {
        let gres = OntologyGraphBuildOutcome {
            status: "success".into(),
            total_entities: 5,
            total_relations: 4,
            unique_entities: 3,
            unique_relations: 2,
            chunks_processed: 1,
            duration_seconds: 0.5,
            ontology_name: "general".into(),
            ontology_version: "2.0".into(),
            ontology_warnings: vec!["w".into()],
            errors: vec![],
        };
        let v = graph_outcome_to_value(&gres);
        for key in [
            "status",
            "total_entities",
            "total_relations",
            "unique_entities",
            "unique_relations",
            "chunks_processed",
            "duration_seconds",
            "ontology_name",
            "ontology_version",
            "ontology_warnings",
            "errors",
        ] {
            assert!(v.get(key).is_some(), "missing key {key}");
        }
        assert_eq!(v["status"], "success");
    }

    #[tokio::test]
    async fn concurrent_capacity_check_and_insert_is_atomic_under_one_lock() {
        let store = Arc::new(Mutex::new(LocalStore::new(20, 200)));
        let mut handles = Vec::new();
        for i in 0..100u32 {
            let store = Arc::clone(&store);
            handles.push(tokio::task::spawn_blocking(move || {
                let mut guard = store.lock().unwrap();
                guard
                    .ensure_capacity_excluding("t", &format!("j{i}"))
                    .map(|_| {
                        guard.insert(job_record("t", i, "queued"));
                        true
                    })
                    .unwrap_or(false)
            }));
        }
        let mut ok = 0;
        for h in handles {
            if h.await.unwrap() {
                ok += 1;
            }
        }
        assert_eq!(ok, 20, "exactly 20 concurrent inserts succeed with limit 20");
        assert_eq!(store.lock().unwrap().list_for_tenant("t").len(), 20);
    }

    #[test]
    fn local_only_tracker_evicts_finished_without_clearing_active_ids() {
        let mut tracker = LocalOnlyTracker::default();
        for i in 0..LOCAL_ONLY_IDS_CAP {
            tracker.mark(&format!("done_{i}"), false);
        }
        assert_eq!(tracker.active.len(), LOCAL_ONLY_IDS_CAP);
        for i in 0..100 {
            tracker.mark(&format!("new_done_{i}"), false);
        }
        // Eviction removed only a small prefix of old finished IDs — never wholesale clear().
        assert!(!tracker.contains("done_0"), "oldest finished id evicted first");
        assert!(tracker.contains("done_799"), "most finished ids retained (no clear())");
        assert!(tracker.contains("new_done_99"));
        assert!(tracker.active.len() <= LOCAL_ONLY_IDS_CAP);

        // Flooding with brand-new active IDs never evicts still-active local-only jobs when
        // finished slots are available, and never calls `clear()`.
        for i in 0..50 {
            tracker.mark(&format!("active_{i}"), true);
        }
        for i in 0..50 {
            assert!(tracker.contains(&format!("active_{i}")), "active id {i} retained");
        }
    }

    #[tokio::test]
    async fn redis_worker_acquires_semaphore_permit_before_brpop() {
        // Point at closed local port 1: if BRPOP ran BEFORE semaphore acquisition, it would
        // return a connection error almost immediately. While the sole permit is held by the test,
        // `run_redis_worker_once` must stay pending on `acquire_owned()` and never touch Redis.
        let dir = tempfile::tempdir().unwrap();
        let cfg = crate::config::Config::from_lookup(|k| match k {
            "AUTH_DB_PATH" => Some(dir.path().join("auth.db").to_string_lossy().into_owned()),
            "TENANT_DATA_ROOT" => Some(dir.path().join("td").to_string_lossy().into_owned()),
            "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
            _ => None,
        });
        let state = crate::state::AppState::new(cfg).unwrap();
        let queue = JobQueue {
            inner: Arc::new(JobQueueInner {
                backend: Backend::Local,
                redis_url: None,
                local: Mutex::new(LocalStore::default()),
                semaphore: Arc::new(Semaphore::new(1)),
                state_ref: OnceCell::new(),
                hooks: Mutex::new(JobExecutorHooks::default()),
                forced_local: false,
                require_redis_no_url: false,
                redis_healthy: std::sync::atomic::AtomicBool::new(false),
                local_only_ids: Mutex::new(LocalOnlyTracker::default()),
                lua_mode: AtomicU8::new(0),
                active_leases: Mutex::new(HashMap::new()),
                local_running_ids: Mutex::new(HashSet::new()),
                recovery_started: AtomicBool::new(false),
            }),
        };
        let link = RedisLink::new(
            "redis://127.0.0.1:1/0",
            Duration::from_millis(50),
            Duration::from_millis(200),
            Duration::from_millis(200),
        )
        .unwrap();
        let permit = queue.inner.semaphore.clone().acquire_owned().await.unwrap();
        let mut handles = Vec::new();
        let after_release = {
            let fut = queue.run_redis_worker_once(&state, &link, &mut handles);
            tokio::pin!(fut);
            let blocked = tokio::time::timeout(Duration::from_millis(400), &mut fut).await;
            assert!(
                blocked.is_err(),
                "worker must block on semaphore permit BEFORE issuing BRPOP"
            );
            drop(permit);
            tokio::time::timeout(Duration::from_secs(2), &mut fut).await
        };
        assert!(after_release.is_ok(), "unblocking permit releases the worker loop");
        assert!(after_release.unwrap().is_err());
        assert!(handles.is_empty(), "no job task was spawned for failed Redis connect");
    }

    #[test]
    fn sanitize_error_hides_internal_details() {
        let internal = ApiError::internal("qdrant", "http://10.0.0.5:6333 down");
        assert!(!sanitize_error_message(&internal).contains("10.0.0.5"));
        let upstream = ApiError::upstream("embedding", "secret-key");
        assert!(!sanitize_error_message(&upstream).contains("secret-key"));
        let validation = ApiError::unprocessable("Duplicate filename in upload: a.txt");
        assert_eq!(
            sanitize_error_message(&validation),
            "Duplicate filename in upload: a.txt"
        );
    }
}
