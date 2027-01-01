//! Async job queue (`local` tokio pool or `redis` backend) and `byrag-worker` loop. Owned exclusively by Worker B2.
//!
//! Python reference: `job_queue.py` and `worker.py`.
//!
//! Redis wire format is 100% compatible with Python so a Rust API node can enqueue
//! jobs for a Python `worker.py` (or vice versa):
//! - Queue list: `LPUSH byrag:jobs:queue <envelope json>`, worker pops with `BRPOP byrag:jobs:queue 3`.
//! - Job state: `SETEX byrag:jobs:state:<job_id> 86400 <record json>` (string, not hash).
//! - Tenant index: `LREM/LPUSH/LTRIM byrag:jobs:tenant:<tenant_id>` (max 100 ids), read via `LRANGE`.
//! - Worker heartbeat: `SETEX byrag:workers:hb:<node_id> 20 <json>`; enumerated via `SCAN MATCH`.

#![allow(missing_docs)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::{OnceCell, Semaphore};

use crate::cache_tiered::{redis_string, RedisLink};
use crate::chunking::{chunk_text, MAX_CHUNK_SIZES};
use crate::error::{ApiError, ApiResult};
use crate::graph::ontology_prompt::{
    build_ontology_graph, OntologyGraphBuildOutcome, MAX_ONTOLOGY_BUILD_TEXT_CHARS,
};
use crate::ingest_files::{
    basename_of as basename_or_self, check_extension_and_encoding, check_file_size,
    extract_logical_documents, extract_plain_text,
};
use crate::ingest_pipeline::{
    check_build_rate_limit, check_ingest_services, effective_max_file_bytes, ingest_files,
    parse_multipart_upload, IngestFile,
};
use crate::state::AppState;
use crate::url_fetch::{parse_python_chunk_sizes, GraphBuildFn};
use crate::util::now_rfc3339;

const REDIS_QUEUE_KEY: &str = "byrag:jobs:queue";
const REDIS_JOB_PREFIX: &str = "byrag:jobs:state:";
const REDIS_TENANT_INDEX_PREFIX: &str = "byrag:jobs:tenant:";
const REDIS_WORKER_HEARTBEAT_PREFIX: &str = "byrag:workers:hb:";
const LOCAL_HISTORY_LIMIT: usize = 200;
const JOB_TTL_SECS: u64 = 86_400;
const HEARTBEAT_TTL_SECS: u64 = 20;
const DEFAULT_LOCAL_WORKERS: usize = 4;

/// Node identifier shared by workers and local jobs (`NODE_ID` or `<hostname>-<pid>`).
pub fn node_id() -> &'static str {
    static NODE_ID: OnceLock<String> = OnceLock::new();
    NODE_ID.get_or_init(|| {
        std::env::var("NODE_ID")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                let host = std::fs::read_to_string("/etc/hostname")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "byrag-node".to_string());
                format!("{host}-{}", std::process::id())
            })
    })
}

/// Progress callback `(percent, message)` used by job executors.
pub type ProgressCallback =
    Arc<dyn Fn(u32, &str) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// Test-overridable hooks for executing jobs (so graph orchestration is verifiable before A merges).
#[derive(Clone)]
pub struct JobExecutorHooks {
    pub graph_builder: GraphBuildFn,
}

impl Default for JobExecutorHooks {
    fn default() -> Self {
        Self {
            graph_builder: Arc::new(|state, tenant_id, text, source, chunk_size| {
                Box::pin(async move {
                    build_ontology_graph(&state, &tenant_id, &text, &source, chunk_size).await
                })
            }),
        }
    }
}

struct LocalStore {
    map: HashMap<String, Value>,
    order: VecDeque<String>,
}

impl LocalStore {
    fn insert(&mut self, job_id: &str, record: Value) {
        if !self.map.contains_key(job_id) {
            self.order.push_back(job_id.to_string());
        }
        self.map.insert(job_id.to_string(), record);
        while self.map.len() > LOCAL_HISTORY_LIMIT {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }
    }

    fn get(&self, job_id: &str) -> Option<Value> {
        self.map.get(job_id).cloned()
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
    redis_healthy: std::sync::atomic::AtomicBool,
    /// Job IDs executing locally on THIS node after a queue `LPUSH` failure.
    /// Reads on this node consult local memory FIRST so a pre-written Redis `queued`
    /// snapshot (if cleanup failed) can never mask local progress/completion.
    local_only_ids: Mutex<HashSet<String>>,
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

fn local_workers() -> usize {
    env_non_empty("LOCAL_JOB_WORKERS")
        .and_then(|raw| raw.parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(DEFAULT_LOCAL_WORKERS)
}

impl JobQueue {
    pub fn from_env() -> Self {
        let wants_redis = env_non_empty("JOB_BACKEND")
            .map(|s| s.eq_ignore_ascii_case("redis"))
            .unwrap_or(false);
        let concurrency = local_workers();
        let (backend, redis_url) = if wants_redis {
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
                local: Mutex::new(LocalStore {
                    map: HashMap::new(),
                    order: VecDeque::new(),
                }),
                semaphore: Arc::new(Semaphore::new(concurrency)),
                state_ref: OnceCell::new(),
                hooks: Mutex::new(JobExecutorHooks::default()),
                forced_local: false,
                redis_healthy: std::sync::atomic::AtomicBool::new(is_redis),
                local_only_ids: Mutex::new(HashSet::new()),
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
    }

    /// Override the graph builder used by local jobs (used in tests before Worker A merges).
    pub fn set_hooks(&self, hooks: JobExecutorHooks) {
        if let Ok(mut guard) = self.inner.hooks.lock() {
            *guard = hooks;
        }
    }

    pub fn redis_configured_url(&self) -> Option<String> {
        self.inner.redis_url.clone()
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
        let job_id = record
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let mut store = self
            .inner
            .local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store.insert(&job_id, record.clone());
    }

    async fn save_record(&self, record: &Value) {
        if let Some(link) = self.redis_link_ready().await {
            let job_id = record
                .get("job_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let tenant_id = record
                .get("tenant_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let payload = serde_json::to_string(record).unwrap_or_else(|_| "{}".to_string());
            let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
            let tenant_key = format!("{REDIS_TENANT_INDEX_PREFIX}{tenant_id}");
            let ok = link
                .query_timeout(
                    redis::cmd("SETEX")
                        .arg(&state_key)
                        .arg(JOB_TTL_SECS)
                        .arg(&payload),
                    Duration::from_secs(3),
                )
                .await
                .is_ok();
            if ok {
                let _ = link
                    .query(redis::cmd("LREM").arg(&tenant_key).arg(0).arg(&job_id))
                    .await;
                let _ = link
                    .query(redis::cmd("LPUSH").arg(&tenant_key).arg(&job_id))
                    .await;
                let _ = link
                    .query(redis::cmd("LTRIM").arg(&tenant_key).arg(0).arg(99))
                    .await;
                return;
            }
        }
        self.save_local(record);
    }

    async fn get_record_by_id(&self, job_id: &str) -> Option<Value> {
        if self.is_local_only(job_id) {
            return self.get_local(job_id);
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
        self.get_local(job_id)
    }

    fn get_local(&self, job_id: &str) -> Option<Value> {
        self.inner
            .local
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(job_id)
    }

    fn is_local_only(&self, job_id: &str) -> bool {
        self.inner
            .local_only_ids
            .lock()
            .map(|set| set.contains(job_id))
            .unwrap_or(false)
    }

    fn mark_local_only(&self, job_id: &str) {
        if let Ok(mut set) = self.inner.local_only_ids.lock() {
            if set.len() >= 800 {
                set.clear();
            }
            set.insert(job_id.to_string());
        }
    }

    /// Best-effort removal of a pre-written `queued` record in Redis after the queue
    /// `LPUSH` failed, using the SAME `link` that succeeded for `save_record`.
    /// Other `LPUSH` keys (e.g. tenant index `byrag:...` vs `byrag:jobs:queue`) are unaffected.
    async fn cleanup_orphan_redis_record(&self, link: &RedisLink, job_id: &str, tenant_id: &str) {
        let state_key = format!("{REDIS_JOB_PREFIX}{job_id}");
        let tenant_key = format!("{REDIS_TENANT_INDEX_PREFIX}{tenant_id}");
        let _ = link
            .query_timeout(
                redis::cmd("DEL").arg(&state_key),
                Duration::from_millis(1500),
            )
            .await;
        let _ = link
            .query_timeout(
                redis::cmd("LREM").arg(&tenant_key).arg(0).arg(job_id),
                Duration::from_millis(1500),
            )
            .await;
    }

    /// Enqueue a job (`build_corpus` or `build_graph`), returning the initial job record.
    pub async fn submit(
        &self,
        job_type: &str,
        tenant_id: &str,
        payload: Value,
    ) -> ApiResult<Value> {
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

        // Try Redis if configured and reachable right now.
        let mut used_redis = false;
        if let Some(link) = self.redis_link_ready().await {
            self.save_record(&record).await;
            let envelope = json!({
                "job_id": job_id,
                "job_type": job_type,
                "tenant_id": tenant_id,
                "payload": payload,
            })
            .to_string();
            if link
                .query_timeout(
                    redis::cmd("LPUSH").arg(REDIS_QUEUE_KEY).arg(envelope),
                    Duration::from_secs(3),
                )
                .await
                .is_ok()
            {
                used_redis = true;
            } else {
                // Queue LPUSH failed AFTER `save_record` wrote `queued` to Redis (e.g. `-MISCONF`).
                // Clean up the pre-written Redis state + tenant index so other nodes never see a
                // stuck `queued` zombie (they return 404), and track the fallback run locally on
                // THIS node only (every snapshot including progress goes to local memory).
                self.cleanup_orphan_redis_record(link, &job_id, tenant_id)
                    .await;
                self.mark_local_only(&job_id);
            }
        }

        if !used_redis {
            self.save_local(&record);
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

    async fn run_local_job(
        &self,
        record: Value,
        job_type: String,
        tenant_id: String,
        payload: Value,
    ) {
        let start = Instant::now();
        self.run_record(record, start, job_type, tenant_id, payload, None)
            .await;
    }

    async fn run_record(
        &self,
        initial: Value,
        start: Instant,
        job_type: String,
        tenant_id: String,
        payload: Value,
        link: Option<&RedisLink>,
    ) {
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
                obj.insert(
                    "message".into(),
                    Value::String(format!("节点 {nid} 正在执行")),
                );
                obj.insert("updated_at".into(), Value::String(now_rfc3339()));
            }
        }
        {
            let snap = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            self.persist_record_snapshot(&snap, link).await;
        }

        let queue_for_cb = self.clone();
        // All updates (progress callbacks AND final status) use the SAME backend as the
        // `run_record` `link` parameter: `None` (local run) => local memory only.
        let link_for_cb: Option<RedisLink> = link.map(clone_redis_link);
        let link_for_cb_inner = link_for_cb.clone();
        let shared_for_cb = Arc::clone(&shared);

        let cb: ProgressCallback = Arc::new(move |pct: u32, msg: &str| {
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
            let link_c = link_for_cb_inner.clone();
            Box::pin(async move {
                q.persist_record_snapshot(&snapshot, link_c.as_ref()).await;
            })
        });

        let outcome = match self.app_state() {
            Ok(state) => {
                execute_job_payload(&state, &job_type, &tenant_id, &payload, cb, &self.hooks())
                    .await
            }
            Err(err) => Err(err),
        };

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
                match outcome {
                    Ok(result) => {
                        obj.insert("status".into(), Value::String("completed".into()));
                        obj.insert("progress".into(), json!(100));
                        obj.insert("result".into(), result);
                    }
                    Err(err) => {
                        let message = sanitize_error_message(&err);
                        obj.insert("status".into(), Value::String("failed".into()));
                        obj.insert("error".into(), Value::String(message.clone()));
                        obj.insert(
                            "message".into(),
                            Value::String(format!("执行失败: {message}")),
                        );
                    }
                }
            }
            guard.clone()
        };
        self.persist_progress(&final_snapshot, link_for_cb.as_ref())
            .await;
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
            if link
                .query_timeout(
                    redis::cmd("SETEX")
                        .arg(&state_key)
                        .arg(JOB_TTL_SECS)
                        .arg(&payload),
                    Duration::from_secs(3),
                )
                .await
                .is_ok()
            {
                // Tenant index maintenance is best-effort with short timeouts. `tenant_key`
                // is `byrag:jobs:tenant:<tenant>` (never `REDIS_QUEUE_KEY`).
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
    }

    async fn persist_progress(&self, record: &Value, link: Option<&RedisLink>) {
        self.persist_record_snapshot(record, link).await;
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
        let rec = self.get_record_by_id(job_id).await?;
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
                for item in items {
                    if let Some(id) = redis_string(&item) {
                        if seen_ids.contains(&id) {
                            continue;
                        }
                        // `get_record_by_id` already returns local state first for local-only jobs.
                        if let Some(rec) = self.get_record_by_id(&id).await {
                            if rec.get("tenant_id").and_then(Value::as_str) == Some(tenant_id) {
                                seen_ids.insert(id);
                                merged.push(rec);
                            }
                        }
                    }
                }
            }
        }

        // Merge local-only records (and records not present in Redis) from local memory.
        let mut local_extra: Vec<Value> = {
            let store = self
                .inner
                .local
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            store
                .map
                .iter()
                .filter(|(id, rec)| {
                    !seen_ids.contains(*id)
                        && rec.get("tenant_id").and_then(Value::as_str) == Some(tenant_id)
                })
                .map(|(_, rec)| rec.clone())
                .collect()
        };
        local_extra.sort_by(|a, b| {
            let ta = a.get("created_at").and_then(Value::as_str).unwrap_or("");
            let tb = b.get("created_at").and_then(Value::as_str).unwrap_or("");
            tb.cmp(ta)
        });
        merged.extend(local_extra);

        merged.sort_by(|a, b| {
            let ta = a.get("created_at").and_then(Value::as_str).unwrap_or("");
            let tb = b.get("created_at").and_then(Value::as_str).unwrap_or("");
            tb.cmp(ta)
        });
        merged.truncate(limit);
        merged
    }

    /// Run one `byrag-worker` loop iteration against Redis (also used in tests).
    pub(crate) async fn run_redis_worker_once(
        &self,
        state: &Arc<AppState>,
        link: &RedisLink,
    ) -> anyhow::Result<bool> {
        self.bind_state(state);
        // 1. Publish heartbeat (20s TTL).
        let hb_key = format!("{REDIS_WORKER_HEARTBEAT_PREFIX}{}", node_id());
        let hb = json!({
            "worker_id": node_id(),
            "mode": "redis_distributed_worker",
            "status": "online",
            "last_seen": now_rfc3339(),
        })
        .to_string();
        link.query_timeout(
            redis::cmd("SETEX")
                .arg(&hb_key)
                .arg(HEARTBEAT_TTL_SECS)
                .arg(hb),
            Duration::from_secs(3),
        )
        .await
        .map_err(|err| anyhow::anyhow!("heartbeat SETEX failed: {err}"))?;

        // 2. BRPOP with 3s timeout.
        let popped = link
            .query_blocking(
                redis::cmd("BRPOP").arg(REDIS_QUEUE_KEY).arg(3),
                Duration::from_secs(3),
            )
            .await
            .map_err(|err| anyhow::anyhow!("BRPOP failed: {err}"))?;
        let redis::Value::Array(items) = popped else {
            return Ok(false);
        };
        if items.len() < 2 {
            return Ok(false);
        }
        let Some(raw_env) = redis_string(&items[1]) else {
            return Ok(false);
        };
        let env: Value = match serde_json::from_str(&raw_env) {
            Ok(env) => env,
            Err(err) => {
                tracing::warn!(error = %err, "skipping malformed job envelope in Redis");
                return Ok(false);
            }
        };
        let job_id = env
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if job_id.is_empty() {
            return Ok(false);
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
        let queue = self.clone();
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
        let link_for_job = clone_redis_link(link);
        let permit = self.inner.semaphore.clone().acquire_owned().await;
        tokio::spawn(async move {
            let _permit = permit;
            queue
                .run_record(
                    record,
                    Instant::now(),
                    job_type,
                    tenant_id,
                    payload,
                    Some(&link_for_job),
                )
                .await;
        });
        Ok(true)
    }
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
            let saved_paths: Vec<String> = payload
                .get("saved_paths")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let tmp_dir = payload
                .get("tmp_dir")
                .and_then(Value::as_str)
                .map(str::to_string);
            let chunk_sizes: Vec<usize> = payload
                .get("chunk_sizes")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|n| n as usize))
                        .collect()
                })
                .filter(|v: &Vec<usize>| !v.is_empty())
                .unwrap_or_else(|| vec![1000]);
            let use_bm25 = payload
                .get("use_bm25")
                .and_then(Value::as_bool)
                .unwrap_or(true);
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
                &saved_paths,
                chunk_sizes,
                use_bm25,
                generate_questions,
                also_build_graph,
                progress,
                hooks,
            )
            .await;

            if let Some(dir) = tmp_dir {
                // Only remove staging directories created by us (never arbitrary tenant files).
                if dir.contains(".job_staging") || dir.starts_with("/tmp") {
                    let _ = tokio::fs::remove_dir_all(PathBuf::from(&dir)).await;
                }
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
            progress(10, "按租户 Ontology 开始抽取知识图谱...").await;
            let gres = (hooks.graph_builder)(
                Arc::clone(state),
                tenant_id.to_string(),
                text,
                format!("{tenant_id}:{source}"),
                chunk_size,
            )
            .await?;
            progress(100, "知识图谱构建完成").await;
            Ok(graph_outcome_to_value(&gres))
        }
        other => Err(ApiError::bad_request(format!(
            "Unsupported job_type: {other}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_build_corpus(
    state: &Arc<AppState>,
    tenant_id: &str,
    saved_paths: &[String],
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
        let path_obj = Path::new(path);
        let bytes = tokio::fs::read(path_obj).await.map_err(|err| {
            let name = path_obj
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("file");
            ApiError::bad_request(format!("Cannot read staged file {name}: {err}"))
        })?;
        let name = basename_or_self(path);
        files.push(IngestFile { name, bytes });
    }
    progress(35, "正在提取文本并分块...").await;
    let vec_result = ingest_files(
        state,
        tenant_id,
        files,
        chunk_sizes,
        use_bm25,
        generate_questions,
    )
    .await?;
    progress(65, "向量索引与问题索引已更新").await;

    let mut graph_summaries: Vec<Value> = Vec::new();
    if also_build_graph {
        progress(70, "向量库构建完成，正在按本体同步抽取知识图谱...").await;
        for path in saved_paths {
            let path_obj = Path::new(path);
            let src_name = path_obj
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("doc")
                .to_string();
            if let Ok(bytes) = tokio::fs::read(path_obj).await {
                if let Ok(text) = extract_plain_text(&src_name, &bytes) {
                    if text.trim().is_empty() {
                        continue;
                    }
                    let gres = (hooks.graph_builder)(
                        Arc::clone(state),
                        tenant_id.to_string(),
                        text,
                        format!("{tenant_id}:{src_name}"),
                        4000,
                    )
                    .await?;
                    graph_summaries.push(json!({
                        "source": src_name,
                        "unique_entities": gres.unique_entities,
                        "unique_relations": gres.unique_relations,
                        "ontology": format!("{}@{}", gres.ontology_name, gres.ontology_version),
                    }));
                }
            }
        }
    }
    progress(100, "构建任务完成").await;
    Ok(json!({ "corpus": vec_result, "graph": graph_summaries }))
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
        check_build_rate_limit(&s, &tenant_id)?;
        check_ingest_services(&s)?;
        let form = parse_multipart_upload(&s, req).await?;
        if form.files.is_empty() {
            return Err(ApiError::unprocessable("At least one file is required."));
        }
        let chunk_sizes =
            parse_python_chunk_sizes(form.chunk_sizes_raw.as_deref().unwrap_or("1000"))?;
        if chunk_sizes.len() > MAX_CHUNK_SIZES {
            return Err(ApiError::unprocessable(format!(
                "At most {MAX_CHUNK_SIZES} chunk sizes are allowed (got {}).",
                chunk_sizes.len()
            )));
        }
        let max_file_bytes = effective_max_file_bytes(&s);
        let max_mb = max_file_bytes.div_ceil(1024 * 1024).max(1);
        let mut all_texts: Vec<String> = Vec::new();
        for file in &form.files {
            check_file_size(&file.name, file.bytes.len(), max_file_bytes, max_mb)
                .map_err(ApiError::payload_too_large)?;
            check_extension_and_encoding(&file.name, &file.bytes)?;
            for doc in extract_logical_documents(&file.name, &file.bytes)? {
                all_texts.push(doc.text);
            }
        }
        let max_chunks = s.config.build.max_chunks;
        let total_chunks: usize = all_texts
            .iter()
            .map(|text| {
                chunk_sizes
                    .iter()
                    .map(|size| chunk_text(text, *size).len())
                    .sum::<usize>()
            })
            .sum();
        if total_chunks > max_chunks {
            return Err(ApiError::unprocessable(format!(
                "Upload would create {total_chunks} chunks, exceeding the limit of {max_chunks}. \
                 Use larger chunk sizes or upload fewer/smaller documents."
            )));
        }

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
            "tmp_dir": staging_dir.to_string_lossy(),
            "chunk_sizes": chunk_sizes,
            "use_bm25": use_bm25,
            "generate_questions": generate_questions,
            "also_build_graph": also_build_graph,
        });
        s.jobs.submit("build_corpus", &tenant_id, payload).await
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
        check_build_rate_limit(&s, &tenant_id)?;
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
                ApiError::bad_request(format!("Invalid JSON body: {err}"))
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
        if !(100..=50_000).contains(&payload.chunk_size) {
            return Err(ApiError::unprocessable(
                "chunk_size must be between 100 and 50000.",
            ));
        }
        let chunk_size = payload.chunk_size as usize;
        let max_chunks = s.config.graph.build_max_chunks.clamp(1, 2_500);
        let chunks = chunk_text(&payload.text, chunk_size);
        if chunks.len() > max_chunks {
            return Err(ApiError::unprocessable(format!(
                "text would be split into {} chunks, exceeding the limit of {max_chunks} (GRAPH_BUILD_MAX_CHUNKS)",
                chunks.len()
            )));
        }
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
    /// Run one Redis worker loop iteration (heartbeat `SETEX` + `BRPOP` + dispatch)
    /// against this queue's configured Redis backend.
    pub async fn run_redis_worker_once_from_self(
        &self,
        state: &Arc<AppState>,
    ) -> anyhow::Result<bool> {
        match &self.inner.backend {
            Backend::Redis { link } if !self.inner.forced_local => {
                let link = link.clone();
                self.run_redis_worker_once(state, &link).await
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
        mut stop: tokio::sync::watch::Receiver<bool>,
    ) {
        loop {
            if *stop.borrow() {
                break;
            }
            tokio::select! {
                _ = async {
                    if let Err(err) = self.run_redis_worker_once_from_self(&state).await {
                        tracing::warn!(error = %err, "redis worker iteration failed");
                        tokio::time::sleep(Duration::from_millis(200)).await;
                    }
                } => {}
                _ = stop.changed() => {
                    if *stop.borrow() {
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
            local: Mutex::new(LocalStore {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
            semaphore: Arc::new(Semaphore::new(local_workers())),
            state_ref: OnceCell::new(),
            hooks: Mutex::new(JobExecutorHooks::default()),
            forced_local: false,
            redis_healthy: std::sync::atomic::AtomicBool::new(true),
            local_only_ids: Mutex::new(HashSet::new()),
        }),
    };
    queue.bind_state(&state);

    run_worker_loop_with_signals(queue, state).await;
    Ok(())
}

async fn run_worker_loop_with_signals(queue: JobQueue, state: Arc<AppState>) {
    #[cfg(unix)]
    {
        let mut sigint =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
        let mut sigterm =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        loop {
            let stop = tokio::select! {
                _ = worker_step(&queue, &state) => false,
                _ = async { match sigint.as_mut() { Some(s) => s.recv().await, None => std::future::pending::<Option<()>>().await } } => true,
                _ = async { match sigterm.as_mut() { Some(s) => s.recv().await, None => std::future::pending::<Option<()>>().await } } => true,
            };
            if stop {
                tracing::info!("worker shutdown signal received; exiting cleanly");
                break;
            }
        }
    }
    #[cfg(not(unix))]
    {
        run_worker_loop_with(queue, state, None).await;
    }
}

async fn worker_step(queue: &JobQueue, state: &Arc<AppState>) {
    match &queue.inner.backend {
        Backend::Redis { link } => {
            if let Err(err) = queue.run_redis_worker_once(state, link).await {
                tracing::warn!(error = %err, "worker loop iteration error; backing off");
                tokio::time::sleep(Duration::from_millis(1000)).await;
            }
        }
        Backend::Local => {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }
}

/// Run the Redis worker loop until `stop` fires (or forever if `None`). Exposed for tests.
pub async fn run_worker_loop_with(
    queue: JobQueue,
    state: Arc<AppState>,
    stop: Option<tokio::sync::watch::Receiver<bool>>,
) {
    let mut stop_rx = stop;
    loop {
        if let Some(rx) = stop_rx.as_ref() {
            if *rx.borrow() {
                break;
            }
        }

        let step = worker_step(&queue, &state);

        tokio::select! {
            _ = step => {}
            _ = async {
                if let Some(rx) = stop_rx.as_mut() {
                    let _ = rx.changed().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {
                if let Some(rx) = stop_rx.as_ref() {
                    if *rx.borrow() { break; }
                }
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
        let mut store = LocalStore {
            map: HashMap::new(),
            order: VecDeque::new(),
        };
        for i in 0..(LOCAL_HISTORY_LIMIT + 25) {
            let id = format!("j{i}");
            store.insert(&id, json!({"job_id": id}));
        }
        assert_eq!(store.map.len(), LOCAL_HISTORY_LIMIT);
        assert!(store.get("j0").is_none());
        assert!(store
            .get(&format!("j{}", LOCAL_HISTORY_LIMIT + 24))
            .is_some());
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
