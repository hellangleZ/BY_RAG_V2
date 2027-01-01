//! L1 LRU + optional Redis L2 cache and corpus versions.
//! Owned by Worker B2. Public signatures below are FROZEN — `pipeline.rs` and `state.rs` call them.
//!
//! Python reference: `runtime_cache.py`.
//!
//! - Without `REDIS_URL` (or with a blank URL) both caches are pure in-process L1.
//! - With `REDIS_URL` set, `new(...)` picks it up automatically. Redis is contacted
//!   lazily with short connect/response timeouts and a failure cooldown so a Redis
//!   outage never hangs or fails a query (fail-open to L1).

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use redis::aio::MultiplexedConnection;
use redis::{AsyncConnectionConfig, Client};
use serde_json::Value;
use sha2::{Digest, Sha256};

const REDIS_RETRY_COOLDOWN_DEFAULT_SECS: f64 = 15.0;
const REDIS_RETRY_COOLDOWN_MAX_DEFAULT_SECS: f64 = 300.0;

fn env_f64_or(key: &str, default: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

/// PR #2 `_RedisConnector` exponential backoff:
/// `min(base * 2^(failures-1), max)` (defaults base=15s, max=300s).
pub(crate) fn redis_retry_cooldown_for_failures(failures: u32, base_secs: f64, max_secs: f64) -> Duration {
    if failures == 0 {
        return Duration::from_secs(0);
    }
    let exp = (failures - 1).min(20) as i32;
    let secs = (base_secs * 2_f64.powi(exp)).min(max_secs);
    Duration::from_secs_f64(secs.max(0.0))
}
const L2_READ_TTL_SECS: u64 = 120;
const EMBED_L2_READ_TTL_SECS: u64 = 1800;
const REDIS_CONNECT_TIMEOUT: Duration = Duration::from_millis(1200);
const REDIS_RESPONSE_TIMEOUT: Duration = Duration::from_millis(1200);
const EMBED_L1_DEFAULT_CAPACITY: usize = 2048;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn clean_url(url: Option<String>) -> Option<String> {
    url.map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Shared Redis connection holder for one Redis URL.
///
/// Uses `MultiplexedConnection` with explicit connect/response timeouts and zero
/// connect retries (so an unreachable port fails immediately), plus a cooldown
/// window after failures so callers never pay repeated connection timeouts.
pub(crate) struct RedisLink {
    inner: std::sync::Arc<RedisLinkInner>,
}

/// Maximum idle multiplexed connections retained in a [`RedisLink`] pool.
const REDIS_MAX_IDLE_CONNECTIONS: usize = 8;

struct RedisLinkInner {
    client: Client,
    /// Idle multiplexed connections available for exclusive checkout.
    ///
    /// The `Mutex` is held ONLY for `Vec::pop()` / `Vec::push()` (pure memory
    /// ops, microseconds) and NEVER across `.query_async().await` or TCP
    /// connect. Exclusive checkout means concurrent commands use distinct
    /// sockets (so a slow command never head-of-line blocks other commands),
    /// and dropping a timed-out handle closes its socket cleanly instead of
    /// leaving a late reply to be matched to an unrelated future command.
    idle: Mutex<Vec<MultiplexedConnection>>,
    last_failure: Mutex<Option<Instant>>,
    failures: Mutex<u32>,
    cooldown_base: f64,
    cooldown_max: f64,
    connect_timeout: Duration,
    response_timeout: Duration,
}

fn io_err(kind: std::io::ErrorKind, msg: &str) -> redis::RedisError {
    std::io::Error::new(kind, msg.to_string()).into()
}

impl Clone for RedisLink {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl RedisLink {
    pub(crate) fn new(
        url: &str,
        _cooldown_hint: Duration,
        connect_timeout: Duration,
        response_timeout: Duration,
    ) -> Option<Self> {
        let cooldown_base = env_f64_or("REDIS_RETRY_COOLDOWN_SECONDS", REDIS_RETRY_COOLDOWN_DEFAULT_SECS);
        let cooldown_max = env_f64_or("REDIS_RETRY_COOLDOWN_MAX_SECONDS", REDIS_RETRY_COOLDOWN_MAX_DEFAULT_SECS).max(cooldown_base);
        let client = Client::open(url).ok()?;
        Some(Self {
            inner: std::sync::Arc::new(RedisLinkInner {
                client,
                idle: Mutex::new(Vec::with_capacity(REDIS_MAX_IDLE_CONNECTIONS)),
                last_failure: Mutex::new(None),
                failures: Mutex::new(0),
                cooldown_base,
                cooldown_max,
                connect_timeout,
                response_timeout,
            }),
        })
    }

    pub(crate) fn current_cooldown(&self) -> Duration {
        let failures = *lock(&self.inner.failures);
        redis_retry_cooldown_for_failures(failures, self.inner.cooldown_base, self.inner.cooldown_max)
    }

    pub(crate) fn in_cooldown(&self) -> bool {
        let failures = *lock(&self.inner.failures);
        if failures == 0 {
            return false;
        }
        let cooldown = self.current_cooldown();
        lock(&self.inner.last_failure)
            .map(|at| at.elapsed() < cooldown)
            .unwrap_or(false)
    }

    pub(crate) fn record_failure(&self) {
        *lock(&self.inner.last_failure) = Some(Instant::now());
        let mut failures = lock(&self.inner.failures);
        *failures = failures.saturating_add(1).min(64);
    }

    pub(crate) fn clear_failure(&self) {
        *lock(&self.inner.last_failure) = None;
        *lock(&self.inner.failures) = 0;
    }

    async fn new_connection(
        &self,
        response_timeout: Duration,
    ) -> Result<MultiplexedConnection, redis::RedisError> {
        let cfg = AsyncConnectionConfig::new()
            .set_connection_timeout(self.inner.connect_timeout)
            .set_response_timeout(response_timeout);
        match self
            .inner
            .client
            .get_multiplexed_async_connection_with_config(&cfg)
            .await
        {
            Ok(conn) => {
                self.clear_failure();
                Ok(conn)
            }
            Err(err) => {
                self.record_failure();
                Err(err)
            }
        }
    }

    /// Run a command with a fresh non-shared connection for blocking commands (`BRPOP`).
    pub(crate) async fn query_blocking(
        &self,
        cmd: &redis::Cmd,
        wait: Duration,
    ) -> Result<redis::Value, redis::RedisError> {
        if self.in_cooldown() {
            return Err(io_err(
                std::io::ErrorKind::ConnectionRefused,
                "Redis temporarily unavailable (cooldown)",
            ));
        }
        let mut conn = self
            .new_connection(wait + Duration::from_millis(1000))
            .await?;
        match tokio::time::timeout(
            wait + Duration::from_millis(1000),
            cmd.query_async::<redis::Value>(&mut conn),
        )
        .await
        {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(err)) => Err(err),
            Err(_) => Err(io_err(
                std::io::ErrorKind::TimedOut,
                "blocking command timed out",
            )),
        }
    }

    /// Check out an idle multiplexed connection (or open a fresh one outside any
    /// lock when none are idle).
    async fn checkout(&self) -> Result<MultiplexedConnection, redis::RedisError> {
        if let Some(conn) = lock(&self.inner.idle).pop() {
            return Ok(conn);
        }
        self.new_connection(self.inner.response_timeout).await
    }

    /// Return a healthy connection to the bounded idle pool.
    fn checkin(&self, conn: MultiplexedConnection) {
        let mut idle = lock(&self.inner.idle);
        if idle.len() < REDIS_MAX_IDLE_CONNECTIONS {
            idle.push(conn);
        }
    }

    /// Run a command on a pooled multiplexed connection with an overall timeout.
    pub(crate) async fn query_timeout(
        &self,
        cmd: &redis::Cmd,
        wait: Duration,
    ) -> Result<redis::Value, redis::RedisError> {
        if self.in_cooldown() {
            return Err(io_err(
                std::io::ErrorKind::ConnectionRefused,
                "Redis temporarily unavailable (cooldown)",
            ));
        }
        let mut conn = self.checkout().await?;
        match tokio::time::timeout(wait, cmd.query_async::<redis::Value>(&mut conn)).await {
            Ok(Ok(value)) => {
                self.clear_failure();
                self.checkin(conn);
                Ok(value)
            }
            Err(_) => {
                // Drop our exclusive handle so the driver task and socket close,
                // guaranteeing a late reply can never desync another caller.
                drop(conn);
                self.record_failure();
                Err(io_err(
                    std::io::ErrorKind::TimedOut,
                    "redis command timed out",
                ))
            }
            Ok(Err(err)) => {
                if err.is_connection_dropped() || (err.is_io_error() && !err.is_timeout()) {
                    drop(conn);
                } else {
                    self.checkin(conn);
                }
                if err.is_connection_refusal() {
                    self.record_failure();
                }
                Err(err)
            }
        }
    }

    pub(crate) async fn query(&self, cmd: &redis::Cmd) -> Result<redis::Value, redis::RedisError> {
        self.query_timeout(cmd, self.inner.response_timeout).await
    }

    /// `PING` the server with an explicit timeout. Returns `true` when Redis answers.
    pub(crate) async fn ping(&self) -> bool {
        let cmd = redis::cmd("PING");
        let op = self.query(&cmd);
        matches!(
            tokio::time::timeout(self.inner.response_timeout + Duration::from_millis(300), op)
                .await,
            Ok(Ok(_))
        )
    }
}

pub(crate) fn redis_string(value: &redis::Value) -> Option<String> {
    match value {
        redis::Value::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        redis::Value::SimpleString(text) => Some(text.clone()),
        _ => None,
    }
}

struct LruEntry {
    expires_at: Option<Instant>,
    value: Value,
    seq: u64,
}

/// Bounded LRU map with per-entry TTL and hit/miss counters (port of `_L1Cache`).
///
/// Recency order is indexed by a monotonic sequence number in a `BTreeMap`, so
/// touch and eviction are `O(log N)` (never `VecDeque::retain` `O(N)` scans).
struct L1Store {
    max_size: usize,
    store: HashMap<String, LruEntry>,
    order: BTreeMap<u64, String>,
    next_seq: u64,
    hits: u64,
    misses: u64,
}

impl L1Store {
    fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            store: HashMap::new(),
            order: BTreeMap::new(),
            next_seq: 0,
            hits: 0,
            misses: 0,
        }
    }

    fn touch(&mut self, key: &str) {
        let Some(old_seq) = self.store.get(key).map(|entry| entry.seq) else {
            return;
        };
        self.order.remove(&old_seq);
        self.next_seq = self.next_seq.wrapping_add(1);
        let seq = self.next_seq;
        if let Some(entry) = self.store.get_mut(key) {
            entry.seq = seq;
        }
        self.order.insert(seq, key.to_string());
    }

    fn get(&mut self, key: &str) -> Option<Value> {
        let expired = self
            .store
            .get(key)
            .is_some_and(|entry| entry.expires_at.is_some_and(|at| Instant::now() > at));
        if expired {
            self.touch_remove(key);
        }
        match self.store.get(key) {
            Some(entry) => {
                let value = entry.value.clone();
                self.hits += 1;
                self.touch(key);
                Some(value)
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    fn touch_remove(&mut self, key: &str) {
        if let Some(removed) = self.store.remove(key) {
            self.order.remove(&removed.seq);
        }
    }

    fn set(&mut self, key: &str, value: Value, ttl: Duration) {
        let expires_at = if ttl.is_zero() {
            None
        } else {
            Some(Instant::now() + ttl)
        };
        let seq = self.store.get(key).map_or(0, |entry| entry.seq);
        self.store.insert(
            key.to_string(),
            LruEntry {
                expires_at,
                value,
                seq,
            },
        );
        self.touch(key);
        while self.store.len() > self.max_size {
            if let Some((_, oldest)) = self.order.pop_first() {
                self.store.remove(&oldest);
            } else {
                break;
            }
        }
    }

    fn invalidate_where(&mut self, keep: impl Fn(&str) -> bool) {
        self.store.retain(|key, _| keep(key));
        let live = &self.store;
        self.order.retain(|_, key| live.contains_key(key));
    }

    fn stats(&self) -> Value {
        let total = self.hits + self.misses;
        let hit_rate = if total > 0 {
            ((self.hits as f64 / total as f64) * 10_000.0).round() / 10_000.0
        } else {
            0.0
        };
        serde_json::json!({
            "size": self.store.len(),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
        })
    }
}

/// Two-tier (L1 in-process LRU + optional L2 Redis) query and embedding cache.
pub struct TieredCache {
    ttl: Duration,
    query_l1: Mutex<L1Store>,
    embed_l1: Mutex<L1Store>,
    redis: Option<RedisLink>,
    _root: PathBuf,
}

impl TieredCache {
    /// Construct from configured TTL/capacity and a local persistence dir; Redis enabled via `REDIS_URL` env.
    pub fn new(ttl: Duration, capacity: usize, root: PathBuf) -> Self {
        Self::with_redis(ttl, capacity, root, env_non_empty("REDIS_URL"))
    }

    /// Construct with an explicit Redis URL (used by hermetic tests).
    pub fn with_redis(
        ttl: Duration,
        capacity: usize,
        root: PathBuf,
        redis_url: Option<String>,
    ) -> Self {
        let query_max = env_non_empty("QUERY_CACHE_SIZE")
            .and_then(|raw| raw.parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(capacity.max(1));
        let embed_max = env_non_empty("EMBED_CACHE_SIZE")
            .and_then(|raw| raw.parse::<usize>().ok())
            .unwrap_or(EMBED_L1_DEFAULT_CAPACITY);
        let redis = clean_url(redis_url).and_then(|url| {
            RedisLink::new(
                &url,
                Duration::from_secs(15),
                REDIS_CONNECT_TIMEOUT,
                REDIS_RESPONSE_TIMEOUT,
            )
        });
        Self {
            ttl,
            query_l1: Mutex::new(L1Store::new(query_max)),
            embed_l1: Mutex::new(L1Store::new(embed_max)),
            redis,
            _root: root,
        }
    }

    /// `true` when the query cache TTL is non-zero.
    pub fn is_enabled(&self) -> bool {
        !self.ttl.is_zero()
    }

    /// Look up a query result by key (L1 first, then Redis L2 on miss).
    pub async fn get(&self, key: &str) -> Option<Value> {
        if !self.is_enabled() {
            return None;
        }
        if let Some(hit) = lock(&self.query_l1).get(key) {
            return Some(hit);
        }
        let redis = self.redis.as_ref()?;
        let raw = tokio::time::timeout(
            Duration::from_millis(1500),
            redis.query(redis::cmd("GET").arg(key)),
        )
        .await
        .ok()?
        .ok()?;
        let text = redis_string(&raw)?;
        if text.is_empty() {
            return None;
        }
        let parsed: Value = serde_json::from_str(&text).ok()?;
        lock(&self.query_l1).set(
            key,
            parsed.clone(),
            Duration::from_secs(L2_READ_TTL_SECS).min(self.ttl),
        );
        Some(parsed)
    }

    /// Store a query result in L1 (with configured TTL) and Redis L2 when configured.
    pub async fn insert(&self, key: String, body: Value) {
        if !self.is_enabled() {
            return;
        }
        lock(&self.query_l1).set(&key, body.clone(), self.ttl);
        let Some(redis) = self.redis.as_ref() else {
            return;
        };
        if redis.in_cooldown() {
            return;
        }
        let Ok(payload) = serde_json::to_string(&body) else {
            return;
        };
        let ttl_secs = self.ttl.as_secs().max(1);
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            redis.query(redis::cmd("SETEX").arg(&key).arg(ttl_secs).arg(payload)),
        )
        .await;
        if !matches!(result, Ok(Ok(_))) {
            redis.record_failure();
        }
    }

    /// Remove L1 query cache entries belonging to `tenant_id` (exact tenant prefix match).
    pub fn invalidate_tenant(&self, tenant_id: &str) {
        let prefix = format!("{tenant_id}\u{1f}");
        let l2_prefix = format!("byrag:q:{tenant_id}:");
        lock(&self.query_l1)
            .invalidate_where(|key| !key.starts_with(&prefix) && !key.starts_with(&l2_prefix));
    }

    /// Cache statistics (`backend`, `query_cache`, `embedding_cache`).
    pub fn stats(&self) -> Value {
        serde_json::json!({
            "backend": self.backend_mode(),
            "query_cache": lock(&self.query_l1).stats(),
            "embedding_cache": lock(&self.embed_l1).stats(),
        })
    }

    /// `"l1+redis"` when Redis is configured and not in cooldown, otherwise `"l1_memory"`.
    pub fn backend_mode(&self) -> String {
        match self.redis.as_ref() {
            Some(redis) if !redis.in_cooldown() => "l1+redis".to_string(),
            _ => "l1_memory".to_string(),
        }
    }

    /// Look up a cached embedding vector.
    pub async fn get_embedding(&self, key: &str) -> Option<Vec<f32>> {
        if let Some(hit) = lock(&self.embed_l1).get(key) {
            return serde_json::from_value(hit).ok();
        }
        let redis = self.redis.as_ref()?;
        if redis.in_cooldown() {
            return None;
        }
        let raw = tokio::time::timeout(
            Duration::from_millis(1500),
            redis.query(redis::cmd("GET").arg(key)),
        )
        .await
        .ok()?
        .ok()?;
        let text = redis_string(&raw)?;
        let vector: Vec<f32> = serde_json::from_str(&text).ok()?;
        lock(&self.embed_l1).set(
            key,
            serde_json::to_value(&vector).ok()?,
            Duration::from_secs(EMBED_L2_READ_TTL_SECS),
        );
        Some(vector)
    }

    /// Store an embedding vector in L1 (and Redis L2 when configured) with `ttl_secs`.
    pub async fn set_embedding(&self, key: &str, vector: &[f32], ttl_secs: u64) {
        let ttl = if ttl_secs == 0 {
            Duration::from_secs(3600)
        } else {
            Duration::from_secs(ttl_secs)
        };
        if let Ok(value) = serde_json::to_value(vector) {
            lock(&self.embed_l1).set(key, value, ttl);
        }
        let Some(redis) = self.redis.as_ref() else {
            return;
        };
        if redis.in_cooldown() {
            return;
        }
        if let Ok(payload) = serde_json::to_string(vector) {
            let result = tokio::time::timeout(
                Duration::from_secs(2),
                redis.query(
                    redis::cmd("SETEX")
                        .arg(key)
                        .arg(ttl.as_secs().max(1))
                        .arg(payload),
                ),
            )
            .await;
            if !matches!(result, Ok(Ok(_))) {
                redis.record_failure();
            }
        }
    }

    /// Build a namespaced query cache key `byrag:q:<tenant>:v<version>:<sha256[:32]>`.
    pub fn make_query_key(
        tenant_id: &str,
        corpus_version: u64,
        question: &str,
        flags: &str,
    ) -> String {
        let canonical =
            serde_json::json!([tenant_id, corpus_version, question.trim(), flags]).to_string();
        let digest = sha256_hex(&canonical);
        format!("byrag:q:{tenant_id}:v{corpus_version}:{}", &digest[..32])
    }

    /// Build an embedding cache key `byrag:emb:<sha256(model\0text)[:32]>`.
    pub fn make_embedding_key(model_tag: &str, text: &str) -> String {
        let digest = sha256_hex(&format!("{model_tag}\u{0}{text}"));
        format!("byrag:emb:{}", &digest[..32])
    }
}

impl std::fmt::Debug for TieredCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TieredCache")
            .field("ttl", &self.ttl)
            .field("backend", &self.backend_mode())
            .finish()
    }
}

/// Per-tenant monotonic corpus versions (in-memory + optional Redis `byrag:ver:<tenant>`).
#[derive(Clone)]
pub struct CorpusVersions {
    inner: std::sync::Arc<CorpusVersionsInner>,
}

struct CorpusVersionsInner {
    local: Mutex<HashMap<String, u64>>,
    redis: Option<RedisLink>,
    _root: PathBuf,
}

impl std::fmt::Debug for CorpusVersions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CorpusVersions").finish_non_exhaustive()
    }
}

impl CorpusVersions {
    /// Construct with `REDIS_URL` from the environment when set (non-blank).
    pub fn new(root: PathBuf) -> Self {
        Self::with_redis(root, env_non_empty("REDIS_URL"))
    }

    /// Construct with an explicit Redis URL (`None` or blank → in-memory only).
    pub fn with_redis(root: PathBuf, redis_url: Option<String>) -> Self {
        let redis = clean_url(redis_url).and_then(|url| {
            RedisLink::new(
                &url,
                Duration::from_secs(15),
                Duration::from_millis(800),
                Duration::from_millis(1000),
            )
        });
        Self {
            inner: std::sync::Arc::new(CorpusVersionsInner {
                local: Mutex::new(HashMap::new()),
                redis,
                _root: root,
            }),
        }
    }

    fn local_get(&self, tenant_id: &str) -> u64 {
        lock(&self.inner.local).get(tenant_id).copied().unwrap_or(0)
    }

    fn local_set(&self, tenant_id: &str, version: u64) {
        lock(&self.inner.local).insert(tenant_id.to_string(), version);
    }

    fn local_bump(&self, tenant_id: &str) -> u64 {
        let mut map = lock(&self.inner.local);
        let next = map.get(tenant_id).copied().unwrap_or(0).saturating_add(1);
        map.insert(tenant_id.to_string(), next);
        next
    }

    /// Read the in-memory corpus version for `tenant_id` (default `0`).
    pub fn get(&self, tenant_id: &str) -> u64 {
        self.local_get(tenant_id)
    }

    /// Read the corpus version (consults Redis `byrag:ver:<tenant>` when configured).
    pub async fn get_async(&self, tenant_id: &str) -> u64 {
        if let Some(redis) = self.inner.redis.as_ref() {
            if !redis.in_cooldown() {
                let mut cmd = redis::cmd("GET");
                cmd.arg(format!("byrag:ver:{tenant_id}"));
                if let Ok(Ok(value)) =
                    tokio::time::timeout(Duration::from_millis(1200), redis.query(&cmd)).await
                {
                    if let Some(raw) = redis_string(&value) {
                        if let Ok(version) = raw.trim().parse::<u64>() {
                            self.local_set(tenant_id, version);
                            return version;
                        }
                    }
                }
            }
        }
        self.local_get(tenant_id)
    }

    /// Increment local version immediately (and schedule Redis `INCR` when configured).
    pub fn bump(&self, tenant_id: &str) -> u64 {
        let next = self.local_bump(tenant_id);
        if let Some(redis) = self.inner.redis.clone().filter(|r| !r.in_cooldown()) {
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let inner = std::sync::Arc::clone(&self.inner);
                let tenant = tenant_id.to_string();
                handle.spawn(async move {
                    let mut cmd = redis::cmd("INCR");
                    cmd.arg(format!("byrag:ver:{tenant}"));
                    if let Ok(Ok(redis::Value::Int(ver))) =
                        tokio::time::timeout(Duration::from_secs(2), redis.query(&cmd)).await
                    {
                        let version = ver.max(0) as u64;
                        lock(&inner.local).insert(tenant, version);
                    }
                });
            }
        }
        next
    }

    /// Increment version and await Redis `INCR` (`byrag:ver:<tenant>`) when configured.
    pub async fn bump_async(&self, tenant_id: &str) -> u64 {
        let local_next = self.local_bump(tenant_id);
        let Some(redis) = self.inner.redis.as_ref() else {
            return local_next;
        };
        if redis.in_cooldown() {
            return local_next;
        }
        let mut cmd = redis::cmd("INCR");
        cmd.arg(format!("byrag:ver:{tenant_id}"));
        if let Ok(Ok(redis::Value::Int(ver))) =
            tokio::time::timeout(Duration::from_millis(1500), redis.query(&cmd)).await
        {
            let version = ver.max(0) as u64;
            self.local_set(tenant_id, version);
            return version;
        }
        local_next
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn redis_backoff_is_exponential_and_capped_like_pr2() {
        assert_eq!(redis_retry_cooldown_for_failures(1, 15.0, 300.0), Duration::from_secs(15));
        assert_eq!(redis_retry_cooldown_for_failures(2, 15.0, 300.0), Duration::from_secs(30));
        assert_eq!(redis_retry_cooldown_for_failures(3, 15.0, 300.0), Duration::from_secs(60));
        assert_eq!(redis_retry_cooldown_for_failures(10, 15.0, 300.0), Duration::from_secs(300));
    }

    use super::*;
    use serde_json::json;

    fn lru_cap_test_store() -> L1Store {
        L1Store::new(2)
    }

    #[test]
    fn lru_store_evicts_oldest_and_tracks_hits() {
        let mut lru = lru_cap_test_store();
        lru.set("a", json!(1), Duration::from_secs(10));
        lru.set("b", json!(2), Duration::from_secs(10));
        assert_eq!(lru.get("a"), Some(json!(1)));
        lru.set("c", json!(3), Duration::from_secs(10));
        assert_eq!(lru.get("b"), None, "b is least recently used");
        assert_eq!(lru.get("a"), Some(json!(1)));
        assert_eq!(lru.get("c"), Some(json!(3)));
        let stats = lru.stats();
        assert_eq!(stats["size"], 2);
        assert_eq!(stats["max_size"], 2);
        assert_eq!(stats["hits"], 3);
        assert_eq!(stats["misses"], 1);
        assert_eq!(stats["hit_rate"], 0.75);
    }

    #[tokio::test]
    async fn ttl_expiry_and_disabled_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = TieredCache::new(Duration::from_millis(40), 10, dir.path().to_path_buf());
        assert!(cache.is_enabled());
        cache.insert("k".to_string(), json!({"a": 1})).await;
        assert_eq!(cache.get("k").await, Some(json!({"a": 1})));
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(cache.get("k").await.is_none());

        let disabled = TieredCache::new(Duration::ZERO, 10, dir.path().to_path_buf());
        assert!(!disabled.is_enabled());
        disabled.insert("k".to_string(), json!(1)).await;
        assert!(disabled.get("k").await.is_none());
    }

    #[tokio::test]
    async fn invalidate_tenant_is_prefix_safe() {
        let dir = tempfile::tempdir().unwrap();
        let cache = TieredCache::new(Duration::from_secs(60), 10, dir.path().to_path_buf());
        cache.insert("t1\u{1f}v1\u{1f}q1".into(), json!(1)).await;
        cache.insert("t1\u{1f}v1\u{1f}q2".into(), json!(2)).await;
        cache.insert("t10\u{1f}v1\u{1f}q3".into(), json!(3)).await;
        cache.invalidate_tenant("t1");
        assert!(cache.get("t1\u{1f}v1\u{1f}q1").await.is_none());
        assert!(cache.get("t1\u{1f}v1\u{1f}q2").await.is_none());
        assert_eq!(cache.get("t10\u{1f}v1\u{1f}q3").await, Some(json!(3)));
    }

    #[tokio::test]
    async fn lru_capacity_and_stats_shape() {
        let dir = tempfile::tempdir().unwrap();
        let cache = TieredCache::new(Duration::from_secs(60), 3, dir.path().to_path_buf());
        for i in 0..5 {
            cache.insert(format!("k{i}"), json!(i)).await;
        }
        let stats = cache.stats();
        assert_eq!(stats["backend"], "l1_memory");
        assert_eq!(stats["query_cache"]["size"], 3);
        assert_eq!(stats["query_cache"]["max_size"], 3);
        assert!(stats["query_cache"].get("hits").is_some());
        assert!(stats["query_cache"].get("misses").is_some());
        assert!(stats["query_cache"].get("hit_rate").is_some());
        assert_eq!(stats["embedding_cache"]["max_size"], 2048);
        assert_eq!(cache.get("k0").await, None);
        assert_eq!(cache.get("k4").await, Some(json!(4)));
        cache.set_embedding("e1", &[1.0, 2.0], 60).await;
        assert_eq!(cache.get_embedding("e1").await, Some(vec![1.0, 2.0]));
    }

    #[test]
    fn key_formats_match_python_prefix_and_digest_length() {
        let q = TieredCache::make_query_key("t1", 3, " q ", "flags");
        assert!(q.starts_with("byrag:q:t1:v3:"), "{q}");
        assert_eq!(q.len(), "byrag:q:t1:v3:".len() + 32);
        let e = TieredCache::make_embedding_key("m", "text");
        assert!(e.starts_with("byrag:emb:"), "{e}");
        assert_eq!(e.len(), "byrag:emb:".len() + 32);
    }

    #[tokio::test]
    async fn unreachable_redis_falls_back_fast() {
        let dir = tempfile::tempdir().unwrap();
        let cache = TieredCache::with_redis(
            Duration::from_secs(60),
            16,
            dir.path().to_path_buf(),
            Some("redis://127.0.0.1:1/0".to_string()),
        );
        let start = Instant::now();
        cache.insert("k".to_string(), json!(42)).await;
        assert_eq!(cache.get("k").await, Some(json!(42)));
        assert!(start.elapsed() < Duration::from_secs(2));

        let start2 = Instant::now();
        assert!(cache.get("other").await.is_none());
        cache.insert("k2".to_string(), json!(1)).await;
        assert!(start2.elapsed() < Duration::from_millis(50));

        let versions = CorpusVersions::with_redis(
            dir.path().to_path_buf(),
            Some("redis://127.0.0.1:1/0".to_string()),
        );
        assert_eq!(versions.bump_async("t").await, 1);
        assert_eq!(versions.get_async("t").await, 1);
    }

    #[tokio::test]
    async fn corpus_versions_monotonic_in_memory() {
        let dir = tempfile::tempdir().unwrap();
        let versions = CorpusVersions::new(dir.path().to_path_buf());
        assert_eq!(versions.get("t1"), 0);
        assert_eq!(versions.bump("t1"), 1);
        assert_eq!(versions.bump_async("t1").await, 2);
        assert_eq!(versions.get_async("t1").await, 2);
        assert_eq!(versions.get("t2"), 0);
    }

    #[test]
    fn lru_overwrite_invalidate_and_expiry_keep_order_consistent() {
        let mut lru = L1Store::new(3);
        lru.set("a", json!(1), Duration::from_secs(60));
        lru.set("b", json!(2), Duration::from_secs(60));
        lru.set("c", json!(3), Duration::from_secs(60));
        // Overwriting an existing key must not leave a stale entry in `order`
        // that could evict it prematurely.
        lru.set("a", json!(10), Duration::from_secs(60));
        lru.set("d", json!(4), Duration::from_secs(60));
        assert_eq!(lru.get("b"), None, "b is oldest after a was overwritten");
        assert_eq!(lru.get("a"), Some(json!(10)));
        assert_eq!(lru.store.len(), lru.order.len());

        lru.invalidate_where(|k| k != "a");
        assert!(!lru.store.contains_key("a"));
        assert!(lru.order.values().all(|k| lru.store.contains_key(k)));

        // Zero TTL means non-expiring.
        lru.set("persist", json!(99), Duration::ZERO);
        assert_eq!(lru.get("persist"), Some(json!(99)));
    }

    async fn read_resp_command(
        reader: &mut tokio::io::BufReader<tokio::net::TcpStream>,
    ) -> Option<Vec<String>> {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt};
        let mut header = String::new();
        if reader.read_line(&mut header).await.ok()? == 0 {
            return None;
        }
        let count: usize = header.trim().strip_prefix('*')?.parse().ok()?;
        let mut parts = Vec::with_capacity(count);
        for _ in 0..count {
            let mut len_line = String::new();
            reader.read_line(&mut len_line).await.ok()?;
            let len: usize = len_line.trim().strip_prefix('$')?.parse().ok()?;
            let mut buf = vec![0u8; len + 2];
            reader.read_exact(&mut buf).await.ok()?;
            parts.push(String::from_utf8_lossy(&buf[..len]).into_owned());
        }
        Some(parts)
    }

    async fn spawn_delay_redis() -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                tokio::spawn(async move {
                    use tokio::io::{AsyncWriteExt, BufReader};
                    let mut reader = BufReader::new(stream);
                    while let Some(parts) = read_resp_command(&mut reader).await {
                        let cmd = parts.first().map(|s| s.to_ascii_uppercase()).unwrap_or_default();
                        let reply = match cmd.as_str() {
                            "PING" => b"+PONG\r\n".to_vec(),
                            "SETEX" => b"+OK\r\n".to_vec(),
                            "GET" => {
                                let key = parts.get(1).cloned().unwrap_or_default();
                                if key == "slow" {
                                    tokio::time::sleep(Duration::from_millis(550)).await;
                                }
                                let payload = format!("value-of-{key}");
                                format!("${}\r\n{payload}\r\n", payload.len()).into_bytes()
                            }
                            _ => b"$-1\r\n".to_vec(),
                        };
                        if reader.get_mut().write_all(&reply).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (format!("redis://{addr}/0"), handle)
    }

    #[tokio::test]
    async fn redis_link_query_timeout_runs_concurrently_without_global_mutex() {
        let (url, server) = spawn_delay_redis().await;
        let link = RedisLink::new(
            &url,
            Duration::from_millis(50),
            Duration::from_millis(800),
            Duration::from_millis(1500),
        )
        .unwrap();

        // Command A delays 550ms on the server. Commands B and C start once A is
        // already in flight on the shared RedisLink via `query_timeout`.
        let slow_link = link.clone();
        let slow = tokio::spawn(async move {
            let start = Instant::now();
            let out = slow_link
                .query_timeout(redis::cmd("GET").arg("slow"), Duration::from_millis(1500))
                .await;
            (start.elapsed(), out)
        });

        // Give A enough time to establish its connection and be dispatched.
        tokio::time::sleep(Duration::from_millis(150)).await;

        let bc_start = Instant::now();
        let b_link = link.clone();
        let c_link = link.clone();
        let cmd_b = redis::cmd("GET").arg("fastB").clone();
        let cmd_c = redis::cmd("GET").arg("fastC").clone();
        let (b, c) = tokio::join!(
            b_link.query_timeout(&cmd_b, Duration::from_millis(1500)),
            c_link.query_timeout(&cmd_c, Duration::from_millis(1500)),
        );
        let bc_elapsed = bc_start.elapsed();

        assert_eq!(redis_string(&b.unwrap()).as_deref(), Some("value-of-fastB"));
        assert_eq!(redis_string(&c.unwrap()).as_deref(), Some("value-of-fastC"));
        assert!(
            bc_elapsed < Duration::from_millis(200),
            "B and C must not queue behind A on a global mutex: took {bc_elapsed:?}"
        );

        let (slow_elapsed, slow_res) = slow.await.unwrap();
        assert!(slow_res.is_ok());
        assert!(slow_elapsed >= Duration::from_millis(500));

        // Pooled connections remain reusable after concurrent pipelining.
        assert!(link.ping().await);
        server.abort();
    }

    #[tokio::test]
    async fn redis_link_timeout_drops_socket_without_desyncing_later_queries() {
        let (url, server) = spawn_delay_redis().await;
        let link = RedisLink::new(
            &url,
            Duration::from_millis(50),
            Duration::from_millis(800),
            Duration::from_millis(1500),
        )
        .unwrap();

        // Trigger a 100ms timeout on the 550ms slow key.
        let err = link
            .query_timeout(redis::cmd("GET").arg("slow"), Duration::from_millis(100))
            .await
            .expect_err("slow command must time out");
        assert!(err.is_timeout() || err.is_io_error(), "{err}");
        // Timeout records a failure (cooldown active until cleared or expiry).
        assert!(link.in_cooldown());

        // Once the failure window is cleared (e.g. another worker succeeded), the
        // next command gets its OWN fresh socket and the exact reply — never the
        // stale `"value-of-slow"` reply from the timed-out command.
        link.clear_failure();
        assert!(!link.in_cooldown());
        let fresh = link
            .query_timeout(redis::cmd("GET").arg("fresh"), Duration::from_millis(1500))
            .await
            .expect("fresh query succeeds");
        assert_eq!(redis_string(&fresh).as_deref(), Some("value-of-fresh"));

        // Also leave the timed-out slow command running concurrently while
        // issuing new commands on other pooled connections: replies never cross.
        link.clear_failure();
        let slow_link = link.clone();
        let bg = tokio::spawn(async move {
            let _ = slow_link
                .query_timeout(redis::cmd("GET").arg("slow"), Duration::from_millis(800))
                .await;
        });
        for i in 0..5 {
            let key = format!("after-{i}");
            let v = link
                .query_timeout(redis::cmd("GET").arg(&key), Duration::from_millis(1500))
                .await
                .unwrap();
            assert_eq!(
                redis_string(&v).as_deref(),
                Some(format!("value-of-{key}").as_str())
            );
        }
        bg.await.unwrap();
        server.abort();
    }
}
