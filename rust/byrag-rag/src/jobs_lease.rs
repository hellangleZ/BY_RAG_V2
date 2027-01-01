//! Redis lease delivery & recovery primitives — exact port of `redis_jobs.py`.
//!
//! Key names and Lua scripts match Python byte-for-byte so Rust API nodes and
//! Python `worker.py` (or vice versa) interoperate on the same Redis:
//! - `READY`    `byrag:jobs:queue`      (list of envelope JSON strings, `LPUSH` push / right-pop)
//! - `PENDING`  `byrag:jobs:pending`    (hash `job_id -> raw envelope JSON`)
//! - `LEASES`   `byrag:jobs:leases`     (zset `job_id -> lease deadline epoch ms`)
//! - `OWNERS`   `byrag:jobs:owners`     (hash `job_id -> fencing token`)
//! - `ATTEMPTS` `byrag:jobs:attempts`   (hash `job_id -> attempt count`)
//! - `DEAD`     `byrag:jobs:dead`       (list of failed `job_id` + `"invalid-envelope"`, 500 cap)
//! - `STATE`    `byrag:jobs:state:<id>` (string JobRecord JSON)
//! - `TENANT`   `byrag:jobs:tenant:<tid>` (list of job ids, newest first, 100 cap)
//! - `HB`       `byrag:workers:hb:<id>` (worker heartbeat JSON, `JOB_HEARTBEAT_TTL` seconds)

use std::time::Duration;

use serde_json::Value;

use crate::cache_tiered::{redis_string, RedisLink};

pub(super) const READY: &str = "byrag:jobs:queue";
pub(super) const PENDING: &str = "byrag:jobs:pending";
pub(super) const LEASES: &str = "byrag:jobs:leases";
pub(super) const OWNERS: &str = "byrag:jobs:owners";
pub(super) const ATTEMPTS: &str = "byrag:jobs:attempts";
pub(super) const DEAD: &str = "byrag:jobs:dead";
pub(super) const STATE: &str = "byrag:jobs:state:";

/// Sentinel record key prefix for non-Lua (minimal RESP server) lease tracking.
/// Each value is `SETEX <lease_seconds*2>` JSON `{token, deadline_ms, envelope}`.
pub(super) const CLAIM_STATE_PREFIX: &str = "byrag:jobs:claim:";

pub(super) const LUA_CLAIM: &str = r#"
local stamp = redis.call('TIME')
local now = stamp[1]*1000 + math.floor(stamp[2]/1000)
local id = redis.call('ZRANGEBYSCORE', KEYS[3], '-inf', now, 'LIMIT', 0, 1)[1]
local raw
if id then
    raw = redis.call('HGET', KEYS[2], id)
    if not raw then redis.call('ZREM', KEYS[3], id) return nil end
else
    raw = redis.call('LINDEX', KEYS[1], -1)
    if not raw then return nil end
    local ok, env = pcall(cjson.decode, raw)
    if not ok or type(env)~='table' or type(env.job_id)~='string' or env.job_id==''
        or type(env.tenant_id)~='string' or type(env.job_type)~='string'
        or type(env.payload)~='table' or string.sub(cjson.encode(env.payload),1,1)=='[' then
        redis.call('LPUSH', KEYS[6], 'invalid-envelope')
        redis.call('LTRIM', KEYS[6], 0, 499)
        redis.call('RPOP', KEYS[1])
        return nil
    end
    id = env.job_id
    local state = redis.call('GET',ARGV[3]..id)
    if state then
        local decoded, record = pcall(cjson.decode, state)
        local status = decoded and type(record)=='table' and record.status
        if status=='completed' or status=='failed' or status=='partial_success' or status=='cancelled' then
            redis.call('RPOP', KEYS[1])
            return nil
        end
    end
    if redis.call('HEXISTS',KEYS[2],id)==1 then
        redis.call('RPOP', KEYS[1])
        return nil
    end
    redis.call('HSET',KEYS[2],id,raw)
    redis.call('RPOP',KEYS[1])
end
redis.call('HSET',KEYS[4],id,ARGV[1])
redis.call('ZADD',KEYS[3],now+tonumber(ARGV[2]),id)
local attempt = redis.call('HINCRBY',KEYS[5],id,1)
return {raw,attempt}
"#;

pub(super) const LUA_RENEW: &str = r#"
if redis.call('HGET',KEYS[1],ARGV[1])~=ARGV[2] then return 0 end
local stamp=redis.call('TIME')
redis.call('ZADD',KEYS[2],stamp[1]*1000+math.floor(stamp[2]/1000)+tonumber(ARGV[3]),ARGV[1])
return 1
"#;

pub(super) const LUA_SAVE: &str = r#"
local id=ARGV[1]
if redis.call('HGET',KEYS[1],id)~=ARGV[2] then return 0 end
local status=ARGV[3]
if status=='running' then
    redis.call('SET',KEYS[2],ARGV[4])
    return 1
end
if status=='retrying' then
    redis.call('SET',KEYS[2],ARGV[4])
    local stamp=redis.call('TIME')
    redis.call('ZADD',KEYS[3],stamp[1]*1000+math.floor(stamp[2]/1000)+tonumber(ARGV[5]),id)
else
    redis.call('SET',KEYS[2],ARGV[4],'EX',86400)
    if status=='failed' then
        redis.call('LPUSH',KEYS[6],id)
        redis.call('LTRIM',KEYS[6],0,499)
    end
    redis.call('ZREM',KEYS[3],id)
    redis.call('HDEL',KEYS[4],id)
    redis.call('HDEL',KEYS[5],id)
end
redis.call('HDEL',KEYS[1],id)
return 1
"#;

pub(super) fn lease_seconds_from_env() -> u64 {
    env_u64("JOB_LEASE_SECONDS", 60).max(2)
}

pub(super) fn heartbeat_ttl_from_env() -> u64 {
    env_u64("JOB_HEARTBEAT_TTL", 20).max(2)
}

pub(super) fn max_attempts_from_env() -> u32 {
    env_u64("JOB_MAX_ATTEMPTS", 3).clamp(1, 100) as u32
}

/// Python heartbeat pulse interval: `min(5.0, ttl/3, lease_seconds/3)` seconds.
pub(super) fn heartbeat_interval_from_env() -> Duration {
    let ttl = heartbeat_ttl_from_env() as f64;
    let lease = lease_seconds_from_env() as f64;
    let secs = 5.0_f64.min(ttl / 3.0).min(lease / 3.0).max(0.05);
    Duration::from_secs_f64(secs)
}

/// Backoff delay for a `retrying` job (`min(30000, 500 * 2**min(attempt, 6))` ms).
pub(super) fn retry_delay_ms(attempt: u32) -> u64 {
    let shift = attempt.min(6);
    (500u64.saturating_mul(1u64 << shift)).min(30_000)
}

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(default)
}

pub(super) fn retry_backoff_delay(attempt: u32) -> Duration {
    Duration::from_millis(retry_delay_ms(attempt))
}

pub(super) struct Lease {
    pub token: String,
    pub envelope: Value,
    pub attempt: u32,
    pub lease_ms: u64,
    pub lua: bool,
    pub lost: std::sync::atomic::AtomicBool,
}

impl Lease {
    pub fn job_id(&self) -> String {
        self.envelope
            .get("job_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    }

    pub fn tenant_id(&self) -> String {
        self.envelope
            .get("tenant_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    }

    pub fn job_type(&self) -> String {
        self.envelope
            .get("job_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string()
    }

    pub fn payload(&self) -> Value {
        self.envelope.get("payload").cloned().unwrap_or_else(|| serde_json::json!({}))
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(std::sync::atomic::Ordering::Relaxed)
    }
}

fn redis_err_to_api(msg: &str) -> crate::error::ApiError {
    crate::error::ApiError::upstream("job queue", msg.to_string())
}

/// Detect whether a `EVAL` failure means Lua is unsupported on this server
/// (minimal test doubles) rather than an ordinary script/runtime error.
pub(super) fn is_unsupported_command_err(err: &redis::RedisError) -> bool {
    let text = err.to_string().to_ascii_lowercase();
    text.contains("unknown command")
        || text.contains("unsupported")
        || text.contains("err unknown")
        || text.contains("unknown subcommand")
        || text.contains("wrong number of arguments")
}

/// Validate an envelope the way Python `_CLAIM` does.
pub(super) fn valid_envelope(env: &Value) -> bool {
    let non_empty_str = |key: &str| {
        env.get(key)
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
    };
    non_empty_str("job_id")
        && non_empty_str("tenant_id")
        && non_empty_str("job_type")
        && env.get("payload").is_some_and(Value::is_object)
}

pub(super) fn is_terminal_status(status: &str) -> bool {
    matches!(status, "completed" | "failed" | "partial_success" | "cancelled")
}

/// Move to the next valid envelope via Lua `_CLAIM` (single attempt; malformed
/// envelopes are moved to `DEAD` inside Lua and yield `None` for this call).
pub(super) async fn claim_lua(link: &RedisLink, token: &str, lease_ms: u64) -> Result<Option<Lease>, crate::error::ApiError> {
    let mut cmd = redis::cmd("EVAL");
    cmd.arg(LUA_CLAIM)
        .arg(6)
        .arg(READY)
        .arg(PENDING)
        .arg(LEASES)
        .arg(OWNERS)
        .arg(ATTEMPTS)
        .arg(DEAD)
        .arg(token)
        .arg(lease_ms)
        .arg(STATE);
    let reply = link
        .query_timeout(&cmd, Duration::from_secs(5))
        .await
        .map_err(|e| redis_err_to_api(&e.to_string()))?;
    if matches!(reply, redis::Value::Nil) {
        return Ok(None);
    }
    let redis::Value::Array(items) = reply else {
        return Err(redis_err_to_api("unexpected Lua claim reply"));
    };
    if items.len() < 2 {
        return Ok(None);
    }
    let Some(raw) = redis_string(&items[0]) else {
        return Ok(None);
    };
    let attempt = match &items[1] {
        redis::Value::Int(n) => (*n).max(1) as u32,
        other => redis_string(other)
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(1),
    };
    let envelope: Value = serde_json::from_str(&raw).map_err(|e| redis_err_to_api(&e.to_string()))?;
    Ok(Some(Lease {
        token: token.to_string(),
        envelope,
        attempt,
        lease_ms,
        lua: true,
        lost: std::sync::atomic::AtomicBool::new(false),
    }))
}

/// Renew a Lua lease (`_RENEW`); returns `Ok(false)` when ownership was lost.
pub(super) async fn renew_lua(link: &RedisLink, job_id: &str, token: &str, lease_ms: u64) -> bool {
    let mut cmd = redis::cmd("EVAL");
    cmd.arg(LUA_RENEW)
        .arg(2)
        .arg(OWNERS)
        .arg(LEASES)
        .arg(job_id)
        .arg(token)
        .arg(lease_ms);
    match link.query_timeout(&cmd, Duration::from_secs(4)).await {
        Ok(redis::Value::Int(n)) => n == 1,
        _ => false,
    }
}

/// Save a record under Python's fenced Lua `_SAVE`. Returns `Ok(false)` on `LostLease`
/// (caller must stop mutating the job's state/inputs).
pub(super) async fn save_lua(
    link: &RedisLink,
    job_id: &str,
    token: &str,
    record: &Value,
    attempt: u32,
) -> Result<bool, crate::error::ApiError> {
    let status = record.get("status").and_then(Value::as_str).unwrap_or("running");
    let payload = serde_json::to_string(record).map_err(|e| redis_err_to_api(&e.to_string()))?;
    let mut cmd = redis::cmd("EVAL");
    cmd.arg(LUA_SAVE)
        .arg(6)
        .arg(OWNERS)
        .arg(format!("{STATE}{job_id}"))
        .arg(LEASES)
        .arg(PENDING)
        .arg(ATTEMPTS)
        .arg(DEAD)
        .arg(job_id)
        .arg(token)
        .arg(status)
        .arg(&payload)
        .arg(retry_delay_ms(attempt));
    let reply = link
        .query_timeout(&cmd, Duration::from_secs(5))
        .await
        .map_err(|e| redis_err_to_api(&e.to_string()))?;
    match reply {
        redis::Value::Int(1) => Ok(true),
        _ => Ok(false),
    }
}

/// Remove a job's delivery bookkeeping (used by explicit stale recovery when marking failed).
pub(super) async fn cleanup_delivery_keys(link: &RedisLink, job_id: &str, mark_dead: bool) {
    let mut cmd = redis::cmd("DEL");
    cmd.arg(format!("{CLAIM_STATE_PREFIX}{job_id}"));
    let _ = link.query_timeout(&cmd, Duration::from_secs(3)).await;

    let mut hd = redis::cmd("HDEL");
    hd.arg(PENDING).arg(job_id);
    let _ = link.query_timeout(&hd, Duration::from_secs(3)).await;
    let mut ho = redis::cmd("HDEL");
    ho.arg(OWNERS).arg(job_id);
    let _ = link.query_timeout(&ho, Duration::from_secs(3)).await;
    let mut ha = redis::cmd("HDEL");
    ha.arg(ATTEMPTS).arg(job_id);
    let _ = link.query_timeout(&ha, Duration::from_secs(3)).await;
    let mut zr = redis::cmd("ZREM");
    zr.arg(LEASES).arg(job_id);
    let _ = link.query_timeout(&zr, Duration::from_secs(3)).await;
    if mark_dead {
        let _ = link
            .query_timeout(redis::cmd("LPUSH").arg(DEAD).arg(job_id), Duration::from_secs(3))
            .await;
        let _ = link
            .query_timeout(redis::cmd("LTRIM").arg(DEAD).arg(0).arg(499), Duration::from_secs(3))
            .await;
    }
}

/// Push an envelope back to the head of `READY` (`LPUSH`) after removing `PENDING` ownership.
pub(super) async fn requeue_envelope_lua(
    link: &RedisLink,
    job_id: &str,
    envelope: &Value,
    state_record: &Value,
) -> Result<(), crate::error::ApiError> {
    let raw = serde_json::to_string(envelope).map_err(|e| redis_err_to_api(&e.to_string()))?;
    let state_json = serde_json::to_string(state_record).map_err(|e| redis_err_to_api(&e.to_string()))?;
    // Lua script that releases PENDING/OWNERS/LEASES (keeps ATTEMPTS!) and atomically
    // writes `queued` state + LPUSHes the envelope to READY.
    let script = r#"
redis.call('HDEL', KEYS[2], ARGV[1])
redis.call('HDEL', KEYS[3], ARGV[1])
redis.call('ZREM', KEYS[4], ARGV[1])
redis.call('SET', KEYS[5], ARGV[2])
redis.call('LPUSH', KEYS[1], ARGV[3])
return 1
"#;
    let mut cmd = redis::cmd("EVAL");
    cmd.arg(script)
        .arg(5)
        .arg(READY)
        .arg(PENDING)
        .arg(OWNERS)
        .arg(LEASES)
        .arg(format!("{STATE}{job_id}"))
        .arg(job_id)
        .arg(&state_json)
        .arg(&raw);
    let res = link.query_timeout(&cmd, Duration::from_secs(5)).await;
    match res {
        Ok(redis::Value::Int(1)) => Ok(()),
        Ok(_) => {
            // Non-Lua server returned an unexpected reply to EVAL: fallback below.
            cleanup_delivery_keys(link, job_id, false).await;
            link.query_timeout(redis::cmd("SETEX").arg(format!("{STATE}{job_id}")).arg(86400).arg(&state_json), Duration::from_secs(3))
                .await
                .map_err(|e| redis_err_to_api(&e.to_string()))?;
            link.query_timeout(redis::cmd("LPUSH").arg(READY).arg(&raw), Duration::from_secs(3))
                .await
                .map_err(|e| redis_err_to_api(&e.to_string()))?;
            Ok(())
        }
        Err(err) if is_unsupported_command_err(&err) => {
            // Non-Lua fallback: best-effort cleanup of claim record then LPUSH.
            cleanup_delivery_keys(link, job_id, false).await;
            link.query_timeout(redis::cmd("SETEX").arg(format!("{STATE}{job_id}")).arg(86400).arg(&state_json), Duration::from_secs(3))
                .await
                .map_err(|e| redis_err_to_api(&e.to_string()))?;
            link.query_timeout(redis::cmd("LPUSH").arg(READY).arg(&raw), Duration::from_secs(3))
                .await
                .map_err(|e| redis_err_to_api(&e.to_string()))?;
            Ok(())
        }
        Err(e) => Err(redis_err_to_api(&e.to_string())),
    }
}

/// Record non-Lua lease metadata in Redis so external inspectors/recovery scans can read it.
pub(super) async fn store_claim_state_non_lua(link: &RedisLink, job_id: &str, token: &str, envelope: &Value, deadline_ms: u64, ttl_secs: u64) {
    let body = serde_json::json!({
        "token": token,
        "deadline_ms": deadline_ms,
        "envelope": envelope,
    });
    let _ = link
        .query_timeout(
            redis::cmd("SETEX")
                .arg(format!("{CLAIM_STATE_PREFIX}{job_id}"))
                .arg(ttl_secs.max(5))
                .arg(body.to_string()),
            Duration::from_secs(3),
        )
        .await;
}

pub(super) fn stale_after_seconds_from_env() -> u64 {
    std::env::var("JOB_STALE_AFTER_SECONDS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or_else(lease_seconds_from_env)
        .max(1)
}
