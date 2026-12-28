"""Reliable Redis list delivery with renewable leases and fenced acknowledgements.

The ready list remains compatible with old queued envelopes. A Lua transition
moves each envelope into a pending hash before it can disappear from the list.
Only the active lease owner can publish progress, renew or settle that job.
"""

import json
import os
import threading
import uuid

READY = "byrag:jobs:queue"
PENDING = "byrag:jobs:pending"
LEASES = "byrag:jobs:leases"
OWNERS = "byrag:jobs:owners"
ATTEMPTS = "byrag:jobs:attempts"
DEAD = "byrag:jobs:dead"
STATE = "byrag:jobs:state:"
TENANT = "byrag:jobs:tenant:"
HEARTBEAT = "byrag:workers:hb:"

_CLAIM = """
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
"""

_RENEW = """
if redis.call('HGET',KEYS[1],ARGV[1])~=ARGV[2] then return 0 end
local stamp=redis.call('TIME')
redis.call('ZADD',KEYS[2],stamp[1]*1000+math.floor(stamp[2]/1000)+tonumber(ARGV[3]),ARGV[1])
return 1
"""

_SAVE = """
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
"""


class LostLease(RuntimeError):
    """Another worker took over a job. Do not alter its state or inputs."""


class Delivery:
    def __init__(self, redis, token, envelope, attempt, lease_ms):
        self.redis = redis
        self.token = token
        self.envelope = envelope
        self.attempt = attempt
        self.lease_ms = lease_ms
        self.job_id = envelope["job_id"]
        self.lost = threading.Event()

    def renew(self):
        if not self.redis.eval(_RENEW, 2, OWNERS, LEASES, self.job_id, self.token, self.lease_ms):
            self.lost.set()
            return False
        return True

    def save(self, record):
        if self.lost.is_set() or not self.redis.eval(
            _SAVE, 6, OWNERS, STATE + self.job_id, LEASES, PENDING, ATTEMPTS, DEAD,
            self.job_id, self.token, record["status"], json.dumps(record, ensure_ascii=False),
            min(30000, 500 * 2 ** min(self.attempt, 6)),
        ):
            raise LostLease(self.job_id)


def lease_seconds():
    return max(2, int(os.getenv("JOB_LEASE_SECONDS", "60")))


def claim(redis):
    token = uuid.uuid4().hex
    lease_ms = lease_seconds() * 1000
    data = redis.eval(_CLAIM, 6, READY, PENDING, LEASES, OWNERS, ATTEMPTS, DEAD, token, lease_ms, STATE)
    if data:
        return Delivery(redis, token, json.loads(data[0]), int(data[1]), lease_ms)


def enqueue(redis, record, payload):
    envelope = {k: record[k] for k in ("job_id", "tenant_id", "job_type")}
    envelope["payload"] = payload
    encoded = json.dumps(envelope, ensure_ascii=False)
    job_id = record["job_id"]
    index = TENANT + record["tenant_id"]
    with redis.pipeline(transaction=True) as batch:
        batch.set(STATE + job_id, json.dumps(record, ensure_ascii=False))
        batch.lpush(index, job_id)
        batch.ltrim(index, 0, 99)
        batch.lpush(READY, encoded)
        batch.execute()
