"""Failure and recovery tests against an opt-in, namespaced Redis."""
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

import job_queue
import redis_jobs


@pytest.fixture
def redis_queue(monkeypatch):
    url = os.getenv("BYRAG_TEST_REDIS_URL")
    if not url:
        pytest.skip("Requires a test Redis instance")
    monkeypatch.setenv("JOB_BACKEND", "redis")
    monkeypatch.setenv("REDIS_URL", url)
    monkeypatch.setenv("JOB_LEASE_SECONDS", "2")
    monkeypatch.setenv("JOB_HEARTBEAT_TTL", "2")
    monkeypatch.setenv("JOB_MAX_ATTEMPTS", "2")
    namespace = "byrag_test_" + uuid.uuid4().hex + ":"
    for key in ("STATE", "TENANT", "HEARTBEAT", "READY", "PENDING", "ATTEMPTS", "OWNERS", "LEASES", "DEAD"):
        monkeypatch.setattr(redis_jobs, key, namespace + key + ":")
    q = job_queue.JobQueue()
    redis = q._get_redis()
    try:
        yield q, redis, namespace
    finally:
        for key in redis.scan_iter(namespace + "*"):
            redis.delete(key)
        redis.close()


def _wait(f, timeout=7):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if f():
            return
        time.sleep(0.05)
    raise AssertionError("Expected job state was not reached")


def test_worker_process_exit_redelivery(redis_queue, monkeypatch):
    q, redis, namespace = redis_queue
    task = q.submit("build_graph", "t", {"text": "demo"})
    code = """
import sys,os,redis,redis_jobs
for key in ("STATE", "TENANT", "HEARTBEAT", "READY", "PENDING", "ATTEMPTS", "OWNERS", "LEASES", "DEAD"):
    setattr(redis_jobs,key,sys.argv[1] + key + ":")
r = redis.Redis.from_url(os.environ["REDIS_URL"],decode_responses=True)
lease = redis_jobs.claim(r)
assert lease is not None
os._exit(9)
"""
    child = subprocess.run([sys.executable, "-c", code, namespace], timeout=8)
    assert child.returncode == 9
    assert redis.hlen(redis_jobs.PENDING) == 1
    assert not redis_jobs.claim(redis)
    calls = []
    monkeypatch.setattr(job_queue, "execute_job_payload", lambda *a: calls.append(1) or {"status": "success"})
    stop = threading.Event()
    worker = threading.Thread(target=q.run_redis_worker_loop, args=(stop,))
    worker.start()
    try:
        read = lambda: q.get_job(task["job_id"], "t")
        _wait(lambda: read()["status"] == "completed")
        assert read()["attempt"] == 2
        assert calls == [1]
        assert redis.hlen(redis_jobs.PENDING) == 0
    finally:
        stop.set()
        worker.join(timeout=4)


def test_heartbeat_and_lease_renew_independently(redis_queue, monkeypatch):
    q, redis, _ = redis_queue
    stop, started, release = threading.Event(), threading.Event(), threading.Event()

    def slow(*args):
        started.set()
        assert release.wait(10)
        return {}

    monkeypatch.setattr(job_queue, "execute_job_payload", slow)
    job = q.submit("build_graph", "t", {"text": "demo"})
    worker = threading.Thread(target=q.run_redis_worker_loop, args=(stop,))
    worker.start()
    try:
        assert started.wait(3)
        time.sleep(4.3)
        assert q.active_workers()[0]["status"] == "busy"
        assert redis_jobs.claim(redis) is None
        release.set()
        _wait(lambda: q.get_job(job["job_id"], "t")["status"] == "completed")
    finally:
        release.set()
        stop.set()
        worker.join(timeout=4)
    assert not q.active_workers()


def test_expired_owner_cannot_ack_and_retries_are_bounded(redis_queue, monkeypatch):
    q, redis, _ = redis_queue
    job = q.submit("build_graph", "t", {"text": "demo"})
    job_id = job["job_id"]
    lease = redis_jobs.claim(redis)
    redis.zadd(redis_jobs.LEASES, {job_id: 0})
    current = redis_jobs.claim(redis)
    assert not lease.renew()
    with pytest.raises(redis_jobs.LostLease):
        lease.save(dict(job, status="completed"))
    assert current.attempt == 2

    def fail(*args):
        raise RuntimeError("private service response")

    monkeypatch.setattr(job_queue, "execute_job_payload", fail)
    q._run_job_record(job, current.envelope["payload"], current)
    assert q.get_job(job_id, "t")["status"] == "failed"
    assert "private service" not in json.dumps(q.get_job(job_id, "t"))
    assert redis.lrange(redis_jobs.DEAD, 0, -1) == [job_id]
    assert not redis_jobs.claim(redis)


def test_retry_preserves_inputs_and_clear_cancels_pending(redis_queue, monkeypatch):
    from core_logic import clear_tenant_corpus, get_tenant_paths

    q, redis, _ = redis_queue
    paths = get_tenant_paths("t")
    folder = Path(paths.tenant_dir, ".job_staging", "job_test")
    folder.mkdir(parents=True)
    note = folder / "note.txt"
    note.write_text("test document")
    record = q.submit("build_corpus", "t", {"saved_paths": [str(note)], "tmp_dir": str(folder)})
    first = redis_jobs.claim(redis)
    with monkeypatch.context() as patch:
        def fail(*a):
            raise RuntimeError("transient failure")
        patch.setattr(job_queue, "execute_job_payload", fail)
        q._run_job_record(record, first.envelope["payload"], first)
    assert record["status"] == "retrying" and note.is_file()
    clear_tenant_corpus("t")
    redis.zadd(redis_jobs.LEASES, {record["job_id"]: 0})
    second = redis_jobs.claim(redis)
    q._run_job_record(record, second.envelope["payload"], second)
    assert record["status"] == "cancelled"
    assert not note.exists() and not paths.snapshot.exists()
    assert not redis_jobs.claim(redis)


def test_no_local_fallback_when_redis_is_required(monkeypatch):
    monkeypatch.setenv("JOB_BACKEND", "redis")
    with pytest.raises(job_queue.QueueUnavailable):
        job_queue.JobQueue().submit("build_graph", "t", {})


def test_invalid_envelope_cannot_block_following_jobs(redis_queue):
    q, redis, _ = redis_queue
    redis.lpush(redis_jobs.READY, json.dumps({"job_id": "broken"}))
    valid = q.submit("build_graph", "t", {"text": "sample"})
    assert redis_jobs.claim(redis) is None
    assert redis.lrange(redis_jobs.DEAD, 0, -1) == ["invalid-envelope"]
    assert redis_jobs.claim(redis).job_id == valid["job_id"]


def test_redelivery_after_publish_and_lost_owner_before_publish(redis_queue, qdrant_stub, monkeypatch, tmp_path):
    import core_logic as core
    import numpy as np
    import vectorizer

    q, redis, _ = redis_queue
    paths = core.get_tenant_paths("t")
    note = tmp_path / "doc.txt"
    note.write_text("recovery test", encoding="utf-8")

    def vectors(rows, **kwargs):
        return np.ones((len(rows), 4), dtype=np.float32)

    monkeypatch.setattr(vectorizer, "vectorize_documents", vectors)
    monkeypatch.setattr(vectorizer, "vectorize_questions", vectors)
    monkeypatch.setattr(core, "get_generate_questions_func", lambda: lambda docs: ["what?"])
    task = q.submit("build_corpus", "t", {"saved_paths": [str(note)]})
    first = redis_jobs.claim(redis)
    # Simulate dying immediately after atomic publication, before the Redis acknowledgement.
    result = job_queue.execute_job_payload("build_corpus", "t", first.envelope["payload"], lambda *args: None)
    assert result["corpus"]["new_files_processed_count"] == 1
    signature = paths.signature()
    redis.zadd(redis_jobs.LEASES, {task["job_id"]: 0})
    second = redis_jobs.claim(redis)
    q._run_job_record(task, second.envelope["payload"], second)
    assert task["status"] == "completed" and task["result"]["corpus"]["new_files_processed_count"] == 0
    assert paths.signature() == signature
    assert qdrant_stub.store.counts("t") == {"questions": 1, "documents": 1}

    note.write_text("different content", encoding="utf-8")
    other = q.submit("build_corpus", "t", {"saved_paths": [str(note)]})
    stale = redis_jobs.claim(redis)
    owners = []

    def lose_lease(rows, **kwargs):
        redis.zadd(redis_jobs.LEASES, {other["job_id"]: 0})
        owners.append(redis_jobs.claim(redis))
        return vectors(rows)

    monkeypatch.setattr(vectorizer, "vectorize_documents", lose_lease)
    with pytest.raises(redis_jobs.LostLease):
        q._run_job_record(other, stale.envelope["payload"], stale)
    assert paths.signature() == signature
    assert qdrant_stub.store.counts("t") == {"questions": 1, "documents": 1}
    monkeypatch.setattr(vectorizer, "vectorize_documents", vectors)
    q._run_job_record(other, owners[0].envelope["payload"], owners[0])
    published = other["result"]["corpus"]["published_names"]["doc.txt"]
    assert published != "doc.txt" and published in paths.source_names()
    replay = job_queue.execute_job_payload("build_corpus", "t", stale.envelope["payload"], lambda *args: None)
    assert replay["corpus"]["published_names"]["doc.txt"] == published
    assert qdrant_stub.store.counts("t") == {"questions": 2, "documents": 2}
