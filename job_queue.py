"""Pluggable asynchronous job queue supporting both Single-Node and Multi-Node clusters.

Architecture
------------
Heavy ingestion workloads (document chunking + Q2Q LLM + embedding + FAISS/BM25
build, URL scraping, and Neo4j ontology-guided graph extraction) can be submitted
as asynchronous jobs so API nodes stay non-blocking and horizontally scalable:

- ``JOB_BACKEND=local`` (default): In-process bounded ``ThreadPoolExecutor`` with
  thread-safe job state store. Zero external dependencies.
- ``JOB_BACKEND=redis`` (multi-machine cluster): API nodes enqueue JSON job
  envelopes into Redis (``LPUSH byrag:jobs:queue``) and store status hashes
  (``byrag:jobs:state:<job_id>``). Any number of remote worker machines run
  ``python worker.py`` to pop jobs with ``BRPOP`` and update progress/results.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import shutil
import socket
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from runtime_cache import _RedisConnector

logger = logging.getLogger(__name__)

NODE_ID = os.getenv("NODE_ID") or f"{socket.gethostname()}-{os.getpid()}"
_REDIS_QUEUE_KEY = "byrag:jobs:queue"
_REDIS_JOB_PREFIX = "byrag:jobs:state:"
_REDIS_TENANT_INDEX_PREFIX = "byrag:jobs:tenant:"
_REDIS_WORKER_HEARTBEAT_PREFIX = "byrag:workers:hb:"

# Job statuses that must never be evicted from the in-process store.
_ACTIVE_STATUSES = ("queued", "running")


class JobQueueFullError(RuntimeError):
    """Raised when a tenant already has the maximum number of in-flight local jobs."""


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# --- Job Execution Handlers (shared by local pool & remote worker.py) -----

def execute_job_payload(job_type: str, tenant_id: str, payload: dict, progress_cb: Callable[[int, str], None]) -> dict:
    """Execute a registered background job type synchronously inside a worker thread/process."""
    if job_type == "build_corpus":
        from core_logic import handle_document_processing_pipeline

        saved_paths = payload["saved_paths"]
        tmp_dir = payload.get("tmp_dir")
        chunk_sizes = payload.get("chunk_sizes") or [1000]
        vectorizer_params = payload["vectorizer_params"]
        use_bm25 = bool(payload.get("use_bm25", True))
        also_build_graph = bool(payload.get("also_build_graph", False))

        try:
            progress_cb(15, f"开始处理 {len(saved_paths)} 个文档，生成 Q2Q 问题并向量化...")
            vec_result = handle_document_processing_pipeline(
                tenant_id=tenant_id,
                uploaded_file_paths_list=saved_paths,
                chunk_sizes_list=chunk_sizes,
                vectorizer_config=vectorizer_params,
                build_bm25_flag=use_bm25,
            )
            if vec_result.get("error"):
                raise RuntimeError(vec_result["error"])

            graph_summaries = []
            if also_build_graph:
                progress_cb(70, "向量库构建完成，正在按本体同步抽取知识图谱...")
                from data_loader import enforce_graph_chunk_limit, load_documents
                from graph_builder import GraphBuilder

                uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
                user = os.getenv("NEO4J_USER", "neo4j")
                pwd = os.getenv("NEO4J_PASSWORD", "password")
                loaded = load_documents(
                    os.path.dirname(saved_paths[0]),
                    chunk_sizes=[max(4000, max(chunk_sizes))],
                    specific_files=saved_paths,
                )
                by_source: Dict[str, List[str]] = {}
                for doc in loaded:
                    by_source.setdefault(doc.get("source") or "doc", []).append(doc["text"])

                for src_name, texts in by_source.items():
                    try:
                        enforce_graph_chunk_limit("\n\n".join(texts), 4000)
                    except ValueError as e:
                        raise RuntimeError(f"{src_name}: {e}") from e

                with GraphBuilder(uri, user, pwd, chunk_size=4000) as builder:
                    for src_name, texts in by_source.items():
                        gres = asyncio.run(
                            builder.build_from_text(
                                "\n\n".join(texts),
                                source=f"{tenant_id}:{src_name}",
                                tenant_id=tenant_id,
                            )
                        )
                        graph_summaries.append({
                            "source": src_name,
                            "unique_entities": gres.unique_entities,
                            "unique_relations": gres.unique_relations,
                            "ontology": f"{gres.ontology_name}@{gres.ontology_version}",
                        })

            progress_cb(100, "构建任务完成")
            return {"corpus": vec_result, "graph": graph_summaries}
        finally:
            if tmp_dir and os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir, ignore_errors=True)

    if job_type == "build_graph":
        from graph_builder import GraphBuilder

        text = payload["text"]
        source = payload.get("source", "unknown")
        chunk_size = int(payload.get("chunk_size", 4000))
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        pwd = os.getenv("NEO4J_PASSWORD", "password")

        def _on_chunk(idx: int, total: int, msg: str):
            pct = 10 + int(((idx + 1) / max(1, total)) * 85)
            progress_cb(min(95, pct), msg)

        progress_cb(10, "按租户 Ontology 开始抽取知识图谱...")
        with GraphBuilder(uri, user, pwd, chunk_size=chunk_size) as builder:
            gres = asyncio.run(
                builder.build_from_text(
                    text=text,
                    source=f"{tenant_id}:{source}",
                    progress_callback=_on_chunk,
                    tenant_id=tenant_id,
                )
            )
        progress_cb(100, "知识图谱构建完成")
        return {
            "status": "success" if not gres.errors else "partial_success",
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
        }

    raise ValueError(f"Unsupported job_type: {job_type}")


# --- Job Queue Manager ----------------------------------------------------

class JobQueue:
    """Unified Local / Redis distributed job queue."""

    def __init__(self):
        self._lock = threading.Lock()
        # tenant_id -> {job_id: record} (least-recently-updated first)
        self._local_jobs: Dict[str, "OrderedDict[str, dict]"] = {}
        self._max_jobs_per_tenant = max(1, int(os.getenv("LOCAL_JOB_HISTORY_PER_TENANT", "200")))
        self._max_inflight_per_tenant = max(1, int(os.getenv("LOCAL_JOB_MAX_INFLIGHT_PER_TENANT", "50")))
        self._pool: Optional[ThreadPoolExecutor] = None
        self._redis_conn = _RedisConnector("JobQueue", connect_timeout=2.0)

    def _get_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                workers = max(1, int(os.getenv("LOCAL_JOB_WORKERS", "4")))
                self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="byrag-job")
            return self._pool

    def _get_redis(self):
        """Return a live Redis client, or ``None`` (local mode / outage cooldown) without blocking."""
        if os.getenv("JOB_BACKEND", "local").strip().lower() != "redis":
            return None
        if not os.getenv("REDIS_URL", "").strip():
            return None
        return self._redis_conn.get()

    def _redis_call(self, op: Callable[[Any], Any], default: Any = None) -> Any:
        """Run one Redis operation; on failure enter the backoff cooldown and return ``default``."""
        r = self._get_redis()
        if r is None:
            return default
        try:
            return op(r)
        except Exception as e:
            self._redis_conn.mark_unavailable(e)
            return default

    @property
    def active_backend(self) -> str:
        return "redis" if self._get_redis() is not None else "local"

    def _save_job(self, record: dict) -> None:
        if self._get_redis() is not None and self._redis_call(lambda r: self._save_job_redis(r, record)):
            return
        self._save_job_local(record)

    @staticmethod
    def _save_job_redis(r, record: dict) -> bool:
        key = f"{_REDIS_JOB_PREFIX}{record['job_id']}"
        r.setex(key, 86400, json.dumps(record, ensure_ascii=False))
        r.lrem(f"{_REDIS_TENANT_INDEX_PREFIX}{record['tenant_id']}", 0, record["job_id"])
        r.lpush(f"{_REDIS_TENANT_INDEX_PREFIX}{record['tenant_id']}", record["job_id"])
        r.ltrim(f"{_REDIS_TENANT_INDEX_PREFIX}{record['tenant_id']}", 0, 99)
        return True

    def _save_job_local(self, record: dict) -> None:
        with self._lock:
            jobs = self._local_jobs.setdefault(record["tenant_id"], OrderedDict())
            jobs[record["job_id"]] = dict(record)
            jobs.move_to_end(record["job_id"])
            # Bounded PER-TENANT history: evict only finished jobs, least-recently-updated
            # first, and never a queued/running record (other tenants are never touched).
            while len(jobs) > self._max_jobs_per_tenant:
                victim = next(
                    (jid for jid, j in jobs.items() if j.get("status") not in _ACTIVE_STATUSES),
                    None,
                )
                if victim is None:
                    break
                jobs.pop(victim, None)

    def _ensure_local_capacity(self, tenant_id: str) -> None:
        with self._lock:
            jobs = self._local_jobs.get(tenant_id) or {}
            inflight = sum(1 for j in jobs.values() if j.get("status") in _ACTIVE_STATUSES)
        if inflight >= self._max_inflight_per_tenant:
            raise JobQueueFullError(
                f"Too many in-flight jobs for this tenant ({inflight}); retry once some finish."
            )

    def submit(self, job_type: str, tenant_id: str, payload: dict) -> dict:
        """Enqueue a job for local or distributed worker execution.

        Raises ``JobQueueFullError`` when the tenant's local in-flight queue is full.
        """
        if self._get_redis() is None:
            self._ensure_local_capacity(tenant_id)
        job_id = uuid.uuid4().hex[:16]
        record = {
            "job_id": job_id,
            "job_type": job_type,
            "tenant_id": tenant_id,
            "status": "queued",
            "progress": 0,
            "message": "任务已入队，等待执行",
            "worker_id": None,
            "created_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
            "duration_seconds": None,
            "result": None,
            "error": None,
        }
        self._save_job(record)

        r = self._get_redis()
        if r is not None:
            envelope = json.dumps(
                {"job_id": job_id, "job_type": job_type, "tenant_id": tenant_id, "payload": payload},
                ensure_ascii=False,
            )
            if not self._redis_call(lambda client: client.lpush(_REDIS_QUEUE_KEY, envelope)):
                # Redis failed after the record was saved -> run locally instead of losing the job.
                self._save_job_local(record)
                self._get_pool().submit(self._run_job_record, record, payload)
        else:
            self._get_pool().submit(self._run_job_record, record, payload)

        return record

    def _run_job_record(self, record: dict, payload: dict) -> None:
        start = time.perf_counter()
        record["status"] = "running"
        record["worker_id"] = NODE_ID
        record["progress"] = 5
        record["message"] = f"节点 {NODE_ID} 正在执行"
        record["updated_at"] = _utc_now_iso()
        self._save_job(record)

        def _progress(pct: int, msg: str):
            record["progress"] = max(0, min(100, int(pct)))
            record["message"] = msg
            record["updated_at"] = _utc_now_iso()
            self._save_job(record)

        try:
            res = execute_job_payload(record["job_type"], record["tenant_id"], payload, _progress)
            record["status"] = "completed"
            record["progress"] = 100
            record["result"] = res
            record["duration_seconds"] = round(time.perf_counter() - start, 3)
            record["updated_at"] = _utc_now_iso()
            self._save_job(record)
        except Exception as e:
            logger.exception("Job %s failed on %s", record["job_id"], NODE_ID)
            record["status"] = "failed"
            record["error"] = str(e)
            record["message"] = f"执行失败: {e}"
            record["duration_seconds"] = round(time.perf_counter() - start, 3)
            record["updated_at"] = _utc_now_iso()
            self._save_job(record)

    def _get_local_job(self, job_id: str, tenant_id: str) -> Optional[dict]:
        with self._lock:
            rec = (self._local_jobs.get(tenant_id) or {}).get(job_id)
        return dict(rec) if rec else None

    def get_job(self, job_id: str, tenant_id: str) -> Optional[dict]:
        rec = None
        if self._get_redis() is not None:
            raw = self._redis_call(lambda r: r.get(f"{_REDIS_JOB_PREFIX}{job_id}"))
            rec = json.loads(raw) if raw else None
        if rec is None:
            # Redis unavailable, or a job that ran in the local pool after a Redis failure.
            rec = self._get_local_job(job_id, tenant_id)

        if rec is None or rec.get("tenant_id") != tenant_id:
            return None
        return rec

    def list_jobs(self, tenant_id: str, limit: int = 30) -> List[dict]:
        if self._get_redis() is not None:
            ids = self._redis_call(lambda r: r.lrange(f"{_REDIS_TENANT_INDEX_PREFIX}{tenant_id}", 0, limit - 1))
            if ids:
                # One MGET instead of N sequential GETs.
                raws = self._redis_call(lambda r: r.mget(*[f"{_REDIS_JOB_PREFIX}{jid}" for jid in ids])) or []
                return [json.loads(raw) for raw in raws if raw]
            if ids is not None:
                return []  # Redis is healthy and this tenant has no jobs there

        # Redis unavailable (cooldown) or failed mid-call -> local records, if any.
        with self._lock:
            matched = [dict(j) for j in (self._local_jobs.get(tenant_id) or {}).values()]
        matched.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return matched[:limit]

    def active_workers(self) -> List[dict]:
        """List active worker nodes (in Redis cluster mode via heartbeats, or local node)."""
        if self._get_redis() is not None:
            keys = self._redis_call(lambda r: list(r.scan_iter(f"{_REDIS_WORKER_HEARTBEAT_PREFIX}*")))
            if keys is not None:
                # One MGET for every heartbeat instead of a GET per key.
                raws = self._redis_call(lambda r: r.mget(*keys)) if keys else []
                workers = []
                for raw in raws or []:
                    if raw:
                        try:
                            workers.append(json.loads(raw))
                        except Exception:
                            pass
                return workers
        return [
            {
                "worker_id": NODE_ID,
                "mode": "local_thread_pool",
                "concurrency": int(os.getenv("LOCAL_JOB_WORKERS", "4")),
                "status": "online",
            }
        ]

    def run_redis_worker_loop(self, stop_event: Optional[threading.Event] = None) -> None:
        """Blocking worker loop executed by standalone ``worker.py`` nodes."""
        if self._get_redis() is None:
            raise RuntimeError("Redis backend is required to run standalone worker. Set JOB_BACKEND=redis and REDIS_URL.")

        logger.info("Worker %s started listening on Redis queue '%s'", NODE_ID, _REDIS_QUEUE_KEY)
        hb_key = f"{_REDIS_WORKER_HEARTBEAT_PREFIX}{NODE_ID}"

        while not (stop_event and stop_event.is_set()):
            r = self._get_redis()
            if r is None:
                # Redis is down: wait for the connector's cooldown instead of spinning.
                if stop_event is not None:
                    stop_event.wait(5.0)
                else:
                    time.sleep(5.0)
                continue
            try:
                # Publish worker heartbeat with 20s TTL
                r.setex(
                    hb_key,
                    20,
                    json.dumps(
                        {
                            "worker_id": NODE_ID,
                            "mode": "redis_distributed_worker",
                            "status": "online",
                            "last_seen": _utc_now_iso(),
                        }
                    ),
                )
                item = r.brpop(_REDIS_QUEUE_KEY, timeout=3)
            except Exception as e:
                self._redis_conn.mark_unavailable(e)
                logger.warning("Worker %s lost its Redis connection (%s)", NODE_ID, e)
                continue
            if not item:
                continue
            _, raw_env = item
            try:
                env = json.loads(raw_env)
                job_id = env["job_id"]
                existing_raw = r.get(f"{_REDIS_JOB_PREFIX}{job_id}")
                record = json.loads(existing_raw) if existing_raw else {
                    "job_id": job_id,
                    "job_type": env["job_type"],
                    "tenant_id": env["tenant_id"],
                    "status": "queued",
                    "progress": 0,
                    "message": "",
                    "created_at": _utc_now_iso(),
                }
                self._run_job_record(record, env["payload"])
            except Exception:
                logger.exception("Worker %s failed processing queue item", NODE_ID)


# Global singleton
job_queue = JobQueue()
