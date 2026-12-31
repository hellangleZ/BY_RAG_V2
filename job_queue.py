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
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

NODE_ID = os.getenv("NODE_ID") or f"{socket.gethostname()}-{os.getpid()}"
_REDIS_QUEUE_KEY = "byrag:jobs:queue"
_REDIS_JOB_PREFIX = "byrag:jobs:state:"
_REDIS_TENANT_INDEX_PREFIX = "byrag:jobs:tenant:"
_REDIS_WORKER_HEARTBEAT_PREFIX = "byrag:workers:hb:"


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
        self._local_jobs: Dict[str, dict] = {}
        self._pool: Optional[ThreadPoolExecutor] = None
        self._redis = None
        self._redis_url_checked: Optional[str] = None

    def _get_pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._pool is None:
                workers = max(1, int(os.getenv("LOCAL_JOB_WORKERS", "4")))
                self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="byrag-job")
            return self._pool

    def _get_redis(self):
        if os.getenv("JOB_BACKEND", "local").strip().lower() != "redis":
            return None
        url = os.getenv("REDIS_URL", "").strip()
        if not url:
            return None
        with self._lock:
            if self._redis is not None and self._redis_url_checked == url:
                return self._redis
            self._redis_url_checked = url
            try:
                import redis
                client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=2.0)
                client.ping()
                self._redis = client
                logger.info("JobQueue connected to Redis distributed backend (%s)", url)
            except Exception as e:
                logger.warning("Redis JobQueue unavailable (%s); falling back to local pool", e)
                self._redis = None
            return self._redis

    @property
    def active_backend(self) -> str:
        return "redis" if self._get_redis() is not None else "local"

    def _save_job(self, record: dict) -> None:
        r = self._get_redis()
        if r is not None:
            key = f"{_REDIS_JOB_PREFIX}{record['job_id']}"
            r.setex(key, 86400, json.dumps(record, ensure_ascii=False))
            r.lrem(f"{_REDIS_TENANT_INDEX_PREFIX}{record['tenant_id']}", 0, record["job_id"])
            r.lpush(f"{_REDIS_TENANT_INDEX_PREFIX}{record['tenant_id']}", record["job_id"])
            r.ltrim(f"{_REDIS_TENANT_INDEX_PREFIX}{record['tenant_id']}", 0, 99)
        else:
            with self._lock:
                self._local_jobs[record["job_id"]] = dict(record)
                # Keep bounded in-memory job history (last 200 jobs)
                if len(self._local_jobs) > 200:
                    oldest_key = next(iter(self._local_jobs))
                    self._local_jobs.pop(oldest_key, None)

    def submit(self, job_type: str, tenant_id: str, payload: dict) -> dict:
        """Enqueue a job for local or distributed worker execution."""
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
            r.lpush(_REDIS_QUEUE_KEY, envelope)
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

    def get_job(self, job_id: str, tenant_id: str) -> Optional[dict]:
        r = self._get_redis()
        if r is not None:
            raw = r.get(f"{_REDIS_JOB_PREFIX}{job_id}")
            if not raw:
                return None
            rec = json.loads(raw)
        else:
            with self._lock:
                rec = self._local_jobs.get(job_id)
                rec = dict(rec) if rec else None

        if rec is None or rec.get("tenant_id") != tenant_id:
            return None
        return rec

    def list_jobs(self, tenant_id: str, limit: int = 30) -> List[dict]:
        r = self._get_redis()
        if r is not None:
            ids = r.lrange(f"{_REDIS_TENANT_INDEX_PREFIX}{tenant_id}", 0, limit - 1)
            jobs = []
            for jid in ids:
                raw = r.get(f"{_REDIS_JOB_PREFIX}{jid}")
                if raw:
                    jobs.append(json.loads(raw))
            return jobs

        with self._lock:
            matched = [dict(j) for j in self._local_jobs.values() if j.get("tenant_id") == tenant_id]
        matched.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return matched[:limit]

    def active_workers(self) -> List[dict]:
        """List active worker nodes (in Redis cluster mode via heartbeats, or local node)."""
        r = self._get_redis()
        if r is not None:
            workers = []
            for key in r.scan_iter(f"{_REDIS_WORKER_HEARTBEAT_PREFIX}*"):
                raw = r.get(key)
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
        r = self._get_redis()
        if r is None:
            raise RuntimeError("Redis backend is required to run standalone worker. Set JOB_BACKEND=redis and REDIS_URL.")

        logger.info("Worker %s started listening on Redis queue '%s'", NODE_ID, _REDIS_QUEUE_KEY)
        hb_key = f"{_REDIS_WORKER_HEARTBEAT_PREFIX}{NODE_ID}"

        while not (stop_event and stop_event.is_set()):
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
