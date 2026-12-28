"""Local thread pool or Redis-backed jobs with leases and recovery."""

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
from pathlib import Path
from typing import Callable, Dict, List, Optional

from redis.exceptions import RedisError

import redis_jobs as delivery
from corpus_store import CorpusCancelled
from model_config import model_profile

logger = logging.getLogger(__name__)

NODE_ID = os.getenv("NODE_ID") or f"{socket.gethostname()}-{os.getpid()}"


class QueueUnavailable(RuntimeError):
    """The configured backend cannot accept durable jobs."""


def _cleanup_inputs(tenant_id, payload):
    if not payload.get("tmp_dir"):
        return
    from core_logic import get_tenant_paths

    root = Path(get_tenant_paths(tenant_id).tenant_dir, ".job_staging").resolve()
    path = Path(payload["tmp_dir"])
    if path.resolve().parent == root and not path.is_symlink() and path.name.startswith("job_"):
        shutil.rmtree(path, ignore_errors=True)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# --- Job Execution Handlers (shared by local pool & remote worker.py) -----

def execute_job_payload(job_type: str, tenant_id: str, payload: dict, progress_cb: Callable[[int, str], None]) -> dict:
    """Execute a registered background job type synchronously inside a worker thread/process."""
    if job_type == "build_corpus":
        from core_logic import handle_document_processing_pipeline

        saved_paths = payload["saved_paths"]
        chunk_sizes = payload.get("chunk_sizes") or [1000]
        from model_config import embedding_params
        vectorizer_params = embedding_params()
        use_bm25 = payload.get("use_bm25")
        also_build_graph = bool(payload.get("also_build_graph", False))

        progress_cb(15, f"开始处理 {len(saved_paths)} 个文档，生成 Q2Q 问题并向量化...")
        vec_result = handle_document_processing_pipeline(
            tenant_id=tenant_id,
            uploaded_file_paths_list=saved_paths,
            chunk_sizes_list=chunk_sizes,
            vectorizer_config=vectorizer_params,
            build_bm25_flag=use_bm25,
            corpus_epoch=payload.get("corpus_epoch", "initial"),
            before_publish=lambda: progress_cb(65, "向量已写入，正在发布知识库版本。"),
        )
        if vec_result.get("error"):
            raise RuntimeError(vec_result["error"])

        graph_summaries = []
        if also_build_graph:
            progress_cb(70, "向量库构建完成，正在按本体同步抽取知识图谱...")
            from data_loader import load_documents
            from graph_builder import GraphBuilder

            uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
            user = os.getenv("NEO4J_USER", "neo4j")
            pwd = os.getenv("NEO4J_PASSWORD", "")
            loaded = load_documents(
                os.path.dirname(saved_paths[0]),
                chunk_sizes=[max(4000, max(chunk_sizes))],
                specific_files=saved_paths,
            )
            by_source: Dict[str, List[str]] = {}
            for doc in loaded:
                by_source.setdefault(doc.get("source") or "doc", []).append(doc["text"])

            with GraphBuilder(uri, user, pwd, chunk_size=4000) as builder:
                for original, texts in by_source.items():
                    src_name = vec_result.get("published_names", {}).get(original, original)
                    progress_cb(75, "正在处理文档图谱。")
                    gres = asyncio.run(
                        builder.build_from_text(
                            "\n\n".join(texts),
                            source=f"{tenant_id}:{src_name}",
                            tenant_id=tenant_id,
                        )
                    )
                    graph_summaries.append({
                        "source": src_name,
                        "status": gres.status,
                        "failed_chunks": len(gres.errors),
                        "unique_entities": gres.unique_entities,
                        "unique_relations": gres.unique_relations,
                        "ontology": f"{gres.ontology_name}@{gres.ontology_version}",
                    })

        if also_build_graph and (not graph_summaries or any(g["failed_chunks"] for g in graph_summaries)):
            progress_cb(100, "向量索引已更新，部分或全部图谱抽取失败，请检查生成模型。")
            return {"status": "partial_success", "corpus": vec_result, "graph": graph_summaries}
        progress_cb(100, "构建任务完成")
        return {"status": "success", "corpus": vec_result, "graph": graph_summaries}

    if job_type == "build_graph":
        from graph_builder import GraphBuilder

        text = payload["text"]
        source = payload.get("source", "unknown")
        chunk_size = int(payload.get("chunk_size", 4000))
        uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        user = os.getenv("NEO4J_USER", "neo4j")
        pwd = os.getenv("NEO4J_PASSWORD", "")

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
        if gres.status == "failed":
            raise RuntimeError("全部图谱分块抽取失败，请检查生成模型和接口配置。")
        progress_cb(100, "部分图谱分块抽取失败" if gres.errors else "知识图谱构建完成")
        return {
            "status": gres.status,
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
            raise QueueUnavailable("Set REDIS_URL for distributed jobs.")
        with self._lock:
            if self._redis is not None and self._redis_url_checked == url:
                return self._redis
            try:
                import redis
                client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=2.0,
                                              socket_timeout=4, health_check_interval=15)
                client.ping()
            except (RedisError, ValueError) as exc:
                raise QueueUnavailable("Redis job queue unavailable.") from exc
            self._redis = client
            self._redis_url_checked = url
            return client

    @property
    def active_backend(self) -> str:
        return "redis" if self._get_redis() is not None else "local"

    def _save_local(self, record):
        with self._lock:
            self._local_jobs[record["job_id"]] = dict(record)
            if len(self._local_jobs) > 200:
                oldest_key = next((k for k, v in self._local_jobs.items()
                                   if v["status"] not in {"running", "queued"}), None)
                if oldest_key:
                    self._local_jobs.pop(oldest_key, None)

    def submit(self, job_type: str, tenant_id: str, payload: dict) -> dict:
        """Enqueue a job for local or distributed worker execution."""
        payload = dict(payload)
        if job_type == "build_corpus":
            from core_logic import get_tenant_paths

            payload.pop("vectorizer_params", None)
            payload.setdefault("corpus_epoch", get_tenant_paths(tenant_id).epoch())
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
        r = self._get_redis()
        if r is not None:
            delivery.enqueue(r, record, payload)
        else:
            self._save_local(record)
            self._get_pool().submit(self._run_job_record, dict(record), payload)
        return record

    def _run_job_record(self, record: dict, payload: dict, lease=None) -> None:
        start = time.perf_counter()
        save = lease.save if lease else self._save_local
        attempt = lease.attempt if lease else 1
        maximum = max(1, int(os.getenv("JOB_MAX_ATTEMPTS", "3"))) if lease else 1
        record.update(status="running", worker_id=NODE_ID, progress=5, attempt=attempt,
                      message=f"正在执行第 {attempt} 次尝试", error=None, updated_at=_utc_now_iso())
        save(record)

        def _progress(pct, msg):
            record.update(progress=max(0, min(100, int(pct))), message=msg, updated_at=_utc_now_iso())
            save(record)

        try:
            if attempt > maximum:
                raise RuntimeError("Too many interrupted deliveries.")
            result = execute_job_payload(record["job_type"], record["tenant_id"], payload, _progress)
            partial = result.get("status") == "partial_success"
            record.update(status="partial_success" if partial else "completed", progress=100, result=result)
        except (delivery.LostLease, RedisError):
            raise
        except CorpusCancelled:
            record.update(status="cancelled", message="提交任务后知识库已清空，本次上传已取消。")
        except Exception as exc:
            retry = attempt < maximum and not isinstance(exc, (ValueError, FileNotFoundError))
            logger.warning("Job %s attempt %d failed (%s)", record["job_id"], attempt, type(exc).__name__)
            record.update(status="retrying" if retry else "failed", error=type(exc).__name__,
                          message="暂时失败，等待重试" if retry else "任务失败，请检查数据和服务端配置。")
        record.update(duration_seconds=round(time.perf_counter() - start, 3), updated_at=_utc_now_iso())
        save(record)
        if record["status"] != "retrying":
            _cleanup_inputs(record["tenant_id"], payload)

    def get_job(self, job_id: str, tenant_id: str) -> Optional[dict]:
        r = self._get_redis()
        if r is not None:
            raw = r.get(f"{delivery.STATE}{job_id}")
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
            ids = r.lrange(f"{delivery.TENANT}{tenant_id}", 0, limit - 1)
            jobs = []
            for jid in ids:
                raw = r.get(f"{delivery.STATE}{jid}")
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
            for key in r.scan_iter(f"{delivery.HEARTBEAT}*"):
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
                "mode": "local_thread_pool", "model_profile": model_profile(),
                "concurrency": int(os.getenv("LOCAL_JOB_WORKERS", "4")),
                "status": "online",
            }
        ]

    def run_redis_worker_loop(self, stop_event: Optional[threading.Event] = None) -> None:
        """Blocking worker loop executed by standalone ``worker.py`` nodes."""
        r = self._get_redis()
        if r is None:
            raise RuntimeError("Redis backend is required to run standalone worker. Set JOB_BACKEND=redis and REDIS_URL.")

        stop = stop_event or threading.Event()
        shutdown = threading.Event()
        ttl = max(2, int(os.getenv("JOB_HEARTBEAT_TTL", "20")))
        interval = min(5.0, ttl / 3, delivery.lease_seconds() / 3)
        hb_key = delivery.HEARTBEAT + NODE_ID
        current = None
        profile = model_profile()

        def pulse():
            while not shutdown.is_set():
                try:
                    lease = current
                    if lease is not None:
                        lease.renew()
                    r.setex(hb_key, ttl, json.dumps({
                        "worker_id": NODE_ID, "mode": "redis_distributed_worker", "model_profile": profile,
                        "status": "busy" if lease is not None else "online", "last_seen": _utc_now_iso(),
                    }))
                except RedisError as exc:
                    logger.warning("Worker heartbeat failed (%s)", type(exc).__name__)
                shutdown.wait(interval)

        thread = threading.Thread(target=pulse, daemon=True, name="byrag-worker-heartbeat")
        thread.start()
        try:
            while not stop.is_set():
                try:
                    current = delivery.claim(r)
                    if current is None:
                        stop.wait(0.25)
                        continue
                    env = current.envelope
                    raw = r.get(delivery.STATE + current.job_id)
                    try:
                        saved = json.loads(raw) if raw else None
                    except ValueError:
                        saved = None
                    record = saved if isinstance(saved, dict) and saved.get("tenant_id") == env["tenant_id"] else {
                        "job_id": current.job_id, "tenant_id": env["tenant_id"], "job_type": env["job_type"],
                        "created_at": _utc_now_iso(),
                    }
                    self._run_job_record(record, env["payload"], current)
                except delivery.LostLease:
                    logger.info("Task lease transferred to another worker")
                except Exception as exc:
                    logger.warning("Worker interrupted (%s). Pending delivery can be reclaimed.", type(exc).__name__)
                    stop.wait(1)
                finally:
                    current = None
        finally:
            shutdown.set()
            thread.join(timeout=6)
            try:
                r.delete(hb_key)
            except RedisError:
                pass


job_queue = JobQueue()
