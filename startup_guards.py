"""Startup safety checks for multi-process deployments.

Several pieces of state are per-process: the JWT signing secret falls back to a
random ephemeral value (``auth.py``), the ``local`` job backend keeps job records in
an in-process dict (``job_queue.py``), per-tenant locks are per-process
(``core_logic.py``) and metrics are process-local. Running more than one worker
process therefore requires explicit configuration; this module detects a
multi-process launch and fails fast instead of producing random 401s, 404 job
lookups and racing builds.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import re
import subprocess
from typing import Optional

logger = logging.getLogger(__name__)

# uvicorn `--workers N` / gunicorn `-w N` / `--workers=N`
_WORKERS_RE = re.compile(r"(?:--workers|-w)(?:=|\s+)(\d+)")
_UNSAFE_OVERRIDE = "ALLOW_UNSAFE_MULTI_WORKER"


def _parent_command_line() -> str:
    """Best-effort command line of the parent process (empty string if unavailable)."""
    ppid = os.getppid()
    try:
        with open(f"/proc/{ppid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["ps", "-o", "command=", "-p", str(ppid)],
            capture_output=True, text=True, timeout=3, check=False,
        )
        return result.stdout or ""
    except Exception:  # noqa: BLE001 - never let diagnostics break startup
        return ""


def detect_worker_count() -> int:
    """Return the number of uvicorn/gunicorn worker processes serving this app.

    Order: ``API_WORKERS`` (explicit override) -> ``WEB_CONCURRENCY`` (gunicorn /
    uvicorn) -> ``--workers N`` on the parent's command line when running inside a
    spawned child. Falls back to ``1`` when nothing indicates otherwise.
    """
    for var in ("API_WORKERS", "WEB_CONCURRENCY"):
        raw = os.getenv(var, "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                logger.warning("Ignoring non-integer %s=%r", var, raw)

    if multiprocessing.parent_process() is None:
        return 1  # plain single process

    match = _WORKERS_RE.search(_parent_command_line())
    if match:
        return max(1, int(match.group(1)))

    logger.warning(
        "Running inside a spawned child process but could not determine the worker count; "
        "assuming 1. Set API_WORKERS to make the multi-process safety checks explicit."
    )
    return 1


def enforce_multi_process_safety(worker_count: Optional[int] = None) -> None:
    """Raise ``RuntimeError`` when more than one worker process is configured unsafely.

    Multi-worker mode requires ``AUTH_SECRET_KEY`` (shared JWT secret) and a reachable
    Redis job backend (``JOB_BACKEND=redis`` + ``REDIS_URL``). Set
    ``ALLOW_UNSAFE_MULTI_WORKER=1`` to downgrade the refusal to a warning.
    """
    workers = detect_worker_count() if worker_count is None else max(1, int(worker_count))
    if workers <= 1:
        return

    problems = []
    if not os.getenv("AUTH_SECRET_KEY"):
        problems.append(
            "AUTH_SECRET_KEY is unset (every worker would sign JWTs with its own random secret)"
        )

    backend = os.getenv("JOB_BACKEND", "local").strip().lower()
    if backend != "redis" or not os.getenv("REDIS_URL", "").strip():
        problems.append(
            "JOB_BACKEND is not 'redis' with REDIS_URL set (job status would be per-process)"
        )
    else:
        from job_queue import job_queue
        if job_queue._get_redis() is None:
            problems.append(
                "Redis is unreachable at startup (the job queue would silently fall back "
                "to per-process local pools)"
            )

    if not problems:
        logger.info("Multi-process mode enabled with %d workers; shared auth secret and Redis job queue verified.", workers)
        return

    message = (
        f"Refusing to start with {workers} worker processes: " + "; ".join(problems)
        + ". Run a single worker (scale with more containers) or fix the configuration."
    )
    if os.getenv(_UNSAFE_OVERRIDE, "0") == "1":
        logger.warning("%s (overridden via %s=1)", message, _UNSAFE_OVERRIDE)
        return
    raise RuntimeError(message)
