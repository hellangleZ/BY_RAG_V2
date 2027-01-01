"""Separate-process scenarios: rate limiting (429), Neo4j offline fallback, and Redis cross-process jobs."""

from __future__ import annotations

import json
import os
import socket
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from fake_redis import FakeRedisServer
from mock_upstreams import MockUpstreamServer
from parity_common import (
    DEFAULT_PASSWORD, ScenarioRunner, ServerProcess, SkippedTest, WorkerProcess, free_port,
    register_and_login,
)


def run_separate_server_scenarios(
    runner: ScenarioRunner,
    bin_path: Path,
    mock: MockUpstreamServer,
    tmp_root: Path,
    base_extra_env: Dict[str, str],
) -> None:
    def scenario_rate_limit() -> None:
        # Spawn a separate server WITHOUT DISABLE_RATE_LIMIT to verify slowapi-equivalent 429s.
        rl_dir = Path(tempfile.mkdtemp(prefix="rl_srv_", dir=str(tmp_root)))
        srv = ServerProcess(bin_path, mock, rl_dir, extra_env={
            **base_extra_env,
            "DISABLE_RATE_LIMIT": "0",
            "RATE_LIMIT_QUERY_PER_MINUTE": "3",
            "RATE_LIMIT_BUILD_PER_MINUTE": "2",
        }, tag="rl_server")
        try:
            client = srv.start()
            _, tok = register_and_login(client, "ratelimit_u", DEFAULT_PASSWORD)
            got_429 = False
            for i in range(12):
                r = client.post("/api/query", {"question": f"rate limit test {i}"}, token=tok)
                if r.status == 429:
                    got_429 = True
                    break
                assert r.status != 500, f"unexpected 500 during rate limit burst: {r.text()}"
            assert got_429, "expected HTTP 429 after exceeding query rate limit when DISABLE_RATE_LIMIT is not set to 1"
        finally:
            srv.stop()

    runner.run("Rate limiting returns HTTP 429 when DISABLE_RATE_LIMIT is unset", scenario_rate_limit)

    def scenario_neo4j_offline_fallback() -> None:
        off_dir = Path(tempfile.mkdtemp(prefix="off_srv_", dir=str(tmp_root)))
        # Point Neo4j HTTP at a closed local port and bolt at a closed local port → unreachable
        dead_port = free_port()
        srv = ServerProcess(bin_path, mock, off_dir, extra_env={
            **base_extra_env,
            "NEO4J_HTTP_URL": f"http://127.0.0.1:{dead_port}/neo4j/db/neo4j/tx/commit",
            "NEO4J_URI": f"bolt://127.0.0.1:{dead_port}",
        }, tag="offline_neo4j_server")
        try:
            client = srv.start()
            _, tok = register_and_login(client, "neo_offline_u", DEFAULT_PASSWORD)
            gs = client.get("/graph/stats", token=tok)
            assert gs.status == 200 and gs.json()["neo4j_available"] is False and gs.json()["total_entities"] == 0, f"offline /graph/stats fallback: {gs.status} {gs.text()}"
            gd = client.get("/graph/data?limit=120", token=tok)
            assert gd.status == 200 and gd.json()["neo4j_available"] is False and gd.json()["entities"] == [] and "color_map" in gd.json(), f"offline /graph/data fallback: {gd.text()}"
            docs = client.get("/graph/documents", token=tok)
            assert docs.status == 200 and docs.json()["neo4j_available"] is False and docs.json()["sources"] == [], f"offline /graph/documents fallback: {docs.text()}"
            gh = client.get("/graph/health", token=tok)
            assert gh.status == 200 and gh.json()["neo4j_available"] is False, f"/graph/health offline: {gh.text()}"
        finally:
            srv.stop()

    runner.run("Neo4j offline graceful fallback: /graph/stats, /graph/data, /graph/documents, /graph/health", scenario_neo4j_offline_fallback)


def run_redis_distributed_scenario(
    runner: ScenarioRunner,
    bin_path: Path,
    worker_bin_path: Path,
    mock: MockUpstreamServer,
    tmp_root: Path,
    redis_url_arg: Optional[str],
    skip_redis: bool,
) -> None:
    def scenario_redis_cross_process() -> None:
        if skip_redis:
            raise SkippedTest("skipped via --skip-redis")

        fake_srv: Optional[FakeRedisServer] = None
        redis_url = redis_url_arg
        if not redis_url:
            fake_srv = FakeRedisServer(port=0)
            fake_srv.start_background()
            redis_url = fake_srv.url

        r_dir = Path(tempfile.mkdtemp(prefix="redis_srv_", dir=str(tmp_root)))
        shared_tenant_root = str(r_dir / "shared_tenant_data")
        extra_env = {
            "JOB_BACKEND": "redis",
            "REDIS_URL": redis_url,
            "TENANT_DATA_ROOT": shared_tenant_root,
            "NODE_ROLE": "api",
        }
        api_srv = ServerProcess(bin_path, mock, r_dir, extra_env=extra_env, tag="redis_api_server")
        worker: Optional[WorkerProcess] = None
        try:
            client = api_srv.start()
            _, tok = register_and_login(client, "redis_jobs_u", DEFAULT_PASSWORD)

            # Verify API reports redis backend in cluster status
            cs = client.get("/api/cluster/status", token=tok)
            assert cs.status == 200, f"cluster status in redis mode failed: {cs.status} {cs.text()}"
            backend = cs.json().get("job_queue_backend")
            assert backend == "redis", f"expected job_queue_backend='redis' when JOB_BACKEND=redis REDIS_URL set, got {backend!r}"

            # Submit build job
            sub = client.multipart("POST", "/api/jobs/build", tok, {
                "chunk_sizes": "500", "use_bm25": "true", "also_build_graph": "false",
            }, [("files", "redis_doc.txt", b"Redis distributed job test content.", "text/plain")])
            assert sub.status == 202, f"redis job submit must be 202: {sub.status} {sub.text()}"
            jid = sub.json()["job_id"]

            # Verify Redis state key written: byrag:jobs:state:<job_id>
            def redis_cli(cmd: List[str]) -> Any:
                return raw_redis_command(redis_url, cmd)

            raw_state = redis_cli(["GET", f"byrag:jobs:state:{jid}"])
            assert raw_state is not None, f"Redis key byrag:jobs:state:{jid} must exist after submit!"

            # Queue key byrag:jobs:queue should have received the envelope (either still queued or consumed by worker).
            qlen = redis_cli(["LLEN", "byrag:jobs:queue"])
            assert isinstance(qlen, int) and qlen >= 0, "byrag:jobs:queue list key accessible"

            # Start standalone byrag-worker to consume from Redis via BRPOP and update state to completed.
            wenv = dict(os.environ)
            wenv.update(api_srv.build_env())
            worker = WorkerProcess(worker_bin_path, wenv, r_dir, tag="byrag_worker_proc")
            worker.start()

            final: Dict[str, Any] = {}
            deadline = time.time() + 30
            while time.time() < deadline:
                r = client.get(f"/api/jobs/{jid}", token=tok)
                if r.status == 200:
                    final = r.json()
                    if final.get("status") in ("completed", "failed"):
                        break
                time.sleep(0.2)
            assert final.get("status") == "completed", f"cross-process byrag-worker must complete job in 30s, final={final}; worker log: {worker.log_path.read_text(errors='replace')[-1500:] if worker.log_path.exists() else ''}"
            assert final.get("progress") == 100, f"completed job progress 100: {final}"
            assert isinstance(final.get("result"), dict) and final["result"].get("corpus"), f"result.corpus populated by worker: {final}"

            # Worker heartbeat key `byrag:workers:hb:*` should be written with 20s TTL (Python job_queue contract)
            keys = redis_cli(["KEYS", "byrag:workers:hb:*"])
            if keys is not None:
                assert isinstance(keys, list) and len(keys) >= 1, "expected worker heartbeat keys byrag:workers:hb:* after worker runs"

            # Cross-tenant isolation still holds in redis mode
            _, other_tok = register_and_login(client, "redis_other_u", DEFAULT_PASSWORD)
            assert client.get(f"/api/jobs/{jid}", token=other_tok).status == 404
        finally:
            if worker is not None:
                worker.stop()
            api_srv.stop()
            if fake_srv is not None:
                fake_srv.stop()

    runner.run("Redis distributed jobs: API + separate byrag-worker cross-process via RESP (LPUSH/BRPOP)", scenario_redis_cross_process)


def raw_redis_command(redis_url: str, cmd: List[str]) -> Any:
    """Send one RESP command directly to a Redis URL (pure stdlib socket)."""
    from urllib.parse import urlparse

    u = urlparse(redis_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 6379

    def enc(args: List[str]) -> bytes:
        out = f"*{len(args)}\r\n".encode()
        for a in args:
            b = a.encode("utf-8")
            out += f"${len(b)}\r\n".encode() + b + b"\r\n"
        return out

    def read_reply(f) -> Any:
        line = f.readline()
        if not line:
            raise ConnectionError("redis closed connection")
        kind, rest = chr(line[0]), line[1:].strip().decode("utf-8", errors="replace")
        if kind == "+":
            return rest
        if kind == "-":
            raise RuntimeError(f"Redis error: {rest}")
        if kind == ":":
            return int(rest)
        if kind == "$":
            n = int(rest)
            if n == -1:
                return None
            data = f.read(n)
            f.read(2)
            return data.decode("utf-8", errors="replace")
        if kind == "*":
            n = int(rest)
            if n == -1:
                return None
            return [read_reply(f) for _ in range(n)]
        raise RuntimeError(f"Unexpected RESP line: {line!r}")

    with socket.create_connection((host, port), timeout=5) as sock:
        f = sock.makefile("rb")
        sock.sendall(enc(cmd))
        return read_reply(f)

