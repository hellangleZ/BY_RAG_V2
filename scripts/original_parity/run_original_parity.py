#!/usr/bin/env python3
"""Out-of-process black-box acceptance suite for the Rust BY_RAG server binary.

Spawns the real `byrag-rag-server` binary (and `byrag-worker` for distributed
Redis-mode jobs) with env vars pointing to a stateful stdlib mock upstream HTTP
server (and an in-process stdlib RESP2 fake Redis for Redis mode). Runs numbered
end-to-end user journeys over real HTTP, printing `[PASS]`/`[FAIL]` per scenario
and exiting non-zero if any scenario fails.

Usage (from repository root):
    python3 scripts/original_parity/run_original_parity.py
    python3 scripts/original_parity/run_original_parity.py --bin rust/target/debug/byrag-rag-server
    python3 scripts/original_parity/run_original_parity.py --redis-url redis://127.0.0.1:6379/0
    python3 scripts/original_parity/run_original_parity.py --skip-redis

Requires only Python 3.9+ standard library.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from mock_upstreams import MockUpstreamServer  # noqa: E402
from parity_common import ScenarioRunner, ServerProcess  # noqa: E402
from scenarios_core import run_main_scenarios  # noqa: E402
from scenarios_extra import run_redis_distributed_scenario, run_separate_server_scenarios  # noqa: E402
from scenarios_domain import run_domain_scenarios  # noqa: E402

# ============================================================================
# Main entry point
# ============================================================================


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Original Python BY_RAG black-box acceptance suite for the Rust server binary.",
    )
    parser.add_argument(
        "--bin",
        default="rust/target/debug/byrag-rag-server",
        help="Path to byrag-rag-server binary (default: rust/target/debug/byrag-rag-server relative to cwd/repo root)",
    )
    parser.add_argument(
        "--worker-bin",
        default="rust/target/debug/byrag-worker",
        help="Path to byrag-worker binary (default: rust/target/debug/byrag-worker)",
    )
    parser.add_argument(
        "--redis-url",
        default=None,
        help="Optional external Redis URL to test distributed jobs against (otherwise an in-process fake Redis is used)",
    )
    parser.add_argument("--skip-redis", action="store_true", help="Skip the Redis cross-process worker scenario")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print full tracebacks on failure")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[2]),
        help="Repository root used to resolve relative --bin / --worker-bin paths",
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()

    def resolve_bin(raw: str, default_rel: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        # Check cwd first, then repo_root / raw, then repo_root / default_rel.
        cwd_p = (Path.cwd() / p).resolve()
        if cwd_p.exists():
            return cwd_p
        repo_p = (repo_root / p).resolve()
        if repo_p.exists():
            return repo_p
        fallback = (repo_root / default_rel).resolve()
        if fallback.exists() and not repo_p.exists():
            return fallback
        return repo_p if str(raw) == default_rel else repo_p

    bin_path = resolve_bin(args.bin, "rust/target/debug/byrag-rag-server")
    worker_bin_path = resolve_bin(args.worker_bin, "rust/target/debug/byrag-worker")

    print("BY_RAG Original Python Parity — Out-of-Process Binary Acceptance Suite", flush=True)
    print(f"  server binary : {bin_path}", flush=True)
    print(f"  worker binary : {worker_bin_path}", flush=True)

    tmp_root = tempfile.mkdtemp(prefix="byrag_original_parity_")
    runner = ScenarioRunner(verbose=args.verbose)
    mock = MockUpstreamServer(port=0, dim=8)
    mock.start_background()
    server: Optional[ServerProcess] = None

    try:
        main_dir = Path(tmp_root) / "main_server"
        main_dir.mkdir(parents=True, exist_ok=True)
        server = ServerProcess(bin_path, mock, main_dir, tag="main_server")
        client = server.start(timeout=30.0)

        run_main_scenarios(
            runner,
            client,
            mock,
            main_dir,
            server,
            bin_path,
            worker_bin_path,
            args.redis_url,
        )

        # Neo4j offline + rate limit separate server runs share mock upstream state
        run_domain_scenarios(
            runner,
            client,
            mock,
            main_dir,
            server,
            bin_path,
            worker_bin_path,
            args.redis_url,
        )

        run_separate_server_scenarios(runner, bin_path, mock, Path(tmp_root), {})

        run_redis_distributed_scenario(
            runner,
            bin_path,
            worker_bin_path,
            mock,
            Path(tmp_root),
            args.redis_url,
            args.skip_redis,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[FATAL] Unable to start server or run suite: {type(exc).__name__}: {exc}", flush=True)
        if server is not None:
            print(f"Server log tail:\n{server._read_log_tail(3000)}", flush=True)
        if args.verbose:
            traceback.print_exc()
        runner.results.append((len(runner.results) + 1, "Server startup & suite execution", "FAIL", str(exc)))
    finally:
        if server is not None:
            server.stop()
        mock.stop()
        # Clean temporary directory completely (never leave orphan processes or files).
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)

    return runner.summary()


if __name__ == "__main__":
    sys.exit(main())
