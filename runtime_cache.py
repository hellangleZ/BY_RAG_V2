"""Two-tier (L1 in-process LRU + optional L2 Redis) cache & corpus version store.

Designed for seamless scaling from a single node to a multi-machine cluster:
- Single node (default, no REDIS_URL): pure thread-safe L1 LRU cache with TTL.
- Multi-node cluster (set REDIS_URL=redis://...): shared L2 Redis cache + shared
  monotonic per-tenant ``corpus_version`` counters so any API node invalidates
  all other nodes' query caches instantly on build/clear without broadcast storms.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, List, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)


class _L1Cache:
    """Thread-safe bounded LRU cache with per-entry TTL."""

    def __init__(self, max_size: int = 1024):
        self.max_size = max(16, int(max_size))
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, tuple[float, Any]]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if expires_at and now > expires_at:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any, ttl_seconds: float = 300.0) -> None:
        expires_at = (time.monotonic() + ttl_seconds) if ttl_seconds and ttl_seconds > 0 else 0.0
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "size": len(self._store),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            }


_REDIS_MGET_CHUNK = 500


def _mget_chunked(r, keys: List[str]) -> List[Optional[str]]:
    """``MGET`` in bounded groups so a large batch stays a few moderate commands."""
    if len(keys) <= _REDIS_MGET_CHUNK:
        return list(r.mget(*keys))
    values: List[Optional[str]] = []
    for start in range(0, len(keys), _REDIS_MGET_CHUNK):
        values.extend(r.mget(*keys[start:start + _REDIS_MGET_CHUNK]))
    return values


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


class _RedisConnector:
    """Lazily connects to Redis with exponential backoff and no network I/O under the lock.

    While Redis is unreachable every call returns ``None`` immediately until the
    cooldown expires, so an outage can neither add per-call latency nor serialize
    all callers behind one connect/ping attempt.
    """

    def __init__(self, label: str, connect_timeout: float):
        self._label = label
        self._connect_timeout = connect_timeout
        self._retry_base = _env_float("REDIS_RETRY_COOLDOWN_SECONDS", 15.0)
        self._retry_max = _env_float("REDIS_RETRY_COOLDOWN_MAX_SECONDS", 300.0)
        self._lock = threading.Lock()
        self._client = None
        self._url: Optional[str] = None  # last URL attempted (set even when the attempt failed)
        self._connecting = False
        self._failures = 0
        self._next_retry_at = 0.0

    def _cooldown(self, failures: int) -> float:
        return min(self._retry_base * (2 ** max(0, failures - 1)), self._retry_max)

    def _enter_cooldown(self) -> float:
        """Caller must hold ``self._lock``. Returns the cooldown in seconds."""
        self._client = None
        self._connecting = False
        self._failures += 1
        cooldown = self._cooldown(self._failures)
        self._next_retry_at = time.monotonic() + cooldown
        return cooldown

    def mark_unavailable(self, reason: Any) -> None:
        """Drop the client and start (or extend) the retry cooldown."""
        with self._lock:
            cooldown = self._enter_cooldown()
        logger.warning("%s Redis unavailable (%s); continuing without Redis for %.0fs", self._label, reason, cooldown)

    def get(self):
        url = os.getenv("REDIS_URL", "").strip()
        if not url:
            return None

        with self._lock:
            if self._client is not None and self._url == url:
                return self._client
            if self._url is not None and self._url != url:
                # A different URL was configured -> retry immediately.
                self._failures = 0
                self._next_retry_at = 0.0
                self._url = None
                self._connecting = False
            # In cooldown, or another thread is already connecting: fail fast, no I/O.
            if self._connecting or time.monotonic() < self._next_retry_at:
                return None
            self._url = url  # claim this attempt so a concurrent caller does not double-connect
            self._connecting = True

        # Connect + ping OUTSIDE the lock so a blackholed Redis never blocks other callers.
        try:
            client = None
            try:
                import redis  # optional dependency for multi-node deployments
                client = redis.Redis.from_url(
                    url,
                    decode_responses=True,
                    socket_connect_timeout=self._connect_timeout,
                    socket_timeout=self._connect_timeout,
                )
                client.ping()
            except Exception as e:
                with self._lock:
                    cooldown = self._enter_cooldown()
                logger.warning("%s Redis unavailable (%s); continuing without Redis for %.0fs", self._label, e, cooldown)
                return None

            with self._lock:
                self._client = client
                self._url = url
                self._failures = 0
                self._next_retry_at = 0.0
        finally:
            # Always release the claim, even on KeyboardInterrupt/SystemExit during ping,
            # so one aborted connect can never disable Redis for the whole process.
            with self._lock:
                self._connecting = False
        logger.info("%s connected to Redis at %s", self._label, url)
        return client


class TieredCache:
    """L1 memory + optional L2 Redis distributed cache."""

    def __init__(self):
        self._l1_query = _L1Cache(max_size=int(os.getenv("QUERY_CACHE_SIZE", "512")))
        self._l1_embed = _L1Cache(max_size=int(os.getenv("EMBED_CACHE_SIZE", "2048")))
        self._local_versions: dict[str, int] = {}
        self._ver_lock = threading.Lock()
        self._redis_conn = _RedisConnector("Redis L2 cache", connect_timeout=1.5)

    def _get_redis(self):
        return self._redis_conn.get()

    def _call_redis(self, op: Callable[[Any], Any], default: Any = None) -> Any:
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
    def backend_mode(self) -> str:
        return "l1+redis" if self._get_redis() is not None else "l1_memory"

    # --- Distributed per-tenant corpus version ------------------------------
    def get_corpus_version(self, tenant_id: str) -> int:
        val = self._call_redis(lambda r: r.get(f"byrag:ver:{tenant_id}"))
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                logger.debug("Ignoring non-integer corpus version %r", val)
        with self._ver_lock:
            return self._local_versions.get(tenant_id, 0)

    def bump_corpus_version(self, tenant_id: str) -> int:
        ver = self._call_redis(lambda r: r.incr(f"byrag:ver:{tenant_id}"))
        if ver is not None:
            try:
                ver = int(ver)
            except (TypeError, ValueError):
                ver = None
        if ver is not None:
            with self._ver_lock:
                self._local_versions[tenant_id] = ver
            return ver
        with self._ver_lock:
            ver = self._local_versions.get(tenant_id, 0) + 1
            self._local_versions[tenant_id] = ver
            return ver

    # --- Query result cache -------------------------------------------------
    @staticmethod
    def make_query_key(
        tenant_id: str,
        corpus_version: int,
        question: str,
        use_bm25: bool,
        use_graph: bool,
        top_k: int,
        model_tag: str = "",
    ) -> str:
        raw = json.dumps(
            [tenant_id, corpus_version, question.strip(), bool(use_bm25), bool(use_graph), int(top_k), model_tag],
            ensure_ascii=False,
        )
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
        return f"byrag:q:{tenant_id}:v{corpus_version}:{digest}"

    def get_query_result(self, key: str) -> Optional[dict]:
        val = self._l1_query.get(key)
        if val is not None:
            return val
        raw = self._call_redis(lambda r: r.get(key))
        if raw:
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError) as e:
                logger.debug("Ignoring malformed cached query result: %s", e)
                return None
            self._l1_query.set(key, parsed, ttl_seconds=120.0)
            return parsed
        return None

    def set_query_result(self, key: str, value: dict, ttl_seconds: float = 300.0) -> None:
        self._l1_query.set(key, value, ttl_seconds=ttl_seconds)
        payload = json.dumps(value, ensure_ascii=False)
        self._call_redis(lambda r: r.setex(key, max(1, int(ttl_seconds)), payload))

    # --- Embedding vector cache --------------------------------------------
    @staticmethod
    def make_embedding_key(model_tag: str, text: str) -> str:
        digest = hashlib.sha256(f"{model_tag}\x00{text}".encode("utf-8")).hexdigest()[:32]
        return f"byrag:emb:{digest}"

    def get_embedding(self, key: str) -> Optional[list]:
        return self.get_embeddings([key])[0]

    def get_embeddings(self, keys: Sequence[str]) -> List[Optional[list]]:
        """Read many embeddings at once: L1 first, then a single Redis ``MGET`` for the misses."""
        results: List[Optional[list]] = [self._l1_embed.get(key) for key in keys]
        missing = [i for i, val in enumerate(results) if val is None]
        if not missing:
            return results

        raws = self._call_redis(lambda r: _mget_chunked(r, [keys[i] for i in missing]))
        if not raws:
            return results
        for i, raw in zip(missing, raws):
            if not raw:
                continue
            try:
                vec = json.loads(raw)
            except (TypeError, ValueError):
                continue
            self._l1_embed.set(keys[i], vec, ttl_seconds=1800.0)
            results[i] = vec
        return results

    def set_embedding(self, key: str, vector: list, ttl_seconds: float = 3600.0) -> None:
        self.set_embeddings({key: vector}, ttl_seconds=ttl_seconds)

    def set_embeddings(self, items: Mapping[str, list], ttl_seconds: float = 3600.0) -> None:
        """Write many embeddings: L1 immediately, then one pipelined Redis batch."""
        if not items:
            return
        for key, vector in items.items():
            self._l1_embed.set(key, vector, ttl_seconds)

        encoded = {key: json.dumps(vector) for key, vector in items.items()}
        ttl = max(1, int(ttl_seconds))

        def _write(r):
            with r.pipeline(transaction=False) as pipe:
                for key, payload in encoded.items():
                    pipe.setex(key, ttl, payload)
                pipe.execute()

        self._call_redis(_write)

    def clear_all_local(self) -> None:
        self._l1_query.clear()
        self._l1_embed.clear()

    def stats(self) -> dict:
        return {
            "backend": self.backend_mode,
            "query_cache": self._l1_query.stats(),
            "embedding_cache": self._l1_embed.stats(),
        }


# Global cache singleton
runtime_cache = TieredCache()
