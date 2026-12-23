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
from typing import Any, Optional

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


class TieredCache:
    """L1 memory + optional L2 Redis distributed cache."""

    def __init__(self):
        self._l1_query = _L1Cache(max_size=int(os.getenv("QUERY_CACHE_SIZE", "512")))
        self._l1_embed = _L1Cache(max_size=int(os.getenv("EMBED_CACHE_SIZE", "2048")))
        self._local_versions: dict[str, int] = {}
        self._ver_lock = threading.Lock()
        self._redis = None
        self._redis_checked_url: Optional[str] = None
        self._redis_lock = threading.Lock()

    def _get_redis(self):
        url = os.getenv("REDIS_URL", "").strip()
        if not url:
            return None
        with self._redis_lock:
            if self._redis is not None and self._redis_checked_url == url:
                return self._redis
            self._redis_checked_url = url
            try:
                import redis  # optional dependency for multi-node deployments
                client = redis.Redis.from_url(
                    url,
                    decode_responses=True,
                    socket_connect_timeout=1.5,
                    socket_timeout=1.5,
                )
                client.ping()
                self._redis = client
                logger.info("Connected to Redis L2 cache at %s", url)
            except Exception as e:
                logger.warning("Redis L2 cache unavailable (%s); continuing with L1 only", e)
                self._redis = None
            return self._redis

    @property
    def backend_mode(self) -> str:
        return "l1+redis" if self._get_redis() is not None else "l1_memory"

    # --- Distributed per-tenant corpus version ------------------------------
    def get_corpus_version(self, tenant_id: str) -> int:
        r = self._get_redis()
        if r is not None:
            try:
                val = r.get(f"byrag:ver:{tenant_id}")
                if val is not None:
                    return int(val)
            except Exception as e:
                logger.debug("Redis version get failed: %s", e)
        with self._ver_lock:
            return self._local_versions.get(tenant_id, 0)

    def bump_corpus_version(self, tenant_id: str) -> int:
        r = self._get_redis()
        if r is not None:
            try:
                ver = int(r.incr(f"byrag:ver:{tenant_id}"))
                with self._ver_lock:
                    self._local_versions[tenant_id] = ver
                return ver
            except Exception as e:
                logger.debug("Redis version bump failed: %s", e)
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
        r = self._get_redis()
        if r is not None:
            try:
                raw = r.get(key)
                if raw:
                    parsed = json.loads(raw)
                    self._l1_query.set(key, parsed, ttl_seconds=120.0)
                    return parsed
            except Exception as e:
                logger.debug("Redis query cache get failed: %s", e)
        return None

    def set_query_result(self, key: str, value: dict, ttl_seconds: float = 300.0) -> None:
        self._l1_query.set(key, value, ttl_seconds=ttl_seconds)
        r = self._get_redis()
        if r is not None:
            try:
                r.setex(key, max(1, int(ttl_seconds)), json.dumps(value, ensure_ascii=False))
            except Exception as e:
                logger.debug("Redis query cache set failed: %s", e)

    # --- Embedding vector cache --------------------------------------------
    @staticmethod
    def make_embedding_key(model_tag: str, text: str) -> str:
        digest = hashlib.sha256(f"{model_tag}\x00{text}".encode("utf-8")).hexdigest()[:32]
        return f"byrag:emb:{digest}"

    def get_embedding(self, key: str) -> Optional[list]:
        val = self._l1_embed.get(key)
        if val is not None:
            return val
        r = self._get_redis()
        if r is not None:
            try:
                raw = r.get(key)
                if raw:
                    vec = json.loads(raw)
                    self._l1_embed.set(key, vec, ttl_seconds=1800.0)
                    return vec
            except Exception as e:
                logger.debug("Redis embedding cache get failed: %s", e)
        return None

    def set_embedding(self, key: str, vector: list, ttl_seconds: float = 3600.0) -> None:
        self._l1_embed.set(key, vector, ttl_seconds=ttl_seconds)
        r = self._get_redis()
        if r is not None:
            try:
                r.setex(key, max(1, int(ttl_seconds)), json.dumps(vector))
            except Exception as e:
                logger.debug("Redis embedding cache set failed: %s", e)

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
