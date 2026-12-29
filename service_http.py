"""Reuse gateway connections without sharing clients, authorization headers or cookies."""

import threading
import time

import httpx

_lock = threading.Lock()
_transport = None


def _pool():
    global _transport
    with _lock:
        if _transport is None:
            # HTTPX keeps connections separate by scheme, host and port.
            _transport = httpx.HTTPTransport(
                limits=httpx.Limits(keepalive_expiry=90), trust_env=False,
            )
        return _transport


class ServiceTransport(httpx.BaseTransport):
    """The process owns the pool. Closing an individual service client leaves it open."""

    def __init__(self, retries=0):
        self.retries = max(0, retries)

    def handle_request(self, request):
        for attempt in range(self.retries + 1):
            try:
                return _pool().handle_request(request)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                # Retry connection setup only. Never replay a submitted generation.
                if attempt == self.retries:
                    raise
                if attempt:
                    time.sleep(0.5 * 2 ** (attempt - 1))


def close_service_pool():
    global _transport
    with _lock:
        pool, _transport = _transport, None
    if pool is not None:
        pool.close()
