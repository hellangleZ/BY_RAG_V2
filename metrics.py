"""Metrics and monitoring utilities for the RAG system.

This module provides:
- Prometheus-compatible metrics for API monitoring
- Structured logging with timing information
- Performance tracking for LLM calls, vectorization, and retrieval

Usage in FastAPI:
    from metrics import metrics, track_request_time, get_metrics_endpoint

    # Add metrics endpoint
    app.get("/metrics")(get_metrics_endpoint)

    # Track request timing
    @app.post("/api/query")
    async def query(request: QueryRequest):
        with track_request_time("query"):
            ...
"""

import time
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Optional, Callable, Any
from functools import wraps

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("rag_metrics")


@dataclass
class Counter:
    """Thread-safe counter metric."""
    name: str
    description: str
    _value: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    labels: Dict[str, str] = field(default_factory=dict)

    def inc(self, value: float = 1.0) -> None:
        with self._lock:
            self._value += value

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


@dataclass
class Gauge:
    """Thread-safe gauge metric."""
    name: str
    description: str
    _value: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    labels: Dict[str, str] = field(default_factory=dict)

    def set(self, value: float) -> None:
        with self._lock:
            self._value = value

    def inc(self, value: float = 1.0) -> None:
        with self._lock:
            self._value += value

    def dec(self, value: float = 1.0) -> None:
        with self._lock:
            self._value -= value

    @property
    def value(self) -> float:
        with self._lock:
            return self._value


@dataclass
class Histogram:
    """Simple histogram metric with predefined buckets."""
    name: str
    description: str
    buckets: tuple = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, float("inf"))
    _counts: Dict[float, int] = field(default_factory=dict, repr=False)
    _sum: float = 0.0
    _count: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    labels: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self._counts = {b: 0 for b in self.buckets}

    def observe(self, value: float) -> None:
        with self._lock:
            self._sum += value
            self._count += 1
            for bucket in self.buckets:
                if value <= bucket:
                    self._counts[bucket] += 1

    @property
    def count(self) -> int:
        with self._lock:
            return self._count

    @property
    def sum(self) -> float:
        with self._lock:
            return self._sum

    @property
    def mean(self) -> float:
        with self._lock:
            return self._sum / self._count if self._count > 0 else 0.0


class MetricsRegistry:
    """Central registry for all application metrics."""

    def __init__(self):
        self._lock = threading.Lock()
        self._metrics: Dict[str, Any] = {}
        self._init_metrics()

    def _init_metrics(self):
        """Initialize all application metrics."""
        # Request metrics
        self.request_total = self._register(Counter(
            name="rag_request_total",
            description="Total number of API requests"
        ))
        self.request_errors = self._register(Counter(
            name="rag_request_errors_total",
            description="Total number of failed API requests"
        ))
        self.request_duration = self._register(Histogram(
            name="rag_request_duration_seconds",
            description="Request duration in seconds"
        ))

        # LLM metrics
        self.llm_calls_total = self._register(Counter(
            name="rag_llm_calls_total",
            description="Total LLM API calls"
        ))
        self.llm_errors_total = self._register(Counter(
            name="rag_llm_errors_total",
            description="Total LLM API errors"
        ))
        self.llm_duration = self._register(Histogram(
            name="rag_llm_duration_seconds",
            description="LLM API call duration in seconds",
            buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, float("inf"))
        ))
        self.llm_tokens_total = self._register(Counter(
            name="rag_llm_tokens_total",
            description="Total tokens used in LLM calls"
        ))

        # Embedding metrics
        self.embedding_calls_total = self._register(Counter(
            name="rag_embedding_calls_total",
            description="Total embedding API calls"
        ))
        self.embedding_duration = self._register(Histogram(
            name="rag_embedding_duration_seconds",
            description="Embedding API call duration in seconds"
        ))
        self.embedding_batch_size = self._register(Histogram(
            name="rag_embedding_batch_size",
            description="Batch size for embedding calls",
            buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000, float("inf"))
        ))

        # Retrieval metrics
        self.retrieval_duration = self._register(Histogram(
            name="rag_retrieval_duration_seconds",
            description="Document retrieval duration in seconds"
        ))
        self.retrieval_results_count = self._register(Histogram(
            name="rag_retrieval_results_count",
            description="Number of documents retrieved",
            buckets=(0, 1, 3, 5, 10, 25, 50, 100, float("inf"))
        ))

        # Build/indexing metrics
        self.build_duration = self._register(Histogram(
            name="rag_build_duration_seconds",
            description="Vector database build duration in seconds",
            buckets=(1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, float("inf"))
        ))
        self.documents_indexed = self._register(Counter(
            name="rag_documents_indexed_total",
            description="Total documents indexed"
        ))
        self.chunks_indexed = self._register(Counter(
            name="rag_chunks_indexed_total",
            description="Total document chunks indexed"
        ))

        # Tenant metrics
        self.active_tenants = self._register(Gauge(
            name="rag_active_tenants",
            description="Number of active tenants"
        ))

        # System metrics
        self.active_requests = self._register(Gauge(
            name="rag_active_requests",
            description="Number of currently active requests"
        ))

    def _register(self, metric):
        """Register a metric in the registry."""
        with self._lock:
            self._metrics[metric.name] = metric
        return metric

    def get_all(self) -> Dict[str, Any]:
        """Get all registered metrics."""
        with self._lock:
            return dict(self._metrics)

    def to_prometheus_format(self) -> str:
        """Export metrics in Prometheus text format."""
        lines = []
        with self._lock:
            for name, metric in self._metrics.items():
                lines.append(f"# HELP {name} {metric.description}")

                if isinstance(metric, Counter):
                    lines.append(f"# TYPE {name} counter")
                    lines.append(f"{name} {metric.value}")

                elif isinstance(metric, Gauge):
                    lines.append(f"# TYPE {name} gauge")
                    lines.append(f"{name} {metric.value}")

                elif isinstance(metric, Histogram):
                    lines.append(f"# TYPE {name} histogram")
                    with metric._lock:
                        for bucket, count in sorted(metric._counts.items()):
                            le = "+Inf" if bucket == float("inf") else bucket
                            lines.append(f'{name}_bucket{{le="{le}"}} {count}')
                        lines.append(f"{name}_sum {metric._sum}")
                        lines.append(f"{name}_count {metric._count}")

                lines.append("")

        return "\n".join(lines)

    def to_json(self) -> Dict[str, Any]:
        """Export metrics as JSON for debugging."""
        result = {}
        with self._lock:
            for name, metric in self._metrics.items():
                if isinstance(metric, Counter):
                    result[name] = {"type": "counter", "value": metric.value}
                elif isinstance(metric, Gauge):
                    result[name] = {"type": "gauge", "value": metric.value}
                elif isinstance(metric, Histogram):
                    result[name] = {
                        "type": "histogram",
                        "count": metric.count,
                        "sum": metric.sum,
                        "mean": metric.mean,
                    }
        return result


# Global metrics registry
metrics = MetricsRegistry()


@contextmanager
def track_time(histogram: Histogram, counter: Optional[Counter] = None,
               error_counter: Optional[Counter] = None):
    """Context manager to track operation duration.

    Usage:
        with track_time(metrics.llm_duration, metrics.llm_calls_total):
            result = call_llm()
    """
    if counter:
        counter.inc()

    start_time = time.perf_counter()
    try:
        yield
    except Exception:
        if error_counter:
            error_counter.inc()
        raise
    finally:
        duration = time.perf_counter() - start_time
        histogram.observe(duration)


@contextmanager
def track_request_time(endpoint: str = "unknown"):
    """Context manager for tracking API request duration."""
    metrics.request_total.inc()
    metrics.active_requests.inc()

    start_time = time.perf_counter()
    try:
        yield
    except Exception:
        metrics.request_errors.inc()
        raise
    finally:
        duration = time.perf_counter() - start_time
        metrics.request_duration.observe(duration)
        metrics.active_requests.dec()

        logger.info(
            f"Request completed",
            extra={
                "endpoint": endpoint,
                "duration_ms": round(duration * 1000, 2),
            }
        )


def track_llm_call(func: Callable) -> Callable:
    """Decorator to track LLM API calls."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            duration = time.perf_counter() - start

            logger.info(
                f"LLM call completed",
                extra={
                    "function": func.__name__,
                    "duration_ms": round(duration * 1000, 2),
                }
            )
            return result
    return wrapper


def track_embedding_call(func: Callable) -> Callable:
    """Decorator to track embedding API calls."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        with track_time(metrics.embedding_duration, metrics.embedding_calls_total):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            duration = time.perf_counter() - start

            # Try to determine batch size
            batch_size = 1
            if args and hasattr(args[0], "__len__"):
                batch_size = len(args[0])
            elif "texts" in kwargs and hasattr(kwargs["texts"], "__len__"):
                batch_size = len(kwargs["texts"])

            metrics.embedding_batch_size.observe(batch_size)

            logger.info(
                f"Embedding call completed",
                extra={
                    "function": func.__name__,
                    "duration_ms": round(duration * 1000, 2),
                    "batch_size": batch_size,
                }
            )
            return result
    return wrapper


def get_metrics_endpoint():
    """FastAPI endpoint handler for Prometheus metrics."""
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(
        content=metrics.to_prometheus_format(),
        media_type="text/plain"
    )


def get_metrics_json():
    """Return metrics as JSON for debugging."""
    return metrics.to_json()
