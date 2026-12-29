import httpx
from service_http import ServiceTransport
import numpy as np
import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from openai import AzureOpenAI
import os

from metrics import metrics, track_time
from model_config import ModelConfigError, ModelServiceError
from runtime_cache import runtime_cache

# Configure logging
logger = logging.getLogger(__name__)

# Batch size & concurrency for remote embedding calls
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
EMBEDDING_MAX_WORKERS = int(os.getenv("EMBEDDING_MAX_WORKERS", "4"))


@lru_cache(maxsize=8)
def _get_cached_http_client(base_url: str, api_key: str) -> httpx.Client:
    """Reusable HTTP connection pool for OpenAI-compatible embedding endpoints (e.g. Jina)."""
    timeout = float(os.getenv("EMBEDDING_TIMEOUT", "60"))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(
        base_url=base_url.rstrip("/"),
        headers=headers,
        timeout=timeout,
        trust_env=False,
        transport=ServiceTransport(),
    )


@lru_cache(maxsize=4)
def _load_local_model(model_name: str, device: str):
    """Load and cache a local SentenceTransformer model to avoid reloading per request."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ModelConfigError("Install sentence-transformers to use local embeddings.") from exc
    logger.info("Loading local SentenceTransformer model=%s device=%s", model_name, device)
    return SentenceTransformer(model_name, device=device)


@lru_cache(maxsize=8)
def _get_cached_azure_client(azure_api_key: str, azure_endpoint: str, azure_api_version: str) -> AzureOpenAI:
    """Cache AzureOpenAI embedding clients to reuse HTTP connection pools."""
    timeout = float(os.getenv("AZURE_OPENAI_TIMEOUT", "60"))
    max_retries = int(os.getenv("AZURE_OPENAI_MAX_RETRIES", "2"))
    return AzureOpenAI(
        api_key=azure_api_key,
        api_version=azure_api_version,
        azure_endpoint=azure_endpoint,
        timeout=timeout,
        max_retries=max_retries,
    )


def get_vector_model(
    model_type='local',
    model_name=None,
    device='cpu',
    api_base=None,
    api_version='2023-05-15',
    api_key=None,
    embedding_model=None,
):
    """Initialize and return a cached vectorization model or deployment name."""
    if model_type == 'local':
        resolved_name = model_name or os.getenv("DEFAULT_LOCAL_MODEL_NAME")
        if not resolved_name:
            raise ModelConfigError("Set DEFAULT_LOCAL_MODEL_NAME or configure remote embeddings on the server.")
        return _load_local_model(resolved_name, device)
    elif model_type in ('azure_openai', 'openai_compatible'):
        return embedding_model
    else:
        raise ValueError("Unsupported model_type. Choose 'local', 'azure_openai', or 'openai_compatible'.")


def get_azure_client(azure_api_key, azure_endpoint, azure_api_version):
    """Return a cached AzureOpenAI client for embeddings."""
    return _get_cached_azure_client(azure_api_key, azure_endpoint, azure_api_version)


def _sanitize_text(text: str) -> str:
    """Ensure input text is a non-empty string accepted by embedding APIs."""
    if not isinstance(text, str):
        text = str(text)
    cleaned = text.strip()
    return cleaned if cleaned else " "


def generate_embeddings(text, model, azure_api_key, azure_endpoint, azure_api_version):
    """Generate a single embedding vector via Azure OpenAI."""
    with track_time(metrics.embedding_duration, metrics.embedding_calls_total):
        client = get_azure_client(azure_api_key, azure_endpoint, azure_api_version)
        response = client.embeddings.create(input=[_sanitize_text(text)], model=model)
        return response.data[0].embedding


def _embedding_batches(texts, model_tag, embed_batch):
    """De-duplicate cache misses, run every batch and restore the input order."""
    results = [None] * len(texts)
    by_text = {}
    for idx, raw in enumerate(texts):
        by_text.setdefault(_sanitize_text(raw), []).append(idx)

    missing = []
    for text, positions in by_text.items():
        cached = runtime_cache.get_embedding(runtime_cache.make_embedding_key(model_tag, text))
        if cached is None:
            missing.append(text)
        else:
            for idx in positions:
                results[idx] = cached
    if not missing:
        return results

    size = max(1, EMBEDDING_BATCH_SIZE)
    batches = [missing[i:i + size] for i in range(0, len(missing), size)]

    def run(batch):
        with track_time(metrics.embedding_duration, metrics.embedding_calls_total):
            rows = embed_batch(batch)
            metrics.embedding_batch_size.observe(len(batch))
            if len(rows) != len(batch):
                raise ModelServiceError("Embedding service returned the wrong number of vectors.")
            try:
                matrix = np.asarray(rows, dtype="float32")
            except (TypeError, ValueError) as exc:
                raise ModelServiceError("Embedding service returned malformed vectors.") from exc
            if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all():
                raise ModelServiceError("Embedding service returned invalid vector values or dimensions.")
            return rows

    workers = max(1, min(EMBEDDING_MAX_WORKERS, len(batches)))
    if workers == 1:
        outputs = [run(batch) for batch in batches]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outputs = list(pool.map(run, batches))

    if len({len(rows[0]) for rows in outputs}) != 1:
        raise ModelServiceError("Embedding dimensions differ between batches.")
    for batch, rows in zip(batches, outputs):
        for text, vec in zip(batch, rows):
            runtime_cache.set_embedding(runtime_cache.make_embedding_key(model_tag, text), vec)
            for idx in by_text[text]:
                results[idx] = vec
    return results


def _ordered_vectors(items):
    # Gateways may omit every index and preserve request order.
    if all(idx is None for idx, _ in items):
        return [vec for _, vec in items]
    if any(type(idx) is not int for idx, _ in items) or sorted(idx for idx, _ in items) != list(range(len(items))):
        raise ModelServiceError("Embedding response contains missing or duplicate indices.")
    return [vec for _, vec in sorted(items)]


def generate_embeddings_batch(texts, model, azure_api_key, azure_endpoint, azure_api_version):
    def embed(batch):
        client = get_azure_client(azure_api_key, azure_endpoint, azure_api_version)
        body = client.embeddings.create(input=batch, model=model)
        return _ordered_vectors([(getattr(row, "index", None), row.embedding) for row in body.data])

    return _embedding_batches(texts, f"azure:{azure_endpoint}:{model}", embed)


def generate_openai_compatible_embeddings_batch(texts, model, api_key, api_base):
    if not api_base:
        raise ModelConfigError("Configure the embedding service URL on the server.")

    def embed(batch):
        client = _get_cached_http_client(api_base, api_key or "")
        resp = client.post("/embeddings", json={"input": batch, "model": model})
        resp.raise_for_status()
        return _ordered_vectors([(row.get("index"), row.get("embedding")) for row in resp.json().get("data", [])])

    return _embedding_batches(texts, f"oai_compat:{api_base.rstrip('/')}:{model}", embed)


def _vectorize_texts(texts, model_type='local', label="向量", is_query=False, **kwargs):
    if not texts:
        return np.empty((0, 0), dtype="float32")

    prepared_texts = list(texts)
    if is_query:
        prefix = kwargs.get("query_prefix")
        if prefix is None:
            prefix = os.getenv("EMBEDDING_QUERY_PREFIX", "")
        if prefix:
            prepared_texts = [t if t.startswith(prefix) else f"{prefix}{t}" for t in prepared_texts]

    if model_type in ('openai_compatible', 'azure_openai') and not (
        kwargs.get("embedding_model") or os.getenv(
            "EMBEDDING_MODEL" if model_type == "openai_compatible" else "AZURE_OPENAI_EMBEDDING_MODEL"
        )
    ):
        raise ModelConfigError("Configure the embedding model on the server before indexing.")

    if model_type == 'local':
        vector_model = get_vector_model(model_type, **kwargs)
        vectors = vector_model.encode(prepared_texts, show_progress_bar=False)
        vectors = np.asarray(vectors)
    elif model_type == 'azure_openai':
        azure_api_key = kwargs.get('api_key')
        azure_endpoint = kwargs.get('api_base')
        azure_api_version = kwargs.get('api_version', '2024-10-21')
        if not all((azure_api_key, azure_endpoint, azure_api_version)):
            raise ModelConfigError("Configure the Azure embedding endpoint, key and version on the server.")
        embedding_model = kwargs.get('embedding_model') or os.getenv('AZURE_OPENAI_EMBEDDING_MODEL')
        vectors = generate_embeddings_batch(
            prepared_texts,
            model=embedding_model,
            azure_api_key=azure_api_key,
            azure_endpoint=azure_endpoint,
            azure_api_version=azure_api_version,
        )
        vectors = np.asarray(vectors)
    elif model_type == 'openai_compatible':
        api_key = kwargs.get('api_key') or os.getenv('EMBEDDING_API_KEY', '')
        api_base = kwargs.get('api_base') or os.getenv('EMBEDDING_BASE_URL')
        embedding_model = kwargs.get('embedding_model') or os.getenv('EMBEDDING_MODEL')
        vectors = generate_openai_compatible_embeddings_batch(
            prepared_texts,
            model=embedding_model,
            api_key=api_key,
            api_base=api_base,
        )
        vectors = np.asarray(vectors)
    else:
        raise ValueError("Unsupported model_type. Choose 'local', 'azure_openai', or 'openai_compatible'.")

    if not isinstance(vectors, np.ndarray):
        raise TypeError("向量化结果不是 numpy.ndarray")
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)

    logger.info("%s维度: %s", label, vectors.shape)
    vectors = np.ascontiguousarray(vectors, dtype='float32')
    verify_vector_consistency(vectors, len(prepared_texts), label)
    return vectors


def vectorize_questions(questions, model_type='local', **kwargs):
    """Vectorize a list of question/query strings (applies optional query_prefix)."""
    return _vectorize_texts(questions, model_type=model_type, label="问题向量", is_query=True, **kwargs)


def vectorize_documents(documents, model_type='local', **kwargs):
    """Vectorize a list of document chunk dicts."""
    texts = [doc["text"] for doc in documents]
    return _vectorize_texts(texts, model_type=model_type, label="文档向量", is_query=False, **kwargs)


def verify_vector_consistency(vectors, expected_count, name="向量"):
    """
    验证向量的一致性。

    参数:
        vectors (numpy.ndarray): 要验证的向量。
        expected_count (int): 期望的向量数量。
        name (str): 向量的名称，用于日志输出。

    """
    if not isinstance(vectors, np.ndarray):
        raise TypeError(f"{name}必须是 numpy.ndarray 类型")

    if vectors.ndim != 2:
        raise ValueError(f"{name}必须是二维数组，当前维度: {vectors.ndim}")

    if vectors.shape[0] != expected_count:
        raise ValueError(f"{name}数量 ({vectors.shape[0]}) 与期望数量 ({expected_count}) 不匹配")

    if not np.isfinite(vectors).all():
        raise ValueError(f"{name}包含无效值 (NaN 或 Inf)")

    logger.info(f"{name}验证通过 - 形状: {vectors.shape}")
