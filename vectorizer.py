import faiss
import httpx
import numpy as np
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from openai import AzureOpenAI
import os

from metrics import metrics, track_time
from runtime_cache import runtime_cache

# Configure logging
logger = logging.getLogger(__name__)

# Batch size & concurrency for remote embedding calls
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))
EMBEDDING_MAX_WORKERS = int(os.getenv("EMBEDDING_MAX_WORKERS", "4"))

# Adaptive FAISS HNSW threshold: exact FlatL2 for small corpora, HNSW O(log N) for large ones
FAISS_HNSW_THRESHOLD = int(os.getenv("FAISS_HNSW_THRESHOLD", "5000"))
FAISS_HNSW_M = int(os.getenv("FAISS_HNSW_M", "32"))
FAISS_HNSW_EF_CONSTRUCTION = int(os.getenv("FAISS_HNSW_EF_CONSTRUCTION", "128"))
FAISS_HNSW_EF_SEARCH = int(os.getenv("FAISS_HNSW_EF_SEARCH", "64"))

# Unified default local model (matches api.py DEFAULT_LOCAL_MODEL_NAME)
DEFAULT_LOCAL_MODEL_NAME = os.getenv("DEFAULT_LOCAL_MODEL_NAME", "all-MiniLM-L6-v2")

# Default embedding dimensions by model type
DEFAULT_LOCAL_DIM = 384
DEFAULT_AZURE_DIM = 1536
DEFAULT_OPENAI_COMPAT_DIM = 1024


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
    )


@lru_cache(maxsize=4)
def _load_local_model(model_name: str, device: str):
    """Load and cache a local SentenceTransformer model to avoid reloading per request."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError(
            "Local embeddings require the optional 'sentence-transformers' package "
            "(`pip install sentence-transformers`), or configure a remote embedding "
            "provider (EMBEDDING_BASE_URL / AZURE_OPENAI_ENDPOINT)."
        ) from e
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
    embedding_model='text-embedding-ada-002',
):
    """Initialize and return a cached vectorization model or deployment name."""
    if model_type == 'local':
        resolved_name = model_name or os.getenv("DEFAULT_LOCAL_MODEL_NAME", DEFAULT_LOCAL_MODEL_NAME)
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


def _extract_embeddings_by_index(items, batch, get_index, get_embedding, provider: str) -> list:
    """Return one embedding per input text, ordered by the response's explicit ``index``.

    Raises ``RuntimeError`` (before anything is cached) when the response is short,
    has missing/duplicate/out-of-range indices, or carries malformed vectors, so a
    dropped or misindexed item can never mispair texts with the wrong vectors.
    """
    expected = len(batch)
    if len(items) != expected:
        raise RuntimeError(
            f"{provider} embedding response returned {len(items)} embeddings for {expected} inputs."
        )

    by_index: dict = {}
    for item in items:
        idx = get_index(item)
        if idx is None and expected == 1:
            idx = 0  # some servers omit the index for a single-input request
        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx < expected:
            raise RuntimeError(
                f"{provider} embedding response contains out-of-range index {idx!r} (expected 0..{expected - 1})."
            )
        if idx in by_index:
            raise RuntimeError(f"{provider} embedding response contains duplicate index {idx}.")
        by_index[idx] = item

    vectors = []
    dim = None
    for idx in range(expected):
        vec = get_embedding(by_index[idx])
        if not isinstance(vec, (list, tuple)) or not vec:
            raise RuntimeError(f"{provider} embedding at index {idx} is empty or not a list.")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vec):
            raise RuntimeError(f"{provider} embedding at index {idx} contains non-finite or non-numeric values.")
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise RuntimeError(
                f"{provider} embedding dimension mismatch at index {idx}: {len(vec)} != {dim}."
            )
        vectors.append(vec)
    return vectors


def _embed_batches_concurrently(batches, embed_one_batch) -> list:
    """Run ``embed_one_batch((batch_num, batch))`` over all batches (bounded concurrency)."""
    workers = max(1, min(EMBEDDING_MAX_WORKERS, len(batches)))
    if workers == 1:
        return [embed_one_batch((1, batches[0]))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(embed_one_batch, enumerate(batches, start=1)))


def _cached_embeddings(model_tag: str, texts: list, results: list, missing_by_text: dict) -> dict:
    """Fill ``results`` from the L1/L2 embedding cache with one batched read."""
    keys = [runtime_cache.make_embedding_key(model_tag, text) for text in texts]
    for idx, cached in enumerate(runtime_cache.get_embeddings(keys)):
        if cached is not None:
            results[idx] = cached
        else:
            missing_by_text.setdefault(texts[idx], []).append(idx)
    return missing_by_text


def _store_embeddings(model_tag: str, batch_outputs: list, missing_by_text: dict, results: list) -> None:
    """Cache every freshly embedded text in one batched write and fill ``results``."""
    fresh: dict = {}
    for batch, vecs in batch_outputs:
        for text, vec in zip(batch, vecs):
            fresh[runtime_cache.make_embedding_key(model_tag, text)] = vec
            for idx in missing_by_text[text]:
                results[idx] = vec
    runtime_cache.set_embeddings(fresh)


def generate_embeddings_batch(texts, model, azure_api_key, azure_endpoint, azure_api_version):
    """Generate embedding vectors in concurrent batches with L1/L2 caching.

    - Deduplicates repeated texts within the call and checks L1/L2 cache first.
    - Fires uncached batches concurrently (up to ``EMBEDDING_MAX_WORKERS``) for
      4-8x ingestion throughput while preserving exact input order.
    """
    if not texts:
        return []

    sanitized = [_sanitize_text(t) for t in texts]
    model_tag = f"azure:{azure_endpoint}:{model}"
    results = [None] * len(sanitized)
    missing_by_text: dict[str, list[int]] = _cached_embeddings(
        model_tag, sanitized, results, {}
    )

    if not missing_by_text:
        return results

    unique_missing = list(missing_by_text.keys())
    batch_size = max(1, EMBEDDING_BATCH_SIZE)
    batches = [unique_missing[i:i + batch_size] for i in range(0, len(unique_missing), batch_size)]
    client = get_azure_client(azure_api_key, azure_endpoint, azure_api_version)

    def _embed_one_batch(batch_pair):
        batch_num, batch = batch_pair
        with track_time(metrics.embedding_duration, metrics.embedding_calls_total):
            response = client.embeddings.create(input=batch, model=model)
            vecs = _extract_embeddings_by_index(
                response.data,
                batch,
                lambda item: getattr(item, "index", None),
                lambda item: getattr(item, "embedding", None),
                "Azure OpenAI",
            )
            metrics.embedding_batch_size.observe(len(batch))
            logger.info("Processed embedding batch %d/%d, size: %d", batch_num, len(batches), len(batch))
            return batch, vecs

    batch_outputs = _embed_batches_concurrently(batches, _embed_one_batch)
    _store_embeddings(model_tag, batch_outputs, missing_by_text, results)
    return results


def generate_openai_compatible_embeddings_batch(texts, model, api_key, api_base):
    """Concurrent batched embeddings against any OpenAI-compatible ``/embeddings`` server (e.g. Jina)."""
    if not texts:
        return []
    if not api_base:
        raise ValueError("api_base is required for openai_compatible embeddings.")

    sanitized = [_sanitize_text(t) for t in texts]
    model_tag = f"oai_compat:{api_base.rstrip('/')}:{model}"
    results = [None] * len(sanitized)
    missing_by_text: dict[str, list[int]] = _cached_embeddings(
        model_tag, sanitized, results, {}
    )

    if not missing_by_text:
        return results

    unique_missing = list(missing_by_text.keys())
    batch_size = max(1, EMBEDDING_BATCH_SIZE)
    batches = [unique_missing[i:i + batch_size] for i in range(0, len(unique_missing), batch_size)]
    client = _get_cached_http_client(api_base, api_key or "")

    def _embed_one_batch(batch_pair):
        batch_num, batch = batch_pair
        with track_time(metrics.embedding_duration, metrics.embedding_calls_total):
            resp = client.post("/embeddings", json={"input": batch, "model": model})
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise RuntimeError("OpenAI-compatible embedding response is not a JSON object.")
            vecs = _extract_embeddings_by_index(
                payload.get("data") or [],
                batch,
                lambda item: item.get("index") if isinstance(item, dict) else None,
                lambda item: item.get("embedding") if isinstance(item, dict) else None,
                "OpenAI-compatible",
            )
            metrics.embedding_batch_size.observe(len(batch))
            logger.info("Processed OpenAI-compatible embedding batch %d/%d, size: %d", batch_num, len(batches), len(batch))
            return batch, vecs

    batch_outputs = _embed_batches_concurrently(batches, _embed_one_batch)
    _store_embeddings(model_tag, batch_outputs, missing_by_text, results)
    return results


def _vectorize_texts(texts, model_type='local', label="向量", is_query=False, **kwargs):
    if model_type == 'azure_openai':
        default_dim = DEFAULT_AZURE_DIM
    elif model_type == 'openai_compatible':
        default_dim = DEFAULT_OPENAI_COMPAT_DIM
    else:
        default_dim = DEFAULT_LOCAL_DIM

    if not texts:
        return np.empty((0, default_dim), dtype='float32')

    prepared_texts = list(texts)
    if is_query:
        prefix = kwargs.get("query_prefix")
        if prefix is None:
            prefix = os.getenv("EMBEDDING_QUERY_PREFIX", "")
        if prefix:
            prepared_texts = [t if t.startswith(prefix) else f"{prefix}{t}" for t in prepared_texts]

    if model_type == 'local':
        vector_model = get_vector_model(model_type, **kwargs)
        vectors = vector_model.encode(prepared_texts, show_progress_bar=False)
        vectors = np.asarray(vectors)
    elif model_type == 'azure_openai':
        azure_api_key = kwargs.get('api_key')
        azure_endpoint = kwargs.get('api_base')
        azure_api_version = kwargs.get('api_version', '2023-05-15')
        embedding_model = kwargs.get('embedding_model', 'text-embedding-ada-002')
        vectors = generate_embeddings_batch(
            prepared_texts,
            model=embedding_model,
            azure_api_key=azure_api_key,
            azure_endpoint=azure_endpoint,
            azure_api_version=azure_api_version,
        )
        vectors = np.asarray(vectors)
    elif model_type == 'openai_compatible':
        api_base = kwargs.get('api_base')
        if api_base:
            # An explicit endpoint override must never receive the server's API key.
            api_key = kwargs.get('api_key') or ''
        else:
            api_base = os.getenv('EMBEDDING_BASE_URL')
            api_key = kwargs.get('api_key') or os.getenv('EMBEDDING_API_KEY', '')
        embedding_model = kwargs.get('embedding_model') or os.getenv('EMBEDDING_MODEL', 'jinaai/jina-embeddings-v5-omni-small')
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
    if vectors.shape[0] != len(prepared_texts):
        raise RuntimeError(
            f"{label}数量 ({vectors.shape[0]}) 与输入文本数量 ({len(prepared_texts)}) 不匹配"
        )

    logger.info("%s维度: %s", label, vectors.shape)
    return np.ascontiguousarray(vectors, dtype='float32')


def vectorize_questions(questions, model_type='local', **kwargs):
    """Vectorize a list of question/query strings (applies optional query_prefix)."""
    return _vectorize_texts(questions, model_type=model_type, label="问题向量", is_query=True, **kwargs)


def vectorize_documents(documents, model_type='local', **kwargs):
    """Vectorize a list of document chunk dicts."""
    texts = [doc["text"] for doc in documents]
    return _vectorize_texts(texts, model_type=model_type, label="文档向量", is_query=False, **kwargs)

def _create_faiss_index(dim: int, vector_count: int):
    """Choose exact FlatL2 for small corpora and O(log N) HNSW for large corpora."""
    if vector_count >= FAISS_HNSW_THRESHOLD:
        index = faiss.IndexHNSWFlat(dim, FAISS_HNSW_M)
        index.hnsw.efConstruction = FAISS_HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = FAISS_HNSW_EF_SEARCH
        logger.info("Created FAISS IndexHNSWFlat (dim=%d, M=%d, count=%d)", dim, FAISS_HNSW_M, vector_count)
        return index
    return faiss.IndexFlatL2(dim)


def build_vector_db(question_vectors, document_vectors):
    """Build FAISS indexes for questions and documents (auto-selects FlatL2 vs HNSW)."""
    if not isinstance(question_vectors, np.ndarray) or not isinstance(document_vectors, np.ndarray):
        raise TypeError("所有向量必须是 numpy.ndarray")

    indices = {}

    if question_vectors.size > 0:
        embedding_dim_q = question_vectors.shape[1]
        index_q = _create_faiss_index(embedding_dim_q, question_vectors.shape[0])
        index_q.add(np.ascontiguousarray(question_vectors, dtype="float32"))

        if index_q.ntotal != question_vectors.shape[0]:
            raise ValueError(
                f"FAISS 问题索引的向量数量 ({index_q.ntotal}) 与输入的向量数量 ({question_vectors.shape[0]}) 不匹配"
            )
        indices['questions'] = index_q
    else:
        raise ValueError("没有可添加到FAISS索引的问题向量")

    if document_vectors.size > 0:
        embedding_dim_d = document_vectors.shape[1]
        index_d = _create_faiss_index(embedding_dim_d, document_vectors.shape[0])
        index_d.add(np.ascontiguousarray(document_vectors, dtype="float32"))

        if index_d.ntotal != document_vectors.shape[0]:
            raise ValueError("文档向量添加到 FAISS 索引失败")
        indices['documents'] = index_d
    else:
        raise ValueError("没有可添加到FAISS索引的文档向量")

    logger.info("构建完成 - 问题索引总数: %d, 文档索引总数: %d", indices['questions'].ntotal, indices['documents'].ntotal)
    return indices
