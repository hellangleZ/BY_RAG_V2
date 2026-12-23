import faiss
import numpy as np
import logging
from functools import lru_cache
from openai import AzureOpenAI
import os

from metrics import metrics, track_time

# Configure logging
logger = logging.getLogger(__name__)

# Batch size for Azure OpenAI embedding calls
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))

# Unified default local model (matches api.py DEFAULT_LOCAL_MODEL_NAME)
DEFAULT_LOCAL_MODEL_NAME = os.getenv("DEFAULT_LOCAL_MODEL_NAME", "all-MiniLM-L6-v2")

# Default embedding dimensions by model type
DEFAULT_LOCAL_DIM = 384
DEFAULT_AZURE_DIM = 1536


@lru_cache(maxsize=4)
def _load_local_model(model_name: str, device: str):
    """Load and cache a local SentenceTransformer model to avoid reloading per request."""
    from sentence_transformers import SentenceTransformer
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
    elif model_type == 'azure_openai':
        return embedding_model
    else:
        raise ValueError("Unsupported model_type. Choose 'local' or 'azure_openai'.")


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


def generate_embeddings_batch(texts, model, azure_api_key, azure_endpoint, azure_api_version):
    """Generate embedding vectors in batches, preserving input order."""
    if not texts:
        return []

    batch_size = max(1, EMBEDDING_BATCH_SIZE)
    client = get_azure_client(azure_api_key, azure_endpoint, azure_api_version)
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = [_sanitize_text(t) for t in texts[i:i + batch_size]]
        with track_time(metrics.embedding_duration, metrics.embedding_calls_total):
            response = client.embeddings.create(input=batch, model=model)
            ordered_items = sorted(response.data, key=lambda item: getattr(item, "index", 0))
            batch_embeddings = [item.embedding for item in ordered_items]
            all_embeddings.extend(batch_embeddings)
            metrics.embedding_batch_size.observe(len(batch))
            logger.info("Processed embedding batch %d, size: %d", i // batch_size + 1, len(batch))

    return all_embeddings


def _vectorize_texts(texts, model_type='local', label="向量", **kwargs):
    default_dim = DEFAULT_AZURE_DIM if model_type == 'azure_openai' else DEFAULT_LOCAL_DIM

    if not texts:
        return np.empty((0, default_dim), dtype='float32')

    if model_type == 'local':
        vector_model = get_vector_model(model_type, **kwargs)
        vectors = vector_model.encode(texts, show_progress_bar=False)
        vectors = np.asarray(vectors)
    elif model_type == 'azure_openai':
        azure_api_key = kwargs.get('api_key')
        azure_endpoint = kwargs.get('api_base')
        azure_api_version = kwargs.get('api_version', '2023-05-15')
        embedding_model = kwargs.get('embedding_model', 'text-embedding-ada-002')
        vectors = generate_embeddings_batch(
            texts,
            model=embedding_model,
            azure_api_key=azure_api_key,
            azure_endpoint=azure_endpoint,
            azure_api_version=azure_api_version,
        )
        vectors = np.asarray(vectors)
    else:
        raise ValueError("Unsupported model_type. Choose 'local' or 'azure_openai'.")

    if not isinstance(vectors, np.ndarray):
        raise TypeError("向量化结果不是 numpy.ndarray")
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)

    logger.info("%s维度: %s", label, vectors.shape)
    return np.ascontiguousarray(vectors, dtype='float32')


def vectorize_questions(questions, model_type='local', **kwargs):
    """Vectorize a list of question strings."""
    return _vectorize_texts(questions, model_type=model_type, label="问题向量", **kwargs)


def vectorize_documents(documents, model_type='local', **kwargs):
    """Vectorize a list of document chunk dicts."""
    texts = [doc["text"] for doc in documents]
    return _vectorize_texts(texts, model_type=model_type, label="文档向量", **kwargs)

def build_vector_db(question_vectors, document_vectors):
    """
    构建问题和文档的向量数据库。

    参数:
        question_vectors (numpy.ndarray): 问题的向量表示。
        document_vectors (numpy.ndarray): 文档的向量表示。

    返回:
        dict: 包含问题索引和文档索引的字典。
    """
    if not isinstance(question_vectors, np.ndarray) or not isinstance(document_vectors, np.ndarray):
        raise TypeError("所有向量必须是 numpy.ndarray")

    indices = {}

    # 构建问题索引
    if question_vectors.size > 0:
        embedding_dim_q = question_vectors.shape[1]
        index_q = faiss.IndexFlatL2(embedding_dim_q)

        logger.info(f"问题向量维度: {question_vectors.shape}")
        logger.info(f"FAISS 问题索引维度: {embedding_dim_q}")

        index_q.add(question_vectors)

        if index_q.ntotal != question_vectors.shape[0]:
            raise ValueError(f"FAISS 问题索引的向量数量 ({index_q.ntotal}) 与输入的向量数量 ({question_vectors.shape[0]}) 不匹配")

        indices['questions'] = index_q
    else:
        raise ValueError("没有可添加到FAISS索引的问题向量")

    # 构建文档索引
    if document_vectors.size > 0:
        embedding_dim_d = document_vectors.shape[1]
        index_d = faiss.IndexFlatL2(embedding_dim_d)

        logger.info(f"文档向量维度: {document_vectors.shape}")
        logger.info(f"FAISS 文档索引维度: {embedding_dim_d}")

        index_d.add(document_vectors)

        if index_d.ntotal != document_vectors.shape[0]:
            raise ValueError("文档向量添加到 FAISS 索引失败")

        indices['documents'] = index_d
    else:
        raise ValueError("没有可添加到FAISS索引的文档向量")

    logger.info(f"构建完成 - 问题索引总数: {indices['questions'].ntotal}")
    logger.info(f"构建完成 - 文档索引总数: {indices['documents'].ntotal}")

    return indices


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
