"""Shared Azure OpenAI client configuration and utilities.

This module provides a centralized, thread-safe client for Azure OpenAI API
calls, eliminating code duplication across answer_generator, question_generator,
and graph_builder.
"""

import os
import logging
import threading
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv
from openai import AzureOpenAI

from metrics import metrics, track_time

# Load environment variables once without overriding already-set variables.
load_dotenv()

logger = logging.getLogger(__name__)

# Thread-safe cached client keyed by (endpoint, api_key, api_version) so runtime
# env overrides (e.g. in tests or key rotation) take effect automatically.
_client_lock = threading.Lock()
_client: Optional[AzureOpenAI] = None
_client_key: Optional[Tuple[str, str, str]] = None


def _get_config() -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    deployment = os.getenv("DEPLOYMENT_NAME")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    return endpoint, api_key, deployment, api_version


def is_reasoning_model(deployment: str) -> bool:
    """Return True for OpenAI reasoning deployments (gpt-5*, o1*, o3*, o4*)."""
    name = (deployment or "").lower()
    return name.startswith(("gpt-5", "o1", "o3", "o4"))


def get_client() -> AzureOpenAI:
    """Get or create the Azure OpenAI client (thread-safe, config-aware).

    Raises:
        ValueError: If required environment variables are not set.
    """
    global _client, _client_key
    endpoint, api_key, _, api_version = _get_config()
    if not endpoint or not api_key:
        raise ValueError(
            "Azure OpenAI configuration missing. "
            "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY environment variables."
        )

    key = (endpoint, api_key, api_version)
    with _client_lock:
        if _client is None or _client_key != key:
            timeout = float(os.getenv("AZURE_OPENAI_TIMEOUT", "60"))
            max_retries = int(os.getenv("AZURE_OPENAI_MAX_RETRIES", "2"))
            _client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=api_version,
                timeout=timeout,
                max_retries=max_retries,
            )
            _client_key = key
            logger.info("Azure OpenAI client initialized for endpoint: %s", endpoint)
        return _client


def reset_client() -> None:
    """Reset the cached client (useful for testing or reconnection)."""
    global _client, _client_key
    with _client_lock:
        _client = None
        _client_key = None


def chat_completion(
    messages: list,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    deployment: Optional[str] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> str:
    """Make a chat completion request to Azure OpenAI.

    Automatically handles reasoning models (which require max_completion_tokens
    and disallow custom temperature) vs standard chat models.
    """
    _, _, default_deployment, _ = _get_config()
    deployment = deployment or default_deployment
    if not deployment:
        raise ValueError("DEPLOYMENT_NAME environment variable not set.")

    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        try:
            reasoning = is_reasoning_model(deployment)

            request_kwargs: Dict[str, Any] = {
                "model": deployment,
                "messages": messages,
                "n": 1,
            }

            if reasoning:
                # Reasoning models include thinking tokens inside max_completion_tokens,
                # so ensure enough headroom to avoid empty responses.
                request_kwargs["max_completion_tokens"] = max(max_tokens, 1024)
            else:
                request_kwargs["max_tokens"] = max_tokens
                request_kwargs["temperature"] = temperature

            if response_format is not None:
                request_kwargs["response_format"] = response_format

            response = get_client().chat.completions.create(**request_kwargs)

            if hasattr(response, "usage") and response.usage:
                total_tokens = getattr(response.usage, "total_tokens", 0) or 0
                if total_tokens:
                    metrics.llm_tokens_total.inc(total_tokens)
                    logger.debug("LLM call used %d tokens", total_tokens)

            choices = response.choices
            if not choices:
                raise ValueError("API response contained no choices")

            content = choices[0].message.content
            if content is None:
                raise ValueError("API response message content was None")

            return content.strip()

        except Exception as e:
            logger.error("Azure OpenAI API call failed: %s", e)
            raise


def chat_completion_stream(
    messages: list,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    deployment: Optional[str] = None,
):
    """Yield text deltas incrementally from Azure OpenAI for low-TTFT streaming."""
    _, _, default_deployment, _ = _get_config()
    deployment = deployment or default_deployment
    if not deployment:
        raise ValueError("DEPLOYMENT_NAME environment variable not set.")

    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        try:
            reasoning = is_reasoning_model(deployment)
            request_kwargs: Dict[str, Any] = {
                "model": deployment,
                "messages": messages,
                "n": 1,
                "stream": True,
            }
            if reasoning:
                request_kwargs["max_completion_tokens"] = max(max_tokens, 1024)
            else:
                request_kwargs["max_tokens"] = max_tokens
                request_kwargs["temperature"] = temperature

            stream = get_client().chat.completions.create(**request_kwargs)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0], "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    yield piece
        except Exception as e:
            logger.error("Azure OpenAI streaming call failed: %s", e)
            raise


def is_configured() -> bool:
    """Check if Azure OpenAI is properly configured."""
    endpoint, api_key, deployment, _ = _get_config()
    return bool(endpoint and api_key and deployment)
