"""Shared Azure OpenAI client configuration and utilities.

This module provides a centralized client for Azure OpenAI API calls,
eliminating code duplication between answer_generator and question_generator.
"""

import os
import logging
from typing import Optional
from functools import lru_cache

from dotenv import load_dotenv
from openai import AzureOpenAI

from metrics import metrics, track_time

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

# Configuration from environment
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

# Lazy-initialized client
_client: Optional[AzureOpenAI] = None


def get_client() -> AzureOpenAI:
    """Get or create the Azure OpenAI client (singleton).

    Raises:
        ValueError: If required environment variables are not set.
    """
    global _client
    if _client is None:
        if not AZURE_OPENAI_ENDPOINT or not AZURE_OPENAI_API_KEY:
            raise ValueError(
                "Azure OpenAI configuration missing. "
                "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY environment variables."
            )
        _client = AzureOpenAI(
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_API_KEY,
            api_version=API_VERSION,
        )
        logger.info(f"Azure OpenAI client initialized for endpoint: {AZURE_OPENAI_ENDPOINT}")
    return _client


def reset_client() -> None:
    """Reset the client (useful for testing or reconnection)."""
    global _client
    _client = None


def chat_completion(
    messages: list,
    max_tokens: int = 300,
    temperature: float = 0.7,
    deployment: Optional[str] = None,
) -> str:
    """Make a chat completion request to Azure OpenAI.

    Args:
        messages: List of message dicts with 'role' and 'content'.
        max_tokens: Maximum tokens in response.
        temperature: Sampling temperature.
        deployment: Model deployment name (defaults to DEPLOYMENT_NAME env var).

    Returns:
        The assistant's response text.

    Raises:
        ValueError: If the API response is invalid.
    """
    deployment = deployment or DEPLOYMENT_NAME
    if not deployment:
        raise ValueError("DEPLOYMENT_NAME environment variable not set.")

    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        try:
            # Check if using a reasoning model (gpt-5.x) which requires max_completion_tokens
            is_reasoning_model = deployment.startswith('gpt-5') or deployment.startswith('o1') or deployment.startswith('o3')

            request_kwargs = {
                "model": deployment,
                "messages": messages,
                "n": 1,
            }

            if is_reasoning_model:
                # Reasoning models don't support temperature and use max_completion_tokens
                request_kwargs["max_completion_tokens"] = max_tokens
            else:
                request_kwargs["max_tokens"] = max_tokens
                request_kwargs["temperature"] = temperature

            response = get_client().chat.completions.create(**request_kwargs)

            # Track token usage if available
            if hasattr(response, 'usage') and response.usage:
                total_tokens = response.usage.total_tokens
                metrics.llm_tokens_total.inc(total_tokens)
                logger.debug(f"LLM call used {total_tokens} tokens")

            choices = response.choices
            if not choices:
                raise ValueError("API response contained no choices")

            content = choices[0].message.content
            if content is None:
                raise ValueError("API response message content was None")

            return content.strip()

        except Exception as e:
            logger.error(f"Azure OpenAI API call failed: {e}")
            raise


def is_configured() -> bool:
    """Check if Azure OpenAI is properly configured."""
    return bool(AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY and DEPLOYMENT_NAME)
