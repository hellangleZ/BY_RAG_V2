"""Unified multi-provider LLM client for BY_RAG_V2.

Supports three protocols seamlessly via environment variables while maintaining
100% backward compatibility with the original Azure OpenAI interface:

1. ``openai_responses`` — Native OpenAI Responses API (``POST /v1/responses``),
   ideal for Muse-Glimmer-1.5 / SGLang / GPT-5 reasoning deployments with SSE
   ``response.output_text.delta`` streaming and configurable ``reasoning.effort``.
2. ``openai_compatible`` — Standard ``POST /v1/chat/completions`` (Qwen4 / vLLM /
   SGLang / OpenAI / DeepSeek).
3. ``azure_openai`` — Azure OpenAI Service (default fallback when Azure env vars
   are configured).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, Generator, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from openai import AzureOpenAI, OpenAI

from metrics import metrics, track_time

load_dotenv()

logger = logging.getLogger(__name__)

_client_lock = threading.Lock()
_azure_client: Optional[AzureOpenAI] = None
_azure_client_key: Optional[Tuple[str, str, str]] = None
_openai_client: Optional[OpenAI] = None
_openai_client_key: Optional[Tuple[str, str]] = None
_responses_http: Optional[httpx.Client] = None
_responses_http_key: Optional[Tuple[str, str]] = None


def _resolve_provider() -> str:
    """Resolve active LLM provider from env vars."""
    explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if explicit in ("openai_responses", "responses"):
        return "openai_responses"
    if explicit in ("openai_compatible", "openai"):
        return "openai_compatible"
    if explicit in ("azure_openai", "azure"):
        return "azure_openai"

    # Auto-detect: prefer LLM_BASE_URL when configured, otherwise Azure OpenAI.
    if os.getenv("LLM_BASE_URL"):
        return "openai_responses" if os.getenv("LLM_USE_RESPONSES_API", "1") == "1" else "openai_compatible"
    return "azure_openai"


def _get_azure_config() -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    deployment = os.getenv("DEPLOYMENT_NAME")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    return endpoint, api_key, deployment, api_version


def _get_llm_config() -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    provider = _resolve_provider()
    if provider == "azure_openai":
        endpoint, api_key, deployment, _ = _get_azure_config()
        return provider, endpoint, api_key, deployment
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL") or os.getenv("DEPLOYMENT_NAME")
    return provider, base_url, api_key, model


def get_llm_info() -> dict:
    """Return non-sensitive metadata describing the active LLM provider."""
    provider, base_url, _, model = _get_llm_config()
    return {
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "configured": is_configured(),
        "reasoning_effort": os.getenv("LLM_REASONING_EFFORT", "low") if provider == "openai_responses" else None,
    }


def is_reasoning_model(deployment: str) -> bool:
    """Return True for OpenAI reasoning deployments (gpt-5*, o1*, o3*, o4*, muse*)."""
    name = (deployment or "").lower()
    return name.startswith(("gpt-5", "o1", "o3", "o4")) or "muse" in name


def get_client() -> AzureOpenAI:
    """Get or create the Azure OpenAI client (backward-compatible singleton)."""
    global _azure_client, _azure_client_key
    endpoint, api_key, _, api_version = _get_azure_config()
    if not endpoint or not api_key:
        raise ValueError(
            "Azure OpenAI configuration missing. "
            "Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY environment variables."
        )

    key = (endpoint, api_key, api_version)
    with _client_lock:
        if _azure_client is None or _azure_client_key != key:
            timeout = float(os.getenv("AZURE_OPENAI_TIMEOUT", "60"))
            max_retries = int(os.getenv("AZURE_OPENAI_MAX_RETRIES", "2"))
            _azure_client = AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=api_version,
                timeout=timeout,
                max_retries=max_retries,
            )
            _azure_client_key = key
            logger.info("Azure OpenAI client initialized for endpoint: %s", endpoint)
        return _azure_client


def _get_openai_compat_client(base_url: str, api_key: str) -> OpenAI:
    global _openai_client, _openai_client_key
    key = (base_url, api_key)
    with _client_lock:
        if _openai_client is None or _openai_client_key != key:
            timeout = float(os.getenv("LLM_TIMEOUT", "90"))
            max_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
            _openai_client = OpenAI(
                base_url=base_url.rstrip("/"),
                api_key=api_key or "EMPTY",
                timeout=timeout,
                max_retries=max_retries,
                http_client=httpx.Client(timeout=timeout, trust_env=False),
            )
            _openai_client_key = key
            logger.info("OpenAI-compatible client initialized for %s", base_url)
        return _openai_client


def _get_responses_http(base_url: str, api_key: str) -> httpx.Client:
    global _responses_http, _responses_http_key
    key = (base_url.rstrip("/"), api_key)
    with _client_lock:
        if _responses_http is None or _responses_http_key != key:
            timeout = float(os.getenv("LLM_TIMEOUT", "120"))
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            _responses_http = httpx.Client(
                base_url=base_url.rstrip("/"),
                headers=headers,
                timeout=timeout,
                trust_env=False,
            )
            _responses_http_key = key
            logger.info("OpenAI Responses API client initialized for %s", base_url)
        return _responses_http


def reset_client() -> None:
    """Reset all cached clients (useful for testing or runtime reconfiguration)."""
    global _azure_client, _azure_client_key, _openai_client, _openai_client_key, _responses_http, _responses_http_key
    with _client_lock:
        _azure_client = None
        _azure_client_key = None
        _openai_client = None
        _openai_client_key = None
        if _responses_http is not None:
            try:
                _responses_http.close()
            except Exception:
                pass
        _responses_http = None
        _responses_http_key = None


# --- OpenAI Responses API helpers (Muse-Glimmer / SGLang / GPT-5) ---------

def _messages_to_responses_payload(
    messages: List[dict],
    model: str,
    max_tokens: int,
    temperature: float,
    response_format: Optional[Dict[str, Any]] = None,
    stream: bool = False,
) -> dict:
    system_parts = []
    input_items = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            if content:
                system_parts.append(str(content))
        else:
            input_items.append({"role": role, "content": str(content)})

    if response_format and response_format.get("type") == "json_object":
        system_parts.append("IMPORTANT: Return ONLY a valid JSON object with no markdown fences or extra text.")

    # Reasoning models spend tokens on internal reasoning before final message output,
    # so guarantee ample output headroom to prevent truncated/missing message blocks.
    reasoning_effort = (os.getenv("LLM_REASONING_EFFORT", "low") or "low").strip().lower()
    min_budget = 1024 if is_reasoning_model(model) else 256
    payload: Dict[str, Any] = {
        "model": model,
        "input": input_items or [{"role": "user", "content": ""}],
        "max_output_tokens": max(int(max_tokens or 1024), min_budget),
        "stream": stream,
    }
    if system_parts:
        payload["instructions"] = "\n\n".join(system_parts)
    if reasoning_effort in ("minimal", "low", "medium", "high"):
        payload["reasoning"] = {"effort": reasoning_effort}
    if not is_reasoning_model(model):
        payload["temperature"] = temperature
    return payload


def _extract_responses_text(body: dict) -> str:
    """Extract final assistant text from an OpenAI Responses API JSON payload."""
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return body["output_text"].strip()

    texts: List[str] = []
    for item in body.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") in ("output_text", "text") and part.get("text"):
                    texts.append(part["text"])
    if texts:
        return "".join(texts).strip()

    raise ValueError("Responses API returned no final message text (increase max_output_tokens or lower reasoning effort).")


def _responses_completion(
    messages: list,
    model: str,
    base_url: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
    response_format: Optional[Dict[str, Any]],
) -> str:
    client = _get_responses_http(base_url, api_key)
    payload = _messages_to_responses_payload(
        messages, model=model, max_tokens=max_tokens, temperature=temperature, response_format=response_format, stream=False
    )
    resp = client.post("/responses", json=payload)
    resp.raise_for_status()
    body = resp.json()

    usage = body.get("usage") or {}
    total_tokens = usage.get("total_tokens") or 0
    if total_tokens:
        metrics.llm_tokens_total.inc(total_tokens)

    return _extract_responses_text(body)


def _responses_completion_stream(
    messages: list,
    model: str,
    base_url: str,
    api_key: str,
    max_tokens: int,
    temperature: float,
) -> Generator[str, None, None]:
    client = _get_responses_http(base_url, api_key)
    payload = _messages_to_responses_payload(
        messages, model=model, max_tokens=max_tokens, temperature=temperature, stream=True
    )
    with client.stream("POST", "/responses", json=payload) as resp:
        resp.raise_for_status()
        current_event = ""
        for raw_line in resp.iter_lines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            evt_type = evt.get("type") or current_event
            if evt_type == "response.output_text.delta":
                delta = evt.get("delta")
                if delta:
                    yield delta
            elif evt_type == "response.completed":
                usage = (evt.get("response") or {}).get("usage") or {}
                total_tokens = usage.get("total_tokens") or 0
                if total_tokens:
                    metrics.llm_tokens_total.inc(total_tokens)


# --- Public Unified Functions ---------------------------------------------

def chat_completion(
    messages: list,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    deployment: Optional[str] = None,
    response_format: Optional[Dict[str, Any]] = None,
) -> str:
    """Make a chat/response completion request using the active configured LLM provider."""
    provider, base_url, api_key, default_model = _get_llm_config()
    model = deployment or default_model
    if not model:
        raise ValueError("LLM_MODEL or DEPLOYMENT_NAME environment variable not set.")

    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        try:
            if provider == "openai_responses":
                if not base_url:
                    raise ValueError("LLM_BASE_URL must be set for openai_responses provider.")
                return _responses_completion(
                    messages,
                    model=model,
                    base_url=base_url,
                    api_key=api_key or "",
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_format=response_format,
                )

            if provider == "openai_compatible":
                if not base_url:
                    raise ValueError("LLM_BASE_URL must be set for openai_compatible provider.")
                client = _get_openai_compat_client(base_url, api_key or "")
            else:
                client = get_client()

            reasoning = is_reasoning_model(model)
            request_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "n": 1,
            }
            if reasoning:
                request_kwargs["max_completion_tokens"] = max(max_tokens, 1024)
            else:
                request_kwargs["max_tokens"] = max_tokens
                request_kwargs["temperature"] = temperature

            if response_format is not None:
                request_kwargs["response_format"] = response_format

            response = client.chat.completions.create(**request_kwargs)

            if hasattr(response, "usage") and response.usage:
                total_tokens = getattr(response.usage, "total_tokens", 0) or 0
                if total_tokens:
                    metrics.llm_tokens_total.inc(total_tokens)

            choices = response.choices
            if not choices:
                raise ValueError("API response contained no choices")

            content = choices[0].message.content
            if content is None:
                raise ValueError("API response message content was None")

            return content.strip()

        except Exception as e:
            logger.error("LLM API call failed (provider=%s, model=%s): %s", provider, model, e)
            raise


def chat_completion_stream(
    messages: list,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    deployment: Optional[str] = None,
):
    """Yield text deltas incrementally from the active LLM provider for low-TTFT SSE."""
    provider, base_url, api_key, default_model = _get_llm_config()
    model = deployment or default_model
    if not model:
        raise ValueError("LLM_MODEL or DEPLOYMENT_NAME environment variable not set.")

    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        try:
            if provider == "openai_responses":
                if not base_url:
                    raise ValueError("LLM_BASE_URL must be set for openai_responses provider.")
                yield from _responses_completion_stream(
                    messages,
                    model=model,
                    base_url=base_url,
                    api_key=api_key or "",
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return

            client = _get_openai_compat_client(base_url, api_key or "") if provider == "openai_compatible" else get_client()
            reasoning = is_reasoning_model(model)
            request_kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "n": 1,
                "stream": True,
            }
            if reasoning:
                request_kwargs["max_completion_tokens"] = max(max_tokens, 1024)
            else:
                request_kwargs["max_tokens"] = max_tokens
                request_kwargs["temperature"] = temperature

            stream = client.chat.completions.create(**request_kwargs)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = getattr(chunk.choices[0], "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    yield piece
        except Exception as e:
            logger.error("LLM streaming call failed (provider=%s, model=%s): %s", provider, model, e)
            raise


def is_configured() -> bool:
    """Return True if the active LLM provider has all required credentials."""
    provider, base_url, api_key, model = _get_llm_config()
    if provider in ("openai_responses", "openai_compatible"):
        return bool(base_url and model)
    return bool(base_url and api_key and model)
