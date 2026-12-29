"""Shared generation client for all API and worker tasks.

The module keeps the original import path. Protocol and model selection live
in model_config, never in a prompt, browser request or model-name heuristic.
"""

from __future__ import annotations

import json
import logging
import os
import threading

import httpx
from service_http import ServiceTransport
from openai import AzureOpenAI, OpenAI

from metrics import metrics, track_time
from model_config import LLMConfig, ModelConfigError, ModelServiceError, OutputLimitReached, llm_config

_JSON_RULE = "Return one valid JSON object, without Markdown fences or commentary."
logger = logging.getLogger(__name__)
_client_lock = threading.Lock()
_clients = {}


def get_llm_info():
    return llm_config().public_info()


def is_configured():
    return llm_config().configured


def _client_for(cfg: LLMConfig):
    with _client_lock:
        if cfg in _clients:
            return _clients[cfg]
        timeout = float(os.getenv("LLM_TIMEOUT", "120"))
        retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
        if cfg.provider == "azure_openai":
            client = AzureOpenAI(
                api_key=cfg.api_key, azure_endpoint=cfg.base_url, api_version=cfg.version,
                timeout=float(os.getenv("AZURE_OPENAI_TIMEOUT", str(timeout))),
                max_retries=int(os.getenv("AZURE_OPENAI_MAX_RETRIES", str(retries))),
            )
        elif cfg.provider == "openai_compatible":
            client = OpenAI(
                api_key=cfg.api_key or "EMPTY", base_url=cfg.base_url,
                timeout=timeout, max_retries=retries,
                http_client=httpx.Client(timeout=timeout, trust_env=False, transport=ServiceTransport()),
            )
        else:
            headers = {}
            if cfg.provider == "anthropic":
                headers["anthropic-version"] = cfg.version
                if cfg.api_key:
                    headers["x-api-key"] = cfg.api_key
            elif cfg.api_key:
                headers["Authorization"] = f"Bearer {cfg.api_key}"
            client = httpx.Client(
                base_url=cfg.base_url, headers=headers, timeout=timeout, trust_env=False,
                transport=ServiceTransport(retries=retries),
            )
        _clients[cfg] = client
        return client


def reset_client():
    with _client_lock:
        for client in _clients.values():
            client.close()
        _clients.clear()


def _split_messages(messages, response_format):
    system, turns = [], []
    for message in messages:
        if message.get("role") == "system":
            if message.get("content"):
                system.append(str(message["content"]))
        else:
            turns.append({"role": message.get("role", "user"), "content": message.get("content", "")})
    if response_format and response_format.get("type") == "json_object":
        system.append(_JSON_RULE)
    return "\n\n".join(system), turns


def _temperature_enabled(default=True):
    return os.getenv("LLM_SEND_TEMPERATURE", "1" if default else "0").lower() in {"true", "1", "yes"}


def _budget(max_tokens, minimum=1):
    return max(int(max_tokens), int(os.getenv("LLM_MIN_OUTPUT_TOKENS", str(minimum))))


def _messages_to_responses_payload(messages, model, max_tokens, temperature, response_format=None,
                                   stream=False, *, effort=None):
    instructions, turns = _split_messages(messages, response_format)
    if effort is None:
        effort = llm_config().reasoning_effort
    payload = {"model": model, "input": turns, "stream": stream}
    if max_tokens is not None:
        payload["max_output_tokens"] = _budget(max_tokens, 1024 if effort else 1)
    if instructions:
        payload["instructions"] = instructions
    if effort:
        payload["reasoning"] = {"effort": effort}
    if _temperature_enabled(not effort):
        payload["temperature"] = temperature
    return payload


def _operation(cfg, messages, max_tokens, temperature, response_format, stream):
    if cfg.provider == "openai_responses":
        return "/responses", _messages_to_responses_payload(
            messages, cfg.model, max_tokens, temperature, response_format,
            stream, effort=cfg.reasoning_effort,
        )
    if cfg.provider == "anthropic":
        system, turns = _split_messages(messages, response_format)
        # Messages requires max_tokens even for answers with no application limit.
        if max_tokens is None:
            max_tokens = os.getenv("ANTHROPIC_MAX_TOKENS") or "4096"
        payload = {
            "model": cfg.model, "messages": turns, "max_tokens": _budget(max_tokens), "stream": stream,
        }
        if system:
            payload["system"] = system
        if _temperature_enabled(False):
            payload["temperature"] = temperature
        return "/messages", payload

    token_field = os.getenv("LLM_CHAT_TOKEN_FIELD", "max_tokens").strip()
    if token_field not in {"max_tokens", "max_completion_tokens"}:
        raise ModelConfigError("LLM_CHAT_TOKEN_FIELD must be max_tokens or max_completion_tokens.")
    payload = {"model": cfg.model, "messages": messages, "stream": stream}
    if max_tokens is not None:
        payload[token_field] = _budget(max_tokens)
    if _temperature_enabled(token_field == "max_tokens"):
        payload["temperature"] = temperature
    if response_format:
        payload["response_format"] = response_format
    return "/chat/completions", payload


def _require_text(value):
    if not isinstance(value, str) or not value.strip():
        raise ModelServiceError("The generation service returned no final text.")
    return value.strip()


def _response_text(body):
    if isinstance(body.get("output_text"), str) and body["output_text"].strip():
        return body["output_text"]
    return "".join(
        part.get("text", "")
        for item in body.get("output") or [] if item.get("type") == "message"
        for part in item.get("content") or [] if part.get("type") in {"output_text", "text"}
    )


def _check_stop(reason):
    if reason in {"length", "max_tokens", "max_output_tokens", "max_completion_tokens"}:
        raise OutputLimitReached("The answer reached the configured output limit.")
    if reason in {"model_context_window_exceeded", "content_filter", "refusal", "incomplete"}:
        raise ModelServiceError("The generation service stopped before finishing the answer.")


def _validate_response(body, limit=None):
    details = body.get("incomplete_details") or {}
    usage = body.get("usage") or {}
    tokens = usage.get("output_tokens")
    upstream_limit = body.get("max_output_tokens")
    if type(upstream_limit) is int and upstream_limit > 0:
        limit = min(limit, upstream_limit) if limit else upstream_limit
    _check_stop(details.get("reason"))
    _check_stop(body.get("finish_reason"))
    if body.get("error") or body.get("status") in {"failed", "cancelled"}:
        raise ModelServiceError("Responses API failed.")
    # Some gateways emit response.completed even when all tokens were spent
    # (reasoning tokens count too). Never cache or verify such an answer.
    if limit and type(tokens) is int and tokens >= limit:
        logger.warning("Responses output limit reached (used=%d, limit=%d)", tokens, limit)
        raise OutputLimitReached("The answer reached the configured output limit.")
    if details or body.get("status") in {"incomplete", "in_progress", "queued"} or any(
        item.get("status") in {"incomplete", "failed", "cancelled", "in_progress"}
        for item in body.get("output") or []
    ):
        raise ModelServiceError("Responses API did not complete the answer.")


def _extract_responses_text(body, limit=None):
    _validate_response(body, limit)
    return _require_text(_response_text(body))


def _record_usage(usage):
    total = usage.get("total_tokens") or (usage.get("input_tokens", 0) + usage.get("output_tokens", 0))
    if total:
        metrics.llm_tokens_total.inc(total)


def _completion(client, path, payload):
    if path == "/chat/completions":
        resp = client.chat.completions.create(**payload)
        if resp.usage:
            _record_usage({"total_tokens": resp.usage.total_tokens})
        if not resp.choices:
            raise ModelServiceError("Chat Completions returned no choices.")
        _check_stop(resp.choices[0].finish_reason)
        return _require_text(resp.choices[0].message.content)

    response = client.post(path, json=payload)
    response.raise_for_status()
    body = response.json()
    _record_usage(body.get("usage") or {})
    if path == "/responses":
        return _extract_responses_text(body, payload.get("max_output_tokens"))
    if body.get("error") or body.get("type") == "error":
        raise ModelServiceError("Claude Messages returned an error.")
    _check_stop(body.get("stop_reason"))
    return _require_text("".join(
        block.get("text", "") for block in body.get("content") or [] if block.get("type") == "text"
    ))


def _events(response):
    """Handle CRLF, multiline SSE data and proxies that omit event names."""
    event, data = "", []
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line:
            if data:
                yield event, "\n".join(data)
            event, data = "", []
    if data:
        yield event, "\n".join(data)


def _stream_http(client, path, payload):
    usage = {}
    received = []
    complete = False
    with client.stream("POST", path, json=payload) as response:
        response.raise_for_status()
        for name, raw in _events(response):
            # Consume the final HTTP chunk on success so HTTPX can reuse the
            # gateway connection. A bare [DONE] cannot certify completeness.
            if complete:
                continue
            if raw.strip() == "[DONE]" and path == "/responses":
                raise ModelServiceError("Missing Responses completion status.")
            evt = json.loads(raw)
            kind = evt.get("type") or name
            if kind in {"error", "response.failed", "response.cancelled"} or evt.get("error"):
                raise ModelServiceError("Generation failed during streaming.")
            if path == "/responses":
                if kind == "response.output_text.delta" and evt.get("delta"):
                    received.append(evt["delta"])
                    yield evt["delta"]
                elif kind in {"response.completed", "response.incomplete"}:
                    final = evt.get("response") or {}
                    _record_usage(final.get("usage") or {})
                    text = _response_text(final)
                    streamed = "".join(received)
                    if text and text.startswith(streamed) and len(text) > len(streamed):
                        yield text[len(streamed):]
                    _validate_response(final, payload.get("max_output_tokens"))
                    if kind == "response.incomplete" or (text and not text.startswith(streamed)):
                        raise ModelServiceError("The final text did not match a completed answer.")
                    complete = True
            elif kind == "message_start":
                usage.update((evt.get("message") or {}).get("usage") or {})
            elif kind == "content_block_start":
                block = evt.get("content_block") or {}
                if block.get("type") == "text" and block.get("text"):
                    yield block["text"]
            elif kind == "content_block_delta":
                delta = evt.get("delta") or {}
                if delta.get("type") == "text_delta" and delta.get("text"):
                    yield delta["text"]
            elif kind == "message_delta":
                _check_stop((evt.get("delta") or {}).get("stop_reason"))
                usage.update(evt.get("usage") or {})
            elif kind == "message_stop":
                _record_usage(usage)
                complete = True
    if not complete:
        raise ModelServiceError("The model stream ended without a completion event.")


def _stream_chat(client, payload):
    finished = False
    stream = client.chat.completions.create(**payload)
    try:
        for chunk in stream:
            if getattr(chunk, "usage", None):
                _record_usage({"total_tokens": chunk.usage.total_tokens})
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.delta and choice.delta.content:
                yield choice.delta.content
            _check_stop(choice.finish_reason)
            if choice.finish_reason:
                finished = True
    finally:
        stream.close()
    if not finished:
        raise ModelServiceError("Chat stream ended before a finish reason.")


def _configured():
    cfg = llm_config()
    if not cfg.configured:
        raise ModelConfigError("Generation model is unavailable. Check server model settings.")
    return cfg


def chat_completion(messages, max_tokens=1024, temperature=0.7, response_format=None):
    cfg = _configured()
    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        path, payload = _operation(cfg, messages, max_tokens, temperature, response_format, False)
        return _completion(_client_for(cfg), path, payload)


def chat_completion_stream(messages, max_tokens=1024, temperature=0.7):
    cfg = _configured()
    with track_time(metrics.llm_duration, metrics.llm_calls_total, metrics.llm_errors_total):
        path, payload = _operation(cfg, messages, max_tokens, temperature, None, True)
        client = _client_for(cfg)
        stream = _stream_chat(client, payload) if path == "/chat/completions" else _stream_http(client, path, payload)
        has_text = False
        try:
            for piece in stream:
                if piece.strip():
                    has_text = True
                yield piece
        finally:
            stream.close()
        if not has_text:
            raise ModelServiceError("The model stream contained no answer text.")
