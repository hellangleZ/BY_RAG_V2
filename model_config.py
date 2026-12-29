"""One deployment-wide model configuration shared by API and worker processes."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dotenv import load_dotenv

load_dotenv()


class ModelConfigError(ValueError):
    """Configuration failure whose message is safe to display."""


class ModelServiceError(ValueError):
    """A model failed to produce a usable result."""


class OutputLimitReached(ModelServiceError):
    """The upstream model exhausted its output budget, possibly after sending partial text."""


def _value(name, default=""):
    return (os.getenv(name) or default).strip()


def _provider():
    explicit = _value("LLM_PROVIDER").lower()
    if not explicit:
        if _value("LLM_BASE_URL"):
            return "openai_responses" if _value("LLM_USE_RESPONSES_API", "1") == "1" else "openai_compatible"
        if _value("ANTHROPIC_API_KEY"):
            return "anthropic"
        if _value("AZURE_OPENAI_ENDPOINT"):
            return "azure_openai"
        return "openai_responses"
    if explicit in {"responses", "response", "openai_responses"}:
        return "openai_responses"
    if explicit in {"chat", "chat_completions", "openai_chat", "openai_compatible", "openai"}:
        return "openai_compatible"
    if explicit in {"claude", "anthropic", "anthropic_messages", "claude_messages"}:
        return "anthropic"
    if explicit in {"azure", "azure_openai"}:
        return "azure_openai"
    raise ModelConfigError("Invalid LLM_PROVIDER. Choose responses, chat, claude or azure_openai.")


def _api_root(raw, endpoint):
    # Permit a host, a versioned gateway prefix or the full operation URL.
    raw = raw.rstrip("/")
    parts = urlsplit(raw)
    if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.query
            or parts.fragment or parts.username is not None or parts.password is not None):
        raise ModelConfigError("LLM_BASE_URL requires an HTTP(S) API root without credentials, query or fragment.")
    if parts.path.endswith(endpoint):
        return raw[:-len(endpoint)]
    if parts.path.endswith(("/responses", "/messages", "/chat/completions")):
        raise ModelConfigError("LLM_BASE_URL points to a different operation than LLM_PROVIDER.")
    return raw if parts.path else raw + "/v1"


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    base_url: str
    model: str
    api_key: str = field(repr=False)
    version: str = ""
    reasoning_effort: str = ""

    @property
    def configured(self):
        if not self.base_url or not self.model:
            return False
        host = urlsplit(self.base_url).hostname
        requires_key = self.provider == "azure_openai" or host in {"api.openai.com", "api.anthropic.com"}
        return bool(self.api_key) or not requires_key

    def public_info(self):
        return {
            "provider": self.provider, "model": self.model or None, "configured": self.configured,
            "reasoning_effort": self.reasoning_effort or None,
        }


def llm_config() -> LLMConfig:
    provider = _provider()
    base, model, key = _value("LLM_BASE_URL"), _value("LLM_MODEL"), _value("LLM_API_KEY")
    if provider == "anthropic":
        base = base or _value("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
        return LLMConfig(provider, _api_root(base, "/messages"), model or _value("ANTHROPIC_MODEL"),
                         key or _value("ANTHROPIC_API_KEY"), _value("ANTHROPIC_VERSION", "2023-06-01"))
    if provider == "azure_openai":
        return LLMConfig(provider, _value("AZURE_OPENAI_ENDPOINT"), model or _value("DEPLOYMENT_NAME"),
                         _value("AZURE_OPENAI_API_KEY"), _value("AZURE_OPENAI_API_VERSION", "2024-10-21"))
    endpoint = "/responses" if provider == "openai_responses" else "/chat/completions"
    effort = _value("LLM_REASONING_EFFORT").lower() if provider == "openai_responses" else ""
    if effort in {"off", "disabled"}:
        effort = ""
    return LLMConfig(provider, _api_root(base or "https://api.openai.com", endpoint),
                     model, key or _value("OPENAI_API_KEY"), reasoning_effort=effort)


def embedding_params() -> dict:
    """Only server settings are allowed to select the corpus embedding space."""
    provider = _value("EMBEDDING_PROVIDER").lower()
    if not provider:
        if _value("EMBEDDING_BASE_URL"):
            provider = "openai_compatible"
        elif _value("AZURE_OPENAI_ENDPOINT") and _value("AZURE_OPENAI_API_KEY"):
            provider = "azure_openai"
        else:
            provider = "local"

    if provider in {"openai_compatible", "openai"}:
        return {
            "model_type": "openai_compatible", "api_base": _value("EMBEDDING_BASE_URL"),
            "api_key": _value("EMBEDDING_API_KEY"), "embedding_model": _value("EMBEDDING_MODEL"),
            "query_prefix": os.getenv("EMBEDDING_QUERY_PREFIX", ""),
        }
    if provider in {"azure_openai", "azure"}:
        return {
            "model_type": "azure_openai", "api_key": _value("AZURE_OPENAI_API_KEY"),
            "api_base": _value("AZURE_OPENAI_ENDPOINT"),
            "api_version": _value("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            "embedding_model": _value("AZURE_OPENAI_EMBEDDING_MODEL"),
        }
    if provider == "local":
        return {
            "model_type": "local", "model_name": _value("DEFAULT_LOCAL_MODEL_NAME"),
            "device": _value("DEFAULT_LOCAL_DEVICE", "cpu"),
        }
    raise ModelConfigError("Invalid EMBEDDING_PROVIDER. Choose openai_compatible, azure_openai or local.")


def embedding_info() -> dict:
    params = embedding_params()
    model = params.get("embedding_model") or params.get("model_name")
    ready = bool(model)
    if params["model_type"] != "local":
        ready = ready and bool(params.get("api_base"))
    if params["model_type"] == "azure_openai":
        ready = ready and bool(params.get("api_key"))
    return {"provider": params["model_type"], "model": model or None, "configured": ready}


def answer_cache_tag():
    cfg = llm_config()
    return (
        "routed-evidence-v2", cfg.provider, cfg.model, cfg.base_url, cfg.version, cfg.reasoning_effort,
        *(_value(k) for k in (
            "ANSWER_MAX_TOKENS", "ANTHROPIC_MAX_TOKENS", "LLM_MIN_OUTPUT_TOKENS", "LLM_SEND_TEMPERATURE",
            "LLM_CHAT_TOKEN_FIELD", "RERANK_MODEL", "RERANK_BASE_URL",
            "DECISION_MODEL", "DECISION_API_URL", "QDRANT_URL", "GROUNDING_MAX_CALLS",
            "RERANK_BATCH_SIZE",
        )),
    )


def model_profile():
    """Compare API and worker settings without serializing keys or exposing endpoint URLs."""
    embedding = {key: value for key, value in embedding_params().items() if key != "api_key"}
    values = [answer_cache_tag(), embedding, _value("QDRANT_COLLECTION_PREFIX", "byrag"),
              _value("GRAPH_MAX_TOKENS"), _value("QUESTION_GEN_MAX_TOKENS")]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]
