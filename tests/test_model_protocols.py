"""Wire-format tests. The real clients use a local HTTP transport double."""

import asyncio
import json

import httpx
import pytest

import azure_client
from model_config import ModelConfigError, llm_config

MESSAGES = [{"role": "system", "content": "Be precise"}, {"role": "user", "content": "Hello"}]


def _sse(events):
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"},
        content="".join("data: " + json.dumps(e, ensure_ascii=False) + "\r\n\r\n" for e in events),
    )


@pytest.fixture
def wire(monkeypatch):
    azure_client.reset_client()
    calls = []
    replies = []

    def handle(transport, req):
        calls.append((req, json.loads(req.content)))
        assert replies, "Unexpected upstream request"
        return replies.pop(0)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.test/ai/v1/")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "arbitrary-deployment")
    monkeypatch.setenv("LLM_MAX_RETRIES", "0")
    yield calls, replies
    azure_client.reset_client()


@pytest.mark.parametrize("protocol,endpoint", [
    ("responses", "responses"), ("chat", "chat/completions"), ("claude", "messages"),
])
def test_protocol_request_and_streaming(wire, monkeypatch, protocol, endpoint):
    calls, replies = wire
    monkeypatch.setenv("LLM_PROVIDER", protocol)
    if protocol == "claude":
        monkeypatch.setenv("ANTHROPIC_VERSION", "2023-06-01")
        replies.append(httpx.Response(200, json={"content": [
            {"type": "thinking", "thinking": "ignored"}, {"type": "text", "text": "答"},
            {"type": "text", "text": "案"},
        ]}))
        replies.append(_sse([
            {"type": "message_start", "message": {"usage": {"input_tokens": 7}}},
            {"type": "ping"},
            {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "ignored"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "答"}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "案"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        ]))
    elif protocol == "responses":
        replies.append(httpx.Response(200, json={"output_text": "答案", "status": "completed"}))
        replies.append(_sse([
            {"type": "response.output_text.delta", "delta": "答"},
            {"type": "response.output_text.delta", "delta": "案"},
            {"type": "response.completed"},
        ]))
    else:
        replies.append(httpx.Response(200, json={"choices": [
            {"index": 0, "message": {"role": "assistant", "content": "答案"}, "finish_reason": "stop"}
        ]}))
        replies.append(_sse([
            {"choices": [{"index": 0, "delta": {"content": "答"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "案"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]))

    assert azure_client.chat_completion(MESSAGES, response_format={"type": "json_object"}) == "答案"
    assert list(azure_client.chat_completion_stream(MESSAGES)) == ["答", "案"]
    assert len(calls) == 2
    for i, (req, body) in enumerate(calls):
        assert req.method == "POST"
        assert req.url.path == "/ai/v1/" + endpoint
        assert body["model"] == "arbitrary-deployment"
        assert body["stream"] is bool(i)
        if protocol == "claude":
            assert req.headers["x-api-key"] == "test-key"
            assert req.headers["anthropic-version"] == "2023-06-01"
            assert "authorization" not in req.headers
            assert "response_format" not in body and "max_tokens" in body
            assert body["system"].startswith("Be precise") and body["messages"] == MESSAGES[1:]
            if not i:
                assert "JSON" in body["system"]
        else:
            assert req.headers["authorization"] == "Bearer test-key"
            if protocol == "responses":
                assert body["instructions"].startswith("Be precise")
                assert body["input"] == MESSAGES[1:] and "max_output_tokens" in body
                assert "reasoning" not in body
            else:
                assert body["messages"] == MESSAGES
                assert "max_tokens" in body
                if not i:
                    assert body["response_format"]["type"] == "json_object"


@pytest.mark.parametrize("provider,events", [
    ("claude", [{"type": "error", "error": {"type": "overloaded_error"}}]),
    ("claude", [{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}}]),
    ("responses", [{"type": "response.failed"}]),
    ("responses", [{"type": "response.incomplete"}]),
    ("responses", [{"type": "response.completed"}]),
    ("chat", [{"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}]}]),
])
def test_failed_or_truncated_stream_is_not_a_success(wire, monkeypatch, provider, events):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    wire[1].append(_sse(events))
    with pytest.raises(ValueError):
        list(azure_client.chat_completion_stream(MESSAGES))


def test_claude_json_graph_extraction(wire, monkeypatch):
    from graph_builder import GraphBuilder

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1/messages")
    wire[1].append(httpx.Response(200, json={"content": [
        {"type": "text", "text": '{"entities": [{"name": "Alice", "type": "Person"}], "relations":[]}'}
    ]}))
    result = asyncio.run(GraphBuilder().extract_from_chunk("Alice", max_retries=0))
    assert not result.error and result.entities[0].name == "Alice"
    assert wire[0][0][0].url.path == "/v1/messages"
    assert "JSON" in wire[0][0][1]["system"]


def test_chat_parameters_are_configurable(wire, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_CHAT_TOKEN_FIELD", "max_completion_tokens")
    monkeypatch.setenv("LLM_MIN_OUTPUT_TOKENS", "1500")
    monkeypatch.setenv("LLM_SEND_TEMPERATURE", "0")
    wire[1].append(httpx.Response(200, json={"choices": [
        {"message": {"content": "ok", "role": "assistant"}, "finish_reason": "stop"}
    ]}))
    assert azure_client.chat_completion(MESSAGES) == "ok"
    sent = wire[0][0][1]
    assert sent["max_completion_tokens"] == 1500 and "max_tokens" not in sent and "temperature" not in sent


def test_config_aliases_and_no_silent_protocol_fallback(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("ANTHROPIC_MODEL", "deployment")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    cfg = llm_config()
    assert cfg.base_url == "https://api.anthropic.com/v1" and cfg.model == "deployment"
    assert cfg.configured and "test-key" not in repr(cfg)
    monkeypatch.setenv("LLM_PROVIDER", "custom-typo")
    with pytest.raises(ModelConfigError):
        llm_config()


def test_site_settings_are_read_only(client, auth_headers, monkeypatch, qdrant_stub):
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "server-choice")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.test")
    monkeypatch.setenv("DECISION_MODEL", "router-a")
    monkeypatch.setenv("RERANK_MODEL", "ranker-a")
    info = client.get("/api/cluster/status", headers=auth_headers).json()
    assert info["models"]["llm"]["model"] == "server-choice"
    assert info["models"]["llm"]["provider"] == "anthropic"
    assert info["models"]["decision"]["model"] == "router-a"
    assert info["models"]["reranker"]["model"] == "ranker-a"
    assert "test-key" not in str(info) and "gateway.test" not in str(info)
    assert info["vector_engine"]["backend"] == "qdrant"
    assert info["model_profile"] == info["workers"][0]["model_profile"]
    assert "uri" not in info["neo4j"]
    assert "uri" not in client.get("/graph/health", headers=auth_headers).json()
    for endpoint in ("/api/query", "/api/query/stream"):
        for key in ("vectorizer_params", "model", "provider"):
            r = client.post(endpoint, json={"question": "hi", key: "client-choice"}, headers=auth_headers)
            assert r.status_code == 422


def test_no_model_does_not_publish_placeholder(client, auth_headers, qdrant_stub):
    upload = {"files": ("note.txt", b"new text", "text/plain")}
    result = client.post("/api/build", files=upload, headers=auth_headers)
    assert result.status_code == 503
    assert not client.get("/api/corpus/stats", headers=auth_headers).json()["ready"]


@pytest.mark.parametrize("verdict", [
    {"are_duplicates": "false", "confidence": 1},
    {"are_duplicates": True},
    {"are_duplicates": True, "confidence": float("nan")},
    {"are_duplicates": False, "confidence": 2},
    None,
])
def test_invalid_or_absent_model_never_mutates_graph(monkeypatch, verdict):
    from graph_builder import GraphQuerier

    candidate = {
        "entity1": {"name": "城东村", "type": "Place", "rel_count": 2, "aliases": ["城东镇"]},
        "entity2": {"name": "城东镇", "type": "Place", "rel_count": 3},
        "similarity_score": 0.98, "match_type": "alias",
    }
    graph = GraphQuerier(tenant_id="test")
    monkeypatch.setattr(graph, "scan_duplicate_entities", lambda **kw: [candidate])
    monkeypatch.setattr(graph, "merge_entities", lambda *a, **kw: pytest.fail("unexpected merge"))
    monkeypatch.setattr(graph, "dismiss_false_alias", lambda *a, **kw: pytest.fail("unexpected alias removal"))
    monkeypatch.setattr(azure_client, "is_configured", lambda: verdict is not None)
    monkeypatch.setattr(azure_client, "chat_completion", lambda *a, **kw: json.dumps(verdict))
    assert graph.confirm_duplicate_with_llm(candidate["entity1"], candidate["entity2"])["skip"]
    monkeypatch.setattr(azure_client, "chat_completion", lambda *a, **kw: json.dumps([dict(verdict, id=1)]))
    result = graph.auto_resolve_duplicates("test", min_confidence=0.85)
    assert result["merged_count"] == result["cleaned_aliases_count"] == 0


@pytest.mark.parametrize("protocol", ["azure_openai", "openai_compatible"])
def test_single_worker_processes_all_embedding_batches(monkeypatch, protocol):
    from types import SimpleNamespace
    import vectorizer

    monkeypatch.setattr(vectorizer, "EMBEDDING_BATCH_SIZE", 2)
    monkeypatch.setattr(vectorizer, "EMBEDDING_MAX_WORKERS", 1)
    batches = []

    def embed(input, model):
        assert model == "deployment"
        batches.append(input)
        return [{"index": i, "embedding": [int(t), 1]} for i, t in reversed(list(enumerate(input)))]

    def create(**kwargs):
        return SimpleNamespace(data=[SimpleNamespace(**row) for row in embed(**kwargs)])

    def post(path, json):
        assert path == "/embeddings"
        return httpx.Response(200, json={"data": embed(**json)}, request=httpx.Request("POST", "http://test"))

    monkeypatch.setattr(vectorizer, "get_azure_client",
                        lambda *a: SimpleNamespace(embeddings=SimpleNamespace(create=create)))
    monkeypatch.setattr(vectorizer, "_get_cached_http_client", lambda *a: SimpleNamespace(post=post))
    for _ in range(2):
        vec = vectorizer.vectorize_questions(["1", "2", "3", "1", "4", "5"], model_type=protocol,
                                             embedding_model="deployment", api_base="http://test", api_key="test")
        assert vec.shape == (6, 2)
        assert vec[:, 0].tolist() == [1, 2, 3, 1, 4, 5]
    assert batches == [["1", "2"], ["3", "4"], ["5"]]


def test_embedding_rejects_missing_indices_or_invalid_values():
    from model_config import ModelServiceError
    from vectorizer import _embedding_batches, _ordered_vectors

    with pytest.raises(ModelServiceError):
        _ordered_vectors([(0, [1]), (0, [2])])
    for rows in ([], [[float("nan")]], [[]], [[1], [2]]):
        with pytest.raises(ModelServiceError):
            _embedding_batches(["one"], "malformed-service", lambda batch: rows)


def test_azure_deployment_compatibility(wire, monkeypatch):
    monkeypatch.delenv("LLM_MODEL")
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("DEPLOYMENT_NAME", "legacy-deployment")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-azure")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://azure.test/")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    wire[1].append(httpx.Response(200, json={"choices": [
        {"message": {"content": "ok", "role": "assistant"}, "finish_reason": "stop"}
    ]}))
    assert azure_client.chat_completion(MESSAGES) == "ok"
    request, body = wire[0][0]
    assert request.url.path == "/openai/deployments/legacy-deployment/chat/completions"
    assert request.url.params["api-version"] == "2024-10-21"
    assert body["model"] == "legacy-deployment"


def test_worker_uses_server_embedding_even_with_previous_queue_payload(monkeypatch):
    import core_logic
    from job_queue import execute_job_payload

    monkeypatch.setenv("EMBEDDING_MODEL", "server-encoder")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://gateway.test")
    delivered = {}
    monkeypatch.setattr(core_logic, "handle_document_processing_pipeline",
                        lambda **kwargs: delivered.update(kwargs) or {"status": "ok"})
    execute_job_payload(
        "build_corpus", "t1",
        {"saved_paths": ["note.txt"], "vectorizer_params": {"embedding_model": "stale-client-value"}},
        lambda *a: None,
    )
    assert delivered["vectorizer_config"]["embedding_model"] == "server-encoder"


def test_wrong_operation_is_rejected(wire, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.test/v1/responses")
    with pytest.raises(ModelConfigError):
        llm_config()


def test_graph_model_failures_are_visible_for_sync_and_queued_jobs(client, auth_headers, monkeypatch):
    import core_logic
    from graph_builder import GraphBuildResult, GraphBuilder
    from job_queue import execute_job_payload

    async def failed(self, *args, **kwargs):
        return GraphBuildResult(chunks_processed=1, errors=["invalid model response"])

    monkeypatch.setattr(GraphBuilder, "build_from_text", failed)
    payload = {"text": "Alice works at Acme."}
    assert client.post("/graph/build", json=payload, headers=auth_headers).status_code == 503
    with pytest.raises(RuntimeError):
        execute_job_payload("build_graph", "test", payload, lambda *a: None)
    monkeypatch.setattr(core_logic, "handle_document_processing_pipeline", lambda **kw: {"status": "ok"})
    monkeypatch.setattr("data_loader.load_documents", lambda *a, **kw: [{"source": "note.txt", "text": "test"}])
    joint = execute_job_payload(
        "build_corpus", "test", {"saved_paths": ["note.txt"], "also_build_graph": True}, lambda *a: None,
    )
    assert joint["status"] == "partial_success"
    assert joint["graph"][0]["status"] == "failed"

    async def partial(self, *args, **kwargs):
        return GraphBuildResult(chunks_processed=2, errors=["invalid model response"])

    monkeypatch.setattr(GraphBuilder, "build_from_text", partial)
    assert client.post("/graph/build", json=payload, headers=auth_headers).json()["status"] == "partial_success"
    assert execute_job_payload("build_graph", "test", payload, lambda *a: None)["status"] == "partial_success"


def test_server_model_diagnostics_and_profile(wire, monkeypatch):
    import numpy as np
    import vectorizer
    from check_models import inspect_models
    from model_config import model_profile

    calls, _ = wire
    monkeypatch.setenv("LLM_PROVIDER", "responses")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai_compatible")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://encoder.test/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "encoder-a")
    profile = model_profile()
    report = inspect_models()
    assert not calls and report["configured"] and not report["checks"]
    assert all(item not in json.dumps(report) for item in ("test-key", "gateway.test", "encoder.test"))
    monkeypatch.setenv("LLM_API_KEY", "rotated-test-key")
    monkeypatch.setenv("EMBEDDING_API_KEY", "test-key")
    assert model_profile() == profile
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    assert model_profile() != profile
    monkeypatch.setattr(azure_client, "chat_completion", lambda *a, **kw: '{"ok":true}')
    monkeypatch.setattr(azure_client, "chat_completion_stream", lambda *a, **kw: iter(["OK"]))
    monkeypatch.setattr(vectorizer, "vectorize_questions", lambda *a, **kw: np.ones((1, 32)))
    monkeypatch.setattr(vectorizer, "vectorize_documents", lambda *a, **kw: np.ones((1, 32)))
    report = inspect_models(True)
    assert all(v["ok"] for v in report["checks"].values())
    assert report["checks"]["vectors"]["dimension"] == 32

    def failed(*args, **kwargs):
        raise RuntimeError("private service reply")

    monkeypatch.setattr(azure_client, "chat_completion_stream", failed)
    report = inspect_models(True)
    assert "private service reply" not in json.dumps(report)
    assert not report["checks"]["stream"]["ok"]


@pytest.mark.parametrize("provider", ["responses", "chat", "azure_openai", "claude"])
def test_answer_budget_is_optional_except_messages(monkeypatch, provider):
    from answer_generator import _answer_limit

    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("LLM_MIN_OUTPUT_TOKENS", "1024")
    monkeypatch.delenv("ANSWER_MAX_TOKENS", raising=False)
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "5432")
    for stream in [True, False]:
        _, request = azure_client._operation(llm_config(), MESSAGES, _answer_limit(), 0.3, None, stream)
        if provider == "claude":
            assert request["max_tokens"] == 5432
        else:
            assert not ({"max_output_tokens", "max_tokens", "max_completion_tokens"} & request.keys())

    monkeypatch.setenv("ANSWER_MAX_TOKENS", "2345")
    _, request = azure_client._operation(llm_config(), MESSAGES, _answer_limit(), 0.3, None, True)
    assert request["max_output_tokens" if provider == "responses" else "max_tokens"] == 2345


@pytest.mark.parametrize("body", [
    {"status": "completed", "usage": {"output_tokens": 1024}},
    {"status": "completed", "max_output_tokens": 90, "usage": {"output_tokens": 90}},
    {"incomplete_details": {"reason": "max_output_tokens"}},
    {"output": [{"type": "message", "status": "incomplete"}]},
])
def test_responses_does_not_accept_truncated_completion(wire, monkeypatch, body):
    from model_config import ModelServiceError

    monkeypatch.setenv("LLM_PROVIDER", "responses")
    body["output_text"] = "part"
    wire[1].append(httpx.Response(200, json=body))
    wire[1].append(_sse([{"type": "response.output_text.delta", "delta": "part"},
                          {"type": "response.completed", "response": body}]))
    with pytest.raises(ModelServiceError):
        azure_client.chat_completion(MESSAGES)
    stream = azure_client.chat_completion_stream(MESSAGES)
    assert next(stream) == "part"
    with pytest.raises(ModelServiceError):
        list(stream)


def test_final_response_reconciles_text_and_requires_a_terminal_status(wire, monkeypatch):
    from model_config import ModelServiceError

    monkeypatch.setenv("LLM_PROVIDER", "responses")
    wire[1].append(_sse([
        {"type": "response.output_text.delta", "delta": "ab"},
        {"type": "response.completed", "response": {"status": "completed", "output_text": "abc"}},
    ]))
    assert "".join(azure_client.chat_completion_stream(MESSAGES)) == "abc"
    wire[1].append(httpx.Response(
        200, content='data: {"type":"response.output_text.delta","delta":"abc"}\n\ndata: [DONE]\n\n',
    ))
    with pytest.raises(ModelServiceError):
        list(azure_client.chat_completion_stream(MESSAGES))
