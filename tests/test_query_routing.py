"""Channel selection, concurrent routing and cross-batch ranking regressions."""
import threading
from types import SimpleNamespace

import httpx
import pytest

import core_logic as core
import decision_client as decision
import reranker
import retriever
import vectorizer


@pytest.fixture
def evidence(monkeypatch):
    calls = []
    monkeypatch.setattr(core, "load_snapshot", lambda _: {
        "documents": [{"id": "doc", "text": "passage"}], "doc_by_id": {},
        "bm25_model": object(), "batches": ["published"],
    })
    monkeypatch.setattr(core, "check_embedding", lambda *a: None)
    monkeypatch.setattr(core, "get_qdrant_store", lambda: None)
    monkeypatch.setattr(vectorizer, "vectorize_questions", lambda *a, **kw: [[1]])
    monkeypatch.setattr(retriever, "retrieve_documents", lambda **kw: {
        "related_documents": [{"doc_id": "doc", "text": "passage", "source": "file",
                               "retrieval_rank": 1, "channel_ranks": {"document_vector": 1}}],
    })

    def graph(q, tenant):
        calls.append((q, tenant))
        return {"summary": "supported fact", "entities": [{"name": "River"}],
                "relations": [{"source": "River", "target": "Valley", "relation": "LOCATED_IN"}]}

    monkeypatch.setattr(core, "_get_graph_context", graph)
    return calls


def test_retrieve_api_is_authenticated_and_never_generates(client, auth_headers, evidence, monkeypatch):
    import answer_generator
    import azure_client

    def forbidden(*args, **kwargs):
        pytest.fail("Retrieval must not call the generation or check pipeline")

    monkeypatch.setattr(answer_generator, "generate_final_answer", forbidden)
    monkeypatch.setattr(azure_client, "chat_completion", forbidden)
    monkeypatch.setattr(decision, "check_groundedness", forbidden)
    question = "林先生和小雨的父亲是什么关系？"
    query = {"question": question}
    assert client.post("/api/retrieve", json=query).status_code == 401
    for extra in ({"tenant_id": "other"}, {"model": "x"}, {"check_groundedness": True},
                  {"top_k": 100}, {"question": " "}):
        assert client.post("/api/retrieve", json={**query, **extra}, headers=auth_headers).status_code == 422
    result = client.post("/api/retrieve", json=query, headers=auth_headers)
    assert result.status_code == 200
    data = result.json()
    assert "answer" not in data and "groundedness" not in data
    assert data["source_documents"][0]["text"] == "passage"
    assert data["source_documents"][0]["final_rank"] == 1
    assert data["graph_context"]["relations"][0]["target"] == "Valley"
    assert data["routing_decision"]["graph_status"] == "hit"
    assert data["routing_decision"]["route_source"] == "unconfigured"
    tenant = client.get("/api/me", headers=auth_headers).json()["tenant_id"]
    assert evidence == [(question, tenant)]
    assert data["timings_ms"]["graph"] >= 0
    assert data["latency_ms"] >= 0


def test_dynamic_routing_plus_explicit_choices(evidence, monkeypatch):
    monkeypatch.setenv("DECISION_API_URL", "http://decision.test")
    routes = iter([True, False, False])

    def route(*args):
        return {"use_graph": next(routes), "use_bm25": False, "use_rerank": False}

    monkeypatch.setattr(decision, "route_query", route)

    def ask(text, **kwargs):
        return core.retrieve_evidence("tenant", text, {}, **kwargs)["routing_decision"]

    assert ask("Where is the river?", auto_route=True)["graph_reason"] == "model"
    assert ask("Summarize the book", auto_route=True)["graph_status"] == "skipped"
    assert ask("A 和 B 是什么关系？", auto_route=True)["graph_reason"] == "relationship"
    assert ask("A 和 B 是什么关系？", auto_route=False)["graph_status"] == "skipped"
    assert ask("What is X?", use_graph=True)["graph_reason"] == "manual"
    assert len(evidence) == 3


@pytest.mark.parametrize(("context", "status"), [({}, "unavailable"), ({"summary": None}, "no_match")])
def test_route_request_is_not_counted_as_a_graph_hit(evidence, monkeypatch, context, status):
    monkeypatch.setattr(core, "_get_graph_context", lambda *a: context)
    data = core.retrieve_evidence("t", "Who is her father?", {}, auto_route=True)
    assert data["routing_decision"]["use_graph"] and not data["graph_enhanced"]
    assert data["routing_decision"]["graph_status"] == status


def test_parallel_decision_failure_keeps_relationship_retrieval(evidence, monkeypatch):
    monkeypatch.setenv("DECISION_API_URL", "http://decision.test")
    router_ready = threading.Event()
    embedding_ready = threading.Event()

    def fail(*args):
        router_ready.set()
        assert embedding_ready.wait(2)
        return None

    def embed(*args, **kwargs):
        embedding_ready.set()
        assert router_ready.wait(2)
        return [[1]]

    monkeypatch.setattr(decision, "route_query", fail)
    monkeypatch.setattr(vectorizer, "vectorize_questions", embed)
    data = core.retrieve_evidence("t", "小红和小林他爸是什么关系", {}, auto_route=True)
    route = data["routing_decision"]
    assert route["route_source"] == "fallback" and route["graph_reason"] == "kinship"
    assert route["use_bm25"] and data["graph_enhanced"]


def test_router_deadline_does_not_wait_for_late_model(evidence, monkeypatch):
    monkeypatch.setenv("DECISION_API_URL", "http://decision.test")
    released = threading.Event()

    def late(*args):
        released.wait(5)
        return {"use_graph": False}

    monkeypatch.setattr(decision, "route_query", late)
    try:
        data = core.retrieve_evidence("t", "谁是 Isa 的母亲？", {}, auto_route=True)
        assert data["routing_decision"]["route_source"] == "fallback" and data["graph_enhanced"]
        assert not released.is_set()
    finally:
        released.set()


def test_rerank_global_top_k_and_whole_query_fallback(monkeypatch):
    monkeypatch.setenv("RERANK_BATCH_SIZE", "3")
    docs = [{"text": str(i), "rrf_score": i} for i in range(8)]
    fail = False
    sizes = []

    def post(path, json):
        sizes.append(len(json["documents"]))
        if fail and "3" in json["documents"]:
            raise httpx.ReadTimeout("unavailable")
        items = list(reversed([{"index": i, "relevance_score": int(text) / 10}
                               for i, text in enumerate(json["documents"])]))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": items[:json["top_n"]]})

    monkeypatch.setattr(reranker, "_get_rerank_client", lambda *a: SimpleNamespace(post=post))

    def rerank():
        return reranker.rerank_documents("q", docs, top_n=4, base_url="http://rank.test")

    assert [doc["text"] for doc in rerank()] == ["7", "6", "5", "4"]
    assert sizes == [3, 3, 2]
    fail = True
    assert rerank() == docs[:4]
    assert all("rerank_score" not in doc for doc in docs)


def test_interrupted_stream_emits_error_without_verification_or_done(monkeypatch, evidence):
    import answer_generator
    from model_config import OutputLimitReached

    def truncated(*args, **kwargs):
        yield "partial"
        raise OutputLimitReached("limit")

    monkeypatch.setattr(answer_generator, "generate_final_answer_stream", truncated)
    monkeypatch.setattr(decision, "check_groundedness", lambda *a, **kw: pytest.fail("partial answer checked"))
    events = list(core.stream_query_documents("t", "q", {}, check_groundedness_flag=True))
    assert [e["event"] for e in events] == ["meta", "delta", "error"]
    assert events[-1]["data"]["code"] == "output_limit"


def test_gateway_pool_reuses_connection_and_keeps_client_headers_separate():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from service_http import ServiceTransport, close_service_pool

    received = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            received.append((self.client_address, self.headers.get("X-Channel"), self.headers.get("Cookie")))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("Set-Cookie", "channel=vector")
            self.end_headers()

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            for label in ["vector", "rerank"]:
                with httpx.Client(transport=ServiceTransport(), headers={"X-Channel": label}) as client:
                    client.get(url + "/" + label).raise_for_status()
            assert received[0][0] == received[1][0]
            assert [row[1:] for row in received] == [("vector", None), ("rerank", None)]
        finally:
            close_service_pool()
            server.shutdown()
            thread.join(timeout=2)
