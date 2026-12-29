"""Cited, uncited and incomplete checks for both answer paths."""

import pytest

import decision_client as client


@pytest.fixture
def judge(monkeypatch):
    monkeypatch.setenv("DECISION_API_URL", "http://decision.test/decide")
    monkeypatch.setenv("GROUNDING_MAX_CALLS", "12")
    calls = []

    def decide(state, questions):
        calls.append(state)
        choice = "grounded"
        if "wrong" in state:
            choice = "ungrounded"
        elif "needle" not in state.split("Generated Answer:")[0]:
            choice = "insufficient"
        return {"answers": {"groundedness": {"choice": choice, "confidence": 0.91}}, "ms": 2}

    monkeypatch.setattr(client, "_post_decide", decide)
    return calls


def test_tail_of_evidence_and_answer_checked(judge):
    checked = client.check_groundedness("q", "x" * 5800 + "needle", "a" * 2000 + "。wrong.")
    assert checked["verdict"] == "ungrounded" and checked["fully_checked"]
    assert "needle" in judge[1] and "wrong" in judge[-1]
    assert checked["checks"][0]["evidence"][0]["start"] == 5000
    assert checked["checked_claims"] == checked["total_claims"] == 3


def test_refs_graph_and_out_of_range(judge):
    docs = [{"text": "wrong"}, {"text": "needle", "doc_id": "b", "source": "b.txt"}]
    result = client.check_groundedness(
        "q", "", "正文。[2]实体 [G]。资料 [9]。", documents=docs, graph_summary="needle graph"
    )
    assert len(judge) == 2
    assert "wrong" not in judge[0] and "graph" in judge[1]
    assert result["verdict"] == "partial" and not result["fully_checked"]
    assert result["checks"][0]["evidence"] == [{"ref": "2", "id": "b", "source": "b.txt", "start": 0, "end": 6}]
    assert result["checks"][-1]["reason"] == "missing_evidence"
    assert client.check_groundedness("q", "", "内容")["verdict"] == "insufficient"


def test_budget_and_failure_fail_closed(judge, monkeypatch):
    monkeypatch.setenv("GROUNDING_MAX_CALLS", "1")
    result = client.check_groundedness("q", "needle", "一。二。三。")
    assert len(judge) == result["checked_claims"] == 1
    assert not result["fully_checked"] and result["verdict"] == "partial"
    assert result["checks"][-1]["reason"] == "budget"
    for reply in (None, 42, {"answers": {"groundedness": {"choice": [], "confidence": 1}}}):
        monkeypatch.setattr(client, "_post_decide", lambda **kwargs: reply)
        failed = client.check_groundedness("q", "needle", "一。")
        assert failed["verdict"] == "insufficient" and failed["checked_claims"] == 0
        assert failed["checks"][0]["reason"] == "service_error"


def test_both_pipelines_show_the_same_grounding(judge, monkeypatch):
    import core_logic as core
    import answer_generator as generator

    monkeypatch.setattr(core, "_prepare_retrieval_and_graph", lambda **_: {
        "related_documents": [{"text": "wrong"}, {"text": "needle", "doc_id": "b"}],
        "related_questions": [], "graph_context": {}, "graph_summary": "needle graph",
        "effective_graph": True, "routing_decision": None,
    })
    output = "内容 [2]。图谱 [G]。"
    monkeypatch.setattr(generator, "chat_completion", lambda *a, **kw: output)
    monkeypatch.setattr(generator, "chat_completion_stream", lambda *a, **kw: iter([output]))
    sync = core.query_documents("t", "q", {}, use_cache=False, check_groundedness_flag=True)
    stream = list(core.stream_query_documents("t", "q", {}, check_groundedness_flag=True))
    assert sync["groundedness"]["verdict"] == "grounded"
    assert sync["groundedness"] == stream[-1]["data"]["groundedness"]
    assert len(judge) == 4


def test_citation_spacing_keeps_verification_scoped_to_graph(judge):
    result = client.check_groundedness("question", "wrong", "Fact. [ G ]", graph_summary="needle")
    assert result["verdict"] == "grounded"
    assert len(judge) == 1 and "wrong" not in judge[0]
    assert result["checks"][0]["citations"] == ["G"]
