import asyncio
import math
from pathlib import Path

import pytest

import rag_eval as scoring
import test_hybrid_search as benchmark


def test_labeled_retrieval_and_citation_metrics():
    root = Path(__file__).parent / "fixtures"
    gold = scoring._rows(root / "gold.jsonl")
    predictions = scoring._rows(root / "predictions.jsonl")
    report = scoring.evaluate(gold, predictions, 2)
    assert report["recall@2"] == .75
    assert report["ndcg@2"] == pytest.approx((1 + 1 / (1 + math.log2(3))) / 2, abs=1e-6)
    assert report["citation_precision"] == pytest.approx(2 / 3)
    assert report["refusal_accuracy"] == 1 and report["p95_latency_ms"] == 130
    assert report["mean_cost_usd"] == .002 and report["mean_tokens"] == 200
    assert report["cost_samples"] == 2
    predictions[1] = {"id": "two", "error": "unavailable"}
    report = scoring.evaluate(gold, predictions[:2], 1)
    assert report["recall@1"] == 1 and report["failed"] == 2
    assert scoring.evaluate(gold, [])["recall@5"] is None


def test_no_judge_failure_as_quality_score(monkeypatch):
    import azure_client

    for text in ("malformed", "{}", '{"score":true}', '{"score":0}', '{"score":6}'):
        monkeypatch.setattr(azure_client, "chat_completion", lambda **_: text)
        assert asyncio.run(benchmark.evaluate_answer("q", "a", "m"))["score"] is None
    report = benchmark.summarize([None, None, 4], [1, 2], 1)
    assert report["judge_failure_rate"] == .5
    assert report["mean_score"] == 4
    assert benchmark.paired_change([None, 4, 1], [2, 5, None]) == {"pairs": 1, "change_percent": 25}
    assert benchmark.paired_change([None], [2])["change_percent"] is None
