"""Reproducible retrieval and citation evaluation against independent labels.

JSONL inputs are local files. Only --tenant sends prompts to the configured services.
"""

import argparse
import json
import math
import re
import time
from pathlib import Path
from statistics import mean


MODES = {"vector_only": (False, False), "vector_bm25": (True, False), "hybrid": (True, True)}


def query_mode(tenant_id, question, mode, top_k=5):
    from model_config import embedding_params
    from core_logic import query_documents

    use_bm25, use_graph = MODES[mode]
    return query_documents(
        tenant_id, question, embedding_params(), use_bm25=use_bm25,
        use_graph=use_graph, use_rerank=False, use_cache=False, top_k=top_k,
    )


def _number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def _mean(values):
    return round(mean(values), 6) if values else None


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _by_id(rows):
    keyed = {row["id"]: row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError("Duplicate sample id")
    return keyed


def evaluate(gold, observations, k=5):
    """Score every expected row. Failures count toward availability only."""
    if k < 1 or not gold:
        raise ValueError("Expected positive k and non-empty labels")
    labels, runs = _by_id(gold), _by_id(observations)
    if runs.keys() - labels.keys():
        raise ValueError("Run contains ids missing from gold labels")
    recall, ndcg, refusal, latency, cost, tokens = [], [], [], [], [], []
    correct = cited = failed = cited_rows = answerable = 0
    for key, label in labels.items():
        relevant = set(label["relevant"])
        row = runs.get(key, {})
        if row.get("error") or not (row.get("answer") or "").strip():
            failed += 1
            continue
        docs = row.get("source_documents", row.get("related_documents", [])) or []
        ids = [d.get("id") or d.get("doc_id") for d in docs]
        if relevant:
            answerable += 1
            hits, dcg = set(), 0
            for rank, name in enumerate(ids[:k], 1):
                if name in relevant and name not in hits:
                    hits.add(name)
                    dcg += 1 / math.log2(rank + 1)
            recall.append(len(hits) / len(relevant))
            ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
            ndcg.append(dcg / ideal)
        refs = re.findall(r"\[(\d{1,9}|G)\]", row["answer"])
        cited_rows += int(bool(refs and relevant))
        for ref in refs:
            cited += 1
            if ref == "G":
                correct += int(bool(label.get("graph_relevant") and row.get("graph_enhanced")))
            else:
                i = int(ref) - 1
                correct += int(0 <= i < len(ids) and ids[i] in relevant)
        # Prefer an explicit annotation. Literal refusal markers can be fixed in the gold set.
        refused = row.get("refused")
        if type(refused) is not bool and label.get("refusal_markers"):
            refused = any(x in row["answer"] for x in label["refusal_markers"])
        if type(refused) is bool:
            refusal.append(int(refused == (not relevant and not label.get("graph_relevant"))))
        for field, values in (("latency_ms", latency), ("cost_usd", cost), ("total_tokens", tokens)):
            if _number(row.get(field)):
                values.append(row[field])
    return {
        "expected": len(gold), "failed": failed, "failure_rate": round(failed / len(gold), 6),
        "answerable_scored": answerable, f"recall@{k}": _mean(recall), f"ndcg@{k}": _mean(ndcg),
        "citation_precision": round(correct / cited, 6) if cited else None,
        "citation_coverage": round(cited_rows / answerable, 6) if answerable else None,
        "refusal_accuracy": _mean(refusal), "refusal_scored": len(refusal),
        "p95_latency_ms": sorted(latency)[math.ceil(.95 * len(latency)) - 1] if latency else None,
        "latency_samples": len(latency), "mean_cost_usd": _mean(cost), "cost_samples": len(cost),
        "mean_tokens": _mean(tokens), "token_samples": len(tokens),
    }


def run(tenant, labels, mode, k):
    for label in labels:
        start = time.perf_counter()
        try:
            result = query_mode(tenant, label["question"], mode, k)
        except Exception:
            result = {"error": "query_failed"}
        yield {**result, "id": label["id"], "latency_ms": round(1000 * (time.perf_counter() - start), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, nargs="+", help="One JSONL result file per retrieval method")
    source.add_argument("--tenant", help="Run all three modes against this tenant. Calls configured services.")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.k <= 20:
        parser.error("k must be in 1..20")
    labels = _rows(args.gold)
    if args.runs:
        report = {str(path): evaluate(labels, _rows(path), args.k) for path in args.runs}
    else:
        report = {mode: evaluate(labels, list(run(args.tenant, labels, mode, args.k)), args.k) for mode in MODES}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
