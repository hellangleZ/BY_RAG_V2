"""NVIDIA Nemotron-3.5-Decision-8B client for millisecond 0-output-token routing & verification.

Provides three high-leverage, ultra-low-latency (~75ms) decision capabilities:
1. ``route_query(question, bm25_available, graph_available, rerank_available)``:
   Single forward-pass adaptive routing deciding whether a query benefits from
   BM25 lexical search, Knowledge Graph multi-hop context, and Cross-Encoder reranking.
2. ``check_groundedness(question, context, answer)``:
   Zero-output-token factual faithfulness guard verifying whether the generated
   answer is grounded in retrieved evidence (detects hallucinations in ~75ms).
3. ``decide_entity_duplicate(entity1, entity2)``:
   Ultra-fast entity deduplication verdict before falling back to generative LLMs.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any, Dict, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def is_decision_configured() -> bool:
    return bool((os.getenv("DECISION_API_URL") or "").strip())


def get_decision_info() -> dict:
    return {
        "configured": is_decision_configured(),
        "url": os.getenv("DECISION_API_URL"),
        "model": "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
    }


@lru_cache(maxsize=4)
def _get_decision_client(api_key: str) -> httpx.Client:
    timeout = float(os.getenv("DECISION_TIMEOUT", "4.5"))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(headers=headers, timeout=timeout, trust_env=False)


def _post_decide(state: Any, questions: Dict[str, dict]) -> Optional[dict]:
    url = (os.getenv("DECISION_API_URL") or "").strip()
    if not url:
        return None
    key = os.getenv("DECISION_API_KEY", "")
    try:
        client = _get_decision_client(key)
        resp = client.post(url, json={"state": state, "questions": questions})
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("Nemotron Decision API call failed (%s); skipping decision step", e)
        return None


def route_query(
    question: str,
    bm25_available: bool = True,
    graph_available: bool = True,
    rerank_available: bool = True,
) -> Optional[dict]:
    """Use Nemotron Decision (~75ms) to adaptively pick optimal retrieval channels."""
    if not is_decision_configured() or not question:
        return None

    questions: Dict[str, dict] = {
        "need_graph": {
            "type": "choice",
            "instructions": "Does answering this user query benefit from Knowledge Graph entity relationships or multi-hop reasoning?",
            "criteria": {
                "yes": "Yes — asks about relationships, family/team hierarchy, conflicts, dependencies, connections, or multi-hop entity links.",
                "no": "No — straightforward definition, summary, or single-passage factual lookup.",
            },
        },
        "need_bm25": {
            "type": "choice",
            "instructions": "Does this query contain exact names, codes, identifiers, or specific keywords where BM25 lexical matching helps?",
            "criteria": {
                "yes": "Yes — contains proper nouns, person/system names, error codes, numbers, or exact domain terms.",
                "no": "No — purely conceptual, open-ended, or paraphrased semantic question.",
            },
        },
        "need_rerank": {
            "type": "choice",
            "instructions": "Should candidate passages be refined with a Cross-Encoder reranker for higher precision?",
            "criteria": {
                "yes": "Yes — nuanced, multi-part, comparative, or precision-sensitive question.",
                "no": "No — trivial greeting or very broad overview where coarse vector search suffices.",
            },
        },
    }

    data = _post_decide(state=f"User query: {question[:1500]}", questions=questions)
    if not data or not isinstance(data.get("answers"), dict):
        return None

    ans = data["answers"]
    want_graph = ans.get("need_graph", {}).get("choice") == "yes"
    want_bm25 = ans.get("need_bm25", {}).get("choice") == "yes"
    want_rerank = ans.get("need_rerank", {}).get("choice") == "yes"

    return {
        "use_graph": bool(want_graph and graph_available),
        "use_bm25": bool(want_bm25 and bm25_available),
        "use_rerank": bool(want_rerank and rerank_available),
        "raw": {
            k: {
                "choice": v.get("choice"),
                "confidence": round(float(v.get("confidence", 0.0)), 4),
            }
            for k, v in ans.items()
        },
        "decision_ms": data.get("ms"),
    }


def check_groundedness(question: str, context: str, answer: str) -> Optional[dict]:
    """Verify in ~75ms whether ``answer`` is factually supported by ``context``."""
    if not is_decision_configured() or not answer or not context:
        return None

    # Keep payload comfortably under Nemotron's 8192-token / 64KB request limit
    state = (
        f"Question: {question[:500]}\n\n"
        f"Retrieved Evidence:\n{context[:5500]}\n\n"
        f"Generated Answer:\n{answer[:1600]}"
    )
    questions = {
        "groundedness": {
            "type": "choice",
            "instructions": "Is the Generated Answer factually supported by the Retrieved Evidence without hallucinated claims?",
            "criteria": {
                "grounded": "All key claims in the answer are supported by the retrieved evidence (or the answer honestly states evidence is insufficient).",
                "partial": "Mostly supported, with minor extrapolation beyond the retrieved evidence.",
                "ungrounded": "Contains fabricated facts or contradicts the retrieved evidence.",
            },
        }
    }
    data = _post_decide(state=state, questions=questions)
    if not data or "groundedness" not in (data.get("answers") or {}):
        return None

    g = data["answers"]["groundedness"]
    return {
        "verdict": g.get("choice", "unknown"),
        "confidence": round(float(g.get("confidence", 0.0)), 4),
        "probabilities": g.get("probabilities"),
        "decision_ms": data.get("ms"),
    }


def decide_entity_duplicate(entity1: dict, entity2: dict) -> Optional[dict]:
    """Millisecond binary duplicate decision for two graph entities via Nemotron."""
    if not is_decision_configured():
        return None

    state = (
        f"Entity A: name={entity1.get('name')}, type={entity1.get('type')}, "
        f"aliases={entity1.get('aliases')}, desc={entity1.get('description')}\n"
        f"Entity B: name={entity2.get('name')}, type={entity2.get('type')}, "
        f"aliases={entity2.get('aliases')}, desc={entity2.get('description')}"
    )
    questions = {
        "same_entity": {
            "type": "choice",
            "instructions": "Do Entity A and Entity B refer to the exact same real-world person, organization, place, or concept?",
            "criteria": {
                "yes": "Yes, same real-world entity (e.g., alias, nickname, abbreviation, or spelling variant).",
                "no": "No, distinct entities (e.g., different people, parent vs child, or merely related terms).",
            },
        }
    }
    data = _post_decide(state=state, questions=questions)
    if not data or "same_entity" not in (data.get("answers") or {}):
        return None

    d = data["answers"]["same_entity"]
    suggested = (
        entity1.get("name", "")
        if len(str(entity1.get("name", ""))) >= len(str(entity2.get("name", "")))
        else entity2.get("name", "")
    )
    return {
        "are_duplicates": d.get("choice") == "yes",
        "confidence": round(float(d.get("confidence", 0.0)), 4),
        "reasoning": f"NVIDIA Nemotron-3.5-Decision-8B 快速判定 ({data.get('ms', 0)}ms)",
        "suggested_name": suggested,
    }
