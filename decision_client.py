"""Optional decision service for routing, evidence checks and entity disambiguation."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from typing import Any, Dict, Optional

import httpx
from service_http import ServiceTransport
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


def is_decision_configured() -> bool:
    return bool((os.getenv("DECISION_API_URL") or "").strip())


def get_decision_info() -> dict:
    return {
        "configured": is_decision_configured(),
        "model": os.getenv("DECISION_MODEL"),
    }


@lru_cache(maxsize=4)
def _get_decision_client(api_key: str) -> httpx.Client:
    timeout = float(os.getenv("DECISION_TIMEOUT", "7.5"))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return httpx.Client(headers=headers, timeout=timeout, trust_env=False, transport=ServiceTransport())


def _post_decide(state: Any, questions: Dict[str, dict]) -> Optional[dict]:
    url = (os.getenv("DECISION_API_URL") or "").strip()
    if not url:
        return None
    key = os.getenv("DECISION_API_KEY", "")
    try:
        client = _get_decision_client(key)
        payload = {"state": state, "questions": questions}
        if os.getenv("DECISION_MODEL"):
            payload["model"] = os.environ["DECISION_MODEL"]
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("Decision API call failed (%s), skipping decision step", type(e).__name__)
        return None


def route_query(
    question: str,
    bm25_available: bool = True,
    graph_available: bool = True,
    rerank_available: bool = True,
) -> Optional[dict]:
    """Ask the configured service to choose retrieval channels."""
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
    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
        return None

    ans = {key: data["answers"].get(key) for key in questions}
    if any(not isinstance(v, dict) or v.get("choice") not in ("yes", "no") or
           type(v.get("confidence", 0)) not in (float, int) or not 0 <= v.get("confidence", 0) <= 1
           for v in ans.values()):
        return None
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
        "decision_ms": data.get("ms") if type(data.get("ms")) in (int, float) else None,
    }


_KINSHIP = re.compile(
    r"父亲|母亲|爸|爹|娘亲|亲属|亲戚|姻亲|儿媳|媳妇|岳父|岳母|女婿|公公|婆婆|丈夫|妻子|夫妻|婚姻|"
    r"儿子|女儿|子女|兄弟|姐妹|兄妹|亲子|父子|母子|祖父|祖母|爷爷|奶奶|"
    r"\b(?:father|mother|parents?|daughter|son|siblings?|brother|sister|spouse|wife|husband|in-laws?|kinship)\b",
    re.I,
)
_RELATION = re.compile(
    r"什么关系|什么联系|有何关联|有何关系|之间的?关系|关系如何|关系是|关系[吗呢？?]|"
    r"谁和谁|从属|隶属|上下级|上级是谁|依赖关系|关联路径|共同(?:认识|参与|创办)|"
    r"\b(?:relationship[s]?|related to|connection between|connected to|reports? to|depends? on|links? between)\b",
    re.I,
)


def relationship_intent(question):
    """Fallback for explicit relationship requests, independent of a specific corpus."""
    if _KINSHIP.search(question):
        return "kinship"
    return "relationship" if _RELATION.search(question) else None


def select_channels(question, *, auto, bm25, graph, rerank, bm25_available, rerank_available, skip_remote=False):
    """Keep model recommendations separate from overrides and observed channel results."""
    decision = None
    intent = None
    source = "manual"
    if auto:
        intent = relationship_intent(question)
        source = "unconfigured"
        if is_decision_configured():
            # Reachability and evidence are checked by the graph lookup itself.
            if not skip_remote:
                decision = route_query(question, bm25_available, True, rerank_available)
            source = "model" if decision else "fallback"
    model = decision or {}
    if graph:
        graph_reason = "manual"
    elif model.get("use_graph"):
        graph_reason = "model"
    else:
        graph_reason = intent or "skipped"
    auto_bm25 = model.get("use_bm25", bool(intent)) or bool(intent)
    want_rerank = model.get("use_rerank", rerank_available) if rerank is None else rerank
    return {
        **model, "route_source": source, "graph_reason": graph_reason,
        "use_graph": graph_reason != "skipped",
        "use_bm25": bool(bm25 or (auto_bm25 and bm25_available)),
        "use_rerank": bool(want_rerank and rerank_available),
        "rerank_status": "unavailable" if want_rerank and not rerank_available else "skipped",
    }


def check_groundedness(question: str, context: str, answer: str, *,
                       documents=None, graph_summary=None) -> Optional[dict]:
    """Return explicit coverage, including uncited or unchecked statements."""
    from grounding import verify

    if not is_decision_configured() or not answer:
        return None
    return verify(question, context, answer, documents, graph_summary, _post_decide)


def decide_entity_duplicate(entity1: dict, entity2: dict) -> Optional[dict]:
    """Check whether two graph entities refer to the same object."""
    if not is_decision_configured():
        return None

    # Intentionally omit raw aliases so polluted aliases do not bias the decision
    state = (
        f"Entity A: name={entity1.get('name')}, type={entity1.get('type')}, "
        f"desc={entity1.get('description')}\n"
        f"Entity B: name={entity2.get('name')}, type={entity2.get('type')}, "
        f"desc={entity2.get('description')}"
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
    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict) or "same_entity" not in data["answers"]:
        return None

    d = data["answers"]["same_entity"]
    suggested = (
        entity1.get("name", "")
        if len(str(entity1.get("name", ""))) >= len(str(entity2.get("name", "")))
        else entity2.get("name", "")
    )
    if not isinstance(d, dict) or d.get("choice") not in ("yes", "no"):
        return None
    conf = d.get("confidence")
    if type(conf) not in (float, int) or not 0.0 <= conf <= 1.0:
        return None
    # Require a clear probability margin before confirming a duplicate.
    conf = round(conf, 4)
    return {
        "are_duplicates": d.get("choice") == "yes" and conf >= 0.55,
        "confidence": conf,
        "reasoning": f"决策模型判定 ({data.get('ms', 0)}ms)",
        "suggested_name": suggested,
    }
