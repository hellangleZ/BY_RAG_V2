"""Stateful mock upstream services for BY_RAG out-of-process black-box tests.

Pure stdlib (`http.server.ThreadingHTTPServer`). Implements OpenAI embeddings /
Responses / Chat Completions (JSON + SSE), rerank, decision, and delegates Qdrant
and Neo4j state handling to `mock_qdrant` and `mock_cypher`.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List
from urllib.parse import urlparse

from mock_cypher import _exec_cypher
from mock_qdrant import handle_qdrant

LATIN_RE = re.compile(r"[A-Za-z0-9_]+")
CJK_RUN_RE = re.compile(r"[一-鿿㐀-䶿]+")

QUESTION_DEFAULT = "第一个测试问题是什么？\n第二个测试问题是什么？\n第三个测试问题是什么？"
ANSWER_DEFAULT = "mock answer"


def tokenize(text: str) -> List[str]:
    tokens = [m.group(0).lower() for m in LATIN_RE.finditer(text or "")]
    for run in CJK_RUN_RE.findall(text or ""):
        tokens.extend(list(run))
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def embed_text(text: str, dim: int = 8) -> List[float]:
    vec = [0.0] * dim
    toks = tokenize(text)
    if not toks:
        vec[0] = 1.0
        return vec
    for t in toks:
        h = 1469598103934665603
        for b in t.encode("utf-8"):
            h ^= b
            h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        slot = h % dim
        sign = 1.0 if (h >> 32) & 1 == 0 else -1.0
        vec[slot] += sign
    vec[0] += 0.01 * len(toks)
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [round(x / norm, 6) for x in vec]


def _overlap(q: str, doc: str) -> float:
    qt = set(tokenize(q))
    dt = set(tokenize(doc))
    if not qt:
        return 0.0
    return len(qt & dt) / len(qt)


def default_extract() -> Dict[str, Any]:
    return {
        "entities": [
            {"name": "白嘉轩", "type": "人物", "description": "白鹿村族长", "aliases": ["嘉轩"], "attributes": {"role": "族长"}},
            {"name": "白孝文", "type": "角色", "description": "白嘉轩长子", "aliases": []},
            {"name": "白鹿村", "type": "地点", "description": "故事发生地", "aliases": []},
        ],
        "relations": [
            {"source": "白嘉轩", "target": "白孝文", "relation": "父子", "confidence": 0.95, "description": "父亲与儿子"},
            {"source": "白嘉轩", "target": "白鹿村", "relation": "位于", "confidence": 0.9, "description": "居住在白鹿村"},
        ],
    }


def make_suggest_ontology() -> Dict[str, Any]:
    return {
        "name": "medical_kb",
        "version": "1.0",
        "description": "医疗领域知识本体",
        "strict_mode": False,
        "entity_types": [
            {"name": "Drug", "label": "药物", "description": "治疗疾病的药物", "aliases": ["药品"], "properties": ["dose"], "color": "#38bdf8"},
            {"name": "Disease", "label": "疾病", "description": "疾病或症状", "aliases": ["病症"], "properties": [], "color": "#f472b6"},
        ],
        "relation_types": [
            {
                "name": "TREATS", "label": "治疗", "description": "药物用于治疗疾病", "aliases": ["主治"],
                "source_types": ["Drug"], "target_types": ["Disease"], "symmetric": False, "inverse": None,
            }
        ],
    }


class UpstreamState:
    """Shared mutable state of the mock upstream server."""

    def __init__(self, dim: int = 8) -> None:
        self.lock = threading.RLock()
        self.dim = dim
        self.emb_call_count = 0
        self.emb_total_items = 0
        self.emb_inputs: List[str] = []
        self.llm_requests: List[Dict[str, Any]] = []
        self.llm_prompts: List[str] = []
        self.llm_fifo: deque = deque()
        self.llm_answer = ANSWER_DEFAULT
        self.llm_questions = QUESTION_DEFAULT
        self.llm_extract = json.dumps(default_extract(), ensure_ascii=False)
        self.llm_dedup = json.dumps({
            "are_duplicates": True,
            "confidence": 0.96,
            "reasoning": "mock alignment",
            "suggested_name": "田小娥",
        }, ensure_ascii=False)
        self.llm_suggest = json.dumps(make_suggest_ontology(), ensure_ascii=False)
        self.unique_questions = True

        self.rerank_calls: List[Dict[str, Any]] = []
        self.decide_calls: List[Dict[str, Any]] = []
        self.decide_scenario = {
            "need_graph": "no",
            "need_bm25": "yes",
            "need_rerank": "no",
            "groundedness": "grounded",
            "same_entity": "yes",
        }

        self.qdrant_collections: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.qdrant_requests: List[Tuple[str, str, Any]] = []

        self.neo_nodes: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.neo_edges: List[Dict[str, Any]] = []
        self.cypher_log: List[Tuple[str, Dict[str, Any]]] = []
        self.neo4j_fail_message: Optional[str] = None

    # --- Prompt routing for LLM replies ---------------------------------------

    def _llm_text(self, prompt: str) -> str:
        if self.llm_fifo:
            return self.llm_fifo.popleft()
        if "实体对齐" in prompt:
            return self.llm_dedup
        if "本体设计专家" in prompt or "为该领域设计一套清晰、紧凑、实用的 Ontology" in prompt:
            return self.llm_suggest
        if "生成3个" in prompt or "最核心的问题" in prompt or ("每行输出一个问题" in prompt and "问题" in prompt):
            if self.unique_questions:
                tail = prompt[-24:].encode("utf-8").hex()[:6]
                return f"关于片段{tail}讲了什么？\n片段{tail}的核心要点是什么？\n如何理解{tail}的含义？"
            return self.llm_questions
        if "严格知识图谱本体" in prompt or "本体" in prompt or "抽取实体和关系" in prompt or "抽取专家" in prompt:
            return self.llm_extract
        return self.llm_answer


def _extract_prompt(body: Dict[str, Any]) -> str:
    parts: List[str] = []
    if isinstance(body.get("instructions"), str):
        parts.append(body["instructions"])
    inp = body.get("input")
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
    elif isinstance(inp, str):
        parts.append(inp)
    if isinstance(body.get("messages"), list):
        for m in body["messages"]:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                parts.append(m["content"])
    return "\n".join(parts) if parts else json.dumps(body, ensure_ascii=False)




class _UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    @property
    def state(self) -> UpstreamState:
        return self.server.upstream_state  # type: ignore[attr-defined]

    def _read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _send_json(self, status: int, obj: Any) -> None:
        payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_sse(self, events: List[Tuple[str, Any]]) -> None:
        lines = []
        for ev, data in events:
            lines.append(f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")
        lines.append("data: [DONE]\n\n")
        payload = "".join(lines).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch("PATCH")

    def _dispatch(self, method: str) -> None:
        path = urlparse(self.path).path
        body = self._read_body()
        st = self.state

        if path.startswith("/qdrant/"):
            with st.lock:
                st.qdrant_requests.append((method, self.path, body))
                status, obj = handle_qdrant(st, method, path, body)
            self._send_json(status, obj)
            return

        if path.endswith("/tx/commit"):
            with st.lock:
                if st.neo4j_fail_message:
                    msg = st.neo4j_fail_message
                    self._send_json(500, {"results": [], "errors": [{"code": "Neo.Error", "message": msg}], "message": msg})
                    return
                stmts = body.get("statements") or []
                results = []
                for s in stmts:
                    cy = str(s.get("statement") or "")
                    params = s.get("parameters") or {}
                    st.cypher_log.append((cy, params))
                    results.append(_exec_cypher(st, cy, params))
            self._send_json(200, {"results": results, "errors": []})
            return

        if path.endswith("/embeddings"):
            with st.lock:
                inputs = body.get("input") or []
                if isinstance(inputs, str):
                    inputs = [inputs]
                st.emb_call_count += 1
                st.emb_total_items += len(inputs)
                st.emb_inputs.extend(str(x) for x in inputs)
                data = [{"object": "embedding", "index": i, "embedding": embed_text(str(t), st.dim)} for i, t in enumerate(inputs)]
            self._send_json(200, {"object": "list", "data": data, "model": body.get("model", "mock-emb"), "usage": {"prompt_tokens": 8, "total_tokens": 8}})
            return

        if path.endswith("/rerank"):
            with st.lock:
                st.rerank_calls.append(body)
            q = str(body.get("query") or "")
            docs = [str(d) for d in (body.get("documents") or [])]
            top_n = int(body.get("top_n") or len(docs) or 5)
            scored = sorted(((i, _overlap(q, d)) for i, d in enumerate(docs)), key=lambda x: -x[1])
            self._send_json(200, {"results": [{"index": i, "relevance_score": s} for i, s in scored[:max(1, top_n)]]})
            return

        if path.endswith("/decide"):
            with st.lock:
                st.decide_calls.append(body)
                sc = dict(st.decide_scenario)
            questions = body.get("questions") or {}
            answers = {}
            for key in questions:
                choice = sc.get(key, "yes")
                answers[key] = {"choice": choice, "confidence": 0.94}
            self._send_json(200, {"answers": answers, "ms": 42.5})
            return

        if path.endswith("/responses") or path.endswith("/chat/completions"):
            prompt = _extract_prompt(body)
            with st.lock:
                st.llm_requests.append(body)
                st.llm_prompts.append(prompt)
                text = st._llm_text(prompt)
            is_chat = path.endswith("/chat/completions")
            stream = bool(body.get("stream", False))
            if stream:
                pieces = [text[i:i + 4] for i in range(0, len(text), 4)] or [text]
                if is_chat:
                    self._send_sse([
                        ("chat.completion.chunk", {"choices": [{"index": 0, "delta": {"content": p}}]})
                        for p in pieces
                    ])
                else:
                    self._send_sse([
                        ("response.output_text.delta", {"type": "response.output_text.delta", "delta": p})
                        for p in pieces
                    ])
                return
            if is_chat:
                self._send_json(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"total_tokens": 20}})
            else:
                self._send_json(200, {"output_text": text, "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}], "usage": {"total_tokens": 20}})
            return

        self._send_json(404, {"error": f"no mock handler for {method} {path}"})



class MockUpstreamServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, host: str = "127.0.0.1", port: int = 0, dim: int = 8) -> None:
        self.upstream_state = UpstreamState(dim=dim)
        super().__init__((host, port), _UpstreamHandler)

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start_background(self) -> threading.Thread:
        t = threading.Thread(target=self.serve_forever, name="byrag-mock-upstreams", daemon=True)
        t.start()
        return t

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


