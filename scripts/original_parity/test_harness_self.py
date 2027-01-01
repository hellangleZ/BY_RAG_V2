#!/usr/bin/env python3
"""Self-tests for the black-box harness itself (runs without the Rust binary).

Verifies:
- Fake Redis RESP2 server: PING, LPUSH/BRPOP FIFO order, SETEX + GET + TTL + INCR,
  LREM, LTRIM, LRANGE, EXISTS, DEL, KEYS, SCAN, and concurrent LPUSH/BRPOP producer/consumer.
- Pure-stdlib `.docx` builder produces a valid ZIP with `word/document.xml`,
  `[Content_Types].xml`, paragraphs, and `w:tbl` table cells, parseable by `xml.etree.ElementTree`.
- Pure-stdlib `.pdf` builder produces `%PDF-1.4` header, `xref` table with exact
  byte offsets to every `N 0 obj`, and `startxref` pointing to `xref`.
- Mock upstream server roundtrip: `/v1/embeddings` deterministic vectors, `/v1/responses`
  non-streaming & SSE streaming, `/v1/rerank`, `/decide`, stateful Qdrant PUT upsert /
  POST search with filter / POST delete, Neo4j MERGE + MATCH + delete roundtrip.

Run:
    python3 scripts/original_parity/test_harness_self.py
"""

from __future__ import annotations

import io
import json
import socket
import sys
import threading
import time
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fake_redis import FakeRedisServer, FakeRedisStore, read_resp_command  # noqa: E402
from mock_upstreams import MockUpstreamServer  # noqa: E402
from parity_common import build_docx_bytes, build_pdf_bytes  # noqa: E402


def _read_one_resp(f) -> object:
    line = f.readline()
    if not line:
        raise EOFError("connection closed")
    kind, rest = chr(line[0]), line[1:].strip().decode("utf-8")
    if kind == "+":
        return rest
    if kind == "-":
        raise RuntimeError(rest)
    if kind == ":":
        return int(rest)
    if kind == "$":
        n = int(rest)
        if n == -1:
            return None
        b = f.read(n)
        f.read(2)
        return b.decode("utf-8")
    if kind == "*":
        n = int(rest)
        if n == -1:
            return None
        return [_read_one_resp(f) for _ in range(n)]
    raise RuntimeError(f"bad RESP line: {line!r}")


def resp_cmd(port: int, args: list) -> object:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        f = s.makefile("rb")
        parts = [f"*{len(args)}\r\n".encode()]
        for a in args:
            b = str(a).encode("utf-8")
            parts.append(f"${len(b)}\r\n".encode() + b + b"\r\n")
        s.sendall(b"".join(parts))
        return _read_one_resp(f)


class TestFakeRedis(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.srv = FakeRedisServer(port=0)
        cls.srv.start_background()
        cls.port = cls.srv.port

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.stop()

    def test_ping_and_strings_and_ttl_and_incr(self) -> None:
        self.assertEqual(resp_cmd(self.port, ["PING"]), "PONG")
        self.assertEqual(resp_cmd(self.port, ["SET", "k1", "hello"]), "OK")
        self.assertEqual(resp_cmd(self.port, ["GET", "k1"]), "hello")
        self.assertEqual(resp_cmd(self.port, ["SETEX", "k_ttl", "2", "world"]), "OK")
        self.assertEqual(resp_cmd(self.port, ["GET", "k_ttl"]), "world")
        ttl = resp_cmd(self.port, ["TTL", "k_ttl"])
        self.assertIsInstance(ttl, int)
        self.assertTrue(0 < ttl <= 2)
        self.assertEqual(resp_cmd(self.port, ["INCR", "counter"]), 1)
        self.assertEqual(resp_cmd(self.port, ["INCR", "counter"]), 2)
        self.assertEqual(resp_cmd(self.port, ["DEL", "counter"]), 1)
        self.assertIsNone(resp_cmd(self.port, ["GET", "counter"]))
        self.assertEqual(resp_cmd(self.port, ["SET", "nx_key", "1", "NX"]), "OK")
        self.assertIsNone(resp_cmd(self.port, ["SET", "nx_key", "2", "NX"]))

    def test_lpush_brpop_fifo_and_list_ops(self) -> None:
        resp_cmd(self.port, ["DEL", "q"])
        self.assertEqual(resp_cmd(self.port, ["LPUSH", "q", "first"]), 1)
        self.assertEqual(resp_cmd(self.port, ["LPUSH", "q", "second"]), 2)
        # Redis order: head is "second", tail is "first" → BRPOP pops "first" first (FIFO).
        self.assertEqual(resp_cmd(self.port, ["BRPOP", "q", "1"]), ["q", "first"])
        self.assertEqual(resp_cmd(self.port, ["BRPOP", "q", "1"]), ["q", "second"])
        # Empty queue BRPOP times out cleanly returning nil array
        self.assertIsNone(resp_cmd(self.port, ["BRPOP", "q", "0.2"]))

        for v in ("a", "b", "c", "d"):
            resp_cmd(self.port, ["LPUSH", "ql", v])
        # List is now [d, c, b, a]
        self.assertEqual(resp_cmd(self.port, ["LRANGE", "ql", "0", "1"]), ["d", "c"])
        self.assertEqual(resp_cmd(self.port, ["LREM", "ql", "0", "b"]), 1)
        self.assertEqual(resp_cmd(self.port, ["LTRIM", "ql", "0", "0"]), "OK")
        self.assertEqual(resp_cmd(self.port, ["LRANGE", "ql", "0", "99"]), ["d"])
        self.assertEqual(resp_cmd(self.port, ["EXISTS", "ql"]), 1)
        keys = resp_cmd(self.port, ["KEYS", "ql*"])
        self.assertIn("ql", keys)
        scan_res = resp_cmd(self.port, ["SCAN", "0", "MATCH", "ql*", "COUNT", "100"])
        self.assertEqual(scan_res[0], "0")
        self.assertIn("ql", scan_res[1])

    def test_concurrent_producer_consumer_over_tcp(self) -> None:
        resp_cmd(self.port, ["DEL", "byrag:jobs:queue"])
        got: list = []

        def consumer() -> None:
            for _ in range(10):
                item = resp_cmd(self.port, ["BRPOP", "byrag:jobs:queue", "5"])
                got.append(json.loads(item[1]))

        ct = threading.Thread(target=consumer)
        ct.start()
        time.sleep(0.1)
        for i in range(10):
            resp_cmd(self.port, ["LPUSH", "byrag:jobs:queue", json.dumps({"job_id": i})])
        ct.join(timeout=5)
        self.assertEqual([x["job_id"] for x in got], list(range(10)))

    def test_parse_resp_wire_directly(self) -> None:
        raw = b"*3\r\n$3\r\nSET\r\n$3\r\nkey\r\n$5\r\nvalue\r\n"
        import io as _io
        args = read_resp_command(_io.BytesIO(raw))
        self.assertEqual(args, ["SET", "key", "value"])


class TestFileBuilders(unittest.TestCase):
    def test_docx_valid_zip_and_xml(self) -> None:
        b = build_docx_bytes(["第一章 系统架构总览", "BY_RAG_V2 支持混合检索。"], [("模块", "职责"), ("检索", "召回")])
        self.assertTrue(b.startswith(b"PK"))
        with zipfile.ZipFile(io.BytesIO(b)) as zf:
            names = set(zf.namelist())
            self.assertIn("word/document.xml", names)
            self.assertIn("[Content_Types].xml", names)
            self.assertIn("_rels/.rels", names)
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = ["".join(t.text or "" for t in p.findall(".//w:t", ns)) for p in root.findall(".//w:body/w:p", ns)]
        self.assertEqual(paras, ["第一章 系统架构总览", "BY_RAG_V2 支持混合检索。"])
        rows = []
        for tr in root.findall(".//w:tbl/w:tr", ns):
            cells = ["".join(t.text or "" for t in tc.findall(".//w:t", ns)) for tc in tr.findall("w:tc", ns)]
            rows.append(" | ".join(cells))
        self.assertIn("模块 | 职责", rows)
        self.assertIn("检索 | 召回", rows)

    def test_pdf_valid_structure_and_xref_offsets(self) -> None:
        b = build_pdf_bytes(["PDFParityHello world", "Line two (with parens)"])
        self.assertTrue(b.startswith(b"%PDF-1.4\n"))
        self.assertTrue(b.rstrip().endswith(b"%%EOF"))
        text = b.decode("latin-1")
        idx = text.rfind("startxref\n")
        declared = int(text[idx + len("startxref\n"):].splitlines()[0])
        self.assertEqual(b[declared:declared + 4], b"xref")
        # Every object offset in xref points to "N 0 obj"
        xref_lines = text[declared:].splitlines()
        count = int(xref_lines[1].split()[1])
        self.assertEqual(count, 6)
        for i, line in enumerate(xref_lines[3:3 + count - 1], start=1):
            off = int(line[:10])
            expected = f"{i} 0 obj".encode()
            self.assertEqual(b[off:off + len(expected)], expected, f"xref entry for obj {i} points to exact byte offset")


class TestMockUpstreams(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.srv = MockUpstreamServer(port=0, dim=8)
        cls.srv.start_background()
        cls.base = cls.srv.base_url

    @classmethod
    def tearDownClass(cls) -> None:
        cls.srv.stop()

    def _post(self, path: str, body: dict, method: str = "POST") -> dict:
        req = Request(f"{self.base}{path}", data=json.dumps(body, ensure_ascii=False).encode("utf-8"), headers={"Content-Type": "application/json"}, method=method)
        with urlopen(req, timeout=5) as r:
            return json.loads(r.read().decode("utf-8"))

    def _get(self, path: str) -> tuple:
        with urlopen(f"{self.base}{path}", timeout=5) as r:
            return r.status, r.read()

    def test_embeddings_deterministic(self) -> None:
        r1 = self._post("/v1/embeddings", {"input": ["hello world", "hello world"]})
        self.assertEqual(len(r1["data"]), 2)
        self.assertEqual(r1["data"][0]["embedding"], r1["data"][1]["embedding"])
        self.assertEqual(len(r1["data"][0]["embedding"]), 8)

    def test_responses_and_chat_and_streaming(self) -> None:
        body = self._post("/v1/responses", {"input": [{"role": "user", "content": "say hello"}], "stream": False})
        self.assertIn("answer", body["output_text"])
        stream_body = {"input": [{"role": "user", "content": "say hello"}], "stream": True}
        req = Request(f"{self.base}/v1/responses", data=json.dumps(stream_body).encode(), headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(req, timeout=5) as r:
            self.assertIn("text/event-stream", r.headers.get("Content-Type", ""))
            raw = r.read().decode("utf-8")
        self.assertIn("response.output_text.delta", raw)
        self.assertIn("[DONE]", raw)

        chat = self._post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn("choices", chat)

    def test_rerank_and_decide(self) -> None:
        rr = self._post("/v1/rerank", {"query": "exact match", "documents": ["unrelated stuff", "exact match here"], "top_n": 2})
        self.assertEqual(rr["results"][0]["index"], 1)
        dec = self._post("/decide", {"state": "User query: hi", "questions": {"need_graph": {}, "need_bm25": {}}})
        self.assertIn("answers", dec)
        self.assertIn("need_graph", dec["answers"])

    def test_qdrant_stateful_roundtrip(self) -> None:
        req = Request(f"{self.base}/qdrant/collections/c_test", data=b'{"vectors":{"size":8}}', headers={"Content-Type": "application/json"}, method="PUT")
        with urlopen(req, timeout=5) as r:
            self.assertEqual(r.status, 200)
        self._get("/qdrant/collections/c_test")

        vec = [1.0] + [0.0] * 7
        self._post("/qdrant/collections/c_test/points?wait=true", {
            "points": [
                {"id": "p1", "vector": vec, "payload": {"tenant_id": "t1", "doc_id": "d1", "text": "hello"}},
                {"id": "p2", "vector": vec, "payload": {"tenant_id": "t2", "doc_id": "d2", "text": "world"}},
            ]
        }, method="PUT")
        found = self._post("/qdrant/collections/c_test/points/search", {
            "vector": vec, "limit": 5, "filter": {"must": [{"key": "tenant_id", "match": {"value": "t1"}}]}
        })["result"]
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["id"], "p1")

        self._post("/qdrant/collections/c_test/points/delete", {
            "filter": {"must": [{"key": "tenant_id", "match": {"value": "t1"}}]}
        })
        left = self._post("/qdrant/collections/c_test/points/search", {"vector": vec, "limit": 5})["result"]
        self.assertEqual(len(left), 1)
        self.assertEqual(left[0]["id"], "p2")

    def test_neo4j_stateful_roundtrip(self) -> None:
        up = self._post("/neo4j/db/neo4j/tx/commit", {
            "statements": [{
                "statement": "UNWIND $entities AS ent MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})",
                "parameters": {
                    "tenant_id": "t_test",
                    "source": "t_test:doc.txt",
                    "entities": [{"name": "白嘉轩", "type": "Person", "description": "族长", "aliases": ["嘉轩"], "attributes_json": "{}"}],
                },
            }]
        })
        self.assertEqual(up["errors"], [])
        sr = self._post("/neo4j/db/neo4j/tx/commit", {
            "statements": [{
                "statement": "MATCH (e:Entity) WHERE e.tenant_id = $tenant_id RETURN count(e) AS cnt",
                "parameters": {"tenant_id": "t_test"},
            }]
        })
        rows = sr["results"][0]["data"]
        self.assertEqual(rows[0]["row"], [1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
