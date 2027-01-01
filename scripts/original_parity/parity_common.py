"""Shared HTTP client, pure-stdlib docx/pdf builders, JWT helpers, process
lifecycle management, SSE parser and scenario runner for parity tests."""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import re
import signal
import socket
import subprocess
import tempfile
import time
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlencode

from mock_upstreams import MockUpstreamServer
from fake_redis import FakeRedisServer

AUTH_SECRET = "byrag-original-parity-test-secret-32bytes"
DEFAULT_PASSWORD = "Secret123"

# All 44 Python endpoints from api.py: (method, path, public)
PYTHON_44_ROUTES: List[Tuple[str, str, bool]] = [
    ("GET", "/", True),
    ("POST", "/api/auth/register", True),
    ("POST", "/api/tenant/users", False),
    ("GET", "/api/tenant/users", False),
    ("POST", "/api/auth/token", True),
    ("GET", "/api/me", False),
    ("GET", "/api/health", True),
    ("GET", "/metrics", True),
    ("GET", "/api/metrics", True),
    ("GET", "/api/consistency", False),
    ("GET", "/api/corpus/stats", False),
    ("GET", "/api/questions", False),
    ("DELETE", "/api/corpus", False),
    ("POST", "/api/query", False),
    ("POST", "/api/query/stream", False),
    ("POST", "/api/build", False),
    ("POST", "/api/build-url", False),
    ("POST", "/api/jobs/build", False),
    ("POST", "/api/jobs/graph-build", False),
    ("GET", "/api/jobs", False),
    ("GET", "/api/jobs/nonexistent_job_0001", False),
    ("GET", "/api/cluster/status", False),
    ("GET", "/graph/ontology", False),
    ("PUT", "/graph/ontology", False),
    ("GET", "/graph/ontology/presets", False),
    ("POST", "/graph/ontology/presets/unknown_preset_xyz", False),
    ("POST", "/graph/ontology/suggest", False),
    ("GET", "/graph/ontology/audit", False),
    ("GET", "/graph/health", False),
    ("POST", "/graph/build", False),
    ("POST", "/graph/build-file", False),
    ("GET", "/graph/data", False),
    ("GET", "/graph/documents", False),
    ("DELETE", "/graph/documents/nonexistent_source.txt", False),
    ("DELETE", "/graph", False),
    ("GET", "/graph/dedup/candidates", False),
    ("POST", "/graph/dedup/confirm", False),
    ("POST", "/graph/dedup/merge", False),
    ("POST", "/graph/migrate-legacy", False),
    ("GET", "/graph/search?keyword=test", False),
    ("GET", "/graph/entity/test/relations", False),
    ("GET", "/graph/path?from_entity=A&to_entity=B", False),
    ("GET", "/graph/entity/test/neighbors", False),
    ("GET", "/graph/stats", False),
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def hs256_verify_jwt(token: str, secret: str) -> Dict[str, Any]:
    """Decode & verify HS256 JWT with pure stdlib hmac/hashlib/base64."""
    parts = token.split(".")
    if len(parts) != 3:
        raise AssertionError(f"JWT must have 3 segments, got {len(parts)}: {token!r}")

    def b64decode(s: str) -> bytes:
        return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))

    header = json.loads(b64decode(parts[0]))
    if header.get("alg") != "HS256":
        raise AssertionError(f"JWT alg must be HS256, got {header.get('alg')}")
    signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
    expected = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual = b64decode(parts[2])
    if not hmac.compare_digest(expected, actual):
        raise AssertionError("JWT HS256 signature verification failed under AUTH_SECRET_KEY")
    claims = json.loads(b64decode(parts[1]))
    exp = claims.get("exp")
    if exp is not None and float(exp) < time.time():
        raise AssertionError(f"JWT already expired: exp={exp}")
    return claims


def make_jwt_hs256(claims: Dict[str, Any], secret: str) -> str:
    def b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")

    hdr = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps(claims).encode("utf-8"))
    sig = b64(hmac.new(secret.encode("utf-8"), f"{hdr}.{body}".encode("ascii"), hashlib.sha256).digest())
    return f"{hdr}.{body}.{sig}"


# ============================================================================
# Pure-stdlib `.docx` and `.pdf` builders
# ============================================================================


def _xml_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def build_docx_bytes(paragraphs: List[str], table_rows: Optional[List[Tuple[str, str]]] = None) -> bytes:
    """Build a minimal OOXML `.docx` using stdlib `zipfile` (no python-docx needed)."""
    table_rows = table_rows or []
    xml_parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>',
    ]
    for p in paragraphs:
        xml_parts.append(f'<w:p><w:r><w:t xml:space="preserve">{_xml_escape(p)}</w:t></w:r></w:p>')
    if table_rows:
        xml_parts.append('<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/></w:tblPr><w:tblGrid><w:gridCol w:w="2000"/><w:gridCol w:w="2000"/></w:tblGrid>')
        for c0, c1 in table_rows:
            xml_parts.append(
                "<w:tr>"
                f"<w:tc><w:p><w:r><w:t>{_xml_escape(c0)}</w:t></w:r></w:p></w:tc>"
                f"<w:tc><w:p><w:r><w:t>{_xml_escape(c1)}</w:t></w:r></w:p></w:tc>"
                "</w:tr>"
            )
        xml_parts.append("</w:tbl>")
    xml_parts.append("<w:sectPr/></w:body></w:document>")
    doc_xml = "".join(xml_parts).encode("utf-8")

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    ).encode("utf-8")
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def build_pdf_bytes(lines: List[str]) -> bytes:
    """Build a minimal single-page PDF with Helvetica text and exact xref offsets."""
    stream = "".join(
        f"BT /F1 12 Tf 72 {750 - i * 20} Td ({line.replace(chr(92), chr(92) * 2).replace('(', chr(92) + '(').replace(')', chr(92) + ')')}) Tj ET\n"
        for i, line in enumerate(lines)
    )
    stream_bytes = stream.encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream_bytes)).encode() + b" >>\nstream\n" + stream_bytes + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objs, start=1):
        offsets.append(len(out))
        out.extend(f"{i} 0 obj\n".encode())
        out.extend(obj)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(out)


# ============================================================================
# HTTP client (stdlib)
# ============================================================================


class HttpResp:
    def __init__(self, status: int, headers: Dict[str, str], body: bytes) -> None:
        self.status = status
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.body = body

    def json(self) -> Any:
        try:
            return json.loads(self.body.decode("utf-8"))
        except Exception:
            return None

    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def detail(self) -> str:
        j = self.json()
        if isinstance(j, dict) and "detail" in j:
            d = j["detail"]
            return d if isinstance(d, str) else json.dumps(d, ensure_ascii=False)
        return self.text()


class Client:
    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def req(
        self,
        method: str,
        path: str,
        token: Optional[str] = None,
        json_body: Any = None,
        raw_body: Optional[bytes] = None,
        content_type: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
    ) -> HttpResp:
        body = raw_body
        hdrs: Dict[str, str] = dict(headers or {})
        if json_body is not None:
            body = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        elif content_type:
            hdrs["Content-Type"] = content_type
        if token:
            hdrs["Authorization"] = f"Bearer {token}"

        from urllib.request import Request, urlopen
        from urllib.error import HTTPError, URLError

        req = Request(f"{self.base_url}{path}", data=body, headers=hdrs, method=method)
        try:
            with urlopen(req, timeout=timeout or self.timeout) as resp:
                data = resp.read()
                return HttpResp(resp.status, dict(resp.headers.items()), data)
        except HTTPError as e:
            data = e.read()
            return HttpResp(e.code, dict(e.headers.items()), data)

    def get(self, path: str, token: Optional[str] = None, timeout: Optional[float] = None) -> HttpResp:
        return self.req("GET", path, token=token, timeout=timeout)

    def post(self, path: str, body: Any = None, token: Optional[str] = None, timeout: Optional[float] = None) -> HttpResp:
        return self.req("POST", path, token=token, json_body=body if body is not None else {}, timeout=timeout)

    def put(self, path: str, body: Any, token: Optional[str] = None) -> HttpResp:
        return self.req("PUT", path, token=token, json_body=body)

    def delete(self, path: str, token: Optional[str] = None) -> HttpResp:
        return self.req("DELETE", path, token=token)

    def post_form(self, path: str, fields: Dict[str, str], token: Optional[str] = None) -> HttpResp:
        body = urlencode(fields).encode("utf-8")
        return self.req("POST", path, token=token, raw_body=body, content_type="application/x-www-form-urlencoded")

    def multipart(
        self,
        method: str,
        path: str,
        token: Optional[str],
        fields: Dict[str, str],
        files: List[Tuple[str, str, bytes, str]],
    ) -> HttpResp:
        boundary = "----ByragParityBoundary" + uuid.uuid4().hex
        chunks: List[bytes] = []
        for k, v in fields.items():
            chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
        for field, filename, content, ctype in files:
            safe_fn = filename.replace('"', "%22")
            chunks.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{safe_fn}\"\r\nContent-Type: {ctype}\r\n\r\n".encode("utf-8")
            )
            chunks.append(content)
            chunks.append(b"\r\n")
        chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
        return self.req(
            method,
            path,
            token=token,
            raw_body=b"".join(chunks),
            content_type=f"multipart/form-data; boundary={boundary}",
        )


def register_and_login(client: Client, username: str, password: str = DEFAULT_PASSWORD, tenant_name: Optional[str] = None) -> Tuple[Dict[str, Any], str]:
    payload: Dict[str, Any] = {"username": username, "password": password}
    if tenant_name is not None:
        payload["tenant_name"] = tenant_name
    reg = client.post("/api/auth/register", payload)
    assert reg.status == 201, f"register {username} failed: {reg.status} {reg.text()}"
    user = reg.json()
    tok = client.post_form("/api/auth/token", {"username": username, "password": password})
    assert tok.status == 200, f"OAuth2 form login {username} failed: {tok.status} {tok.text()}"
    tj = tok.json()
    assert tj.get("token_type") == "bearer", f"token_type must be bearer: {tj}"
    token = tj["access_token"]
    assert isinstance(token, str) and len(token) > 20, "access_token non-empty string"
    return user, token


# ============================================================================
# Server process lifecycle
# ============================================================================


class ServerProcess:
    def __init__(
        self,
        bin_path: Path,
        mock: MockUpstreamServer,
        tmp_dir: Path,
        extra_env: Optional[Dict[str, str]] = None,
        tag: str = "server",
    ) -> None:
        self.bin_path = bin_path
        self.mock = mock
        self.tmp_dir = tmp_dir
        self.extra_env = dict(extra_env or {})
        self.tag = tag
        self.port = free_port()
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = tmp_dir / f"{tag}.log"
        self._log_file = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        # Clean Azure fallbacks so local/openai_compatible defaults are deterministic.
        for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_EMBEDDING_MODEL"):
            env.pop(k, None)
        env.update({
            "PORT": str(self.port),
            "BYRAG_BIND": f"127.0.0.1:{self.port}",
            "AUTH_SECRET_KEY": AUTH_SECRET,
            "AUTH_DB_PATH": str(self.tmp_dir / f"{self.tag}_auth.db"),
            "TENANT_DATA_ROOT": str(self.tmp_dir / f"{self.tag}_tenant_data"),
            "BYRAG_BCRYPT_COST": "4",
            "LLM_PROVIDER": "openai_responses",
            "LLM_BASE_URL": f"{self.mock.base_url}/v1",
            "LLM_API_KEY": "mock-llm-key",
            "LLM_MODEL": "mock-model",
            "LLM_REASONING_EFFORT": "low",
            "LLM_MAX_RETRIES": "0",
            "EMBEDDING_BASE_URL": f"{self.mock.base_url}/v1",
            "EMBEDDING_API_KEY": "mock-emb-key",
            "EMBEDDING_MODEL": "mock-emb",
            "RERANK_BASE_URL": f"{self.mock.base_url}/v1",
            "RERANK_API_KEY": "mock-rr-key",
            "RERANK_MODEL": "mock-rr",
            "DECISION_API_URL": f"{self.mock.base_url}/decide",
            "DECISION_API_KEY": "mock-dec-key",
            "QDRANT_URL": f"{self.mock.base_url}/qdrant",
            "QDRANT_API_KEY": "mock-qdrant-key",
            "QDRANT_VECTOR_SIZE": "8",
            "NEO4J_HTTP_URL": f"{self.mock.base_url}/neo4j/db/neo4j/tx/commit",
            "NEO4J_HTTP_AUTH": "Basic bW9jazptb2Nr",
            "DISABLE_RATE_LIMIT": "1",
            "BYRAG_ADMIN_USERS": "*",
            "QUERY_CACHE_TTL_SECS": "300",
            "BYRAG_ALLOW_ANON": "0",
            "PYTHONUNBUFFERED": "1",
        })
        env.update(self.extra_env)
        return env

    def start(self, timeout: float = 30.0) -> Client:
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Binary not found: {self.bin_path} (run `cargo build -p byrag-rag --bins` first)")
        self._log_file = open(self.log_path, "wb")
        env = self.build_env()
        self.proc = subprocess.Popen(
            [str(self.bin_path)],
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.tmp_dir),
        )
        client = Client(self.url, timeout=10.0)
        deadline = time.time() + timeout
        last_err = ""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                log_tail = self.log_path.read_text(errors="replace")[-3000:] if self.log_path.exists() else ""
                raise RuntimeError(f"Server process exited early with code {self.proc.returncode}:\n{log_tail}")
            try:
                r = client.get("/api/health", timeout=2.0)
                if r.status == 200:
                    return Client(self.url, timeout=90.0)
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
            time.sleep(0.15)
        raise RuntimeError(f"Server did not become healthy at {self.url} within {timeout}s ({last_err}); log: {self._read_log_tail()}")

    def _read_log_tail(self, n: int = 2000) -> str:
        try:
            return self.log_path.read_text(errors="replace")[-n:]
        except Exception:
            return "<no log>"

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self.proc.send_signal(signal.SIGTERM)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        self.proc.kill()
                    except Exception:
                        pass
                    try:
                        self.proc.wait(timeout=5)
                    except Exception:
                        pass
            self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


class WorkerProcess:
    """Spawns the standalone `byrag-worker` binary."""

    def __init__(self, bin_path: Path, base_env: Dict[str, str], tmp_dir: Path, tag: str = "worker") -> None:
        self.bin_path = bin_path
        self.base_env = dict(base_env)
        self.tmp_dir = tmp_dir
        self.tag = tag
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = tmp_dir / f"{tag}.log"
        self._log_file = None

    def start(self) -> None:
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Worker binary not found: {self.bin_path}")
        self._log_file = open(self.log_path, "wb")
        env = dict(self.base_env)
        env["NODE_ID"] = f"test-worker-{uuid.uuid4().hex[:8]}"
        self.proc = subprocess.Popen(
            [str(self.bin_path)],
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            cwd=str(self.tmp_dir),
        )

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self.proc.send_signal(signal.SIGTERM)
                except Exception:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    try:
                        self.proc.wait(timeout=5)
                    except Exception:
                        pass
            self.proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


# ============================================================================
# SSE parser
# ============================================================================


def parse_sse(body: str) -> List[Tuple[str, Any]]:
    events: List[Tuple[str, Any]] = []
    normalized = body.replace("\r\n", "\n")
    for block in normalized.split("\n\n"):
        ev = ""
        data_lines: List[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if ev or data_lines:
            raw = "\n".join(data_lines)
            try:
                val = json.loads(raw)
            except Exception:
                val = raw
            events.append((ev, val))
    return events


# ============================================================================
# Scenario runner
# ============================================================================


class SkippedTest(Exception):
    pass


class ScenarioRunner:
    def __init__(self, verbose: bool = False) -> None:
        self.results: List[Tuple[int, str, str, str]] = []
        self.verbose = verbose
        self.shared: Dict[str, Any] = {}

    def run(self, name: str, fn: Callable[[], Optional[str]]) -> None:
        num = len(self.results) + 1
        start = time.time()
        try:
            extra = fn()
            dur = time.time() - start
            suffix = f" ({extra})" if extra else ""
            print(f"[PASS] #{num:02d} {name} [{dur:.2f}s]{suffix}", flush=True)
            self.results.append((num, name, "PASS", suffix.strip()))
        except SkippedTest as e:
            dur = time.time() - start
            print(f"[SKIP] #{num:02d} {name} [{dur:.2f}s] — {e}", flush=True)
            self.results.append((num, name, "SKIP", str(e)))
        except Exception as e:  # noqa: BLE001
            dur = time.time() - start
            tb = traceback.format_exc(limit=6)
            print(f"[FAIL] #{num:02d} {name} [{dur:.2f}s]\n       {type(e).__name__}: {e}", flush=True)
            if self.verbose:
                print(tb, flush=True)
            self.results.append((num, name, "FAIL", f"{type(e).__name__}: {e}"))
            self._last_tb = tb

    def summary(self) -> int:
        passed = sum(1 for r in self.results if r[2] == "PASS")
        failed = sum(1 for r in self.results if r[2] == "FAIL")
        skipped = sum(1 for r in self.results if r[2] == "SKIP")
        print("\n" + "=" * 78)
        print(f"ORIGINAL PARITY SUMMARY: total={len(self.results)} passed={passed} failed={failed} skipped={skipped}")
        if failed:
            print("Failed scenarios:")
            for num, name, status, why in self.results:
                if status == "FAIL":
                    print(f"  - #{num:02d} {name}: {why}")
        print("=" * 78, flush=True)
        return 0 if failed == 0 else 1


# ============================================================================
# Assertions helpers
# ============================================================================


def assert_route_exists(method: str, path: str, r: HttpResp) -> None:
    if r.status == 404:
        ct = r.headers.get("content-type", "")
        assert "application/json" in ct, f"route {method} {path} returned non-JSON 404 (router-level route missing!): ct={ct} body={r.text()!r}"
        j = r.json()
        assert isinstance(j, dict) and j.get("detail"), f"route {method} {path} 404 missing JSON detail: {r.text()!r}"


def assert_no_secrets_in_text(text: str, extra_secrets: Tuple[str, ...] = ()) -> None:
    for secret in (AUTH_SECRET, "mock-llm-key", "mock-emb-key", "mock-rr-key", "mock-dec-key", "mock-qdrant-key") + extra_secrets:
        assert secret not in text, f"secret {secret!r} leaked in response"


# ============================================================================


# ============================================================================
# Assertions helpers
# ============================================================================


def assert_route_exists(method: str, path: str, r: HttpResp) -> None:
    if r.status == 404:
        ct = r.headers.get("content-type", "")
        assert "application/json" in ct, f"route {method} {path} returned non-JSON 404 (router-level route missing!): ct={ct} body={r.text()!r}"
        j = r.json()
        assert isinstance(j, dict) and j.get("detail"), f"route {method} {path} 404 missing JSON detail: {r.text()!r}"


def assert_no_secrets_in_text(text: str, extra_secrets: Tuple[str, ...] = ()) -> None:
    for secret in (AUTH_SECRET, "mock-llm-key", "mock-emb-key", "mock-rr-key", "mock-dec-key", "mock-qdrant-key") + extra_secrets:
        assert secret not in text, f"secret {secret!r} leaked in response"


