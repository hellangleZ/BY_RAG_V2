"""API-level regression tests for the security / robustness audit fixes.

Covers: client-controlled vectorizer params (SSRF), the graph-build job route and
OpenAPI schema, strict chunk-size validation, rate limits / text bounds, ontology
color validation (stored XSS) and the Docker build context.
"""

import json
import os
import subprocess
import sys
from unittest.mock import patch

import pytest
from starlette.requests import Request

from conftest import register_and_login

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _job_record(**overrides):
    record = {
        "job_id": "deadbeefdeadbeef",
        "job_type": "build_graph",
        "tenant_id": "t",
        "status": "queued",
        "progress": 0,
    }
    record.update(overrides)
    return record


# --- Finding 1: no client-controlled embedding endpoint / key ----------------

@pytest.mark.parametrize("route", ["/api/query", "/api/query/stream"])
@pytest.mark.parametrize("override", [
    {"model_type": "openai_compatible", "api_base": "http://127.0.0.1:9/v1"},
    {"model_type": "openai_compatible", "api_base": "http://169.254.169.254/v1", "api_key": "attacker"},
    {"model_type": "azure_openai", "api_base": "http://127.0.0.1:9", "embedding_model": "m"},
    {"api_base": "http://127.0.0.1:9/v1"},
])
def test_query_rejects_client_vectorizer_params(client, auth_headers, route, override):
    """A client-supplied embedding endpoint must never be contacted (SSRF / key exfiltration)."""
    with patch("api.handle_query_pipeline", return_value={"answer": "ok"}) as pipe, \
         patch("api.stream_query_documents") as stream:
        resp = client.post(
            route,
            json={"question": "my private question", "vectorizer_params": override},
            headers=auth_headers,
        )
    assert resp.status_code == 422
    pipe.assert_not_called()
    stream.assert_not_called()


def test_query_uses_server_vectorizer_config(client, auth_headers, monkeypatch):
    import api

    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://embedding.internal/v1")
    monkeypatch.setenv("EMBEDDING_API_KEY", "server-secret")
    with patch("api.handle_query_pipeline", return_value={"answer": "ok"}) as pipe:
        resp = client.post("/api/query", json={"question": "q"}, headers=auth_headers)
    assert resp.status_code == 200
    cfg = pipe.call_args.kwargs["vectorizer_config"]
    assert cfg == {
        "model_type": "openai_compatible",
        "api_base": "http://embedding.internal/v1",
        "api_key": "server-secret",
        "embedding_model": "jinaai/jina-embeddings-v5-omni-small",
        "query_prefix": "",
    }
    # The resolver no longer accepts caller-provided overrides at all.
    with pytest.raises(TypeError):
        api.resolve_vectorizer_params({"api_base": "http://attacker/v1"})


# --- Finding 2: graph-build job route + OpenAPI schema -----------------------

def test_openapi_schema_is_served(client):
    import api

    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    schema = resp.json()
    operation = schema["paths"]["/api/jobs/graph-build"]["post"]
    assert "requestBody" in operation
    assert api.GraphBuildRequest is not None
    assert client.get("/docs").status_code == 200


def test_graph_build_job_accepts_json_body(client, auth_headers):
    import api

    with patch.object(api.job_queue, "submit", return_value=_job_record()) as submit:
        resp = client.post(
            "/api/jobs/graph-build",
            json={"text": "hello world", "source": "s", "chunk_size": 4000},
            headers=auth_headers,
        )
    assert resp.status_code == 202, resp.text
    assert resp.json()["job_id"] == "deadbeefdeadbeef"
    kwargs = submit.call_args.kwargs
    assert kwargs["job_type"] == "build_graph"
    assert kwargs["payload"] == {"text": "hello world", "source": "s", "chunk_size": 4000}


def test_graph_build_job_runs_end_to_end(client, auth_headers):
    """Route -> queue -> build_graph handler, with only Neo4j/LLM access stubbed."""
    import time

    class FakeResult:
        total_entities = 1
        total_relations = 0
        unique_entities = 1
        unique_relations = 0
        chunks_processed = 1
        duration_seconds = 0.01
        ontology_name = "general"
        ontology_version = "2.0"
        ontology_warnings = []
        errors = []

    class FakeBuilder:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        async def build_from_text(self, text, source, progress_callback=None, tenant_id=None):
            if progress_callback:
                progress_callback(0, 1, "chunk")
            assert source.endswith(":notes.txt")
            return FakeResult()

    with patch("graph_builder.GraphBuilder", FakeBuilder):
        resp = client.post(
            "/api/jobs/graph-build",
            json={"text": "hello world", "source": "notes.txt"},
            headers=auth_headers,
        )
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]
        final = None
        for _ in range(40):
            final = client.get(f"/api/jobs/{job_id}", headers=auth_headers).json()
            if final["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
    assert final["status"] == "completed", final
    assert final["result"]["unique_entities"] == 1


# --- Finding 3: strict chunk_sizes validation --------------------------------

@pytest.mark.parametrize("bad", [
    "²",                # isdigit() is True but int() rejects it
    "9" * 5000,         # beyond Python's int-conversion limit
    "1",                # below the lower bound -> LLM cost amplification
    "99",
    "50001",            # above the upper bound
    "100,200,300,400",  # too many sizes
    "abc",
    "0",
    "-100",
    "100.5",
    "100, ²",
])
def test_build_rejects_invalid_chunk_sizes(client, auth_headers, bad):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}) as build:
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": bad},
        )
    assert resp.status_code == 422, (bad[:20], resp.text)
    build.assert_not_called()


@pytest.mark.parametrize("raw,expected", [
    (" 100, 200 ,50000", [100, 200, 50000]),
    ("100,200,200", [100, 200]),
])
def test_build_accepts_valid_chunk_sizes(client, auth_headers, raw, expected):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}) as build:
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": raw},
        )
    assert resp.status_code == 200, resp.text
    assert build.call_args.kwargs["chunk_sizes_list"] == expected


def test_build_uses_default_chunk_size_when_omitted(client, auth_headers):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}) as build:
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
        )
    assert resp.status_code == 200, resp.text
    assert build.call_args.kwargs["chunk_sizes_list"] == [500]


@pytest.mark.parametrize("bad", ["²", "9" * 5000, "1", "100,200,300,400"])
def test_build_url_rejects_invalid_chunk_sizes(client, auth_headers, bad):
    with patch("data_loader.fetch_url_content") as fetch:
        resp = client.post(
            "/api/build-url",
            json={"url": "https://example.com/article", "chunk_sizes": bad},
            headers=auth_headers,
        )
    assert resp.status_code == 422, resp.text
    fetch.assert_not_called()


@pytest.mark.parametrize("bad", ["²", "9" * 5000, "1", "100,200,300,400"])
def test_async_build_job_rejects_invalid_chunk_sizes(client, auth_headers, bad):
    import api
    from core_logic import get_tenant_paths

    with patch.object(api.job_queue, "submit") as submit:
        resp = client.post(
            "/api/jobs/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": bad},
        )
    assert resp.status_code == 422, resp.text
    submit.assert_not_called()
    # No staged upload is left behind for a rejected request.
    staging = os.path.join(get_tenant_paths(client.get("/api/me", headers=auth_headers).json()["tenant_id"]).tenant_dir, ".job_staging")
    assert not os.path.isdir(staging) or os.listdir(staging) == []


@pytest.mark.parametrize("route,payload", [
    ("/api/build", None),
    ("/api/build-url", {"url": "https://example.com/article", "chunk_sizes": "100"}),
])
def test_build_rejects_chunk_fanout_estimate(client, auth_headers, monkeypatch, route, payload):
    import core_logic

    monkeypatch.setattr(core_logic, "MAX_CHUNKS_PER_BUILD", 1)
    with patch("core_logic.handle_document_processing_pipeline") as build, \
         patch("data_loader.fetch_url_content", return_value=("Title", "x" * 5000)):
        if payload is None:
            resp = client.post(
                route, headers=auth_headers,
                files={"files": ("doc.txt", b"x" * 5000, "text/plain")},
                data={"chunk_sizes": "100"},
            )
        else:
            resp = client.post(route, json=payload, headers=auth_headers)
    assert resp.status_code == 422
    assert "exceeding the limit" in resp.json()["detail"]
    build.assert_not_called()


def test_chunk_estimate_ignores_compressed_formats(client, auth_headers, monkeypatch):
    """A large PDF/DOCX must not be rejected on file size alone (text may be tiny)."""
    import core_logic

    monkeypatch.setattr(core_logic, "MAX_CHUNKS_PER_BUILD", 1)
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}) as build:
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("big.pdf", b"%PDF-1.4\n" + b"x" * 5000, "application/pdf")},
            data={"chunk_sizes": "100"},
        )
    assert resp.status_code == 200, resp.text
    build.assert_called_once()


def test_chunk_estimate_never_rejects_below_the_cap(monkeypatch):
    """UTF-8 text: up to 4 bytes per character, so the bound must not over-count."""
    import api
    import core_logic
    from fastapi import HTTPException

    monkeypatch.setattr(core_logic, "MAX_CHUNKS_PER_BUILD", 10)
    # 4000 bytes of 4-byte characters is exactly 1000 characters -> 10 chunks at worst.
    api.enforce_chunk_estimate(4000, [100])
    # Only once the lower bound itself exceeds the cap is the request rejected.
    with pytest.raises(HTTPException) as exc:
        api.enforce_chunk_estimate(4401, [100])
    assert exc.value.status_code == 422


def test_async_build_job_rejects_chunk_fanout_estimate(client, auth_headers, monkeypatch):
    import core_logic

    monkeypatch.setattr(core_logic, "MAX_CHUNKS_PER_BUILD", 1)
    with patch("core_logic.handle_document_processing_pipeline") as build:
        resp = client.post(
            "/api/jobs/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"x" * 5000, "text/plain")},
            data={"chunk_sizes": "100"},
        )
    assert resp.status_code == 422
    assert "exceeding the limit" in resp.json()["detail"]
    build.assert_not_called()


def test_build_maps_chunk_cap_error_to_422(client, auth_headers):
    with patch(
        "api.handle_document_processing_pipeline",
        return_value={"error": "Build would create 9000 chunks, exceeding the limit of 5000."},
    ):
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": "100"},
        )
    assert resp.status_code == 422
    assert "exceeding the limit" in resp.json()["detail"]


# --- Finding 8: bounds + rate limits on expensive routes ---------------------

@pytest.mark.parametrize("route", ["/graph/build", "/api/jobs/graph-build"])
def test_graph_build_rejects_oversized_text(client, auth_headers, route):
    with patch("graph_builder.GraphBuilder") as builder:
        resp = client.post(
            route,
            json={"text": "a" * 200001, "source": "s", "chunk_size": 4000},
            headers=auth_headers,
        )
    assert resp.status_code == 422
    builder.assert_not_called()


def test_graph_build_accepts_text_at_the_limit(client, auth_headers):
    with patch("graph_builder.GraphBuilder", side_effect=RuntimeError("neo4j down")) as builder:
        resp = client.post(
            "/graph/build",
            json={"text": "a" * 200000, "source": "s", "chunk_size": 4000},
            headers=auth_headers,
        )
    assert resp.status_code == 500  # passed validation, failed later (sanitized)
    builder.assert_called_once()


def test_graph_build_rejects_chunk_fanout(client, auth_headers):
    with patch("graph_builder.GraphBuilder") as builder:
        resp = client.post(
            "/graph/build",
            json={"text": "word " * 20000, "source": "s", "chunk_size": 100},
            headers=auth_headers,
        )
    assert resp.status_code == 422
    assert "exceeding the limit" in resp.json()["detail"]
    builder.assert_not_called()


def test_rate_limit_key_prefers_tenant_then_ip(client, auth_headers):
    import api
    from auth import create_access_token

    def _request(headers):
        return Request({
            "type": "http",
            "method": "POST",
            "path": "/api/query",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
            "client": ("203.0.113.7", 1234),
        })

    tenant_id = client.get("/api/me", headers=auth_headers).json()["tenant_id"]
    token = create_access_token({"sub": "alice", "tenant_id": tenant_id})
    assert api._rate_limit_key(_request({"Authorization": f"Bearer {token}"})) == f"tenant:{tenant_id}"
    assert api._rate_limit_key(_request({})) == "ip:203.0.113.7"
    assert api._rate_limit_key(_request({"Authorization": "Bearer not-a-token"})) == "ip:203.0.113.7"


_RATE_LIMIT_SCRIPT = r"""
import json, os, sys
sys.path.insert(0, os.environ["REPO_ROOT"])
os.environ["AUTH_SECRET_KEY"] = "rate-limit-test-secret-with-32-bytes!!"
os.environ.pop("DISABLE_RATE_LIMIT", None)
from unittest.mock import patch
from fastapi.testclient import TestClient
import api

def login(c, username):
    assert c.post("/api/auth/register", json={"username": username, "password": "Secret123"}).status_code == 201
    tok = c.post("/api/auth/token", data={"username": username, "password": "Secret123"}).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}

with TestClient(api.app) as c:
    h1 = login(c, "rl_alice")
    h2 = login(c, "rl_bob")
    body = {"text": "hello world", "source": "s", "chunk_size": 4000}
    with patch.object(api.job_queue, "submit", return_value={"job_id": "x", "status": "queued"}):
        alice = [c.post("/api/jobs/graph-build", json=body, headers=h1).status_code for _ in range(12)]
        bob = c.post("/api/jobs/graph-build", json=body, headers=h2).status_code
print(json.dumps({"alice": alice, "bob": bob}))
"""


def test_expensive_routes_are_rate_limited_per_tenant(tmp_path):
    """With rate limiting enabled, /api/jobs/graph-build throttles per tenant (429), not per IP."""
    pytest.importorskip("slowapi")
    env = dict(os.environ)
    env.update({
        "REPO_ROOT": REPO_ROOT,
        "AUTH_DB_PATH": str(tmp_path / "auth.db"),
        "TENANT_DATA_ROOT": str(tmp_path / "tenant_data"),
        "PYTHONPATH": REPO_ROOT,
    })
    env.pop("DISABLE_RATE_LIMIT", None)
    proc = subprocess.run(
        [sys.executable, "-c", _RATE_LIMIT_SCRIPT],
        capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=180,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["alice"][:10] == [202] * 10
    assert result["alice"][10:] == [429, 429]
    assert result["bob"] == 202  # a different tenant behind the same IP is unaffected


# --- Finding 10: stored XSS via ontology color -------------------------------

_XSS_COLOR = '"><img src=x onerror=alert(document.domain)>'


def _ontology_payload(color):
    return {
        "name": "custom",
        "version": "1.0",
        "entity_types": [{"name": "Person", "label": "人物", "color": color}],
        "relation_types": [{"name": "KNOWS", "label": "认识"}],
    }


def test_ontology_rejects_non_hex_color(client, auth_headers):
    resp = client.put("/graph/ontology", json=_ontology_payload(_XSS_COLOR), headers=auth_headers)
    assert resp.status_code == 422
    assert "color" in resp.json()["detail"].lower()
    # Nothing was persisted: the tenant still has the default ontology.
    assert client.get("/graph/ontology", headers=auth_headers).json()["name"] == "general"


def test_ontology_accepts_hex_color_and_serves_it(client, auth_headers):
    resp = client.put("/graph/ontology", json=_ontology_payload("#A1b2C3"), headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["entity_types"][0]["color"] == "#A1b2C3"

    with patch("graph_builder.is_neo4j_reachable", return_value=(False, "offline")):
        data = client.get("/graph/data", headers=auth_headers).json()
    assert data["color_map"] == {"Person": "#A1b2C3", "人物": "#A1b2C3"}


def test_graph_svg_template_sanitizes_colors():
    """The client must not interpolate an unvalidated color into the SVG."""
    source = open(os.path.join(REPO_ROOT, "static", "app.js"), encoding="utf-8").read()
    assert 'const color = safeColor(colorMap[e.type]);' in source
    assert 'const color = colorMap[e.type] || "#38bdf8";' not in source
    assert 'fill="${color}"' in source  # only reachable through safeColor()


# --- Finding 14: Docker build context ---------------------------------------

def test_dockerignore_excludes_secrets_and_tenant_data():
    path = os.path.join(REPO_ROOT, ".dockerignore")
    assert os.path.isfile(path)
    entries = {
        line.strip().rstrip("/")
        for line in open(path, encoding="utf-8")
        if line.strip() and not line.startswith("#")
    }
    for required in (".env", "auth.db", "tenant_data", "*.pkl", "*.faiss", "__pycache__", ".pytest_cache", ".git"):
        assert required in entries, required
