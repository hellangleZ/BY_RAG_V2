"""Shared pytest fixtures.

Each test gets an isolated SQLite auth DB (via the ``AUTH_DB_PATH`` env var) and
a fresh TestClient. The JWT secret is fixed so tokens are deterministic.
"""

import os
import sys

import pytest

# Make the project root importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Do not load service settings from the developer's working tree.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"


@pytest.fixture(autouse=True)
def isolate_services(tmp_path, monkeypatch):
    monkeypatch.setenv("TENANT_DATA_ROOT", str(tmp_path / "tenant_data"))
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:1")
    for key in list(os.environ):
        if key.startswith(("LLM_", "ANTHROPIC_", "OPENAI_", "AZURE_OPENAI_", "QDRANT_",
                           "RERANK_", "EMBEDDING_", "DEFAULT_LOCAL_", "DECISION_")) or key in {
            "REDIS_URL", "JOB_BACKEND", "DEPLOYMENT_NAME", "DISABLE_QUERY_CACHE",
        }:
            monkeypatch.delenv(key, raising=False)
    from runtime_cache import runtime_cache
    runtime_cache.clear_all_local()


@pytest.fixture
def qdrant_stub(monkeypatch):
    import vector_store
    from qdrant_stub import QdrantStub

    stub = QdrantStub()
    monkeypatch.setattr(vector_store, "_store", lambda *args: stub.store)
    yield stub
    stub.store.close()


# Fix the signing secret before anything imports `auth` (32+ bytes for HS256).
os.environ.setdefault("AUTH_SECRET_KEY", "test-secret-key-with-at-least-32-bytes!!")
os.environ.setdefault("DISABLE_RATE_LIMIT", "1")
# Ensure no stray Azure env vars push the default vectorizer onto the Azure path
# during API default-param tests unless a test sets them explicitly.
for _k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY"):
    os.environ.pop(_k, None)


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    """Point auth at a brand-new SQLite DB for the duration of one test."""
    db_path = tmp_path / "auth.db"
    monkeypatch.setenv("AUTH_DB_PATH", str(db_path))
    # Isolate per-tenant data under the test's tmp dir so the real repo
    # tenant_data/ directory is never touched by the API tests.
    monkeypatch.setenv("TENANT_DATA_ROOT", str(tmp_path / "tenant_data"))
    import auth
    auth.init_db()
    return str(db_path)


@pytest.fixture
def client(fresh_db):
    from fastapi.testclient import TestClient
    from api import app
    with TestClient(app) as c:
        yield c


def register_and_login(client, username="alice", password="Secret123",
                       tenant_id=None, tenant_name=None):
    """Registers a user and returns (auth_headers, register_json).

    Note: Password must meet strength requirements (8+ chars, uppercase, lowercase, digit).
    """
    payload = {"username": username, "password": password}
    if tenant_id is not None:
        payload["tenant_id"] = tenant_id
    if tenant_name is not None:
        payload["tenant_name"] = tenant_name
    reg = client.post("/api/auth/register", json=payload)
    assert reg.status_code == 201, reg.text
    token_resp = client.post(
        "/api/auth/token",
        data={"username": username, "password": password},
    )
    assert token_resp.status_code == 200, token_resp.text
    token = token_resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, reg.json()


@pytest.fixture
def auth_headers(client):
    headers, _ = register_and_login(client)
    return headers
