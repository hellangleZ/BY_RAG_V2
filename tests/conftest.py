"""Shared pytest fixtures.

Each test gets an isolated SQLite auth DB (via the ``AUTH_DB_PATH`` env var) and
a fresh TestClient. The JWT secret is fixed so tokens are deterministic.
"""

import os
import sys

import pytest

# Make the project root importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Fix the signing secret before anything imports `auth` (32+ bytes for HS256).
os.environ.setdefault("AUTH_SECRET_KEY", "test-secret-key-with-at-least-32-bytes!!")
os.environ.setdefault("DISABLE_RATE_LIMIT", "1")
# Never let an ambient worker-count setting trip the multi-process startup guard.
for _k in ("WEB_CONCURRENCY", "API_WORKERS"):
    os.environ.pop(_k, None)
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
    # Import api first so its module-level load_dotenv() runs before we clear
    # Azure env vars for deterministic local-default tests.
    import api  # noqa: F401
    for _env_key in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "RERANK_BASE_URL",
        "DECISION_API_URL",
        "LLM_BASE_URL",
        "LLM_PROVIDER",
    ):
        monkeypatch.delenv(_env_key, raising=False)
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
