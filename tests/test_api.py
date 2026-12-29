"""API-level tests for the multi-tenant FastAPI service.

The heavy RAG pipeline (handle_query_pipeline / handle_document_processing_pipeline)
is mocked so these tests focus on auth, tenant scoping, request validation and
response shaping.
"""

from unittest.mock import patch

from conftest import register_and_login


# --- Health (public) ------------------------------------------------------
def test_health_is_public(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# --- Registration / login -------------------------------------------------
def test_register_and_login_flow(client):
    headers, reg = register_and_login(client, "alice", "Secret123")
    assert reg["username"] == "alice"
    assert reg["tenant_id"]
    me = client.get("/api/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "alice"
    assert me.json()["tenant_id"] == reg["tenant_id"]


def test_register_duplicate_username(client):
    register_and_login(client, "alice", "Secret123")
    dup = client.post("/api/auth/register", json={"username": "alice", "password": "x2yzzz"})
    assert dup.status_code == 400
    assert "already exists" in dup.json()["detail"]


def test_register_invalid_username(client):
    resp = client.post("/api/auth/register", json={"username": "ab", "password": "Secret123"})
    assert resp.status_code == 400


def test_login_wrong_password(client):
    register_and_login(client, "alice", "Secret123")
    resp = client.post("/api/auth/token", data={"username": "alice", "password": "nope"})
    assert resp.status_code == 401


def test_register_ignores_client_tenant_id(client):
    """A client-supplied tenant_id on public register must be ignored."""
    _, owner = register_and_login(client, "owner", "Secret123")
    resp = client.post(
        "/api/auth/register",
        json={"username": "intruder", "password": "Secret123", "tenant_id": owner["tenant_id"]},
    )
    assert resp.status_code == 201
    # A brand-new tenant is created instead of joining the owner's tenant.
    assert resp.json()["tenant_id"] != owner["tenant_id"]


def test_add_tenant_user_requires_auth(client):
    resp = client.post("/api/tenant/users", json={"username": "x", "password": "Secret123"})
    assert resp.status_code == 401


def test_add_tenant_user_shares_tenant(client):
    headers, owner = register_and_login(client, "owner", "Secret123")
    resp = client.post(
        "/api/tenant/users",
        json={"username": "teammate", "password": "Secret123"},
        headers=headers,
    )
    assert resp.status_code == 201
    assert resp.json()["tenant_id"] == owner["tenant_id"]
    # The new member can log in and resolves to the same tenant.
    tok = client.post("/api/auth/token", data={"username": "teammate", "password": "Secret123"})
    assert tok.status_code == 200
    member_headers = {"Authorization": f"Bearer {tok.json()['access_token']}"}
    me = client.get("/api/me", headers=member_headers).json()
    assert me["tenant_id"] == owner["tenant_id"]


def test_add_tenant_user_duplicate_username(client):
    headers, _ = register_and_login(client, "owner", "Secret123")
    dup = client.post(
        "/api/tenant/users",
        json={"username": "owner", "password": "Secret123"},
        headers=headers,
    )
    assert dup.status_code == 400


# --- Auth enforcement -----------------------------------------------------
def test_query_requires_auth(client):
    resp = client.post("/api/query", json={"question": "hi"})
    assert resp.status_code == 401


def test_me_requires_auth(client):
    assert client.get("/api/me").status_code == 401


def test_invalid_token_rejected(client):
    resp = client.get("/api/me", headers={"Authorization": "Bearer garbage.token.here"})
    assert resp.status_code == 401


def test_expired_token_rejected_at_api(client, auth_headers):
    import datetime as dt
    import auth
    token = auth.create_access_token(
        {"sub": "alice"}, expires_delta=dt.timedelta(seconds=-1)
    )
    resp = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401


def test_token_without_sub_rejected(client):
    import auth
    token = auth.create_access_token({"tenant_id": "whatever"})  # no 'sub'
    resp = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401


def test_token_for_deleted_user_rejected(client):
    import auth
    # Token references a user that was never persisted.
    token = auth.create_access_token({"sub": "ghost-user"})
    resp = client.get("/api/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401


# --- Query (mocked pipeline) ----------------------------------------------
def test_query_success_passes_tenant(client, auth_headers):
    me = client.get("/api/me", headers=auth_headers).json()
    tenant_id = me["tenant_id"]

    mock_resp = {
        "answer": "A test answer.",
        "related_documents": [{"doc_id": "doc1", "text": "Doc text", "source": "src1"}],
        "related_questions": [{"question_text": "Related?", "similarity": 0.9}],
    }
    with patch("api.handle_query_pipeline", return_value=mock_resp) as mock_pipe:
        payload = {
            "question": "What is a test?",
            "use_bm25": False,
        }
        resp = client.post("/api/query", json=payload, headers=auth_headers)

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "A test answer."
    assert body["source_documents"][0]["text"] == "Doc text"
    assert body["source_documents"][0]["id"] == "doc1"
    mock_pipe.assert_called_once_with(
        tenant_id=tenant_id,
        user_query_text="What is a test?",
        vectorizer_config={"model_type": "local", "model_name": "", "device": "cpu"},
        use_bm25_flag=False,
        use_graph=False,
    )


def test_query_core_error_400(client, auth_headers):
    with patch("api.handle_query_pipeline",
               return_value={"error": "Missing required files: x. Please rebuild the database."}):
        resp = client.post("/api/query", json={"question": "q"}, headers=auth_headers)
    assert resp.status_code == 400


def test_query_core_error_500(client, auth_headers):
    with patch("api.handle_query_pipeline", return_value={"error": "Some internal error"}):
        resp = client.post("/api/query", json={"question": "q"}, headers=auth_headers)
    assert resp.status_code == 500


def test_query_validation_error(client, auth_headers):
    resp = client.post("/api/query", json={"not_question": "x"}, headers=auth_headers)
    assert resp.status_code == 422


def test_query_default_local_params(client, auth_headers):
    with patch("api.handle_query_pipeline", return_value={"answer": "ok"}) as mock_pipe:
        resp = client.post("/api/query", json={"question": "q"}, headers=auth_headers)
    assert resp.status_code == 200
    # No vectorizer_params -> local default (Azure env vars are unset in conftest).
    called = mock_pipe.call_args.kwargs
    assert called["vectorizer_config"]["model_type"] == "local"
    assert called["use_bm25_flag"] is False


# --- Tenant isolation through the API ------------------------------------
def test_two_tenants_get_different_ids(client):
    h1, r1 = register_and_login(client, "alice", "Secret123")
    h2, r2 = register_and_login(client, "bob", "Secret123")
    assert r1["tenant_id"] != r2["tenant_id"]

    captured = {}

    def fake_pipeline(tenant_id, **kw):
        captured.setdefault("tenants", []).append(tenant_id)
        return {"answer": "ok"}

    with patch("api.handle_query_pipeline", side_effect=fake_pipeline):
        client.post("/api/query", json={"question": "q"}, headers=h1)
        client.post("/api/query", json={"question": "q"}, headers=h2)

    assert captured["tenants"] == [r1["tenant_id"], r2["tenant_id"]]


# --- Build endpoint (mocked pipeline) ------------------------------------
def test_build_requires_auth(client):
    resp = client.post("/api/build", files={"files": ("a.txt", b"hi", "text/plain")})
    assert resp.status_code == 401


def test_build_success(client, auth_headers):
    me = client.get("/api/me", headers=auth_headers).json()
    with patch("api.handle_document_processing_pipeline",
               return_value={"status": "Vector database built/updated successfully."}) as mock_build:
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hello world", "text/plain")},
            data={"chunk_sizes": "100,200", "use_bm25": "true"},
        )
    assert resp.status_code == 200, resp.text
    assert "successfully" in resp.json()["status"].lower()
    kwargs = mock_build.call_args.kwargs
    assert kwargs["tenant_id"] == me["tenant_id"]
    assert kwargs["chunk_sizes_list"] == [100, 200]
    assert kwargs["build_bm25_flag"] is True


def test_build_error_returns_non_200(client, auth_headers):
    with patch("api.handle_document_processing_pipeline",
               return_value={"error": "Question and document vector dimensions do not match."}):
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": "100"},
        )
    assert resp.status_code == 400
    assert "dimensions do not match" in resp.json()["detail"]


def test_build_rejects_zero_chunk_size(client, auth_headers):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}):
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": "0"},
        )
    assert resp.status_code == 422


def test_build_rejects_duplicate_filenames(client, auth_headers):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}):
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files=[
                ("files", ("doc.txt", b"a", "text/plain")),
                ("files", ("doc.txt", b"b", "text/plain")),
            ],
            data={"chunk_sizes": "100"},
        )
    assert resp.status_code == 422
    assert "Duplicate filename" in resp.json()["detail"]


def test_build_rejects_unsupported_type(client, auth_headers):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}):
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("evil.exe", b"MZ", "application/octet-stream")},
            data={"chunk_sizes": "100"},
        )
    assert resp.status_code == 422


def test_build_rejects_bad_chunk_sizes(client, auth_headers):
    with patch("api.handle_document_processing_pipeline", return_value={"status": "ok"}):
        resp = client.post(
            "/api/build",
            headers=auth_headers,
            files={"files": ("doc.txt", b"hi", "text/plain")},
            data={"chunk_sizes": "abc"},
        )
    assert resp.status_code == 422


# --- Consistency endpoint -------------------------------------------------
def test_consistency_requires_auth(client):
    assert client.get("/api/consistency").status_code == 401


def test_consistency_for_new_tenant_reports_missing(client, auth_headers):
    resp = client.get("/api/consistency", headers=auth_headers)
    assert resp.status_code == 200
    report = resp.json()["core_logic_report"]
    # A freshly-registered tenant has no data files yet, and paths must be basenames only.
    assert any("does not exist" in line for line in report)
    assert all("/tenant_data/" not in line for line in report)


def test_query_rejects_blank_question(client, auth_headers):
    resp = client.post("/api/query", json={"question": "   "}, headers=auth_headers)
    assert resp.status_code == 422


def test_query_error_increments_error_metric_once(client, auth_headers):
    from metrics import metrics
    before = metrics.request_errors.value
    with patch("api.handle_query_pipeline", return_value={"error": "boom"}):
        resp = client.post("/api/query", json={"question": "q"}, headers=auth_headers)
    assert resp.status_code == 500
    assert metrics.request_errors.value - before == 1


def test_corpus_management_and_tenant_users_endpoints(client, auth_headers):
    stats = client.get("/api/corpus/stats", headers=auth_headers)
    assert stats.status_code == 200
    assert stats.json()["ready"] is False

    qs = client.get("/api/questions", headers=auth_headers)
    assert qs.status_code == 200
    assert qs.json()["questions"] == []

    users = client.get("/api/tenant/users", headers=auth_headers)
    assert users.status_code == 200
    assert len(users.json()["users"]) == 1

    cleared = client.delete("/api/corpus", headers=auth_headers)
    assert cleared.status_code == 200
    assert cleared.json()["cleared"] is False


def test_web_console_served_at_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "BY_RAG_V2" in resp.text

    # OpenAPI schema must build cleanly (guards against broken ForwardRef annotations)
    openapi = client.get("/openapi.json")
    assert openapi.status_code == 200
    assert "/api/query" in openapi.json()["paths"]


def test_graph_endpoints_sanitize_errors(client, auth_headers):
    with patch("graph_builder.is_neo4j_reachable", return_value=(True, None)), \
         patch("graph_builder.GraphQuerier.get_stats", side_effect=RuntimeError("bolt://secret-host:7687 auth fail")):
        resp = client.get("/graph/stats", headers=auth_headers)
    assert resp.status_code == 500
    assert "secret-host" not in resp.json()["detail"]
    assert "Reference:" in resp.json()["detail"]


def test_graph_stats_graceful_fallback_when_neo4j_offline(client, auth_headers):
    with patch("graph_builder.is_neo4j_reachable", return_value=(False, "connection refused")):
        resp = client.get("/graph/stats", headers=auth_headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["neo4j_available"] is False
    assert body["total_entities"] == 0


def test_dedup_preview_is_read_only_and_requires_own_confirmed_selection(client, auth_headers, monkeypatch):
    from graph_builder import GraphQuerier
    from runtime_cache import runtime_cache

    actor = client.get("/api/me", headers=auth_headers).json()
    other, _ = register_and_login(client, username="other")
    actions = [
        {"action": "merge", "keep": "Ally", "drop": "Alice"},
        {"action": "dismiss", "keep": "Bo", "drop": "Bo Jr"},
    ]
    monkeypatch.setattr(GraphQuerier, "revision", lambda self, t: "v1")
    monkeypatch.setattr(GraphQuerier, "auto_resolve_duplicates", lambda self, **kw: {
        "preview": True, "merged_count": 0, "proposals": [dict(a, id=i) for i, a in enumerate(actions)],
    })
    writes = []

    def apply(self, tenant, who, version, approved):
        writes.append((tenant, who, version, approved))
        return {"success": True}

    monkeypatch.setattr(GraphQuerier, "apply_reviewed", apply)
    for endpoint in ("auto-resolve", "preview"):
        result = client.post("/graph/dedup/" + endpoint, headers=auth_headers)
        assert result.status_code == 200 and result.json()["merged_count"] == 0
        assert result.json()["preview"] and result.json()["expires_in"] == 900
    payload = {"preview_id": result.json()["preview_id"], "selected_ids": [1], "confirmed": True}
    url = "/graph/dedup/apply"
    assert client.post(url, json=payload, headers=other).status_code == 409
    # A preview also belongs to the reviewer within the same tenant.
    import secrets
    member = {"username": "reviewer", "password": secrets.token_hex(10) + "A1b"}
    assert client.post("/api/tenant/users", json=member, headers=auth_headers).status_code == 201
    token = client.post("/api/auth/token", data=member).json()["access_token"]
    same_tenant = {"Authorization": f"Bearer {token}"}
    assert client.post(url, json=payload, headers=same_tenant).status_code == 409
    for bad in ({"confirmed": False}, {"confirmed": "true"}, {"keep": "changed"},
                {"selected_ids": []}, {"selected_ids": [0, 0]}, {"selected_ids": [False]},
                {"selected_ids": [-1]}, {"selected_ids": [2]}, {"selected_ids": list(range(21))}):
        assert client.post(url, json={**payload, **bad}, headers=auth_headers).status_code == 422
    assert not writes
    assert client.post(url, json=payload, headers=auth_headers).status_code == 200
    assert writes == [(actor["tenant_id"], actor["id"], "v1", actions[1:])]
    monkeypatch.setattr(runtime_cache, "get_query_result", lambda key: {"expires": 0})
    assert client.post(url, json=payload, headers=auth_headers).status_code == 409
    assert len(writes) == 1


def test_dedup_discards_preview_if_graph_changed_during_inference(client, auth_headers, monkeypatch):
    from graph_builder import GraphQuerier

    versions = iter(("one", "two"))
    monkeypatch.setattr(GraphQuerier, "revision", lambda self, t: next(versions))
    monkeypatch.setattr(GraphQuerier, "auto_resolve_duplicates", lambda self, **kw: {"proposals": []})
    assert client.post("/graph/dedup/preview", headers=auth_headers).status_code == 409
