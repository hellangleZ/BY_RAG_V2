"""Main server end-to-end scenarios #01–#09 (auth, routes, corpus, query/SSE, cache)."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote

from mock_upstreams import MockUpstreamServer, default_extract
from parity_common import (
    AUTH_SECRET, DEFAULT_PASSWORD, PYTHON_44_ROUTES, Client, HttpResp, ScenarioRunner,
    ServerProcess, SkippedTest, assert_no_secrets_in_text, assert_route_exists,
    build_docx_bytes, build_pdf_bytes, hs256_verify_jwt, make_jwt_hs256, parse_sse,
    register_and_login,
)


def run_main_scenarios(
    runner: ScenarioRunner,
    client: Client,
    mock: MockUpstreamServer,
    tmp_dir: Path,
    server: ServerProcess,
    bin_path: Path,
    worker_bin_path: Path,
    redis_url: Optional[str],
) -> None:
    st = mock.upstream_state

    def scenario_01_health_and_static() -> None:
        h = client.get("/api/health")
        assert h.status == 200 and h.json().get("status") == "ok", f"/api/health: {h.status} {h.text()}"
        idx = client.get("/")
        assert idx.status == 200 and "BY_RAG_V2" in idx.text(), f"GET / failed: {idx.status}"
        assert "html" in idx.headers.get("content-type", "").lower(), f"GET / content-type: {idx.headers.get('content-type')}"

        js = client.get("/static/app.js")
        assert js.status == 200 and len(js.text()) > 1000, f"/static/app.js failed: {js.status}"
        css = client.get("/static/styles.css")
        assert css.status == 200 and "{" in css.text(), f"/static/styles.css failed: {css.status}"

        assert client.get("/metrics").status == 200
        mj = client.get("/api/metrics")
        assert mj.status == 200 and isinstance(mj.json(), dict), f"/api/metrics failed: {mj.status}"

    runner.run("Web console root, static assets, health & metrics public", scenario_01_health_and_static)

    # Shared tenant users for subsequent scenarios (persisted across scenario calls)
    shared = runner.shared

    def scenario_02_auth_full() -> None:
        # register ignores client tenant_id
        _, owner_tok = register_and_login(client, "owner_auth", DEFAULT_PASSWORD, tenant_name="Owner Team")
        owner_tid = client.get("/api/me", token=owner_tok).json()["tenant_id"]
        assert re.fullmatch(r"[0-9a-f]{32}", owner_tid), f"tenant_id must be 32-hex, got {owner_tid}"

        intruder = client.post("/api/auth/register", {
            "username": "intruder_auth", "password": DEFAULT_PASSWORD, "tenant_id": owner_tid,
        })
        assert intruder.status == 201, f"intruder register failed: {intruder.status} {intruder.text()}"
        assert intruder.json()["tenant_id"] != owner_tid, "public register must ignore client tenant_id and create new tenant"

        # duplicate username → 400 "already exists"
        dup = client.post("/api/auth/register", {"username": "owner_auth", "password": DEFAULT_PASSWORD})
        assert dup.status == 400 and "already exists" in dup.detail(), f"duplicate register: {dup.status} {dup.detail()}"
        # Exact test_api.py::test_register_duplicate_username: weak password on existing username still reports "already exists"
        # because auth.create_user checks username uniqueness BEFORE hash_password/password strength (auth.py L274-278).
        dup_weak_pw = client.post("/api/auth/register", {"username": "owner_auth", "password": "x2yzzz"})
        assert dup_weak_pw.status == 400 and "already exists" in dup_weak_pw.detail(), (
            f"duplicate username with weak password must report 'already exists' (username check before password strength, auth.py L274-278): {dup_weak_pw.status} {dup_weak_pw.detail()}"
        )

        # weak passwords → 400 with strength messages
        weak_cases = [
            ("Short1", "at least 8 characters"),
            ("lowercase1", "uppercase"),
            ("UPPERCASE1", "lowercase"),
            ("NoDigitHere", "digit"),
        ]
        for i, (pw, needle) in enumerate(weak_cases):
            wr = client.post("/api/auth/register", {"username": f"weakuser{i}", "password": pw})
            assert wr.status == 400 and needle in wr.detail(), f"weak pw {pw}: expected 400 containing '{needle}', got {wr.status} {wr.detail()}"

        # invalid usernames → 400
        for bad_name in ("ab", "has space"):
            ur = client.post("/api/auth/register", {"username": bad_name, "password": DEFAULT_PASSWORD})
            assert ur.status == 400, f"invalid username {bad_name}: {ur.status}"

        # wrong password → 401 + WWW-Authenticate: Bearer
        wrong = client.post_form("/api/auth/token", {"username": "owner_auth", "password": "WrongPass1"})
        assert wrong.status == 401 and "bearer" in wrong.headers.get("www-authenticate", "").lower(), f"wrong pw login: {wrong.status} {wrong.headers}"

        # Unauthenticated /api/me → 401 + WWW-Authenticate: Bearer
        no_tok = client.get("/api/me")
        assert no_tok.status == 401 and "bearer" in no_tok.headers.get("www-authenticate", "").lower(), f"no token /api/me: {no_tok.status}"

        # Invalid / tampered JWT → 401
        assert client.get("/api/me", token="garbage.token.here").status == 401
        forged = make_jwt_hs256({"sub": "owner_auth", "exp": int(time.time()) + 3600}, "wrong-secret-completely-different-32byte")
        assert client.get("/api/me", token=forged).status == 401

        # Expired JWT (even validly signed with AUTH_SECRET_KEY) → 401
        expired = make_jwt_hs256({"sub": "owner_auth", "tenant_id": owner_tid, "exp": int(time.time()) - 60}, AUTH_SECRET)
        assert client.get("/api/me", token=expired).status == 401

        # Externally-signed JWT with AUTH_SECRET_KEY must be accepted (proves AUTH_SECRET_KEY is the signing key)
        ext = make_jwt_hs256({"sub": "owner_auth", "tenant_id": owner_tid, "exp": int(time.time()) + 3600}, AUTH_SECRET)
        ext_me = client.get("/api/me", token=ext)
        assert ext_me.status == 200 and ext_me.json()["username"] == "owner_auth", f"AUTH_SECRET_KEY signed JWT rejected: {ext_me.status} {ext_me.text()}"
        claims = hs256_verify_jwt(ext, AUTH_SECRET)
        assert claims["sub"] == "owner_auth"

        # Tenant users: add member, list scoped users, cross-tenant isolation
        add_u = client.post("/api/tenant/users", {"username": "teammate_auth", "password": DEFAULT_PASSWORD}, token=owner_tok)
        assert add_u.status == 201 and add_u.json()["tenant_id"] == owner_tid, f"add tenant user: {add_u.status} {add_u.text()}"
        mate_login = client.post_form("/api/auth/token", {"username": "teammate_auth", "password": DEFAULT_PASSWORD})
        assert mate_login.status == 200
        mate_tok = mate_login.json()["access_token"]
        assert client.get("/api/me", token=mate_tok).json()["tenant_id"] == owner_tid

        ul = client.get("/api/tenant/users", token=owner_tok)
        assert ul.status == 200, f"list tenant users: {ul.status} {ul.text()}"
        unames = [u["username"] for u in ul.json()["users"]]
        assert unames == ["owner_auth", "teammate_auth"], f"tenant users order/content mismatch: {unames}"
        assert ul.json()["tenant_name"] == "Owner Team"

        _, other_tok = register_and_login(client, "other_tenant_auth", DEFAULT_PASSWORD)
        ol = client.get("/api/tenant/users", token=other_tok).json()
        assert [u["username"] for u in ol["users"]] == ["other_tenant_auth"], f"cross-tenant user leak: {ol}"
        assert ol["tenant_id"] != owner_tid

        # Inactive user in SQLite: login → 401 and existing JWT → 403 "Inactive user"
        add_inact = client.post("/api/auth/register", {"username": "inactive_user", "password": DEFAULT_PASSWORD})
        assert add_inact.status == 201
        # Get a token BEFORE deactivation using form login (works while active)
        inact_tok = client.post_form("/api/auth/token", {"username": "inactive_user", "password": DEFAULT_PASSWORD}).json()["access_token"]
        db_path = Path(server.build_env()["AUTH_DB_PATH"])
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("UPDATE users SET is_active = 0 WHERE username = ?", ("inactive_user",))
            conn.commit()
        inact_login = client.post_form("/api/auth/token", {"username": "inactive_user", "password": DEFAULT_PASSWORD})
        assert inact_login.status == 401, f"inactive login must be 401, got {inact_login.status}"
        inact_me = client.get("/api/me", token=inact_tok)
        assert inact_me.status == 403 and inact_me.detail() == "Inactive user", f"inactive /api/me must be 403 'Inactive user', got {inact_me.status} {inact_me.text()}"

        shared["owner_tid"] = owner_tid
        shared["owner_tok"] = owner_tok

    runner.run("Auth & tenants: form login, AUTH_SECRET_KEY, tenant isolation, inactive user", scenario_02_auth_full)

    def scenario_03_all_44_routes_and_auth_matrix() -> None:
        assert len(PYTHON_44_ROUTES) == 44
        tok = shared.get("owner_tok")
        for method, path, is_public in PYTHON_44_ROUTES:
            u = client.req(method, path, raw_body=b"{}" if method in ("POST", "PUT") else None, content_type="application/json" if method in ("POST", "PUT") else None)
            if is_public:
                # /api/auth/token is public (no Bearer needed), but returns 401 with detail
                # "Incorrect username or password" when credentials are missing/wrong — distinguish from middleware Bearer 401 ("Could not validate credentials").
                is_token_cred_error = (path == "/api/auth/token" and "Incorrect username or password" in u.detail())
                assert u.status != 401 or is_token_cred_error, f"public route {method} {path} returned 401 (Bearer required!): {u.text()}"
                assert u.status != 404, f"public route {method} {path} returned 404: {u.text()}"
            else:
                assert u.status == 401, f"protected route {method} {path} without Bearer must return 401, got {u.status} {u.text()}"
            assert_route_exists(method, path, u)

            a = client.req(method, path, token=tok, raw_body=b"{}" if method in ("POST", "PUT") else None, content_type="application/json" if method in ("POST", "PUT") else None)
            assert a.status != 405 and a.status != 501, f"route {method} {path} not mounted or stubbed with auth: {a.status} {a.text()}"
            assert_route_exists(method, path, a)

        # Job nonexistent returns exact Python 404 detail
        j404 = client.get("/api/jobs/does_not_exist_123", token=tok)
        assert j404.status == 404 and j404.json().get("detail") == "Job not found.", f"job 404 contract: {j404.status} {j404.text()}"

        # Unknown ontology preset → 400 not 404
        up = client.post("/graph/ontology/presets/nonexistent_preset_abc", {}, token=tok)
        assert up.status == 400, f"unknown preset must be 400: {up.status} {up.text()}"

    runner.run("All 44 Python routes exist and enforce Python's exact auth matrix", scenario_03_all_44_routes_and_auth_matrix)

    def scenario_04_ssrf_protection() -> None:
        _, tok = register_and_login(client, "ssrf_user", DEFAULT_PASSWORD)
        for url in (
            "ftp://example.com/file.txt",
            "http://127.0.0.1:8000/secret",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/",
            "http://192.168.0.1/",
            "file:///etc/passwd",
        ):
            r = client.post("/api/build-url", {"url": url}, token=tok)
            assert r.status == 400, f"SSRF URL {url} must be rejected with 400, got {r.status} {r.text()}"
        # bad chunk_sizes on build-url → 422
        bc = client.post("/api/build-url", {"url": "http://example.com/", "chunk_sizes": "0,abc"}, token=tok)
        assert bc.status == 422, f"invalid chunk_sizes on /api/build-url must be 422, got {bc.status}"

    runner.run("URL ingest SSRF protection blocks private/loopback/link-local/non-http URLs (400)", scenario_04_ssrf_protection)

    def scenario_05_url_public_fetch_optional() -> str:
        _, tok = register_and_login(client, "url_pub_user", DEFAULT_PASSWORD)
        try:
            r = client.post("/api/build-url", {"url": "https://example.com/", "chunk_sizes": "1000", "use_bm25": True}, token=tok, timeout=20.0)
        except Exception as e:  # noqa: BLE001
            raise SkippedTest(f"external network unavailable for example.com fetch: {e}")
        if r.status in (400, 502, 503, 504):
            raise SkippedTest(f"outbound internet fetch to https://example.com/ unavailable (HTTP {r.status}): {r.detail()[:160]}")
        assert r.status == 200, f"public URL build should return 200, got {r.status} {r.text()}"
        return "external https://example.com fetched and ingested"

    runner.run("Public URL ingest (optional external network)", scenario_05_url_public_fetch_optional)

    def scenario_06_corpus_upload_formats_and_validation() -> None:
        _, tok = register_and_login(client, "corpus_user", DEFAULT_PASSWORD)
        shared["corpus_tok"] = tok

        # Fresh tenant query before build → 400 "Missing required files"
        q0 = client.post("/api/query", {"question": "anything before build"}, token=tok)
        assert q0.status == 400 and "Missing required files" in q0.detail(), f"query before build must be 400 Missing required files: {q0.status} {q0.detail()}"

        # Consistency on fresh tenant → contains "does not exist" and no "/tenant_data/"
        cons0 = client.get("/api/consistency", token=tok)
        assert cons0.status == 200
        rep = cons0.json().get("core_logic_report") or []
        assert isinstance(rep, list) and any("does not exist" in line for line in rep), f"consistency report: {rep}"
        assert all("/tenant_data/" not in line for line in rep), f"consistency leaked internal path: {rep}"

        # Build validation errors
        def mp(fields: Dict[str, str], files: List[Tuple[str, str, bytes, str]]) -> HttpResp:
            return client.multipart("POST", "/api/build", tok, fields, files)

        r_exe = mp({"chunk_sizes": "500"}, [("files", "evil.exe", b"MZ", "application/octet-stream")])
        assert r_exe.status == 422, f".exe must be 422: {r_exe.status} {r_exe.text()}"

        r_dup = mp({"chunk_sizes": "100"}, [
            ("files", "dup.txt", b"aaa", "text/plain"),
            ("files", "dup.txt", b"bbb", "text/plain"),
        ])
        assert r_dup.status == 422 and ("Duplicate filename" in r_dup.detail() or "duplicate" in r_dup.detail().lower()), f"duplicate filename in one upload must be 422: {r_dup.status} {r_dup.text()}"

        for cs in ("0", "abc"):
            r_cs = mp({"chunk_sizes": cs}, [("files", "ok.txt", b"hello", "text/plain")])
            assert r_cs.status == 422, f"chunk_sizes={cs!r} must be 422, got {r_cs.status} {r_cs.text()}"

        # Valid files: txt, md, GBK .TXT, UTF-8-BOM flexible CSV, id,text CSV, docx, pdf
        gbk_text = "中文GBK编码测试。第二句内容在这里！"
        gbk_bytes = gbk_text.encode("gbk")
        csv_bom = ("﻿title,content\nIntro,Hello from flexible CSV\nRow2,Another flexible cell value\n").encode("utf-8")
        csv_idtext = b"id,text\nrow_id_001,Explicit text column from CSV\n"
        docx_bytes = build_docx_bytes(["第一章 系统架构总览", "BY_RAG_V2 支持混合检索与本体知识图谱。"], [("模块", "职责")])
        pdf_bytes = build_pdf_bytes(["PDFParityHello world", "PDFParityHello second line"])

        files = [
            ("files", "notes_plain.txt", "Bananas are yellow and sweet tropical fruits.".encode("utf-8"), "text/plain"),
            ("files", "guide.md", "# Heading\nMarkdown content about build pipelines.".encode("utf-8"), "text/markdown"),
            ("files", "NOTES.TXT", gbk_bytes, "text/plain"),
            ("files", "table.CSV", csv_bom, "text/csv"),
            ("files", "idtable.csv", csv_idtext, "text/csv"),
            ("files", "spec.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main"),
            ("files", "paper.pdf", pdf_bytes, "application/pdf"),
        ]
        b = mp({"chunk_sizes": "500", "use_bm25": "true"}, files)
        assert b.status == 200, f"valid multi-format upload failed: {b.status} {b.text()}"
        bj = b.json()
        assert "success" in str(bj.get("status", "")).lower(), f"build status must contain 'success': {bj}"
        detail = bj.get("detail") or {}
        assert detail.get("total_documents", 0) > 0, f"total_documents > 0 expected: {detail}"

        # Corpus stats shape
        stats = client.get("/api/corpus/stats", token=tok)
        assert stats.status == 200
        sj = stats.json()
        for k in ("tenant_id", "ready", "files", "file_count", "total_chunks", "total_questions", "bm25_available", "sample_questions"):
            assert k in sj, f"CorpusStats missing '{k}': {sj}"
        assert sj["ready"] is True and sj["file_count"] >= 7 and sj["bm25_available"] is True, f"stats after upload: {sj}"
        assert sj["total_chunks"] > 0, f"total_chunks > 0: {sj}"

        # Questions list populated by question generation
        qs = client.get("/api/questions?limit=20", token=tok)
        assert qs.status == 200
        qj = qs.json()
        assert isinstance(qj.get("questions"), list) and qj.get("total", 0) >= len(qj["questions"]), f"/api/questions shape: {qj}"

        # Verify docx table "模块 | 职责", PDF text "PDFParityHello", GBK and flexible CSV were actually extracted:
        # Check Qdrant stored payloads or embedded input strings in mock.
        with st.lock:
            doc_texts = []
            for coll, pts in st.qdrant_collections.items():
                for p in pts.values():
                    txt = p.get("payload", {}).get("text")
                    if isinstance(txt, str):
                        doc_texts.append(txt)
        joined_embed = "\n".join(st.emb_inputs + doc_texts)
        # Limit to after corpus build (note prompts also embed strings; check Qdrant payloads if present, else embedding inputs)
        corpus_corpus_text = "\n".join(doc_texts) if doc_texts else joined_embed
        assert "模块 | 职责" in corpus_corpus_text or any("模块" in d and "职责" in d and " | " in d for d in doc_texts), f"docx table '模块 | 职责' not found in indexed texts. sample={doc_texts[:5]}"
        assert any("系统架构总览" in d for d in (doc_texts or st.emb_inputs)), "docx paragraph '系统架构总览' missing"
        assert any("PDFParityHello" in d for d in (doc_texts or st.emb_inputs)), "PDF text PDFParityHello missing"
        assert any("Hello from flexible CSV" in d and "title: Intro" in d for d in (doc_texts or st.emb_inputs)), "flexible CSV formatted text missing"
        assert any("Explicit text column from CSV" in d for d in (doc_texts or st.emb_inputs)), "id,text CSV text missing"
        assert any("中文GBK编码测试" in d for d in (doc_texts or st.emb_inputs)), f"GBK text not cleanly decoded (mojibake?); sample={doc_texts[:8]}"

        # Query for docx content & GBK content retrievable
        for query in ("PDFParityHello", "Hello from flexible CSV", "中文GBK编码测试"):
            qr = client.post("/api/query", {"question": query, "use_bm25": True}, token=tok)
            assert qr.status == 200, f"query '{query}' failed: {qr.status} {qr.text()}"
            docs = qr.json().get("source_documents") or []
            assert isinstance(docs, list) and len(docs) > 0, f"no source_documents for '{query}': {qr.text()}"

        shared["corpus_files_before_inc"] = list(sj["files"])

    runner.run("Corpus lifecycle: txt/md/GBK/BOM-CSV/DOCX/PDF extraction & build validation", scenario_06_corpus_upload_formats_and_validation)

    def scenario_07_incremental_and_dedup_hash() -> None:
        # Self-contained: build a fresh tenant's initial corpus so #07 does not cascade from #06.
        _, tok = register_and_login(client, "inc_indep_user", DEFAULT_PASSWORD)
        orig_text = "Bananas are yellow and sweet tropical fruits.".encode("utf-8")
        b0 = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "notes_plain.txt", orig_text, "text/plain")
        ])
        assert b0.status == 200, f"initial build for incremental test failed: {b0.status} {b0.text()}"
        dup = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "notes_plain.txt", orig_text, "text/plain")
        ])
        # Python core_logic returns {"status": "No new documents to process."} (no "error" key),
        # so api.py's `if result.get("error")` branch is not entered -> HTTP 200.
        assert dup.status == 200, f"identical re-upload must return 200 (Python status='No new documents to process.'), got {dup.status} {dup.text()}"
        assert "No new documents" in str(dup.json().get("status", "")), f"top-level status must be 'No new documents to process.' (Python BuildResponse.status): {dup.text()}"

        stats = client.get("/api/corpus/stats", token=tok).json()
        assert "notes_plain.txt" in stats["files"], f"duplicate upload must not delete stored doc: {stats}"

        # New file upload → incremental=True and total_documents grows
        prev_chunks = stats["total_chunks"]
        with st.lock:
            prev_emb_items = st.emb_total_items
        inc = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "incremental_new.txt", b"ZebraUniqueToken gallops across the savanna.", "text/plain")
        ])
        assert inc.status == 200, f"incremental upload failed: {inc.status} {inc.text()}"
        idet = inc.json()["detail"]
        assert idet.get("incremental") is True, f"second distinct upload must use incremental=True: {idet}"
        assert idet.get("total_documents", 0) > prev_chunks, f"total_documents must grow: prev={prev_chunks} now={idet}"
        with st.lock:
            delta_emb = st.emb_total_items - prev_emb_items
        assert 1 <= delta_emb <= 8, f"incremental build must embed only new chunks/questions (not re-embed entire corpus); embedded {delta_emb} items"

        # Same filename, DIFFERENT content → `<stem>_<hash8>` disambiguation, original preserved
        s2 = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "notes_plain.txt", b"Completely different content for same filename!", "text/plain")
        ])
        assert s2.status == 200, f"same-name different content failed: {s2.status} {s2.text()}"
        files_after = client.get("/api/corpus/stats", token=tok).json()["files"]
        hash_files = [f for f in files_after if f.startswith("notes_plain_") and f.endswith(".txt")]
        assert hash_files, f"expected <stem>_<hash8>.txt disambiguation file in {files_after}"

    runner.run("Incremental build: hash-skip duplicates, incremental=True, <stem>_<hash8> disambiguation", scenario_07_incremental_and_dedup_hash)

    def scenario_08_query_options_and_sse() -> None:
        _, tok = register_and_login(client, "query_user", DEFAULT_PASSWORD)
        txt = ("白嘉轩共有三个儿子，分别是白孝文、白孝武、白孝义。白嘉轩是白鹿村的族长。"
               "QuantumPrefixToken astronomy stars telescope orbit explanation.")
        b = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "qdocs.txt", txt.encode("utf-8"), "text/plain")
        ])
        assert b.status == 200, f"query tenant build failed: {b.status} {b.text()}"

        # Query validation bounds
        assert client.post("/api/query", {"question": "hi", "top_k": 0}, token=tok).status == 422
        assert client.post("/api/query", {"question": "hi", "top_k": 21}, token=tok).status == 422
        assert client.post("/api/query", {"question": "   "}, token=tok).status == 422
        assert client.post("/api/query", {"not_question": "x"}, token=tok).status == 422
        assert client.post("/api/query", {"question": "x" * 4001}, token=tok).status == 422

        # Default query (use_bm25 default False)
        q_def = client.post("/api/query", {"question": "白嘉轩有几个儿子？"}, token=tok)
        assert q_def.status == 200, f"default query failed: {q_def.status} {q_def.text()}"
        qdj = q_def.json()
        for k in ("answer", "source_documents"):
            assert k in qdj, f"QueryResponse missing {k}: {qdj}"
        assert isinstance(qdj["answer"], str) and qdj["answer"], "answer must be non-empty string"
        for d in qdj["source_documents"]:
            assert "text" in d and ("id" in d or "doc_id" in d), f"DocumentSource missing id/text: {d}"

        # Bilingual BM25 + Q2Q with use_bm25=True
        q_bm = client.post("/api/query", {"question": "白嘉轩有几个儿子？", "use_bm25": True, "top_k": 3}, token=tok)
        assert q_bm.status == 200 and len(q_bm.json().get("source_documents") or []) > 0, f"BM25 query failed: {q_bm.text()}"

        # vectorizer_params accepted (NOT 422) and query_prefix applied to query embedding
        with st.lock:
            emb_before = len(st.emb_inputs)
        q_vp = client.post("/api/query", {
            "question": "QuantumPrefixToken",
            "vectorizer_params": {"model_type": "openai_compatible", "query_prefix": "Query: ", "embedding_model": "mock-emb"},
            "use_bm25": False,
        }, token=tok)
        assert q_vp.status == 200, f"vectorizer_params must be accepted (200 not 422): {q_vp.status} {q_vp.text()}"
        with st.lock:
            new_emb = st.emb_inputs[emb_before:]
        assert any(s.startswith("Query: ") and "QuantumPrefixToken" in s for s in new_emb), f"query_prefix 'Query: ' must be applied to query embedding input; got {new_emb}"

        # auto_route=true calls Decision
        with st.lock:
            st.decide_scenario["need_graph"] = "no"
            st.decide_scenario["need_bm25"] = "yes"
            st.decide_scenario["need_rerank"] = "yes"
            dec_before = len(st.decide_calls)
        q_ar = client.post("/api/query", {"question": "白嘉轩有几个儿子？", "auto_route": True}, token=tok)
        assert q_ar.status == 200, f"auto_route query failed: {q_ar.status} {q_ar.text()}"
        with st.lock:
            assert len(st.decide_calls) > dec_before, "auto_route=true must call Decision API"
        assert q_ar.json().get("routing_decision") is not None, f"routing_decision must be populated on auto_route=true: {q_ar.text()}"

        # use_rerank=true calls reranker
        with st.lock:
            rr_before = len(st.rerank_calls)
        q_rr = client.post("/api/query", {"question": "QuantumPrefixToken", "use_bm25": True, "use_rerank": True}, token=tok)
        assert q_rr.status == 200, f"rerank query failed: {q_rr.text()}"
        with st.lock:
            assert len(st.rerank_calls) > rr_before, "use_rerank=true must call /v1/rerank"

        # check_groundedness=true calls Decision groundedness
        with st.lock:
            st.decide_scenario["groundedness"] = "grounded"
            dec_g_before = len(st.decide_calls)
        q_cg = client.post("/api/query", {"question": "QuantumPrefixToken", "use_bm25": True, "check_groundedness": True}, token=tok)
        assert q_cg.status == 200
        with st.lock:
            assert len(st.decide_calls) > dec_g_before, "check_groundedness=true must call Decision API"
        g = q_cg.json().get("groundedness")
        assert isinstance(g, dict) and g.get("verdict") == "grounded", f"groundedness verdict expected: {g}"

        # Query cache: repeated identical query is cache_hit=true (when cache enabled)
        q1 = client.post("/api/query", {"question": "白嘉轩有几个儿子？", "use_bm25": True, "top_k": 4}, token=tok)
        q2 = client.post("/api/query", {"question": "白嘉轩有几个儿子？", "use_bm25": True, "top_k": 4}, token=tok)
        assert q1.status == 200 and q2.status == 200
        if q2.json().get("cache_hit") is not True:
            # Try without DISABLE_QUERY_CACHE issues: report as parity failure (cache enabled via QUERY_CACHE_TTL_SECS=300).
            raise AssertionError(f"repeated identical query with QUERY_CACHE_TTL_SECS=300 must return cache_hit=true: q1={q1.json().get('cache_hit')} q2={q2.json().get('cache_hit')}")

        # No relevant documents found on built tenant with non-matching terms → 200 "No relevant documents found for your query."
        # Use use_bm25=true + random CJK-free tokens that cannot overlap any indexed text.
        q_none = client.post("/api/query", {"question": "ZephyrQuasarUnmatchedTermXyzQqq", "use_bm25": True, "use_rerank": False}, token=tok)
        assert q_none.status == 200, f"no-results query on built tenant must return 200, got {q_none.status} {q_none.text()}"
        # Note: vector search may still return weak hits; if source_documents is empty, assert exact message.
        if not (q_none.json().get("source_documents") or []):
            assert q_none.json().get("answer") == "No relevant documents found for your query.", f"exact no-results message expected: {q_none.text()}"

        # SSE streaming
        sr = client.post("/api/query/stream", {"question": "白嘉轩有几个儿子？", "use_bm25": True}, token=tok)
        assert sr.status == 200, f"SSE status: {sr.status} {sr.text()}"
        ct = sr.headers.get("content-type", "")
        assert "text/event-stream" in ct, f"SSE content-type must be text/event-stream, got {ct}"
        assert sr.headers.get("cache-control", "") == "no-cache", f"SSE Cache-Control must be no-cache, got {sr.headers.get('cache-control')}"
        body = sr.text()
        assert "event: meta" in body and "event: delta" in body and "event: done" in body, f"SSE missing required event types: {body}"
        evs = parse_sse(body)
        names = [e[0] for e in evs]
        assert names[0] == "meta", f"SSE first event must be meta, got {names}"
        assert "delta" in names and names[-1] == "done", f"SSE event order meta->delta*->done, got {names}"
        done_data = evs[-1][1]
        assert "latency_ms" in done_data, f"SSE done event must carry latency_ms: {done_data}"
        deltas_concat = "".join(str(d.get("content", "")) for ev_name, d in evs if ev_name == "delta" and isinstance(d, dict))
        assert deltas_concat, "SSE deltas must concatenate to non-empty content"
        assert done_data.get("answer") == deltas_concat, f"SSE done.answer must equal concatenated deltas: done={done_data.get('answer')!r} deltas={deltas_concat!r}"

    runner.run("Query flags, top_k/blank bounds, vectorizer_params/query_prefix, routing/rerank/groundedness, cache & SSE", scenario_08_query_options_and_sse)

    def scenario_09_cache_invalidation_and_corpus_clear() -> None:
        _, tok = register_and_login(client, "cache_clear_user", DEFAULT_PASSWORD)
        b1 = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "c1.txt", b"CacheInvalidateToken original document.", "text/plain")
        ])
        assert b1.status == 200
        qa = client.post("/api/query", {"question": "CacheInvalidateToken", "use_bm25": True}, token=tok)
        qb = client.post("/api/query", {"question": "CacheInvalidateToken", "use_bm25": True}, token=tok)
        assert qa.status == 200 and qb.json().get("cache_hit") is True, "cache primed for invalidation test"

        # New build bumps corpus version → invalidates previous query cache entry
        b2 = client.multipart("POST", "/api/build", tok, {"chunk_sizes": "500", "use_bm25": "true"}, [
            ("files", "c2.txt", b"CacheInvalidateToken second document added.", "text/plain")
        ])
        assert b2.status == 200, f"second build failed: {b2.text()}"
        qc = client.post("/api/query", {"question": "CacheInvalidateToken", "use_bm25": True}, token=tok)
        assert qc.status == 200 and qc.json().get("cache_hit") is not True, f"cache must be invalidated after new build: {qc.text()}"

        # Prime cache and clear corpus
        client.post("/api/query", {"question": "CacheInvalidateToken", "use_bm25": True}, token=tok)
        cl = client.delete("/api/corpus", token=tok)
        assert cl.status == 200 and cl.json().get("cleared") is True, f"DELETE /api/corpus cleared=true expected: {cl.text()}"
        cl2 = client.delete("/api/corpus", token=tok)
        assert cl2.status == 200 and cl2.json().get("cleared") is False, f"second DELETE /api/corpus cleared=false expected: {cl2.text()}"
        st_after = client.get("/api/corpus/stats", token=tok).json()
        assert st_after["ready"] is False and st_after["file_count"] == 0 and st_after["total_chunks"] == 0, f"stats after clear: {st_after}"
        q_after = client.post("/api/query", {"question": "CacheInvalidateToken", "use_bm25": True}, token=tok)
        assert q_after.json().get("cache_hit") is not True, "must not serve cached answer after corpus clear"
        assert q_after.status == 400 and "Missing required files" in q_after.detail(), f"after clear query must be 400 Missing required files: {q_after.status} {q_after.detail()}"

    runner.run("Cache invalidation on build & DELETE /api/corpus (cleared true then false)", scenario_09_cache_invalidation_and_corpus_clear)


