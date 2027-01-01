# Original Python BY_RAG Parity — Out-of-Process Black-Box Acceptance Suite

This directory contains the out-of-process black-box acceptance script for verifying
that the Rust `byrag-rag-server` binary (and `byrag-worker` in Redis cluster mode)
achieves functional parity with the original Python FastAPI BY_RAG service
(`api.py`, `auth.py`, `core_logic.py`, `data_loader.py`, `graph_builder.py`,
`ontology.py`, `job_queue.py`, `runtime_cache.py`).

The companion **in-process** Rust HTTP black-box suite lives at:
- `rust/byrag-rag/tests/original_parity.rs`
- `rust/byrag-rag/tests/original_parity/*.rs`

## Files

| File | Purpose |
|---|---|
| `run_original_parity.py` | Entry point: spawns the real `byrag-rag-server` binary against stateful mock upstreams and orchestrates all 17 numbered scenario suites. Pure stdlib. |
| `parity_common.py` | Shared HTTP client, pure-stdlib `.docx`/`.pdf` builders, JWT helpers, process lifecycle management, SSE parser and scenario runner. |
| `scenarios_core.py` | Scenarios #01–#09 (health/static, auth/tenants, 44-route auth matrix, SSRF, corpus formats, incremental build, query/SSE, cache invalidation). |
| `scenarios_domain.py` | Scenarios #10–#14 (ontology, graph lifecycle, dedup/migration/deletes, async jobs & cluster status). |
| `scenarios_extra.py` | Scenarios #15–#17 (rate limit 429, Neo4j offline fallback, Redis distributed cross-process jobs with `byrag-worker`). |
| `mock_upstreams.py` | Stateful stdlib `ThreadingHTTPServer` implementing OpenAI `/v1/embeddings`, `/v1/responses` (+SSE), `/v1/chat/completions` (+SSE), `/v1/rerank` and `/decide`. |
| `mock_qdrant.py` / `mock_cypher.py` | Stateful Qdrant REST (`must`/`must_not` filter, search, scroll, delete) and stateful Neo4j property-graph Cypher engine used by `mock_upstreams.py`. |
| `fake_redis.py` | Pure stdlib RESP2 Redis server (`PING`, `SET`/`SETEX`/`EX`/`PX`/`NX`/`XX`, `GET`, `DEL`, `INCR`, `LPUSH`, `LRANGE`, `LTRIM`, `LREM`, `BRPOP` with blocking wait, `EXISTS`, `KEYS`, `SCAN`, hashes, etc.). Lets Redis-mode job queues run hermetically without installing `redis-server`. |
| `test_harness_self.py` | Self-tests for the harness itself (fake Redis RESP wire + FIFO + concurrency, `.docx`/`.pdf` pure-stdlib builders, mock upstream stateful roundtrips). |

## Prerequisites

- Python 3.9+ (uses **only** the standard library — `httpx`, `pypdf`, `python-docx`, `redis` are **not** needed).
- Built Rust binaries:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build -p byrag-rag --bins
```

## Running

From the repository root (note `.cargo/config.toml` puts build artifacts in `rust/target`):

```sh
# Default run: spawns server + fake Redis + byrag-worker automatically
python3 scripts/original_parity/run_original_parity.py

# Explicit binary paths
python3 scripts/original_parity/run_original_parity.py \
  --bin rust/target/debug/byrag-rag-server \
  --worker-bin rust/target/debug/byrag-worker

# Use an external Redis instead of the in-process fake Redis
python3 scripts/original_parity/run_original_parity.py --redis-url redis://127.0.0.1:6379/0

# Skip Redis scenario entirely
python3 scripts/original_parity/run_original_parity.py --skip-redis
```

### Exit codes and output

- Prints `[PASS]` / `[FAIL]` / `[SKIP]` for each numbered scenario with elapsed time.
- Prints a summary line `ORIGINAL PARITY SUMMARY: total=... passed=... failed=... skipped=...` and lists all failed scenarios.
- Exits with **0** only when **zero** scenarios fail (`SKIP` on optional external-internet URL fetch does not fail the run).
- Always terminates spawned `byrag-rag-server` and `byrag-worker` processes and removes its temporary directories in `finally` blocks.

### What the scenarios cover

1. Public web console (`GET /`, `/static/app.js`, `/static/styles.css`), `/api/health`, `/metrics`, `/api/metrics`.
2. Auth & tenants: OAuth2 `application/x-www-form-urlencoded` login (`token_type == "bearer"`), `AUTH_SECRET_KEY` HS256 verification, register ignoring client `tenant_id`, duplicate 400 `"already exists"`, weak-password 400 messages, invalid username 400, wrong password 401 + `WWW-Authenticate: Bearer`, expired/tampered JWT 401, externally signed valid JWT 200, tenant members list & cross-tenant isolation, inactive user in SQLite (`login` → 401, `/api/me` → 403 `"Inactive user"`).
3. All **44** Python routes exist (no router-level 404, distinguished from handler-level JSON `{"detail": ...}` 404 like `"Job not found."` and 400 on unknown ontology presets) and enforce Python's exact auth matrix.
4. SSRF protection on `/api/build-url` (`ftp://`, `127.0.0.1`, `localhost`, `169.254.169.254`, `10.0.0.1`, `192.168.0.1`, `file://` → 400) and invalid `chunk_sizes` → 422.
5. Public URL fetch (`https://example.com/`) — **optional**; cleanly `SKIP`ped when external internet is unreachable, while SSRF rejection tests always run hermetically.
6. Corpus lifecycle: `.txt`, `.md`, GBK `.TXT`, UTF-8-BOM flexible CSV (`title: Intro | content: ...`), `id,text` CSV, pure-Python `.docx` (paragraphs then `模块 | 职责` table rows), pure-Python `.pdf` (`PDFParityHello`); `.exe` → 422, duplicate filename in upload → 422, `chunk_sizes="0"`/`"abc"` → 422; query before build → 400 `"Missing required files"`; consistency report basenames only (`"does not exist"`, no `"/tenant_data/"`); `/api/corpus/stats` fields; `/api/questions`.
7. Incremental build: identical re-upload skipped (`"No new documents"`) without deleting stored files; new file upload sets `incremental: true` and embeds only new chunks/questions; same filename with different content disambiguated to `<stem>_<hash8>.txt`.
8. Query & SSE: default flags, `use_bm25=true`, `vectorizer_params` rejected with 422 (PR #2 anti-SSRF guard; server `EMBEDDING_QUERY_PREFIX` still applied), `top_k` 0/21 → 422, blank/oversized question → 422, `auto_route` → Decision API, `use_rerank` → reranker, `check_groundedness` → Decision groundedness, `cache_hit` on repeated query, SSE `meta` → `delta`+ → `done` with `latency_ms`, `Content-Type: text/event-stream`, `Cache-Control: no-cache`.
9. Cache invalidation after new build and after `DELETE /api/corpus` (`cleared` true then false; subsequent query returns 400 missing files, not stale cache).
10. Ontology: default `general` (7 entity / 10 relation types), 4 presets, tenant isolation, preset apply `enterprise`/`literature`, invalid PUT → 422, unknown preset → 400, `suggest` (`<20` chars → 422; valid → `name`), normalization (`人物`→`Character`, `角色`→`Character`, `情人`→`SPOUSE_OR_LOVER`, `小娥`→`田小娥`), non-strict `"Constraint mismatch"` warnings, strict mode dropping domain/range violations, custom ontology prompt reaching `/graph/build`, `/graph/ontology/audit` keys.
11. Graph lifecycle: `/graph/build` full `GraphBuildResponse` fields and `<tenant_id>:...` source tag, `/graph/build-file` `.txt` & `.docx`, `/graph/search?keyword=...`, `/graph/entity/{name}/relations`, `/graph/entity/{name}/neighbors?depth=2`, `/graph/path?from_entity=...&to_entity=...`, `/graph/stats`, `/graph/data` (`entities`, `relations`, `node_count`, `edge_count`, `color_map`), `/graph/documents` (`source`, `entity_count`), query bound validations, error sanitization (`Reference:` present, `secret-host` absent).
12. Dedup `candidates` (`田小娥`/`小娥` `match_type="alias"`), `confirm` (Decision `same_entity`), `merge` (self → 422, nonexistent → 404, real merge updates stats and removes merged node), `migrate-legacy` (`group_id` + `RELATES_TO`), `DELETE /graph/documents/{source}`, `DELETE /graph` tenant isolation.
13. Async jobs (local): `/api/jobs/build` (`also_build_graph` true/false) and `/api/jobs/graph-build` → 202 → poll until `completed` with `progress == 100` and `result.corpus`; 16-hex `job_id` and full Python job record keys; cross-tenant 404; `/api/jobs` list scoping; `/api/cluster/status` keys (`node_id`, `node_role`, `models`, `cache`, `corpus_version`, `job_queue_backend`, `workers`, `vector_engine`, `neo4j`) and no secret leakage.
14. Job submit validation (`chunk_sizes="0"`, `.exe` → 422).
15. Rate limiting returning **429** in a separate server run without `DISABLE_RATE_LIMIT=1`.
16. Neo4j offline graceful fallback in a separate server run with unreachable Neo4j (`/graph/stats`, `/graph/data`, `/graph/documents`, `/graph/health` returning 200 with `neo4j_available: false`).
17. Redis distributed mode with in-process fake Redis: API reports `job_queue_backend == "redis"`, job pushed to `byrag:jobs:queue` and stored at `byrag:jobs:state:<job_id>`, standalone `byrag-worker` binary consumes via `BRPOP` and completes the job, API reads `completed` with `result.corpus`, worker heartbeats `byrag:workers:hb:*`, cross-tenant job isolation.

## Harness self-test

```sh
python3 scripts/original_parity/test_harness_self.py
```

---

## Mapping of all 76 original Python tests to Rust `original_parity` tests

The 4 Python files define **76 test functions** (`test_api.py` 36, `test_auth.py` 15, `test_core_logic.py` 13,
`test_unified_ontology_perf.py` 12). Python `@pytest.mark.parametrize` expands 3 functions into extra cases
(6 tenant_id cases, 4 bad_url cases); those parametrizations are expanded inside single Rust `#[tokio::test]`
loops matching the original function name (so all **76 original test function names map 1:1**, with Python
name in the function name or doc comment and exact name preserved as snake_case).

| # | Original Python file / test | Rust test (module::function) | Notes on observable mapping (Python-internal-only → HTTP / public API) |
|---|---|---|---|
| 1–36 | `test_api.py` (`test_health_is_public` … `test_graph_stats_graceful_fallback_when_neo4j_offline`) | `test_api::test_<same_name>` (all 36 exact names) | `test_query_success_passes_tenant` / `test_build_success` use real ingest→query over stateful mock Qdrant/LLM instead of `patch("api.handle_query_pipeline")`; `test_query_core_error_400` uses unbuilt tenant (→ 400 `"Missing required files"`); `test_query_core_error_500` & `test_query_error_increments_error_metric_once` inject LLM HTTP 500; `test_graph_endpoints_sanitize_errors` makes Neo4j return `"bolt://secret-host:7687 auth fail"` (expects 500, `"Reference:"` and no `secret-host` — see conflict #5 on 502 vs 500); `test_graph_stats_graceful_fallback_when_neo4j_offline` uses unconfigured/unreachable Neo4j (no Python `is_neo4j_reachable` monkeypatch needed). |
| 37 | `test_auth.py::test_password_hash_roundtrip` | `test_auth::test_password_hash_roundtrip` | `auth::hash_password` / `verify_password` (public Rust fns present on base) + `/api/auth/token` roundtrip |
| 38 | `test_auth.py::test_password_long_input_truncation` | `test_auth::test_password_long_input_truncation` | Two passwords sharing first 72 ASCII bytes both hash-verify and HTTP-login 200 |
| 39 | `test_auth.py::test_create_user_creates_unique_tenant` | `test_auth::test_create_user_creates_unique_tenant` | HTTP register 2 users → distinct 32-hex tenant ids + SQLite `tenants` row |
| 40 | `test_auth.py::test_create_user_join_existing_tenant` | `test_auth::test_create_user_join_existing_tenant` | HTTP `POST /api/tenant/users` + `AuthStore::create_in_tenant` (B1 public method) |
| 41 | `test_auth.py::test_create_user_duplicate_username` | `test_auth::test_create_user_duplicate_username` | HTTP 400 `"already exists"` + `AuthStore::register` Err |
| 42 | `test_auth.py::test_create_user_unknown_tenant` | `test_auth::test_create_user_unknown_tenant` | Public register ignores unknown `tenant_id`; `AuthStore::create_in_tenant(..., "does-not-exist")` → Err `"Unknown tenant_id"`, no user row created |
| 43 | `test_auth.py::test_create_user_invalid_username` | `test_auth::test_create_user_invalid_username` | HTTP register → 400 for `"ab"`, `"has space"`, etc. |
| 44 | `test_auth.py::test_password_strength_validation` | `test_auth::test_password_strength_validation` | HTTP register → 400 with exact messages (`"at least 8 characters"`, `"uppercase"`, `"lowercase"`, `"digit"`) |
| 45 | `test_auth.py::test_authenticate_user` | `test_auth::test_authenticate_user` | HTTP form login 200 / wrong pw 401 / ghost 401 + `AuthStore::login` |
| 46 | `test_auth.py::test_inactive_user_cannot_authenticate` | `test_auth::test_inactive_user_cannot_authenticate` | `rusqlite` `UPDATE users SET is_active=0` on `auth.db` → `login` 401 and `/api/me` **403 `"Inactive user"`** (Python `auth.get_current_user` line 362; Python's `test_api` didn't test inactive HTTP but `auth.py` specifies 403) |
| 47 | `test_auth.py::test_jwt_roundtrip` | `test_auth::test_jwt_roundtrip` | HS256 decode with `TEST_SECRET` verifies `sub`/`tenant_id`, `/api/me` 200 |
| 48 | `test_auth.py::test_jwt_expired` | `test_auth::test_jwt_expired` | Signed with `TEST_SECRET`, `exp = now - 60` → `/api/me` 401 |
| 49 | `test_auth.py::test_jwt_tampered` | `test_auth::test_jwt_tampered` | Appended garbage & wrong-secret signature → 401 |
| 50 | `test_auth.py::test_weak_password_does_not_create_orphan_tenant` | `test_auth::test_weak_password_does_not_create_orphan_tenant` | `SELECT COUNT(*) FROM tenants` before/after failed register + `AuthStore::tenant_count()` == 0 |
| 51 | `test_auth.py::test_list_tenant_users_scoped` | `test_auth::test_list_tenant_users_scoped` | `GET /api/tenant/users` returns `["alice", "alice2"]` in insertion order, `bob` isolated, 2 tenants in SQLite |
| 52–87 | `test_core_logic.py` (13 functions: `test_tenant_path_isolation`, `test_tenant_id_rejects_unsafe`, `test_build_creates_tenant_files`, `test_query_after_build`, `test_query_missing_files_for_other_tenant`, `test_verify_consistency_reports_missing`, `test_build_returns_error_when_no_vectors`, `test_incremental_build_only_embeds_new_docs_and_keeps_duplicate_safe`, `test_q2q_and_bilingual_bm25_rrf_retrieval`, `test_use_graph_injects_context_into_answer`, `test_data_loader_encodings_and_flexible_csv`, `test_graph_builder_chunk_terminates_and_querier_cypher_valid`, `test_corpus_stats_and_clear`) | `test_core_logic::test_<same_name>` (all 13 exact names) | FAISS/SQLite internal mocks → real HTTP build/query against stateful Qdrant + SQLite FTS5: `tenant_id` always server-generated 32-hex (`"../evil"` rejected/ignored); unbuilt tenant query → 400 `"Missing required files"`; empty embedding `data` → non-200; incremental build embeds only new chunk/question strings (asserts `"First document content"` not re-embedded); Q2Q + Chinese BM25 RRF `matched_via`; `use_graph=true` puts `"白嘉轩"` graph summary into answer LLM prompt and `graph_enhanced=true`; GBK + UTF-8-BOM flexible CSV uploaded as multipart `NOTES.TXT` / `table.CSV` / `guide.md`; `chunk_size=100` on 360-char Chinese text terminates with `chunks_processed > 1`, `path`/`neighbors` Cypher has `*1..3`/`*1..2` and `$tenant_id` param, `max_depth=99` → 422; corpus stats `ready`/`files`/`bm25_available` and clear (`cleared=true`, `ready=false`, `file_count=0`, Qdrant points deleted). |
| 88–99 | `test_unified_ontology_perf.py` (12 functions: `test_ontology_presets_and_tenant_persistence`, `test_ontology_normalization_aliases_and_domain_range_constraints`, `test_ontology_api_endpoints`, `test_docx_loader_paragraphs_and_tables`, `test_url_fetcher_blocks_ssrf`, `test_entity_similarity_and_dedup_scan`, `test_ontology_audit_detects_unmodeled_and_violations`, `test_tiered_cache_version_invalidation_and_hnsw_selection`, `test_streaming_sse_endpoint`, `test_async_build_job_and_cluster_status`, `test_openai_responses_api_parsing_and_streaming`, `test_jina_reranker_and_nemotron_decision`) | `test_ontology_perf::test_<same_name>` (all 12 exact names) | Presets/custom persistence via `/graph/ontology*` + `ontology.json` on disk; alias normalization & strict/non-strict Domain/Range via `/graph/build` `ontology_warnings` and stored types/edges (`田小娥`=`Character`, `小娥`→`田小娥`, `情人`→`SPOUSE_OR_LOVER`); DOCX built by pure-Rust OOXML zip builder with `"模块 | 职责"` table joined after paragraphs; SSRF via `POST /api/build-url` → **400** (not Python-internal `_validate_public_url`); similarity via `/graph/dedup/candidates` on stateful Neo4j (`田小娥`/`小娥` alias 0.98, `OpenAI Inc.`/`openai inc` exact 1.0, `国民`/`国民革命` <0.78, exact Python 3-row fixture yields 1 candidate `entity1=田小娥`, `entity2=小娥`); audit via scripted Cypher rows → `compliance_score == 50.0`; `TieredCache`/`CorpusVersions` public Rust API + HTTP `cache_hit` true/miss on build & `DELETE /api/corpus` (`FAISS IndexHNSWFlat` replaced by Qdrant — Python-internal class name not applicable; noted in worker_done); SSE via real `/api/query/stream` socket; jobs via real `POST /api/jobs/build` 202 → poll → completed/100%; Responses API reasoning-skipping extraction via `llm_next_raw_response` + `/api/query`, SSE `response.output_text.delta` → `"Hello World"`; rerank `0.96`/`0.12` reorder and `/decide` routing + groundedness via real `/api/query`. |

Extra acceptance tests added beyond the 76 (in `test_api.rs`, `test_core_logic.rs`, `test_graph_extra.rs`,
`test_jobs_redis.rs`, `test_ontology_perf.rs`, `harness_selftest.rs`):
- `test_register_ignores_client_tenant_id`, `test_token_endpoint_accepts_oauth2_form`, `test_auth_secret_key_env_accepted`, `test_query_accepts_vectorizer_params` (PR #2 contract: rejects client `vectorizer_params` with 422), `test_web_console_root_and_static`, `test_all_44_python_routes_exist_and_require_expected_auth`, `test_job_not_found_returns_detail_message`, `test_rate_limit_returns_429_when_enabled`.
- Same-filename `<stem>_<hash8>` disambiguation, CSV default row format, PDF text extraction, ontology `suggest` & custom prompt persistence, full graph lifecycle end-to-end, dedup confirm/merge self-422/nonexistent-404, legacy Graphiti migration + source/tenant delete isolation, `?q=` / `?from=` / `?to=` web-console query aliases, no-results `"No relevant documents found for your query."` on 200, frozen `build_ontology_graph` signature check.
- Async job schema / `also_build_graph` / cross-tenant 404 / 422 validation, `/api/cluster/status` keys & no secret leaks, Redis cross-process `byrag-server` + `byrag-worker` (`LPUSH byrag:jobs:queue`, `SETEX byrag:jobs:state:<id>`, `BRPOP`, heartbeat `byrag:workers:hb:*`), `runtime_cache` `byrag:ver:<tenant>` and `byrag:q:<tenant>:v<ver>:` / `byrag:emb:` Redis keys.
- 4 harness self-tests (`harness_selftest::*`) that pass on any branch.

---

## Python contract conflicts & nuances noticed (Integrator / owner priorities)

1. **Duplicate upload (`No new documents to process.`) — 200 vs 400 comment in `api.py`**:
   `core_logic.py` L321–322 returns `{"status": "No new documents to process."}` (key `status`, not `error`).
   `api.py` L670–673 checks `if result.get("error"):` and only inside that branch maps `"No new documents"` to 400.
   Therefore on real Python HTTP, re-uploading identical content returns **HTTP 200** with
   `{"status": "No new documents to process.", "detail": {"status": "No new documents to process."}}`.
   (`tests/test_core_logic.py` also tests `dup_res["status"]` at `core_logic` level.) Our tests assert HTTP **200** with top-level `"No new documents"`.

2. **Missing files vs no-results (`query_documents` vs `handle_query_pipeline`)**:
   - Fresh tenant without built index → `core_logic._prepare_retrieval_and_graph` returns `"error": "Missing required files: ..."` → `api.py` returns **HTTP 400** with `detail` containing `"Missing required files"`.
   - Built tenant where retrieval finds nothing → `query_documents` returns HTTP **200** `{"answer": "No relevant documents found for your query.", "related_documents": [], ...}`.
   In Rust's Qdrant-backed architecture, both map to "tenant has 0 indexed chunks vs indexed chunks with 0 matching results". Tests assert 400 for unbuilt tenant and 200+`"No relevant documents..."` for built tenant with zero matches.

3. **Inactive user HTTP status (`auth.py` `get_current_user` 403 vs `authenticate_user` None)**:
   `auth.authenticate_user` returns `None` for inactive users → `/api/auth/token` returns **401** (`Incorrect username or password`).
   `auth.get_current_user` (`auth.py` L360–364) raises **403 `"Inactive user"`** when `is_active == 0` for an already-issued valid JWT.
   Tests assert 401 on login and **403** `"Inactive user"` on `/api/me` with a previously valid JWT (looked up in SQLite, not cached before deactivation).

4. **JWT `sub` claim in Python is `username`, NOT `user_id`**:
   `auth.py` L398–400 sets `data={"sub": user["username"], "tenant_id": ...}` and `get_current_user` does `get_user_by_username(payload["sub"])` (L358), plus checks optional `tenant_id` consistency and `exp` (PyJWT validates `exp` when present, allows tokens without `exp`). Tokens with missing `sub` → **401**; `sub` not in users table → **401**; tampered/expired → **401** (`WWW-Authenticate: Bearer`).

5. **Graph internal error status code (Python 500 vs Rust 502 `BadGateway`) and error sanitization**:
   Python `api.py` `_safe_error_response(500, ...)` returns **500** with `detail` = `"<message> (Reference: <id>)"` and never leaks upstream strings like `"bolt://secret-host:7687 auth fail"`.
   Rust `ApiError::upstream("neo4j", ...)` (`ApiError::BadGateway`) defaults to **502** on base unless A's handlers map Neo4j query failures to 500. `test_graph_endpoints_sanitize_errors` follows Python's **500** + `"Reference:"` + no `"secret-host"` contract (flagged in report for Integrator awareness; either way `"Reference:"` and non-leakage are mandatory).

6. **`/graph/search` / `/graph/path` query parameter names**:
   Python `api.py` declares `keyword` (required, `min_length=1, max_length=200`), `from_entity`/`to_entity` (required, `max_depth` `ge=1, le=6`); web console `static/app.js` uses `keyword` and `from_entity`/`to_entity`. Rust base/A also accepts `q` and `from`/`to` aliases — our tests require `keyword` and `from_entity`/`to_entity` to work (200), and separately verify `?q=` / `?from=`/`?to=` return 200 (accepting 200 as parity superset). Unknown preset apply must be **400** (not 404).

7. **FAISS-specific Python internals have no 1:1 Rust analogue**:
   `test_tiered_cache_version_invalidation_and_hnsw_selection` asserts FAISS `IndexHNSWFlat` class name when `FAISS_HNSW_THRESHOLD=4`, and `test_build_creates_tenant_files` checks `.faiss` files on disk. Rust replaces FAISS with Qdrant collections + SQLite FTS5 while keeping `faiss_questions_count`/`faiss_documents_count` in build detail for compatibility. Our tests assert the observable equivalents (Qdrant points + `faiss_*_count` fields + corpus stats `ready`), and test `TieredCache`/`CorpusVersions` public Rust API directly.

---

## Preliminary dry-run results against A+B1+B2 WIP (for Integrator visibility)

During test authoring, Worker C ran both suites read-only against a throwaway worktree combining
`parity-a-graph-ontology` (`f803717`), `parity-b1-auth-corpus-web` (`6dbfdd0`), and
`parity-b2-ingest-jobs-cache` (WIP `590dd7d`) — **without** modifying any product source.
That combination achieved:

- Python out-of-process suite: **14 / 17 PASS** (after fixing test-harness bugs).
- Rust `original_parity` suite: **~95 / 102 PASS** after Worker C corrected its own test fixtures.

The remaining real Python-parity gaps observed on that A+B1+B2 combination (expected to be fixed by
A/B1/B2 final commits or the Integrator — **Worker C's tests deliberately assert the strict Python contract**):

1. **`/api/query` on an unbuilt tenant (or after `DELETE /api/corpus`) returns HTTP 200 `"No relevant documents found for your query."` instead of Python's HTTP 400 `"Missing required files: ..."`** (`core_logic.py` L564–570 + `api.py` L504–507). `vectorizer`/`pipeline` must check that the tenant has built corpus artifacts and surface `"error": "Missing required files..."` mapped to HTTP 400.
2. **Error HTTP status codes `502 BadGateway` vs Python `500` with `"Reference:"`**:
   - `/api/query` on LLM failure (`result.get("error")` or exception) → Python `api.py` returns **500** (`Query processing failed (Reference: ...)` / `An internal error occurred (Reference: ...)`), Rust returns **502**.
   - `/graph/stats` when Neo4j is reachable but `get_stats` raises an internal error → Python `api.py` returns **500** (`Failed to retrieve graph statistics (Reference: ...)`, `test_graph_endpoints_sanitize_errors` asserts `500`), Rust returns **502**.
   Ensure internal/business errors use HTTP 500 with sanitized `"Reference: <id>"` detail (and never leak `secret-host` / `bolt://`).
3. **Duplicate username vs weak password validation order on `/api/auth/register`**:
   `auth.py` `create_user` (L274–278) checks username uniqueness **before** `hash_password` strength validation.
   Thus `{"username": "alice", "password": "x2yzzz"}` for an existing `"alice"` must return **400 `"Username already exists."`**, not `"Password must be at least 8 characters."` (`tests/test_api.py::test_register_duplicate_username` uses `"x2yzzz"`).
4. **Missing required query parameters on graph GET endpoints return 422 (Pydantic `Query(...)`) not 400**:
   `/graph/search` without `keyword` → **422**; `/graph/path` missing `from_entity`/`to_entity` → **422** (FastAPI default for missing required `Query(...)` parameters). (Accepting `q` / `from` / `to` as extra aliases is fine.)
