# BY_RAG_V2 — Original Python to Rust Parity Reference

This document is the complete reference mapping between the original Python deployment
(`api.py`, `worker.py`, `auth.py`, `core_logic.py`, `graph_builder.py`, `runtime_cache.py`,
`job_queue.py`) and the Rust implementation (`rust/byrag-rag`, binaries `byrag-rag-server`
and `byrag-worker`).

> **Scope boundary — RAG vs. Memory service**
> - **`byrag-rag` (`byrag-rag-server` / `byrag-worker`)** is the Rust counterpart of the
>   original Python **document/graph RAG** application (`api.py` + `worker.py`).
> - **`byrag-mem` / `byrag-mcp`** (in `rust/byrag-memory` and `rust/byrag-mcp`) are a
>   **separate memory service** (AMF-compatible agent memory + MCP adapter). They are not
>   part of `api.py`, do not replace it, and their service API key is **never** accepted as a
>   user JWT by `byrag-rag-server`. Agent memory has exactly three tiers (`preferences`,
>   `semantic`, `stm`) and is separate from `byrag-rag`'s document knowledge graph in Neo4j.
> - **Python files are retained in the repository** for reference and black-box parity tests.

> **Memory tier scope note (`byrag-mem` vs Python/AMF legacy 5-tier contract):**
> The Rust memory store (`byrag-memory` / `byrag-types` / `byrag-mcp`) intentionally
> narrowed from the legacy 5 AMF memory tiers to **3 canonical tiers**: `preferences`,
> `semantic` and `stm`.
> * **Removed `wm` task-state memory** (now delegated to skills / agent task state) and
>   **removed text-triple `graph` memory** (entity/document relations belong in BY_RAG's
>   Neo4j document knowledge graph, or as an optional `relationship` JSON field inside
>   `semantic`/`stm` records). `Tier::Wm`/`Tier::Graph` and `WriteMode::OverwriteFile` are gone.
> * Requests with `tier: "wm"`/`"graph"` (or `target: "wm"`/`"graph"`, or explicit
>   `tiers` containing `wm`/`graph`) return **HTTP 422** (`Unsupported tier ...`);
>   omitting `tiers` searches only the 3 supported tiers. Pre-existing legacy `wm`/`graph`
>   vectors in Qdrant and Markdown rows on disk are excluded from recall and rebuild by
>   tier allowlists. `task_id` remains an optional serde-compatible field on
>   `WriteRequest`/`ReadRequest` and is treated as informational metadata only.
> * All three tiers emit **canonical JSON** (`data` objects on search hits with locked
>   11/15/15 keys and 15-key `stm` `/read` items), support **bitemporal** timestamps
>   (`recorded_at` vs `occurred_*` / `valid_*` with `as_of` and `valid_at` queries),
>   TTL (`ttl_s` / `expires_at`) filtering on all tiers, explicit `supersedes` and
>   single-valued `auto_supersede`, `entity`/`relation` search filters, tolerant
>   field-level format salvage (`metadata.format_repaired`), and `stm`
>   `exclude_recent_turns` (alias `skip_recent`).
> * **Document graph is unchanged**: `byrag-rag`'s `/graph/*` routes, Neo4j ontology and
>   deduplication, and `byrag-mcp`'s `graph_search` / `graph_neighbors` / `graph_path`
>   tools are **not** touched.
> * Full schema and verification reference: [`MEMORY_TIERS_AND_SCHEMAS.md`](MEMORY_TIERS_AND_SCHEMAS.md);
>   standalone live check script: `scripts/validate_memory_format.py`.

---

---

## Latest feature alignment (2027-01)

The default interface on `main` has been aligned with the newer `feat/fastapi-interface` branch (60fps Canvas Graph Studio in `static/graph_canvas.js`, reversible/reviewed entity deduplication `preview`/`apply`/`undo`/`dismiss`, `POST /api/retrieve` evidence-only retrieval, claim-level `groundedness` verification, `timings_ms` stage timings, contextual chunking, multi-provider LLM protocols, and Redis job crash recovery), **while preserving PR #2 security rules and PR #7/#8 concurrency/timeout defaults**:

- `POST /api/retrieve` (no LLM call) is available alongside `/api/query` and `/api/query/stream`.
- `QueryRequest` supports optional `reasoning_effort` (`minimal|low|medium|high`, or `off`); unknown fields and `vectorizer_params` are still rejected with HTTP `422` (`extra="forbid"`).
- Default `LLM_TIMEOUT` is `1200s` (20 minutes); non-LLM network/retrieval timeouts are 3x the original values.
- Built-in offline API docs are served at `/docs` (`/openapi.json`).


## 1. Binaries and Deployment Modes

| Python original | Rust binary | Default mode | Override / notes |
| --- | --- | --- | --- |
| `uvicorn api:app --host 0.0.0.0 --port 8000` | `byrag-rag-server` (`rust/byrag-rag/src/main.rs`) | Listens on `BYRAG_BIND` (fallback `0.0.0.0:{PORT}`, default `0.0.0.0:8000`). Local job pool (`JOB_BACKEND=local`), L1 in-memory cache unless `REDIS_URL` is set. | Runs best-effort Qdrant collection creation at startup (`QDRANT_ENSURE_COLLECTIONS`, default enabled) and background bootstrap (`http_compat::bootstrap_background`). Handles `SIGINT`/`SIGTERM` with graceful shutdown. |
| `python worker.py` (requires `JOB_BACKEND=redis` or `REDIS_URL`) | `byrag-worker` (`rust/byrag-rag/src/bin/byrag-worker.rs` → `jobs::run_worker_from_env`) | Standalone Redis-queue worker loop (`BRPOP byrag:jobs:queue` with 3s timeout, heartbeats `SETEX byrag:workers:hb:<NODE_ID> 20` refreshed each loop). | Requires `JOB_BACKEND=redis` or non-empty `REDIS_URL` (and a reachable Redis, checked via `PING` at startup — otherwise exits non-zero immediately). Honors `SIGINT`/`SIGTERM` and exits cleanly with code 0. Shares `TENANT_DATA_ROOT`, `AUTH_DB_PATH`, Qdrant and Neo4j settings with API nodes. |

Both binaries are built with:

```bash
cargo build --release -p byrag-rag --bins
# (or --locked for CI; .cargo/config.toml sets target-dir = "rust/target")
# Output paths:
#   rust/target/release/byrag-rag-server
#   rust/target/release/byrag-worker
```

The Docker image (`Dockerfile.rust`) installs both into `/usr/local/bin/` and sets
`CMD ["/usr/local/bin/byrag-rag-server"]` (no hard `ENTRYPOINT`), so:
- default container start → API node (`byrag-rag-server`);
- `command: ["/usr/local/bin/byrag-worker"]` (as in `docker-compose.rust.yml` `worker`) or
  `docker run ... byrag-rust:latest /usr/local/bin/byrag-worker` → worker node.

---

## 2. Complete Route Parity — All 44 Python `api.py` Routes

All **44** `@app.*` routes in Python `api.py` are registered as **native Rust** Axum routes in
`byrag-rag-server` (`rust/byrag-rag/src/http/mod.rs` + `http_compat.rs` + `http_graph_extra.rs`).
Static assets are additionally served at `GET /static/{*path}` (matching FastAPI's
`app.mount("/static", StaticFiles(...))`).

**Authentication notation below:**
- **Public**: no JWT required.
- **JWT**: requires `Authorization: Bearer <access_token>` (HS256 user JWT). If
  `BYRAG_ALLOW_ANON=1` (`true` also accepted), missing `Authorization` header maps to the
  `anonymous` principal (`tenant_id = "anonymous"`); a present-but-invalid token is still rejected (401).

| # | Method | Path | Auth | Purpose (Python behavior & parity notes) | Rust handler status | Rust handler / module |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | GET | `/` | Public | Serve Web Console `index.html` from `BYRAG_STATIC_DIR` (fallback plain text if missing); `/static/{*path}` serves `app.js`/`styles.css` with path-traversal & symlink-escape protection | native Rust | `static_web::serve_index` |
| 2 | POST | `/api/auth/register` | Public (20/min per client IP) | Self-registration; always creates a **new** tenant (`tenant_name` optional, body `tenant_id` not used); returns `UserPublic` (**201**). Username 3..64 chars `[A-Za-z0-9_.@+-]`; password ≥8 chars with upper, lower, digit. Duplicate username returns **400** `"Username already exists."` checked **before** password strength. Non-JSON Content-Type → 415. | native Rust | `http_compat::register_handler` |
| 3 | POST | `/api/tenant/users` | JWT | Add a new user into the **caller's** tenant; returns `UserPublic` (**201**); duplicate username → 400 `"Username already exists."` | native Rust | `http_compat::add_tenant_user_handler` |
| 4 | GET | `/api/tenant/users` | JWT | List users of caller's tenant: `{tenant_id, tenant_name, users: [...]}` | native Rust | `http_compat::list_tenant_users_handler` |
| 5 | POST | `/api/auth/token` | Public (30/min per client IP) | OAuth2 password login (`application/x-www-form-urlencoded`: `username`, `password`); also accepts `application/json` `{"username", "password"}` (and no-Content-Type fallback). Returns `{access_token, token_type: "bearer"}`. Bad credentials → **401** `"Incorrect username or password"`. | native Rust | `http_compat::token_handler` |
| 6 | GET | `/api/me` | JWT | Current user profile `{id, username, tenant_id, is_active}` | native Rust | `http::me` |
| 7 | GET | `/api/health` | Public | Liveness check `{status: "ok", message, services: {...}}` | native Rust | `http::health` |
| 8 | GET | `/metrics` | Public | Prometheus text exposition (`text/plain; version=0.0.4`) | native Rust | `http::prometheus_metrics` |
| 9 | GET | `/api/metrics` | Public | JSON metrics snapshot | native Rust | `http::json_metrics` |
| 10 | GET | `/api/consistency` | JWT | Per-tenant corpus/Qdrant consistency report (`HealthResponse` shape with `core_logic_report`) | native Rust | `http_compat::consistency_handler` (`consistency` module) |
| 11 | GET | `/api/corpus/stats` | JWT | `{tenant_id, ready, files, file_count, total_chunks, total_questions, bm25_available, sample_questions}` | native Rust | `http::corpus_stats` |
| 12 | GET | `/api/questions` | JWT | Suggested generated questions `?limit=` (default 20, clamped 1..200) → `{questions, total}`; non-numeric `limit` → 422 | native Rust | `http::questions` |
| 13 | DELETE | `/api/corpus` | JWT | Deletes corpus index (`corpus.sqlite` and journals, `.faiss`/`.pkl`) and uploaded `documents/`, **preserves `ontology.json` and `.job_staging/`**, best-effort tenant-scoped Qdrant point deletion, invalidates caches, bumps `corpus_version`. Returns `{status: "Corpus cleared successfully." \| "Corpus was already empty.", tenant_id, ...}`. Subsequent `/api/query` returns **400** missing files. | native Rust | `http_compat::clear_corpus_handler` → `consistency::clear_tenant_corpus` |
| 14 | POST | `/api/query` | JWT (`RATE_LIMIT_QUERY_PER_MINUTE`, default 60/min per tenant) | Hybrid Q&A JSON. Body `QueryRequest` (`deny_unknown_fields` — **PR #2 security hardening**): `question` (1..4000 chars, non-blank), `use_bm25` (default false unless routed), `use_graph`, `use_rerank`, `auto_route` (default false), `check_groundedness`, `top_k` (1..20). **Client `vectorizer_params` and all unknown fields (including body `tenant_id`) → HTTP 422** so clients can never inject embedding endpoints or exfiltrate server keys; only server `EMBEDDING_*` env config is used. **Unbuilt tenant** (no `<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`, including after `DELETE /api/corpus`) → **400** `"Missing required files: corpus index. Please rebuild the database."`. **Built tenant with no matching documents** (and no graph context) → **200** `answer: "No relevant documents found for your query."`. Otherwise returns `answer`, `source_documents`, `related_questions`, `graph_context`, `graph_enhanced`, `routing_decision`, `groundedness`, `cache_hit`, `latency_ms`. | native Rust | `http::query` → `pipeline::run_query` |
| 15 | POST | `/api/query/stream` | JWT (same query limiter) | SSE streaming Q&A (`Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`). Runs the same validation, rate limit and `ensure_corpus_ready` check **before** opening the SSE stream — invalid body/params → **422 JSON**, unbuilt tenant → **400 JSON** (not an SSE error frame). Stream events: `meta` (sources, graph/routing info) → `delta` (`{"content": ...}`) → `done` (`answer`, `latency_ms`, optional `groundedness`) or `error` (`detail`) for mid-stream LLM failures. | native Rust | `http::query_stream` → `stream::stream_query` |
| 16 | POST | `/api/build` (alias `/api/build/upload`) | JWT (`RATE_LIMIT_BUILD_PER_MINUTE`, default 15/min per tenant) | Synchronous ingest. Requires `EMBEDDING_BASE_URL` and `QDRANT_URL` (else **503** `"Ingestion requires the embedding service and the vector store..."`). **`chunk_sizes` (PR #2 strict)**: ASCII positive integers in `100..=50000`, at most **3** distinct sizes per request (deduplicated preserving order, raw string ≤64 chars); anything else → **422** before any LLM/embedding call or staging write. Chunk fan-out is bounded by `MAX_CHUNKS_PER_BUILD` (default 5000) and per-file upload limits (`MAX_UPLOAD_BYTES` default = `MAX_FILE_SIZE_MB` MiB). **Multipart** `files` (`.txt/.md/.pdf/.docx/.csv`, plus valid UTF-8 text files; `.exe/.zip/.png/...` → 422): form defaults `chunk_sizes="500"`, `use_bm25=false`, `generate_questions=true` (Python parity). Per-file limit `MAX_FILE_SIZE_MB` (default 30 MiB → **413**); duplicate filename within one multipart request → **422**; SHA-256 hash already in processed manifest (or repeated in same batch) → skipped, and if nothing new remains returns **200** `{"status": "No new documents to process.", "detail": {...}}`. Same filename with **different** content in a later upload → stored disambiguated as `<stem>_<hash8><ext>` and appended incrementally. Normal success → **200** `status: "Vector database built/updated successfully."` (partial errors → `"partial_success"`) and `detail` stats. **JSON `{documents: [{name, text}], chunk_sizes="1000", use_bm25=true, generate_questions=false}`** is the Rust-native extension (`/api/build` only, body cap 64 MiB): replace-by-name for changed content, skips identical re-uploads by hash. | native Rust | `ingest_pipeline::build_endpoint` |
| 17 | POST | `/api/build-url` | JWT (build limiter) | SSRF-protected URL fetch & ingest. Body `{url, chunk_sizes: "1000", use_bm25: true, also_build_graph: false}`. Only `http`/`https` public IPs allowed; private, loopback, link-local (`169.254.169.254`), multicast, unspecified addresses and non-http(s) schemes are rejected (**400**), redirects are manually validated hop-by-hop (max redirects enforced) and re-checked after redirect. Requires `EMBEDDING_BASE_URL` and `QDRANT_URL` (**503** if missing). Fetch failure → 400 `"Failed to fetch or parse URL"`; parse/validation errors sanitized. | native Rust | `url_fetch::build_url_endpoint` |
| 18 | POST | `/api/jobs/build` | JWT | Submit async corpus build (+ optional graph) job; `multipart/form-data` `files` required (other Content-Type → 415), form `chunk_sizes` (`"1000"`), `use_bm25` (`true`), `generate_questions` (`true`), `also_build_graph` (`false`). Bad `chunk_sizes` or unsupported file → **422**; missing embedding/Qdrant → **503**. Stages files under `<TENANT_DATA_ROOT>/<tenant_id>/.job_staging/job_<id>/`. Returns **202** job record JSON. | native Rust | `jobs::submit_build_endpoint` |
| 19 | POST | `/api/jobs/graph-build` | JWT | Submit async ontology-guided graph extraction job (JSON `{text, source, chunk_size}`); returns **202** job record JSON. Requires LLM for execution (unconfigured graph → 503 at execution or fail status). | native Rust | `jobs::submit_graph_build_endpoint` |
| 20 | GET | `/api/jobs` | JWT | List recent jobs for caller's tenant (`?limit=25`, integer 1..100 else **422**) → `{jobs: [...]}` | native Rust | `jobs::list_jobs_endpoint` |
| 21 | GET | `/api/jobs/{job_id}` | JWT | Job detail/status/progress/result scoped to caller's tenant; **404** if not found or belongs to another tenant | native Rust | `jobs::get_job_endpoint` |
| 22 | GET | `/api/cluster/status` | JWT | Runtime node info: `node_id`, `node_role`, `models` (`llm` includes `provider` e.g. `azure_openai`/`openai_compatible`/`openai_responses`, `model`, `configured`; plus `embedding`/`reranker`/`decision`), `cache` (`backend` = `"l1+redis"` or `"l1_memory"`, L1 stats), `corpus_version` (reads Redis `byrag:ver:<tenant>` when configured), `job_queue_backend`, active `workers` from `byrag:workers:hb:*`, vector engine settings, `neo4j` `{configured, reachable, available}`. Never leaks secrets or internal URIs. | native Rust | `http_compat::cluster_status_handler` |
| 23 | GET | `/graph/ontology` | JWT | Active tenant Ontology JSON (`load_tenant_ontology`; defaults to `general` preset when no `ontology.json`) | native Rust | `http_graph_extra::get_ontology_endpoint` |
| 24 | PUT | `/graph/ontology` | JWT | Validate & persist custom Ontology JSON to `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json` (atomic tmp replace). Schema/constraint error (e.g. empty `entity_types` or `relation_types`) → **422**. | native Rust | `http_graph_extra::put_ontology_endpoint` |
| 25 | GET | `/graph/ontology/presets` | JWT | List built-in preset summaries → `{presets: [...]}` (`general`, `enterprise`, `literature`, `legal_finance`, each with `name`, `version`, `description`, `entity_type_count`, `relation_type_count`, `entity_types`, `relation_types`) | native Rust | `http_graph_extra::list_ontology_presets_endpoint` |
| 26 | POST | `/graph/ontology/presets/{preset_name}` | JWT | Apply preset by name to caller's tenant (`400` on unknown preset) | native Rust | `http_graph_extra::apply_ontology_preset_endpoint` |
| 27 | POST | `/graph/ontology/suggest` | JWT | LLM proposes Ontology from `sample_text` (20..20000 chars → **422** outside range) + `domain_hint`. Preview only (not saved). Missing LLM → **400**; upstream LLM failure → **500** sanitized with `(Reference: ...)`; invalid JSON/schema from LLM → **400**. | native Rust | `http_graph_extra::suggest_ontology_endpoint` |
| 28 | GET | `/graph/ontology/audit` | JWT | Audit tenant's Neo4j graph against its active Ontology; returns **503** when Neo4j is not configured or fails TCP reachability probe | native Rust | `http_graph_extra::audit_ontology_endpoint` |
| 29 | GET | `/graph/health` | JWT | Returns Python-compatible **`{"configured": bool, "neo4j_available": bool, "uri": string|null, "error": string|null}`**: `uri` is `NEO4J_URI` or `NEO4J_HTTP_URL` stripped of username/password (`scheme://host[:port]`), `error` is `null` when reachable, `"not configured"` or `"unreachable"` otherwise — never contains credentials or upstream secrets. | native Rust | `http_graph_extra::graph_health_endpoint` |
| 30 | POST | `/graph/build` | JWT (build limiter) | Build ontology-validated graph from JSON `{text, source: "unknown", chunk_size: 4000}` (text length & chunk_size validated → 422; missing `NEO4J_HTTP_URL` → **503**). Source stored scoped as `<tenant_id>:<source>`. Returns `GraphBuildResult` (`status`, `total_entities`, `total_relations`, `chunks_processed`, `errors`, ...). Upstream LLM/Neo4j hard errors → 500 `(Reference: ...)`. | native Rust | `http_graph_extra::graph_build_endpoint` |
| 31 | POST | `/graph/build-file` | JWT | Upload multipart `file` (txt/md/pdf/docx and text formats via `loader`) + form `chunk_size` (100..50000, default 4000) to build graph. Per-file limit `MAX_FILE_SIZE_MB` (**413** above limit). | native Rust | `http_graph_extra::graph_build_file_endpoint` → `graph::build_file_extract` |
| 32 | GET | `/graph/data` | JWT | Graph visualization payload (`?limit=120` clamped 1..max, `source`, `entity_type`) + `color_map` from Ontology. When Neo4j is unconfigured/offline returns **200** graceful `{neo4j_available: false, error: null, entities: [], relations: [], node_count: 0, edge_count: 0, color_map}`. | native Rust | `http_graph_extra::graph_data_endpoint` → `govern::get_graph_data` |
| 33 | GET | `/graph/documents` | JWT | Distinct source documents ingested into caller's graph → `{neo4j_available, sources}`; offline/unconfigured Neo4j returns 200 `{neo4j_available: false, sources: []}` | native Rust | `http_graph_extra::graph_documents_endpoint` |
| 34 | DELETE | `/graph/documents/{source:path}` (also `/graph/documents/`) | JWT | Delete relations and orphan entities for `source` within caller's tenant (catch-all path segment); unconfigured Neo4j → 503 | native Rust | `http_graph_extra::delete_graph_document_endpoint` |
| 35 | DELETE | `/graph` | JWT | Clear all graph entities and relations for caller's `tenant_id` (tenant-scoped Cypher); unconfigured Neo4j → 503 | native Rust | `http_graph_extra::clear_graph_endpoint` |
| 36 | GET | `/graph/dedup/candidates` | JWT | Duplicate entity candidate scan (`min_similarity` default 0.78 in 0.5..1.0, `max_results` default 50 in 1..200); Neo4j offline → 200 `{neo4j_available: false, error: null, candidates: [], count: 0}` | native Rust | `http_graph_extra::dedup_candidates_endpoint` |
| 37 | POST | `/graph/dedup/confirm` | JWT | LLM confirmation whether `entity1` and `entity2` (`DedupConfirmRequest`) are duplicates | native Rust | `http_graph_extra::dedup_confirm_endpoint` |
| 38 | POST | `/graph/dedup/merge` | JWT | Atomic tenant-scoped merge (`surviving_name`, `merged_name`, `merge_description`, `new_name`) → 404 on failure, 422 on invalid input (e.g. self-merge) | native Rust | `http_graph_extra::dedup_merge_endpoint` |
| 39 | POST | `/graph/migrate-legacy` | JWT | Import legacy Graphiti `group_id` + `RELATES_TO` data (`{from_group_id}`) into tenant's Ontology — **requires admin privilege**: caller username in `BYRAG_ADMIN_USERS` (`*`, comma-separated list) or `BYRAG_ALLOW_LEGACY_MIGRATION=1` (else HTTP **403**) | native Rust | `http_graph_extra::migrate_legacy_endpoint` |
| 40 | GET | `/graph/search` | JWT | Entity keyword search: Python `keyword` (1..200 chars) **and** `q` alias both accepted (`keyword` or `q`; missing both → **422**, empty → **422**, >200 chars → **422**; `limit` default 20 in 1..200) → `{entities: [...]}` | native Rust | `http_graph_extra::graph_search_endpoint` |
| 41 | GET | `/graph/entity/{name}/relations` | JWT | All relations of entity `name` within tenant → `{relations: [...]}` | native Rust | `http_graph_extra::graph_relations_endpoint` |
| 42 | GET | `/graph/path` | JWT | Shortest path: Python `from_entity`/`to_entity` **and** `from`/`to` aliases both accepted (preferred names `from_entity`/`to_entity`; missing → **422**), `max_depth` default 4 in 1..6 → `{found, path}` | native Rust | `http_graph_extra::graph_path_endpoint` |
| 43 | GET | `/graph/entity/{name}/neighbors` | JWT | Entity neighborhood (`depth` default 1 in 1..4) → `{entities, relations}` | native Rust | `http_graph_extra::graph_neighbors_endpoint` |
| 44 | GET | `/graph/stats` | JWT | Tenant graph counts `{total_entities, total_relations, entity_types, neo4j_available}`; offline/unconfigured Neo4j returns 200 with zeros and `neo4j_available: false` | native Rust | `http_graph_extra::graph_stats_endpoint` |

### Extra Rust-only routes (additive, do not break Python contract)
| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/static/{*path}` | Serve static console assets (`app.js`, `styles.css`, etc.) from `BYRAG_STATIC_DIR` (same as Python `StaticFiles` mount). |
| POST | `/api/build/upload` | Same `build_endpoint` as `/api/build`, but requires `multipart/form-data` and returns the short status shape `{status: "success" \| "partial_success" \| "No new documents to process.", detail: {...}}` for Rust-native clients. |

### Error contract & intentional HTTP differences
1. **Sanitized upstream vs. missing-dependency vs. validation errors** (matches Python `_safe_error_response` / `HTTPException`):
   - **Upstream service failures** (LLM, embedding, Neo4j query failure, Qdrant failure — not configuration)
     return **HTTP 500** with `{"detail": "The <service> service failed (Reference: <32-hex-id>)"}`
     (internal errors use `"An internal error occurred (Reference: <id>)"`). Raw upstream response bodies,
     stack traces, internal URLs and secrets are **logged only under that reference id** and **never sent to the client**.
   - **Missing / unconfigured dependencies** return **HTTP 503** (`ServiceUnavailable`): e.g. `NEO4J_HTTP_URL` unset
     on graph write/read endpoints, `EMBEDDING_BASE_URL` or `QDRANT_URL` unset on `/api/build` / `/api/jobs/build`,
     `LLM_BASE_URL` (or `AZURE_OPENAI_ENDPOINT`) missing on completion calls, Neo4j unreachable on
     `/graph/ontology/audit`. Retrieval channels inside `/api/query` are fail-open (a failed vector or rerank
     channel is skipped and recorded in `channel_errors`/logs rather than failing the whole query).
   - **Validation errors** return **422** (schema/type errors, bounds, unsupported file extensions, invalid `chunk_sizes`, invalid query params). Non-JSON `Content-Type` on JSON endpoints → **415**; oversized upload (`MAX_FILE_SIZE_MB`) → **413**; bad JSON syntax → **400**.
   - **Auth errors**: bad credentials or missing/invalid JWT → **401** (with `WWW-Authenticate: Bearer` where applicable); cross-tenant job or missing resource → **404**.
   - **Rate limits**: register/login are **per client key** (20/min and 30/min, matching Python's per-IP dimension; `main.rs` serves with `into_make_service_with_connect_info::<SocketAddr>()`: `client_rate_key` always keys on the real peer IP, ignores `X-Forwarded-For` by default (like Python `slowapi`), honouring it ONLY from a loopback peer when `BYRAG_TRUST_PROXY=1` is explicitly set (using the right-most proxy-appended IP), and uses a shared `no-peer-bucket` only when no socket peer info exists (e.g. in-process tests)); query (`/api/query`, `/api/query/stream`) is **per `tenant_id`** (`RATE_LIMIT_QUERY_PER_MINUTE`, default 60/min); build (`/api/build`, `/api/build/upload`, `/api/build-url`, `/graph/build`) is **per `tenant_id`** (`RATE_LIMIT_BUILD_PER_MINUTE`, default 15/min). All limits return **429** `"Rate limit exceeded (.../minute). Retry in Ns."`. `DISABLE_RATE_LIMIT=1` (or `true`) disables all of them. In-memory buckets are per-process, matching Python's in-memory `slowapi`.
2. **`/docs` and `/openapi.json`**: FastAPI auto-generates Swagger UI and OpenAPI JSON. Rust
   `byrag-rag-server` does **not** serve `/docs` or `/openapi.json`; use this document or the
   Web Console at `/`.
3. **Request body size**: Ordinary JSON routes cap bodies at 2 MiB (`413` when exceeded);
   `/api/build` JSON bodies cap at 64 MiB; multipart uploads and `/graph/build-file` enforce
   `MAX_FILE_SIZE_MB` (default 30 MB) per file.

---

## 3. `worker.py` → `byrag-worker` and Async Job Semantics

Python `worker.py` calls `job_queue.run_redis_worker_loop(stop_event)`. Rust `byrag-worker`
(`jobs::run_worker_from_env`) starts when `JOB_BACKEND=redis` **or** non-empty `REDIS_URL` is set
(defaults Redis URL to `redis://127.0.0.1:6379/0` if `JOB_BACKEND=redis` without `REDIS_URL`),
verifies Redis with `PING`, then loops:
1. `SETEX byrag:workers:hb:<NODE_ID> 20 <json>` heartbeat;
2. `BRPOP byrag:jobs:queue 3` — processes claimed envelopes and writes state to `byrag:jobs:state:<job_id>`.

It handles two job types:

| `job_type` | Payload | Execution |
| --- | --- | --- |
| `build_corpus` | `{saved_paths, tmp_dir, chunk_sizes, vectorizer_params, use_bm25, also_build_graph}` | Reads staged files from `saved_paths` (under `<TENANT_DATA_ROOT>/<tenant_id>/.job_staging/job_*`, on the shared volume), runs chunking + Q2Q question generation + embeddings + SQLite/Qdrant write, optionally extracts Neo4j graph, deletes `tmp_dir` on completion/failure. Updates `progress` (15 → 70 → 100) and `message`. |
| `build_graph` | `{text, source, chunk_size}` | Runs ontology-guided extraction into Neo4j with `tenant_id`, reporting chunk progress (10 → 95 → 100). |

Job record JSON fields (returned by submit/get and stored in `byrag:jobs:state:<job_id>`):
`job_id` (16 hex chars), `job_type`, `tenant_id`, `status` (`queued` | `running` | `completed` | `failed`),
`progress` (0..100), `message`, `worker_id` (null until claimed, then `NODE_ID`), `created_at`,
`updated_at`, `duration_seconds`, `result`, `error`.

- **Tenant isolation**: `GET /api/jobs/{job_id}` and `GET /api/jobs` only return jobs where
  `record.tenant_id == caller.tenant_id` (cross-tenant lookup returns `404`).
- **Local mode (`JOB_BACKEND=local` and no Redis requirement, default for `byrag-rag-server`)**:
  runs inside `byrag-rag-server`'s own bounded worker pool (`LOCAL_JOB_WORKERS`, default 4),
  keeps the last 200 jobs in memory, and `/api/cluster/status` reports `job_queue_backend: "local"`.
  Standalone `byrag-worker` runs against Redis.

---

## 4. Redis Key Schemas (`runtime_cache.py` + `job_queue.py`)

When `REDIS_URL` is set (e.g. `redis://:<REDIS_PASSWORD>@redis:6379/0` in cluster compose, which wires `REDIS_PASSWORD` via `--requirepass`):

### Cache & versioning (`runtime_cache.py` → `cache_tiered.rs` + `pipeline.rs`)
| Key pattern | Type | TTL | Content & semantics |
| --- | --- | --- | --- |
| `byrag:ver:<tenant_id>` | string (counter) | persistent | Monotonic per-tenant corpus version. Bumped via `INCR` on corpus build or `DELETE /api/corpus`; read via `GET` by `CorpusVersions::get_async` (and reported in `/api/cluster/status` `corpus_version`). Included in the query-cache key `flags` so a build/clear on one node changes the cache key for every node (immediate cross-node invalidation). |
| `<tenant_id>\x1f<flags>\x1f<question>` (written by `pipeline::run_query` via `AnswerCache::key` into `TieredCache` `SETEX`) | string (JSON) | `QUERY_CACHE_TTL_SECS` / `QUERY_CACHE_TTL_SECONDS` (default 300s) | Cached answer JSON. `<flags>` includes `v<corpus_version>` and query flags (`use_bm25`/`use_graph`/`use_rerank`/`check_groundedness`/`top_k`), so entries are shared across all Rust API nodes pointing at the same Redis and volume — verified end-to-end: a second fresh API container with an empty L1 serves an identical query with `cache_hit: true` from Redis L2. (Note: `TieredCache::make_query_key` `byrag:q:<tenant>:v<ver>:<sha256[:32]>` exists as a helper and is also matched by L1 prefix invalidation, but `run_query` keys L1 and L2 with the `AnswerCache::key` format above. `invalidate_tenant` clears matching in-process L1 entries; cross-node staleness is prevented by the `corpus_version` embedded in `<flags>`.) **Do not mix Python and Rust writers expecting cross-language L2 cache hits** — Python's key format is `byrag:q:...` SHA-256. |
| `byrag:emb:<digest32>` | string (JSON array of floats) | default 3600s | `TieredCache` embedding L2 helper key format (`sha256(model\0text)[:32]`); note the main query path currently embeds queries directly via `EmbeddingClient` without consulting the embedding cache. |

Redis cache failures are **fail-open**: if Redis is unreachable, nodes continue serving with
in-process L1 cache (`backend` in `/api/cluster/status` switches to `"l1_memory"` during cooldown).
Setting `DISABLE_QUERY_CACHE=1` or `QUERY_CACHE_TTL_SECS=0` disables query-result caching.

### Distributed job queue & worker heartbeats (`job_queue.py` → `jobs.rs`)
| Key pattern | Type | TTL | Content & semantics |
| --- | --- | --- | --- |
| `byrag:jobs:queue` | list (FIFO via `LPUSH` + `BRPOP`) | persistent | Job envelopes `{job_id, job_type, tenant_id, payload}`. API nodes `LPUSH`; `byrag-worker` `BRPOP` with 3s timeout. |
| `byrag:jobs:state:<job_id>` | string (JSON) | 86400s (24h) | Full job status record JSON (fields listed in §3), refreshed on status/progress/result changes. |
| `byrag:jobs:tenant:<tenant_id>` | list | persistent (trimmed to 100 entries) | Tenant's recent `job_id` list, newest first (`LREM` + `LPUSH` + `LTRIM 0 99`). Powers `GET /api/jobs` (`LRANGE`). |
| `byrag:workers:hb:<node_id>` | string (JSON) | **20s** (refreshed each loop iteration) | Worker heartbeat `{worker_id, mode: "redis_distributed_worker", status: "online", last_seen}`. Read by `/api/cluster/status` via `SCAN byrag:workers:hb:*` to list live remote workers. |

> **Redis eviction policy in `docker-compose.rust.yml` — `volatile-lru`, never `allkeys-lru`:** the same Redis instance
> stores ephemeral L2 cache entries (`SETEX`, 300s/3600s TTL) alongside persistent job-queue state
> (`byrag:jobs:queue` list, `byrag:jobs:tenant:*` lists and `byrag:ver:*` counters, **no TTL**) and long-lived
> job records (`byrag:jobs:state:*`, 86400s TTL). Under memory pressure `allkeys-lru` could evict queued jobs
> or job-status keys and silently lose jobs. Compose therefore sets `--maxmemory-policy volatile-lru`, under
> which **only keys with a TTL** are eviction candidates: non-TTL queue lists and version counters are never
> evicted, and cache/heartbeat keys (300s / 20s TTL) are evicted long before 24h job-state keys. Size
> `REDIS_MAXMEMORY` (default `2gb`) comfortably above peak TTL'd data so job-state keys are not pressured.
>
> `REDIS_URL` controls the **L2 cache** and **shared `corpus_version`** (enabled whenever non-empty)
> whereas **`JOB_BACKEND=redis`** controls the **distributed job queue** (`jobs::JobQueue::from_env`
> only selects `Backend::Redis` when `JOB_BACKEND` equals `redis` case-insensitively, and requires
> a valid `REDIS_URL`, falling back to local otherwise). You can run API nodes with `REDIS_URL` set
> for shared cache/versions and still use `JOB_BACKEND=local` for in-process jobs.

---

## 5. Storage Model Mapping — Where Internal Storage Differs, HTTP Contract Is Preserved

The external HTTP contract (routes, methods, auth headers, request/response JSON shapes,
tenant isolation, SSE event framing, status codes) is preserved by `byrag-rag-server`.
**Internal on-disk and in-database representations intentionally differ** from Python:

| Data | Python original | Rust (`byrag-rag`) | Notes for operators / migration |
| --- | --- | --- | --- |
| **Chunk vectors (document semantic channel)** | Per-tenant local file `vector_index_documents.faiss` (FAISS Flat or HNSW when count ≥ `FAISS_HNSW_THRESHOLD`=5000) under `TENANT_DATA_ROOT/<tenant_id>/` | **Qdrant collection `QDRANT_DOCUMENTS_COLLECTION`** (default `byrag_documents`), size `QDRANT_VECTOR_SIZE` (default `1024`), distance `Cosine`. Payload: `tenant_id`, `doc_id` (chunk id `<source>_size_<n>_chunk_<i>`), `source`, `text`. Point id = deterministic UUID v5 of `(tenant_id, chunk_id)`; upserted via `PUT {QDRANT_URL}/collections/<coll>/points?wait=true`. | All queries filter by `tenant_id`. Collections are created at server start (`QDRANT_ENSURE_COLLECTIONS`, default on) if missing. **FAISS files cannot be read by Rust** — re-ingest documents through `/api/build` after switching. |
| **Question vectors (Q2Q channel)** | Per-tenant `vector_index_questions.faiss` + `question_to_doc_mapping.pkl` | **Qdrant collection `QDRANT_QUESTIONS_COLLECTION`** (default `byrag_questions`). Payload: `tenant_id`, `question`, `doc_ids` (chunk ids this question maps to). Question hits resolve back to chunk text via SQLite corpus first, then Qdrant payloads/scroll. | Q2Q questions are indexed when question generation runs (`generate_questions` true — default on for multipart — with LLM configured). |
| **Chunk text, lexical BM25 index & generated question text** | `documents.pkl`, `questions.pkl`, `previous_questions.pkl`, `bm25_model.pkl` (`rank_bm25` BM25Plus with Chinese jieba tokenization); HMAC-signed pickle via `PICKLE_HMAC_SECRET` (`secure_pickle.py`) | **Per-tenant SQLite database `<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`** (`rusqlite` bundled SQLite, WAL mode):<br>• `documents` table (`id`, `doc_id`, `source`, `chunk_size`, `chunk_index`, `text`, `tokens`, `created_at`)<br>• `documents_fts` **FTS5 virtual table** over `tokens` with `INSERT/UPDATE/DELETE` triggers, BM25 ranking (`unicode61` tokenizer over pre-tokenized text)<br>• `questions` table (`question`, `doc_id`, `chunk_id`, `created_at`) | No pickle files, no `PICKLE_HMAC_SECRET` needed, no pickle deserialization attack surface. Lexical retrieval uses SQLite FTS5 BM25 when `use_bm25=true` (or enabled by decision routing). **Presence of `corpus.sqlite` is the marker of a built tenant** for query validation. Cross-node consistency within one Docker host requires `TENANT_DATA_ROOT` on a local POSIX filesystem (local Docker named volume). **Never put WAL `corpus.sqlite` on NFS/EFS/SMB or other network filesystems** — SQLite WAL relies on shared-memory mmap of the `-shm` file and POSIX byte-range locks, which are unreliable over network filesystems and cause DB corruption or `SQLITE_IOERR`. Multi-host deployments must not share WAL SQLite files (see §5 note and §7.2). |
| **Source files & dedup manifests** | `documents/` directory under tenant dir (`processed_files.txt`, `processed_hashes.txt`) | Tracked per tenant under `<TENANT_DATA_ROOT>/<tenant_id>/` via `TenantDataRegistry` (file SHA-256 hash manifest + persisted `.bm25_enabled` flag + per-tenant write locks, source files in `documents/`) plus staged job files in `.job_staging/`. | Multipart ingest is **incremental append by content hash** (`ingest_files`): new hashes are appended, duplicate hashes skipped, changed same-name files stored as `<stem>_<hash8><ext>` (matching Python `build_or_update_database`). JSON `/api/build` (`build_json_documents`) is replace-by-name. |
| **Document loaders** | `data_loader.py` (`.txt`, `.md`, `.pdf`, `.docx` paragraphs+tables, `.csv`, UTF-8 / GBK / GB18030 / Latin-1 fallback) | `loader.rs` (`lopdf` for PDF, `quick-xml` for DOCX XML text/tables, native CSV row expansion, `encoding_rs` for UTF-8+BOM → GB18030 → GBK → Latin-1 byte fallback) | Extensions `.txt`/`.md`/`.pdf`/`.docx`/`.csv` accepted case-insensitively; forbidden binary extensions (`.exe`, `.zip`, `.gz`, `.png`, `.jpg`, `.jpeg`, `.dll`, `.msi`, `.tar`) rejected with 422. Verified in black-box suite #06 (`txt/md/GBK/BOM-CSV/DOCX/PDF`). |
| **Ontology schema** | `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json` (atomic tmp-file replace) | **Same path & JSON format**: `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json` (`ontology.rs`) | Ontology files are portable between Python and Rust when `TENANT_DATA_ROOT` matches. |
| **Tenant & user accounts** | SQLite `auth.db` (`tenants`, `users` tables; `AUTH_DB_PATH`, default `./auth.db`), bcrypt password hashes, PyJWT HS256 tokens | **SQLite `AUTH_DB_PATH`** (default `./auth.db`, compose `/shared/auth/auth.db` on local `shared_data` volume, or `/app/tenant_data/auth.db` on `single_tenant_data` in single compose — both local named volumes, not NFS) with `tenants` and `users` tables; bcrypt hashes (password bytes truncated to 72 chars on char boundary like Python); `jsonwebtoken` HS256 JWT with `sub`, `tenant_id`, `exp` | Compatible schema, bcrypt hashes and HS256 claims (`AUTH_SECRET_KEY` / `BYRAG_AUTH_SECRET_KEY`), so existing `auth.db` files and tokens work as long as the secret and `AUTH_DB_PATH` match. |
| **Knowledge graph entities & relations** | Neo4j over Bolt (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`); `(:Entity {tenant_id, name, type, description, aliases, ...})` nodes and `[:RELATES {tenant_id, type, ...}]` edges; composite indexes on `(tenant_id, name)` and `(tenant_id, type)`; source stored as `<tenant_id>:<source>` in graph build | **Same Neo4j graph model** (`:Entity`, `:RELATES`, `tenant_id` property, same properties/Cypher patterns in `graph/mod.rs`), accessed over Neo4j **HTTP Transaction API** (`POST {NEO4J_HTTP_URL}` with header `Authorization: {NEO4J_HTTP_AUTH}` verbatim). Bolt `NEO4J_URI` (optional in `config.rs`; set to `bolt://neo4j:7687` in cluster compose) is used for the fast TCP reachability probe (`probe_tcp` on host:port, cached 10s). | **Neo4j data is shared and compatible** between Python and Rust pointing at the same Neo4j instance (verified against real `neo4j:5.26-community`). Neo4j 5.26+ is recommended. |
| **Per-tenant cache & corpus versions** | `TENANT_DATA_ROOT` files + in-memory dict + optional Redis (`runtime_cache.py`) | `TieredCache` (L1 in-memory + optional Redis L2 via `SETEX`/`GET`) and `CorpusVersions` (`byrag:ver:<tenant>` in Redis or local fallback); cache working dir `<TENANT_DATA_ROOT>/cache` | Configure `REDIS_URL` on every node for cross-node L2 cache hits and `corpus_version` reads. |

---

> ### SQLite WAL filesystem rule (critical deployment constraint)
> Both `auth.db` (`AUTH_DB_PATH`, `src/auth/mod.rs`) and per-tenant `corpus.sqlite`
> (`TENANT_DATA_ROOT/<tenant_id>/corpus.sqlite`, `src/corpus.rs`) open with
> `PRAGMA journal_mode = WAL` and `busy_timeout = 15000` (and process-wide cached connections).
> SQLite WAL **requires coherent shared-memory `mmap` on the `-shm` file and reliable POSIX
> byte-range locks**:
> - **Local filesystems** (local Docker named volumes like `shared_data`, `single_tenant_data`,
>   `redis_data`, or a host ext4/xfs/apfs path) on **a single machine** are safe for WAL.
> - **NFS, EFS, EFS-backed access points, SMB/CIFS and most network filesystems are NOT safe for
>   SQLite WAL** — `-shm` mmap coherency and lock semantics break under concurrency, causing
>   silent DB corruption or `SQLITE_IOERR` / `SQLITE_CANTOPEN` / `database is locked`.
>   **Do NOT bind-mount `/shared` (or set `AUTH_DB_PATH` / `TENANT_DATA_ROOT`) to NFS/EFS** for Rust.
>   This also rules out `docker-compose.cluster.yml`'s shared-NFS pattern for Rust's SQLite files.
> - **Multiple containers on the same Docker host** sharing one local named volume still share a
>   kernel page cache, so WAL works, but concurrent `api` replicas also keep per-tenant handles in
>   process-local caches and the job worker writes `<TENANT_DATA_ROOT>` directly — so stick to
>   single-host scaling or the multi-host pattern in §7.2.

---

## 6. Environment Variable Reference

### 6.1 Authentication & security
| Variable | Default (Python → Rust) | Description / parity notes |
| --- | --- | --- |
| `AUTH_SECRET_KEY` | unset (ephemeral random) in bare binary; **REQUIRED in both `docker-compose.rust*.yml`** | JWT HS256 signing secret. **Rust reads `BYRAG_AUTH_SECRET_KEY` first, then `AUTH_SECRET_KEY`** (`config.rs`). Set on every node; without it a random per-process secret is generated and tokens fail across replicas/restarts (`--scale api=2` gives cross-replica **401**). Cluster compose enforces `${AUTH_SECRET_KEY:?Set AUTH_SECRET_KEY ...}` (compose exits non-zero if unset/empty) and sets `AUTH_SECRET_KEY` on both `api` and `worker` (it does not pass `BYRAG_AUTH_SECRET_KEY`, so an `AUTH_SECRET_KEY` set via `.env`/`env_file` is never masked). Generate with `openssl rand -hex 32`. |
| `BYRAG_AUTH_SECRET_KEY` | — | Alias for `AUTH_SECRET_KEY` (higher precedence if both are set and non-empty). |
| `AUTH_DB_PATH` | `<cwd>/auth.db` → `./auth.db` | SQLite file for tenants and users (WAL mode). Cluster compose sets `/shared/auth/auth.db` and single compose `/app/tenant_data/auth.db` on **local Docker named volumes** (`shared_data` / `single_tenant_data` — host-local filesystem, WAL-safe on one Docker host). Do **not** point `AUTH_DB_PATH` at NFS/EFS/SMB. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` (min 1) | Access-token lifetime in minutes (JWT `exp`). |
| `BYRAG_ALLOW_ANON` | off (`0`) → `0` (off) | When `1` or `true`, requests without `Authorization` header are treated as the `anonymous` tenant. Keep `0` in production. |
| `BYRAG_BCRYPT_COST` | — (Rust extra) | bcrypt cost factor (default `12`, clamped 4..15). |
| `PICKLE_HMAC_SECRET` | — (Python only) | HMAC key for `secure_pickle.py` loading `.pkl` corpus files. **Unused by Rust** (no pickle files are written or read). |

### 6.2 LLM (native `openai_responses`, `openai_compatible` and `azure_openai` — all supported)
`config.rs` resolves `LlmProvider` exactly like Python `azure_client._resolve_provider`:

1. **Explicit `LLM_PROVIDER`** (case-insensitive, trimmed):
   - `azure_openai` or `azure` → **AzureOpenAi** (native Azure Chat Completions).
   - `openai_compatible`, `openai`, `chat`, `chat_completions` → **OpenAiCompatible**.
   - Anything else (`openai_responses`, `responses`, unknown strings) → **OpenAiResponses** (Responses API).
2. **`LLM_PROVIDER` unset**:
   - If `LLM_BASE_URL` is non-empty: selects **OpenAiCompatible** when `LLM_USE_RESPONSES_API=0` (exact string `"0"`), otherwise **OpenAiResponses**.
   - Else if `AZURE_OPENAI_ENDPOINT` is non-empty: auto-detects **AzureOpenAi**.
   - Else: defaults to **OpenAiResponses**.

For **AzureOpenAi**, `base_url` is `AZURE_OPENAI_ENDPOINT` (falling back to `LLM_BASE_URL`),
`api_key` is read from **`AZURE_OPENAI_API_KEY`** (not `LLM_API_KEY`), and `model` is `LLM_MODEL` or `DEPLOYMENT_NAME`.
`LlmConfig::is_configured()` for `azure_openai` requires `base_url` + `model` + non-empty `AZURE_OPENAI_API_KEY`
(so `/graph/ontology/suggest` etc. report not-configured if the Azure key is missing).

| Variable | Default | Description / parity notes |
| --- | --- | --- |
| `LLM_PROVIDER` | auto (see above; fallback `openai_responses`) | `openai_responses` (`POST {LLM_BASE_URL}/responses`, SSE `response.output_text.delta`), `openai_compatible` (`POST {LLM_BASE_URL}/chat/completions`, SSE `choices[0].delta.content`), or **`azure_openai` / `azure`** (`POST {endpoint}/openai/deployments/<model>/chat/completions?api-version=<ver>`, header `api-key`). |
| `LLM_BASE_URL` | unset | Base URL of OpenAI(-compatible) service (typically ending in `/v1`). Used for `openai_responses` and `openai_compatible`. With `azure_openai` it is only a fallback if `AZURE_OPENAI_ENDPOINT` is unset. |
| `LLM_USE_RESPONSES_API` | `1` behavior | When `LLM_PROVIDER` is unset and `LLM_BASE_URL` is set, `LLM_USE_RESPONSES_API=0` selects `openai_compatible` (Chat Completions), matching Python. |
| `LLM_API_KEY` | `""` | Sent as `Authorization: Bearer <key>` for `openai_responses` / `openai_compatible` when non-empty. **Ignored for `azure_openai`** (Azure uses `AZURE_OPENAI_API_KEY` in `api-key` header). |
| `LLM_MODEL` / `DEPLOYMENT_NAME` | `LLM_MODEL` first, else `DEPLOYMENT_NAME` | Model name / deployment name. Both are read by `config.rs` (`LLM_MODEL` takes precedence when both set). For `azure_openai` this is the `<deployment>` path segment in `/openai/deployments/<model>/chat/completions` (when `AZURE_OPENAI_ENDPOINT` is already deployment-scoped containing `/openai/deployments/`, that base path is used directly and `/chat/completions?api-version=...` is appended). |
| `AZURE_OPENAI_ENDPOINT` | unset | Native Azure endpoint, e.g. `https://<resource>.openai.azure.com` (trailing slashes stripped). Also triggers auto-detection of `azure_openai` when `LLM_PROVIDER` and `LLM_BASE_URL` are unset. |
| `AZURE_OPENAI_API_KEY` | unset | Sent as **`api-key: <key>`** header (no `Authorization: Bearer` header is sent for `azure_openai`). Required for `azure_openai` `is_configured()`. |
| `AZURE_OPENAI_API_VERSION` | `2024-10-21` | Query parameter `api-version` appended to Azure Chat Completions URLs. |
| `AZURE_OPENAI_TIMEOUT` / `AZURE_OPENAI_MAX_RETRIES` | — | Python-only; Rust uses `LLM_TIMEOUT` and `LLM_MAX_RETRIES` for all LLM providers. |
| `LLM_REASONING_EFFORT` | `low` | Sent as `reasoning: {effort}` for Responses API (`minimal`/`low`/`medium`/`high`). Reasoning model names (`gpt-5*`, `o1*`, `o3*`, `o4*`, names containing `muse`) receive `max_completion_tokens` (chat) / `max_output_tokens` floor of 1024 and omit `temperature`. |
| `LLM_TIMEOUT` | `1200` (20 min; Python original `120`) | Per-request LLM HTTP timeout in seconds (also used by streaming; allows complex multi-step reasoning/tool schedules to complete). |
| `LLM_MAX_RETRIES` | `2` (clamped 0..5) | Additional retry attempts on 429 / 5xx / transport errors with backoff+jitter. |
| `ANSWER_MAX_TOKENS` | `1024` (64..32768) | Maximum output tokens for final answers. |
| `AZURE_OPENAI_EMBEDDING_MODEL` | Python embedding fallback | Not read by Rust; use remote `EMBEDDING_*` (see 6.3). |

### 6.3 Embedding, Rerank, Decision & Local Model Defaults
| Variable | Default (Python → Rust) | Description / parity notes |
| --- | --- | --- |
| `EMBEDDING_BASE_URL` | unset → unset | OpenAI-compatible embedding base URL; Rust calls `POST {EMBEDDING_BASE_URL}/embeddings` (joins `embeddings` cleanly). **Required for `/api/build` and `/api/jobs/build`** (503 when unset). Unset at query time → vector channels skipped, BM25 still works if corpus is built. |
| `EMBEDDING_API_KEY` | `""` | `Authorization: Bearer` for embedding service when non-empty. |
| `EMBEDDING_MODEL` | `jinaai/jina-embeddings-v5-omni-small` | Embedding model name. Vector dimension must match `QDRANT_VECTOR_SIZE` (default 1024 for Jina v5 small). |
| `EMBEDDING_QUERY_PREFIX` | `""` | Prepended to **queries** (not documents), e.g. `"Query: "` for Jina v5. Trailing spaces are preserved; server-side only (client `vectorizer_params` is rejected with HTTP 422 per PR #2). |
| `EMBEDDING_BATCH_SIZE` | `64` (1..512) | Number of texts per embedding HTTP batch. |
| `EMBEDDING_TIMEOUT` | `180` | Embedding HTTP timeout in seconds. |
| `EMBEDDING_MAX_WORKERS` | `4` (1..64) | Shared gate on concurrent upstream `/embeddings` HTTP requests across ALL callers (queries, builds, `byrag-mem` vector recall; also accepts `EMBEDDING_MAX_CONCURRENCY` for `byrag-mem` / `byrag-vector`). Overridable in code via `EmbeddingClient::with_max_concurrency` / `MemoryVectorIndex::with_max_concurrency`. |
| `EMBEDDING_COALESCE_WINDOW_MS` | `8` (0..1000; `byrag-mem` / `byrag-vector`) | Coalescing window that merges concurrent single-query embedding cache misses into ONE batched `/embeddings` request (avoids upstream lock pileup under concurrency). Set `0` to disable coalescing. |
| `EMBEDDING_COALESCE_MAX_BATCH` | `16` (1..2048; `byrag-mem` / `byrag-vector`) | Maximum number of query texts merged into one coalesced `/embeddings` request. |
| `EMBEDDING_PRIMING_TIMEOUT_MS` | 60% of request `timeout_ms`, clamped to 1500..3600 ms (`byrag-mem` batch retrieve) | Budget allowed for one batched embedding priming step per `/v1/memory/retrieve`, so all lanes share the primed vectors instead of re-embedding individually on timeout. |
| `RERANK_BASE_URL` | unset | Cross-encoder base URL; Rust posts to `{RERANK_BASE_URL}/rerank` (set `RERANK_BASE_URL=http://host:port/v1` like Python — **not** including `/rerank`). |
| `RERANK_API_KEY` | `""` | `Authorization: Bearer` for reranker. |
| `RERANK_MODEL` | `jinaai/jina-reranker-v3.5` | Reranker model name. |
| `RERANK_TIMEOUT` | `45` | Rerank HTTP timeout in seconds. Fail-open (RRF order used on error). |
| `DECISION_API_URL` | unset | NVIDIA Nemotron Decision endpoint URL (e.g. `http://host:8031/decide`), used for zero-token routing (only when `auto_route=true`) and groundedness checks (`check_groundedness=true`). Unset = decision features disabled. |
| `DECISION_MODEL` | `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` | Label reported in `/api/cluster/status` `models.decision.model` (read dynamically from env; blank/unset falls back to the default). Does not change the decision client request body (which posts `{state, questions}` without a model field). |
| `DECISION_API_KEY` | `""` | Token/key for decision service. |
| `DECISION_TIMEOUT` | `13.5` | Total decision call budget in seconds. |
| `DECISION_MAX_RETRIES` | `2` (0..5) | Extra attempts on transient failure. |
| `DEFAULT_LOCAL_MODEL_NAME` | `all-MiniLM-L6-v2` | Stored in `CompatConfig.default_local_model_name` for metadata parity; Rust runs **remote** `EMBEDDING_BASE_URL` embeddings (no local `sentence-transformers`/PyTorch). |
| `DEFAULT_LOCAL_DEVICE` | `cpu` | Stored in `CompatConfig.default_local_device` for metadata parity; no local PyTorch device used. |
| `QUESTION_GEN_MAX_TOKENS` | `300` (Python) | Python Q2Q prompt max tokens; Rust sets Q2Q `max_tokens: 300` directly in `build::generate_questions`. |

### 6.4 Qdrant
| Variable | Default | Description |
| --- | --- | --- |
| `QDRANT_URL` | unset | Base URL of Qdrant REST API, e.g. `http://qdrant:6333`. Required for `/api/build` and vector channels. |
| `QDRANT_API_KEY` | `""` in bare binary; **required in both compose files** | API key (sent only when non-empty). Compose sets Qdrant server `QDRANT__SERVICE__API_KEY` and passes the same `QDRANT_API_KEY` to `api` (and `worker` in cluster compose) with `QDRANT_AUTH_MODE=auto`, which selects the `api-key` header for direct `http://qdrant:6333` URLs. Generate with `openssl rand -hex 24`. |
| `QDRANT_AUTH_MODE` | `auto` | `auto`: URLs with a `qdrant` path segment use `Authorization: Bearer`, direct URLs use `api-key` header. Explicit `bearer` or `api-key` (`api_key`) overrides detection. (`""` / unrecognized → `auto`.) |
| `QDRANT_DOCUMENTS_COLLECTION` | `byrag_documents` | Collection for chunk vectors. |
| `QDRANT_QUESTIONS_COLLECTION` | `byrag_questions` | Collection for generated question vectors. |
| `QDRANT_VECTOR_SIZE` | `1024` (1..65536) | Vector dimension used when creating collections and validating query vectors. **Must match your embedding model's dimension.** |
| `QDRANT_TIMEOUT` | `9` | Qdrant HTTP request timeout in seconds. |
| `QDRANT_ENSURE_COLLECTIONS` | `1` (anything except `0` is true) | Checked by `byrag-rag-server` at startup (`main.rs`): best-effort create both collections with Cosine distance. Failures log a warning and do not block startup. |

### 6.5 Neo4j
| Variable | Default | Description |
| --- | --- | --- |
| `NEO4J_HTTP_URL` | unset (Python used Bolt only) | **Required for graph queries in Rust** (`is_configured()` checks `NEO4J_HTTP_URL` is non-empty). Full HTTP transactional endpoint URL, e.g. `http://neo4j:7474/db/neo4j/tx/commit`. |
| `NEO4J_HTTP_AUTH` | unset | **Sent verbatim as the `Authorization` header value** by `Neo4jClient` (`self.config.http_auth.expose()`) whenever non-empty. Must include the scheme: `Basic <base64(NEO4J_USER:NEO4J_PASSWORD)>` for bundled Neo4j, or `Bearer <token>` for an auth gateway. Generate manually with `printf 'Basic %s' "$(printf '%s:%s' "$NEO4J_USER" "$NEO4J_PASSWORD" \| base64)"`. **Both bundled compose files compute this automatically** when `NEO4J_HTTP_AUTH` is unset/empty (see §6.9 and §7). `config.rs` itself does not synthesize it from `NEO4J_USER`/`NEO4J_PASSWORD` — when running a binary natively, set `NEO4J_HTTP_AUTH` explicitly. |
| `NEO4J_URI` | unset in `config.rs` (`bolt://neo4j:7687` in cluster compose; `bolt://localhost:7687` typical Python) | Bolt URI. Rust does not run Bolt queries; `parse_bolt_uri` extracts host/port for a fast TCP reachability probe (`is_reachable`, 800ms timeout, cached ~10s; also skipped once a Cypher query succeeds in-process). If `NEO4J_URI` is unset, `is_reachable()` returns `true` whenever `NEO4J_HTTP_URL` is configured. |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / **none (required)** — compose enforces `${NEO4J_PASSWORD:?Set NEO4J_PASSWORD ...}` (no `password123` fallback) | Used by the **bundled Neo4j container** (`NEO4J_AUTH=${NEO4J_USER:-neo4j}/${NEO4J_PASSWORD}`) and passed to API/worker containers by compose so the entrypoint wrapper derives `NEO4J_HTTP_AUTH`. Use a strong password without `/` (e.g. `openssl rand -hex 24`) so the `user/password` delimiter stays unambiguous and `Basic base64(user:password)` matches. Rust `Neo4jClient` itself only reads `NEO4J_HTTP_AUTH`. |
| `NEO4J_TIMEOUT` | `15` s | HTTP transaction request timeout in seconds. |
| `NEO4J_CONNECTION_TIMEOUT` (default `5.0`), `NEO4J_MAX_CONNECTION_POOL_SIZE` (default `50`) | Python Bolt driver settings | Replaced in Rust by pooled HTTP `reqwest::Client` with `NEO4J_TIMEOUT`. |

### 6.6 Storage, Ingestion & Graph Bounds
| Variable | Default | Description |
| --- | --- | --- |
| `TENANT_DATA_ROOT` | `./tenant_data` (Python `tenant_data/`) | Root directory of per-tenant storage (`<root>/<tenant_id>/corpus.sqlite`, `ontology.json`, manifests, `.job_staging/`). Within one Docker host compose mounts `/shared/tenant_data` on `/shared` via the **local** named volume `shared_data` (host-local filesystem — safe for SQLite WAL). **Do NOT put `TENANT_DATA_ROOT` (or `AUTH_DB_PATH`) on NFS/EFS/SMB** when files are in SQLite WAL mode (`corpus.rs` and `auth/mod.rs` force `PRAGMA journal_mode = WAL`): WAL requires coherent `mmap` of `-shm` and POSIX locks that network filesystems do not reliably provide → silent corruption or I/O errors. Multi-machine clusters must not share WAL SQLite files across hosts (see §7.2). |
| `MAX_FILE_SIZE_MB` | `30` (1..4096) | Per-file upload limit in MiB **actually enforced** by `parse_multipart_upload` (and `/graph/build-file`) with **413** `"File ... exceeds N MB limit"` (matches Python `MAX_FILE_SIZE` = 30 MiB). |
| `MAX_UPLOAD_BYTES` | `MAX_FILE_SIZE_MB` × MiB (default 30 MiB = `31457280` bytes; clamped 1..1e9) | Read into `BuildConfig.max_upload_bytes` (`config.rs`: `env.number("MAX_UPLOAD_BYTES", env.number("MAX_FILE_SIZE_MB", 30.0) * 1024.0 * 1024.0)`). The per-file upload limit honors both `MAX_UPLOAD_BYTES` and `MAX_FILE_SIZE_MB` (`MAX_UPLOAD_BYTES` defaults to `MAX_FILE_SIZE_MB` × MiB, so setting either tighter lowers the effective per-file cap). |
| `MAX_DOCUMENT_CHARS` | `2000000` (up to 50M) | Maximum extracted characters per document (`validate_text_documents` / `build::validate` → 422). |
| `MAX_CHUNKS_PER_BUILD` | `5000` (1..100000) | Maximum total chunks per build (`check_logical_chunk_budget` → 422). |
| `QUESTION_GEN_MAX_PER_CHUNK` | `3` (0..10) | Max generated Q2Q questions per chunk (0 disables). |
| `QUESTION_GEN_CONCURRENCY` | `4` (1..16) | Concurrent Q2Q generation calls (`BuildConfig`). Python `QUESTION_GEN_WORKERS` is **not** read by Rust; compose passes `QUESTION_GEN_CONCURRENCY` (`6` on workers). |
| `GRAPH_CONTEXT_MAX_RELATIONS` | `50` (1..500) | Max graph relations injected into retrieval context. |
| `GRAPH_CONTEXT_MAX_CHARS` | `4000` (200..20000) | Max character budget of graph context summary. |
| `GRAPH_CONTEXT_MAX_SEEDS` | `4` (1..20) | Max seed entities expanded per query. |
| `GRAPH_BUILD_CHUNK_SIZE` | `4000` (200..50000) | Character chunk size for graph entity/relation extraction. |
| `GRAPH_BUILD_MAX_CHUNKS` | **500** (range 1..500) | Max chunks processed in one graph build. A `/graph/build`, `/graph/build-file` or `/api/jobs/graph-build` text whose chunks exceed this limit is rejected with **HTTP 422** (never silently truncated). |
| `GRAPH_BUILD_CONCURRENCY` | `4` (1..16) | Concurrent graph extraction calls. |
| `FAISS_HNSW_THRESHOLD` / `FAISS_HNSW_M` / `FAISS_HNSW_EF_CONSTRUCTION` / `FAISS_HNSW_EF_SEARCH` / `TENANT_CACHE_MAX_SIZE` | Python FAISS & index-LRU tuning | Replaced by Qdrant's vector index in Rust (`faiss_hnsw_threshold` is only echoed for display in `/api/cluster/status` `vector_engine`). |

### 6.7 Cache, Redis, Jobs & Cluster
| Variable | Default | Description |
| --- | --- | --- |
| `REDIS_URL` | unset in bare binary; `redis://:${REDIS_PASSWORD}@redis:6379/0` in cluster compose | When non-empty, enables L2 Redis answer cache and shared `corpus_version` (`byrag:ver:<tenant>`). Cluster compose passes `redis://:<REDIS_PASSWORD>@redis:6379/0` (standard Redis URL password-only auth, supported by Rust `redis` crate and Python `redis.Redis.from_url`). Also enables standalone `byrag-worker` to start even without `JOB_BACKEND=redis`. |
| `QUERY_CACHE_TTL_SECS` / `QUERY_CACHE_TTL_SECONDS` | `300` | Query cache TTL in seconds (`QUERY_CACHE_TTL_SECS` takes precedence). `0` disables query caching. |
| `QUERY_CACHE_CAPACITY` / `QUERY_CACHE_SIZE` | `512` | L1 query cache capacity. `config.rs` reads `env.number("QUERY_CACHE_CAPACITY", env.number("QUERY_CACHE_SIZE", 512.0))` (clamped 1..1e6) — **both are read**, `QUERY_CACHE_CAPACITY` wins when both are set. (In addition, `TieredCache::new` checks `QUERY_CACHE_SIZE` directly for its own `L1Store` sizing, falling back to `capacity`.) |
| `EMBED_CACHE_SIZE` | `2048` | Used by `TieredCache::with_redis` to size its L1 embedding store (`unwrap_or(2048)`). |
| `DISABLE_QUERY_CACHE` | `0` | `1` or `true` sets cache TTL to 0 and marks `disable_query_cache` in `CompatConfig`. |
| `JOB_BACKEND` | `local` | `local` = in-process pool (`JobQueue::from_env` picks Redis only when `JOB_BACKEND` equals `redis` case-insensitively). For standalone `byrag-worker`, `JOB_BACKEND=redis` or `REDIS_URL` must be set. |
| `LOCAL_JOB_WORKERS` | `4` | In-process local job pool thread count / semaphore permits (`jobs::local_workers()`). |
| `NODE_ID` | `<hostname>-<pid>` (`HOSTNAME` env or `/etc/hostname` fallback) | Unique node identifier reported as `/api/cluster/status` `node_id` via the unified `crate::util::node_id()` helper (`http_compat.rs` no longer keeps a separate `node_id()` copy) and used for `job.worker_id` and worker heartbeat key `byrag:workers:hb:<NODE_ID>`. Set distinct values when running multiple local workers on one host. |
| `NODE_ROLE` | `hybrid` | Reported in `/api/cluster/status` (`api` on cluster API nodes, `hybrid` on single compose, `worker` on worker containers in compose). |

### 6.8 HTTP, CORS, Rate Limits, Web Console & Logging
| Variable | Default | Description |
| --- | --- | --- |
| `BYRAG_BIND` | fallback `0.0.0.0:{PORT}` or `0.0.0.0:8000` | Full `host:port` bind address inside the process (takes precedence over `PORT`). `Dockerfile.rust` and compose set `BYRAG_BIND=0.0.0.0:8000` so Docker port forwarding works, while compose publishes host ports on **loopback only** by default via `${BIND_ADDR:-127.0.0.1}:...` (see §6.9 / §7). |
| `PORT` | `8000` | Numeric port alternative when `BYRAG_BIND` is unset (`0.0.0.0:<PORT>`). |
| `ALLOWED_ORIGINS` | `""` (CORS disabled) | Comma-separated allowed origins, e.g. `https://app.example.com,https://admin.example.com`. Empty list = CORS off. Explicit origins allow credentials; if `*` is present, `Access-Control-Allow-Origin` is `*` and `allow_credentials` is forced off (never reflects arbitrary Origin with credentials). |
| `DISABLE_RATE_LIMIT` | `0` | `1` or `true` disables all rate limiting (public auth per-client limits and query/build per-tenant limits). |
| `BYRAG_TRUST_PROXY` | `0` | `1` or `true` allows `X-Forwarded-For` to be used for public auth rate limits ONLY when the direct socket peer is loopback (behind a trusted local reverse proxy). Default ignores `X-Forwarded-For` completely. |
| `RATE_LIMIT_QUERY_PER_MINUTE` | `60` (1..100000) | Per-tenant query rate limit (per minute) on `/api/query` and `/api/query/stream`. |
| `RATE_LIMIT_BUILD_PER_MINUTE` | `15` (1..100000) | Per-tenant build rate limit (per minute) on `/api/build`, `/api/build/upload`, `/api/build-url` and `/graph/build`. |
| `BYRAG_STATIC_DIR` | searched in order: `BYRAG_STATIC_DIR` → crate `../../static` (repo `static/`) → `<cwd>/static` → `/app/static` | Directory containing `index.html` and static assets for `/` and `/static/*` (`static_web.rs` `static_dir_candidates()`). `Dockerfile.rust` sets `BYRAG_STATIC_DIR=/app/static` and copies `static/` there. |
| `RUST_LOG` | `byrag_rag=info,info` (`main.rs`), `info` (`byrag-worker`) | `tracing_subscriber` `EnvFilter` string, e.g. `byrag_rag=debug,info` or `warn`. |

### 6.9 Compose interpolation variables (used by `docker-compose.rust*.yml`, not read by Rust directly)
| Variable | Default / requirement in compose | Purpose |
| --- | --- | --- |
| `AUTH_SECRET_KEY` | **REQUIRED** (`${AUTH_SECRET_KEY:?...}`, no default) in both cluster and single compose | Shared JWT HS256 signing key on `api` (and `worker` in cluster compose). Generate with `openssl rand -hex 32`. Compose fails fast (non-zero exit, `required variable AUTH_SECRET_KEY is missing a value`) when unset or empty. |
| `REDIS_PASSWORD` | **REQUIRED** (`${REDIS_PASSWORD:?...}`) in `docker-compose.rust.yml` (not used in single compose — single runs without Redis) | Password for Redis `--requirepass`, injected into container `REDIS_PASSWORD` env and embedded into `REDIS_URL` default `redis://:${REDIS_PASSWORD}@redis:6379/0`. Use **URL-safe alphanumeric/hex** (`openssl rand -hex 24`) so no URL-encoding is needed. Healthcheck runs `CMD-SHELL` `REDISCLI_AUTH="$$REDIS_PASSWORD" redis-cli ping \| grep -q PONG` (passes auth, never prints a password warning, and never returns healthy on `NOAUTH`). |
| `REDIS_MAXMEMORY` | `2gb` (cluster only) | Redis `--maxmemory` limit paired with `--maxmemory-policy volatile-lru`. |
| `NEO4J_PASSWORD` | **REQUIRED** (`${NEO4J_PASSWORD:?...}`, no `password123` fallback) in both compose files | Neo4j password for `NEO4J_AUTH` and automatic `NEO4J_HTTP_AUTH` derivation. Generate `openssl rand -hex 24` (avoid `/`). |
| `NEO4J_USER` | `neo4j` | Neo4j username (bundled `neo4j:5.26-community` requires `neo4j` as initial user). |
| `QDRANT_API_KEY` | **REQUIRED** (`${QDRANT_API_KEY:?...}`) in both compose files | Sets Qdrant `QDRANT__SERVICE__API_KEY` and client `QDRANT_API_KEY` (same value on `api`/`worker`) so bundled Qdrant requires `api-key` header auth. Generate `openssl rand -hex 24`. |
| `BIND_ADDR` | `127.0.0.1` (loopback) | Host IP prefix for published `api` ports (`${BIND_ADDR:-127.0.0.1}:8000-8009:8000` in cluster, `${BIND_ADDR:-127.0.0.1}:8000:8000` in single). Data-store host ports (`6379`, `7474`, `7687`, `6333`, `6334`) are always bound to `127.0.0.1` only. Set `BIND_ADDR=0.0.0.0` for `api` only when putting Caddy/Nginx/TLS/auth in front and firewalling host ports. |
| `NEO4J_HEAP_INITIAL` / `NEO4J_HEAP_MAX` / `NEO4J_PAGECACHE` | `1G` / `4G` / `2G` (cluster), fixed `1G` / `2G` / `1G` (single) | Neo4j JVM heap and pagecache sizing (`NEO4J_server_memory_*` envs). |

Both compose files load `.env` via `env_file: [{path: .env, required: false}]` into containers, while Compose's
`${VAR}` interpolations read the shell environment and `.env` in the compose project directory. Because
`AUTH_SECRET_KEY`, `REDIS_PASSWORD`, `NEO4J_PASSWORD` and `QDRANT_API_KEY` use `:?` (required, non-empty),
**`.env` must be filled in (or the variables exported) before `docker compose up` / `config` / `run`**.
`NEO4J_HTTP_AUTH` defaults to `${NEO4J_HTTP_AUTH:-}` (empty string unless explicitly set), and a small
`/bin/sh` wrapper in `entrypoint` of `api` and `worker` computes:

```sh
if [ -z "${NEO4J_HTTP_AUTH:-}" ]; then
  NEO4J_HTTP_AUTH="Basic $(printf '%s:%s' "${NEO4J_USER:-neo4j}" "${NEO4J_PASSWORD}" | base64 | tr -d '\r\n')"
  export NEO4J_HTTP_AUTH
fi
exec "$@"
```

With `NEO4J_PASSWORD` provided, compose works with bundled Neo4j out of the box without a separate
`NEO4J_HTTP_AUTH`, while an explicit `NEO4J_HTTP_AUTH` (`Basic ...` or `Bearer ...`) always wins.

> **Host loopback binding vs. inter-container traffic**: publishing `"127.0.0.1:6379:6379"` restricts
> **host** port access to processes on the Docker host only. Containers on the Compose network still reach
> each other directly at `redis:6379`, `neo4j:7687` / `neo4j:7474`, `qdrant:6333` over the internal bridge
> network (protected by their passwords / API keys, never exposed to the LAN).

> **`.env` tip for native vs. Compose runs**: `env_file: .env` injects `.env` values into containers, which
> take precedence over `${VAR:-default}` interpolation defaults when non-empty. `.env.example` therefore
> leaves `QDRANT_URL`, `NEO4J_HTTP_URL`, `NEO4J_URI` and `NEO4J_HTTP_AUTH` commented out (or empty) so Compose
> containers use `http://qdrant:6333` and `http://neo4j:7474/db/neo4j/tx/commit` rather than `localhost`
> (which inside a container would refer to the container itself). `.env.example` also leaves
> `AUTH_SECRET_KEY`, `REDIS_PASSWORD`, `NEO4J_PASSWORD` and `QDRANT_API_KEY` as empty placeholders — fill them
> with `openssl rand` output before starting compose. If you copy `.env` for native host runs, uncomment
> `localhost` URLs only when running natively (or pass explicit container overrides), and for native Redis
> runs include the password in `REDIS_URL` (`redis://:<REDIS_PASSWORD>@localhost:6379/0`).

---

## 7. Multi-Node Cluster Topology & Runbooks

### 7.1 Single machine, zero external model/infra services (native binary)
- `byrag-rag-server` with defaults (no `REDIS_URL`, `JOB_BACKEND=local`, `QDRANT_URL` unset, `NEO4J_HTTP_URL` unset):
  - Works out of the box: Web Console `/` & `/static/*`, registration/login/JWT (`form` or JSON), `/api/health`, `/metrics`, `/api/corpus/stats`, `/api/questions`, `/api/corpus` (DELETE), ontology schema CRUD/presets, and local thread-pool job plumbing.
  - **`POST /api/build` and `/api/jobs/build` require `EMBEDDING_BASE_URL` and `QDRANT_URL`** (return `503` otherwise), because chunks are always indexed into Qdrant alongside SQLite FTS5.
  - Querying an unbuilt tenant returns **400** `"Missing required files: ... Please rebuild the database."`.
  - Graph endpoints that require Neo4j return **503** when `NEO4J_HTTP_URL` is unset; read-only `/graph/health` returns `{configured: false, neo4j_available: false, uri: null, error: "not configured"}`, and `/graph/stats`, `/graph/data`, `/graph/documents`, `/graph/dedup/candidates` return graceful `200` empty payloads with `neo4j_available: false`.
- Single machine with bundled Neo4j + Qdrant containers (no Redis) via `docker-compose.rust.single.yml`:
  - `AUTH_SECRET_KEY`, `NEO4J_PASSWORD` and `QDRANT_API_KEY` are **required** (compose fails fast if missing):

    ```bash
    export AUTH_SECRET_KEY="$(openssl rand -hex 32)"
    export NEO4J_PASSWORD="$(openssl rand -hex 24)"
    export QDRANT_API_KEY="$(openssl rand -hex 24)"
    # Or write the same four lines (plus LLM_* / EMBEDDING_* / QDRANT_VECTOR_SIZE) into .env.
    docker compose -f docker-compose.rust.single.yml up -d --build
    ```

  - Uses `JOB_BACKEND=local`, `REDIS_URL=""`, `NEO4J_HTTP_URL=http://neo4j:7474/db/neo4j/tx/commit`, `QDRANT_URL=http://qdrant:6333`, `QDRANT_AUTH_MODE=auto` with `QDRANT_API_KEY` matching `QDRANT__SERVICE__API_KEY`, and automatic `NEO4J_HTTP_AUTH`.
  - Web console is published on **loopback only**: `http://127.0.0.1:8000/` (`ports: ["${BIND_ADDR:-127.0.0.1}:8000:8000"]`); Neo4j `7474`/`7687` and Qdrant `6333` also bind to `127.0.0.1` only. `TENANT_DATA_ROOT=/app/tenant_data` and `AUTH_DB_PATH=/app/tenant_data/auth.db` live on the local named volume `single_tenant_data` (local filesystem — SQLite WAL safe; never back it with NFS/EFS).
  - Remember to set `LLM_*` and `EMBEDDING_*` to reachable endpoints (e.g. host services via `host.docker.internal`) and `QDRANT_VECTOR_SIZE` to match your embedding model's dimension. Set `BIND_ADDR=0.0.0.0` only behind a reverse proxy / firewall.

### 7.2 Cluster compose (`docker-compose.rust.yml`), secrets, ports, Redis & storage rules
`docker-compose.rust.yml` mirrors `docker-compose.cluster.yml` and adds `qdrant` (since Rust vectors live in Qdrant, not in local FAISS files on `/shared`).

#### Required secrets (generate locally — never commit real secrets)
Compose fails fast (`${VAR:?...}`, non-zero exit before starting anything) when any of these is unset or empty:

```bash
cp .env.example .env
# Fill in .env (or export in your shell):
#   AUTH_SECRET_KEY=$(openssl rand -hex 32)   # JWT HS256 key shared by EVERY api and worker process
#   REDIS_PASSWORD=$(openssl rand -hex 24)    # URL-safe hex -> redis://:${REDIS_PASSWORD}@redis:6379/0
#   NEO4J_PASSWORD=$(openssl rand -hex 24)    # Neo4j password (avoid '/' so NEO4J_AUTH stays unambiguous)
#   QDRANT_API_KEY=$(openssl rand -hex 24)    # Qdrant QDRANT__SERVICE__API_KEY + client api-key header
#   LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY / LLM_MODEL  (or AZURE_OPENAI_* for azure_openai)
#   EMBEDDING_BASE_URL / EMBEDDING_API_KEY / EMBEDDING_MODEL / QDRANT_VECTOR_SIZE / RERANK_* / DECISION_*
docker compose -f docker-compose.rust.yml config   # verify interpolation (no secrets printed to logs by Rust)
docker compose -f docker-compose.rust.yml up -d --build --scale api=2 --scale worker=3
```

Why `AUTH_SECRET_KEY` is mandatory here: `config.rs` treats `BYRAG_AUTH_SECRET_KEY` / `AUTH_SECRET_KEY` as optional
and otherwise generates a **random per-process secret**. With `--scale api=2`, replica A would sign a token that
replica B rejects with **401 Unauthorized**. Cluster compose requires `AUTH_SECRET_KEY` and injects the exact
same value into every `api` and `worker` container. (It deliberately does not set `BYRAG_AUTH_SECRET_KEY`, so
setting `BYRAG_AUTH_SECRET_KEY` explicitly in `.env` via `env_file` still takes precedence as `config.rs` documents.)

#### Services started & host port exposure
- `redis` (`redis:7-alpine`, AOF `--appendonly yes`, `--requirepass ${REDIS_PASSWORD}`, `--maxmemory ${REDIS_MAXMEMORY:-2gb}`, **`--maxmemory-policy volatile-lru`**, password-protected `CMD-SHELL` healthcheck `REDISCLI_AUTH="$$REDIS_PASSWORD" redis-cli ping | grep -q PONG`, host port `127.0.0.1:6379:6379`, local volume `redis_data`).
  - **`volatile-lru` rationale**: it evicts **only keys that have a TTL set**. Queue lists (`byrag:jobs:queue`, `byrag:jobs:tenant:<tid>`) and corpus version counters (`byrag:ver:*`) have **no TTL** and are therefore **never evicted**, even under memory pressure. Among TTL'd keys, L2 query cache (300s) and worker heartbeats (20s) expire far sooner than job records (`byrag:jobs:state:*`, 86400s). Never switch this back to `allkeys-lru`, which would evict queue lists and silently drop jobs. Size `REDIS_MAXMEMORY` well above peak cache + active job-state data.
  - **`REDIS_PASSWORD` format**: keep it URL-safe hex/alphanumeric (`openssl rand -hex 24`) because it is interpolated directly into `redis://:${REDIS_PASSWORD}@redis:6379/0` without percent-encoding.
- `neo4j` (`neo4j:5.26-community`, `NEO4J_AUTH=${NEO4J_USER:-neo4j}/${NEO4J_PASSWORD}` — `NEO4J_PASSWORD` required, no `password123` default, heap/pagecache envs, `wget` HTTP healthcheck on `:7474`, host ports `127.0.0.1:7474:7474` and `127.0.0.1:7687:7687`, volume `neo4j_data`).
- `qdrant` (`qdrant/qdrant:v1.15.5`, REST `127.0.0.1:6333:6333` / gRPC `127.0.0.1:6334:6334`, `QDRANT__SERVICE__API_KEY=${QDRANT_API_KEY}` required, TCP healthcheck, volume `qdrant_data`). Bundled Qdrant **requires** `api-key` auth; `api`/`worker` get the same `QDRANT_API_KEY` and `QDRANT_AUTH_MODE=auto` (`api-key` header for `http://qdrant:6333`).
- `api` (built from `Dockerfile.rust`, `image: byrag-rust:latest`, `command: ["/usr/local/bin/byrag-rag-server"]`, `ports: ["${BIND_ADDR:-127.0.0.1}:8000-8009:8000"]`, `NODE_ROLE=api`, `JOB_BACKEND=redis`, `AUTH_SECRET_KEY` required, `REDIS_URL=redis://:${REDIS_PASSWORD}@redis:6379/0`, `QDRANT_URL=http://qdrant:6333`, `QDRANT_API_KEY`, `NEO4J_HTTP_URL=http://neo4j:7474/db/neo4j/tx/commit`, `TENANT_DATA_ROOT=/shared/tenant_data`, `AUTH_DB_PATH=/shared/auth/auth.db`, **local** volume `shared_data` mounted at `/shared`, `depends_on` healthy `redis`/`neo4j`/`qdrant`).
- `worker` (same image, `command: ["/usr/local/bin/byrag-worker"]` overriding `CMD`, `NODE_ROLE=worker`, `JOB_BACKEND=${JOB_BACKEND:-redis}`, same `AUTH_SECRET_KEY`, `REDIS_URL` with password, `QDRANT_URL`/`QDRANT_API_KEY`, Neo4j, `TENANT_DATA_ROOT=/shared/tenant_data`, `AUTH_DB_PATH=/shared/auth/auth.db`, same `shared_data:/shared` volume, `healthcheck: {disable: true}`, `depends_on` healthy `redis`/`neo4j`/`qdrant`). Scale with `--scale worker=M`.

#### Network exposure & public access
- All published host ports bind to **127.0.0.1 (loopback only)** by default — Redis, Neo4j, Qdrant and API ports
  are not reachable from other machines on the network. Inter-container traffic uses Docker's internal
  bridge network (`redis:6379`, `neo4j:7687`, `qdrant:6333`) and is unaffected.
- To expose `api` publicly: set `BIND_ADDR` (e.g. `BIND_ADDR=0.0.0.0`) **only** together with a firewall and an
  authenticating TLS reverse proxy (Caddy/Nginx) load-balancing to `127.0.0.1:8000`..`8009` — **never expose
  Redis/Neo4j/Qdrant ports to the internet**.

#### SQLite WAL vs. shared/network filesystems — single host vs. multi-host
- **Single Docker host (`--scale api=N`, `--scale worker=M` on one machine)**:
  - `shared_data` is a **local Docker named volume** on the host's local filesystem (`/var/lib/docker/volumes/...`), **not** NFS. SQLite WAL (`corpus.sqlite`, `auth.db`) uses local `mmap` + POSIX locks and works on this volume.
  - Compose never configures NFS/EFS `driver_opts` on `shared_data` by default. Do not convert `shared_data` into an NFS/EFS/CIFS volume.
- **Multi-host clusters — do NOT put `/shared` (`corpus.sqlite` or `auth.db`) on NFS/EFS in WAL mode**:
  - `corpus.rs` and `auth/mod.rs` hardcode `PRAGMA journal_mode = WAL` and cache open SQLite handles per process.
    WAL shared-memory (`-shm` `mmap`) is not coherent over network filesystems, and cross-host POSIX locks are
    unreliable → corruption / `SQLITE_IOERR`. Multi-host `byrag-worker` processes also write `corpus.sqlite`
    directly under `TENANT_DATA_ROOT` and read staged upload paths (`.job_staging/...`) from that same filesystem.
  - Supported options:
    1. **Option A — single-host Compose cluster (recommended & fully supported as shipped)**: run
       `docker-compose.rust.yml` with `--scale api=N --scale worker=M` on **one Docker host** using the default
       **local** `shared_data` named volume. Local filesystem WAL works across processes on one host; all
       replicas share `AUTH_SECRET_KEY`, Qdrant (vectors) and Redis (cache + `byrag:ver:*` + job queue). Put a
       local load balancer (Caddy/Nginx) on `127.0.0.1:8000..8009`.
    2. **Option B — single `api` state owner per host + sticky routing (multi-host with local SQLite)**:
       on each host run `api` (and any colocated workers using `JOB_BACKEND=local`, or workers sharing only that
       host's local disk via a local bind mount) against **that host's local disk** for `TENANT_DATA_ROOT` and
       `AUTH_DB_PATH` (never NFS/EFS), while all hosts share external **Qdrant** (`QDRANT_URL`/`QDRANT_API_KEY`),
       **Neo4j**, and optionally **Redis L2 cache / `corpus_version`** (`REDIS_URL=redis://:<REDIS_PASSWORD>@<redis-host>:6379/0`).
       **Limitations to accept explicitly**:
       - `auth.db` is per-host local: either provision users on every serving host or pin user sessions to one
         host (otherwise logins fail on a host whose `auth.db` lacks the user). `AUTH_SECRET_KEY` is still shared.
       - `corpus.sqlite` (FTS5 text/BM25) and `.job_staging` are per-host local: route a given `tenant_id` to the
         host that owns its corpus (sticky routing by tenant), or rebuild the tenant on each serving host.
         Do **not** use shared Redis job queues across hosts with separate local disks unless job staging files
         are placed on storage the executing worker can read locally — otherwise a remote worker cannot see
         `saved_paths` staged on the API host's local disk. (Use `JOB_BACKEND=local` on each host, or run a single
         shared worker pool on the host holding `TENANT_DATA_ROOT`.)
    3. **Option C — non-WAL rollback journal on a shared filesystem (requires source change, not default)**:
       `PRAGMA journal_mode = DELETE` avoids `-shm` `mmap`, but **both `corpus.rs` and `auth/mod.rs` hardcode `WAL`**
       and do not read an env override. Switching to `DELETE` requires patching `corpus.rs`/`auth/mod.rs` (not
       owned by deployment compose) and still depends on your NFS/EFS implementation honoring POSIX advisory
       locks correctly. Never assume NFS WAL is safe just because a mount "supports locking".

  - If you run standalone workers **outside Compose** on the **same machine** (accessing the same local Docker volume or host directory via bind mount — never NFS for SQLite WAL):
    ```bash
    JOB_BACKEND=redis     REDIS_URL="redis://:${REDIS_PASSWORD}@127.0.0.1:6379/0"     TENANT_DATA_ROOT=/var/lib/docker/volumes/<project>_shared_data/_data/tenant_data     AUTH_DB_PATH=/var/lib/docker/volumes/<project>_shared_data/_data/auth/auth.db     AUTH_SECRET_KEY="$AUTH_SECRET_KEY"     QDRANT_URL="http://127.0.0.1:6333"     QDRANT_API_KEY="$QDRANT_API_KEY"     NEO4J_HTTP_URL="http://127.0.0.1:7474/db/neo4j/tx/commit"     NEO4J_HTTP_AUTH="Basic $(printf '%s:%s' "${NEO4J_USER:-neo4j}" "$NEO4J_PASSWORD" | base64)"     NEO4J_URI="bolt://127.0.0.1:7687"     ./rust/target/release/byrag-worker
    ```
    (These host port URLs work because compose publishes `127.0.0.1:6379`, `127.0.0.1:6333`, `127.0.0.1:7474` and `127.0.0.1:7687` on the host loopback interface. On Docker Desktop for Mac/Windows, mounting `/var/lib/docker/...` from the host OS is not direct — run workers in containers on the same Compose network instead.)

**Permissions on named volumes:** `Dockerfile.rust` creates user `byrag` (uid/gid `10001`) and
pre-creates `/shared/tenant_data`, `/shared/auth`, `/app/tenant_data` owned by `byrag:byrag`, so
fresh Docker named volumes inherit writable ownership. If you mount an **existing** host directory
(pre-populated root-owned local directory — local filesystem, not NFS) at `/shared` and get permission errors,
run `chown -R 10001:10001 <host-dir>` on the host or a one-off:
`docker compose -f docker-compose.rust.yml run --rm --user root api chown -R byrag:byrag /shared`.

### 7.3 Health & verification
- Container healthcheck (built into `Dockerfile.rust`):
  `curl -fsS http://127.0.0.1:8000/api/health` every 30s (timeout 5s, 3 retries).
  > **Compose worker healthcheck note**: a worker container doesn't listen on port 8000, so `worker` in `docker-compose.rust.yml` explicitly sets `healthcheck: {disable: true}`; worker liveness is published via Redis heartbeats (`byrag:workers:hb:<NODE_ID>`, 20s TTL) and `/api/cluster/status`. If you run standalone `docker run` workers without compose, pass `--no-healthcheck` (or `--entrypoint` / `--health-cmd=none`).
- Quick local checks from the Docker host (ports are on loopback):
  ```bash
  curl -fsS http://127.0.0.1:8000/api/health
  # Login and inspect cluster status (Decision model label honors DECISION_MODEL env):
  TOKEN=$(curl -fsS -X POST http://127.0.0.1:8000/api/auth/token     -H 'Content-Type: application/x-www-form-urlencoded'     --data 'username=<user>&password=<pass>' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
  curl -fsS -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/cluster/status
  # Redis healthcheck & auth check inside the container network:
  docker compose -f docker-compose.rust.yml exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli ping'
  docker compose -f docker-compose.rust.yml exec redis sh -c 'REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli config get maxmemory-policy'
  # Expected: volatile-lru
  ```
- Smoke test without Docker: `scripts/rust-smoke.sh` (see §8).

---

## 8. Smoke Testing and Black-Box Parity Tests

- **Rust binary smoke test** (`scripts/rust-smoke.sh`): starts `byrag-rag-server` in a temp dir on a
  free loopback port with dummy `AUTH_SECRET_KEY` and zero external endpoints, checks:
  `GET /api/health` (200 + `status: "ok"`), `POST /api/auth/register` (201 + `tenant_id`/`username`),
  `POST /api/auth/token` form-urlencoded (200 + `access_token`), `GET /` (200 HTML `<html`),
  `GET /api/corpus/stats` with Bearer token (200 + `tenant_id`/`total_chunks`), then prints `SMOKE OK`.
  - Set `BINARY=/path/to/byrag-rag-server` to test a specific binary; otherwise it uses
    `rust/target/release/byrag-rag-server` if present, else builds debug via cargo.
  - Pass `BYRAG_SMOKE_USE_ENV=1` to keep ambient `REDIS_URL`/`QDRANT_URL`/model env vars, or
    `BYRAG_SMOKE_ENV='K1=V1 K2=V2'` to inject specific variables.

  ```bash
  scripts/rust-smoke.sh
  BINARY=rust/target/release/byrag-rag-server scripts/rust-smoke.sh
  ```
- **Original Python parity black-box acceptance suite** (`scripts/original_parity/run_original_parity.py`, stdlib-only):
  spawns real `byrag-rag-server` (and `byrag-worker` for the cross-process Redis scenario) against
  stateful mock HTTP upstreams (LLM/embeddings/rerank/decision/Qdrant/Neo4j Cypher) and an in-process
  RESP2 Redis mock (or `--redis-url` for a real Redis). Covers 17 numbered end-to-end scenarios,
  including all 44 routes + auth matrix, `AUTH_SECRET_KEY`, SSRF `/api/build-url`, PDF/DOCX/GBK/BOM-CSV loaders,
  incremental `<stem>_<hash8>` builds, SSE/query flags/cache invalidation, Ontology presets/suggest/audit,
  full graph lifecycle + dedup/merge/migrate, Neo4j offline graceful responses, 429 rate limiting, and
  Redis `LPUSH`/`BRPOP` cross-process jobs.

  ```bash
  python3 scripts/original_parity/run_original_parity.py \
    --bin rust/target/release/byrag-rag-server \
    --worker-bin rust/target/release/byrag-worker
  ```
- **Python reference tests**: `pytest -v` runs the original Python unit/API tests.
- **Rust unit/integration tests**: `cargo test -p byrag-rag` runs unit and integration tests (with mock upstream HTTP
  services; no external services or network needed).

---

## 9. Verification Status

The parity implementation is complete and verified (scaffold-era integrator TODOs are closed):

- **HTTP surface & auth**:
  - All **44** Python `api.py` routes are registered natively in `byrag-rag-server` (route #3 in the
    black-box suite verifies all 44 exist and enforce Python's exact auth matrix), plus static console
    `/` and `/static/{*path}` (`BYRAG_STATIC_DIR`, `/app/static` in Docker) and `/api/build/upload`.
  - OAuth2 form login (`application/x-www-form-urlencoded`) and JSON login on `/api/auth/token`;
    `AUTH_SECRET_KEY` honored as alias of `BYRAG_AUTH_SECRET_KEY`; duplicate username checked before
    password strength (`400 "Username already exists."`).
  - Error sanitization & status codes: upstream LLM/embedding/Neo4j/Qdrant failures → **500** with
    `"(Reference: <id>)"` and no leaked upstream bodies/secrets; unconfigured dependencies → **503**;
    validation errors → **422**; unbuilt-tenant query (including after `DELETE /api/corpus`) and
    `/api/query/stream` pre-stream validation → **400 JSON** `"Missing required files: ... Please rebuild the database."`;
    built tenant with no matches → **200** `"No relevant documents found for your query."`.
- **LLM providers**: `openai_responses` (Responses API + SSE), `openai_compatible` (explicit or
  auto-selected via `LLM_BASE_URL` + `LLM_USE_RESPONSES_API=0`), and **`azure_openai`** (aliases `azure`,
  auto-detected when `AZURE_OPENAI_ENDPOINT` is set and `LLM_BASE_URL`/`LLM_PROVIDER` unset, `api-key`
  header, `/openai/deployments/<model>/chat/completions?api-version=...` default `2024-10-21`,
  `LLM_MODEL` or `DEPLOYMENT_NAME`). Verified in unit tests (`config.rs`, `clients/llm.rs`) and live
  Docker containers.
- **Ingestion & query pipeline**:
  - Loaders for `.txt`/`.md`/`.pdf`/`.docx`/`.csv` and UTF-8 (BOM) / GB18030 / GBK / Latin-1 encodings.
  - Multipart incremental build with Python defaults (`chunk_sizes="500"`, `use_bm25=false`,
    `generate_questions=true`), SHA-256 hash dedup (`"No new documents to process."`), `<stem>_<hash8><ext>`
    disambiguation, and JSON replace-by-name extension.
  - SSRF-protected `/api/build-url` (scheme/IP/DNS/redirect validation).
  - L1 + Redis L2 cache with `corpus_version` (`byrag:ver:<tenant>`), cross-node L2 hits, and fail-open behavior.
- **Graph, Ontology & async jobs**:
  - Ontology schema CRUD, 4 presets, apply preset, LLM `suggest`, and Neo4j `audit` (503 when Neo4j unavailable).
  - All **22 `/graph/*` endpoints** (routes #23–#44) implemented via Neo4j HTTP Transaction API using
    `state.neo4j`, with `graph_health` returning only `{configured, neo4j_available}` and graceful offline
    payloads on `/graph/stats`, `/graph/data`, `/graph/documents`, `/graph/dedup/candidates`. Query aliases
    `keyword`/`q` and `from_entity`/`to_entity` (`from`/`to`) verified.
  - Local in-process job pool (`JOB_BACKEND=local`) and distributed Redis queue (`JOB_BACKEND=redis`) with
    `byrag-worker` (`BRPOP byrag:jobs:queue`, 20s TTL heartbeats, tenant-scoped job status, clean `SIGTERM` exit).
- **Verified commands / environments**:
  - `scripts/rust-smoke.sh` against `byrag-rag-server` → **`SMOKE OK`**.
  - `python3 scripts/original_parity/run_original_parity.py` (17 scenarios, including real `byrag-worker`
    cross-process Redis jobs and mocked Neo4j Cypher) → **17 passed, 0 failed**.
  - Docker image `Dockerfile.rust` built (`byrag-rust:parity-final`, ~135 MB runtime image with both binaries
    and `/app/static`) and exercised end-to-end with a Python mock HTTP upstream on `host.docker.internal`
    and a real `redis:7-alpine` container: health, auth, static console, multipart build with real Qdrant PUT
    requests observed, dedup/disambiguation, SSE, cross-node Redis L2 hit from a fresh container,
    `byrag-worker` processing a submitted `/api/jobs/build` job to `completed` via `command` override and
    clean `SIGTERM` exit, `azure_openai` auto-detection and `openai_compatible` auto-detection, 500 Reference
    sanitization and 503 unconfigured responses.
  - Full `docker-compose.rust.yml` stack tested with **real** `neo4j:5.26-community`, `qdrant/qdrant:v1.15.5`,
    `redis:7-alpine` and `--scale api=2 --scale worker=3` **without setting `NEO4J_HTTP_AUTH`**: automatic
    `Basic base64(user:password)` derivation authenticated against real Neo4j, graph build and stats succeeded
    across both API replicas, vectors were upserted into real Qdrant, and all 3 worker heartbeats appeared
    in `/api/cluster/status`.

## 9. Security hardening & post-audit parity (verified after independent security review)

An independent read-only security review plus a second owner-mandated full-parity pass verified and hardened the following (regression tests in `tests/fix_r1_graph_security.rs`, `tests/fix_r2_ingest_jobs.rs`):

- **Cross-tenant isolation & authentication**: all 40 protected route/method combinations reject missing and invalid tokens with **401**; every Neo4j `Entity`/`RELATES` statement (including entity merge, migration, delete-by-source, clear-tenant) filters `tenant_id` on all node endpoints with parameter-bound values (no string interpolation of user input); Qdrant writes/deletes always carry `tenant_id` filters. JWT `alg` is fixed to `HS256`, `exp` and `nbf` validated when present, `tenant_id` claim ignored in favor of the database row (like Python `get_current_user`).
- **Request body & Python parity rules**: request bodies follow latest PR #2 Python rules — `/api/query` and `/api/query/stream` forbid unknown fields (`vectorizer_params` → 422); other request bodies ignore extra fields (Pydantic default). Tenant scope never comes from `tenant_id` in body/query (always JWT). Entity merge (`POST /graph/dedup/merge`) runs a read-only existence pre-check transaction before an atomic single-transaction write batch, and every write statement guards on both nodes existing — a missing entity returns **404** with **zero** data deleted or renamed.
- **Deep audit round-2 hardening** (all owner-flagged P0/P1/P2 findings fixed): entity merge `new_name` renames AFTER deletion in the single atomic write transaction with transaction-level failure guards so partial merges or `deleted == 0` always roll back and never return fake success (rename result is read from DB rows, verified on real Neo4j 5.26); multi-hop neighbor Cypher constrains ALL nodes and relationships on traversed paths to `tenant_id` and caps traversal (`LIMIT 500`/`1000`), relations caps BOTH union branches at 500; `/graph/build-file` single 10/min per-tenant rate limit; `source` ≤256 chars on graph build/job build; `/api/jobs/graph-build` schema (422) → rate limit (10/min) → fan-out `MAX_GRAPH_CHUNKS` (overlap 200, 422) ordering matches Python; `/api/jobs/build` validates `chunk_sizes`/upload bounds → 422 BEFORE service checks or staging writes; Q2Q question generation runs BEFORE any DB/vector/file/hash write and rolls back completely when 0 questions are generated (`200` `status: "No new questions generated from the new documents."`) or LLM fails (sanitized non-2xx, restoring prior SQLite state on replace); Redis `build_corpus` queue envelope includes server `vectorizer_params` for Python `worker.py` interop (never exposed in job status responses); Redis worker acquires semaphore permit BEFORE `BRPOP`, refreshes 20s heartbeats on an independent 5s task, drains in-flight jobs on SIGINT/SIGTERM, enforces per-tenant in-flight capacity atomically in one lock, and validates `saved_paths`/`tmp_dir` canonical paths stay inside the tenant's `.job_staging` boundary; DOCX `word/document.xml` capped at 64 MiB uncompressed (`MAX_DOCX_XML_BYTES`, streamed `.take()` limit) against zip bombs; BOM-prefixed binary rejected by UTF-8 validation; SQLite reader pools (`corpus.rs`, `auth/mod.rs` read pool + WAL, `byrag-memory` reader pool) cap pooled connections and `CorpusRegistry` evicts idle tenants; rate-limit `DashMap` prunes expired windows; degraded queries with `channel_errors` are not cached; Redis connection pool (`cache_tiered.rs`, max 8 exclusive-checkout multiplexed connections) runs network I/O with zero locks held; `L1Store` LRU uses `BTreeMap` sequence index O(log N); `byrag-memory` `ReplaceInFile` resyncs all line numbers of compacted files in SQLite; Neo4j reachability uses 5s TTL success cache and marks transport failures unavailable; dead duplicate `byrag-models` crate removed; URL fetch caches HTTP clients and regexes and rejects trailing-dot local hosts; embedding cache wired into query retrieval; `docker-compose.rust.yml` enforces required secrets (`AUTH_SECRET_KEY`, `REDIS_PASSWORD`, `NEO4J_PASSWORD`, `QDRANT_API_KEY`), binds infrastructure ports to `127.0.0.1`, uses Redis `volatile-lru`, and documents that SQLite WAL must not live on NFS/EFS.
- **PR #2 original hardening preserved**: client `vectorizer_params` is rejected (422) on `/api/query` and `/api/query/stream`; ontology entity `color` must be strict `#RRGGBB` (422 with `color` in `detail` on invalid input, preventing SVG XSS; `static/app.js` `safeColor` verified); graph chunk fan-out capped by `MAX_GRAPH_CHUNKS` (default 500) with `overlap=200` exact chunk counting returning 422 before any LLM call; expensive graph/job routes rate-limited **per tenant** (`/graph/build` 10/min, `/graph/build-file` 10/min, `/graph/ontology` PUT 30/min, `suggest` 10/min, `dedup/candidates` 10/min, `dedup/confirm` 20/min, `dedup/merge` 20/min, `migrate-legacy` 5/min, delete graph/docs 30/10/min, `/api/jobs/graph-build` 10/min, `/api/jobs/build` 15/min, `upload rate` min with `RATE_LIMIT_BUILD_PER_MINUTE` override; tenant B unaffected by tenant A hitting 429). `DELETE /api/corpus` preserves tenant `ontology.json` and in-flight `.job_staging/` (only removes index, uploaded files and vector points). Failed uploads roll back staged copies and SQLite/Qdrant writes so no orphan files remain. Local job store enforces per-tenant in-flight cap `LOCAL_JOB_MAX_INFLIGHT_PER_TENANT` (default 50 → HTTP 429 when exceeded) and per-tenant history `LOCAL_JOB_HISTORY_PER_TENANT` (default 200) evicting only finished jobs.
- **DoS & rate-limit guards**: `/graph/dedup/confirm` enforces `<=256` char names (50 aliases max, rolling LCS bounded and run via `spawn_blocking`, per-tenant build rate limit). Graph builds (`/graph/build`, `/graph/build-file`, `/api/jobs/graph-build`, `build_ontology_graph`) reject over-chunk-budget inputs with **422** using `GRAPH_BUILD_MAX_CHUNKS` (default 500, max 500) without truncating text. Multipart uploads check per-file byte limits while reading chunks (`MAX_UPLOAD_BYTES` default = `MAX_FILE_SIZE_MB` MiB, 30 MiB) and cap total buffered body at 64–512 MiB. Async job submit endpoints enforce build rate limits and input/chunk budgets up front. Public login/register rate limits use real socket `ConnectInfo` peer IP (ignoring `X-Forwarded-For` unless `BYRAG_TRUST_PROXY=1` with a loopback peer).
- **Redis resilience (PR #2)**: Redis connections (cache, versions and job queue) use exponential retry cooldown on failures (`REDIS_RETRY_COOLDOWN_SECONDS` default 15s → 30s → 60s… capped by `REDIS_RETRY_COOLDOWN_MAX_SECONDS` default 300s) so an unreachable Redis never adds per-request connect latency or blocks other tenants. Embedding API responses must contain non-duplicate, in-range indices `0..n` and uniform finite dimensions; otherwise ingestion fails closed before writing any vector points.
- **Storage consistency**: `DELETE /api/corpus` and ingestion share a per-tenant async mutex (clear runs strictly after an in-flight build finishes, bumping `corpus_versions`), plus `corpus_version` re-check before Qdrant upserts to fence cross-process workers from resurrecting cleared vectors. JSON document replacement clears stale local and Qdrant Q2Q questions before writing new ones (multipart append-hash keeps hash-dedup and `<stem>_<hash8>` disambiguation).
- **Redis job queue integrity & worker**: Redis wire keys (`byrag:jobs:queue`, `byrag:jobs:state:<id>`, `byrag:jobs:tenant:<id>`, `byrag:workers:hb:*`) are 100% Python-compatible; if `LPUSH` fails after enqueue state is written, the Redis record is cleaned up and the job runs local-only with consistent state reads. `byrag-worker` runs as a standalone process consuming `BRPOP`. `/api/cluster/status` reads worker heartbeats via cursor `SCAN` + batched `MGET` (never blocking `KEYS`), and all Redis calls carry timeouts and fail-open cooldowns.
- **SSRF hardening on `/api/build-url`**: blocks non-http(s), localhost/`.local` (incl. trailing dot), userinfo tricks, decimal/hex/octal IPv4, private/loopback/link-local/reserved ranges, IPv6 ULA/link-local/IPv4-mapped/NAT64 (`64:ff9b::/96`)/`::ffff:0:0/96`/6to4, ambient proxy env vars (`.no_proxy()`), custom public-only DNS resolver pins validated socket addresses (closing DNS TOCTOU rebinding), re-validates every redirect hop before connecting, and rejects connections whose actual `remote_addr` is non-public before reading the body. Body capped at 5 MiB.

