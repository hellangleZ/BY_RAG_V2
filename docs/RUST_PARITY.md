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
>   user JWT by `byrag-rag-server`.
> - **Python files are retained in the repository** for reference and black-box parity tests.

---

## 1. Binaries and Deployment Modes

| Python original | Rust binary | Default mode | Override / notes |
| --- | --- | --- | --- |
| `uvicorn api:app --host 0.0.0.0 --port 8000` | `byrag-rag-server` (`rust/byrag-rag/src/main.rs`) | Listens on `BYRAG_BIND` (fallback `0.0.0.0:{PORT}`, default `0.0.0.0:8000`). Local job pool (`JOB_BACKEND=local`), L1 in-memory cache unless `REDIS_URL` is set. | Also runs background bootstrap (`http_compat::bootstrap_background`) and best-effort Qdrant collection creation (`QDRANT_ENSURE_COLLECTIONS`, default enabled). Handles `SIGINT`/`SIGTERM` gracefully. |
| `python worker.py` (requires `JOB_BACKEND=redis`, `REDIS_URL`) | `byrag-worker` (`rust/byrag-rag/src/bin/byrag-worker.rs` → `jobs::run_worker_from_env`) | Standalone Redis-queue worker loop (`BRPOP byrag:jobs:queue`, heartbeats at `byrag:workers:hb:<NODE_ID>`). | Requires `REDIS_URL`; pass `JOB_BACKEND=redis` explicitly (same as compose). Shares `TENANT_DATA_ROOT`, `AUTH_DB_PATH`, Qdrant and Neo4j settings with API nodes. |

Both binaries are built with:

```bash
cargo build --release --locked -p byrag-rag --bins
# Output paths (from .cargo/config.toml target-dir = "rust/target"):
#   rust/target/release/byrag-rag-server
#   rust/target/release/byrag-worker
```

The Docker image (`Dockerfile.rust`) installs both into `/usr/local/bin/` and sets
`CMD ["/usr/local/bin/byrag-rag-server"]` (no hard `ENTRYPOINT`), so:
- default container start → API node (`byrag-rag-server`);
- `command: ["/usr/local/bin/byrag-worker"]` (as in `docker-compose.rust.yml` `worker`) → worker node.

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

| # | Method | Path | Auth | Purpose (Python behavior) | Rust handler status | Rust handler / module |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | GET | `/` | Public | Serve integrated Web Console (`static/index.html`); fallback plain text when missing | native Rust | `http_compat::public_compat_routes` → `static_web::serve_index` |
| 2 | POST | `/api/auth/register` | Public (20/min) | Self-registration; always creates a **new** tenant (`tenant_id` in body ignored); returns `UserPublic` (201). Password ≥8 chars with upper, lower, digit. | native Rust | `http_compat::register_handler` |
| 3 | POST | `/api/tenant/users` | JWT | Add a new user into the **caller's** tenant; returns `UserPublic` (201) | native Rust | `http_compat::add_tenant_user_handler` |
| 4 | GET | `/api/tenant/users` | JWT | List users of caller's tenant: `{tenant_id, tenant_name, users: [...]}` | native Rust | `http_compat::list_tenant_users_handler` |
| 5 | POST | `/api/auth/token` | Public (30/min) | OAuth2 password login. Python: `application/x-www-form-urlencoded` (`username`, `password`); returns `{access_token, token_type: "bearer"}` | native Rust | `http_compat::token_handler` |
| 6 | GET | `/api/me` | JWT | Current user profile `{id, username, tenant_id, is_active}` | native Rust | `http::me` |
| 7 | GET | `/api/health` | Public | Liveness check `{status: "ok", message, services: {...}}` | native Rust | `http::health` |
| 8 | GET | `/metrics` | Public | Prometheus text exposition (`text/plain; version=0.0.4`) | native Rust | `http::prometheus_metrics` |
| 9 | GET | `/api/metrics` | Public | JSON metrics snapshot | native Rust | `http::json_metrics` |
| 10 | GET | `/api/consistency` | JWT | Per-tenant corpus/Qdrant consistency report (`HealthResponse` shape with `core_logic_report`) | native Rust | `http_compat::consistency_handler` (`consistency` module) |
| 11 | GET | `/api/corpus/stats` | JWT | `{tenant_id, ready, files, file_count, total_chunks, total_questions, bm25_available, sample_questions}` | native Rust | `http::corpus_stats` |
| 12 | GET | `/api/questions` | JWT | Suggested generated questions `?limit=` (default 20, range 1..200) → `{questions, total}` | native Rust | `http::questions` |
| 13 | DELETE | `/api/corpus` | JWT | Clear caller tenant's vectors, lexical index, uploaded files & cached artifacts; bump corpus version | native Rust | `http_compat::clear_corpus_handler` |
| 14 | POST | `/api/query` | JWT (60/min) | Hybrid Q&A JSON. Body `QueryRequest`: `question` (1..4000 chars), `use_bm25`, `use_graph`, `use_rerank`, `auto_route`, `check_groundedness`, `top_k` (1..20). Returns `answer`, `source_documents`, `related_questions`, `graph_context`, `graph_enhanced`, `routing_decision`, `groundedness`, `cache_hit`, `latency_ms` | native Rust | `http::query` → `pipeline::run_query` |
| 15 | POST | `/api/query/stream` | JWT (60/min) | SSE streaming Q&A (`Content-Type: text/event-stream`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`). Events: `meta` (sources, graph/routing info) → `delta` (`{"content": ...}`) → `done` (`answer`, `latency_ms`, optional `groundedness`) or `error` (`detail`) | native Rust | `http::query_stream` → `stream::stream_query` |
| 16 | POST | `/api/build` | JWT (15/min) | Synchronous document ingest. Python: multipart `files` (`.txt/.md/.pdf/.docx/.csv`), form `chunk_sizes` (default `"500"`), `use_bm25` (default `false`). Rust also accepts JSON `{documents: [{name, text}], chunk_sizes, generate_questions}` | native Rust | `ingest_pipeline::build_endpoint` |
| 17 | POST | `/api/build-url` | JWT | SSRF-protected URL fetch & ingest. Body `{url, chunk_sizes: "1000", use_bm25: true, also_build_graph: false}` → `{status, detail}` | native Rust | `url_fetch::build_url_endpoint` |
| 18 | POST | `/api/jobs/build` | JWT | Submit async corpus build (+ optional graph) job; multipart `files`, `chunk_sizes` (`"1000"`), `use_bm25` (`true`), `also_build_graph` (`false`). Returns **202** job record JSON | native Rust | `jobs::submit_build_endpoint` |
| 19 | POST | `/api/jobs/graph-build` | JWT | Submit async ontology-guided graph extraction job (`{text, source, chunk_size}`). Returns **202** job record JSON | native Rust | `jobs::submit_graph_build_endpoint` |
| 20 | GET | `/api/jobs` | JWT | List recent jobs for caller's tenant (`?limit=25`, 1..100) → `{jobs: [...]}` | native Rust | `jobs::list_jobs_endpoint` |
| 21 | GET | `/api/jobs/{job_id}` | JWT | Job detail/status/progress/result scoped to caller's tenant; **404** if not found or belongs to another tenant | native Rust | `jobs::get_job_endpoint` |
| 22 | GET | `/api/cluster/status` | JWT | Runtime node info: `node_id`, `node_role`, `models` (llm/embedding/reranker/decision), `cache` stats, `corpus_version`, `job_queue_backend`, active `workers`, vector engine settings, `neo4j` reachability | native Rust | `http_compat::cluster_status_handler` |
| 23 | GET | `/graph/ontology` | JWT | Active tenant Ontology schema JSON (`load_tenant_ontology`) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 24 | PUT | `/graph/ontology` | JWT | Validate & persist custom Ontology JSON (`422` on schema/constraint error) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 25 | GET | `/graph/ontology/presets` | JWT | List built-in presets → `{presets: [...]}` (`general`, `enterprise`, `literature`, `legal_finance`) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 26 | POST | `/graph/ontology/presets/{preset_name}` | JWT | Apply preset by name to caller's tenant (`400` on unknown preset) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 27 | POST | `/graph/ontology/suggest` | JWT | LLM proposes Ontology from `sample_text` (20..20000 chars) + `domain_hint` (preview, not saved) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 28 | GET | `/graph/ontology/audit` | JWT | Audit tenant's Neo4j graph against its active Ontology (`503` if Neo4j unavailable) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 29 | GET | `/graph/health` | JWT | TCP reachability probe of Neo4j (`{neo4j_available, uri, error}`) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 30 | POST | `/graph/build` | JWT | Build ontology-validated graph from JSON `{text, source: "unknown", chunk_size: 4000}` → `GraphBuildResponse` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 31 | POST | `/graph/build-file` | JWT | Upload `file` (txt/md/pdf/docx) + form `chunk_size` (100..50000, default 4000) to build graph | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 32 | GET | `/graph/data` | JWT | Graph visualization payload (`?limit=120`, `source`, `entity_type`) + `color_map` from Ontology; graceful `neo4j_available: false` when offline | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 33 | GET | `/graph/documents` | JWT | Distinct source documents ingested into caller's graph → `{neo4j_available, sources}` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 34 | DELETE | `/graph/documents/{source:path}` | JWT | Delete relations and orphan entities for `source` within caller's tenant (catch-all path segment) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 35 | DELETE | `/graph` | JWT | Clear all graph entities and relations for caller's `tenant_id` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 36 | GET | `/graph/dedup/candidates` | JWT | Duplicate entity candidate scan (`min_similarity` default 0.78 in 0.5..1.0, `max_results` default 50 in 1..200) | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 37 | POST | `/graph/dedup/confirm` | JWT | LLM confirmation whether `entity1` and `entity2` (`DedupConfirmRequest`) are duplicates | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 38 | POST | `/graph/dedup/merge` | JWT | Atomic tenant-scoped merge (`surviving_name`, `merged_name`, `merge_description`, `new_name`) → 404 on failure, 422 on invalid input | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 39 | POST | `/graph/migrate-legacy` | JWT | Import legacy Graphiti `group_id` + `RELATES_TO` data (`{from_group_id}`) into tenant's Ontology | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 40 | GET | `/graph/search` | JWT | Entity keyword search (`keyword` 1..200 chars required, `limit` default 20 in 1..200) → `{entities: [...]}` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 41 | GET | `/graph/entity/{name}/relations` | JWT | All relations of entity `name` within tenant → `{relations: [...]}` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 42 | GET | `/graph/path` | JWT | Shortest path (`from_entity`, `to_entity` required, `max_depth` default 4 in 1..6) → `{found, path}` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 43 | GET | `/graph/entity/{name}/neighbors` | JWT | Entity neighborhood (`depth` default 1 in 1..4) → `{entities, relations}` | native Rust | `http_graph_extra::graph_routes` (Worker A) |
| 44 | GET | `/graph/stats` | JWT | Tenant graph counts `{total_entities, total_relations, entity_types, neo4j_available}` | native Rust | `http_graph_extra::graph_routes` (Worker A) |

### Extra Rust-only routes (additive, do not break Python contract)
| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/static/{*path}` | Serve static console assets (`app.js`, `styles.css`, etc.) from `BYRAG_STATIC_DIR` (same as Python `StaticFiles` mount). |
| POST | `/api/build/upload` | Alias of `/api/build` for clients that prefer an explicit upload path. |

### Non-parity / intentional HTTP differences
1. **`/docs` and `/openapi.json`**: FastAPI auto-generates Swagger UI and OpenAPI JSON. Rust
   `byrag-rag-server` does **not** serve `/docs` or `/openapi.json`; use this document or the
   Web Console at `/`.
2. **Rate-limit dimensions**:
   - Python `slowapi` rate limits by **client IP** (20/min register, 30/min login, 60/min query,
     15/min build), enabled unless `slowapi` is missing or `DISABLE_RATE_LIMIT=1`.
   - Rust's built-in `RateLimiter` limits by **route class + tenant_id** (`Query` default
     60/min via `RATE_LIMIT_QUERY_PER_MINUTE`, `Build` default 15/min via `RATE_LIMIT_BUILD_PER_MINUTE`),
     returns `429` with a retry hint. `DISABLE_RATE_LIMIT=1` disables it (in `CompatConfig`;
     verify integration in `http` middleware after parity workers merge). In-memory buckets
     are per-process, matching Python's in-memory `slowapi` behavior across multiple workers.
3. **Request body size**: Ordinary JSON routes cap bodies at 2 MiB (`413` when exceeded);
   multipart uploads and ingestion endpoints control their own limits (`MAX_UPLOAD_BYTES` /
   `MAX_FILE_SIZE_MB`).

---

## 3. `worker.py` → `byrag-worker` and Async Job Semantics

Python `worker.py` calls `job_queue.run_redis_worker_loop(stop_event)`. It requires
`JOB_BACKEND=redis` and `REDIS_URL` and handles two job types:

| `job_type` | Payload | Execution |
| --- | --- | --- |
| `build_corpus` | `{saved_paths, tmp_dir, chunk_sizes, vectorizer_params, use_bm25, also_build_graph}` | Reads staged files from `saved_paths` (under `<TENANT_DATA_ROOT>/<tenant_id>/.job_staging/job_*`, on the shared volume), runs chunking + Q2Q question generation + embeddings + corpus write, optionally extracts Neo4j graph, deletes `tmp_dir` on completion/failure. Updates `progress` (15 → 70 → 100) and `message`. |
| `build_graph` | `{text, source, chunk_size}` | Runs ontology-guided extraction into Neo4j with `tenant_id`, reporting chunk progress (10 → 95 → 100). |

Job record JSON fields (returned by submit/get and stored in `byrag:jobs:state:<job_id>`):
`job_id` (16 hex chars), `job_type`, `tenant_id`, `status` (`queued` | `running` | `completed` | `failed`),
`progress` (0..100), `message`, `worker_id` (null until claimed, then `NODE_ID`), `created_at`,
`updated_at`, `duration_seconds`, `result`, `error`.

- **Tenant isolation**: `GET /api/jobs/{job_id}` and `GET /api/jobs` only return jobs where
  `record.tenant_id == caller.tenant_id` (cross-tenant lookup returns `404`).
- **Local mode (`JOB_BACKEND=local`, default)**: runs inside `byrag-rag-server`'s own bounded
  worker pool (`LOCAL_JOB_WORKERS`, default 4), keeps the last 200 jobs in memory, and
  `/api/cluster/status` reports one `local_thread_pool` worker. Standalone `byrag-worker` is
  meant for `JOB_BACKEND=redis` distributed mode.

---

## 4. Redis Key Schemas (`runtime_cache.py` + `job_queue.py`)

When `REDIS_URL` is set (e.g. `redis://redis:6379/0` in compose):

### Cache & versioning (`runtime_cache.py` → `cache_tiered.rs`)
| Key pattern | Type | TTL | Content & semantics |
| --- | --- | --- | --- |
| `byrag:ver:<tenant_id>` | string (counter) | persistent | Monotonic per-tenant corpus version. Bumped via `INCR` on corpus/graph build or clear; read via `GET`. Included in query-cache keys so any API node invalidates all other nodes' cached answers immediately. |
| `byrag:q:<tenant_id>:v<corpus_version>:<digest32>` | string (JSON) | `QUERY_CACHE_TTL_SECS` / `QUERY_CACHE_TTL_SECONDS` (default 300s; Python L1 on Redis hit = 120s) | Cached `QueryResponse` JSON. Python digest is `sha256(json([tenant_id, corpus_version, question.strip(), use_bm25, use_graph, top_k, model_tag]))[:32]`. Rust `TieredCache::make_query_key` formats `byrag:q:{tenant}:{ver}:{question}:{flags}`; **L2 cache keys are internal to Rust** — do not mix Python and Rust writers on the same query-cache DB expecting cache hits across implementations. |
| `byrag:emb:<digest32>` | string (JSON array of floats) | default 3600s (L1 on Redis hit 1800s) | Cached embedding vector. Python digest `sha256(f"{model_tag}\x00{text}")[:32]`. |

Redis cache failures are **fail-open**: if Redis is unreachable, nodes continue serving with
in-process L1 cache. Setting `DISABLE_QUERY_CACHE=1` or `QUERY_CACHE_TTL_SECS=0` disables query-result caching.

### Distributed job queue & worker heartbeats (`job_queue.py` → `jobs.rs`)
| Key pattern | Type | TTL | Content & semantics |
| --- | --- | --- | --- |
| `byrag:jobs:queue` | list (FIFO via `LPUSH` + `BRPOP`) | persistent | Job envelopes `{job_id, job_type, tenant_id, payload}`. API nodes `LPUSH`; `byrag-worker` `BRPOP` with timeout (Python 3s). |
| `byrag:jobs:state:<job_id>` | string (JSON) | 86400s (24h) | Full job status record JSON (fields listed in §3), refreshed on status/progress/result changes. |
| `byrag:jobs:tenant:<tenant_id>` | list | persistent (trimmed to 100 entries) | Tenant's recent `job_id` list, newest first (`LREM` + `LPUSH` + `LTRIM 0 99`). Powers `GET /api/jobs` (`LRANGE`). |
| `byrag:workers:hb:<node_id>` | string (JSON) | **20s** (refreshed each loop iteration) | Worker heartbeat `{worker_id, mode: "redis_distributed_worker", status: "online", last_seen}`. Read by `/api/cluster/status` via `SCAN byrag:workers:hb:*` to list live remote workers. |

> `REDIS_URL` controls the **L2 cache** (enabled whenever non-empty) whereas **`JOB_BACKEND=redis`**
> controls the **distributed job queue** (also requires `REDIS_URL`). You can run API nodes with
> `REDIS_URL` set for shared cache/versions and still use `JOB_BACKEND=local` for in-process jobs.

---

## 5. Storage Model Mapping — Where Internal Storage Differs, HTTP Contract Is Preserved

The external HTTP contract (routes, methods, auth headers, request/response JSON shapes,
tenant isolation, SSE event framing, status codes) is preserved by `byrag-rag-server`.
**Internal on-disk and in-database representations intentionally differ** from Python:

| Data | Python original | Rust (`byrag-rag`) | Notes for operators / migration |
| --- | --- | --- | --- |
| **Chunk vectors (document semantic channel)** | Per-tenant local file `vector_index_documents.faiss` (FAISS Flat or HNSW when count ≥ `FAISS_HNSW_THRESHOLD`=5000) under `TENANT_DATA_ROOT/<tenant_id>/` | **Qdrant collection `QDRANT_DOCUMENTS_COLLECTION`** (default `byrag_documents`), size `QDRANT_VECTOR_SIZE` (default `1024`), distance `Cosine`. Payload: `tenant_id`, `doc_id` (chunk id `<doc_id>_size_<n>_chunk_<i>`), `source`, `text`. Point id = deterministic UUID v5 of `(tenant_id, chunk_id)`. | All queries filter by `tenant_id`. Collections are created at server start (`QDRANT_ENSURE_COLLECTIONS`, default on) if missing. **FAISS files cannot be read by Rust** — re-ingest documents through `/api/build` after switching. |
| **Question vectors (Q2Q channel)** | Per-tenant `vector_index_questions.faiss` + `question_to_doc_mapping.pkl` | **Qdrant collection `QDRANT_QUESTIONS_COLLECTION`** (default `byrag_questions`). Payload: `tenant_id`, `question`, `doc_ids` (chunk ids this question maps to). Question hits resolve back to chunk text via SQLite corpus first, then Qdrant payloads/scroll. | Q2Q questions are only indexed when question generation runs (`generate_questions` / ingestion question generation with LLM configured). |
| **Chunk text, lexical BM25 index & generated question text** | `documents.pkl`, `questions.pkl`, `previous_questions.pkl`, `bm25_model.pkl` (`rank_bm25` BM25Plus with Chinese jieba tokenization); HMAC-signed pickle via `PICKLE_HMAC_SECRET` (`secure_pickle.py`) | **Per-tenant SQLite database `<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`** (`rusqlite` bundled SQLite, WAL mode):<br>• `documents` table (`id`, `doc_id`, `source`, `chunk_size`, `chunk_index`, `text`, `tokens`, `created_at`)<br>• `documents_fts` **FTS5 virtual table** over `tokens` with `INSERT/UPDATE/DELETE` triggers, BM25 ranking (`unicode61` tokenizer over pre-tokenized text)<br>• `questions` table (`question`, `doc_id`, `chunk_id`, `created_at`) | No pickle files, no `PICKLE_HMAC_SECRET` needed, no pickle deserialization attack surface. Lexical retrieval uses SQLite FTS5 BM25 when `use_bm25=true` (or enabled by decision routing). Cross-node consistency requires `TENANT_DATA_ROOT` on a shared POSIX filesystem supporting SQLite locking (NFSv4/EFS). |
| **Source files & dedup manifests** | `documents/` directory under tenant dir (`processed_files.txt`, `processed_hashes.txt`) | Tracked per tenant under `<TENANT_DATA_ROOT>/<tenant_id>/` via `TenantDataRegistry` (file hash manifest + persisted `use_bm25` flag + per-tenant write locks) plus staged job files in `<tenant_dir>/.job_staging/`. | Re-ingesting the same document replaces its chunks, vectors and questions rather than duplicating them. |
| **Ontology schema** | `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json` (atomic tmp-file replace) | **Same path & JSON format**: `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json` (`ontology.rs`) | Ontology files are portable between Python and Rust when `TENANT_DATA_ROOT` matches. |
| **Tenant & user accounts** | SQLite `auth.db` (`tenants`, `users` tables; `AUTH_DB_PATH`, default `./auth.db`), bcrypt password hashes, PyJWT HS256 tokens | **SQLite `AUTH_DB_PATH`** (default `./auth.db`, compose `/shared/auth/auth.db` or `/app/tenant_data/auth.db`) with `tenants(id, name, created_at)` and `users(id, username UNIQUE, hashed_password, tenant_id, is_active, created_at)`; bcrypt hashes; `jsonwebtoken` HS256 JWT with `sub`, `tenant_id`, `exp` | Compatible schema, bcrypt hashes and HS256 claims (`AUTH_SECRET_KEY` / `BYRAG_AUTH_SECRET_KEY`), so existing `auth.db` files and tokens work as long as the secret and `AUTH_DB_PATH` match. |
| **Knowledge graph entities & relations** | Neo4j over Bolt (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`); `(:Entity {tenant_id, name, type, description, aliases, ...})` nodes and `[:RELATES {tenant_id, type, ...}]` edges; composite indexes on `(tenant_id, name)` and `(tenant_id, type)`; source stored as `<tenant_id>:<source>` in graph build | **Same Neo4j graph model** (`:Entity`, `:RELATES`, `tenant_id` property, same properties/Cypher patterns in `graph/mod.rs`), accessed over Neo4j **HTTP Transaction API** (`POST {NEO4J_HTTP_URL}` with header `Authorization: {NEO4J_HTTP_AUTH}`). Bolt `NEO4J_URI` is used for the TCP reachability probe. | **Neo4j data is shared and compatible** between Python and Rust pointing at the same Neo4j instance. Neo4j 5.26+ is recommended (compose uses `neo4j:5.26-community`). |
| **Per-tenant cache & corpus versions** | `TENANT_DATA_ROOT` files + in-memory dict + optional Redis (`runtime_cache.py`) | `TieredCache` (L1 in-memory LRU + optional Redis L2) and `CorpusVersions` (`byrag:ver:<tenant>` in Redis or local fallback); cache working dir `<TENANT_DATA_ROOT>/cache` | Configure `REDIS_URL` on every node for cross-node cache invalidation. |

---

## 6. Environment Variable Reference

### 6.1 Authentication & security
| Variable | Default (Python → Rust) | Description / parity notes |
| --- | --- | --- |
| `AUTH_SECRET_KEY` | unset (ephemeral random) → same | JWT HS256 signing secret. **Rust reads `BYRAG_AUTH_SECRET_KEY` first, then `AUTH_SECRET_KEY`** (`config.rs`). Set on every node; without it a random per-process secret is generated and tokens fail across nodes/restarts. |
| `BYRAG_AUTH_SECRET_KEY` | — | Rust alias for `AUTH_SECRET_KEY` (higher precedence if both are set and non-empty). |
| `AUTH_DB_PATH` | `<cwd>/auth.db` → `./auth.db` | SQLite file for tenants and users. Compose cluster sets `/shared/auth/auth.db`; single compose sets `/app/tenant_data/auth.db`. |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | `60` | Access-token lifetime in minutes (JWT `exp`). |
| `BYRAG_ALLOW_ANON` | off (`0`) → `0` (off) | When `1` or `true`, requests without `Authorization` header are treated as the `anonymous` tenant. Keep `0` in production. |
| `BYRAG_BCRYPT_COST` | — (Rust extra) | bcrypt cost factor (default `12`, clamped 4..15). |
| `PICKLE_HMAC_SECRET` | — (Python only) | HMAC key for `secure_pickle.py` loading `.pkl` corpus files. **Unused by Rust** (no pickle files are written or read). |

### 6.2 LLM
| Variable | Default (Python → Rust) | Description / parity notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `openai_responses` (also `openai_compatible`, `azure_openai`) | **Rust supports `openai_responses` (native Responses API `POST {LLM_BASE_URL}/responses`) and `openai_compatible` (`POST {LLM_BASE_URL}/chat/completions`)**. Any other string (including `azure_openai` and `LLM_USE_RESPONSES_API=0` auto-switch) falls back to `openai_responses` in `LlmProvider::parse` — so for Chat Completions endpoints set `LLM_PROVIDER=openai_compatible` explicitly. |
| `LLM_BASE_URL` | — | Base URL of the OpenAI(-compatible) service, typically ending in `/v1` (or a reverse-proxy prefix ending in `/openai/v1` etc.). |
| `LLM_API_KEY` | `""` | Sent as `Authorization: Bearer <key>` when non-empty. |
| `LLM_MODEL` | `LLM_MODEL` or `DEPLOYMENT_NAME` (Python) → `LLM_MODEL` only (Rust) | Model name / deployment name. **Rust currently reads `LLM_MODEL` (does not fall back to `DEPLOYMENT_NAME`)**, so set `LLM_MODEL` explicitly. |
| `LLM_REASONING_EFFORT` | `low` | Sent as `reasoning: {effort}` for Responses API (`minimal`/`low`/`medium`/`high`). Reasoning model names (`gpt-5*`, `o1*`, `o3*`, `o4*`, names containing `muse`) also receive a minimum output-token budget. |
| `LLM_TIMEOUT` | `120` | Per-request LLM HTTP timeout in seconds. |
| `LLM_MAX_RETRIES` | `2` (clamped 0..5) | Additional retry attempts on 429 / 5xx with backoff+jitter. |
| `ANSWER_MAX_TOKENS` | `1024` (64..32768) | Maximum output tokens for final answers. |
| `AZURE_OPENAI_ENDPOINT` / `AZURE_OPENAI_API_KEY` / `AZURE_OPENAI_API_VERSION` / `DEPLOYMENT_NAME` / `AZURE_OPENAI_TIMEOUT` / `AZURE_OPENAI_MAX_RETRIES` | Python native `azure_openai` provider | **Not read natively by Rust `config.rs`.** Rust speaks `openai_responses` or `openai_compatible` wire protocols. Azure options: (a) use an OpenAI-compatible Azure endpoint/gateway URL as `LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL` (or `LLM_MODEL` set to the deployment name); (b) note native Azure endpoints require header `api-key` and query `?api-version=...`, whereas Rust `json_headers` sends `Authorization: Bearer` — place an OpenAI-compatible proxy (e.g. LiteLLM / APIM / vLLM-compatible gateway) in front of Azure for direct native Azure endpoints. |
| `AZURE_OPENAI_EMBEDDING_MODEL` | Python local/azure embedding fallback | Not read by Rust; use remote `EMBEDDING_*` (see 6.3). |

### 6.3 Embedding, Rerank, Decision & Local Model Defaults
| Variable | Default (Python → Rust) | Description / parity notes |
| --- | --- | --- |
| `EMBEDDING_BASE_URL` | unset → unset | OpenAI-compatible embedding base URL; Rust calls `POST {EMBEDDING_BASE_URL}/embeddings`. Unset = vector channels skip gracefully. |
| `EMBEDDING_API_KEY` | `""` | `Authorization: Bearer` for embedding service. |
| `EMBEDDING_MODEL` | `jinaai/jina-embeddings-v5-omni-small` | Embedding model name. Vector dimension must match `QDRANT_VECTOR_SIZE` (default 1024 for Jina v5 small). |
| `EMBEDDING_QUERY_PREFIX` | `""` | Prepended to **queries** (not documents), e.g. `"Query: "` for Jina v5. Trailing spaces are preserved. |
| `EMBEDDING_BATCH_SIZE` | `64` (1..512) | Number of texts per embedding HTTP batch. |
| `EMBEDDING_TIMEOUT` | `60` | Embedding HTTP timeout in seconds. |
| `EMBEDDING_MAX_WORKERS` | `4` (1..32) | Maximum concurrent embedding batches. |
| `RERANK_BASE_URL` | unset | Cross-encoder base URL; Rust posts to `{RERANK_BASE_URL}/rerank` (set `RERANK_BASE_URL=http://host:port/v1` like Python — **not** including `/rerank`). |
| `RERANK_API_KEY` | `""` | `Authorization: Bearer` for reranker. |
| `RERANK_MODEL` | `jinaai/jina-reranker-v3.5` | Reranker model name. |
| `RERANK_TIMEOUT` | `15` | Rerank HTTP timeout in seconds. Fail-open (RRF order used on error). |
| `DECISION_API_URL` | unset | NVIDIA Nemotron Decision endpoint URL (e.g. `http://host:8031/decide`), used for zero-token routing (`use_bm25`/`use_rerank`/`use_graph`) and groundedness checks. Unset = decision features disabled. |
| `DECISION_API_KEY` | `""` | Token/key for decision service. |
| `DECISION_TIMEOUT` | `4.5` | Total decision call budget in seconds. |
| `DECISION_MAX_RETRIES` | `2` (0..5) | Extra attempts on transient failure. |
| `DEFAULT_LOCAL_MODEL_NAME` | `all-MiniLM-L6-v2` | Python used it for local `sentence-transformers` embeddings. Rust stores it in `CompatConfig` (`default_local_model_name`) for parity metadata, **but Rust does not run local `sentence-transformers`** — remote `EMBEDDING_BASE_URL` is required for vector embeddings. |
| `DEFAULT_LOCAL_DEVICE` | `cpu` | Same: stored in `CompatConfig.default_local_device` for metadata parity; no local PyTorch device is used in Rust. |
| `QUESTION_GEN_MAX_TOKENS` | `300` (Python) | Python Q2Q prompt max tokens; not a `config.rs` key in Rust (question generation uses `Config::build` and `llm` settings). |

### 6.4 Qdrant
| Variable | Default | Description |
| --- | --- | --- |
| `QDRANT_URL` | unset | Base URL of Qdrant REST API, e.g. `http://qdrant:6333` or gateway `https://edge.example/qdrant`. When unset, vector channels are skipped. |
| `QDRANT_API_KEY` | `""` | API key. |
| `QDRANT_AUTH_MODE` | `auto` | `auto`: URLs with a `qdrant` path segment use `Authorization: Bearer`, direct URLs use `api-key` header. Explicit `bearer` or `api-key` overrides detection. (`""` / unrecognized → `auto`.) |
| `QDRANT_DOCUMENTS_COLLECTION` | `byrag_documents` | Collection for chunk vectors. |
| `QDRANT_QUESTIONS_COLLECTION` | `byrag_questions` | Collection for generated question vectors. |
| `QDRANT_VECTOR_SIZE` | `1024` (1..65536) | Vector dimension used when creating collections and validating query vectors. |
| `QDRANT_TIMEOUT` | `3` | Qdrant HTTP request timeout in seconds. |
| `QDRANT_ENSURE_COLLECTIONS` | `1` (anything except `0` is true) | Checked by `byrag-rag-server` at startup (`main.rs`): best-effort create both collections with Cosine distance. Failures log a warning and do not block startup. |

### 6.5 Neo4j
| Variable | Default | Description |
| --- | --- | --- |
| `NEO4J_HTTP_URL` | unset (Python used Bolt only) | **Required for graph features in Rust.** Full HTTP transactional endpoint URL, e.g. `http://neo4j:7474/db/neo4j/tx/commit` (or `/db/<db>/tx/commit` for another database). |
| `NEO4J_HTTP_AUTH` | unset | **Sent verbatim as `Authorization` header value** by Rust `Neo4jClient`. Must include scheme, e.g. `Basic <base64(NEO4J_USER:NEO4J_PASSWORD)>`. Generate with `printf 'Basic %s' "$(printf 'neo4j:YOUR_PASSWORD' \| base64)"`. Never hardcode real passwords in compose files — pass via `.env` (`${NEO4J_HTTP_AUTH:?...}` is used in the bundled compose files). |
| `NEO4J_URI` | `bolt://localhost:7687` (Python) / `bolt://neo4j:7687` (compose) | Bolt URI. Rust does not run Bolt queries; it parses host/port for a fast TCP reachability probe (`is_reachable`, cached ~10s). |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / `password` (compose defaults `neo4j` / `password123`) | Used by the **bundled Neo4j container** (`NEO4J_AUTH`) and for building `NEO4J_HTTP_AUTH` externally. Rust `Neo4jClient` authenticates via `NEO4J_HTTP_AUTH` (Workers A/B1/B2 may also use these for compatibility fallbacks — set all four consistently). |
| `NEO4J_TIMEOUT` | — (Rust extra, default `5` s) | HTTP transaction request timeout in seconds. |
| `NEO4J_CONNECTION_TIMEOUT` (default `5.0`), `NEO4J_MAX_CONNECTION_POOL_SIZE` (default `50`) | Python Bolt driver settings | Replaced in Rust by pooled HTTP `reqwest::Client` (idle pool 16/host, `NEO4J_TIMEOUT`). |

### 6.6 Storage, Ingestion & Graph Bounds
| Variable | Default | Description |
| --- | --- | --- |
| `TENANT_DATA_ROOT` | `./tenant_data` (Python `tenant_data/`) | Root directory of per-tenant storage (`<root>/<tenant_id>/corpus.sqlite`, `ontology.json`, manifests, `.job_staging/`). Must be shared across all API and Worker nodes in a cluster. |
| `MAX_FILE_SIZE_MB` | `30` (1..4096) | Max upload file size in MB (`CompatConfig.max_file_size_mb`); Python `api.py` enforced `30MB` on `/api/build`, `/api/build-file`, `/api/jobs/build`. |
| `MAX_UPLOAD_BYTES` | `20971520` (20 MiB; 1..1e9) | Rust `BuildConfig.max_upload_bytes` byte limit per uploaded file. |
| `MAX_DOCUMENT_CHARS` | `2000000` (up to 50M) | Maximum extracted characters per document. |
| `MAX_CHUNKS_PER_BUILD` | `5000` (1..100000) | Maximum chunks per build. |
| `QUESTION_GEN_MAX_PER_CHUNK` | `3` (0..10) | Max generated Q2Q questions per chunk (0 disables). |
| `QUESTION_GEN_CONCURRENCY` | `4` (1..16) | Concurrent Q2Q generation calls (Rust `CompatConfig`/`BuildConfig`; compose sets `6` for workers). Python used `QUESTION_GEN_WORKERS` (default 4) for thread count — Rust reads `QUESTION_GEN_CONCURRENCY`. |
| `GRAPH_CONTEXT_MAX_RELATIONS` | `50` (1..500) | Max graph relations injected into retrieval context. |
| `GRAPH_CONTEXT_MAX_CHARS` | `4000` (200..20000) | Max character budget of graph context summary. |
| `GRAPH_CONTEXT_MAX_SEEDS` | `4` (1..20) | Max seed entities expanded per query. |
| `GRAPH_BUILD_CHUNK_SIZE` | `4000` (200..50000) | Character chunk size for graph entity/relation extraction. |
| `GRAPH_BUILD_MAX_CHUNKS` | `32` (1..500) | Max chunks processed in one graph build. |
| `GRAPH_BUILD_CONCURRENCY` | `4` (1..16) | Concurrent graph extraction calls. |
| `FAISS_HNSW_THRESHOLD` / `FAISS_HNSW_M` / `FAISS_HNSW_EF_CONSTRUCTION` / `FAISS_HNSW_EF_SEARCH` / `TENANT_CACHE_MAX_SIZE` | Python FAISS & index-LRU tuning | **Not applicable in Rust** — replaced by Qdrant's vector index and SQLite connections. |

### 6.7 Cache, Redis, Jobs & Cluster
| Variable | Default | Description |
| --- | --- | --- |
| `REDIS_URL` | unset | When non-empty, enables L2 Redis query/embedding cache and shared `corpus_version` (`byrag:ver:<tenant>`). Example `redis://redis:6379/0`. |
| `QUERY_CACHE_TTL_SECS` / `QUERY_CACHE_TTL_SECONDS` | `300` | Query cache TTL in seconds (`QUERY_CACHE_TTL_SECS` takes precedence). `0` disables query caching. |
| `QUERY_CACHE_SIZE` | Python `512` | Python L1 query LRU size. **Rust `config.rs` currently reads `QUERY_CACHE_CAPACITY` (default 2000)**; `QUERY_CACHE_SIZE` is kept in `.env.example` for Python parity. |
| `EMBED_CACHE_SIZE` | `2048` (Python L1 embedding LRU size) | Python L1 embed cache size; Redis L2 TTL defaults apply in Rust `TieredCache`. |
| `DISABLE_QUERY_CACHE` | `0` | `1` or `true` sets cache TTL to 0 and marks `disable_query_cache` in `CompatConfig`. |
| `JOB_BACKEND` | `local` | `local` = in-process pool (single node, no Redis needed); `redis` = Redis distributed queue (`byrag:jobs:queue` etc.), requires `REDIS_URL`. |
| `LOCAL_JOB_WORKERS` | `4` | In-process local job pool thread count (used when `JOB_BACKEND=local` / for local worker status reporting). |
| `NODE_ID` | `<hostname>-<pid>` | Unique node identifier recorded in `job.worker_id` and worker heartbeat key `byrag:workers:hb:<NODE_ID>`. Set distinct values when running multiple local workers on one host. |
| `NODE_ROLE` | `hybrid` | Reported in `/api/cluster/status` (`api` on API nodes, `worker` on worker containers in compose). |

### 6.8 HTTP, CORS, Rate Limits, Web Console & Logging
| Variable | Default | Description |
| --- | --- | --- |
| `BYRAG_BIND` | fallback `0.0.0.0:{PORT}` or `0.0.0.0:8000` | Full `host:port` bind address (takes precedence over `PORT`). `Dockerfile.rust` sets `BYRAG_BIND=0.0.0.0:8000`. |
| `PORT` | `8000` | Numeric port alternative when `BYRAG_BIND` is unset (`0.0.0.0:<PORT>`). |
| `ALLOWED_ORIGINS` | `""` (CORS disabled) | Comma-separated allowed origins, e.g. `https://app.example.com,https://admin.example.com`. Empty list = CORS off (same as Python). |
| `DISABLE_RATE_LIMIT` | `0` | `1` or `true` disables per-tenant request rate limiting. |
| `RATE_LIMIT_QUERY_PER_MINUTE` | `60` (1..100000) | Rust extra: per-tenant query rate limit (per minute). |
| `RATE_LIMIT_BUILD_PER_MINUTE` | `15` (1..100000) | Rust extra: per-tenant build rate limit (per minute). |
| `BYRAG_STATIC_DIR` | repo `./static` natively; `/app/static` in Docker | Directory containing `index.html` and static assets for `/` and `/static/*`. `Dockerfile.rust` sets `BYRAG_STATIC_DIR=/app/static` and copies `static/` there. |
| `RUST_LOG` | `byrag_rag=info,info` (`main.rs`), `info` (`byrag-worker`) | `tracing_subscriber` `EnvFilter` string, e.g. `byrag_rag=debug,info` or `warn`. |

### 6.9 Compose interpolation variables (used by `docker-compose.rust*.yml`, not read by Rust directly)
| Variable | Default in compose | Purpose |
| --- | --- | --- |
| `NEO4J_HEAP_INITIAL` / `NEO4J_HEAP_MAX` / `NEO4J_PAGECACHE` | `1G` / `4G` / `2G` (cluster), `1G` / `2G` / `1G` (single) | Neo4j JVM heap and pagecache sizing (`NEO4J_server_memory_*` envs). |

---

## 7. Multi-Node Cluster Topology & Runbooks

### 7.1 Single machine, zero extra services
- `byrag-rag-server` with defaults (no `REDIS_URL`, `JOB_BACKEND=local`, `QDRANT_URL` unset, `NEO4J_HTTP_URL` unset):
  - Works out of the box: Web Console `/`, registration/login/JWT, SQLite FTS5 corpus storage, local thread-pool jobs.
  - Semantic vector retrieval (`Q2Q` + `Doc vector`) requires Qdrant + an embedding endpoint to index/query vectors; without them only the BM25/FTS5 channel returns results (set `use_bm25=true` or `auto_route=true` in `/api/query`).
- Single machine with Neo4j + Qdrant containers and no Redis:
  - `docker compose -f docker-compose.rust.single.yml up -d --build` (`JOB_BACKEND=local`, `REDIS_URL=""`, `NEO4J_HTTP_URL` and `QDRANT_URL` pointed at bundled services).

### 7.2 Multi-machine / multi-container cluster
`docker-compose.rust.yml` mirrors `docker-compose.cluster.yml` and adds `qdrant` (since Rust vectors live in Qdrant, not in local FAISS files on `/shared`):

```bash
cp .env.example .env
# Set in .env (never commit real secrets):
#   AUTH_SECRET_KEY=<strong-random>
#   NEO4J_PASSWORD=<strong-password>
#   NEO4J_HTTP_AUTH=Basic <base64(neo4j:<strong-password>)>
#   LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
#   EMBEDDING_* / RERANK_* / DECISION_*
docker compose -f docker-compose.rust.yml up -d --build --scale api=2 --scale worker=3
```

Services started:
- `redis` (`redis:7-alpine`, AOF `appendonly yes`, `maxmemory 2gb`, `allkeys-lru`, `redis-cli ping` healthcheck, port `6379`, volume `redis_data`).
- `neo4j` (`neo4j:5.26-community`, heap/pagecache envs, `wget` HTTP healthcheck on `:7474`, ports `7474`/`7687`, volume `neo4j_data`).
- `qdrant` (`qdrant/qdrant:v1.15.5`, REST `6333`/gRPC `6334`, TCP healthcheck, volume `qdrant_data`). Bundled Qdrant runs without an API key by default; if you put Qdrant behind an authenticated gateway, set `QDRANT_API_KEY` and `QDRANT_AUTH_MODE` for API/worker nodes and enable `QDRANT__SERVICE__API_KEY` on `qdrant` yourself.
- `api` (built from `Dockerfile.rust`, `CMD` default `byrag-rag-server`, `ports: ["8000-8009:8000"]`, `NODE_ROLE=api`, `JOB_BACKEND=redis`, `REDIS_URL`, `QDRANT_URL=http://qdrant:6333`, `NEO4J_HTTP_URL=http://neo4j:7474/db/neo4j/tx/commit`, `TENANT_DATA_ROOT=/shared/tenant_data`, `AUTH_DB_PATH=/shared/auth/auth.db`, shared volume `shared_data` mounted at `/shared`, `depends_on` healthy `redis`/`neo4j`/`qdrant`). Scale with `--scale api=N` (put a load balancer in front of `8000..8009`).
- `worker` (same image, `command: ["/usr/local/bin/byrag-worker"]`, `NODE_ROLE=worker`, same `REDIS_URL`, `QDRANT_URL`, Neo4j, shared `/shared` volume, `depends_on` healthy `redis`/`neo4j`/`qdrant`). Scale with `--scale worker=M`.

**Deploying workers on separate physical machines (outside Compose):**
1. Mount the same shared filesystem (`TENANT_DATA_ROOT`, and ideally `AUTH_DB_PATH` on the same shared storage) at the **same paths** on API and worker machines.
2. Run:
   ```bash
   JOB_BACKEND=redis REDIS_URL=redis://<redis-host>:6379/0 \
   TENANT_DATA_ROOT=/mnt/shared/tenant_data \
   AUTH_DB_PATH=/mnt/shared/auth/auth.db \
   AUTH_SECRET_KEY="$AUTH_SECRET_KEY" \
   QDRANT_URL=http://<qdrant-host>:6333 \
   NEO4J_HTTP_URL=http://<neo4j-host>:7474/db/neo4j/tx/commit \
   NEO4J_HTTP_AUTH="Basic $(printf 'neo4j:<password>' | base64)" \
   NEO4J_URI=bolt://<neo4j-host>:7687 \
   ./byrag-worker
   ```
3. Alternatively run workers in containers with an NFS volume:
   ```bash
   docker run -d --name byrag-worker-1 --restart unless-stopped \
     -e JOB_BACKEND=redis -e REDIS_URL=redis://<redis-host>:6379/0 \
     -e NEO4J_HTTP_URL=http://<neo4j-host>:7474/db/neo4j/tx/commit \
     -e NEO4J_HTTP_AUTH="$NEO4J_HTTP_AUTH" \
     -v byrag-shared:/shared \
     --mount type=nfs,src=nfs.example:/export/byrag,dst=/shared \
     byrag-rust:latest /usr/local/bin/byrag-worker
   ```

**Permissions on named volumes:** `Dockerfile.rust` creates user `byrag` (uid/gid `10001`) and
pre-creates `/shared/tenant_data`, `/shared/auth`, `/app/tenant_data` owned by `byrag:byrag`, so
fresh Docker named volumes inherit writable ownership. If you mount an **existing** host
directory or pre-populated root-owned volume at `/shared` and get permission errors, either
`chown -R 10001:10001 <host-dir>` on the host or run a one-off:
`docker compose -f docker-compose.rust.yml run --rm --user root api chown -R byrag:byrag /shared`.

### 7.3 Health & verification
- Container healthcheck (built into `Dockerfile.rust`):
  `curl -fsS http://127.0.0.1:8000/api/health` every 30s (timeout 5s, 3 retries).
  > **Compose worker healthcheck note**: `Dockerfile.rust`'s `HEALTHCHECK` calls `curl http://127.0.0.1:8000/api/health`, which only applies to `byrag-rag-server` processes (a worker container doesn't listen on port 8000, so Docker would mark a worker container `unhealthy` in `docker ps` even though the worker loop is healthy). Therefore `worker` in `docker-compose.rust.yml` explicitly sets `healthcheck: {disable: true}`; worker liveness for cluster orchestration is published through Redis heartbeats (`byrag:workers:hb:<NODE_ID>`, 20s TTL) and `/api/cluster/status`. If you run standalone `docker run` workers, pass `--no-healthcheck`.
- Smoke test without Docker: `scripts/rust-smoke.sh` (see §8).

---

## 8. Smoke Testing and Black-Box Parity Tests

- **Rust binary smoke test** (`scripts/rust-smoke.sh`): starts `byrag-rag-server` in a temp dir on a
  free port with dummy auth secret and zero external endpoints, checks:
  `GET /api/health` (200 + `status: "ok"`), `POST /api/auth/register` (201),
  `POST /api/auth/token` form-urlencoded (200 + `access_token`), `GET /` (200 HTML),
  `GET /api/corpus/stats` with Bearer token (200). Kills the server via `trap` on exit.
  - By default `AUTH_SECRET_KEY` and `TENANT_DATA_ROOT`/`AUTH_DB_PATH` are pointed at a temp dir, so no
    real credentials or repo files are touched.
  - Pass `BYRAG_SMOKE_USE_ENV=1` to keep ambient `REDIS_URL`/`QDRANT_URL`/model env vars.
- **Python tests**: `pytest -v` runs the original Python unit/API tests.
- **Rust tests**: `cargo test -p byrag-rag` runs unit and integration tests (with mock upstream HTTP
  services; no external services or network needed).

---

## 9. Notes for Integrators (Environment Keys `config.rs` Must Read)

Keys passed by `docker-compose.rust.yml` / `docker-compose.rust.single.yml` that parity workers
(Workers A/B1/B2) must ensure are honored end-to-end:

1. `AUTH_SECRET_KEY` vs `BYRAG_AUTH_SECRET_KEY` — already aliased in `config.rs` (`BYRAG_AUTH_SECRET_KEY` then `AUTH_SECRET_KEY`); ensure every component (jobs/cache status, token handler) uses `config.auth.secret` and never reads env directly with a different precedence.
2. `JOB_BACKEND` and `LOCAL_JOB_WORKERS` — read by `jobs.rs` (`JobQueue::from_env`); `byrag-worker` requires `JOB_BACKEND=redis` and `REDIS_URL` (or defaults `JOB_BACKEND` to `redis` like Python `worker.py` when `REDIS_URL` is set).
3. `REDIS_URL` — read by `cache_tiered.rs` (`TieredCache::with_redis`, `CorpusVersions::with_redis`) and `jobs.rs`. Also handle `state.rs` calling `CorpusVersions::new` / `TieredCache::new` (which read `REDIS_URL` internally).
4. `NEO4J_HTTP_URL` and `NEO4J_HTTP_AUTH` — read by `config.rs` into `Neo4jConfig`; all graph handlers (including Worker A's `http_graph_extra.rs` and ontology audit/dedup/migrate) must use `state.neo4j` (`Neo4jClient`) rather than attempting Bolt connections. `NEO4J_URI` is for TCP reachability probes; `NEO4J_USER`/`NEO4J_PASSWORD` can be used to derive `Basic ...` as a convenience fallback if `NEO4J_HTTP_AUTH` is unset.
5. `QDRANT_ENSURE_COLLECTIONS` — read in `main.rs` startup bootstrap (`!= "0"`).
6. `BYRAG_STATIC_DIR` — must be read by `static_web.rs` when serving `/` and `/static/{*path}` (Docker sets `/app/static`; native default should fall back to repo `static/`). Current scaffold `static_web.rs` has placeholder bodies owned by Worker B1.
7. `MAX_FILE_SIZE_MB` vs `MAX_UPLOAD_BYTES` — multipart handlers (`ingest_pipeline.rs`, `/graph/build-file`, `jobs.rs` staging) should enforce `max_file_size_mb` (`MAX_FILE_SIZE_MB`, default 30 MB = 31,457,280 bytes per Python `api.py`) rather than the smaller `MAX_UPLOAD_BYTES` (20 MiB) default so 25 MB uploads behave like Python. Otherwise set `MAX_UPLOAD_BYTES` ≥ `MAX_FILE_SIZE_MB * 1048576` in env.
8. `QUERY_CACHE_SIZE` vs `QUERY_CACHE_CAPACITY` — `config.rs` reads `QUERY_CACHE_CAPACITY` (default 2000); Python uses `QUERY_CACHE_SIZE` (default 512). For full env parity add `QUERY_CACHE_SIZE` as an alias if desired.
9. `LLM_MODEL` vs `DEPLOYMENT_NAME` — `config.rs` reads `LLM_MODEL` only; document tells users to set `LLM_MODEL` explicitly.
10. `QUESTION_GEN_CONCURRENCY` vs Python `QUESTION_GEN_WORKERS` — compose passes `QUESTION_GEN_CONCURRENCY` (already in `config.rs`); Python `QUESTION_GEN_WORKERS` is not read by Rust.
