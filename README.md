# BY_RAG_V2

**English** | [简体中文](README.zh-CN.md)

**A high-performance, tenant-isolated Hybrid RAG, Ontology & Knowledge Graph platform — written in Rust.**

BY_RAG_V2 combines **Hybrid Retrieval (Q2Q question matching + Vector search + Bilingual BM25 + RRF fusion)** with an **Ontology-driven Knowledge Graph engine (Neo4j)**, **claim-level groundedness verification**, and an interactive **60fps Canvas Knowledge Graph Studio**. It is designed to serve both as a **standalone RAG API & Web console** and as the **retrieval & memory backend for [Agent-MemoryForge (AMF)](https://github.com/hellangleZ/Agent-MemoryForge)**.

---

## Highlights

- **Pure Rust, production-grade**: `byrag-rag-server` (Axum HTTP API + Web Console), `byrag-worker` (distributed Redis-queue worker), `byrag-mem` (agent memory service), and `byrag-mcp` (MCP adapter with 13 tools). Full test suite (1,250+ tests) and zero `clippy -D warnings` warnings.
- **Works with or without our LLM — three clean integration modes**:
  1. **Bring your own LLM** → call `POST /api/retrieve` to get hybrid evidence, Q2Q related questions, and graph context in milliseconds. **Never calls an LLM** on this route.
  2. **Use the built-in LLM for one-shot answers** → call `POST /api/query` (JSON) or `POST /api/query/stream` (SSE) with citations, routing metadata, stage timings (`timings_ms`), and claim-level `groundedness` verification. Tunable thinking-model latency via `reasoning_effort`.
  3. **Agent long-term memory** → run `byrag-mem` (`/v1/memory/*`) or connect via MCP `memory_*` tools. **Never invokes LLM or Decision** on memory paths.
- **60fps Canvas Graph Studio & Reversible Entity Resolution**:
  - High-performance Canvas 2D graph renderer (`static/graph_canvas.js`): force-directed layout, Top-N filtering, zoom/pan, click-to-expand, neighbor highlighting, edge-label toggle.
  - Ontology presets (`general`, `enterprise`, `literature`, `legal_finance`) with custom schemas, LLM schema suggestion, and compliance audit.
  - **Reviewable, undoable deduplication**: false-alias/noise filtering, `preview` → `apply` (partial selection) and `undo` with server-side snapshots — never merges away data silently.
- **Reasoning-model friendly by default**:
  - `reasoning_effort` (`minimal` / `low` / `medium` / `high`) controls thinking-model chain-of-thought length so answers return in ~1s instead of 30s of internal monologue. Non-reasoning models (e.g. `gpt-4o`) are untouched.
  - Default `LLM_TIMEOUT` is **1200s (20 minutes)** to accommodate complex reasoning/tool schedules; network and retrieval timeouts are sized for cross-machine deployments.
  - Configurable upstream concurrency (`EMBEDDING_MAX_WORKERS`, default **4**) and cross-request query batching (coalescing) for `byrag-mem`.
- **Multi-tenant & secure by default**: JWT + bcrypt auth (OAuth2 form or JSON login), per-tenant Qdrant / Neo4j / SQLite isolation, SSRF-hardened URL ingestion, `extra="forbid"` query schemas (`vectorizer_params` rejected with **422**), per-tenant rate limits, and sanitized error responses.

---

## Quick Start

### Option 1 — One-command Full Stack (BY_RAG + Agent-MemoryForge, Docker)

Deploys **BY_RAG (API + worker + `byrag-mem`) + AMF (gateway + distill worker) + Redis + Qdrant + Neo4j** as one Compose stack with automatically generated strong random secrets.

**Step 1 — Clone both repos side by side** (Docker 24+ and Docker Compose v2 required):

```bash
git clone https://github.com/hellangleZ/BY_RAG_V2.git
git clone https://github.com/hellangleZ/Agent-MemoryForge.git
cd BY_RAG_V2
```

**Step 2 — Generate `.env.full-stack` and fill in only your model endpoints**:

```bash
./scripts/init-full-stack-env.sh
# Edit .env.full-stack — passwords are already auto-generated.
# Only set: LLM_BASE_URL / LLM_API_KEY / LLM_MODEL,
# EMBEDDING_BASE_URL / EMBEDDING_API_KEY / EMBEDDING_MODEL
# (optional: RERANK_*, DECISION_API_URL / DECISION_API_KEY, LLM_REASONING_EFFORT).
```

**Step 3 — Launch and auto-run smoke checks**:

```bash
./scripts/deploy-full-stack.sh up
```

- **Web Console**: `http://localhost:8000` (or set `BYRAG_API_HOST_PORT` to change the host port)
- **AMF Gateway**: `http://localhost:8080` · **`byrag-mem`**: `http://localhost:8010`
- **Offline API Docs**: `http://localhost:8000/docs` (`/openapi.json` for machine-readable spec)

**Split across two machines** (AMF and BY_RAG on different hosts):

```bash
# Node A (infra + BY_RAG):
./scripts/deploy-full-stack.sh up --roles infra,byrag
# Node B (AMF only): set BYRAG_MEM_URL and REDIS_HOST to Node A's internal IP in .env.full-stack, then:
./scripts/deploy-full-stack.sh up --roles amf
```

Full guide: [Full-Stack Deployment Guide (English)](docs/FULL_STACK_DEPLOYMENT.en.md) · [中文部署指南](docs/FULL_STACK_DEPLOYMENT.md)

---

### Option 2 — Standalone BY_RAG (Docker)

```bash
cp .env.example .env
# Set at minimum: AUTH_SECRET_KEY, QDRANT_API_KEY, and LLM / EMBEDDING endpoints & keys.
docker compose -f docker-compose.rust.yml up -d --build
```

Or run natively with Cargo:

```bash
cargo build --release -p byrag-rag --bins
export AUTH_SECRET_KEY="<32+ char random secret>"
export LLM_PROVIDER=openai_responses LLM_BASE_URL=https://your-llm/v1 LLM_API_KEY=... LLM_MODEL=...
export EMBEDDING_BASE_URL=https://your-embedding/v1 EMBEDDING_API_KEY=... EMBEDDING_MODEL=...
export QDRANT_URL=http://localhost:6333 QDRANT_API_KEY=...
./rust/target/release/byrag-rag-server
```

---

## API at a Glance (and Choosing the Right Endpoint)

Authenticate to get a JWT:

```bash
curl -X POST http://localhost:8000/api/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"alice","password":"Passw0rd!2027"}'

TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/token \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'username=alice&password=Passw0rd!2027' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
```

### Mode A — You have your own LLM: use `/api/retrieve` (no LLM call, fastest)

```bash
curl -X POST http://localhost:8000/api/retrieve \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"How does RadixAttention reuse KV cache?","top_k":5,"use_bm25":true,"use_graph":true}'
```

Returns `source_documents`, `related_questions`, `graph_context`, `graph_enhanced`, and `routing_decision`. **No LLM is invoked.**

### Mode B — Use our LLM to answer: `/api/query` or `/api/query/stream`

```bash
# Non-streaming with controlled thinking effort:
curl -X POST http://localhost:8000/api/query \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{
        "question": "Compare SGLang and DeepSeek KV-cache optimizations",
        "auto_route": true,
        "top_k": 5,
        "reasoning_effort": "low"
      }'

# Streaming SSE (meta -> delta -> verifying -> done):
curl -N -X POST http://localhost:8000/api/query/stream \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"What is SGLang?","use_bm25":true,"reasoning_effort":"minimal"}'
```

- **`reasoning_effort`** (optional): `minimal` | `low` | `medium` | `high` (or `off` to disable thinking on Responses models). Precedence: request `reasoning_effort` > `LLM_REASONING_EFFORT` env > reasoning-model preset default (`minimal` for manual queries, `low` for `auto_route` on Muse/Glimmer models). Non-reasoning models are never given a `reasoning` field unless explicitly requested.
- **Request security**: unknown fields and `vectorizer_params` are rejected with **422** (`extra="forbid"`); embedding endpoints are **always** resolved server-side.

### Ingest documents (async with real-time progress, or sync)

```bash
# Async job submission (HTTP 202), supports optional knowledge-graph extraction:
curl -X POST http://localhost:8000/api/jobs/build \
  -H "Authorization: Bearer $TOKEN" \
  -F "files=@notes.pdf" -F "chunk_sizes=500" -F "use_bm25=true" -F "also_build_graph=true"

# Poll job status & live progress message:
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/api/jobs/<job_id>
```

Job `progress` and `message` update live per completed chunk during Q2Q generation and graph extraction (`0% → 35% … 65% → 70%–99% → 100%`).

---

## Main Endpoints

| Group | Endpoints | Notes |
|---|---|---|
| Auth & Tenant | `POST /api/auth/register`, `POST /api/auth/token`, `GET /api/me`, `GET`/`POST /api/tenant/users` | OAuth2 form & JSON login, JWT, bcrypt |
| Retrieval & QA | `POST /api/retrieve`, `POST /api/query`, `POST /api/query/stream` | `/api/retrieve` never calls LLM; QA supports `reasoning_effort`, `groundedness`, SSE |
| Ingestion | `POST /api/build`, `POST /api/build/upload`, `POST /api/build-url` | `.txt` `.md` `.pdf` `.docx` `.csv` (UTF-8/BOM/GBK/GB18030 fallback), URL SSRF protection, section-aware chunking, Q2Q |
| Jobs & Cluster | `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/cluster/status` | Local + Redis backends, crash recovery, worker heartbeats, stale-job reclaim |
| Corpus Governance | `GET /api/corpus/stats`, `GET /api/questions`, `GET /api/consistency`, `DELETE /api/corpus` | Clear preserves ontology & job staging |
| Graph & Ontology | 20+ `/graph/*` endpoints: `build`, `build-file`, `data`, `search`, `path`, `neighbors`, `relations`, `stats`, `documents`, `ontology` CRUD/presets/suggest/audit, `health` | Neo4j HTTP Transaction API, per-tenant `tenant_id` scope |
| Deduplication | `/graph/dedup/candidates`, `confirm`, `merge` (`preview`, `undo_id`), `preview`, `apply`, `undo`, `dismiss` | Reversible, snapshot-backed reviewed merges |
| Memory (separate service) | `byrag-mem` on `/v1/memory/*` (`write`, `search`, `read`, `retrieve`, `context` via AMF, `status`, `stats`) | Separate service key `x-agent-memory-service-key`, **never** calls LLM/Decision |
| Ops & Docs | `/`, `/static/*`, `/health`, `/api/health`, `/metrics`, `/api/metrics`, `/docs`, `/openapi.json` | 60fps Portal, offline docs, Prometheus metrics |

For complete route and environment-variable mapping, see [`docs/RUST_PARITY.md`](docs/RUST_PARITY.md) and the machine-readable `/openapi.json`.

---

## Architecture & Storage

- **Storage (Rust)**:
  - **Qdrant** (`byrag_documents`, `byrag_questions`) for vector & Q2Q indexes (upsert via `PUT /collections/<name>/points`, Bearer auth on `/qdrant` edge proxy).
  - **Per-tenant SQLite + FTS5** (`<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`) for BM25 lexical retrieval and metadata.
  - **Neo4j** for the document knowledge graph (`(:Entity)` / `[:RELATES]`, tenant-scoped, accessed over Neo4j HTTP Transaction API).
  - **SQLite `auth.db` + bcrypt + HS256 JWT** for user accounts; `ontology.json` per tenant for ontology persistence.
- **Tenant isolation**: every Qdrant query/delete and every Cypher statement filters by `tenant_id` derived from the authenticated JWT (never from request bodies).
- **Multi-machine / cluster safety**:
  - Keep `auth.db` and `corpus.sqlite` (SQLite WAL) on **local filesystems**, never on NFS/EFS. Shared tenant corpus writes across containers rely on Redis jobs + Qdrant/Neo4j; use one writer per tenant corpus or serialized job queues.
  - Multi-replica deployments **must** share a fixed `AUTH_SECRET_KEY`, `REDIS_PASSWORD`, `NEO4J_PASSWORD`, and `QDRANT_API_KEY` (enforced by Compose `${VAR:?}` checks).

---

## MCP Integration

`byrag-mcp` exposes 13 MCP tools:

- **Memory tools** (`memory_write`, `memory_search`, `memory_read`, `memory_get`, `memory_delete`, `memory_stats`, `memory_status`, `memory_context`): talk only to `/v1/memory/*` memory backends (BY_RAG `byrag-mem` or AMF gateway). **Never call document Q&A or LLM.**
- **Document / Graph tools** (`rag_build`, `rag_query`, `graph_search`, `graph_neighbors`, `graph_path`): talk to `byrag-rag-server`.

---

## Verification

```bash
cargo clippy --workspace --all-targets -- -D warnings   # 0 warnings
cargo test --workspace                                  # 1250+ tests
python3 scripts/original_parity/run_original_parity.py  # out-of-process black-box scenarios (uses Python reference scripts)
```

CI workflow `.github/workflows/full-stack-compose.yml` builds the full-stack Docker images and runs container smoke checks on relevant changes.

## Repository Layout

```
rust/
  byrag-rag/      # Document/graph RAG HTTP server + distributed worker (Axum)
  byrag-memory/   # Agent memory service binary (byrag-mem) & library
  byrag-mcp/      # MCP adapter (stdio / HTTP, 13 tools)
  byrag-vector/   # Vector index, embedding batching & coalescing, reranking
  byrag-types/    # Shared contract types
static/           # 60fps Canvas Graph Studio & Portal (no build step required)
scripts/          # One-command full-stack deploy / smoke / parity scripts
docs/             # Parity reference and full-stack deployment guides
```
