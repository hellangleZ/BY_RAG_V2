# BY_RAG_V2

**English** | [简体中文](README.zh-CN.md)

**BY_RAG helps enterprise agents identify the applicable rule and cite the passage behind it.** An engineer asks whether OrcaPay can ship on Friday. The policy only mentions a release freeze on EastCluster. Three capabilities connect the question to the evidence.

- **Ontology** lets the enterprise define services, clusters and valid deployment relationships. The agent can follow OrcaPay’s deployment to EastCluster and find the relevant handbook.
- **Q2Q** matches “Can we ship on Friday?” to questions the handbook answers, such as “When do releases freeze?” The answer cites the original passage.
- **Decision** selects search channels while the query is being embedded. Straightforward questions can skip graph traversal or reranking to reduce latency.

## From a business question to a source passage

```mermaid
flowchart TD
    Q["Can OrcaPay ship on Friday?"] --> D["Decision selects channels"]
    Q --> V["Embed the question in parallel"]
    D --> S["Search the tenant corpus"]
    V --> S
    S --> A["Ontology and graph<br/>OrcaPay runs on EastCluster"]
    S --> B["Q2Q<br/>When do releases freeze?"]
    S --> C["Text and BM25<br/>Friday release window"]
    A --> R["Fuse passage ranks · optional reranking"]
    B --> R
    C --> R
    R --> P["Handbook §4 · EastCluster freezes releases on Fridays"]
    classDef focus fill:#dcfce7,stroke:#15803d,color:#14532d
    class P focus
```

**What changes compared with a basic vector search?** A search over passage embeddings alone depends on the similarity between the question and the text. In this shared-corpus example, the graph supplies the missing cluster name and Q2Q supplies an alternative way to find the rule. The handbook supplies the evidence. Decision can skip channels for a simple lookup. The application still checks for an approved exception.

## Where BY_RAG fits in your application

```mermaid
flowchart TD
    A["Shared manuals"] --> B["Index passages, questions<br/>and optional relationships"]
    C["Restricted files"] --> D["Stage revisions and sync rights<br/>Publish by scope and time"]
    B --> E["BY_RAG · evidence for the caller"]
    D --> E
    E --> F["POST /api/retrieve<br/>Passages for your own model"]
    E --> G["POST /api/query<br/>Answer with citations"]
    E --> H["MCP tools<br/>Evidence for an agent"]
```

**Choose the output your product needs.** Use `source_documents` to show a passage in your own UI, `/api/query/stream` for a streaming answer, or MCP for a tool-using agent. Controlled documents are searched within the authorized set and stay out of the shared graph and public question suggestions.

[Product walkthrough and screenshots](docs/PRODUCT_GUIDE.zh-CN.md) · [Enterprise ingestion and permissions](docs/ENTERPRISE_INGESTION.zh-CN.md) · [Ontology contract](docs/FACT_SCHEMA.zh-CN.md) · [Agent-MemoryForge](https://github.com/hellangleZ/Agent-MemoryForge)

Run BY_RAG independently for document evidence. Pair it with AMF to remember decisions and preferences. A remembered rollout plan and a published freeze policy serve different purposes. Preserve both sources when they disagree.

## Which policy can an employee rely on?

**“Can our Paris team deploy on Friday?”** The global policy (v2) freezes Friday releases. France has approved an exception (v3) for projects with sign-off, effective 1 March. A February search still returns the freeze. From March, a search in the France business scope returns the exception. Other regions keep the global rule. The employee needs read access in every case.

[![Global and French release policies before and after 1 March, including the effect of revocation](docs/assets/policy-timeline.png)](docs/assets/policy-timeline.png)

### Carry source permissions into search

Connect your enterprise identity provider to map employees to a tenant and corpus. **The tenant determines the corpus, document permissions determine readership, and business scope selects the applicable revision.** Selecting France grants no additional access.

| Source | How access follows the document | Business use |
|---|---|---|
| Direct upload | Only the creator can read it initially. The owner can name readers in the same corpus. | Legal reviews a contract before sharing it with the project team. |
| Microsoft 365 | Microsoft Graph uses delegated access to SharePoint or OneDrive. The connector grants the mapped employee access only to files they can download. | An employee’s assistant can look up team documents on their behalf. |
| File server | The connector opens files through the employee’s SMB mount and grants access to that mapped employee. | Departments keep their existing file shares and access controls. |
| Internal systems | The open SDK accepts users, groups, exclusions, inheritance sources and expiry times. Your connector resolves effective permissions from parent folders or business roles. | Finance grants access to a folder with an exception for a specific file. |

Suppose Alice inherits folder access through Finance and a file explicitly excludes Bob. Once the SDK syncs these rules, the exclusion takes precedence. Bob cannot retrieve the text. When Alice changes teams, updating group membership removes her access without reindexing. **Once revocation syncs, old citations and historical searches can no longer fetch the text.** Copies already delivered remain subject to your retention policies.

The built-in Graph and SMB connectors sync one employee’s effective access per binding. Grants default to five minutes. Source changes take time to sync. Missing, expired or explicitly incomplete permission snapshots block access. For organization-wide permission lists, nested groups or directory inheritance, use the SDK to connect your authorization system.

> **Choose the right import path.** Use controlled documents for restricted material. Legacy shared builds and URL imports expose content to the whole corpus without file permissions. Remove shared copies when migrating sensitive material.

### Manage revisions, effective dates and rollback

1. **Keep identical names separate.** Two departments can upload `policy.txt` independently. Each gets its own document ID, readers and history. Submit a revision from an existing document to keep its identity across a rename.
2. **Schedule an approved change.** Indexing creates a candidate. The owner reviews the author, change note, fingerprint and text, selects a scope and effective window, then publishes. Rollback adds a release with a reason and preserves the original history.
3. **Trace the answer.** Searches default to the current global release. An effective regional release takes precedence for that scope, with global fallback. Historical lookups still enforce current permissions. Citations identify the document, revision, release and passage.
4. **Handle conflicting policies.** Stale publication attempts are rejected. Conflicting effective releases for one document in one scope stop selection. When separate policies surface contradictory terms, the business owner should review both passages and any approved exception before acting.

**Inside the console** · The first two rows share a document ID across a rename. The third row shares a filename with the second but has its own release history. Click the screenshot for full resolution.

[![Current revision, rollback action and independent document with the same filename in the Chinese console](docs/assets/revision-history.png)](docs/assets/revision-history.png)

[Publication and rollback](docs/DOCUMENT_VERSIONS.md) · [Connectors and open SDK](connectors/python/README.md) · [Enterprise identity and tenancy](docs/ENTERPRISE_ACCOUNT_INTEGRATION.md) · [Console walkthrough](docs/PRODUCT_GUIDE.zh-CN.md)

## Enterprise scaling and ownership

Add Redis consumers for independent ingestion jobs. Online requests can run routing alongside query embedding. Tune question generation and embedding concurrency independently during ingestion.

| Owner | Responsibility |
|---|---|
| BY_RAG application | Request concurrency, queue consumption, model calls, tenant isolation and consistent business writes |
| Enterprise platform or managed provider | Clustering, replication, leader election, failover, backup, recovery and capacity planning for databases, Redis, Qdrant and Neo4j |

Supply compatible service endpoints, credentials and network policies. Check driver protocol and failover compatibility before rollout. The bundled Compose stack uses single-instance dependencies. Keep one writer per SQLite corpus and release timeline. Partition tenants with stable routing across hosts. Sharing a SQLite directory cannot provide multi-writer availability.

## Highlights

- **Pure Rust, production-grade**: `byrag-rag-server` (Axum HTTP API + Web Console), `byrag-worker` (distributed Redis-queue worker), `byrag-mem` (agent memory service), and `byrag-mcp` (MCP adapter with 14 tools). Full test suite (1,250+ tests) and zero `clippy -D warnings` warnings.
- **Works with or without our LLM — three clean integration modes**:
  1. **Bring your own LLM** → call `POST /api/retrieve` to get hybrid evidence, Q2Q related questions, and graph context without generating an answer. Set `auto_route: false` to bypass Decision routing.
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

Full guide: [Full-Stack Deployment Guide (English)](docs/FULL_STACK_DEPLOYMENT.en.md) · [中文部署指南](docs/FULL_STACK_DEPLOYMENT.md) (see also [Enterprise projection and `context_pack`](docs/FULL_STACK_DEPLOYMENT.en.md#enterprise-tenant-projection-and-context_pack-mcp))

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

### Mode A — You have your own LLM: use `/api/retrieve` (source passages only)

```bash
curl -X POST http://localhost:8000/api/retrieve \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"How does RadixAttention reuse KV cache?","top_k":5,"use_bm25":true,"use_graph":true}'
```

Returns `source_documents`, `related_questions`, `graph_context`, `graph_enhanced`, and `routing_decision`. This endpoint skips answer generation. Set `auto_route: false` to bypass Decision.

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
| Retrieval & QA | `POST /api/retrieve`, `POST /api/query`, `POST /api/query/stream` | `/api/retrieve` skips answer generation and may use Decision routing. QA supports `reasoning_effort`, `groundedness`, SSE |
| Ingestion | `POST /api/build`, `POST /api/build/upload`, `POST /api/build-url` | `.txt` `.md` `.pdf` `.docx` `.csv` (UTF-8/BOM/GBK/GB18030 fallback), URL SSRF protection, section-aware chunking, Q2Q |
| Jobs & Cluster | `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/cluster/status` | Local + Redis backends, crash recovery, worker heartbeats, stale-job reclaim |
| Corpus Governance | `GET /api/corpus/stats`, `GET /api/questions`, `GET /api/consistency`, `DELETE /api/corpus` | Clear preserves ontology & job staging |
| Graph & Ontology | 20+ `/graph/*` endpoints: `build`, `build-file`, `data`, `search`, `path`, `neighbors`, `relations`, `stats`, `documents`, `ontology` CRUD/presets/suggest/audit, `health` | Neo4j HTTP Transaction API, per-tenant `tenant_id` scope |
| Deduplication | `/graph/dedup/candidates`, `confirm`, `merge` (`preview`, `undo_id`), `preview`, `apply`, `undo`, `dismiss` | Reversible, snapshot-backed reviewed merges |
| Memory (separate service) | `byrag-mem` on `/v1/memory/*` (`write`, `search`, `read`, `retrieve`, `context` via AMF, `status`, `stats`) | Separate service key `x-agent-memory-service-key`, **never** calls LLM/Decision |
| Ops & Docs | `/`, `/static/*`, `/health`, `/api/health`, `/metrics`, `/api/metrics`, `/docs`, `/openapi.json` | 60fps Portal, offline docs, Prometheus metrics |

For complete route and environment-variable mapping, see [`docs/RUST_PARITY.md`](docs/RUST_PARITY.md) and the machine-readable `/openapi.json`.

## Memory Tiers, Canonical JSON & Format Validation (`byrag-mem`)

`byrag-mem` (`/v1/memory/*`) stores **exactly three** memory tiers — legacy `wm` and `graph` memory tiers are removed and rejected with **HTTP 422** (`preferences` and `stm` are owner-private, `semantic` is workspace-shared). This is separate from `byrag-rag`'s Neo4j document knowledge graph (`/graph/*`, `graph_search`, `graph_neighbors`, `graph_path`), which is unchanged.

* **Canonical JSON schemas** (`search.hits[].data` for all 3 tiers; `stm` `/read` items have the exact 15 keys; `preferences` `/read` returns `{key: native_value}` map or single native value; `semantic` `/read` returns 422 → use `/search`):
  - `preferences` `data` (**11 keys**): `{key, value, type, user_id, valid_from, valid_until, recorded_at, created_at, updated_at, expires_at, entry_id}`. `value` keeps its native JSON type (`"123"` stays string, `15` stays number); `created_at` is preserved across upserts while `recorded_at`/`updated_at` update.
  - `semantic` `data` (**15 keys**): `{text, category, tags, importance, source, user_id, occurred_at, valid_from, valid_until, recorded_at, created_at, expires_at, supersedes, relationship, entry_id}`.
  - `stm` `data` / `/read` items (**15 keys**): `{summary, content, covers_from_turn, covers_to_turn, round_id, conversation_id, key_points, occurred_at, occurred_from, occurred_to, recorded_at, created_at, expires_at, relationship, entry_id}` (`content == summary` so old and new readers both work).
* **Bitemporal times** (UTC `YYYY-MM-DDTHH:MM:SSZ` strings; input also accepts RFC 3339 offsets and epoch seconds): `recorded_at` = system record time vs `occurred_at`/`occurred_from`/`occurred_to` (event time) and `valid_from`/`valid_until` (validity window). Query params `as_of` (`recorded_at <= as_of`, "what we knew then") and `valid_at` (event/valid time at that instant) are independent.
* **Lifecycle & conflict handling**: TTL (`ttl_s` or explicit `expires_at`, which wins over `ttl_s`) and superseded entries (`metadata.superseded_by`) are filtered by default on all reads/searches/retrieve lanes (over-fetch buffer `min(500, max(limit*5, limit+100))` applied before post-filters; `include_superseded: true` opts back in). Explicit `supersedes: [entry_id, ...]` marks older entries without deleting them and never lets one user supersede another user's private entries (403). `auto_supersede: true` on `semantic` only auto-supersedes single-valued relations (`hosted_in`, `deployed_in`, `reports_to`, `belongs_to`), never multi-valued ones (`depends_on` etc.).
* **Relationships as fields (not a `graph` memory tier)**: `relationship` is `null` or `{"subject": "...", "relation": "canonical_predicate", "object": "..."}` (e.g. `"Depends On"` → `"depends_on"`, `"托管于"` → `"hosted_in"`). Filter via `entity` (matches `subject` or `object` case-insensitively) and/or `relation` on `/search` and `/retrieve`.
* **Lenient input + tolerant salvage**: `WriteRequest` accepts `data` (alias `json`) or legacy `content` / `metadata.key` / `metadata.value` / `metadata.stm_summary`. LLM format flaws on non-text fields are salvaged (bad timestamps → `null`, inverted windows → `null`, string `tags` → array, `category` synonyms → canonical enum or `"fact"`, `importance` clamped `0..1`, missing `relation` → `"related_to"`) and flagged with `metadata.format_repaired: true` + `metadata.format_notes` — **never 422** over salvageable field flaws. The only `422` hard rejections are removed `wm`/`graph` tiers/targets, truly blank memory text / missing preference key after all fallbacks, and invalid query filter timestamps/values.
* **Backward-compat fields**: `task_id` (and `target`) remain optional on `WriteRequest` / `ReadRequest` only so existing clients sending `task_id` don't hit an unknown-field error; `task_id` is informational metadata and **never** creates `wm/` paths. Legacy pre-upgrade `wm`/`graph` rows and Qdrant vectors are also excluded from recall via tier allowlists.
* **Standalone format check script**: run `BYRAG_MEM_URL=http://127.0.0.1:8010 MEMORY_SERVICE_API_KEY="$MEMORY_SERVICE_API_KEY" python3 scripts/validate_memory_format.py` (stdlib-only Python, unique test tenant, deletes all written entries in `finally`).

Full schemas, field rules, `exclude_recent_turns` semantics and salvage table: **[`docs/MEMORY_TIERS_AND_SCHEMAS.md`](docs/MEMORY_TIERS_AND_SCHEMAS.md)**.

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

`byrag-mcp` exposes 14 MCP tools:

- **Memory tools** (`memory_write`, `memory_search`, `memory_read`, `memory_get`, `memory_delete`, `memory_stats`, `memory_status`, `memory_context`): talk only to `/v1/memory/*` memory backends (BY_RAG `byrag-mem` or AMF gateway). **Never call document Q&A or LLM.**
- **Fused context tool** (`context_pack`): queries memory (`byrag-mem` `POST /v1/memory/retrieve`) **and** document evidence (`POST /api/retrieve`) **concurrently** under one bounded budget. **Pure retrieval — never calls `/api/query`, `/api/query/stream`, Decision groundedness, or any LLM generation.** (May call the embedding/reranker HTTP services and, if `auto_route=true` is explicitly passed, the Decision channel router; `auto_route` defaults to `false`.)
- **Document / Graph tools** (`rag_build`, `rag_query`, `graph_search`, `graph_neighbors`, `graph_path`): talk to `byrag-rag-server`. `rag_query` is the only tool that calls an LLM.

### `context_pack` — dual memory + document context in one call

Inspired by the 3-scenario A/B/C benchmark (AMF local FTS 5.3/10 → AMF `byrag` profile 7.3/10 → **dual memory + BY_RAG document retrieval 9.7/10**), `context_pack` gives an external LLM both memory facts (user preferences, semantic facts with optional entity relationships, and STM conversation summaries) and exact document-only parameters in a single tool call.

| Argument | Type | Default | Meaning |
|---|---|---|---|
| `query` (required) | string | — | Non-empty query (1–4000 chars) used for both backends |
| `top_k` | integer | `8` | Memory items per lane / preferences cap, clamped to `1..=50` |
| `doc_top_k` | integer | `5` | Document chunks requested (`1..=50`), automatically clamped to BY_RAG's `1..=20` limit for `/api/retrieve` |
| `tiers` | string[] | all tiers | Subset of `preferences`, `semantic`, `stm` (`wm`/`graph` memory tiers are removed and rejected) |
| `include_memory` | boolean | `true` | Query `byrag-mem` `/v1/memory/retrieve` |
| `include_documents` | boolean | `true` | Query `byrag-rag` `/api/retrieve` |
| `timeout_ms` | integer | `2000` | Overall per-backend budget in ms, clamped to `50..=10000` (never unbounded) |
| `workspace_id` | string | `BYRAG_MCP_WORKSPACE_ID` | Workspace passed to memory (and to projected BY_RAG documents); **never** changes `tenant_id` |
| `conversation_id` | string | unset | Enables a `stm` `read` lane; without it `stm` is retrieved via `search` |
| `exclude_recent_turns` | integer | unset | Excludes STM summaries overlapping the last N turns (zero overlap with the agent's recent raw history) |
| `as_of` | string (ISO 8601) | unset | Record-time point-in-time filter (`recorded_at <= as_of`), forwarded inside each retrieve query |
| `entity` / `relation` | string | unset | Filter memory search lanes by relationship entity (`subject` or `object`) and canonical predicate |
| `max_chars` | integer | `12000` | Maximum characters of the rendered text block (minimum `200`) |
| `use_bm25` / `use_graph` / `use_rerank` | boolean | unset | Optional pass-through flags to `/api/retrieve` |
| `auto_route` | boolean | `false` | `/api/retrieve` remote Decision channel routing (off by default to keep latency low and avoid Decision calls) |

`context_pack` **does not accept** `tenant_id`, `actor_user_id`, or `actor_role` in tool arguments (`additionalProperties: false`).

**Output**
- Text block with labeled sections:
  ```text
  <memory_context>
  [tier: preferences]
  - [M1] (score=n/a) style: concise bullet points — preferences/alice.md
  [tier: semantic]
  - [M2] (score=0.9123) The team deploys every Tuesday — memory/2027-01-02.md:1
  </memory_context>

  <document_context>
  - [D1] (source=networking.md, id=networking_size_500_chunk_0, score=0.9812) The gRPC client timeout is fixed at 120ms.
  </document_context>
  ```
- MCP `structuredContent`:
  - `memories`: array of `{lane, tier, score?, text, source?, entry_id?, summary?, relationship?, occurred_at?, recorded_at?}`
  - `documents`: array of `{id?, source, text, score?}`
  - `timings_ms`: `{memory_ms, documents_ms, total_ms}`
  - `degraded`: `boolean`
  - `warnings`: `string[]`

**Graceful partial degradation vs. fail-closed authorization**
- **Fail closed on `401`/`403`**: if EITHER backend (`byrag-mem` `/v1/memory/retrieve` or `byrag-rag` `/api/retrieve`) returns HTTP `401` or `403`, `context_pack` returns `isError: true` immediately with **no `memories` and no `documents`** in text or `structuredContent` (`degraded: false`). A `401`/`403` means the caller's identity or authorization was rejected (e.g. deactivated user/tenant or bad key), never a transient outage — private memory from one side is never leaked when the other side rejects authorization.
- **Memory-only reads under projection auth (`include_documents: false`)**: when `include_documents=false` and `context_pack` uses tenant projection (`RagAuth::Projection`), `context_pack` concurrently sends a lightweight `GET {BYRAG_MCP_RAG_URL}/api/me` with the same projection headers (`X-Byrag-Tenant-Key`, `X-Tenant-Id`, `X-Workspace-Id`, `X-Actor-User-Id` when set) to verify the tenant/user is still active in `byrag-rag`. `401`/`403` fails closed with zero memories; `200` returns memories without calling `/api/retrieve` (non-auth `/api/me` failures degrade gracefully with a warning). Bearer JWT callers are already verified against `/api/me` at MCP HTTP authentication, and `include_documents=true` relies on `/api/retrieve` itself (no extra `/api/me` call).
- **Non-auth partial failures degrade gracefully**: a non-auth failure or timeout on one backend (connection error, HTTP `5xx`, HTTP `400` unbuilt corpus `"Missing required files: corpus metadata"`, other non-401/403 `4xx`, or non-empty `channel_errors` on HTTP `200` `/api/retrieve`) returns the surviving backend's results with `isError: false`, `degraded: true`, populated `warnings`, and a `DEGRADED` note in the text block.
- Both requested backends fail with non-auth errors: returns an explicit tool error (`isError: true`), never a fake empty success.

**Configuration & environment**

| Variable | Default | Meaning |
|---|---|---|
| `BYRAG_MCP_MEMORY_URL` | `http://127.0.0.1:8080` | `byrag-mem` base URL |
| `BYRAG_MCP_MEMORY_KEY` | unset | Service key sent as `x-agent-memory-service-key` to `byrag-mem` |
| `BYRAG_MCP_RAG_URL` | `http://127.0.0.1:8000` | `byrag-rag-server` base URL |
| `BYRAG_MCP_RAG_JWT` | unset | Static Bearer JWT for `byrag-rag` (used when the caller does not supply per-request identity) |
| `BYRAG_MCP_RAG_PROJECTION_KEY` | unset | Shared tenant-projection key for `byrag-rag` (`X-Byrag-Tenant-Key`). When set (and the caller uses config/default scope), `context_pack` sends `X-Byrag-Tenant-Key`, `X-Tenant-Id`, `X-Workspace-Id` (and `X-Actor-User-Id` when known) to `byrag-rag` instead of `BYRAG_MCP_RAG_JWT`, so memory and documents are projected to the exact same `tenant_id`/`workspace_id` |
| `BYRAG_MCP_TENANT_SERVICE_KEYS` | unset | JSON map `{"tenant-a": "<key-a>"}` (or `tenant-a=key-a,...`) mapping external `tenant_id` to its per-tenant MCP HTTP key |
| `BYRAG_MCP_TENANT_ID` / `BYRAG_MCP_WORKSPACE_ID` | `tenant` / `workspace` | Default scope |
| `BYRAG_MCP_ACTOR_USER_ID` / `BYRAG_MCP_ACTOR_ROLE` | unset / `user` | Default memory actor and role (tool arguments **never** override `actor_role`) |
| `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` | `true` for stdio, `false` for HTTP | Whether unauthenticated/env-default callers may override `tenant_id`/`workspace_id`/`actor_user_id` via tool args on `memory_*` tools. Verified HTTP callers are **always** bound to their verified tenant regardless of this flag |
| `BYRAG_MCP_MEMORY_TIMEOUT_MS` | `45000` | Default deadline of non-`context_pack` memory calls (`context_pack` uses its own `timeout_ms` budget) |
| `BYRAG_MCP_RAG_TIMEOUT_MS` | `1200000` | Default deadline of RAG/graph calls (`context_pack` caps `/api/retrieve` at `timeout_ms`) |

**Per-request multi-tenant auth on the MCP HTTP transport (`POST /mcp`)**

One `byrag-mcp-http` server can serve many tenants safely:
1. **`X-Byrag-Tenant-Key` + `X-Tenant-Id`** (optionally `X-Workspace-Id`, `X-Actor-User-Id`):
   - Verified in constant time against the exact `tenant_id` entry in `BYRAG_MCP_TENANT_SERVICE_KEYS` or against master `BYRAG_MCP_RAG_PROJECTION_KEY`. Missing/unknown key → **HTTP 401**; another tenant's key → **HTTP 403** — rejected **before** any tool or upstream call runs.
   - All `context_pack` and `memory_*` calls use the **verified** `X-Tenant-Id` (tool-arg `tenant_id` is ignored) and `actor_role: "user"`.
   - `byrag-rag` calls receive `X-Byrag-Tenant-Key` (the caller's key when master key is unset, else `BYRAG_MCP_RAG_PROJECTION_KEY`), `X-Tenant-Id`, `X-Workspace-Id`, `X-Actor-User-Id` — **not** `BYRAG_MCP_RAG_JWT`.
2. **`Authorization: Bearer <byrag-rag JWT>`**:
   - Verified via `byrag-rag` `GET /api/me` (cached 20s per token SHA-256); `401` from `/api/me` → MCP HTTP `401` without touching `byrag-mem`.
   - Memory calls use `/api/me`'s `tenant_id` and `username` (`actor_user_id = username`, `actor_role = "user"`). `/api/retrieve` is called with the **caller's** `Authorization: Bearer` token (never mixed with projection headers), so both backends operate on the same DB-resolved tenant.
3. Header-free requests use `Config` defaults (`allow_actor_override=false` by default on HTTP, `true` on local stdio). Bind non-loopback only behind your own gate.

Full reference: [`rust/byrag-mcp/README.md`](rust/byrag-mcp/README.md).

### Full-stack Compose: enterprise projection, AMF docs fanout & `context_pack` MCP

> **Upgrading an existing deployment from PR #14 (pre-PR#16)?** Rebuild/pull the updated `byrag-api` and `byrag-worker` images from this hotfix: PR #16 had a startup migration bug (`CREATE INDEX` on `binding_kind` before `ALTER TABLE` added the column) that crashed pre-PR#16 `auth.db` files with `no such column: binding_kind`. Existing data and projection rows are preserved in place.

`Dockerfile.rust` ships `byrag-mcp` and `byrag-mcp-http` alongside `byrag-rag-server`, `byrag-worker`, and `byrag-mem`. In `docker-compose.full-stack.yml` all projection/fanout variables are off or non-breaking by default, and `byrag-mcp` sits under its **own opt-in profile `mcp` only** (default `infra`/`byrag`/`amf` startup never starts it).

1. **Tenant projection key (`BYRAG_TENANT_PROJECTION_KEY`)**
   - Fresh setups: `./scripts/init-full-stack-env.sh` generates a random `BYRAG_TENANT_PROJECTION_KEY` in `.env.full-stack`. It is passed to `byrag-api`, reused by `byrag-mcp` (`BYRAG_MCP_RAG_PROJECTION_KEY` defaults to it), and reused by `amf-gateway` docs fanout (`AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` defaults to it).
   - Existing `.env.full-stack` files are never overwritten by `init-full-stack-env.sh` — add `BYRAG_TENANT_PROJECTION_KEY=$(openssl rand -hex 32)` to them manually (use the **same** value on every node in split deployments). Optional per-tenant keys: `BYRAG_TENANT_SERVICE_KEYS='{"acme-corp":"key-acme"}'`. External OIDC pass-throughs (`BYRAG_OIDC_PROVIDERS`, `BYRAG_OIDC_ISSUER`, `BYRAG_OIDC_AUDIENCE`, `BYRAG_OIDC_JWKS_URL`, `BYRAG_OIDC_TENANT_CLAIM`) are also wired (empty = disabled; tenant claim defaults to `tenant_id` when unset/empty).

2. **`BYRAG_TENANT_WORKSPACE_ISOLATION`: `separate` (default) vs `shared`**
   - **`separate`** (server & compose default, pass-through `${BYRAG_TENANT_WORKSPACE_ISOLATION:-separate}`): each `(X-Tenant-Id, X-Workspace-Id)` pair maps to its own isolated `internal_tenant_id` document corpus and graph. Workspaces never read each other's documents.
   - **`shared`**: `X-Tenant-Id` maps to the tenant's document corpus **regardless of workspace** (`external_workspace_id = ''`; every workspace of that external tenant shares one corpus). A clean `X-Tenant-Id` (`1..=40` chars of `[A-Za-z0-9_-]`, not reserved `anonymous`) maps **1:1** to `internal_tenant_id = X-Tenant-Id` verbatim (`derive_internal_tenant_id`), so an AMF `tenant_id` equal to a clean BY_RAG tenant id (`[A-Za-z0-9_-]` only, no dots/colons, and not already registered as a separate non-projected native account — see collision guard below) projects to the **same** `internal_tenant_id` and reads that **BY_RAG document corpus without re-ingesting** across all workspaces.
     - *Collision guard (important)*: auto-allocation never silently claims an internal id that is **already registered in `tenants` as a separate native (non-projected) BY_RAG account tenant** or bound to another projection — in that specific case it falls back to `<clean_prefix>_<hash8>` (`tenant_projection/store.rs::internal_id_taken`). Setting `BYRAG_TENANT_WORKSPACE_ISOLATION=shared` gives `internal_tenant_id = tenant_id` for clean `tenant_id`s that are not already occupied by a non-projected native tenant row; a tenant id containing dots/other symbols also hashes to `<clean_prefix>_<hash8>` (use `POST /api/tenant/sync/tenants` / `GET /api/tenant/sync/tenants` to inspect the resolved `internal_tenant_id`). See [Tenant Projection guide](docs/TENANT_PROJECTION_AND_SYNC.md) §4.1.

3. **Enable AMF docs fanout (`AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED`)**
   - Default is `0` (OFF — 100% backward compatible: AMF only queries `byrag-mem`). Set `AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1` in `.env.full-stack` so AMF also fans out to BY_RAG `POST /api/retrieve` (retrieval only — never `/api/query`/LLM) using the caller's tenant/workspace identity.
   - Defaults work out of the box in compose: `AGENT_MEMORY_BYRAG_DOCS_URL` defaults to `http://byrag-api:8000` (internal container port `8000`) and `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` defaults to `BYRAG_TENANT_PROJECTION_KEY`. Also tunable: `AGENT_MEMORY_BYRAG_DOCS_TIMEOUT_MS` (default `2000`) and `AGENT_MEMORY_BYRAG_DOCS_TOP_K` (default `5`).

3b. **AMF → BY_RAG user-sync bridge (`AGENT_MEMORY_BYRAG_USER_SYNC_ENABLED`)**
   - Default is `0` (OFF — 100% backward compatible with older AMF gateway images). Set `AGENT_MEMORY_BYRAG_USER_SYNC_ENABLED=1` in `.env.full-stack` to enable AMF `POST /portal/v1/admin/users/disable` → BY_RAG user deactivation sync and AMF `POST /portal/v1/admin/byrag/sync-users` bulk sync.
   - Requires an **AMF gateway image that includes AMF PR #8** (the user-sync bridge); older AMF images simply ignore these variables. Compose passes through `AGENT_MEMORY_BYRAG_USER_SYNC_ENABLED`, `AGENT_MEMORY_BYRAG_RAG_URL` (leave empty/unset to fall back to `AGENT_MEMORY_BYRAG_DOCS_URL`, `http://byrag-api:8000`), `AGENT_MEMORY_BYRAG_USER_SYNC_TIMEOUT_MS` (default `2000`), and reuses `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` (defaults to `BYRAG_TENANT_PROJECTION_KEY`).

4. **Start `byrag-mcp` over HTTP and call `context_pack` (`--profile mcp`)**
   - `byrag-mcp` listens on container port `8099` and publishes `${BIND_ADDR:-127.0.0.1}:${BYRAG_MCP_HOST_PORT:-18090}` → `http://127.0.0.1:18090/mcp` (`GET /mcp/health` for liveness). `deploy-full-stack.sh` manages roles `infra,byrag,amf`; start the MCP profile explicitly with Compose:
     ```bash
     # Includes default infra/byrag/amf plus opt-in mcp (omit profiles you do not want):
     docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml \
       --profile infra --profile byrag --profile amf --profile mcp up -d --build
     ```
   - Call `context_pack` with per-request tenant auth (`X-Byrag-Tenant-Key` = `BYRAG_TENANT_PROJECTION_KEY` or a key from `BYRAG_MCP_TENANT_SERVICE_KEYS`, plus `X-Tenant-Id`):
     ```bash
     KEY="$(grep '^BYRAG_TENANT_PROJECTION_KEY=' .env.full-stack | cut -d= -f2-)"
     curl -fsS -X POST http://127.0.0.1:18090/mcp \
       -H 'Content-Type: application/json' \
       -H "X-Byrag-Tenant-Key: ${KEY}" \
       -H 'X-Tenant-Id: acme-corp' \
       -H 'X-Workspace-Id: default' \
       -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"context_pack","arguments":{"query":"What is the gRPC client timeout?","top_k":5,"doc_top_k":5,"timeout_ms":2000}}}'
     ```
   - **Security warning — header-free default scope**: requests **without** identity headers are accepted and run under the env default scope (`BYRAG_MCP_TENANT_ID`=`tenant`, `BYRAG_MCP_WORKSPACE_ID`=`workspace`), using `BYRAG_MCP_RAG_PROJECTION_KEY` for documents and `BYRAG_MCP_MEMORY_KEY` for memory. `byrag-mcp-http` has **no built-in auth for header-free requests** — always keep `BIND_ADDR=127.0.0.1` (loopback only) when default scope is configured, and never expose it on a LAN/public interface except behind your own authenticating gateway. Compose never maps MCP to host port `8000`.

---

### Enterprise Account Integration

Integrating an existing identity system (AMF, Entra ID, Okta, Keycloak, custom IAM) or sharing an **existing BY_RAG document corpus** with an external tenant? Read the bilingual guides:

- **[Enterprise Account Integration Guide](docs/ENTERPRISE_ACCOUNT_INTEGRATION.md)** ([简体中文](docs/ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)) — architecture & identity mapping, 3 integration patterns compared (native accounts, tenant projection, binding external tenants to an existing corpus), account lifecycle/deactivation SOPs, AMF docs fanout, `context_pack`, security best practices, parameter tables and troubleshooting.
- **[Tenant Projection, Sync & Explicit Binding](docs/TENANT_PROJECTION_AND_SYNC.md)** ([简体中文](docs/TENANT_PROJECTION_AND_SYNC.zh-CN.md)) — service-key and OIDC projection details plus **explicit corpus binding** (`POST/GET /api/tenant/bindings` master-key bind & unbind, and native one-time invite codes via `POST /api/tenant/bindings/invites` → `POST /api/tenant/bindings/redeem`). Auto-projection never auto-claims native `tenants` IDs; only an explicit master-key binding or redeemed invite can attach an external tenant to an existing native corpus, and unbinding never deletes data.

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
  byrag-mcp/      # MCP adapter (stdio / HTTP, 14 tools)
  byrag-vector/   # Vector index, embedding batching & coalescing, reranking
  byrag-types/    # Shared contract types
static/           # 60fps Canvas Graph Studio & Portal (no build step required)
scripts/          # One-command full-stack deploy / smoke / parity scripts
docs/             # Parity reference and full-stack deployment guides
```

## Scaling model and worker capacity

Scale Redis workers for independent ingestion jobs. Route generation, embeddings, reranking, Decision and optional AMF distillation to separate replica pools. The optional [deployment overlay](deploy/model-pool/README.md) adds round robin, per-replica overload thresholds and temporary removal of failing endpoints. Keep one writer per local state partition.
