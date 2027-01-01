# BY_RAG + AMF Full-Stack Deployment Guide (Rust)

**English** | [简体中文](FULL_STACK_DEPLOYMENT.md)

This guide covers `docker-compose.full-stack.yml`, which runs **BY_RAG (document/graph RAG + worker + `byrag-mem` memory service) + AMF (gateway + async distill worker) + Redis + Qdrant + Neo4j** as one Compose stack.

## What customers need to prepare (3 steps)

1. **Clone both repositories into the same parent directory** (Docker 24+, Docker Compose v2, `openssl`, and `bash` required):
   ```bash
   git clone https://github.com/hellangleZ/BY_RAG_V2.git
   git clone https://github.com/hellangleZ/Agent-MemoryForge.git
   cd BY_RAG_V2
   ```
   If the two repositories live in different directories, set `BYRAG_BUILD_DIR` and `AMF_BUILD_DIR` to their absolute paths in `.env.full-stack`.

2. **Generate configuration (all secrets auto-generated — no manual password editing)**:
   ```bash
   ./scripts/init-full-stack-env.sh
   ```
   This creates `.env.full-stack` (permissions `600`) with an independent random value for every secret key.
   Open `.env.full-stack` and **only edit the model settings**:
   - `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (e.g. an `openai_responses`-compatible model gateway)
   - `EMBEDDING_BASE_URL`, `EMBEDDING_API_KEY`, `EMBEDDING_MODEL` (and `QDRANT_VECTOR_SIZE`, default `1024`)
   - Optional: `RERANK_BASE_URL`, `RERANK_API_KEY`, `RERANK_MODEL`, `DECISION_API_URL`, `DECISION_API_KEY`
   - Optional: `LLM_REASONING_EFFORT` (`minimal` / `low` / `medium` / `high` for thinking models; default `low` in full-stack compose for fast RAG answers)

3. **Start with one command**:
   ```bash
   ./scripts/deploy-full-stack.sh up
   ```
   The script automatically validates the Compose config → builds images → starts services in the background → waits for health checks → **runs real cross-service smoke checks** (`byrag-api` health, `byrag-mem` auth enforcement, and the `AMF -> byrag-mem` write + recall roundtrip). It prints `Smoke checks PASSED.` only when everything succeeds.

Common maintenance commands:
```bash
./scripts/deploy-full-stack.sh status   # Show container status
./scripts/deploy-full-stack.sh smoke    # Re-run cross-service smoke checks
./scripts/deploy-full-stack.sh logs     # View logs
./scripts/deploy-full-stack.sh down     # Stop and remove containers (data volumes are preserved)
```

### Default host ports (changeable in `.env.full-stack`)

- BY_RAG Web Console / API: `http://127.0.0.1:8000` (`BYRAG_API_HOST_PORT`)
- `byrag-mem`: `http://127.0.0.1:8010` (`BYRAG_MEM_HOST_PORT`)
- `byrag-mcp` (HTTP, opt-in `--profile mcp` only): `http://127.0.0.1:18090` (`BYRAG_MCP_HOST_PORT`, never port `8000`)
- AMF Gateway: `http://127.0.0.1:8080` (`AMF_GATEWAY_HOST_PORT`)
- Redis / Qdrant / Neo4j host bindings: `6379` / `6333` / `7474` + `7687` (bound to `127.0.0.1` by default).

If port `8000` is already used by another process on your machine, set `BYRAG_API_HOST_PORT=18000` (and similarly for other host ports) in `.env.full-stack`, then run `./scripts/deploy-full-stack.sh up` again.

---

## Deploying across two machines (AMF and BY_RAG on separate hosts)

**Recommended split** (minimal cross-machine surface — only one memory link):
- **Machine A (BY_RAG host)**: runs `infra` (Redis / Qdrant / Neo4j) + `byrag` (`byrag-api`, `byrag-worker`, `byrag-mem`).
- **Machine B (AMF host)**: runs only `amf` (`amf-gateway`, `amf-distill-worker`).

**On Machine A**:
```bash
./scripts/init-full-stack-env.sh
# Edit .env.full-stack: set model config, and change BIND_ADDR and INFRA_BIND_ADDR to Machine A's internal IP
# (e.g. 192.168.1.20). Restrict the firewall to Machine B's internal IP ONLY
# (never expose Redis / Qdrant / Neo4j ports to the public internet!).
./scripts/deploy-full-stack.sh up --roles infra,byrag
```

**On Machine B**:
```bash
# Copy Machine A's .env.full-stack verbatim to Machine B (so all secrets match), then change only:
#   BYRAG_MEM_URL=http://<Machine-A-internal-IP>:8010
#   REDIS_HOST=<Machine-A-internal-IP>
#   REDIS_PORT=6379
# If BYRAG_REDIS_URL references container hostname `redis`, replace it with Machine A's internal IP too.
./scripts/deploy-full-stack.sh up --roles amf
```

> **Timeouts are pre-sized for cross-machine deployments**: `LLM_TIMEOUT` defaults to `1200s` (20 minutes), and non-LLM network/retrieval timeouts are scaled 3x (AMF context budget `2700ms` with `3000ms` cap, AMF-to-`byrag-mem` HTTP timeout `7500ms`, `byrag-mem` batch retrieve default budget `4500ms` with `15000ms` cap). Normal internal-LAN latencies work reliably out of the box.

---

## Architecture & Storage Boundaries (Important)

- **Strictly separated data volumes**:
  - `byrag_shared_data` (`/shared`): `corpus.sqlite` (WAL) and `auth.db` for `byrag-rag`. `byrag-api` and `byrag-worker` **must share this same local volume** (if you split `byrag-api` and `byrag-worker` onto different hosts, set `JOB_BACKEND=redis` and provide shared storage for SQLite staging on a single filesystem — otherwise keep BY_RAG API + worker on the same host).
  - `byrag_mem_data` (`/data/mem_workspaces`): `byrag-mem` Markdown files + SQLite FTS index. Completely separate from document corpora: `DELETE /api/corpus` never deletes agent memories.
  - `amf_gateway_runtime`: AMF Portal's `portal_auth.db`, `portal_config.json`, and `usage.db` (users / tenant config / quotas only; memories live in `byrag-mem`).
- **Never put SQLite WAL on NFS / EFS / SMB network shares**: WAL shared memory and file locking are unreliable on network filesystems and will corrupt databases. Share data across hosts via HTTP APIs or Redis, not by sharing WAL files.
- **Ports bind to `127.0.0.1` by default**: single-machine deployments are private to the host by default. Change `BIND_ADDR` explicitly only when remote machines need access.
- **Images & build entrypoints**:
  - BY_RAG builds `Dockerfile.rust` in this repo (contains `byrag-rag-server`, `byrag-worker`, `byrag-mem`, plus **`byrag-mcp` and `byrag-mcp-http`** — five Rust binaries in total; the `byrag-mcp` service only starts with `--profile mcp`).
  - AMF builds `Dockerfile.rust` in the AMF repository (`amf` and `amf-distill-worker`).
  - The deploy script explicitly enables `profile=byrag` and uses `/health` for liveness checks (`/readyz` probes external dependencies and is intentionally not used for container liveness).

## Enterprise Tenant Projection and `context_pack` MCP

In `docker-compose.full-stack.yml`, tenant projection (`/api/tenant/sync/*`, `X-Byrag-Tenant-Key` service keys, OIDC), AMF docs fanout, and the MCP HTTP adapter are **off / backward-compatible by default** and enabled on demand. Full protocol details: [Tenant Projection & Sync Guide](TENANT_PROJECTION_AND_SYNC.md).

### 1. Shared projection key `BYRAG_TENANT_PROJECTION_KEY`

- **Fresh setups**: `./scripts/init-full-stack-env.sh` writes a random `BYRAG_TENANT_PROJECTION_KEY` into `.env.full-stack` (`chmod 600`).
- **Existing `.env.full-stack` (upgrading an older deployment)**: `init-full-stack-env.sh` never overwrites an existing file. Add this line manually:
  ```bash
  BYRAG_TENANT_PROJECTION_KEY=<random value from: openssl rand -hex 32>
  ```
  This single key is shared in three places by default (override each independently if needed):
  - `byrag-api`: receives `BYRAG_TENANT_PROJECTION_KEY` (compose also passes `BYRAG_TENANT_SERVICE_KEYS`, `BYRAG_TENANT_WORKSPACE_ISOLATION`, and `BYRAG_OIDC_PROVIDERS` / `BYRAG_OIDC_ISSUER` / `BYRAG_OIDC_AUDIENCE` / `BYRAG_OIDC_JWKS_URL` / `BYRAG_OIDC_TENANT_CLAIM`; empty = disabled, and empty/unset `BYRAG_OIDC_TENANT_CLAIM` falls back to the server default `tenant_id` because `Env::text` filters blank strings).
  - `amf-gateway` docs fanout: `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` defaults to `${BYRAG_TENANT_PROJECTION_KEY}`.
  - `byrag-mcp`: `BYRAG_MCP_RAG_PROJECTION_KEY` defaults to `${BYRAG_TENANT_PROJECTION_KEY}`.
  - For split multi-machine deployments, put the **same** `BYRAG_TENANT_PROJECTION_KEY` in `.env.full-stack` on every node.

### 2. `BYRAG_TENANT_WORKSPACE_ISOLATION`: `separate` (default) vs `shared`

Compose default `${BYRAG_TENANT_WORKSPACE_ISOLATION:-separate}` matches the server default (`WorkspaceIsolation::parse_or_default`):

| Mode | Mapping behavior | Use case |
|---|---|---|
| `separate` (**default**) | Each `(X-Tenant-Id, X-Workspace-Id)` pair resolves to its own isolated `internal_tenant_id` document corpus and graph (omitting `X-Workspace-Id` uses the tenant-level key `""`). Workspaces never read each other's documents. | Multiple teams/workspaces inside one enterprise that need isolated knowledge bases. |
| `shared` | `X-Tenant-Id` maps directly to the tenant's **shared document corpus regardless of workspace** (`external_workspace_id = ''`; all workspaces of that external tenant share one `internal_tenant_id`). For a clean `X-Tenant-Id` (`1..=40` chars `[A-Za-z0-9_-]`, not `anonymous`), `derive_internal_tenant_id` derives **`internal_tenant_id = X-Tenant-Id` verbatim (1:1)**. | One company-wide document corpus shared across all workspaces; clean external `tenant_id` mapped 1:1 to the same internal tenant id. |

> **Exact nuance on `shared` and reusing an existing BY_RAG corpus when `AMF tenant_id` == `BY_RAG tenant_id`** (verified in `rust/byrag-rag/src/tenant_projection/mod.rs` and `store.rs`):
> - **1:1 candidate derivation**: under `BYRAG_TENANT_WORKSPACE_ISOLATION=shared` (or when no workspace is sent) with a clean `tenant_id` matching `^[A-Za-z0-9_-]{1,40}$` (not `anonymous`), `derive_internal_tenant_id` returns `tenant_id` **verbatim** as the candidate `internal_tenant_id`. Every workspace of that `X-Tenant-Id` maps to the same `internal_tenant_id`, so retrieval (`POST /api/retrieve`, `context_pack`, AMF docs fanout) reads the document corpus stored under that `internal_tenant_id` **without re-ingesting**.
> - **Native (non-projected) tenant collision guard**: to prevent an external system from silently hijacking a pre-existing local BY_RAG account's tenant, `allocate_internal_tenant_id` → `internal_id_taken` (`store.rs`) **never auto-claims** an `internal_tenant_id` that already exists in `tenants` as a **native (non-projected)** tenant row (nor one already bound to another projection, nor `anonymous`). On collision it falls back to `<clean_prefix>_<hash8>`. Explicit `internal_tenant_id` overrides via `POST /api/tenant/sync/tenants` likewise reject ids belonging to non-projected native tenants.
> - **Practical takeaway**:
>   1. When the clean `tenant_id` is not already registered in `tenants` as a separate non-projected native row (i.e. the corpus was ingested under that projected tenant id), `shared` gives exact `internal_tenant_id = tenant_id` and an AMF `tenant_id` equal to that BY_RAG tenant id reads the same corpus 1:1 with **no re-ingestion**.
>   2. If `tenant_id` is *already* a native non-projected BY_RAG account tenant in `tenants`, projection deliberately does **not** alias onto its corpus automatically and maps to `<clean_prefix>_<hash8>` instead. Use native BY_RAG login/JWT (`Authorization: Bearer`) to read that native corpus directly, inspect actual mappings via `GET /api/tenant/sync/tenants`, or explicitly migrate/copy the corpus to the mapped `internal_tenant_id` under a controlled migration.
>   3. Tenant ids containing dots/symbols or longer than 40 chars also derive `<clean_prefix>_<hash8>` (UUID strings only contain hex digits and hyphens, so clean UUIDs are verbatim). See [Tenant Projection Guide](TENANT_PROJECTION_AND_SYNC.md) §4.1.

### 3. Enable AMF docs fanout (AMF memory retrieval + BY_RAG document retrieval)

`AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED` defaults to `0` (OFF — 100% backward compatible). Edit `.env.full-stack` and recreate `amf-gateway`:

```dotenv
BYRAG_TENANT_PROJECTION_KEY=<same key as byrag-api>   # already generated on fresh setups
AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1
# Defaults below are already set in Compose — single-machine deployments do not need to touch them:
AGENT_MEMORY_BYRAG_DOCS_URL=http://byrag-api:8000
# AGENT_MEMORY_BYRAG_DOCS_TIMEOUT_MS=2000
# AGENT_MEMORY_BYRAG_DOCS_TOP_K=5
```

- When enabled, AMF additionally calls BY_RAG `POST /api/retrieve` (**pure retrieval — never `/api/query` or LLM**) with `X-Byrag-Tenant-Key`, `X-Tenant-Id`, `X-Workspace-Id` (and `X-Actor-User-Id` when known) for the caller's identity.
- `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` falls back to `BYRAG_TENANT_PROJECTION_KEY` when unset, and `AGENT_MEMORY_BYRAG_DOCS_URL` defaults to `http://byrag-api:8000` (`byrag-api` listens on internal container port `8000` via `BYRAG_BIND: 0.0.0.0:8000`). So setting `AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1` alone works out of the box on one machine. For cross-machine splits where `byrag-api` is on another host, set `AGENT_MEMORY_BYRAG_DOCS_URL=http://<BY_RAG-host-private-IP>:<BYRAG_API_HOST_PORT>` (and adjust `BIND_ADDR` + firewall on that host).

### 4. Start `byrag-mcp` HTTP and call `context_pack` (`--profile mcp`)

The `byrag-mcp` service is under profile **`["mcp"]` only** — it is **not** started by default startup, `byrag`/`amf`/`infra` profiles, or `deploy-full-stack.sh`, so existing deployments' port surface never changes.

- **Start** (`deploy-full-stack.sh` manages roles `infra,byrag,amf` only; run Compose directly with `--profile mcp` to include MCP):
  ```bash
  docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml \
    --profile infra --profile byrag --profile amf --profile mcp up -d --build
  ```
  (To start **only** `byrag-mcp` alongside already-running dependencies from another orchestrator, `docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml --profile mcp up -d byrag-mcp` also works because `depends_on` entries use `required: false`.)
- **Ports & health**: container `BYRAG_MCP_BIND=0.0.0.0:8099`, published as `${BIND_ADDR:-127.0.0.1}:${BYRAG_MCP_HOST_PORT:-18090}:8099` → `http://127.0.0.1:18090`. Healthcheck probes `GET /mcp/health` (`curl -fsS http://127.0.0.1:18090/mcp/health`); JSON-RPC endpoint is `POST http://127.0.0.1:18090/mcp`. Host port `8000` is never used.
- **Call `context_pack`** — per-request auth with `X-Byrag-Tenant-Key` + `X-Tenant-Id` (or `Authorization: Bearer <BY_RAG JWT>`):
  - `X-Byrag-Tenant-Key` is verified against `BYRAG_MCP_RAG_PROJECTION_KEY` (defaults to `BYRAG_TENANT_PROJECTION_KEY`) or the per-tenant map `BYRAG_MCP_TENANT_SERVICE_KEYS` (JSON `{"tenant":"key"}` or `tenant=key`). Missing/unknown keys → **401**; a key for another tenant → **403**; verified `X-Tenant-Id` overrides any tool arguments.
  - Optional `X-Workspace-Id` and `X-Actor-User-Id` scope memory and projected documents to that workspace/actor. Note `context_pack` budgets each backend with `timeout_ms` (default `2000`, max `10000` ms) and never calls an LLM.

  ```bash
  KEY="$(grep '^BYRAG_TENANT_PROJECTION_KEY=' .env.full-stack | cut -d= -f2-)"
  curl -fsS -X POST http://127.0.0.1:18090/mcp \
    -H 'Content-Type: application/json' \
    -H "X-Byrag-Tenant-Key: ${KEY}" \
    -H 'X-Tenant-Id: acme-corp' \
    -H 'X-Workspace-Id: default' \
    -d '{
      "jsonrpc": "2.0",
      "id": 1,
      "method": "tools/call",
      "params": {
        "name": "context_pack",
        "arguments": {
          "query": "What is the gRPC client timeout?",
          "top_k": 5,
          "doc_top_k": 5,
          "timeout_ms": 2000
        }
      }
    }'
  ```

- **Security warning — header-free calls use the env default scope**:
  - Clients that send **no** identity headers are **accepted** by `byrag-mcp-http` and run under the configured env defaults: `BYRAG_MCP_TENANT_ID` (default `tenant`), `BYRAG_MCP_WORKSPACE_ID` (default `workspace`), `BYRAG_MCP_ACTOR_USER_ID` (default empty/unset) — authenticating to `byrag-api` with `BYRAG_MCP_RAG_PROJECTION_KEY` (the master projection key by default) and to `byrag-mem` with `MEMORY_SERVICE_API_KEY`. Header-free requests have **no password check on the MCP HTTP port** (`BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` defaults to `false` over HTTP, which only prevents tool-argument overrides — it does not block reading the default scope).
  - Therefore: **whenever default scope / projection keys are configured (the default), keep `BIND_ADDR=127.0.0.1`** so the port is reachable only from localhost. Never set `BIND_ADDR=0.0.0.0` on an untrusted LAN or public interface with `BYRAG_MCP_RAG_PROJECTION_KEY` configured. For remote clients, place `byrag-mcp` behind your own authenticating TLS reverse proxy/gateway and require `X-Byrag-Tenant-Key` + `X-Tenant-Id` (or Bearer JWT) per request.

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `docker compose config` fails with `Set REDIS_PASSWORD` / `AUTH_SECRET_KEY` missing | Run `./scripts/init-full-stack-env.sh` first, or pass `--env-file .env.full-stack` via `deploy-full-stack.sh`. |
| `byrag-mem` write returns `403` | `BYRAG_MEMORY_ALLOWED_TENANTS` defaults to `*` (allow all); if you set a comma-separated allowlist, make sure the request `tenant_id` is included. |
| `byrag-mem` vector recall is off (FTS only) | Both `QDRANT_URL` and `EMBEDDING_BASE_URL` must be non-empty to enable vector recall. Check `.env.full-stack`. |
| Cross-machine AMF starts but times out reading/writing memories | Check Machine A's `BIND_ADDR` and firewall to ensure ports `8010` (`byrag-mem`) and `6379` (Redis, used for distill queue) are reachable from Machine B's internal IP. |
| Browser link to `http://localhost:8000` fails right after `deploy-full-stack.sh up` with custom port | Use the port set in `BYRAG_API_HOST_PORT` (e.g. `http://127.0.0.1:18000`). |
