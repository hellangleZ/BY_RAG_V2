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
  - BY_RAG builds `Dockerfile.rust` in this repo (contains `byrag-rag-server`, `byrag-worker`, and **`byrag-mem`**).
  - AMF builds `Dockerfile.rust` in the AMF repository (`amf` and `amf-distill-worker`).
  - The deploy script explicitly enables `profile=byrag` and uses `/health` for liveness checks (`/readyz` probes external dependencies and is intentionally not used for container liveness).

## Troubleshooting

| Symptom | Cause & Fix |
|---|---|
| `docker compose config` fails with `Set REDIS_PASSWORD` / `AUTH_SECRET_KEY` missing | Run `./scripts/init-full-stack-env.sh` first, or pass `--env-file .env.full-stack` via `deploy-full-stack.sh`. |
| `byrag-mem` write returns `403` | `BYRAG_MEMORY_ALLOWED_TENANTS` defaults to `*` (allow all); if you set a comma-separated allowlist, make sure the request `tenant_id` is included. |
| `byrag-mem` vector recall is off (FTS only) | Both `QDRANT_URL` and `EMBEDDING_BASE_URL` must be non-empty to enable vector recall. Check `.env.full-stack`. |
| Cross-machine AMF starts but times out reading/writing memories | Check Machine A's `BIND_ADDR` and firewall to ensure ports `8010` (`byrag-mem`) and `6379` (Redis, used for distill queue) are reachable from Machine B's internal IP. |
| Browser link to `http://localhost:8000` fails right after `deploy-full-stack.sh up` with custom port | Use the port set in `BYRAG_API_HOST_PORT` (e.g. `http://127.0.0.1:18000`). |
