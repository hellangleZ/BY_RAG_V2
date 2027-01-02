# byrag-mcp

MCP (Model Context Protocol) adapter for the BY_RAG Rust services. One tool
table and one request handler behind two transports:

| Transport | Binary | How it speaks |
|---|---|---|
| stdio (default) | `byrag-mcp` | newline-delimited JSON-RPC 2.0 on stdin/stdout |
| streamable HTTP | `byrag-mcp-http` (or `byrag-mcp --http`) | `POST /mcp`, one JSON response |

The memory tools speak the AMF-compatible `/v1/memory/*` contract of
`byrag-mem`. **The memory path never calls an LLM** (with a vector backend it
may call the embedding service and the reranker). `context_pack` combines
`byrag-mem` `/v1/memory/retrieve` and `byrag-rag-server` `/api/retrieve`
concurrently — **also never calling `/api/query` or an LLM**. `rag_query` is
the only tool whose final answer is written by an LLM (on `byrag-rag-server`).

## Build

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo build -p byrag-mcp --bins
# rust/target/debug/byrag-mcp
# rust/target/debug/byrag-mcp-http
```

## Run

```sh
# stdio: reads requests from stdin, writes one JSON response per line
BYRAG_MCP_MEMORY_KEY=… BYRAG_MCP_RAG_JWT=… rust/target/debug/byrag-mcp

# HTTP: POST /mcp on BYRAG_MCP_BIND (default 127.0.0.1:8099)
BYRAG_MCP_MEMORY_KEY=… BYRAG_MCP_RAG_JWT=… rust/target/debug/byrag-mcp-http
```

Protocol: `initialize` (protocolVersion `2024-11-05`, `capabilities.tools`,
`serverInfo.name` `byrag-mcp`), `notifications/initialized` (no reply), `ping`,
`tools/list`, `tools/call`. A response is always one JSON line on stdio and one
`application/json` document over HTTP, whether or not the client also accepts
`text/event-stream`. A notification over HTTP is answered with `202` and no
body. `GET /mcp/health` reports liveness; `GET /mcp` is `405`.

## Environment

Configuration comes from the environment only. Secrets (memory service key, RAG JWT, projection key, and every tenant service key value) are masked in `Debug` output and redacted from every tool result (including `structuredContent`); they are never logged.

| Variable | Default | Meaning |
|---|---|---|
| `BYRAG_MCP_MEMORY_URL` | `http://127.0.0.1:8080` | Base URL of `byrag-mem` (or an AMF-compatible memory service) |
| `BYRAG_MCP_MEMORY_KEY` | unset | Service key, sent as `x-agent-memory-service-key` on memory calls |
| `BYRAG_MCP_RAG_URL` | `http://127.0.0.1:8000` | Base URL of `byrag-rag-server` |
| `BYRAG_MCP_RAG_JWT` | unset | Bearer JWT, sent as `Authorization: Bearer …` on RAG and graph calls when the caller has no per-request identity |
| `BYRAG_MCP_RAG_PROJECTION_KEY` | unset | Master tenant-projection key (`X-Byrag-Tenant-Key`) for `byrag-rag`. Also accepted as a master key on MCP HTTP alongside `X-Tenant-Id`. When set for config-default scope, `context_pack` uses projection headers with the **same** `tenant_id`/`workspace_id` sent to `byrag-mem` (instead of `BYRAG_MCP_RAG_JWT`) |
| `BYRAG_MCP_TENANT_SERVICE_KEYS` | unset | Per-tenant MCP HTTP keys: JSON map `{"acme-corp": "key-a", "beta-corp": "key-b"}` (or `tenant-a=key-a,tenant-b=key-b`) |
| `BYRAG_MCP_TENANT_ID` | `tenant` | Default tenant of memory calls and `context_pack` |
| `BYRAG_MCP_WORKSPACE_ID` | `workspace` | Default workspace of memory calls and `context_pack` |
| `BYRAG_MCP_ACTOR_USER_ID` | unset | Default `actor_user_id` of memory calls |
| `BYRAG_MCP_ACTOR_ROLE` | `user` | Default `actor_role` of env-configured memory calls. **Tool arguments never override `actor_role`** (prevents callers from passing `admin`/`owner`/`service` to read private memories of other users). Verified HTTP callers always send `actor_role: "user"` to `byrag-mem` |
| `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` | `true` on stdio, `false` on HTTP | Whether env-default callers may override `tenant_id` / `workspace_id` / `actor_user_id` via tool arguments on `memory_*` tools. Verified HTTP callers are always bound to their verified tenant regardless of this flag. `context_pack` **never** accepts a `tenant_id` argument in any mode |
| `BYRAG_MCP_CONTEXT_URL` | unset | When set, `memory_context` posts to this URL verbatim (an AMF gateway `POST /v1/memory/context`) instead of composing `POST /v1/memory/retrieve` |
| `BYRAG_MCP_BIND` | `127.0.0.1:8099` | Bind address of the HTTP transport |
| `BYRAG_MCP_MEMORY_TIMEOUT_MS` | `45000` | Default deadline of non-`context_pack` memory calls (`context_pack` uses its per-call `timeout_ms` budget) |
| `BYRAG_MCP_RAG_TIMEOUT_MS` | `1200000` | Default deadline of non-`context_pack` RAG/graph calls (`context_pack` caps `/api/retrieve` at `timeout_ms`) |

### Per-request authentication on HTTP (`POST /mcp`)

`POST /mcp` verifies per-request identity headers **before** executing any tool:

1. **`X-Byrag-Tenant-Key` + `X-Tenant-Id`** (optional `X-Workspace-Id`, `X-Actor-User-Id`):
   - The key is compared in constant time (SHA-256 digests) against `BYRAG_MCP_TENANT_SERVICE_KEYS["<X-Tenant-Id>"]` and/or `BYRAG_MCP_RAG_PROJECTION_KEY`.
   - Missing `X-Tenant-Id` or `X-Byrag-Tenant-Key` when only one is sent → **401**; unknown key → **401**; a *different* tenant's bound key → **403**. On any rejection, **0 upstream calls** are made to `byrag-mem` or `byrag-rag`.
   - Once verified: all `memory_*` and `context_pack` calls use the verified `X-Tenant-Id` (any tool-arg `tenant_id` is ignored), `X-Workspace-Id` (when present in headers), and `actor_role: "user"` toward `byrag-mem`.
   - RAG/graph calls (`context_pack` `/api/retrieve`, plus `rag_*`/`graph_*` tools for verified callers) use projection headers `X-Byrag-Tenant-Key`, `X-Tenant-Id` (+ `X-Workspace-Id`, `X-Actor-User-Id`) and **omit** `Authorization`. `X-Byrag-Tenant-Key` sent to `byrag-rag` is `BYRAG_MCP_RAG_PROJECTION_KEY` when configured, otherwise the caller's verified key.
2. **`Authorization: Bearer <byrag-rag JWT>`** (when `X-Byrag-Tenant-Key` is not sent):
   - Verified by calling `GET {BYRAG_MCP_RAG_URL}/api/me` with the token. Non-200 → MCP HTTP **401**, `byrag-mem` is never called. Results are cached for 20s per token SHA-256 (bounded cache).
   - Memory calls use `tenant_id` and `username` from `/api/me` (`actor_user_id = username`, `actor_role = "user"`).
   - `/api/retrieve` (and RAG/graph calls) forward the **caller's own** `Authorization: Bearer <token>` (and never projection headers), so `byrag-rag` resolves the exact same DB-backed `tenant_id`.
3. **No identity headers** → `Config` defaults (`BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` defaults to `false` on HTTP). Bind non-loopback interfaces only behind an authenticating gateway.

## Tools

The adapter exposes **14** tools. Unknown arguments are rejected (`-32602`); `null` on an optional argument
counts as "not given". The eight `memory_*` schemas match the strict union with
All 14 tools use a single `TOOLS` table for both `tools/list` schemas and
argument validation (`required` is always an array in `inputSchema`, and every
`memory_*` tool takes optional `tenant_id`, `workspace_id`, `actor_user_id`,
`actor_role`).

**Memory tiers are exactly three**: `preferences` (owner-private, upsert by
key), `semantic` (workspace-shared facts, append), `stm` (owner-private
conversation rolling summaries, append). The legacy `wm` and `graph` **memory**
tiers are removed: `byrag-mem` returns HTTP `422` for `tier`/`target`/`tiers`
containing `wm` or `graph`, and `context_pack` rejects `tiers` containing
`wm`/`graph` with a validation error before any upstream call. This is separate
from the Neo4j document graph (`graph_search` / `graph_neighbors` /
`graph_path`), which is **unchanged**. Full canonical schemas and rules:
[`../../docs/MEMORY_TIERS_AND_SCHEMAS.md`](../../docs/MEMORY_TIERS_AND_SCHEMAS.md).

| Tool | Required | Optional | Upstream |
|---|---|---|---|
| `context_pack` | `query` | `top_k` (int, clamped 1–50, default 8), `doc_top_k` (int, clamped 1–50, sent to `/api/retrieve` as 1–20, default 5), `tiers` (string[] subset of `preferences`, `semantic`, `stm` — `wm`/`graph` rejected with `-32602`), `include_memory` (bool, default `true`), `include_documents` (bool, default `true`), `timeout_ms` (int, clamped 50–10000, default 2000), `workspace_id`, `conversation_id`, `exclude_recent_turns` (int ≥ 0, STM read lane), `as_of` (ISO 8601 string, placed inside each `queries[]` item), `entity`, `relation` (relationship filters on search lanes), `max_chars` (int, default 12000), `use_bm25`, `use_graph`, `use_rerank`, `auto_route` (bool, default `false`) | `POST /v1/memory/retrieve` + `POST /api/retrieve` **concurrently** — **never calls `/api/query` or any LLM** |
| `memory_context` | `query` | `conversation_id`, `user_id`, `max_chars` (int ≥ 1, default 6000), `top_k` (int), `tiers` (`preferences`/`semantic`/`stm` — `wm`/`graph` rejected), `scopes`, `memory_kinds`, `path_prefixes` (string arrays), `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/retrieve`, or `BYRAG_MCP_CONTEXT_URL` |
| `memory_write` | `tier` (enum `preferences`\|`semantic`\|`stm`; `wm`/`graph` rejected with tool error) — plus cross-arg rule: `content` or `data` | `content` (string), `data` (canonical JSON object or string), `key`, `value` (native JSON), `conversation_id`, `scope`, `metadata` (object), `occurred_at`, `occurred_from`, `occurred_to`, `valid_from`, `valid_until`, `expires_at` (ISO 8601 strings), `ttl_s` (int > 0), `auto_supersede` (bool, default `false`), `supersedes` (string[] entry ids), `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/write` |
| `memory_search` | `query` (may be `""` when using `entity`/`relation`) | `top_k` (int), `tiers` (`preferences`/`semantic`/`stm`), `scopes`, `memory_kinds`, `path_prefixes` (string arrays), `entity` (matches `relationship.subject` or `relationship.object` case-insensitively), `relation` (canonical predicate filter), `as_of` (record-time filter `recorded_at <= as_of`), `valid_at` (event/valid-time filter), `include_superseded` (bool, default `false`), `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/search` |
| `memory_read` | `tier` (enum `preferences`\|`stm`; `semantic` uses `memory_search`) | `key`, `conversation_id`, `exclude_recent_turns` (int ≥ 0), `include_superseded` (bool), `as_of`, `valid_at`, `user_id`, `limit` (int), `top_k` (int), `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/read` |
| `memory_get` | `path` | `start_line` (int), `max_lines` (int), `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/get` |
| `memory_delete` | — (`[]`) | `path` (may be `""` or omitted when deleting by `entry_id`), `key`, `entry_id`, `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/delete` |
| `memory_stats` | — (`[]`) | `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/stats` |
| `memory_status` | — (`[]`) | `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `GET /v1/memory/status` |
| `rag_query` | `question` | `top_k` (int 1–20), `use_bm25`, `use_graph`, `use_rerank`, `auto_route`, `check_groundedness`, `tenant_id` | `POST /api/query` — **calls an LLM** |
| `rag_build` | `documents` (`[{name, text}]`) or `name` + `text` | `chunk_sizes` (`"500,1000"` or `[500, 1000]`), `generate_questions` | `POST /api/build` |
| `graph_search` | `query` or `name` | `tenant_id` | `GET /graph/search?q=…`, or `GET /graph/entity/{name}/relations` when `name` is given (Neo4j document graph) |
| `graph_neighbors` | `name` | `depth`, `tenant_id` | `GET /graph/entity/{name}/neighbors` (Neo4j document graph) |
| `graph_path` | `from`, `to` | `max_depth`, `tenant_id` | `GET /graph/path` (Neo4j document graph) |

### `context_pack` details

`context_pack` fuses long-term agent memory (`preferences`, `semantic`, `stm`) and document corpus evidence without running an LLM on the server:

* **Memory side** (`include_memory=true`): posts one batch `RetrieveRequest` to `{BYRAG_MCP_MEMORY_URL}/v1/memory/retrieve` with header `x-agent-memory-service-key: $BYRAG_MCP_MEMORY_KEY`, envelope `{tenant_id, workspace_id, actor_user_id, actor_role, timeout_ms, queries: [...]}` (`queries` are `preferences` read + `stm` read/search + `semantic` search filtered by `tiers` — at most 3 lanes; `as_of` is placed inside each query item, `exclude_recent_turns` inside the `stm` read item, and `entity`/`relation` inside search items). `byrag-mem` executes each lane via `/read` or `/search` (SQLite FTS5 + optional Qdrant vector recall and reranker) — **zero LLM or Decision calls**.
* **Document side** (`include_documents=true`): posts `RetrieveRequest` to `{BYRAG_MCP_RAG_URL}/api/retrieve` — exact fields `{"question": <query>, "top_k": min(doc_top_k, 20), "auto_route": <auto_route>}` plus `use_bm25` / `use_graph` / `use_rerank` only when explicitly provided (`/api/retrieve` uses `#[serde(deny_unknown_fields)]`, so `tenant_id` / `query` / `mode` are never sent). Authenticated per the resolved `RagAuth` (config JWT, per-caller Bearer JWT, or `X-Byrag-Tenant-Key` projection headers).
* **Concurrency**: both futures run inside `tokio::join!`, each wrapped in `tokio::time::timeout` with `timeout_ms`. Two 200ms upstream calls complete in ~200ms, not 400ms.
* **Non-LLM guarantee**: neither `/api/query` nor `/api/query/stream` is ever requested, and `byrag-mem` retrieval performs no LLM generation. By default `auto_route=false` so even BY_RAG's remote Decision channel router is not invoked.
* **Cross-source tenant consistency**:
  * `context_pack` never reads `tenant_id` from tool arguments.
  * With `BYRAG_MCP_RAG_PROJECTION_KEY` set (config-default mode) or a verified per-request caller (tenant key or Bearer JWT), memory and documents use the **same** tenant/workspace by construction.
* **Output**:
  * Text block: `<memory_context>` (grouped by tier with `[M#]` citations, score, path) and `<document_context>` (`[D#]` citations with `source`, chunk `id`, score, text), preceded by `DEGRADED` / `Warnings` notes when partial.
  * `structuredContent`: `{memories: [{lane, tier, text, score?, summary?, relationship?, source?, entry_id?, occurred_at?, recorded_at?}], documents: [{id?, source, text, score?}], timings_ms: {memory_ms, documents_ms, total_ms}, degraded: bool, warnings: [string], tenant_id, workspace_id}` (`text` uses canonical summary / text / `{key}: {value}`, never raw metadata dumps).
* **Degradation rules (non-auth outages only) vs. fail-closed auth**:
  * **Fail closed on `401`/`403`**: if either enabled backend (`byrag-mem` `/v1/memory/retrieve` or `byrag-rag` `/api/retrieve`) returns HTTP `401` or `403`, `context_pack` immediately returns `isError: true` with empty `memories: []` and `documents: []` in `structuredContent` and **no** memory/document items in the text block (`degraded: false`, `error_code` = the HTTP status). `401`/`403` indicates a rejected identity/authorization (deactivated user or tenant, invalid key), never a transient backend outage.
  * **`include_documents: false` authorization probe**: when `include_documents=false` under `RagAuth::Projection` (verified `X-Byrag-Tenant-Key` callers, or `BYRAG_MCP_RAG_PROJECTION_KEY` config mode), `context_pack` runs `GET {BYRAG_MCP_RAG_URL}/api/me` concurrently with memory retrieval using the same projection headers. `401`/`403` fails closed with zero memories; `200` returns memories without calling `/api/retrieve`. Non-auth `/api/me` errors/timeouts degrade gracefully (`degraded: true`, warning recorded, memory results still returned). Bearer JWT callers are already verified via `/api/me` on MCP HTTP entry, and `include_documents=true` needs no extra probe because `/api/retrieve` enforces `is_active` itself.
  * Memory non-auth failure/timeout (connection error, `5xx`, non-401/403 `4xx`), documents succeed → `isError: false`, documents returned, `degraded: true`, `warnings` lists the memory failure.
  * Documents non-auth fail/timeout (including `HTTP 400` for a tenant with no built corpus yet), memory succeeds → `isError: false`, memories returned, `degraded: true`, `warnings` lists the document error. Non-empty `channel_errors` on an HTTP `200` `/api/retrieve` also sets `degraded: true` and adds a `document retrieval channel degradation: …` warning while keeping any returned documents and all memories.
  * Memory `/v1/memory/retrieve` returns per-lane `ok: false` results (e.g. a timed-out lane) → items from successful lanes are still returned, `degraded: true`, lane failures recorded in `warnings`.
  * **Both** requested backends fail with non-auth errors → `isError: true` with an explicit `context_pack failed` message and `structuredContent.warnings`.

### Agent memory relationships vs. the document knowledge graph

* **Document knowledge graph = Neo4j, in `byrag-rag-server` only.** The
  `graph_search` / `graph_neighbors` / `graph_path` tools (via
  `BYRAG_MCP_RAG_URL`) and `rag_query`'s `use_graph` hit the BY_RAG document
  knowledge graph (`byrag-rag-server` `/graph/*`). That graph is scoped by
  tenant only (derived from the Bearer JWT), has no workspace or user fields,
  and is **not** touched by the 3-tier memory simplification.
* **Entity relationships in memory live in a field, not a memory tier.** The old
  text-triple `graph` memory tier is removed (`422`). To attach an entity
  relationship to a memory, pass `relationship: {"subject": "...", "relation":
  "...", "object": "..."}` (or `null`) inside `semantic`/`stm` `data`. `byrag-mem`
  canonicalizes the `relation` predicate (`"depends on"` → `"depends_on"`,
  `"托管于"` → `"hosted_in"`) and lets you query via `entity` and `relation` on
  `memory_search` and `context_pack`.
* The memory path may call the embedding service and the reranker when
  `byrag-mem` runs with a vector backend (`RERANK_BASE_URL`,
  `VECTOR_RERANK_POLICY`); it never calls an LLM.

`memory_context` in the default (non-`CONTEXT_URL`) mode posts the standard
lanes to `/v1/memory/retrieve`: `preferences` (read, limit 50, `user_id` from the
argument or actor), `stm` (read, limit 2 — only when `conversation_id` is given)
and `semantic` (search, top_k 5).
The envelope's `actor_role` is always `BYRAG_MCP_ACTOR_ROLE` for env-configured calls (`"user"` for verified HTTP callers) — **never** the `actor_role` tool argument; `actor_user_id` is the tool argument only when `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` allows it, otherwise `BYRAG_MCP_ACTOR_USER_ID`; the filter arguments (`top_k`, `tiers`, `scopes`,
`memory_kinds`, `path_prefixes`) are ignored in this mode. It renders the
per-lane results as one text block of at most `max_chars` characters.

With `BYRAG_MCP_CONTEXT_URL` set, `memory_context` posts every passed field
among `{query, conversation_id, user_id, max_chars, top_k, tiers, scopes,
memory_kinds, path_prefixes}` plus `{tenant_id, workspace_id, actor_user_id,
actor_role}` (with actor arguments overriding the configured defaults) to that
URL verbatim. The gateway's `data` payload is rendered by taking, in order:
`data.content` when it is a string, then `data.messages[0].content` when it is a
string (AMF's shape), then a legacy `data.context` string, and otherwise the
whole `data` as pretty JSON. The result is truncated to `max_chars` characters
(characters, not bytes) with a `\n…[truncated]` marker.

`memory_write` passes `metadata` through unchanged and sends `key` / `value` /
`conversation_id` both at the top level and inside `metadata` (explicit
`metadata` keys win), plus `data`, canonical bitemporal fields, `supersedes`,
`auto_supersede`, `user_id`, the resolved `actor_user_id` and `actor_role`.
`memory_write`, `memory_search` and `memory_read` reject `wm`/`graph` tiers with
an `isError: true` tool result (`Unsupported memory tier ...`); `byrag-mem` also
enforces HTTP `422` for direct calls. Read/search parameter docs (including
canonical JSON `data` shapes on `/search` hits and `stm` `/read` items, and
`exclude_recent_turns` zero-overlap semantics) are in
[`../../docs/MEMORY_TIERS_AND_SCHEMAS.md`](../../docs/MEMORY_TIERS_AND_SCHEMAS.md).

`memory_delete` always includes `"path"` in the body: a passed `path` (even
`""`) is sent as is, and an omitted `path` is sent as `""` so `entry_id` or
`key` deletes follow AMF's convention.

`memory_status` is a `GET /v1/memory/status` with the memory service key header
and no body; resolved `tenant_id`, `workspace_id`, `actor_user_id` (when set)
and `actor_role` are sent as query parameters, which both `byrag-mem` and AMF
ignore on `/status`.

## Errors

* A tool that fails is a **tool result** with `isError: true` and one text
  block (`context_pack` also includes `structuredContent` with `warnings`; partial items appear there only for non-auth partial degradation — on `401`/`403` or the projection `/api/me` auth probe returning `401`/`403`, `context_pack` fails closed with `memories: []` and `documents: []`). When only one `context_pack` backend fails with a non-auth error, `context_pack` returns `isError: false` with `degraded: true`: `upstream error <status>: <server message>`, `upstream JSON-RPC error
  <code>: <message>`, `timeout: …`, `upstream request failed: …`, or
  `Unknown tool: <name>`.
* A protocol problem is a **JSON-RPC error**: `-32700` parse, `-32600` invalid
  request, `-32601` unknown method, `-32602` bad params (missing required
  argument, wrong type, out-of-range integer, unknown argument).

## Client configuration

Claude Code — `.mcp.json` in the project (or `claude mcp add`):

```json
{
  "mcpServers": {
    "byrag": {
      "command": "/absolute/path/to/rust/target/debug/byrag-mcp",
      "env": {
        "BYRAG_MCP_MEMORY_URL": "http://127.0.0.1:8080",
        "BYRAG_MCP_MEMORY_KEY": "${BYRAG_MCP_MEMORY_KEY}",
        "BYRAG_MCP_RAG_URL": "http://127.0.0.1:8000",
        "BYRAG_MCP_RAG_JWT": "${BYRAG_MCP_RAG_JWT}",
        "BYRAG_MCP_TENANT_ID": "tenant",
        "BYRAG_MCP_WORKSPACE_ID": "workspace",
        "BYRAG_MCP_ACTOR_USER_ID": "alice"
      }
    }
  }
}
```

```sh
claude mcp add byrag \
  -e BYRAG_MCP_MEMORY_KEY="$BYRAG_MCP_MEMORY_KEY" \
  -e BYRAG_MCP_RAG_JWT="$BYRAG_MCP_RAG_JWT" \
  -- /absolute/path/to/rust/target/debug/byrag-mcp
```

Codex — `~/.codex/config.toml`:

```toml
[mcp_servers.byrag]
command = "/absolute/path/to/rust/target/debug/byrag-mcp"
args = []
env = { BYRAG_MCP_MEMORY_URL = "http://127.0.0.1:8080", BYRAG_MCP_MEMORY_KEY = "…", BYRAG_MCP_RAG_URL = "http://127.0.0.1:8000", BYRAG_MCP_RAG_JWT = "…" }
```

Generic stdio client — one JSON-RPC message per line:

```
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"my-client","version":"0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"memory_search","arguments":{"query":"rust"}}}
```

```
{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"byrag-mcp","version":"0.1.0"}}}
{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"{\n  \"hits\": []\n}"}],"isError":false}}
```

## Tests

```sh
cargo test -p byrag-mcp          # unit + protocol + routing + transport
cargo clippy -p byrag-mcp --all-targets -- -D warnings
cargo fmt -p byrag-mcp --check

# end-to-end against a real byrag-mem (FTS only, temp dir, no key in the file)
BYRAG_MCP_SMOKE_KEY=some-test-key scripts/byrag-mcp-smoke.sh
```

The integration tests run local axum mock servers on `127.0.0.1:0`; no test
reaches the network and the only credentials are obvious test placeholders.
