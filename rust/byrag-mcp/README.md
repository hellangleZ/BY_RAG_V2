# byrag-mcp

MCP (Model Context Protocol) adapter for the BY_RAG Rust services. One tool
table and one request handler behind two transports:

| Transport | Binary | How it speaks |
|---|---|---|
| stdio (default) | `byrag-mcp` | newline-delimited JSON-RPC 2.0 on stdin/stdout |
| streamable HTTP | `byrag-mcp-http` (or `byrag-mcp --http`) | `POST /mcp`, one JSON response |

The memory tools speak the AMF-compatible `/v1/memory/*` contract of
`byrag-mem`. **The memory path never calls an LLM** (with a vector backend it
may call the embedding service and the reranker). `rag_query` is the one tool
whose final answer is written by an LLM (on `byrag-rag-server`).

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

Configuration comes from the environment only. Secrets are masked in `Debug`
output (first four characters) and redacted from every tool result; they are
never logged.

| Variable | Default | Meaning |
|---|---|---|
| `BYRAG_MCP_MEMORY_URL` | `http://127.0.0.1:8080` | Base URL of `byrag-mem` (or an AMF-compatible memory service) |
| `BYRAG_MCP_MEMORY_KEY` | unset | Service key, sent as `x-agent-memory-service-key` on memory calls |
| `BYRAG_MCP_RAG_URL` | `http://127.0.0.1:8000` | Base URL of `byrag-rag-server` |
| `BYRAG_MCP_RAG_JWT` | unset | Bearer JWT, sent as `Authorization: Bearer …` on RAG and graph calls |
| `BYRAG_MCP_TENANT_ID` | `tenant` | Tenant used when a call omits `tenant_id` |
| `BYRAG_MCP_WORKSPACE_ID` | `workspace` | Workspace used when a call omits `workspace_id` |
| `BYRAG_MCP_ACTOR_USER_ID` | unset | Default `actor_user_id` of memory calls (a call's `actor_user_id` overrides it) |
| `BYRAG_MCP_ACTOR_ROLE` | `user` | Default `actor_role` of memory calls (a call's `actor_role` overrides it) |
| `BYRAG_MCP_CONTEXT_URL` | unset | When set, `memory_context` posts to this URL verbatim (an AMF gateway `POST /v1/memory/context`) instead of composing `POST /v1/memory/retrieve` |
| `BYRAG_MCP_BIND` | `127.0.0.1:8099` | Bind address of the HTTP transport |
| `BYRAG_MCP_MEMORY_TIMEOUT_MS` | `15000` | Deadline of a memory call |
| `BYRAG_MCP_RAG_TIMEOUT_MS` | `120000` | Deadline of a RAG or graph call |

Every `memory_*` tool accepts optional `tenant_id` / `workspace_id` and
`actor_user_id` / `actor_role` that override the configured defaults. All of
them are passed to the server, which is the only place authorization happens —
the adapter never bypasses it. `byrag-rag-server` derives the tenant from the
JWT, so the `tenant_id` argument of `rag_query`, `rag_build` and the graph tools
is accepted but not forwarded.

The HTTP port has **no authentication of its own**: every credential used is the
adapter's own and no caller-supplied credential is accepted. Keep it on
loopback (the default) or put it behind your own gate.

## Tools

Unknown arguments are rejected (`-32602`); `null` on an optional argument
counts as "not given". The eight `memory_*` schemas match the strict union with
AMF's `amf mcp` memory tools: the same `required` lists (`memory_context`:
`["query"]`, `memory_write`: `["tier", "content"]`, `memory_search`:
`["query"]`, `memory_read`: `["tier"]`, `memory_get`: `["path"]`,
`memory_delete` / `memory_stats` / `memory_status`: `[]`), `required` is always
an array in `inputSchema`, and every `memory_*` tool takes optional
`tenant_id`, `workspace_id`, `actor_user_id`, `actor_role`.

| Tool | Required | Optional | Upstream |
|---|---|---|---|
| `memory_context` | `query` | `conversation_id`, `user_id`, `max_chars` (int ≥ 1, default 6000), `top_k` (int), `tiers`, `scopes`, `memory_kinds`, `path_prefixes` (string arrays), `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/retrieve`, or `BYRAG_MCP_CONTEXT_URL` |
| `memory_write` | `tier`, `content` | `key`, `value` (any), `subject`, `relation`, `obj`, `conversation_id`, `task_id`, `scope`, `metadata` (object), `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/write` |
| `memory_search` | `query` | `top_k` (int), `tiers`, `scopes`, `memory_kinds`, `path_prefixes` (string arrays), `conversation_id`, `task_id`, `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/search` |
| `memory_read` | `tier` | `key`, `conversation_id`, `task_id`, `user_id`, `query`, `limit` (int), `top_k` (int), `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/read` |
| `memory_get` | `path` | `start_line` (int), `max_lines` (int), `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/get` |
| `memory_delete` | — (`[]`) | `path` (may be `""` or omitted when deleting by `entry_id`), `key`, `entry_id`, `tenant_id`, `workspace_id`, `user_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/delete` |
| `memory_stats` | — (`[]`) | `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `POST /v1/memory/stats` |
| `memory_status` | — (`[]`) | `tenant_id`, `workspace_id`, `actor_user_id`, `actor_role` | `GET /v1/memory/status` |
| `rag_query` | `question` | `top_k` (int 1–20), `use_bm25`, `use_graph`, `use_rerank`, `auto_route`, `check_groundedness`, `tenant_id` | `POST /api/query` — **calls an LLM** |
| `rag_build` | `documents` (`[{name, text}]`) or `name` + `text` | `chunk_sizes` (`"500,1000"` or `[500, 1000]`), `generate_questions` | `POST /api/build` |
| `graph_search` | `query` or `name` | `tenant_id` | `GET /graph/search?q=…`, or `GET /graph/entity/{name}/relations` when `name` is given (Neo4j document graph) |
| `graph_neighbors` | `name` | `depth`, `tenant_id` | `GET /graph/entity/{name}/neighbors` (Neo4j document graph) |
| `graph_path` | `from`, `to` | `max_depth`, `tenant_id` | `GET /graph/path` (Neo4j document graph) |

### Graph: two different things

* **Memory `graph` tier = relation triple text memory.** `/v1/memory/*`
  `graph` entries are relation triples (`subject -[relation]-> obj`) stored
  under `graph/relations/` and retrieved by the same lexical + vector search as
  every other memory tier. There is no traversal and no graph database behind
  the memory path. The wire names `tier=graph`, `memory_kind=kg_relation`, the
  `graph/relations/` path prefix and the AMF stats key `knowledge_graph` are
  frozen for compatibility.
* **Document knowledge graph = Neo4j, in `byrag-rag-server` only.** The
  `graph_search` / `graph_neighbors` / `graph_path` tools (via
  `BYRAG_MCP_RAG_URL`) and `rag_query`'s `use_graph` hit the BY_RAG document
  knowledge graph (`byrag-rag-server` `/graph/*`). That graph is scoped by
  tenant only (derived from the Bearer JWT), has no workspace or user fields,
  and is not mapped to or merged with memory entries (memory is
  tenant + workspace + owner).
* The memory path may call the embedding service and the reranker when
  `byrag-mem` runs with a vector backend (`RERANK_BASE_URL`,
  `VECTOR_RERANK_POLICY`); it never calls an LLM.

`memory_context` in the default (non-`CONTEXT_URL`) mode posts the standard
lanes to `/v1/memory/retrieve`: `preferences` (read, limit 50, `user_id` from the
argument or actor), `stm` (read, limit 2 — only when `conversation_id` is given),
`semantic` (search, top_k 5) and `graph` (search, top_k 5 — relation triples).
`actor_user_id` /
`actor_role` set the envelope's actor (defaulting to `BYRAG_MCP_ACTOR_USER_ID` /
`BYRAG_MCP_ACTOR_ROLE`); the filter arguments (`top_k`, `tiers`, `scopes`,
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
`subject` / `relation` / `obj` / `conversation_id` / `task_id` both at the top
level and inside `metadata` (explicit `metadata` keys win), plus `user_id`, the
resolved `actor_user_id` and `actor_role`.

`memory_search` also forwards optional `conversation_id` / `task_id` for AMF
compatibility (servers that do not use them ignore unknown fields).

`memory_delete` always includes `"path"` in the body: a passed `path` (even
`""`) is sent as is, and an omitted `path` is sent as `""` so `entry_id` or
`key` deletes follow AMF's convention.

`memory_status` is a `GET /v1/memory/status` with the memory service key header
and no body; resolved `tenant_id`, `workspace_id`, `actor_user_id` (when set)
and `actor_role` are sent as query parameters, which both `byrag-mem` and AMF
ignore on `/status`.

## Errors

* A tool that fails is a **tool result** with `isError: true` and one text
  block: `upstream error <status>: <server message>`, `upstream JSON-RPC error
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
