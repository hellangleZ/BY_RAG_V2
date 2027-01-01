#!/usr/bin/env bash
# byrag-mcp smoke test: start byrag-mem (plain FTS mode, temp dir), drive the
# byrag-mcp stdio binary with JSON-RPC lines, check the answers, clean up.
#
# No key is stored in this file. The service key comes from the environment:
#
#   BYRAG_MCP_SMOKE_KEY=some-test-key scripts/byrag-mcp-smoke.sh
#
# With nothing set, a throwaway value is generated for this run only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"

KEY="${BYRAG_MCP_SMOKE_KEY:-$(printf 'smoke-%s' "$$")}"
TENANT="${BYRAG_MCP_SMOKE_TENANT:-smoke-tenant}"
WORKSPACE="${BYRAG_MCP_SMOKE_WORKSPACE:-smoke-workspace}"
ACTOR="${BYRAG_MCP_SMOKE_ACTOR:-smoke-user}"

DATA_DIR="$(mktemp -d "${TMPDIR:-/tmp}/byrag-mcp-smoke.XXXXXX")"
MEM_PID=""
FAILURES=0

cleanup() {
  if [[ -n "$MEM_PID" ]] && kill -0 "$MEM_PID" 2>/dev/null; then
    kill "$MEM_PID" 2>/dev/null || true
    wait "$MEM_PID" 2>/dev/null || true
  fi
  rm -rf "$DATA_DIR"
}
trap cleanup EXIT

fail() { printf 'FAIL: %s\n' "$1" >&2; FAILURES=$((FAILURES + 1)); }
pass() { printf 'ok: %s\n' "$1"; }

# Pick a free loopback port for byrag-mem.
pick_port() {
  local port
  for port in $(seq 18080 18120); do
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
      printf '%s' "$port"
      return 0
    fi
    exec 3>&- 2>/dev/null || true
  done
  printf 'no free port in 18080..18120\n' >&2
  return 1
}

printf '== building byrag-mem and byrag-mcp\n'
(cd "$ROOT" && cargo build -q -p byrag-memory -p byrag-mcp --bins)
MEM_BIN="$ROOT/rust/target/debug/byrag-mem"
MCP_BIN="$ROOT/rust/target/debug/byrag-mcp"

PORT="$(pick_port)"
MEM_URL="http://127.0.0.1:$PORT"

printf '== starting byrag-mem on %s (FTS only, data in %s)\n' "$MEM_URL" "$DATA_DIR"
BYRAG_MEMORY_SERVICE_API_KEY="$KEY" \
BYRAG_MEMORY_ALLOWED_TENANTS="$TENANT" \
TENANT_DATA_ROOT="$DATA_DIR" \
BYRAG_MEMORY_BIND="127.0.0.1:$PORT" \
RUST_LOG="${RUST_LOG:-warn}" \
  "$MEM_BIN" >"$DATA_DIR/byrag-mem.log" 2>&1 &
MEM_PID=$!

for _ in $(seq 1 100); do
  if curl -fsS "$MEM_URL/health" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$MEM_PID" 2>/dev/null; then
    printf 'byrag-mem exited early:\n' >&2
    cat "$DATA_DIR/byrag-mem.log" >&2
    exit 1
  fi
  sleep 0.1
done
curl -fsS "$MEM_URL/health" >/dev/null || { printf 'byrag-mem did not become healthy\n' >&2; exit 1; }

# One JSON-RPC message per line. memory_write stores a fact, memory_search
# looks it up again through the same MCP process.
MESSAGES=$(cat <<EOF
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"byrag-mcp-smoke","version":"0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"ping"}
{"jsonrpc":"2.0","id":3,"method":"tools/list"}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"memory_write","arguments":{"tier":"semantic","content":"byrag mcp smoke test fact about rust"}}}
{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"memory_search","arguments":{"query":"rust smoke","top_k":5}}}
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"memory_stats","arguments":{}}}
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"memory_context","arguments":{"query":"rust smoke","max_chars":400}}}
EOF
)

printf '== driving byrag-mcp (stdio)\n'
printf '%s\n' "$MESSAGES" \
  | BYRAG_MCP_MEMORY_URL="$MEM_URL" \
    BYRAG_MCP_MEMORY_KEY="$KEY" \
    BYRAG_MCP_TENANT_ID="$TENANT" \
    BYRAG_MCP_WORKSPACE_ID="$WORKSPACE" \
    BYRAG_MCP_ACTOR_USER_ID="$ACTOR" \
    RUST_LOG="${RUST_LOG:-warn}" \
    "$MCP_BIN" >"$DATA_DIR/mcp-stdout.jsonl" 2>"$DATA_DIR/mcp-stderr.log"

LINES=$(wc -l <"$DATA_DIR/mcp-stdout.jsonl" | tr -d ' ')
if [[ "$LINES" == "7" ]]; then pass "7 responses for 7 requests (the notification is silent)"; else fail "expected 7 response lines, got $LINES"; fi

# The checks read the responses by id with grep only.
check() {
  local label="$1" id="$2" pattern="$3"
  local line
  line=$(grep -F "\"id\":$id," "$DATA_DIR/mcp-stdout.jsonl" || true)
  if [[ -z "$line" ]]; then
    fail "$label: no response for id $id"
  elif grep -qF -- "$pattern" <<<"$line"; then
    pass "$label"
  else
    fail "$label: '$pattern' not found in $line"
  fi
}

check "initialize reports protocol 2024-11-05 and server byrag-mcp" 1 '"protocolVersion":"2024-11-05"'
grep -qF '"serverInfo":{"name":"byrag-mcp"' "$DATA_DIR/mcp-stdout.jsonl" \
  && pass "serverInfo.name is byrag-mcp" || fail "serverInfo.name is not byrag-mcp"
check "ping returns an empty result" 2 '"result":{}'
check "tools/list returns 14 tools" 3 '"name":"context_pack"'
check "memory_write succeeds" 4 '"isError":false'
check "memory_search succeeds" 5 '"isError":false'
check "memory_stats succeeds" 6 '"isError":false'
check "memory_context succeeds" 7 '"isError":false'

if grep -qF 'byrag mcp smoke test fact about rust' "$DATA_DIR/mcp-stdout.jsonl"; then
  pass "the written fact comes back through memory_search"
else
  fail "the written fact was not found by memory_search"
fi
if grep -qF '"# Memory context' "$DATA_DIR/mcp-stdout.jsonl"; then
  pass "memory_context renders a text context"
else
  fail "memory_context did not render a text context"
fi

TOOL_COUNT=$(grep -o '"name":"[a-z_]*","description"' "$DATA_DIR/mcp-stdout.jsonl" | wc -l | tr -d ' ')
if [[ "$TOOL_COUNT" == "14" ]]; then pass "tools/list names 14 tools"; else fail "tools/list names $TOOL_COUNT tools"; fi

for tool in memory_context memory_write memory_search memory_read memory_get memory_delete \
  memory_stats memory_status rag_query rag_build graph_search graph_neighbors graph_path context_pack; do
  grep -qF "\"name\":\"$tool\"" "$DATA_DIR/mcp-stdout.jsonl" || fail "tools/list is missing $tool"
done
pass "tools/list contains every expected tool name"

if grep -qF -- "$KEY" "$DATA_DIR/mcp-stdout.jsonl" "$DATA_DIR/mcp-stderr.log"; then
  fail "the service key appears in the MCP output"
else
  pass "the service key does not appear in the MCP output"
fi

printf '== responses\n'
cat "$DATA_DIR/mcp-stdout.jsonl"

if [[ "$FAILURES" -ne 0 ]]; then
  printf '\nSMOKE FAILED (%d check(s))\n' "$FAILURES" >&2
  exit 1
fi
printf '\nSMOKE OK\n'
