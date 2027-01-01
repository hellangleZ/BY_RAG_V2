#!/usr/bin/env bash
# Smoke test for the Rust BY_RAG_V2 API server (`byrag-rag-server`).
#
# Starts `byrag-rag-server` in a temporary directory on a free loopback port and checks:
#   1. GET  /api/health           -> 200, status == "ok"
#   2. POST /api/auth/register    -> 201, returns a tenant_id
#   3. POST /api/auth/token       -> 200 (form-urlencoded OAuth2 password flow), returns access_token
#   4. GET  /                     -> 200, HTML web console
#   5. GET  /api/corpus/stats     -> 200 with Bearer token
#
# Runs with zero external services (no Redis/Qdrant/Neo4j/LLM required): any ambient
# model/cluster URLs are cleared unless BYRAG_SMOKE_USE_ENV=1 is passed.
# Any extra server env vars can be passed via BYRAG_SMOKE_ENV='K1=V1 K2=V2'.
#
# Usage:
#   scripts/rust-smoke.sh                     # auto-builds (debug) if binary missing, or use release
#   BINARY=rust/target/release/byrag-rag-server scripts/rust-smoke.sh
#   cargo build --release -p byrag-rag --bins && scripts/rust-smoke.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.cargo/bin:$PATH"

# Respect `.cargo/config.toml` (target-dir = "rust/target") unless overridden.
if [[ -z "${CARGO_TARGET_DIR:-}" ]]; then
  TARGET_DIR="$ROOT/rust/target"
else
  TARGET_DIR="$CARGO_TARGET_DIR"
fi

BINARY="${BINARY:-}"
if [[ -z "$BINARY" ]]; then
  if [[ -x "$TARGET_DIR/release/byrag-rag-server" ]]; then
    BINARY="$TARGET_DIR/release/byrag-rag-server"
  else
    if ! command -v cargo >/dev/null 2>&1; then
      printf 'error: byrag-rag-server not found at %s and cargo is not on PATH.\n' "$TARGET_DIR/release/byrag-rag-server" >&2
      printf 'Build first with: cargo build --release -p byrag-rag --bins\n' >&2
      exit 1
    fi
    printf '== building byrag-rag-server (debug)\n'
    (cd "$ROOT" && cargo build -q -p byrag-rag --bin byrag-rag-server)
    BINARY="$TARGET_DIR/debug/byrag-rag-server"
  fi
fi

if [[ ! -x "$BINARY" ]]; then
  printf 'error: binary is not executable: %s\n' "$BINARY" >&2
  exit 1
fi

for cmd in curl python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    printf 'error: required command not found: %s\n' "$cmd" >&2
    exit 1
  fi
done

pick_port() {
  python3 - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
}

PORT="$(pick_port)"
BASE_URL="http://127.0.0.1:${PORT}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/byrag-rust-smoke.XXXXXX")"
LOG_FILE="$WORK_DIR/server.log"
PID=""

cleanup() {
  if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    for _ in $(seq 1 50); do
      if ! kill -0 "$PID" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    if kill -0 "$PID" 2>/dev/null; then
      kill -9 "$PID" 2>/dev/null || true
    fi
    wait "$PID" 2>/dev/null || true
  fi
  if [[ "${BYRAG_SMOKE_KEEP_TMP:-0}" != "1" ]]; then
    rm -rf "$WORK_DIR"
  else
    printf 'kept temp dir: %s\n' "$WORK_DIR" >&2
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Fail on unhandled non-200 responses only for critical steps.
req() {
  local method="$1" path="$2"
  shift 2
  curl -sS -m 20 -X "$method" -w '\n%{http_code}' "$BASE_URL$path" "$@"
}

assert_status() {
  local label="$1" expected="$2" response="$3"
  local code body
  code="${response##*$'\n'}"
  body="${response%$'\n'*}"
  if [[ "$code" != "$expected" ]]; then
    printf 'FAIL: %s expected HTTP %s, got %s\n%s\n' "$label" "$expected" "$code" "$body" >&2
    printf '%s\n' '--- server log ---' >&2
    cat "$LOG_FILE" >&2 || true
    exit 1
  fi
  printf 'ok: %s (HTTP %s)\n' "$label" "$code"
}

printf '== starting %s on %s (data dir %s)\n' "$BINARY" "$BASE_URL" "$WORK_DIR"

ENV_ARGS=(
  "BYRAG_BIND=127.0.0.1:${PORT}"
  "PORT=${PORT}"
  "AUTH_SECRET_KEY=${AUTH_SECRET_KEY:-smoke-test-signing-secret-0123456789abcdef}"
  "AUTH_DB_PATH=${WORK_DIR}/auth.db"
  "TENANT_DATA_ROOT=${WORK_DIR}/tenant_data"
  "BYRAG_ALLOW_ANON=0"
  "JOB_BACKEND=local"
  "BYRAG_STATIC_DIR=${BYRAG_STATIC_DIR:-$ROOT/static}"
  "RUST_LOG=${RUST_LOG:-warn}"
)

if [[ "${BYRAG_SMOKE_USE_ENV:-0}" != "1" ]]; then
  # Ensure zero external service calls so the smoke test is hermetic by default.
  for k in REDIS_URL QDRANT_URL LLM_BASE_URL EMBEDDING_BASE_URL RERANK_BASE_URL DECISION_API_URL NEO4J_HTTP_URL NEO4J_URI; do
    ENV_ARGS+=("$k=")
  done
fi

if [[ -n "${BYRAG_SMOKE_ENV:-}" ]]; then
  for kv in $BYRAG_SMOKE_ENV; do
    ENV_ARGS+=("$kv")
  done
fi

(
  cd "$WORK_DIR"
  # `env KEY=VALUE` sets or clears (KEY=) variables for the child process.
  exec env "${ENV_ARGS[@]}" "$BINARY"
) >"$LOG_FILE" 2>&1 &
PID=$!

# Wait for server readiness (up to 30s).
READY=0
for _ in $(seq 1 300); do
  if curl -fsS -m 2 "$BASE_URL/api/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    printf 'FAIL: byrag-rag-server exited early:\n' >&2
    cat "$LOG_FILE" >&2
    exit 1
  fi
  sleep 0.1
done

if [[ "$READY" != "1" ]]; then
  printf 'FAIL: byrag-rag-server did not become healthy within 30s:\n' >&2
  cat "$LOG_FILE" >&2
  exit 1
fi

# 1. /api/health
RESP="$(req GET /api/health)"
assert_status "GET /api/health" "200" "$RESP"
BODY="${RESP%$'\n'*}"
python3 - "$BODY" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data.get("status") == "ok", data
PY
printf 'ok: /api/health JSON status == "ok"\n'

# 2. register (unique user per run)
USERNAME="smoke_$(date +%s)_$$"
PASSWORD="SmokeTest123"
RESP="$(req POST /api/auth/register -H 'Content-Type: application/json' \
  --data "$(python3 -c 'import json,sys; print(json.dumps({"username": sys.argv[1], "password": sys.argv[2], "tenant_name": "Smoke Tenant"}))' "$USERNAME" "$PASSWORD")")"
assert_status "POST /api/auth/register" "201" "$RESP"
BODY="${RESP%$'\n'*}"
python3 - "$BODY" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert data.get("tenant_id") and data.get("username"), data
PY

# 3. form-urlencoded login (/api/auth/token)
RESP="$(req POST /api/auth/token \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  --data-urlencode "username=${USERNAME}" \
  --data-urlencode "password=${PASSWORD}")"
assert_status "POST /api/auth/token (form-urlencoded)" "200" "$RESP"
BODY="${RESP%$'\n'*}"
TOKEN="$(python3 - "$BODY" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
token = data.get("access_token")
assert token and isinstance(token, str), data
print(token)
PY
)"
printf 'ok: received access_token\n'

# 4. / HTML web console
RESP="$(req GET /)"
assert_status "GET / (Web Console)" "200" "$RESP"
BODY="${RESP%$'\n'*}"
if ! grep -qi '<html' <<<"$BODY"; then
  printf 'FAIL: GET / did not return HTML:\n%s\n' "${BODY:0:400}" >&2
  exit 1
fi
printf 'ok: GET / returned HTML console\n'

# 5. /api/corpus/stats with JWT
RESP="$(req GET /api/corpus/stats -H "Authorization: Bearer ${TOKEN}")"
assert_status "GET /api/corpus/stats (Bearer)" "200" "$RESP"
BODY="${RESP%$'\n'*}"
python3 - "$BODY" <<'PY'
import json, sys
data = json.loads(sys.argv[1])
assert "tenant_id" in data and "total_chunks" in data, data
PY
printf 'ok: /api/corpus/stats returns tenant corpus stats\n'

printf '\nSMOKE OK\n'
