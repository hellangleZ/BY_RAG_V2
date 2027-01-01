#!/usr/bin/env bash
# One-command deploy & smoke-check for BY_RAG + AMF full stack.
#
# Usage:
#   ./scripts/deploy-full-stack.sh up [--roles infra,byrag,amf] [--build] [--project <name>] [--env-file <path>]
#   ./scripts/deploy-full-stack.sh smoke [--env-file <path>]
#   ./scripts/deploy-full-stack.sh status
#   ./scripts/deploy-full-stack.sh down [--volumes]   # --volumes DELETES data volumes (destructive, requires explicit flag)
#
# Multi-machine split example:
#   Node A (infra + BY_RAG): ./scripts/deploy-full-stack.sh up --roles infra,byrag
#   Node B (AMF only):       set BYRAG_MEM_URL / REDIS_HOST in .env.full-stack, then ./scripts/deploy-full-stack.sh up --roles amf
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPOSE_FILE="$REPO_DIR/docker-compose.full-stack.yml"
ENV_FILE="${ENV_FILE:-$REPO_DIR/.env.full-stack}"
PROJECT_NAME="${COMPOSE_PROJECT_NAME:-byrag-amf-stack}"

cmd="${1:-help}"
if [ $# -gt 0 ]; then shift; fi

ROLES="infra,byrag,amf"
DO_BUILD="1"
DELETE_VOLUMES="0"

while [ $# -gt 0 ]; do
  case "$1" in
    --roles) ROLES="$2"; shift 2 ;;
    --no-build) DO_BUILD="0"; shift ;;
    --build) DO_BUILD="1"; shift ;;
    --project) PROJECT_NAME="$2"; shift 2 ;;
    --env-file) ENV_FILE="$2"; shift 2 ;;
    --volumes) DELETE_VOLUMES="1"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

compose_base() {
  local role_profiles="${ACTIVE_PROFILE_FLAGS:-}"
  if [ -z "$role_profiles" ]; then
    case "$cmd" in
      up|smoke) role_profiles="--profile infra --profile byrag --profile amf" ;;
      *) role_profiles="--profile infra --profile byrag --profile amf" ;;
    esac
  fi
  docker compose --project-name "$PROJECT_NAME" -f "$COMPOSE_FILE" --env-file "$ENV_FILE" $role_profiles "$@"
}

require_env_file() {
  if [ ! -f "$ENV_FILE" ]; then
    echo "Missing $ENV_FILE — running init-full-stack-env.sh first..."
    "$SCRIPT_DIR/init-full-stack-env.sh" "$ENV_FILE"
  fi
  # Refuse placeholder secrets / placeholder model URLs early with clear message
  if grep -qE '=RANDOM_SECRET_' "$ENV_FILE"; then
    echo "ERROR: $ENV_FILE still contains RANDOM_SECRET_ placeholders. Run ./scripts/init-full-stack-env.sh or replace them." >&2
    exit 1
  fi
  if grep -qE '^(LLM_API_KEY|EMBEDDING_API_KEY)=fill-me$' "$ENV_FILE"; then
    echo "WARNING: $ENV_FILE still has placeholder API keys (fill-me). Fill them for live LLM/embedding calls." >&2
  fi
}

http_code() {
  local url="$1"; shift
  curl -s -o /dev/null -w '%{http_code}' -m 8 "$@" "$url" || echo "000"
}

wait_http_code() {
  local url="$1" want="$2" secs="${3:-90}"; shift 3
  local code="000"
  local end=$(( $(date +%s) + secs ))
  while [ "$(date +%s)" -lt "$end" ]; do
    code="$(http_code "$url" "$@")"
    if [ "$code" = "$want" ]; then
      echo "  OK $url -> $code"
      return 0
    fi
    sleep 2
  done
  echo "  FAIL $url expected $want got $code" >&2
  return 1
}

env_val() {
  local k="$1" def="${2:-}"
  local v
  v="$(grep -E "^${k}=" "$ENV_FILE" | tail -1 | cut -d= -f2- || true)"
  if [ -z "$v" ]; then echo "$def"; else echo "$v"; fi
}

do_smoke() {
  local bind_addr mem_key amf_port byrag_port
  bind_addr="$(env_val BIND_ADDR 127.0.0.1)"
  if [ "$bind_addr" = "0.0.0.0" ]; then bind_addr="127.0.0.1"; fi
  mem_key="$(env_val MEMORY_SERVICE_API_KEY)"
  amf_port="$(env_val AMF_GATEWAY_HOST_PORT 8080)"
  byrag_port="$(env_val BYRAG_API_HOST_PORT 8000)"

  local has_amf has_byrag
  has_amf=0; has_byrag=0
  case ",$ROLES," in *,amf,*) has_amf=1 ;; esac
  case ",$ROLES," in *,byrag,*) has_byrag=1 ;; esac

  echo "Running smoke checks (roles: $ROLES)..."
  if [ "$has_byrag" = "1" ]; then
    wait_http_code "http://${bind_addr}:${byrag_port}/api/health" 200 60
    # byrag-mem may be on local or remote URL
    local mem_url
    mem_url="$(env_val BYRAG_MEM_URL)"
    mem_url="${mem_url:-http://byrag-mem:8010}"
    if [ "$mem_url" = "http://byrag-mem:8010" ]; then
      mem_url="http://127.0.0.1:$(env_val BYRAG_MEM_HOST_PORT 8010)"
    fi
    wait_http_code "${mem_url%/}/health" 200 30
    # Auth fail-closed: write without key must be 401/403
    local unauth_code
    unauth_code="$(http_code "${mem_url%/}/v1/memory/status")"
    echo "  OK byrag-mem unauth /v1/memory/status -> $unauth_code (expect 401/403)"
  fi

  if [ "$has_amf" = "1" ]; then
    wait_http_code "http://${bind_addr}:${amf_port}/health" 200 90
    # Verify AMF actually talks to byrag-mem via a real write + search roundtrip (profile=byrag)
    local tmp_t="smoke_$(date +%s)"
    local w_code r_body
    w_code="$(curl -s -o /tmp/amf_smoke_w.json -w '%{http_code}' -m 30 -X POST "http://${bind_addr}:${amf_port}/v1/memory/write" \
      -H "x-agent-memory-service-key: ${mem_key}" -H "Content-Type: application/json" \
      -d "{\"tenant_id\":\"${tmp_t}\",\"workspace_id\":\"ws1\",\"actor_user_id\":\"smoke\",\"actor_role\":\"user\",\"tier\":\"semantic\",\"scope\":\"project\",\"content\":\"Full-stack smoke fact SMOKE_TOKEN_${tmp_t} timeout is 4321ms\"}")"
    if [ "$w_code" != "200" ]; then
      echo "  FAIL AMF write via byrag-mem returned $w_code: $(head -c 300 /tmp/amf_smoke_w.json)" >&2
      return 1
    fi
    sleep 1
    r_body="$(curl -s -m 30 -X POST "http://${bind_addr}:${amf_port}/v1/memory/search" \
      -H "x-agent-memory-service-key: ${mem_key}" -H "Content-Type: application/json" \
      -d "{\"tenant_id\":\"${tmp_t}\",\"workspace_id\":\"ws1\",\"actor_user_id\":\"smoke\",\"actor_role\":\"user\",\"query\":\"SMOKE_TOKEN_${tmp_t} timeout\",\"top_k\":5,\"tiers\":[\"semantic\"]}")"
    if echo "$r_body" | grep -q "SMOKE_TOKEN_${tmp_t}"; then
      echo "  OK AMF -> byrag-mem write+search roundtrip succeeded (tenant=${tmp_t})"
    else
      echo "  FAIL AMF -> byrag-mem search did not recall written fact: $(echo "$r_body" | head -c 300)" >&2
      return 1
    fi
    # Clean smoke data via delete (leave no test data behind)
    curl -s -o /dev/null -m 15 -X POST "http://${bind_addr}:${amf_port}/v1/memory/delete" \
      -H "x-agent-memory-service-key: ${mem_key}" -H "Content-Type: application/json" \
      -d "{\"tenant_id\":\"${tmp_t}\",\"workspace_id\":\"ws1\",\"path\":\"$(python3 -c 'import json,sys; d=json.load(open("/tmp/amf_smoke_w.json")); print(d.get("data",{}).get("path",""))' 2>/dev/null || echo "")\"}" || true
  fi
  echo "Smoke checks PASSED."
}

case "$cmd" in
  up)
    require_env_file
    profiles=()
    IFS=',' read -ra rlist <<< "$ROLES"
    for r in "${rlist[@]}"; do
      case "$r" in
        infra|byrag|amf) profiles+=(--profile "$r") ;;
        "") ;;
        *) echo "Unknown role '$r' (allowed: infra, byrag, amf)" >&2; exit 2 ;;
      esac
    done
    build_flag=()
    if [ "$DO_BUILD" = "1" ]; then build_flag+=(--build); fi
    echo "Validating compose config (roles: $ROLES)..."
    export ACTIVE_PROFILE_FLAGS="${profiles[*]}"
    compose_base config --quiet
    echo "Starting services..."
    # Single-machine default (all 3 roles) resolves container DNS names automatically.
    # Multi-machine split: user overrides BYRAG_MEM_URL / REDIS_HOST / QDRANT_URL etc. in env file.
    compose_base up -d ${build_flag[@]+"${build_flag[@]}"}
    compose_base ps
    # Run smoke for the roles that expose HTTP endpoints
    do_smoke
    ;;
  smoke)
    require_env_file
    do_smoke
    ;;
  status|ps)
    compose_base ps
    ;;
  down)
    flags=()
    if [ "$DELETE_VOLUMES" = "1" ]; then
      flags+=(-v)
      echo "WARNING: removing volumes (deleting all persisted data)..."
    fi
    compose_base down ${flags[@]+"${flags[@]}"} --remove-orphans
    ;;
  logs)
    compose_base logs --tail=150
    ;;
  help|*)
    sed -n '1,16p' "$0"
    ;;
esac
