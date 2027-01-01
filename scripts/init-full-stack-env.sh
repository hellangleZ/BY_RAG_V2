#!/usr/bin/env bash
# Generate .env.full-stack with strong random secrets (never overwrites an existing file).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TEMPLATE="$REPO_DIR/.env.full-stack.example"
OUT="${1:-$REPO_DIR/.env.full-stack}"

if [ -f "$OUT" ]; then
  echo "Already exists: $OUT (left unchanged — edit manually if needed)"
  exit 0
fi
if [ ! -f "$TEMPLATE" ]; then
  echo "Template not found: $TEMPLATE" >&2
  exit 1
fi

rand_hex() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 32
  else
    head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n'
  fi
}

# Replace RANDOM_SECRET_* markers one by one so every key gets a UNIQUE random value.
cp "$TEMPLATE" "$OUT"
while grep -q 'RANDOM_SECRET_' "$OUT"; do
  key_line="$(grep 'RANDOM_SECRET_' "$OUT" | head -1)"
  key_name="${key_line%%=*}"
  key_name="$(echo "$key_name" | tr -d ' ')"
  val="$(rand_hex)"
  tmp="$OUT.tmp"
  awk -v k="$key_name=" -v v="$val" '{ if (index($0, k) == 1) print k v; else print $0 }' "$OUT" > "$tmp"
  mv "$tmp" "$OUT"
done
chmod 600 "$OUT"

echo "Created $OUT (chmod 600) with unique random secrets for every secret key."
echo "Next: edit $OUT and set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, EMBEDDING_BASE_URL, EMBEDDING_API_KEY (and RERANK_*)."
