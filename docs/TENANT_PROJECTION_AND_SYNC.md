# Enterprise Tenant Projection & User Sync

[简体中文](TENANT_PROJECTION_AND_SYNC.zh-CN.md) | English

**Audience:** enterprises that already operate their own tenant / workspace / user system — for example **Agent-MemoryForge (AMF)**, an internal IAM, Keycloak, Auth0, or a multi-tenant SaaS control plane — and want to store documents, retrieval corpora, and knowledge graphs in **BY_RAG** *without* creating native BY_RAG accounts and passwords one by one.

Enterprise tenant projection lets external software call every protected BY_RAG RAG endpoint (`/api/retrieve`, `/api/query`, `/graph/*`, `/api/build`, `/api/jobs/*`, `/api/corpus/stats`, `/api/tenant/users`, …) using either:

1. **Service-key projection headers** (`X-Byrag-Tenant-Key` + `X-Tenant-Id`, with optional `X-Workspace-Id` and `X-Actor-User-Id`), or
2. **External OIDC JWTs** (`Authorization: Bearer <RS256/ES256/EdDSA token>`) verified against your Identity Provider's JWKS endpoint.

Both methods resolve to the exact same internal `Principal { username, tenant_id }` and enforce `is_active` on **every request**.

---

## 1. Architecture

```
 +-----------------------------------+         +-----------------------------------+
 | External Tenant System            |         | Browser / User Client             |
 | (AMF backend, IAM, SaaS app)      |         | (end user signed in via SSO/OIDC) |
 +----------------+------------------+         +------------------+----------------+
                  |                                               |
                  | X-Byrag-Tenant-Key: <master-or-tenant-key>     | Authorization: Bearer <OIDC JWT>
                  | X-Tenant-Id: <external tenant id>              | (iss, aud, exp, tenant_id, sub)
                  | X-Workspace-Id: <ws>  (optional)               |
                  | X-Actor-User-Id: <user id>  (optional)         |
                  v                                               v
 +---------------------------------------------------------------------------------------+
 | byrag-rag  require_auth middleware  (all protected routes pass through this one gate) |
 |   1. Bearer token present:                                                            |
 |        a) Native BY_RAG HS256 JWT  -> users.is_active check -> Principal              |
 |        b) Configured OIDC JWKS     -> RS/ES/EdDSA only, iss/aud/exp verified          |
 |                                     -> extract tenant/user/workspace claims           |
 |   2. X-Byrag-Tenant-Key present (no Authorization header):                            |
 |        - Constant-time match vs BYRAG_TENANT_PROJECTION_KEY (master, any tenant)      |
 |          OR BYRAG_TENANT_SERVICE_KEYS[external_tenant_id] (403 on tenant mismatch)    |
 |   3. X-Tenant-Id present WITHOUT key/JWT -> ALWAYS 401 (even if BYRAG_ALLOW_ANON=1)   |
 |   4. Any invalid presented credential    -> 401/403, NEVER anonymous fallback         |
 +-------------------------------------------+-------------------------------------------+
                                             v
 +---------------------------------------------------------------------------------------+
 | Deterministic Mapping & Projection Store  (SQLite tables inside AUTH_DB_PATH / auth.db) |
 |                                                                                       |
 |   (external_tenant_id, workspace_id) --BYRAG_TENANT_WORKSPACE_ISOLATION-->             |
 |        separate (default): each (tenant, ws) -> its own internal_tenant_id            |
 |        shared:             all ws of a tenant -> same internal_tenant_id              |
 |        -> tenant_projections + tenants(id = internal_tenant_id)                        |
 |                                                                                       |
 |   (internal_tenant_id, external_user_id)                                              |
 |        -> local_username = "ext_" + hex(SHA-256)[0..48]                               |
 |        -> external_user_mappings (is_active) + users(username, is_active)             |
 |        -> no actor_user_id given: local_username = "svc_" + hex(SHA-256)[0..48]       |
 +-------------------------------------------+-------------------------------------------+
                                             v
                          Principal { username: local_username,
                                      tenant_id: internal_tenant_id }
                                             |
        +------------------------------------+------------------------------------+
        v                                    v                                    v
  SQLite FTS5 corpus                  Qdrant vector store                 Neo4j / Graph
  <TENANT_DATA_ROOT>/                 payload filter & point IDs          tenant_id-prefixed
  <internal_tenant_id>/...            filter `tenant_id == internal`       nodes & queries
        |                                    |                                    |
        +-------------- shared Principal enforced by existing handlers ----------+
```

**Why `require_auth` is the integration point:** every protected BY_RAG RAG route passes through `require_auth` and reads `Principal` from request extensions (`principal_from_extensions`). Projecting identity at that single boundary means document ingestion, retrieval, jobs, corpora, graph reads/writes, and tenant listings all inherit the projected `tenant_id` automatically — there is no per-handler `tenant_id` override that could accidentally read another tenant's data.

---

## 2. Configuration (environment variables)

All configuration is read from environment variables on `byrag-rag-server` startup (restart to apply). Secrets are wrapped in BY_RAG's `Secret` type and never appear in `Debug` output, `/api/health`, or logs.

| Environment variable | Default | Description |
|---|---|---|
| `BYRAG_TENANT_PROJECTION_KEY` | unset | **Platform master service key.** `X-Byrag-Tenant-Key` matching this value is valid for **any** `X-Tenant-Id`, and grants full access to `/api/tenant/sync/*`. |
| `BYRAG_TENANT_SERVICE_KEYS` | unset | JSON object mapping `external_tenant_id` → secret key, e.g. `{"acme-corp":"key-acme","beta-corp":"key-beta"}`. A per-tenant key can **only** act on its bound `external_tenant_id` (mismatch → **403**). |
| `BYRAG_TENANT_WORKSPACE_ISOLATION` | `separate` | `separate` (each `(tenant, workspace)` is an isolated internal tenant) or `shared` (all workspaces of an external tenant share one internal tenant corpus/graph). |
| `BYRAG_OIDC_PROVIDERS` | unset | JSON array of external OIDC provider objects (see fields below). Supports multiple issuers simultaneously. |
| `BYRAG_OIDC_ISSUER` | unset | Convenience single-provider issuer URL (`iss`). Ignored if `BYRAG_OIDC_PROVIDERS` already contains that issuer. |
| `BYRAG_OIDC_AUDIENCE` | unset | Comma-separated expected `aud` values for `BYRAG_OIDC_ISSUER`. Required when using `BYRAG_OIDC_ISSUER`. |
| `BYRAG_OIDC_JWKS_URL` | `<issuer>/.well-known/jwks.json` | JWKS URL for the `BYRAG_OIDC_ISSUER` single-provider shortcut. |
| `BYRAG_OIDC_TENANT_CLAIM` | `tenant_id` | Claim used to read `external_tenant_id` for the `BYRAG_OIDC_ISSUER` shortcut (fallback to `tid`, then `org_id` when `tenant_claim` is the default `tenant_id`). |
| `BYRAG_OIDC_WORKSPACE_CLAIM` | unset | Optional claim carrying `workspace_id` for the `BYRAG_OIDC_ISSUER` shortcut. |

### `BYRAG_OIDC_PROVIDERS` entry fields

```json
[
  {
    "issuer": "https://idp.example.com/realms/corp",
    "audience": "byrag-api",
    "jwks_url": "https://idp.example.com/realms/corp/protocol/openid-connect/certs",
    "tenant_claim": "tenant_id",
    "workspace_claim": "workspace_id",
    "user_claim": "sub",
    "leeway_secs": 30,
    "jwks_cache_ttl_secs": 300
  }
]
```

| Field | Required | Default | Notes |
|---|---|---|---|
| `issuer` | Yes | — | Exact `iss` match (trailing slashes normalized). Unverified `iss` is used **only** to select config; signature + `iss` + `aud` + `exp` are then verified. |
| `audience` / `audiences` | Yes | — | String, array, or comma-separated string (`audience`). Tokens must carry a matching `aud`. |
| `jwks_url` | No | `<issuer>/.well-known/jwks.json` | HTTPS endpoint returning a standard JWK Set `{"keys":[...]}`. |
| `tenant_claim` | No | `tenant_id` | Primary claim for external tenant id. When set to default `tenant_id`, falls back to `tid` (Azure AD) or `org_id` (Auth0 Organizations) if `tenant_id` is absent. |
| `workspace_claim` | No | unset | Optional claim for workspace id. Omit to project all tokens of the tenant to its tenant-level internal tenant. |
| `user_claim` | No | `sub` | Claim for external user id (`sub` is standard OIDC). |
| `leeway_secs` | No | `30` | Clock-skew leeway for `exp` and `nbf` validation. |
| `jwks_cache_ttl_secs` | No | `300` | JWKS cache lifetime. An **unknown `kid`** (key rotation) triggers an immediate, mutex-serialized JWKS refetch once even before TTL expiry. |

### Example server environment snippet

```bash
export BYRAG_TENANT_PROJECTION_KEY="$(openssl rand -hex 32)"
export BYRAG_TENANT_SERVICE_KEYS='{"acme-corp":"REPLACE_WITH_ACME_SPECIFIC_KEY"}'
export BYRAG_TENANT_WORKSPACE_ISOLATION="separate"
export BYRAG_OIDC_PROVIDERS='[{"issuer":"https://idp.example.com/realms/corp","audience":"byrag-api","jwks_url":"https://idp.example.com/realms/corp/protocol/openid-connect/certs","tenant_claim":"tenant_id","workspace_claim":"workspace_id"}]'
# Native BY_RAG auth secret stays independent:
export BYRAG_AUTH_SECRET_KEY="$(openssl rand -hex 32)"
```

---

## 3. Headers accepted by `byrag-rag`

| Header | Required | Description |
|---|---|---|
| `X-Byrag-Tenant-Key` | Yes for service-key projection | Master projection key or per-tenant key from `BYRAG_TENANT_SERVICE_KEYS`. |
| `X-Tenant-Id` | Yes with service key on non-sync routes; optional on `/api/tenant/sync/*` | **External** tenant id from your system (`1..=200` chars, no control characters). Does **not** need to match BY_RAG's `validate_tenant_id` character set — non-ASCII, dots, `@`, or long IDs are deterministically hashed to a valid internal id. |
| `X-Workspace-Id` | Optional | External workspace id (`1..=200` chars, no control characters). |
| `X-Actor-User-Id` | Optional | External user id such as `alice.chen@corp.com`, `user.123`, or `zhang.san`. When omitted, requests run as that tenant's service principal (`svc_<hash>`). **Required if downstream private user-scoped services (such as `byrag-mem` personal memory tiers) need user identity.** |

`byrag-rag` never forwards these headers to upstream LLM, embedding, reranker, Qdrant, or Neo4j HTTP requests — outbound clients construct their own fixed header sets. Projection responses never include password hashes or key material.

---

## 4. Deterministic mapping rules

### 4.1 `(external_tenant_id, workspace_id)` → `internal_tenant_id`

Every `internal_tenant_id` satisfies BY_RAG's strict filesystem/graph rule `^[A-Za-z0-9_-]{1,64}$` (`validate_tenant_id`), so tenant directories (`<TENANT_DATA_ROOT>/<internal_tenant_id>/`), Qdrant payload filters (`tenant_id == internal_tenant_id`), and graph source prefixes never fail validation or allow path traversal.

* **Clean tenant, tenant-level or shared workspace**: if `external_tenant_id` matches `^[A-Za-z0-9_-]{1,40}$` (and is not the reserved name `anonymous`) and `workspace_id` is empty *or* effective isolation mode is `shared`, then:
  ```
  internal_tenant_id = external_tenant_id          # e.g. "corp-alpha" -> "corp-alpha"
  ```
* **Otherwise** (`workspace_id` present in `separate` mode, unicode, long, dotted, or containing symbols):
  ```
  clean_prefix = first <=48 ASCII chars of [A-Za-z0-9_-] in external_tenant_id (or "ext" if none)
  hash8        = first 8 hex chars of SHA-256("{len(tenant)}:{tenant}|{len(ws)}:{ws}")
  internal_tenant_id = "{clean_prefix}_{hash8}"      # length <= 48 + 1 + 8 = 57 <= 64
  ```
  Length-prefixing (`len:value|len:value`) prevents delimiter collisions: `("a_b", "c")` and `("a", "b_c")` hash completely different inputs (`3:a_b|1:c` vs `1:a|3:b_c`) and always produce different `internal_tenant_id`s.

* **Reserved / collision handling**:
  - `anonymous` is never allocated as a projected internal tenant id (avoids colliding with `BYRAG_ALLOW_ANON` anonymous tenant).
  - Auto-derivation never claims an internal id that already belongs to a **native (non-projected)** BY_RAG tenant or another external tenant: on collision it deterministically tries `#retry:1`, `#retry:2`, … hashes.
  - `tenant_projections` enforces a **UNIQUE** index on `internal_tenant_id` so two distinct external mappings cannot silently alias the same internal corpus.

### 4.2 Workspace isolation semantics

| Mode | Behavior | Use case |
|---|---|---|
| `separate` (**default**) | Each `(external_tenant_id, workspace_id)` pair resolves to a distinct `internal_tenant_id`. Workspace `w2` cannot read documents, retrieval results, or graph nodes uploaded under workspace `w1` (unless explicitly mapped to the same corpus by admin provisioning). Omitting `workspace_id` uses the tenant-level workspace key `''`. | Multi-workspace enterprises where each team/workspace must have isolated knowledge bases by default. |
| `shared` | All workspaces of an external tenant share the tenant-level mapping (`external_workspace_id = ''` in `tenant_projections`) and the same `internal_tenant_id`. | One company-wide shared document knowledge base across all workspaces. |

### 4.3 `external_user_id` → local BY_RAG `Principal.username`

```
local_username = "ext_" + hex_lower(SHA-256("{len(internal_tenant_id)}:{internal_tenant_id}|{external_user_id}"))[0..48]
```

* Length is 52 characters (`4 + 48`), matching `is_valid_username` (`[A-Za-z0-9_.@+-]{3,64}`).
* Because the hash input includes `internal_tenant_id`, the same external user id `alice` (or `alice.chen@corp.com`) in **Tenant A** and **Tenant B** gets **different** `local_username` values — never colliding on BY_RAG's global `users.username UNIQUE` constraint, and never colliding with native usernames chosen by humans.
* A backing row in `users` is created (`INSERT ... ON CONFLICT DO NOTHING`) with a bcrypt hash of a cryptographically random 192-bit secret (that secret is **never** stored or returned, so password login is effectively impossible on projected users — they authenticate only via projection).
* The returned `Principal` is `Principal { username: local_username, tenant_id: internal_tenant_id }`. `/api/me`, `/api/jobs`, graph endpoints, and `/api/tenant/users` all work seamlessly because `local_username` is a real row in `users`.
* When no `X-Actor-User-Id` is supplied (pure backend service-key call), `username` is `svc_<48 hex>` for that `internal_tenant_id`.

> **Note on `role` in user sync:** the `role` field in user sync payloads is stored as an informational label only (`member`, `admin`, etc.). BY_RAG does **not** grant admin privileges based on external `role` claims; cross-tenant sync authority is governed strictly by service keys or tenant-owned JWT principals.

### 4.4 Deactivation is immediate

On **every** projected request `byrag-rag` checks:
1. `tenant_projections.is_active == 1` for the resolved projection — else **HTTP 403**.
2. `external_user_mappings.is_active == 1` for `(internal_tenant_id, external_user_id)` — else **HTTP 403 `Inactive user`**.
3. `users.is_active == 1` for the resolved `local_username` — else **HTTP 403**.

Setting `is_active: false` via `/api/tenant/sync/users` updates **both** `external_user_mappings.is_active = 0` and `users.is_active = 0`. Therefore:
* In-flight service-key calls using `X-Actor-User-Id: <deactivated user>` are immediately rejected with **403** on the very next request.
* A still-unexpired external OIDC JWT for that user is rejected with **403**.
* Even a native BY_RAG HS256 JWT issued for that local user is rejected with **403** (because `AuthStore::authenticate` also checks `users.is_active`).
* Re-sending `is_active: true` reactivates all three simultaneously. Sync endpoints authenticate the service key itself on entry, so a master key can still call `POST /api/tenant/sync/users` / `POST /api/tenant/sync/tenants` to reactivate a deactivated user or tenant even when passing their `X-Tenant-Id` header (normal protected routes such as `/api/me` stay blocked with 403 until reactivation).

---

## 5. Synchronization APIs

Base path: `/api/tenant/sync/*`. All four endpoints require **explicit** authentication — **never** accessible anonymously, even if `BYRAG_ALLOW_ANON=1`.

**Who can call them (`SyncCallerScope`):**
* **`X-Byrag-Tenant-Key` = master key** (`BYRAG_TENANT_PROJECTION_KEY`): full access to all external tenants. `internal_tenant_id` explicit overrides also require master key.
* **`X-Byrag-Tenant-Key` = per-tenant key** (from `BYRAG_TENANT_SERVICE_KEYS`): bound strictly to its own `external_tenant_id`. Omitting `external_tenant_id` defaults to its bound tenant; specifying a different `external_tenant_id` returns **403**.
* **`Authorization: Bearer <native BY_RAG JWT>`**: a native user may view/sync users only for external tenant projections whose `internal_tenant_id` equals that user's own `Principal.tenant_id`. Anonymous or external-OIDC JWTs without a native owner grant are rejected (403/401).

| Method & path | Purpose |
|---|---|
| `POST /api/tenant/sync/tenants` | Create/update an external tenant (or workspace) projection and ensure its `tenants` row exists. |
| `GET /api/tenant/sync/tenants` | List visible tenant projections (master sees all; per-tenant key sees only its bound tenant; native JWT sees projections in its own internal tenant). Optional query `?external_tenant_id=...`. |
| `POST /api/tenant/sync/users` | Bulk idempotent user sync (1..=500 items per call; >500 returns **422**). |
| `GET /api/tenant/sync/users?external_tenant_id=...&workspace_id=...` | List synced external users with `is_active`, `role`, `local_username`, `created_at`, `updated_at`. `external_tenant_id` optional for per-tenant keys. |

### 5.1 `POST /api/tenant/sync/tenants`

Request body:
```json
{
  "external_tenant_id": "acme-corp",
  "workspace_id": "engineering",
  "name": "Acme Corp",
  "workspace_isolation": "separate",
  "is_active": true
}
```
All fields except `external_tenant_id` are optional (`workspace_isolation` defaults to `BYRAG_TENANT_WORKSPACE_ISOLATION`).

Response (`200 OK`):
```json
{
  "external_tenant_id": "acme-corp",
  "workspace_id": "engineering",
  "external_workspace_id": "engineering",
  "internal_tenant_id": "acme-corp_2ae1dc93",
  "display_name": "Acme Corp",
  "workspace_isolation": "separate",
  "is_active": true,
  "created": true,
  "created_at": "2027-01-02T01:00:00+00:00",
  "updated_at": "2027-01-02T01:00:00+00:00"
}
```

Explicit shared-corpus override (master key only): set `workspace_isolation: "shared"` on a tenant-level projection (`workspace_id` omitted), or supply `"internal_tenant_id": "<existing-projected-internal-id>"` only when creating a mapping not already bound. Note that `internal_tenant_id` is immutable once a projection row exists, and can never point to `anonymous` or to a native non-projected tenant.

### 5.2 `POST /api/tenant/sync/users`

Request body:
```json
{
  "external_tenant_id": "acme-corp",
  "workspace_id": "engineering",
  "users": [
    { "external_user_id": "alice.chen@corp.com", "role": "member", "is_active": true, "name": "Alice Chen" },
    { "external_user_id": "zhang.san@corp.com", "role": "member", "is_active": true, "name": "张三" },
    { "external_user_id": "user.123", "role": "admin", "is_active": false }
  ]
}
```

* `external_user_id` required, non-blank, `<= 200` chars, no control/NUL characters.
* `is_active` optional (defaults to `true`).
* Maximum 500 users per batch (`> 500` → **422**; empty batch → **422**). Split larger populations into chunks of 500.

Response (`200 OK`):
```json
{
  "internal_tenant_id": "acme-corp_2ae1dc93",
  "created": 3,
  "updated": 0,
  "activated": 0,
  "deactivated": 1,
  "users": [
    { "external_user_id": "alice.chen@corp.com", "internal_tenant_id": "acme-corp_2ae1dc93", "is_active": true },
    { "external_user_id": "zhang.san@corp.com", "internal_tenant_id": "acme-corp_2ae1dc93", "is_active": true },
    { "external_user_id": "user.123", "internal_tenant_id": "acme-corp_2ae1dc93", "is_active": false }
  ]
}
```

### 5.3 `GET /api/tenant/sync/users`

Response (`200 OK`):
```json
{
  "external_tenant_id": "acme-corp",
  "internal_tenant_id": "acme-corp_2ae1dc93",
  "internal_tenant_ids": ["acme-corp_2ae1dc93"],
  "users": [
    {
      "external_user_id": "alice.chen@corp.com",
      "internal_tenant_id": "acme-corp_2ae1dc93",
      "local_username": "ext_9b3...<48 hex>",
      "is_active": true,
      "role": "member",
      "created_at": "2027-01-02T01:00:00+00:00",
      "updated_at": "2027-01-02T01:00:00+00:00"
    }
  ]
}
```

---

## 6. End-to-end `curl` examples

Export once (use environment variables, never hardcode production keys in scripts):
```bash
export BYRAG_URL="http://127.0.0.1:18000"
export PROJ_KEY="<your BYRAG_TENANT_PROJECTION_KEY>"
export ACME_KEY="<acme per-tenant key>"
```

### 6.1 Provision a tenant projection
```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/tenants" \
  -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "name": "Acme Corp"}'
```

### 6.2 Bulk user sync + deactivate / reactivate
```bash
# Bulk create/sync users (email IDs, dotted IDs all work)
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "external_tenant_id": "acme-corp",
        "users": [
          {"external_user_id": "alice.chen@corp.com", "role": "member", "is_active": true},
          {"external_user_id": "zhang.san@corp.com", "role": "member", "is_active": true},
          {"external_user_id": "user.123", "is_active": true}
        ]
      }'

# Deactivate zhang.san immediately
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "users": [{"external_user_id": "zhang.san@corp.com", "is_active": false}]}'

# Reactivate zhang.san
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "users": [{"external_user_id": "zhang.san@corp.com", "is_active": true}]}'
```

### 6.3 Build (ingest) documents via service-key projection
Use `/api/build` JSON body `{documents: [{name, text}], chunk_sizes, generate_questions, use_bm25}` or multipart upload. Note `/api/retrieve` uses `"question"` (NOT `"query"`), max `top_k` 20.
```bash
curl -sS -X POST "$BYRAG_URL/api/build" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "Content-Type: application/json" \
  -d '{
        "documents": [{"name": "architecture.md", "text": "Project CEDAR-Alpha ingestion quorum is 7 nodes on port 19443."}],
        "chunk_sizes": "500",
        "generate_questions": false,
        "use_bm25": true
      }'
```

### 6.4 Retrieve via service-key projection
```bash
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "X-Actor-User-Id: alice.chen@corp.com" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR ingestion quorum", "top_k": 5, "use_graph": false, "auto_route": false}'
```

### 6.5 Retrieve via external OIDC JWT
```bash
OIDC_JWT="<JWT issued by https://idp.example.com with aud=byrag-api and tenant_id=acme-corp>"
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "Authorization: Bearer $OIDC_JWT" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR ingestion quorum", "top_k": 5, "use_graph": false, "auto_route": false}'
```

### 6.6 Inspect current identity (`/api/me`)
```bash
curl -sS "$BYRAG_URL/api/me" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Actor-User-Id: alice.chen@corp.com"
```

---

## 7. Integration with `byrag-mcp` `context_pack` and `byrag-mem`

A parallel component in `byrag-mcp` exposes `context_pack` with built-in BY_RAG projection headers and an optional fanout to `byrag-rag` `/api/retrieve`. Configure both services with matching values:

| Component | Setting | What it sends / does |
|---|---|---|
| `byrag-mcp` | `BYRAG_MCP_RAG_PROJECTION_KEY` | Sets HTTP header `X-Byrag-Tenant-Key` on requests to `byrag-rag` (must equal `BYRAG_TENANT_PROJECTION_KEY` or that tenant's entry in `BYRAG_TENANT_SERVICE_KEYS` on `byrag-rag`). |
| `byrag-mcp` | `BYRAG_MCP_TENANT_ID` or tool argument `tenant_id` | Sets `X-Tenant-Id` on `byrag-rag` calls and the external tenant context on `byrag-mem` calls. |
| `byrag-mcp` / `context_pack` | Tool argument `workspace_id` / `actor_user_id` | When forwarded, set `X-Workspace-Id` and `X-Actor-User-Id` (AMF PR #7 fanout already sends `X-Byrag-Tenant-Key`, `X-Tenant-Id`, `X-Workspace-Id`, `X-Actor-User-Id` with body `{"question": q, "top_k": top_k}`). |

Because `byrag-mcp` passes the **same external `tenant_id`** to `byrag-mem` and to `byrag-rag`'s `X-Tenant-Id`, the external software's tenant namespace stays consistent across private memory (`byrag-mem`) and document/graph RAG (`byrag-rag`). Inside `byrag-rag`, that external tenant id is deterministically projected to an `internal_tenant_id` validated by `validate_tenant_id`.

> **User-level private memory note:** `X-Actor-User-Id` should always be passed for calls where user-level memory ownership matters. Without `X-Actor-User-Id`, `byrag-rag` runs as a tenant-level `svc_<hash>` principal (ideal for shared document corpora, not user-personal private memory partitioning).

---

## 8. Security rules & threat model

1. **`X-Tenant-Id` is NEVER trusted alone.** A request carrying `X-Tenant-Id` without a valid `X-Byrag-Tenant-Key` or `Authorization: Bearer` receives **401**, even when `BYRAG_ALLOW_ANON=1`.
2. **Fail-closed on any presented credential.** If `Authorization` is present but invalid (expired JWT, bad signature, non-Bearer scheme), the request is rejected (`401`/`403`) and never falls back to `X-Byrag-Tenant-Key` or anonymous access. A valid inactive native user (`users.is_active=0`) is never overridden by another header.
3. **Per-tenant keys are bound.** A key from `BYRAG_TENANT_SERVICE_KEYS["A"]` used with `X-Tenant-Id: B` returns **403**, never projects `B`. Key comparison uses constant-time byte comparison.
4. **External OIDC forbids HMAC algorithms.** Only `RS256`, `RS384`, `RS512`, `ES256`, `ES384`, and `EdDSA` are accepted. `HS256`/`HS384`/`HS512`, `none`, and `oct` (`kty=oct`) JWKs are rejected **before** any JWKS fetch, preventing RSA-public-key-as-HMAC-secret algorithm confusion attacks. `iss`, `aud`, `exp` are all required and verified (`exp`, `iss`, `aud` in `required_spec_claims`), with `nbf` checked when present and `leeway_secs` bounded.
5. **`auth.db` schema changes are purely additive.** `tenant_projections` and `external_user_mappings` use `CREATE TABLE IF NOT EXISTS` and idempotent `PRAGMA table_info` column checks inside the existing `AUTH_DB_PATH` SQLite database (WAL mode, `busy_timeout`). Existing tenants and users are untouched.
6. **Native BY_RAG registration/login unchanged.** `POST /api/auth/register` and `/api/auth/token` work as before. Native `tenants` (random UUID hex) are never auto-claimed by projection.
7. **Secrets never leak.** Keys use the `Secret` redacted wrapper (`<redacted>` in `Debug`), are excluded from `/api/health`, and password hashes are never serialized. Sync error responses use `ApiError` client-safe messages.
8. **Known pre-existing scope note (out of scope of this feature, unchanged contract):** `POST /api/tenant/users` in `http_compat.rs` adds a native password user to `principal.tenant_id` without an admin role check. Under tenant projection, `principal.tenant_id` is the projected internal tenant, so it stays scoped to that projected tenant — but a caller with a service key for a tenant can create native password users inside that tenant via that legacy endpoint. Do not expose untrusted per-tenant service keys without that in mind, or restrict `POST /api/tenant/users` at your reverse proxy if you do not want local accounts created.
