# Enterprise Tenant Projection & User Sync

[简体中文](TENANT_PROJECTION_AND_SYNC.zh-CN.md) | English

> **End-to-end guide:** see the [Enterprise Account Integration Guide](ENTERPRISE_ACCOUNT_INTEGRATION.md) ([中文](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)) for choosing between native accounts, tenant projection, and explicit corpus binding, plus SOPs, AMF fanout, MCP `context_pack`, and security best practices.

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
  - The **only** exception to "never claim a native tenant id" is an explicit, authorized **corpus binding** (`binding_kind` = `master` or `invite`) created by the platform master key or via a native tenant invite code — see [Section 9](#9-explicit-corpus-binding-feature-a--feature-b). Auto-projection and `/api/tenant/sync/*` never gain that ability.

### 4.2 Workspace isolation semantics

| Mode | Behavior | Use case |
|---|---|---|
| `separate` (**default**) | Each `(external_tenant_id, workspace_id)` pair resolves to a distinct `internal_tenant_id`. Workspace `w2` cannot read documents, retrieval results, or graph nodes uploaded under workspace `w1` (unless explicitly mapped to the same corpus by admin provisioning). Omitting `workspace_id` uses the tenant-level workspace key `''`. | Multi-workspace enterprises where each team/workspace must have isolated knowledge bases by default. |
| `shared` | All workspaces of an external tenant share the tenant-level mapping (`external_workspace_id = ''` in `tenant_projections`) and the same `internal_tenant_id`. | One company-wide shared document knowledge base across all workspaces. |

**Explicit bindings override workspace mode completely.** When `(external_tenant_id, '')` has `binding_kind IS NOT NULL` (an explicit master or invite binding), `resolve_tenant` returns that tenant-level row **first** for *every* `workspace_id` — even in `separate` mode, and even if per-workspace auto rows were created before binding (see [Section 9.5](#95-workspace-resolution-shadowing-and-unbinding-safety)).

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
2. For non-blank `external_user_id`, **`external_user_global_status` (when a row exists) `is_active == 1`** for `(external_tenant_id, external_user_id)` — else **HTTP 403 `Inactive user`** across **all** workspaces (including brand-new JIT workspaces; populated when `/api/tenant/sync/users` is called **without** `workspace_id`).
3. `external_user_mappings.is_active == 1` for `(internal_tenant_id, external_user_id)` — else **HTTP 403 `Inactive user`**.
4. `users.is_active == 1` for the resolved `local_username` — else **HTTP 403**.

Setting `is_active: false` via `/api/tenant/sync/users` updates **both** `external_user_mappings.is_active = 0` and `users.is_active = 0`. Therefore:
* In-flight service-key calls using `X-Actor-User-Id: <deactivated user>` are immediately rejected with **403** on the very next request.
* A still-unexpired external OIDC JWT for that user is rejected with **403**.
* Even a native BY_RAG HS256 JWT issued for that local user is rejected with **403** (because `AuthStore::authenticate` also checks `users.is_active`).
* Re-sending `is_active: true` reactivates all three simultaneously. Sync endpoints authenticate the service key itself on entry, so a master key can still call `POST /api/tenant/sync/users` / `POST /api/tenant/sync/tenants` to reactivate a deactivated user or tenant even when passing their `X-Tenant-Id` header (normal protected routes such as `/api/me` stay blocked with 403 until reactivation).

> **Deactivation contract — read this before production rollout:**
> `byrag-rag` enforces `is_active` **only** in its own SQLite tables (`tenant_projections`, `external_user_mappings`, `users`) on each request. Disabling a user in an *external* IAM's own database — Agent-MemoryForge (AMF), Okta, Entra ID, Keycloak, or a custom ERP — **does NOT automatically update `byrag-rag`** unless the identity source or gateway actively tells `byrag-rag`:
>
> 1. **Push deactivation to BY_RAG (recommended, authoritative):** call `POST /api/tenant/sync/users` with `is_active: false`. Once written, every subsequent request for that user is rejected with `403` — `/api/retrieve`, `/api/query`, `/api/me`, `context_pack` with `include_documents: true`, **and** `context_pack` with `include_documents: false` (which runs the `GET /api/me` authorization probe under projection auth; `401`/`403` there fails closed with zero memories). Exact payload:
>    ```bash
>    curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
>      -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
>      -H "Content-Type: application/json" \
>      -d '{
>            "external_tenant_id": "acme-corp",
>            "users": [
>              {"external_user_id": "zhang.san@corp.com", "is_active": false}
>            ]
>          }'
>    ```
>    (`workspace_id` is optional — for a bound tenant all users live inside the same bound `internal_tenant_id = N`, so sync without `workspace_id` writes directly to `(N, external_user_id)`.)
> 2. **Offboard an entire external tenant:** `POST /api/tenant/sync/tenants` with `{"external_tenant_id": "acme-corp", "is_active": false}` → `403 Projected tenant is deactivated` on all workspaces (including bound corpora).
> 3. **Gateway-enforced IAM check for Bearer JWT callers:** `byrag-rag` does **not** call back to AMF/Okta on every Bearer request. External OIDC JWTs are checked locally against JWKS signature + `exp` + BY_RAG `is_active` (so OIDC users only lose access when `exp` passes **unless** `is_active: false` is synced). Bearer JWTs verified by `byrag-mcp` also have a **20-second `/api/me` cache** inside `byrag-mcp` — so after syncing `is_active: false`, allow up to 20s for cached MCP Bearer sessions to expire, or front `byrag-rag` with an authenticating gateway that re-checks IAM session status in real time.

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
| `POST /api/tenant/sync/users` | Bulk idempotent user sync (1..=500 items per call; >500 returns **422**). **Omitting `workspace_id` applies tenant-wide across all existing and future workspaces**; setting `workspace_id` limits changes to that one workspace (unless a tenant-wide `is_active=false` ban exists — see §5.2). |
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

#### Tenant-wide vs per-workspace semantics (`workspace_id` omitted vs present)

Under the default `BYRAG_TENANT_WORKSPACE_ISOLATION=separate`, a single external user can hold `external_user_mappings` rows in **multiple workspaces** — e.g. `u_leave@corp.com` has separate rows in `(T, "eng")` and `(T, "finance")` (AMF docs fanout always sends `X-Workspace-Id` from the caller's workspace).

* **Omit `workspace_id` (or pass `""` / whitespace) → TENANT-WIDE user sync (recommended for HR / IAM offboarding):**
  - Writes `external_user_global_status` for every `(external_tenant_id, external_user_id)` in the batch with the requested `is_active` and `updated_at`:
    ```sql
    CREATE TABLE IF NOT EXISTS external_user_global_status (
      external_tenant_id TEXT NOT NULL,
      external_user_id   TEXT NOT NULL,
      is_active          INTEGER NOT NULL,
      updated_at         TEXT NOT NULL,
      PRIMARY KEY (external_tenant_id, external_user_id)
    );
    ```
  - Syncs/upserts the canonical tenant-level mapping as before (so `created`/`updated`/`activated`/`deactivated` counts are computed on the canonical row **exactly as before** — workspace copies are **not** double-counted).
  - **Propagates `is_active` to ALL existing per-workspace mappings** for that `external_tenant_id` (updating `external_user_mappings.is_active` and matching `users.is_active` for `derive_local_username(internal_tenant_id, euid)` across every `internal_tenant_id` in `tenant_projections` for that external tenant).
  - `principal_for_external_user` also checks `external_user_global_status` **after** `projection.is_active` on every projected/OIDC request: if a row with `is_active = 0` exists, it immediately returns `403 "Inactive user"` — **even in a brand-new `X-Workspace-Id` that never existed before** (closing the JIT new-workspace bypass!).
  - Sending `is_active: true` without `workspace_id` symmetrically sets `external_user_global_status.is_active = 1` and reactivates all existing per-workspace mappings, so users work again in every workspace.
  - HTTP response adds one additive boolean field `"propagated_tenant_wide": true` (all existing fields and counts unchanged).
* **Specify non-blank `workspace_id` → single-workspace sync (unchanged legacy behavior):**
  - Only touches the mapping row for that workspace's `internal_tenant_id` and **does NOT write `external_user_global_status`** (so a per-workspace admin action never wipes out global status).
  - **Global ban still vetoes:** if a prior tenant-wide `is_active: false` set `external_user_global_status.is_active = 0`, a single-workspace `is_active: true` updates that workspace's row but requests remain `403` until a tenant-wide `is_active: true` (omitting `workspace_id`) clears the ban. Clear rule: global `false` always vetoes; only global `true` clears it.
  - HTTP response has `"propagated_tenant_wide": false`.
* **`GET /api/tenant/sync/users` effective status:** when `external_user_global_status.is_active = 0` for `(external_tenant_id, external_user_id)`, listed user entries show `is_active: false` even if a stale per-workspace row differs.

Response (`200 OK`) for a workspace-scoped request (`"propagated_tenant_wide": false`; omitting `workspace_id` returns `true`):
```json
{
  "internal_tenant_id": "acme-corp_2ae1dc93",
  "created": 3,
  "updated": 0,
  "activated": 0,
  "deactivated": 1,
  "propagated_tenant_wide": false,
  "users": [
    { "external_user_id": "alice.chen@corp.com", "internal_tenant_id": "acme-corp_2ae1dc93", "is_active": true },
    { "external_user_id": "zhang.san@corp.com", "internal_tenant_id": "acme-corp_2ae1dc93", "is_active": true },
    { "external_user_id": "user.123", "internal_tenant_id": "acme-corp_2ae1dc93", "is_active": false }
  ]
}
```

**Recommended enterprise HR offboarding (cross-workspace safe):**
```bash
# Disable zhang.san in ALL workspaces — existing ("eng", "finance") AND future brand-new ones
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "users": [{"external_user_id": "zhang.san@corp.com", "is_active": false}]}'
```
This is also the default behavior of **AMF PR #8's admin `disable` / `sync-users` bridge** when `workspace_id` is omitted in its disable body — deactivation now reliably blocks that user in every workspace, on bound corpora, and in future JIT workspaces.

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
8. **Projected identities manage users exclusively via `/api/tenant/sync/users`.** `POST /api/tenant/users` returns **403** for projected credentials (both `X-Byrag-Tenant-Key` service keys and external OIDC JWTs) so deactivation (user- or tenant-level) cannot be bypassed via standalone local password accounts; native BY_RAG JWT callers keep the unchanged 201 behavior.

---

## 9. Explicit Corpus Binding (Feature A & Feature B)

### 9.1 Why explicit binding exists (and why auto-projection never changes)

By default, a native BY_RAG user registers via `POST /api/auth/register` and gets a random 32-hex `internal_tenant_id` (UUID without dashes) in `tenants`, and builds a document corpus under that id. Meanwhile an external enterprise system (AMF tenant `acme-corp`, Entra ID tenant GUID, SaaS tenant slug) arrives via projection (`X-Tenant-Id: acme-corp`).

Automatic projection **deliberately refuses** to map `acme-corp` onto that native UUID tenant:
- `derive_internal_tenant_id` maps clean external ids verbatim only when free; if the derived id already exists in `tenants` as a native non-projected tenant (or is already used by another projection), auto-allocation picks a `<clean_prefix>_<hash8>` id instead (`internal_id_taken`).
- `POST /api/tenant/sync/tenants` with an `internal_tenant_id` override also rejects any id that already exists in `tenants` (`"internal_tenant_id belongs to an existing non-projected tenant."`), and makes `internal_tenant_id` immutable once set.

**That security default is unchanged.** It prevents any external caller from guessing a native corpus id (or matching a clean string) and silently landing on someone else's documents. To attach an external tenant identity to an **already-existing native corpus `N`**, use one of two **explicit, authorized** binding mechanisms:

| Feature | Who authorizes | How it works | Use case |
|---|---|---|---|
| **Feature A — Master-key binding** | Holder of `BYRAG_TENANT_PROJECTION_KEY` (`ServiceKeyScope::Master` only) | `POST /api/tenant/bindings` binds `external_tenant_id` → existing native `internal_tenant_id` | Platform operator / enterprise IAM admin attaches `acme-corp` to an existing BY_RAG corpus |
| **Feature B — Native invite-code self-service binding** | Native BY_RAG user of corpus `N` creates a one-time invite code; external tenant redeems it | `POST /api/tenant/bindings/invites` (native JWT) → `POST /api/tenant/bindings/redeem` | BY_RAG corpus owner grants an external tenant access **without sharing the platform master key** |

**No new environment variables are required.** Both features work purely at runtime via `auth.db` and existing credentials.

### 9.2 Storage & audit model

Idempotent, additive schema changes inside the existing `AUTH_DB_PATH` SQLite database (`PRAGMA table_info` + `ALTER TABLE ADD COLUMN`):

- `tenant_projections` gains two nullable columns:
  - `binding_kind TEXT` — `'master'` or `'invite'` for explicitly bound rows, `NULL` for ordinary auto/sync projection rows. Existing rows keep `NULL` (zero behavior change on upgrade).
  - `bound_by TEXT` — audit label: `'platform_master_key'` for master-key bindings, or the native `username` that created the redeemed invite.
- New table `tenant_binding_invites`:
  ```sql
  CREATE TABLE IF NOT EXISTS tenant_binding_invites (
    id                           INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash                   TEXT NOT NULL UNIQUE,
    internal_tenant_id           TEXT NOT NULL,
    external_tenant_id           TEXT,
    created_by                   TEXT NOT NULL,
    expires_at                   INTEGER NOT NULL,   -- unix seconds
    redeemed_at                  INTEGER,            -- unix seconds
    redeemed_by_external_tenant  TEXT,
    revoked                      INTEGER NOT NULL DEFAULT 0,
    created_at                   TEXT NOT NULL       -- RFC 3339
  );
  ```

A binding is always stored on the **tenant-level row** `(external_tenant_id = T, external_workspace_id = '')` with `workspace_isolation = 'shared'`, `is_active = 1`, and `binding_kind` set. If an ordinary unbound row `(T, '')` already existed (for example from a prior auto-projection), it is **updated in place** (preserving its `created_at`) rather than duplicated.

### 9.3 Feature A — Master-key binding API

All Feature A endpoints require the **platform master key** in `X-Byrag-Tenant-Key` (`BYRAG_TENANT_PROJECTION_KEY`), verified directly by constant-time byte comparison against `state.config.projection.master_key`.

**They NEVER accept:** per-tenant keys from `BYRAG_TENANT_SERVICE_KEYS` (→ `403`), native BY_RAG JWTs (→ `403`), or external OIDC JWTs (→ `403`). Missing credentials → `401` (even with `BYRAG_ALLOW_ANON=1`). On binding routes a service key is authenticated without requiring `X-Tenant-Id`, so master management calls need only `X-Byrag-Tenant-Key` (adding `X-Tenant-Id` is also fine).

| Method & Path | Auth | Purpose | Success |
|---|---|---|---|
| `POST /api/tenant/bindings` | Master key only | Bind `external_tenant_id` to an **existing** native `internal_tenant_id` covering all workspaces. Optional `workspace_id` in body is accepted for forward compatibility; binding is tenant-level across all workspaces. | `201 Created` when new (`"created": true`), `200 OK` when re-affirming (`"created": false`) |
| `GET /api/tenant/bindings` | Master key only | List all explicit bindings (`binding_kind IS NOT NULL`) joined with `tenants.name`. Never returns secrets. | `200 OK` |
| `POST /api/tenant/bindings/unbind` | Master key **or** native BY_RAG JWT | Body `{"external_tenant_id": "..."}`. Master key can unbind **any** binding (`master` or `invite`). A native JWT can unbind **only** `invite` bindings on its **own** `internal_tenant_id` (otherwise `403`). | `200 OK` (`{"bound": false, "unbound": true, ...}`); `404` if not bound |
| `DELETE /api/tenant/bindings?external_tenant_id=...` | Master key only | Same as unbind for master key, convenient for REST clients. | `200 OK`; `404` if not bound |

**`POST /api/tenant/bindings` request body:**
```json
{
  "external_tenant_id": "acme-corp",
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432"
}
```

**Response (`201` on create, `200` on idempotent repeat):**
```json
{
  "external_tenant_id": "acme-corp",
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432",
  "binding_kind": "master",
  "bound": true,
  "created": true,
  "is_active": true
}
```

**Validation & errors on `POST /api/tenant/bindings`:**
- Target `internal_tenant_id` **must already exist in `tenants`** (`SELECT 1 FROM tenants WHERE id = ?`). If it does not exist → **`404`** (`"Target internal_tenant_id does not exist in tenants."`). Binding never creates a fake native tenant — use `/api/auth/register` or `/api/tenant/sync/tenants` for new tenants.
- `external_tenant_id` invalid / blank / >200 chars / control chars → `400` (or `422` from JSON schema).
- **One native corpus ↔ at most ONE external tenant binding:** if `internal_tenant_id = N` is already bound to a *different* `external_tenant_id` (by either master or invite), binding fails with **`409 Conflict`**:
  `"internal_tenant_id is already bound to external tenant '<existing-ext>'."`
  Unbind the first external tenant before binding a second one. (The `tenant_projections` UNIQUE index on `internal_tenant_id` also prevents collisions with ordinary projections.)
- Re-binding the **same** `external_tenant_id` to a *different* existing native corpus `N2` moves that external tenant to `N2` (releasing its previous binding on the old corpus).

**`GET /api/tenant/bindings` response:**
```json
{
  "bindings": [
    {
      "external_tenant_id": "acme-corp",
      "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432",
      "binding_kind": "master",
      "bound_by": "platform_master_key",
      "is_active": true,
      "tenant_name": "Native Corpus Owner Tenant",
      "created_at": "2027-01-02T03:00:00+00:00",
      "updated_at": "2027-01-02T03:00:00+00:00"
    }
  ]
}
```

**Example — bind `acme-corp` to existing corpus `N` with `curl`:**
```bash
export BYRAG_URL="http://127.0.0.1:18000"
export MASTER_PROJ_KEY="<your BYRAG_TENANT_PROJECTION_KEY>"

# 1. Bind external tenant 'acme-corp' to existing native corpus N
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432"}'

# 2. List active bindings
curl -sS "$BYRAG_URL/api/tenant/bindings" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY"

# 3. Call /api/retrieve as acme-corp with ANY workspace (or none) -> reads corpus N!
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "X-Actor-User-Id: alice@acme.example" \
  -H "Content-Type: application/json" \
  -d '{"question": "ingestion quorum", "top_k": 5, "use_bm25": true, "auto_route": false}'

# 4. Unbind (native corpus N and its documents are NOT deleted!)
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp"}'
```

### 9.4 Feature B — Native one-time invite-code self-service binding

Use case: the owner of an existing BY_RAG native corpus `N` (logged in with a normal BY_RAG username/password JWT) wants to let an external IAM/AMF tenant `T` attach to `N` **without possessing the platform master key** and **without publicly broadcasting `N`**.

**Who can create / list / revoke invites:** **native BY_RAG JWT only** (`Authorization: Bearer <native JWT>`):
- `ProjectionAuth` callers (service keys, external OIDC JWTs) → **`403`**.
- Unauthenticated / anonymous requests → **`401`** (never allowed even with `BYRAG_ALLOW_ANON=1`).
- Inactive native users (`users.is_active = 0`) → `403` (or `401` at JWT validation).
- Just like `POST /api/tenant/users`, any **active native member of tenant `N`** can create an invite for corpus `N` (`users` has no role column; `BYRAG_ADMIN_USERS` governs only legacy graph migration and is intentionally not overloaded here).

| Method & Path | Auth | Purpose | Success / Errors |
|---|---|---|---|
| `POST /api/tenant/bindings/invites` | Native BY_RAG JWT | Create a one-time invite for caller's corpus. Body (all optional): `{"expires_in_secs": 1800, "external_tenant_id": "optional-restriction"}` | `201` returns plaintext `invite_token` **once** |
| `GET /api/tenant/bindings/invites` | Native BY_RAG JWT | List invites for caller's `internal_tenant_id` — metadata only (`id`, `internal_tenant_id`, `external_tenant_id`, `created_by`, `expires_at`, `redeemed_at`, `redeemed_by_external_tenant`, `revoked`, `created_at`). **Never** returns `token_hash` or plaintext. | `200` |
| `POST /api/tenant/bindings/invites/revoke` | Native BY_RAG JWT | Body `{"id": <int>}` — sets `revoked = 1` **only if** `internal_tenant_id == principal.tenant_id`. Another tenant's invite id → **`404`** (never touched). | `200` (metadata with `"revoked": true`); `404` |
| `POST /api/tenant/bindings/redeem` | See redeem auth rules below | Redeem token for `external_tenant_id`. Atomically binds `(external_tenant_id, '')` → invite's native corpus and marks `redeemed_at`. | `200` |

**Invite token properties:**
- Format: `byrag_inv_` + **64 lowercase hex characters** (32 bytes = **256 bits** of CSPRNG entropy from `rand::rng().random::<[u8; 32]>()`). Total length 74 characters.
- **Hash-only storage:** SQLite stores **only** `SHA-256(token)` hex digest (`token_hash`). Plaintext is returned **only** in the `POST /api/tenant/bindings/invites` response and is **never written to the database or logs**. If lost, revoke by `id` and create a new invite.
- **Expiry (`expires_in_secs`):**
  - Omitted → default **`1800` seconds (30 minutes)**.
  - Clamped to **`60..=86400`** seconds (1 minute to 24 hours). Values like `10` or `0` clamp to `60`; values above `86400` clamp to `86400` (negative values also clamp to `60`).
  - Expired (`expires_at <= now_unix`) → redeem fails with **`400`**.
- **Single-use:** redeem sets `redeemed_at` and `redeemed_by_external_tenant` inside **one atomic SQLite transaction** (compare-and-swap `WHERE redeemed_at IS NULL AND revoked = 0 AND expires_at > now`). Concurrent redemptions of the same token serialize on the SQLite writer lock so **exactly one** succeeds; every subsequent redeem (even for the same external tenant) fails with **`400`**.

**`POST /api/tenant/bindings/invites` → `201 Created` response:**
```json
{
  "invite_token": "byrag_inv_9f8c0000000000000000000000000000000000000000000000000000000000ab",
  "expires_at": 1767358800,
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432",
  "external_tenant_id": "partner-corp"
}
```
*(The example `invite_token` above is an illustrative format placeholder, not a real token.)*

**`POST /api/tenant/bindings/redeem` request & response:**
```json
{
  "invite_token": "byrag_inv_<64-hex-chars>",
  "external_tenant_id": "partner-corp"
}
```
`200 OK` response:
```json
{
  "external_tenant_id": "partner-corp",
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432",
  "binding_kind": "invite",
  "bound": true,
  "is_active": true
}
```

**Redeem authentication rules (`POST /api/tenant/bindings/redeem`):**
Allowed caller credentials for redeeming on behalf of `external_tenant_id`:
1. **Platform master key** (`X-Byrag-Tenant-Key` == `BYRAG_TENANT_PROJECTION_KEY`) → may redeem for any `external_tenant_id`.
2. **Per-tenant service key** (`X-Byrag-Tenant-Key` from `BYRAG_TENANT_SERVICE_KEYS`) → **only** if its bound tenant equals body `external_tenant_id` (mismatch → `403`). Note `X-Tenant-Id` header is not required on redeem because `external_tenant_id` is in the JSON body.
3. **External OIDC JWT** (`Authorization: Bearer <OIDC JWT>` verified via JWKS) → **only** if the token's resolved external tenant claim equals body `external_tenant_id` (mismatch → `403`).
4. **No projection master key configured on server (`BYRAG_TENANT_PROJECTION_KEY` unset/empty):** if no `Authorization` or `X-Byrag-Tenant-Key` header is sent, redeem is allowed with **only** `{"invite_token", "external_tenant_id"}` in the body — **possession of the unexpired, unused 256-bit secret is itself the capability token**. This lets self-hosted BY_RAG users who do not run service-key projection still redeem invites.
   - **Important:** when `BYRAG_TENANT_PROJECTION_KEY` **is configured** (non-empty), anonymous/token-only redeem is rejected with **`401`** — a valid projection credential (rule 1 or 2) is required. Per-tenant keys alone do not enable anonymous redeem.
5. **Native BY_RAG JWT** (`Authorization: Bearer <native JWT>`) → **`403`** (native user is the issuer side, never the redeemer).
6. Redeem attempts are **rate-limited** (`30` per minute per target `external_tenant_id`, in-process per server instance → `429` when exceeded; `DISABLE_RATE_LIMIT=1` disables rate limits in dev).

**Redeem error codes & consumption semantics (transactional):**

| Status | Condition | Is the invite consumed? |
|---|---|---|
| `404` | `token_hash` not found in `tenant_binding_invites` (includes malformed `byrag_inv_` tokens that were never issued) | N/A (never existed) |
| `403` | Invite has `external_tenant_id` restriction `"only-this-corp"` and body `external_tenant_id` is different (`"Invite is restricted to a specific external tenant."`) | **NO** — token stays valid for the right tenant |
| `400` | Invite `revoked = 1`, already redeemed (`redeemed_at IS NOT NULL`), or expired (`expires_at <= now`) — always `"Invite is invalid, expired, revoked, or already used."` | Already unusable / consumed by design (non-enumerating message) |
| `404` | Target `internal_tenant_id` no longer exists in `tenants` | NO (transaction rolls back) |
| `409` | Target native corpus `internal_tenant_id` is already bound to a **different** `external_tenant_id` (one-corpus-one-binding guard, or UNIQUE collision with another projection) | **NO** — invite is not consumed; after unbinding the conflicting binding, this invite can still be redeemed before expiry |
| `200` | Success — binding written, `redeemed_at` set | **YES** — single use enforced |

**End-to-end invite `curl` example:**
```bash
# --- Step 1: Native corpus owner creates a restricted invite (1800s TTL) ---
NATIVE_JWT=$(curl -sS -X POST "$BYRAG_URL/api/auth/token" \
  -H "Content-Type: application/json" \
  -d '{"username": "corpus_boss", "password": "<native-password>"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites" \
  -H "Authorization: Bearer $NATIVE_JWT" \
  -H "Content-Type: application/json" \
  -d '{"expires_in_secs": 1800, "external_tenant_id": "partner-corp"}'

# Optional: list / revoke invites as native owner
curl -sS "$BYRAG_URL/api/tenant/bindings/invites" -H "Authorization: Bearer $NATIVE_JWT"
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites/revoke" \
  -H "Authorization: Bearer $NATIVE_JWT" -H "Content-Type: application/json" -d '{"id": 1}'

# --- Step 2: External IAM admin redeems the invite ---
# With master projection key:
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/redeem" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"invite_token": "byrag_inv_<64-hex>", "external_tenant_id": "partner-corp"}'

# Or with partner-corp's own per-tenant service key (bound to partner-corp):
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/redeem" \
  -H "X-Byrag-Tenant-Key: $PARTNER_SERVICE_KEY" \
  -H "Content-Type: application/json" \
  -d '{"invite_token": "byrag_inv_<64-hex>", "external_tenant_id": "partner-corp"}'

# --- Step 3: Partner-corp now retrieves corpus N's documents ---
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $PARTNER_SERVICE_KEY" \
  -H "X-Tenant-Id: partner-corp" \
  -H "X-Workspace-Id: any-workspace" \
  -H "Content-Type: application/json" \
  -d '{"question": "your question", "top_k": 5, "auto_route": false}'
```

### 9.5 Workspace resolution, shadowing, and unbinding safety

`TenantProjectionStore::resolve_tenant(external_tenant_id, workspace_id)` checks rows **in this order**:

1. **Early explicit-binding check (highest priority):** load tenant-level row `(external_tenant_id, '')`. If it exists and `binding_kind IS NOT NULL`, **return it immediately** — regardless of `workspace_isolation` and regardless of the requested `workspace_id`.
   - This guarantees deterministic corpus resolution: an external tenant bound to native corpus `N` lands on `N` whether callers send `X-Workspace-Id: engineering`, `X-Workspace-Id: ws_default`, any arbitrary workspace, or no workspace header — even when `BYRAG_TENANT_WORKSPACE_ISOLATION=separate`.
   - **Shadowing protection:** during binding creation (both master and invite), any pre-existing ordinary `binding_kind IS NULL` per-workspace rows for `(external_tenant_id, <ws>)` (created earlier in `separate` mode before binding) are removed from `tenant_projections` and the early binding lookup also short-circuits them. Their old auto-allocated internal corpora on disk/Qdrant are **never deleted** (recoverable by an admin if ever needed).
   - Users still resolve per user *inside* `N`: `external_user_id` / `X-Actor-User-Id` maps via `external_user_mappings` to `local_username = ext_<hash>` inside `internal_tenant_id = N`. `byrag-rag` does not merge native password users with projected users; native users keep their native `users` rows, and projected users get their own `ext_*` user records inside tenant `N` — both reading the **same document corpus `N`**.
2. **Deactivation still wins on request:** if the bound row has `is_active = 0` (set via `POST /api/tenant/sync/tenants` with `is_active: false`), `resolve_tenant` returns it and `principal_for_external_user` immediately rejects with **`403 Projected tenant is deactivated`** for every workspace.
3. **Unbound rows (fallback):** if `(external_tenant_id, '')` has `binding_kind IS NULL` (ordinary projection) or after unbinding removes the bound row, resolution falls back to the exact pre-existing logic unchanged:
   - explicit per-workspace row `(ext_tenant, requested_ws)` first (unless tenant root is deactivated and no explicit ws row exists, in which case root `is_active=false` blocks);
   - canonical workspace row;
   - tenant-level shared row `(ext_tenant, '')` when `workspace_isolation = 'shared'`;
   - otherwise deterministic `allocate_internal_tenant_id` (which **still never** auto-claims native `tenants` IDs or another bound `internal_tenant_id`).

**Unbinding never destroys data:**
- `unbind` deletes **only** rows in `tenant_projections` matching `external_tenant_id = ? AND binding_kind IS NOT NULL`.
- It **never** touches `tenants`, `users`, `external_user_mappings`, `tenant_binding_invites` audit records, `<TENANT_DATA_ROOT>/<N>/corpus.sqlite`, Qdrant points, or Neo4j nodes.
- Native users of `N` continue to read and write their corpus immediately with their native JWTs.
- After unbinding, external `T` reverts to an isolated auto-allocated `internal_tenant_id` (≠ `N`) and can no longer read `N` (`/api/retrieve` on `T`'s fresh empty corpus returns `400 Missing required files: corpus metadata` until built, or no `N` documents).

### 9.6 Security rules summary for explicit binding

- Master-key binding verifies `X-Byrag-Tenant-Key` **directly** with constant-time byte comparison against `BYRAG_TENANT_PROJECTION_KEY`; native JWTs and per-tenant service keys are explicitly denied (`403`), and missing credentials are denied (`401`).
- Invite plaintext tokens are 256-bit random secrets, never logged, never stored (SHA-256 hash only), and never returned by `GET /api/tenant/bindings/invites`.
- Invite redeem runs in one atomic SQLite transaction with CAS on `redeemed_at`, guaranteeing single-use even under concurrent requests.
- One native corpus can be bound by **at most one external tenant** at a time (`409` otherwise), preventing two enterprises from accidentally sharing a corpus.
- Re-binding an `external_tenant_id` to a different native corpus moves that external tenant cleanly and removes its stale non-bound workspace rows from `tenant_projections` without deleting any corpus files.
