# Enterprise Account Integration & Tenant Federation Guide

English | [简体中文](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)

**Audience:** platform engineers, IAM architects, enterprise SaaS developers, and operators integrating **BY_RAG** (documents, hybrid retrieval, knowledge graph, and memory) with an existing account / tenant / identity system — **Agent-MemoryForge (AMF)**, Microsoft Entra ID (Azure AD), Okta, Keycloak, Auth0, an enterprise LDAP/OIDC IdP, or a custom ERP/SaaS control plane.

**Related references:**
- [Enterprise Tenant Projection & User Sync](TENANT_PROJECTION_AND_SYNC.md) — deep reference for service keys, OIDC providers, deterministic mapping, and explicit corpus binding (`/api/tenant/bindings*`, `/api/tenant/bindings/invites*`).
- [Full-Stack Deployment (English)](FULL_STACK_DEPLOYMENT.en.md) / [中文](FULL_STACK_DEPLOYMENT.md) — Docker Compose deployment, ports, and AMF docs fanout settings.
- [`byrag-mcp` README](../rust/byrag-mcp/README.md) — all 14 MCP tools, `context_pack` schema, and MCP HTTP auth.

---

## 1. Architecture & Identity Mapping

BY_RAG is composed of three services plus an MCP adapter:

| Component | Default port (local / compose host) | Responsibility | Identity consumed |
|---|---|---|---|
| **`byrag-rag`** (`byrag-rag-server`) | `18000` (compose) / `8000` (standalone default) | Document ingestion (`/api/build`), pure retrieval (`/api/retrieve`), LLM Q&A (`/api/query`), knowledge graph (`/graph/*`), native auth (`/api/auth/*`), tenant projection sync (`/api/tenant/sync/*`) and **explicit corpus binding** (`/api/tenant/bindings*`) | Native BY_RAG JWT (`Authorization: Bearer`), external OIDC JWT (JWKS), or service-key projection headers (`X-Byrag-Tenant-Key` + `X-Tenant-Id` + optional `X-Workspace-Id` / `X-Actor-User-Id`) |
| **`byrag-mem`** (`byrag-mem`) | `18010` (compose) / `8010` (standalone) | Agent memory service (`/v1/memory/*`): `preferences`, `semantic`, `stm` memory tiers with service-key auth, canonical JSON payloads, bitemporal/TTL filters, and per-owner private tiers (`preferences`/`stm`) | `x-agent-memory-service-key` service key + `tenant_id` / `workspace_id` / `actor_user_id` / `actor_role` envelope. **Never call it directly from end users or browsers.** |
| **`byrag-mcp`** (`byrag-mcp` stdio / `byrag-mcp-http`) | `18090` (compose, opt-in `--profile mcp`) / `8099` (container) | Model Context Protocol adapter exposing memory tools (`memory_*`), `context_pack`, and document/graph tools (`rag_build`, `rag_query`, `graph_*`) over stdio or Streamable HTTP (`POST /mcp`) | Per-request `Authorization: Bearer <byrag-rag JWT>` or `X-Byrag-Tenant-Key` + `X-Tenant-Id` (verified against `BYRAG_MCP_TENANT_SERVICE_KEYS` / `BYRAG_MCP_RAG_PROJECTION_KEY` via `byrag-rag` `/api/me`) |
| **`byrag-api` AMF fanout** (AMF side) | `18080` (AMF gateway) | AMF's own gateway can automatically fan out user queries to BY_RAG `POST /api/retrieve` alongside memory retrieval (`AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1`) | AMF's authenticated caller JWT `tenant_id` / `workspace_id` / `sub` propagated as `X-Tenant-Id` / `X-Workspace-Id` / `X-Actor-User-Id` + `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` |

### 1.1 End-to-end identity & data flow

```text
 External Identity & Tenant Sources
 ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐
 │ Agent-MemoryForge    │  │ Enterprise OIDC IdP  │  │ BY_RAG Native Users  │
 │ (AMF tenants/users)  │  │ Entra ID / Okta /    │  │ + Custom ERP / SaaS  │
 │  - JWT callers       │  │ Keycloak / Auth0     │  │   (password login,   │
 │  - AGENT_MEMORY_*    │  │  - RS256/ES256/EdDSA │  │   or own IAM key)    │
 │                      │  │  - tenant_id / tid   │  │  - /api/auth/*       │
 └──────────┬───────────┘  └──────────┬───────────┘  └──────────┬───────────┘
            │                         │                         │
            │ ① Service-key headers   │ ② Bearer OIDC JWT       │ ③ Native JWT
            │    X-Byrag-Tenant-Key   │    (JWKS verified)      │    Authorization: Bearer
            │    X-Tenant-Id          │                         │
            │    X-Workspace-Id       │                         │
            │    X-Actor-User-Id      │                         │
            ▼                         ▼                         ▼
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ Clients: BY_RAG Web UI │ Enterprise backend / SaaS │ Claude Code / Codex │ AMF  │
 └─────────────┬────────────────────────────────────────────┬───────────────────┘
               │ HTTPS                                      │ MCP (stdio or HTTP POST /mcp)
               │                                            ▼
               │                            ┌──────────────────────────────────────┐
               │                            │ byrag-mcp (14 tools)                 │
               │                            │  - context_pack (memory + docs fused)│
               │                            │  - memory_* (memory only, no LLM)    │
               │                            │  - rag_query / rag_build / graph_*   │
               │                            └───────────────┬──────────────┬───────┘
               │                                            │              │
               ▼                                            │ (memory)     │ (docs, Bearer or
 ┌──────────────────────────────────────────────────────────▼──────────────▼───────┐
 │ byrag-rag  (require_auth — single gate for every protected route)                │
 │                                                                                  │
 │   Credential resolution:                                                         │
 │     Bearer -> native HS256 JWT (users.is_active) OR OIDC JWKS (RS/ES/EdDSA only) │
 │     X-Byrag-Tenant-Key -> master OR BYRAG_TENANT_SERVICE_KEYS[ext_tenant]        │
 │   Result: Principal { username, tenant_id: internal_tenant_id }                  │
 │                                                                                  │
 │   Resolution to internal_tenant_id:                                              │
 │     A. Explicit binding exists at (ext_tenant, '')? -> return bound N immediately│
 │        (Feature A master-key bind OR Feature B invite-code bind; all workspaces) │
 │     B. Else deterministic auto-projection:                                       │
 │        workspace_isolation = separate -> per-(tenant, ws) internal id            │
 │        workspace_isolation = shared   -> tenant-level internal id                │
 │        Collision guard: NEVER auto-claims existing native `tenants` IDs!         │
 └──────────┬───────────────────────────────┬──────────────────────────────────────┘
            │                               │                  (byrag-mcp only)
            ▼                               ▼                               ▼
 ┌──────────────────────┐      ┌──────────────────────┐       ┌────────────────────────┐
 │ Per-tenant SQLite    │      │ Qdrant vector store  │       │ byrag-mem              │
 │ FTS5 corpus          │      │ byrag_documents /    │       │ (/v1/memory/retrieve)  │
 │ corpus.sqlite        │      │ byrag_questions      │       │ tenant_id shared with  │
 │ (BM25, metadata)     │      │ (filter tenant_id=N) │       │ memory namespace       │
 │ + Neo4j graph        │      │                      │       │ actor_role="user"      │
 └──────────────────────┘      └──────────────────────┘       └────────────────────────┘
```

### 1.2 Two distinct keys of isolation — never confuse them

1. **Document & graph corpus (`internal_tenant_id` in `byrag-rag`):** SQLite FTS5 corpus `<TENANT_DATA_ROOT>/<internal_tenant_id>/corpus.sqlite`, Qdrant payload `tenant_id == internal_tenant_id`, and Neo4j node scoping all key on the **resolved internal `tenant_id`**.
   - Native BY_RAG accounts get a random 32-hex UUID `internal_tenant_id` (`tenants.id`).
   - Projected external tenants normally get a deterministic `internal_tenant_id` derived from `(external_tenant_id, workspace_id)` (subject to `separate` vs `shared` and collision guards).
   - With **explicit corpus binding** (Feature A or B), `(external_tenant_id, '')` maps directly to your **chosen existing native `internal_tenant_id = N`** across **all** workspaces.
2. **External user identity inside a corpus (`Principal.username`):** within that internal tenant `N`, each distinct `external_user_id` maps to `local_username = ext_<48 hex>` (`external_user_mappings` + `users`), with its own `is_active` flag. Native password users keep their own usernames; projected users get `ext_*` usernames. They share corpus `N` (documents & graphs in `N` are tenant-scoped), but `byrag-mem` private memory tiers (`preferences`/`stm`/`wm`) are owner-scoped per user (see [§6.4](#64-memory-tiers-private-vs-shared)).

---

## 2. Three Integration Patterns Compared

| Dimension | Pattern 1 — BY_RAG Native Self-Built Accounts | Pattern 2 — External Tenant/User Projection | Pattern 3 — Bind External Tenant to Existing BY_RAG Corpus |
|---|---|---|---|
| **Who owns the user password / login** | BY_RAG (`users` + bcrypt) | External system (AMF / OIDC IdP / IAM); BY_RAG stores random unusable password hashes for `ext_*` users | Native users keep BY_RAG passwords; external users stay in external IAM |
| **What credential the caller presents** | `Authorization: Bearer <BY_RAG native JWT>` | `X-Byrag-Tenant-Key` + `X-Tenant-Id` (+ `X-Workspace-Id`, `X-Actor-User-Id`) **or** `Authorization: Bearer <OIDC JWT>` | External callers use Pattern 2 credentials; authorization to attach comes from Feature A (master key) or Feature B (invite code) |
| **Resulting `internal_tenant_id`** | Random 32-hex UUID per registered tenant (`tenants.id`) | Derived (`acme` or `<prefix>_<hash8>`) per `(tenant, ws)` or per tenant in `shared` mode | **The existing native corpus ID `N`** you choose (any valid existing `tenants.id`) |
| **Reads an existing native corpus `N`?** | Yes, natively (members of `N` via JWT) | **No** — collision guard blocks auto-claiming native `tenants` IDs | **Yes — this is its exact purpose** (external tenant `T` reads native corpus `N` directly, no re-ingestion) |
| **Workspace isolation (`separate`/`shared`)** | Not applicable (tenant = `tenants.id`) | Respected for unbound projections | Bound tenant ignores `separate` and covers **all workspaces** deterministically |
| **User deactivation model** | Set `users.is_active = 0` (native admin/DB) | Push `is_active: false` via `/api/tenant/sync/users` (or tenant-level `is_active: false` via `/api/tenant/sync/tenants`) | Both: native users via `users.is_active`, projected users/tenants via `/api/tenant/sync/*` (bound mapping deactivation blocks all workspaces) |
| **Best when…** | Building a standalone app on BY_RAG accounts, or seeding the initial corpus `N` that you later expose externally | You have your own tenant/user directory and want isolated or per-company shared knowledge bases created/ingested by tenants | A BY_RAG tenant already built valuable documents in corpus `N`, and you want an external IAM/AMF tenant `T` (or many workspaces of `T`) to search **that exact corpus** |

**They compose.** A common production deployment combines all three:
1. Seed your authoritative knowledge base once as native tenant `N` (Pattern 1).
2. Bind external enterprise tenants to `N` via master key or invite codes (Pattern 3) — or let new tenants auto-project into their own isolated corpora (Pattern 2).

---

## 3. Pattern 1 — BY_RAG Native Self-Built Accounts

### 3.1 Register, log in, inspect identity

```bash
export BYRAG_URL="http://127.0.0.1:18000"

# 1. Register — creates a NEW native tenant (random 32-hex UUID) + first user in it.
#    Client-supplied tenant_id is ignored. Response is 201 Created with UserPublic.
curl -sS -X POST "$BYRAG_URL/api/auth/register" \
  -H "Content-Type: application/json" \
  -d '{"username": "boss", "password": "Passw0rd_Strong!", "tenant_name": "ACME Research KB"}'

# 2. Obtain JWT (also accepts application/x-www-form-urlencoded username/password fields).
curl -sS -X POST "$BYRAG_URL/api/auth/token" \
  -H "Content-Type: application/json" \
  -d '{"username": "boss", "password": "Passw0rd_Strong!"}'
# -> {"access_token":"<HS256 JWT>","token_type":"bearer"}

export JWT="<access_token>"

# 3. Inspect identity: {"id":..., "username":"boss", "tenant_id":"<32-hex N>", "is_active":true}
curl -sS "$BYRAG_URL/api/me" -H "Authorization: Bearer $JWT"
```

Notes:
- Password policy (`validate_password`): at least **8 characters**, containing at least one **ASCII uppercase** letter, one **ASCII lowercase** letter, and one **digit** (bcrypt input truncated at 72 bytes on a character boundary). Usernames match `^[A-Za-z0-9_.@+-]{3,64}$`.
- JWTs are HS256 signed with `AUTH_SECRET_KEY` / `BYRAG_AUTH_SECRET_KEY`. `AuthStore::authenticate` **ignores any `tenant_id` claim in the JWT payload** and always reads `tenant_id` fresh from the `users` DB row, checking `is_active` on every request.

### 3.2 Add members to the same native tenant

Any active native member of tenant `N` can add another local password user **into their own tenant `N`** (`tenant_id` never comes from the body):

```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/users" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{"username": "teammate", "password": "Passw0rd_Team1!"}'
# -> 201 Created: {"id":...,"username":"teammate","tenant_id":"<N>","is_active":true}

# List native members of N:
curl -sS "$BYRAG_URL/api/tenant/users" -H "Authorization: Bearer $JWT"
```

> **Important:** `POST /api/tenant/users` returns **`403`** for **projected credentials** (`X-Byrag-Tenant-Key` service keys and external OIDC JWTs, both carry `ProjectionAuth`). This prevents projected identities from creating standalone local password accounts that would survive tenant/user deactivation. Projected tenants must manage users via `POST /api/tenant/sync/users`.

### 3.3 Ingest, retrieve, and call `context_pack` with a native JWT

```bash
# Ingest JSON documents (pure local build without question generation when generate_questions=false)
curl -sS -X POST "$BYRAG_URL/api/build" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{
        "documents": [{"name": "runbook.md", "text": "The CEDAR cluster quorum is 7 nodes on port 19443."}],
        "chunk_sizes": "500",
        "generate_questions": false,
        "use_bm25": true
      }'

# Retrieve document evidence (never calls LLM; note field is `question`, NOT `query`; top_k is 1..=20)
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR quorum", "top_k": 5, "use_bm25": true, "auto_route": false}'

# Or ask BY_RAG to answer with its configured LLM:
curl -sS -X POST "$BYRAG_URL/api/query" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the CEDAR quorum?", "top_k": 5}'
```

**`context_pack` with native JWT (MCP HTTP `POST /mcp`):**
`byrag-mcp` verifies a Bearer JWT via `GET /api/me` on `byrag-rag` (cached for 20s by token SHA-256), derives `tenant_id` from `/api/me`, calls `/api/retrieve` with the **caller's own Bearer JWT**, and queries `byrag-mem` with `tenant_id` + `actor_user_id = /api/me.username` + `actor_role = "user"`.

```bash
curl -sS -X POST "http://127.0.0.1:18090/mcp" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $JWT" \
  -d '{
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
          "name": "context_pack",
          "arguments": {"query": "What is the CEDAR quorum?", "top_k": 5, "doc_top_k": 5}
        }
      }'
```

---

## 4. Pattern 2 — External Tenant & User Projection

Use projection when external identities (AMF tenants, enterprise OIDC users, SaaS org IDs) call BY_RAG **without** native BY_RAG passwords. Full detail is in [`TENANT_PROJECTION_AND_SYNC.md`](TENANT_PROJECTION_AND_SYNC.md); summary here:

### 4.1 Configure service keys

| Env var on `byrag-rag` | Meaning |
|---|---|
| `BYRAG_TENANT_PROJECTION_KEY` | Platform **master** key — valid for any `X-Tenant-Id`, required for `/api/tenant/bindings` and cross-tenant sync |
| `BYRAG_TENANT_SERVICE_KEYS` | JSON map `{"acme-corp":"key-for-acme","beta-corp":"key-for-beta"}` — each key acts **only** on its bound `external_tenant_id` (`403` on mismatch) |
| `BYRAG_TENANT_WORKSPACE_ISOLATION` | `separate` (default: each `(ext_tenant, ws)` has its own corpus) or `shared` (all workspaces share tenant-level corpus) |

### 4.2 Call protected endpoints with projection headers

```bash
export MASTER_KEY="<BYRAG_TENANT_PROJECTION_KEY>"

curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "X-Actor-User-Id: alice.chen@acme.example" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR quorum", "top_k": 5, "use_bm25": true, "auto_route": false}'
```

**Rules enforced on every projection request:**
1. `X-Tenant-Id` alone is **never** trusted — `401` even if `BYRAG_ALLOW_ANON=1`.
2. If `Authorization` header is present, it is resolved first and **never** falls back to `X-Byrag-Tenant-Key` on failure (fail-closed `401`/`403`).
3. Per-tenant service key for `A` with `X-Tenant-Id: B` → `403` (constant-time comparison).
4. When `X-Actor-User-Id` is omitted, calls run as tenant service principal `svc_<48 hex>` (fine for shared document RAG; pass `X-Actor-User-Id` whenever per-user memory or user-level audit matters — note `byrag-mem` private tiers need a non-privileged owner identity).
5. Collision guard: if `derive_internal_tenant_id` produces an ID that already exists as a native (non-projected) `tenants.id`, auto-allocation deterministically falls back to `<clean_prefix>_<hash8>` so unbound external tenants **never** read native corpora.

### 4.3 External OIDC JWT (Entra ID / Okta / Keycloak / Auth0)

Configure `BYRAG_OIDC_PROVIDERS` (JSON array) or `BYRAG_OIDC_ISSUER` + `BYRAG_OIDC_AUDIENCE` (single-provider shortcut):
- Only asymmetric algorithms are accepted: `RS256`, `RS384`, `RS512`, `ES256`, `ES384`, `EdDSA`. `HS256`/`HS384`/`HS512`, `none`, `oct` JWKs are rejected **before any JWKS network fetch** (prevents RSA-public-key-as-HMAC-secret algorithm confusion).
- `iss`, `aud`, `exp` are all required and verified; `nbf` checked when present (`leeway_secs` default 30).
- `tenant_claim` defaults to `tenant_id` with fallback to `tid` (Entra ID) then `org_id` (Auth0); `user_claim` defaults to `sub`; optional `workspace_claim`.
- JWKS responses are cached (`jwks_cache_ttl_secs` default 300); an unknown `kid` triggers an immediate mutex-serialized JWKS refetch to support key rotation.

---

## 5. Pattern 3 — Binding an External Tenant to an Existing BY_RAG Corpus

When `acme-corp` (external IAM/AMF tenant) must search an **existing native BY_RAG corpus `N`** (`tenants.id`, e.g. `6e2761254c594945a6d16c9a9ee89a3b`), use **explicit corpus binding**. No new environment variables are needed.

### 5.1 Guarantees shared by Feature A and Feature B

- **Target `N` must already exist** in `tenants` (`404` otherwise; binding never invents a native tenant).
- **One native corpus ↔ at most one external tenant binding at a time.** Binding `corp-B` to `N` while `corp-A` holds `N` returns **`409 Conflict`** (`"internal_tenant_id is already bound to external tenant 'corp-A'."`).
- **All workspaces covered deterministically (`resolve_tenant` early binding check):** a binding is stored at `(external_tenant_id = T, external_workspace_id = '')` with `binding_kind = 'master'|'invite'`, `workspace_isolation = 'shared'`, and `resolve_tenant` returns it **first** for every `workspace_id` — even with `BYRAG_TENANT_WORKSPACE_ISOLATION=separate`, and even if `T` previously called `/api/retrieve` with `X-Workspace-Id: eng` and auto-created an empty workspace mapping! Stale non-bound workspace rows for `T` are also cleaned up on bind. Old auto-allocated internal corpora on disk are never deleted.
- **Deactivation works on bound tenants:** `POST /api/tenant/sync/tenants` with `{"external_tenant_id": "T", "is_active": false}` → `403 "Projected tenant is deactivated"` for all workspaces. User-level `is_active: false` via `/api/tenant/sync/users` blocks that user's `ext_*` principal inside `N`.
- **Unbinding never deletes data:** only the `binding_kind IS NOT NULL` rows in `tenant_projections` for that `external_tenant_id` are removed. `tenants` rows, `users`, SQLite corpora, Qdrant points, and Neo4j graphs remain 100% intact; native JWT users keep reading `N`; `T` falls back to normal isolated auto-projection and can no longer read `N`.

### 5.2 Feature A — Step-by-step walkthrough (Platform master key)

Best when a platform operator / IAM admin holds `BYRAG_TENANT_PROJECTION_KEY`.

1. **Find the native corpus ID `N`** — from the native owner's `GET /api/me` (`tenant_id`).
2. **Bind** `external_tenant_id` → `N` (master key only; native JWT or per-tenant key → `403`; missing key → `401`; nonexistent `N` → `404`):
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/bindings" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp", "internal_tenant_id": "6e2761254c594945a6d16c9a9ee89a3b"}'
   # 201 -> {"external_tenant_id":"acme-corp","internal_tenant_id":"...","binding_kind":"master","bound":true,"created":true,"is_active":true}
   ```
3. **Verify & audit** active bindings (includes `tenant_name` from `tenants` and `bound_by`):
   ```bash
   curl -sS "$BYRAG_URL/api/tenant/bindings" -H "X-Byrag-Tenant-Key: $MASTER_KEY"
   ```
4. **Use it** — callers project as `acme-corp` (master key **or** `acme-corp`'s per-tenant service key **or** OIDC JWT with `tenant_id = acme-corp`):
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/retrieve" \
     -H "X-Byrag-Tenant-Key: $ACME_KEY" \
     -H "X-Tenant-Id: acme-corp" \
     -H "X-Workspace-Id: whatever-workspace" \
     -H "X-Actor-User-Id: alice@acme.example" \
     -H "Content-Type: application/json" \
     -d '{"question": "CEDAR quorum", "top_k": 5, "use_bm25": true, "auto_route": false}'
   ```
5. **Unbind when access ends** (master key):
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp"}'
   # Or REST style: curl -X DELETE "$BYRAG_URL/api/tenant/bindings?external_tenant_id=acme-corp" -H "X-Byrag-Tenant-Key: $MASTER_KEY"
   ```

### 5.3 Feature B — Step-by-step walkthrough (Native one-time invite codes)

Best when the **BY_RAG corpus owner** wants to grant access **without holding the platform master key**.

**Invite lifecycle & security properties:**
- Token format: `byrag_inv_` + **64 lowercase hex characters** (**256-bit** CSPRNG randomness).
- **Only SHA-256 hash stored** (`tenant_binding_invites.token_hash`); plaintext returned **only once** on creation, never logged, never in list responses.
- **TTL:** `expires_in_secs` default `1800` (30 min), clamped to **`60..=86400`** seconds. Expiry `expires_at` is returned in Unix seconds.
- **Optional restriction:** `external_tenant_id` in the create body locks the invite to that specific external tenant.
- **Single-use & atomic:** redemption runs in one SQLite transaction with CAS on `redeemed_at`, so concurrent redemptions have **exactly one winner**.

**Step 1 — Native owner creates an invite (native BY_RAG JWT required; service keys/OIDC → `403`):**
```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites" \
  -H "Authorization: Bearer $NATIVE_JWT" \
  -H "Content-Type: application/json" \
  -d '{"expires_in_secs": 1800, "external_tenant_id": "partner-corp"}'
# 201 -> {"invite_token":"byrag_inv_<64 hex>","expires_at":1767358800,"internal_tenant_id":"<N>","external_tenant_id":"partner-corp"}
```

**Step 2 — External side redeems (single use):**
```bash
# Authenticate with partner-corp's per-tenant service key (preferred least-privilege),
# OR master key, OR an OIDC JWT whose resolved tenant == "partner-corp":
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/redeem" \
  -H "X-Byrag-Tenant-Key: $PARTNER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"invite_token": "byrag_inv_<64 hex>", "external_tenant_id": "partner-corp"}'
# 200 -> {"external_tenant_id":"partner-corp","internal_tenant_id":"<N>","binding_kind":"invite","bound":true,"is_active":true}
```

**Redeem authentication rules — memorize this matrix:**

| Server `BYRAG_TENANT_PROJECTION_KEY` | Caller credential on redeem | Result |
|---|---|---|
| Configured (non-empty) | Master `X-Byrag-Tenant-Key` | Allowed for any body `external_tenant_id` |
| Configured (non-empty) | Per-tenant `X-Byrag-Tenant-Key` | Allowed **only if** key's bound tenant == body `external_tenant_id` (`403` otherwise) |
| Configured (non-empty) | External OIDC `Authorization: Bearer` | Allowed **only if** OIDC tenant claim == body `external_tenant_id` (`403` otherwise) |
| Configured (non-empty) | No credential | **`401`** (anonymous/token-only redeem is rejected when master key is set) |
| **Unset / empty** | No credential (`invite_token` + `external_tenant_id` in body only) | **Allowed** — the 256-bit unexpired, unused single-use token itself is the capability secret (rate-limited to 30/min per target `external_tenant_id`) |
| Any | **Native BY_RAG JWT** (`Authorization: Bearer`) | **`403`** — native users are the issuer side, never redeemers |

**Non-consumption guarantee on failed redeems:**
- Wrong `external_tenant_id` against a restricted invite → **`403`** `"Invite is restricted to a specific external tenant."` — **token NOT consumed**; the right tenant can still redeem it!
- Target corpus `N` currently bound to a different external tenant → **`409`** — **token NOT consumed**; once unbound, redeem succeeds before expiry.
- Unknown token → **`404`**.
- Expired / revoked / already used → **`400`** with constant non-enumerating message `"Invite is invalid, expired, revoked, or already used."` (never reveals whether another tenant already used it).

**Step 3 — Native owner lists or revokes invites:**
```bash
# List metadata only (id, external_tenant_id, expires_at, redeemed_at, redeemed_by_external_tenant, revoked, created_by, created_at — NO token/hash):
curl -sS "$BYRAG_URL/api/tenant/bindings/invites" -H "Authorization: Bearer $NATIVE_JWT"

# Revoke by numeric id (only your own tenant's invites; other tenants' ids -> 404):
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites/revoke" \
  -H "Authorization: Bearer $NATIVE_JWT" \
  -H "Content-Type: application/json" \
  -d '{"id": 1}'
```

**Step 4 — Unbinding an invite binding:**
- Master key can unbind any invite binding (`POST /api/tenant/bindings/unbind` or `DELETE /api/tenant/bindings?external_tenant_id=...`).
- The native JWT member of corpus `N` can **also** unbind an `invite` binding pointing to `N`:
  ```bash
  curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
    -H "Authorization: Bearer $NATIVE_JWT" \
    -H "Content-Type: application/json" \
    -d '{"external_tenant_id": "partner-corp"}'
  ```
  Native JWT cannot unbind a `master`-created binding (`403` — master bindings are under platform operator control).

---

## 6. Account Lifecycle & Synchronization SOP

### 6.1 Provisioning users: Bulk Sync vs Just-In-Time (JIT)

External users can appear in `byrag-rag` in two ways. **Both create `ext_<48 hex>` users with random 192-bit unknown passwords and enforce `is_active` on every request.**

| Aspect | **Bulk Sync** (`POST /api/tenant/sync/users`) | **Just-In-Time (JIT)** (first authenticated request with `X-Actor-User-Id` or OIDC `sub`) |
|---|---|---|
| Trigger | Identity source / admin explicitly pushes `users[]` (1..=500 per call) | First time an external user presents valid service-key projection or a valid external OIDC JWT carrying that `external_user_id` |
| Initial `is_active` | Explicit `is_active` (defaults to `true` if omitted) | Always created with `is_active = true` (both `external_user_mappings` and `users` rows) |
| Pre-provisioning | Yes — pre-creates mappings **before** the user ever logs in | No — user record appears lazily on first call |
| Deactivation capability | **Authoritative:** can pre-create users as `is_active: false` (they are rejected `403 Inactive user` if they try to log in via OIDC!) and flip `is_active` true↔false at any time | Once JIT-created, subsequent deactivation requires bulk sync `is_active: false` |
| `role` label | Stored in `external_user_mappings.role` (informational only — **never** grants BY_RAG admin rights) | `NULL` |
| Idempotency / batch response | `200` with `created`, `updated`, `activated`, `deactivated`, and `users[]` (`>500` items or empty batch → `422`) | Atomic `INSERT ... ON CONFLICT DO NOTHING` (safe under concurrent first requests) |

**Recommended enterprise provisioning SOP (SCIM-like push model):**
1. Configure `BYRAG_TENANT_PROJECTION_KEY` (master) and per-tenant `BYRAG_TENANT_SERVICE_KEYS` for least privilege.
2. Decide whether to pre-sync users or allow JIT:
   - **Strict enterprise deny-by-default** — note BY_RAG auto-provisions JIT users as active when they present a valid OIDC token or valid tenant key. If you need strict "only HR-provisioned employees may use BY_RAG", either:
     - only hand **per-tenant service keys** to trusted backends that already enforce your IAM group check (and pass `X-Actor-User-Id` of known users, with deactivation pushed on offboarding), **or**
     - sync your IdP roster on a schedule **and** run a reconciler that diffs `GET /api/tenant/sync/users?external_tenant_id=...` against your IAM active users, setting `is_active: false` for anyone no longer active. (Pre-creating an offboarded user with `is_active: false` also blocks JIT, because `principal_for_external_user` checks `external_user_mappings.is_active` before the JIT branch!)
3. For **bound corpora** (`external_tenant_id` bound to native `N`): call `POST /api/tenant/sync/users` without `workspace_id` — users live inside `N` and tenant-wide sync applies to all workspaces.

### 6.2 Offboarding / disabling a single user (exact payload & tenant-wide scope)

**Scope rule (`workspace_id` omitted vs present) — critical for `separate` workspace isolation:**
- **Omit `workspace_id` (recommended for HR/IAM offboarding, and what AMF PR #8's admin `disable` / `sync-users` bridge sends by default):** the sync is **tenant-wide across all existing AND future workspaces** of `external_tenant_id`.
  - It persists `is_active` into `external_user_global_status(external_tenant_id, external_user_id)`, updates the canonical tenant-level row (top-level `created`/`updated`/`activated`/`deactivated` counts remain computed on the canonical row exactly as before), and propagates `is_active` to **every existing per-workspace mapping** of that user (updating `external_user_mappings` and `users.is_active` in all internal tenants mapped to `external_tenant_id`).
  - **Global veto in `principal_for_external_user`:** even if the user shows up with a brand-new `X-Workspace-Id` never seen before (where JIT would otherwise auto-create an active user), a `external_user_global_status.is_active = 0` row immediately returns **`403 Inactive user`** on both service-key projection and external OIDC JWT auth.
  - **`is_active: true` without `workspace_id` symmetrically reactivates:** clears the global ban (`external_user_global_status.is_active = 1`) and reactivates all existing workspace mappings, so the user works again in every workspace (including brand-new ones).
  - HTTP response adds `"propagated_tenant_wide": true` (all legacy fields and counts unchanged).
- **Specify non-blank `workspace_id`:** affects **only that workspace's** mapping row and does **not** write `external_user_global_status` (`"propagated_tenant_wide": false`).
  - **Global ban still vetoes:** if a global `is_active: false` ban is currently set (`external_user_global_status.is_active = 0`), per-workspace `is_active: true` syncs update that workspace row but requests stay `403` until you clear the ban with a tenant-wide `is_active: true` (omitting `workspace_id`). Global `false` vetoes; only global `true` clears.
- **`GET /api/tenant/sync/users`** reports effective `is_active` (`false` when a global `is_active = 0` ban exists for that `(external_tenant_id, external_user_id)`).

```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{
        "external_tenant_id": "acme-corp",
        "users": [
          {"external_user_id": "zhang.san@acme.example", "is_active": false}
        ]
      }'
```

**Effect is immediate on the next HTTP request** to `byrag-rag`:
- `POST /api/tenant/sync/users` updates **both** `external_user_mappings.is_active = 0` and `users.is_active = 0`.
- `X-Actor-User-Id: zhang.san@acme.example` with a service key → `403` (`"Inactive user"`).
- Unexpired **external OIDC JWT** for that user → `403` (`"Inactive user"`).
- Any BY_RAG native HS256 JWT for `local_username = ext_...` → `403` (`AuthStore::authenticate` checks `users.is_active`).
- `context_pack` with `include_documents: true` → fails closed (`isError: true`, no memories, no documents) because `byrag-rag` `/api/retrieve` returns `403`.
- `context_pack` with `include_documents: false` under projection auth → `byrag-mcp` sends a concurrent `GET /api/me` authorization probe with the same projection headers; the `403` from `/api/me` **fails closed immediately** with zero memories leaked.
- `context_pack` with **Bearer JWT** → `byrag-mcp` checks `/api/me` (up to 20s token-hash cache). Direct calls to `byrag-rag` with Bearer JWT are blocked immediately because `byrag-rag` always hits SQLite.

**Reactivation:** send the exact same payload with `"is_active": true` (restores both tables atomically in one transaction; response reports `"activated": 1`).

### 6.3 Offboarding a whole external tenant, or unbinding it

1. **Deactivate the entire projected/bound tenant (keeps bindings intact, blocks access immediately):**
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/sync/tenants" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp", "is_active": false}'
   ```
   - Every projected request (all workspaces, master or per-tenant key, OIDC, `context_pack` including `include_documents: false` probe) gets **`403 Projected tenant is deactivated`**.
   - Master key can still call `/api/tenant/sync/tenants` with `is_active: true` to **reactivate** (sync endpoints verify the service key itself at entry, not the target tenant's `is_active`).
   - On a bound tenant, reactivation via `POST /api/tenant/sync/tenants` (`is_active: true`) restores access on the same bound corpus `N`. (Note: do **not** set `is_active: false` via `sync/tenants` and expect an unbound `separate` workspace row's `is_active` to differ — tenant root `is_active: false` blocks workspace requests unless an explicit active per-workspace row exists; for bound rows, binding lookup returns the root row directly so it is cleanly blocked everywhere.)

2. **Revoke corpus-sharing permission (unbind) without deactivating the external tenant itself:**
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp"}'
   ```
   - Immediately disconnects `acme-corp` from native corpus `N`.
   - `N`'s `tenants` row, native users, corpus SQLite files, Qdrant vectors, and graph data are **untouched**.
   - `acme-corp` now resolves to its own isolated auto-projected internal tenant.

3. **Native BY_RAG account offboarding:**
   - Native `users.is_active` can be set to `0` by the platform operator (`UPDATE users SET is_active = 0 WHERE username = ...`); `AuthStore::authenticate` rejects all their JWTs immediately with `403` and password login with `401`.

### 6.4 Memory tiers: private vs shared (never confuse them)

Inside `byrag-mem` (and via `byrag-mcp`'s `context_pack` / `memory_*` tools), there are **exactly three** memory tiers with fundamentally different visibility scopes:

| Tier | Visibility | Canonical record (`data` in search hits; `stm` also in `/read` items) |
|---|---|---|
| `preferences` | **Owner-private** (scoped by `actor_user_id`) | Upsert by `(owner, key)`. Native JSON `value` (`"123"` stays string, `15` stays number); `/read` returns `{key: value}` map or single value; `data` has 11 keys `{key, value, type, user_id, valid_from, valid_until, recorded_at, created_at, updated_at, expires_at, entry_id}` |
| `stm` (short-term memory) | **Owner-private** | Rolling conversation summary (append). `summary` and `content` both carry the text; 15-key items `{summary, content, covers_from_turn, covers_to_turn, round_id, conversation_id, key_points, occurred_at, occurred_from, occurred_to, recorded_at, created_at, expires_at, relationship, entry_id}`; `/read` supports `exclude_recent_turns` (zero overlap with the last N turns) |
| `semantic` | **Shared within `(tenant_id, workspace_id)`** | Long-term facts (append). Every user in the same tenant + workspace can read them (`user_id` is provenance only). Read via `/search` (`/read` `semantic` returns `422`). 15-key `data` with `text`, `category` (`fact`/`decision`/`constraint`/`contract`), `tags`, `importance`, `source`, `user_id`, `occurred_at`, `valid_from`/`valid_until`, `recorded_at`/`created_at`/`expires_at`, `supersedes`, optional `relationship` (`{subject, relation, object}` or `null`) and `entry_id` |

**Removed legacy `wm` and `graph` memory tiers:** task-state working memory (`wm`) is delegated to skills / agent task state, and text-triple `graph` memory is replaced by entity relations in BY_RAG's **Neo4j document knowledge graph** (`/graph/*`, `graph_search` — unchanged) or an optional `relationship` JSON field on `semantic`/`stm`. Any `byrag-mem` request with `tier: "wm"`, `tier: "graph"`, `target: "wm"`, `target: "graph"`, or explicit `tiers` containing `wm`/`graph` returns **HTTP 422**; omitting `tiers` searches only `preferences`, `semantic` and `stm`. Pre-existing legacy `wm`/`graph` vectors on an upgraded deployment are never returned by recall. All three tiers emit canonical JSON with **tolerant format salvage** (LLM field format flaws become defaults/`null` and are flagged via `metadata.format_repaired: true`, never rejecting salvageable text), bitemporal filtering (`as_of` for record time, `valid_at` for event/valid time), TTL filtering on all tiers, and explicit/single-value-auto superseding. See [`MEMORY_TIERS_AND_SCHEMAS.md`](MEMORY_TIERS_AND_SCHEMAS.md) for full schemas.

> **Privileged-role pitfall (critical):** `byrag-mem` defines `PRIVILEGED_ROLES = ["admin", "owner", "system", "service"]` — **these roles can read EVERY actor's private entries!**
> - `byrag-mcp` **always forces `actor_role = "user"`** for verified HTTP callers and never accepts `actor_role` tool arguments — specifically so a caller cannot escalate to reading someone else's private memory.
> - If you write your own backend calling `byrag-mem` directly, **never send `actor_role: "service"` or `"admin"` for ordinary end-user traffic**, or private-tier owner isolation is bypassed.

### 6.5 How AMF integrates — two concrete patterns

#### 6.5.1 Way ① AMF Docs Fanout (`AGENT_MEMORY_BYRAG_DOCS_*`)

AMF (`amf-gateway`) can automatically include BY_RAG document retrieval in its own context pipeline alongside memory retrieval.

Configure in `.env.full-stack` (and recreate `amf-gateway`):

```bash
AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1
AGENT_MEMORY_BYRAG_DOCS_URL=http://byrag-api:8000
# Optional (default to projection master key and 2000ms / 5):
# AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY=<same as BYRAG_TENANT_PROJECTION_KEY>
# AGENT_MEMORY_BYRAG_DOCS_TIMEOUT_MS=2000
# AGENT_MEMORY_BYRAG_DOCS_TOP_K=5
```

**What happens on an AMF caller's request:**
- AMF already authenticated the caller with AMF's JWT and knows their `tenant_id`, `workspace_id`, and user id.
- AMF fans out to `byrag-rag` `POST /api/retrieve` (retrieval only — never `/api/query`, never LLM generation) with:
  - `X-Byrag-Tenant-Key: <AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY>` (projection service key — AMF vouches for the identity)
  - `X-Tenant-Id: <AMF tenant_id>`
  - `X-Workspace-Id: <AMF workspace_id>`
  - `X-Actor-User-Id: <AMF user id>`
  - JSON body `{"question": q, "top_k": top_k}`.

**Security & deactivation implications for Way ① (critical to understand):**
- **Trust model:** for fanout calls, `byrag-rag` trusts AMF's asserted `sub`/`tenant_id`/`workspace_id` **because AMF holds a valid projection key** (master `BYRAG_TENANT_PROJECTION_KEY` by default). AMF is acting as a trusted identity proxy.
- **How `byrag-rag` still protects you:** `byrag-rag` enforces its own `tenant_projections.is_active`, `external_user_mappings.is_active`, and `users.is_active` on every fanout call. If a user or tenant is `is_active = false` in `byrag-rag`, fanout retrieval gets `403`.
- **What `byrag-rag` does NOT do automatically:** disabling a user inside **AMF's own database** does **not** update `byrag-rag`'s `is_active` flag by itself!
  - **Production IAM consistency recommendation:** enable a **user-sync / deactivation bridge** between your authoritative IAM (AMF admin events, OIDC IdP lifecycle webhooks/SCIM, or scheduled reconciler) and `byrag-rag`'s `POST /api/tenant/sync/users` (`is_active: false` on offboard/disable, `is_active: true` on reactivate; `/api/tenant/sync/tenants` `is_active: false` on tenant offboard). Do **not** rely on the user failing to log into AMF alone to protect an existing corpus if another gateway path to `byrag-rag` exists.
  - Also ensure `X-Workspace-Id` values sent by AMF and any direct integrations are consistent (or use explicit corpus binding so workspace variation never splits document corpora).

#### 6.5.2 Way ② `byrag-mcp` `context_pack` over MCP (Claude Code / Codex / custom agents)

Agents talk to `byrag-mcp` (`stdio` locally, or HTTP `POST http://127.0.0.1:18090/mcp` with `--profile mcp` in full-stack compose) and call `context_pack`:
- **Per-caller auth on MCP HTTP:**
  - `Authorization: Bearer <byrag-rag JWT>` → verified against `byrag-rag` `/api/me` (cached 20s); memory queried with `/api/me`'s `tenant_id` and `username` as `actor_user_id`, `actor_role="user"`; documents queried with caller's Bearer JWT.
  - `X-Byrag-Tenant-Key` + `X-Tenant-Id` (+ `X-Workspace-Id`, `X-Actor-User-Id`) → verified in constant time against `BYRAG_MCP_TENANT_SERVICE_KEYS[tenant_id]` or master `BYRAG_MCP_RAG_PROJECTION_KEY`; `context_pack` then calls both `byrag-mem` and `byrag-rag` with the **verified `tenant_id`** (`tenant_id` in tool args is never honored).
- **Compose quick start:**
  ```bash
  docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml \
    --profile infra --profile byrag --profile amf --profile mcp up -d
  ```
- **Security warning — header-free default scope on `byrag-mcp-http`:**
  Requests **without** identity headers are accepted and run under env defaults (`BYRAG_MCP_TENANT_ID` default `tenant`, `BYRAG_MCP_WORKSPACE_ID` default `workspace`) using `BYRAG_MCP_RAG_PROJECTION_KEY` for docs and `BYRAG_MCP_MEMORY_KEY` for memory! `byrag-mcp-http` has no built-in auth for header-free calls, so always keep host binding on loopback (`BIND_ADDR=127.0.0.1` — compose publishes `${BIND_ADDR:-127.0.0.1}:${BYRAG_MCP_HOST_PORT:-18090}`) or restrict by firewall, and only expose non-loopback behind your own authenticating gateway.

---

## 7. Security Best Practices

1. **Never expose `byrag-mem` directly to end users or browsers.** `byrag-mem` is a **service-to-service** API guarded by a single shared `MEMORY_SERVICE_API_KEY` (`x-agent-memory-service-key`) plus tenant allow-list. Anyone holding `MEMORY_SERVICE_API_KEY` can pass any `tenant_id` and any `actor_role`. Only backend services (`byrag-mcp`, `amf-gateway`) and private network paths should reach it.
2. **Never use service keys (`BYRAG_TENANT_PROJECTION_KEY`, `BYRAG_TENANT_SERVICE_KEYS`, `MEMORY_SERVICE_API_KEY`) in browser frontend code, mobile apps, or public JavaScript.** Service keys are full impersonation credentials for their scope. Browsers should use native BY_RAG JWTs or OIDC authorization-code flow with PKCE. Keep service keys on your backend / AMF gateway / `byrag-mcp` server.
3. **Use per-tenant `BYRAG_TENANT_SERVICE_KEYS` for least privilege.** Give enterprise tenant A's backend only A's service key, never the master key. Reserve `BYRAG_TENANT_PROJECTION_KEY` for the platform operator / control plane (sync, master bindings, cross-tenant admin).
4. **Rotate keys regularly.**
   - Generate keys with `openssl rand -hex 32` (256 bits).
   - Rotation procedure: deploy new key alongside/rotate config env (`BYRAG_TENANT_PROJECTION_KEY`, `BYRAG_TENANT_SERVICE_KEYS`, `MEMORY_SERVICE_API_KEY`, `BYRAG_MCP_RAG_PROJECTION_KEY`, `BYRAG_MCP_TENANT_SERVICE_KEYS`, `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY`) consistently across services, restart/reload them together, and confirm old keys return `401`. Because `BYRAG_TENANT_PROJECTION_KEY` is a single active value in `byrag-rag`, coordinate rotation in a maintenance window or behind a load-balanced secret update.
   - Rotate OIDC signing keys at your IdP as usual — unknown `kid` automatically triggers a JWKS refetch on `byrag-rag` (TTL `jwks_cache_ttl_secs`, default 300s).
5. **OIDC security:**
   - External OIDC accepts **asymmetric algorithms only** (`RS256`, `RS384`, `RS512`, `ES256`, `ES384`, `EdDSA`). `HS256` algorithm-confusion attacks (signing with the RSA public key as HMAC secret) are blocked by rejecting `alg` before key selection and rejecting `kty=oct` JWKs.
   - Always configure the exact expected `audience` (never omit `aud` validation) and exact `issuer`.
   - **JWKS caching & rotation:** `byrag-rag` caches provider JWKS (`jwks_cache_ttl_secs`, default `300`s) and on an unknown `kid` immediately performs a single mutex-serialized JWKS refetch so IdP key rotation never causes an outage window.
   - Native BY_RAG session JWTs use `HS256` with `BYRAG_AUTH_SECRET_KEY` / `AUTH_SECRET_KEY` and are completely separate from external OIDC (`tenant_oidc.rs`) verification.
6. **Network binding & firewalling:**
   - Keep `byrag-mcp` bound to `127.0.0.1` (`BIND_ADDR=127.0.0.1`) or firewalled whenever header-free default scope exists.
   - Bind `byrag-rag` and `byrag-mem` to private interfaces (`BIND_ADDR`) reachable only by trusted backends, or put an authenticating reverse proxy in front of `byrag-rag` for public traffic. Never publish raw `byrag-mem` on a public interface.
7. **Do not confuse `semantic` shared memory with `preferences`/`stm` private memory tiers (`byrag-mem`):**
   - `semantic` is **shared within `(tenant_id, workspace_id)`** — any member/user in that tenant + workspace can read it.
   - `preferences` and `stm` are **private to `actor_user_id` (owner)** — for callers with `actor_role = "user"` (default).
   - `byrag-mem` defines privileged roles `PRIVILEGED_ROLES = ["admin", "owner", "system", "service"]` that **can read every actor's private entries**! Therefore:
     - `byrag-mcp` **always forces `actor_role = "user"`** for verified HTTP callers (and ignores `actor_role` tool arguments) so a user can never escalate into reading someone else's private memories via MCP.
     - Never hand a backend integration a habit of passing `actor_role: "service"` or `"admin"` on end-user queries — doing so would bypass private-tier owner isolation.
     - Always pass `X-Actor-User-Id` when private memory is involved; omitting it uses a `svc_<hash>` service principal (or missing owner for private memory lanes).
8. **Protect `auth.db` and corpus files:** `auth.db` (SQLite, WAL mode) holds bcrypt hashes, token hashes, and projection mappings. Store it on a local filesystem with `0600` file permissions, back it up consistently, and never mount it on NFS/EFS for multi-writer clusters.
9. **Treat invite tokens like passwords in transit:** deliver `byrag_inv_...` tokens over authenticated TLS channels from the native corpus owner to the specific external admin, prefer setting `external_tenant_id` restriction on every invite, keep default/short TTLs (e.g., 15–30 min), and revoke immediately if delivery fails.
10. **Master key vs invite trade-off:** use master-key binding (Feature A) inside your own platform where master key custody is already strict; prefer invite-code binding (Feature B) when delegating corpus access to a native customer/team who must **never** see or hold the platform master key.

---

## 8. Full Parameter & Header Reference

### 8.1 HTTP headers

| Header | Used on | Description |
|---|---|---|
| `Authorization: Bearer <jwt>` | All protected routes, `/api/tenant/bindings/invites*`, `/api/tenant/bindings/unbind`, `/api/tenant/bindings/redeem` | Native BY_RAG HS256 JWT (or external OIDC JWT on general routes and redeem). Takes precedence over `X-Byrag-Tenant-Key`; invalid Bearer fails closed (`401`/`403`). |
| `X-Byrag-Tenant-Key` | Projection routes, `/api/tenant/sync/*`, `/api/tenant/bindings*`, `byrag-mcp` HTTP | Master projection key (`BYRAG_TENANT_PROJECTION_KEY`) or per-tenant service key (`BYRAG_TENANT_SERVICE_KEYS`). Required for `POST/GET/DELETE /api/tenant/bindings`; must be master on `/api/tenant/bindings`. |
| `X-Tenant-Id` | Projection routes (required with service key on non-sync/non-binding routes) | External tenant identifier (`1..=200` chars, no control chars). Must match a per-tenant key's bound tenant. |
| `X-Workspace-Id` | Optional on projection routes | External workspace identifier (`1..=200` chars). Ignored for corpus selection once an explicit binding exists; still used for memory scope in `context_pack`. |
| `X-Actor-User-Id` | Optional on projection routes | External user id (`<=200` chars, non-blank). Omit → tenant service principal `svc_<hash>`. |
| `Content-Type` | All `POST` JSON endpoints | Must be `application/json` (`415 Unsupported Media Type` otherwise). |
| `x-agent-memory-service-key` | `byrag-mem` (service-to-service only) | Service key for `byrag-mem` (`MEMORY_SERVICE_API_KEY`). Never send from clients. |

### 8.2 Explicit binding endpoint summary (`/api/tenant/bindings*`)

| Endpoint | Method | Allowed callers | Request | Success | Key errors |
|---|---|---|---|---|---|
| `/api/tenant/bindings` | `POST` | Master projection key only | `{"external_tenant_id": "...", "internal_tenant_id": "<existing N>"}` (`workspace_id` optional, ignored for scope) | `201` created / `200` existing: `{external_tenant_id, internal_tenant_id, binding_kind:"master", bound:true, created, is_active}` | `401` no/wrong key; `403` per-tenant key/JWT/OIDC; `404` target not in `tenants`; `409` `N` already bound to another ext tenant |
| `/api/tenant/bindings` | `GET` | Master key only | — | `200` `{"bindings": [{external_tenant_id, internal_tenant_id, binding_kind, bound_by, is_active, tenant_name, created_at, updated_at}]}` | `401`/`403` |
| `/api/tenant/bindings` | `DELETE` | Master key only | Query `?external_tenant_id=...` | `200` `{external_tenant_id, internal_tenant_id, bound:false, unbound:true}` | `400` missing query param; `404` not bound |
| `/api/tenant/bindings/unbind` | `POST` | Master key (any binding) OR native BY_RAG JWT (own `invite` binding only) | `{"external_tenant_id": "..."}` | `200` `{external_tenant_id, internal_tenant_id, bound:false, unbound:true}` | `401`/`403` unauthorized (incl. native unbinding master binding); `404` not bound |
| `/api/tenant/bindings/invites` | `POST` | Native BY_RAG JWT only | `{"expires_in_secs": 1800, "external_tenant_id": "optional"}` (all optional) | `201` `{invite_token:"byrag_inv_<64hex>", expires_at, internal_tenant_id, external_tenant_id}` | `401` no auth; `403` ProjectionAuth / service key / OIDC; `400` invalid `external_tenant_id` |
| `/api/tenant/bindings/invites` | `GET` | Native BY_RAG JWT only | — | `200` `{"invites": [metadata without token or token_hash]}` | `401`/`403` |
| `/api/tenant/bindings/invites/revoke` | `POST` | Native BY_RAG JWT only | `{"id": <int>}` | `200` invite metadata with `revoked: true` | `404` unknown id or other tenant's invite; `403` ProjectionAuth |
| `/api/tenant/bindings/redeem` | `POST` | Master key, matching per-tenant key, matching OIDC JWT; or token-only **if `BYRAG_TENANT_PROJECTION_KEY` unset** | `{"invite_token": "byrag_inv_...", "external_tenant_id": "..."}` | `200` `{external_tenant_id, internal_tenant_id, binding_kind:"invite", bound:true, is_active:true}` | `400` expired/revoked/used (non-enumerating); `401` anonymous when master key set; `403` native JWT, wrong-key tenant, or invite tenant restriction; `404` unknown token; `409` corpus bound to another ext tenant; `429` rate limit (30/min per target tenant) |

### 8.3 RAG & sync parameters quick reference

| Endpoint / tool | Parameter rules |
|---|---|
| `POST /api/retrieve` | `question` (**required**, **NOT `query`**; string 1–4000 chars, non-blank after trim); `top_k` (**`1..=20`**, default `5` — `>20` → `422`); `use_bm25` (opt bool), `use_graph` (opt bool), `use_rerank` (opt bool), `auto_route` (bool, default `true` on `/api/retrieve`). Unknown fields → `422` (`deny_unknown_fields`). Unbuilt corpus → `400` `"Missing required files: corpus metadata. Please build the database first."` |
| `POST /api/query` | Same fields plus `check_groundedness` (opt bool) and `reasoning_effort` (`minimal`/`low`/`medium`/`high`), `auto_route` defaults to `false` |
| `POST /api/build` (JSON) | `documents: [{"name": "file.md", "text": "..."}]` (non-empty → `422` if empty), `chunk_sizes` (string like `"500"` or `"500,1000"`), `generate_questions` (default `false` for JSON), `use_bm25` (default `true` for JSON). Multipart `/api/build` requires `files` and defaults `generate_questions=true` |
| `POST /api/tenant/sync/users` | `external_tenant_id` (required for master/JWT; optional/default-bound for per-tenant key), `workspace_id` (**omitted = tenant-wide across all existing & future workspaces** + writes `external_user_global_status` and returns `propagated_tenant_wide: true`; non-blank = that workspace only, `propagated_tenant_wide: false`, global `is_active=false` still vetoes), `users` array (**1..=500** items; empty or `>500` → `422`). Each user: `external_user_id` (required, ≤200 chars, no control chars), `is_active` (opt bool, default `true`), `role` (opt string ≤100 chars, informational only) |
| `POST /api/tenant/sync/tenants` | `external_tenant_id` (required), `workspace_id`, `name` (≤200 chars), `workspace_isolation` (`"separate"` or `"shared"`, else `422`), `is_active` (opt bool), `internal_tenant_id` (master only, immutable, never an existing native/non-projected tenant ID) |
| `context_pack` (MCP tool) | `query` (**note: here it IS `query`**, 1–4000 chars), `top_k` (`1..=50`, default `8` — memory), `doc_top_k` (`1..=50` input, clamped to `1..=20` for `/api/retrieve`, default `5`), `tiers` (subset of `preferences`, `semantic`, `stm`; `wm`/`graph` rejected), `include_memory` (`true`), `include_documents` (`true` — at least one must be `true`), `timeout_ms` (`50..=10000`, default `2000`), `max_chars` (`200..=100000`, default `12000`), `conversation_id` (optional, enables `stm` read lane), `use_bm25`/`use_graph`/`use_rerank`, `auto_route` (default `false`). `tenant_id`, `actor_user_id`, `actor_role` are **not** accepted as tool arguments (`additionalProperties: false`). |
| `byrag-mem` logical IDs & dot-safe paths | Logical `tenant_id`, `workspace_id`, `actor_user_id` may contain dots, `@`, unicode (`zhang.san@corp.com`, `tenant.prod`). `byrag-mem` percent-encodes `.` → `%2E`, `%` → `%25`, `/` → `%2F`, `\` → `%5C` and control chars **only when forming filesystem directory segments** (max 200 encoded bytes → `422` above limit; `.` and `..` can never be produced), while metadata and Qdrant filters keep the raw trimmed string. `/read` and `/delete` accept both raw and percent-encoded path forms. By contrast, `byrag-rag`'s `internal_tenant_id` (filesystem corpus dir) must match `^[A-Za-z0-9_-]{1,64}$`, which is why external IDs with dots/unicode are hashed to `<prefix>_<hash8>` when auto-projected. |

### 8.4 `byrag-mcp` environment variables (summary)

| Variable | Default | Purpose |
|---|---|---|
| `BYRAG_MCP_MEMORY_URL` / `BYRAG_MCP_MEMORY_KEY` | `http://127.0.0.1:8080` / unset | `byrag-mem` URL and service key (`MEMORY_SERVICE_API_KEY` in compose) |
| `BYRAG_MCP_RAG_URL` / `BYRAG_MCP_RAG_JWT` | `http://127.0.0.1:8000` / unset | `byrag-rag` URL and fallback static Bearer JWT |
| `BYRAG_MCP_RAG_PROJECTION_KEY` | unset | Key for `byrag-rag` projection calls (compose defaults to `BYRAG_TENANT_PROJECTION_KEY`); also the master key accepted on MCP HTTP |
| `BYRAG_MCP_TENANT_SERVICE_KEYS` | unset | JSON map of per-tenant keys accepted by MCP HTTP (`{"acme-corp":"key-a"}`) |
| `BYRAG_MCP_TENANT_ID` / `BYRAG_MCP_WORKSPACE_ID` | `tenant` / `workspace` | Default scope for env-configured (header-free) mode |
| `BYRAG_MCP_BIND` | `127.0.0.1:8099` (stdio N/A; compose sets `0.0.0.0:8099` internally behind loopback host publish) | Listen address of `byrag-mcp-http` |
| `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` | `true` stdio / `false` HTTP | Whether unverified config-default callers may override scope via tool args (verified HTTP callers are always bound to verified tenant) |

---

## 9. Troubleshooting

| Status / Symptom | Likely cause | How to fix |
|---|---|---|
| **`401` "Could not validate credentials"** on `/api/retrieve`, `/api/me` | No credential sent; expired/invalid JWT; wrong `X-Byrag-Tenant-Key`; sent `X-Tenant-Id` without key/JWT | Send a valid native/OIDC JWT (`Authorization: Bearer ...`) or `X-Byrag-Tenant-Key` + `X-Tenant-Id`. `X-Tenant-Id` alone always returns `401`, even with `BYRAG_ALLOW_ANON=1`. |
| **`401` on binding endpoints** (`/api/tenant/bindings*`) | Missing `Authorization` or `X-Byrag-Tenant-Key` (or wrong key) | Send `X-Byrag-Tenant-Key: <master key>` or `Authorization: Bearer <native JWT>` as appropriate for the endpoint. Binding endpoints never allow anonymous access. |
| **`401` on `POST /api/tenant/bindings/redeem`** | Server **has** `BYRAG_TENANT_PROJECTION_KEY` configured and you called redeem without a service key or OIDC token | Add `X-Byrag-Tenant-Key` (master key, or that tenant's key from `BYRAG_TENANT_SERVICE_KEYS`) or a valid OIDC Bearer token. Token-only redeem works only when the server's `BYRAG_TENANT_PROJECTION_KEY` is unset. |
| **`401` on `byrag-mem`** | Missing or wrong `x-agent-memory-service-key` | Only `byrag-mcp` / `amf-gateway` should call `byrag-mem`; verify `BYRAG_MCP_MEMORY_KEY` / `MEMORY_SERVICE_API_KEY` match. |
| **`403` on `POST /api/tenant/bindings`** | You used a per-tenant key (`BYRAG_TENANT_SERVICE_KEYS`), a native JWT, or an OIDC JWT | Only the **platform master key** (`BYRAG_TENANT_PROJECTION_KEY`) can call `POST/GET/DELETE /api/tenant/bindings`. Use invite flow (Feature B) if you do not hold the master key. |
| **`403` on `POST /api/tenant/users`** | Called with projected credentials (`ProjectionAuth` — service key or external OIDC JWT) | Projected tenants must manage users via `POST /api/tenant/sync/users`. Only native BY_RAG JWTs can call `POST /api/tenant/users` (creates local password users in your tenant). |
| **`403` "Inactive user"** or **"Projected tenant is deactivated"** | User's `external_user_mappings.is_active` or `users.is_active` is `0`, or tenant's `tenant_projections.is_active` is `0` | Reactivate via `POST /api/tenant/sync/users` (`is_active: true`) or `POST /api/tenant/sync/tenants` (`is_active: true`) using master or bound per-tenant service key. Never bypass by creating a local user — that's exactly why `POST /api/tenant/users` returns `403` for projected credentials. |
| **`403` "Service key is bound to a different external_tenant_id"** | Per-tenant key for A used with `X-Tenant-Id: B` (or body `external_tenant_id: B` on redeem) | Use `X-Tenant-Id: A` matching that service key, or obtain a valid key for B / master key. |
| **`403` "Invite is restricted to a specific external tenant."** | Invite was created with `external_tenant_id: "X"` but redeem body says `"Y"` | Redeem with the matching `external_tenant_id` (`X`). Good news: **your token was NOT consumed** by the `403`. |
| **`403` on redeem with native JWT** | Redeemed using a native BY_RAG `Authorization: Bearer` token | Redeem from the external side using `X-Byrag-Tenant-Key` (service key) or an external OIDC JWT — or no header if master projection key is unset. |
| **`404` on `POST /api/tenant/bindings`** | Target `internal_tenant_id` does not exist in `tenants` | Use the exact 32-hex UUID from a native user's `/api/me` (`tenant_id`). Binding never creates new native tenants. |
| **`404` on redeem** | `invite_token` string mistyped / wrong prefix / never issued | Verify you copied the complete `byrag_inv_<64 hex>` string (74 chars total). |
| **`404` on revoke or unbind** | Invite `id` belongs to another tenant, or `external_tenant_id` has no active binding | List your invites via `GET /api/tenant/bindings/invites` (native JWT) or bindings via `GET /api/tenant/bindings` (master key). Cross-tenant revoke intentionally returns `404` (not `403`) to avoid id enumeration. |
| **`409` "internal_tenant_id is already bound to external tenant '...'"** | One-corpus-one-binding rule: native corpus `N` is already bound to a different external tenant | If intentional, `POST /api/tenant/bindings/unbind` the current external tenant first (corpus `N` and data stay safe), then bind/redeem for the new external tenant. **Invites that fail with `409` are NOT consumed.** |
| **`400` "Invite is invalid, expired, revoked, or already used."** | Token already redeemed (single-use), revoked, or expired (`expires_at <= now`) | Issue a fresh invite (`POST /api/tenant/bindings/invites`). Message is deliberately non-enumerating. |
| **`422` "Failed to deserialize the JSON body" / "Invalid request body"** | Wrong JSON field types or missing required fields (e.g. `id` as string instead of int, missing `question`, missing `invite_token`) | Check parameter tables in §8. `id` in revoke is an integer. |
| **`422` `top_k` error on `/api/retrieve`** | Passed `top_k > 20` or `< 1`, or sent `query` instead of `question` (unknown field `query` is also rejected with `422`!) | Field name on `/api/retrieve` is **`question`**, not `query`; `top_k` must be **`1..=20`**. (`context_pack` tool arg is `query` and clamps `doc_top_k` to `20`.) |
| **`422` on `/api/tenant/sync/users`** | `users` empty or `>500` items, or `external_user_id` too long / bad chars | Batch users in chunks of `1..=500`. |
| **`400` "Missing required files: corpus metadata..." on `/api/retrieve`** | That `internal_tenant_id` has no built corpus yet (very common right after unbinding an external tenant, or when projecting to an auto-allocated id) | Confirm you bound to the **intended** native `N` (`GET /api/tenant/bindings` or `/api/me`), or ingest documents first via `POST /api/build` / `/api/jobs/build`. `context_pack` treats this `400` as graceful degradation (`degraded: true`), not an auth failure. |
| **User disabled without `workspace_id` still has access in another workspace** | Was running an older build before tenant-wide propagation, or re-synced `workspace_id` explicitly afterwards while global status is `0`? (Explicit workspace sync cannot override global `0`; global `true` clears it.) | Upgrade to this build — omit `workspace_id` in `/api/tenant/sync/users` for offboarding: it writes `external_user_global_status`, updates all existing workspace mappings, and blocks future JIT workspaces |
| **External user still blocked or still has access after IAM change** | IAM change wasn't pushed to `byrag-rag`, or `byrag-mcp` 20s `/api/me` cache for Bearer tokens | Push `is_active: false` to `/api/tenant/sync/users` (and `tenant` level if offboarding org). For MCP Bearer JWT callers, allow ≤20s cache TTL (or use service-key projection which checks DB every request). |
| **`byrag-mem` returns `422` on tenant/user IDs with dots or slashes** | ID exceeds 200 encoded path bytes, or empty after trim | Note: dots themselves (`.` in `tenant.prod`, `zhang.san@corp.com`) are **supported and safely percent-encoded** as `%2E` on disk. Check length and avoid blank strings; keep clean slugs for `workspace_id` where possible. |
