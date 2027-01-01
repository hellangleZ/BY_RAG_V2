# Memory Tiers, Canonical JSON Schemas & Lifecycle (byrag-mem)

> Companion reference for `byrag-mem` (`/v1/memory/*`) and the memory side of `byrag-mcp`.
> **Document knowledge graph is separate and unchanged:** `byrag-rag`'s `/graph/*` routes,
> Neo4j knowledge graph, ontology and `byrag-mcp`'s `graph_search` / `graph_neighbors` /
> `graph_path` tools have nothing to do with agent memory tiers and are untouched.

## 1. Exactly Three Memory Tiers (Breaking Change)

`byrag-mem` supports **exactly three** memory tiers (`byrag_types::Tier`, `CANONICAL_TIERS`):

| Tier | `memory_kind` | Expected `target` | Visibility | Write mode | Storage path |
|---|---|---|---|---|---|
| `preferences` | `preference` | `preferences` | **Owner-private** (`actor_user_id`) | Upsert by `(owner, key)` (`ReplaceInFile`) | `preferences/<owner>.md` |
| `semantic` | `semantic_fact` | `daily` | **Shared** within `(tenant_id, workspace_id)` (`user_id` is provenance only) | Append (`Append`); optional `supersedes` / `auto_supersede` | `memory/YYYY-MM-DD.md` |
| `stm` | `stm_summary` | `stm` | **Owner-private** (`actor_user_id`), per `conversation_id` | Append (`Append`) rolling summary | `stm/<owner>/<conversation_id>.md` |

### Removed legacy memory tiers (`wm` and `graph`) — HTTP 422

* `Tier::Wm` / `Tier::Graph`, `MemoryKind::WorkingState` (`working_state`) and
  `MemoryKind::KgRelation` (`kg_relation`), `WriteMode::OverwriteFile` and `coerce_state_object`
  are **removed from the code**. There is no "deprecated compatibility tier".
* Requests with `tier: "wm"` or `"graph"` (case-insensitive), `target: "wm"` / `"graph"`, or
  `tiers` containing `"wm"` / `"graph"` are rejected with **HTTP 422**:
  * `/write` → `422` (`"Unsupported tier: wm"` or `"Unsupported target: wm"`), and **zero** `wm/` or `graph/` directories or files are created.
  * `/read` → `422` (`"Unsupported tier: wm"`).
  * `/search` → `422` when `tiers` explicitly lists `"wm"` or `"graph"`.
  * Omitting `tiers` on `/search` searches **only** `preferences`, `semantic` and `stm`.
  * `/retrieve` → each offending query reports lane-level `ok: false`, `error.code: "422"`, `error.message: "Unsupported tier: ..."` without failing other lanes (actor injection treats unknown/removed tiers fail-closed as private).
* `task_id` on `WriteRequest` / `ReadRequest` and `target` on request structs are **kept as
  optional fields solely for serde compatibility** (request structs do **not** set
  `deny_unknown_fields`, so extra keys are ignored too). A non-empty `task_id` on `stm` /
  `semantic` / `preferences` is folded into informational metadata only and **never** routes
  to `wm` or affects lane selection.
* `semantic` is read via `/search` (or `/retrieve` `kind: "search"`). `/read` with
  `tier: "semantic"` returns `422` `"semantic memories are read through search"`.
* **MCP `context_pack` / `memory_write` / `memory_search` / `memory_read`:** passing `"wm"` or
  `"graph"` in `context_pack` `tiers` returns a tool validation error (`Unsupported memory tier
  'wm'; supported tiers: preferences, semantic, stm`) **before any upstream HTTP call**.
  `memory_context` default fanout is `preferences` + `stm` (when `conversation_id` set) +
  `semantic` search only.

### Migration safety on upgrade (pre-existing legacy data never leaks)

Upgraded `byrag-mem` instances pointed at an **existing** Qdrant collection, SQLite index or
data directory that still contains pre-upgrade `wm` / `graph` data are protected at multiple layers:

1. **Qdrant query filter allowlist**: `byrag-vector` always constrains the `tier` payload to
   `["semantic", "private", "stm", "preferences"]` (visibility clause for unprivileged actors:
   `semantic` shared, or `stm`/`preferences` matching `owner_user_id`), and `is_visible` drops
   any non-allowlisted tier (including `wm` and `graph`) **even for admin/owner roles**.
2. **Service-side recall resolution**: `byrag-memory` vector recall passes `tiers =
   ["preferences", "semantic", "stm"]` (intersected with an explicit caller `tiers` filter),
   resolves every returned `entry_id` against its own workspace SQLite index (unknown ids are
   dropped), and re-checks `metadata.tier` and path prefix (`wm/` and `graph/` paths rejected).
3. **SQLite FTS & post-filter allowlist**: SQL `entries.tier IN ('preferences', 'semantic', 'stm')`
   is applied on all searches and `entries_by_ids` lookups.
4. **Rebuild / index sync**: `rows_from_markdown` skips legacy `wm/` and `graph/` directories and
   entries whose `metadata.tier` is not `preferences`/`semantic`/`stm`, so `POST /v1/memory/index/rebuild`
   never re-indexes legacy memory files (or their vectors).

---

## 2. Canonical Memory JSON Schemas

All timestamps in canonical `data` and `metadata` use **ISO 8601 UTC ending in `Z` with second
precision**: `YYYY-MM-DDTHH:MM:SSZ` (e.g. `"2027-01-02T10:15:30Z"`). Input timestamps accept
ISO 8601 / RFC 3339 with `Z` or any offset (`+08:00`, …) and positive Unix epoch seconds
(integer or float), normalized to UTC `Z`.

### 2.1 `preferences` — `data` has EXACTLY 11 keys

```json
{
  "key": "output_language",
  "value": "zh-CN",
  "type": "string",
  "user_id": "alice",
  "valid_from": null,
  "valid_until": null,
  "recorded_at": "2027-01-02T10:00:00Z",
  "created_at": "2027-01-02T09:00:00Z",
  "updated_at": "2027-01-02T10:00:00Z",
  "expires_at": null,
  "entry_id": "f1e2..."
}
```

| Field | Rule |
|---|---|
| `key` | Non-empty string, whitespace-normalized (trim + collapse runs to one space). Source: `data.key` → `metadata.key` → top-level `key` → `"k:v"` string in `data`. |
| `value` | **Native JSON value** (string/number/bool/array/object/null). `"123"` stays string `"123"`; `15` stays number `15`; `true` stays boolean `true`. **Never re-parsed** on read. Source: `data.value` → `metadata.value` / top-level `value` → `data` `"k:v"` value → `content`. |
| `type` | Computed by server from actual `value` type (`string`/`number`/`boolean`/`array`/`object`/`null`); caller-supplied `data.type` is advisory. |
| `user_id` | Owner id (resolved from `actor_user_id` / `user_id` / `metadata.user_id`). |
| `valid_from` / `valid_until` | Business effective window (ISO `...Z` or `null`, default `null`). |
| `recorded_at` / `updated_at` | Server-stamped system record time of this write (`recorded_at == updated_at`). |
| `created_at` | **Preserved from the first version** of `(owner, key)` across upserts (equals `recorded_at` on first write). |
| `expires_at` | Explicit expiry ISO or `recorded_at + ttl_s` (also stored as `expires_at_s` epoch number in `metadata`), `null` when no TTL. |
| `entry_id` | Server-generated entry id. |

**`/read` wire contract (unchanged):**
* `/read` `preferences` without `key` returns a **JSON map `{ "<key>": <native value>, ... }`**.
* `/read` `preferences` with `key` returns **the native JSON value itself** (`null` when absent).
* Search `/search` (and `/retrieve` search lanes) include `data` = the 11-key object above on
  each `preferences` hit and render `snippet` as clean `"{key}: {value}"`.
* Embedding / FTS text includes `{key}: {value}` plus the key so searching either key or value works.

### 2.2 `semantic` — `data` has EXACTLY 15 keys

```json
{
  "text": "支付网关于 23:40 回滚 v4.2 后恢复",
  "category": "fact",
  "tags": ["payment", "incident"],
  "importance": 0.8,
  "source": "distill",
  "user_id": "alice",
  "occurred_at": "2027-01-01T23:40:00Z",
  "valid_from": null,
  "valid_until": null,
  "recorded_at": "2027-01-02T08:00:00Z",
  "created_at": "2027-01-02T08:00:00Z",
  "expires_at": null,
  "supersedes": [],
  "relationship": {
    "subject": "payment-gateway",
    "relation": "deployed_in",
    "object": "sg-cluster-02"
  },
  "entry_id": "a1b2..."
}
```

| Field | Rule (input acceptance → canonical) |
|---|---|
| `text` | Non-blank text. Source: `data.text` → `data` (plain string) → `data.summary` → `content` → compact JSON of `data` (when `data` is a non-null object lacking string `text`, so content is never lost). |
| `category` | `fact` \| `decision` \| `constraint` \| `contract` (default `"fact"`). |
| `tags` | Array of non-empty strings (default `[]`, max 20, each ≤64 chars). |
| `importance` | Number in `0.0..=1.0` (default `0.7`). |
| `source` | Source string (default `"api"`, e.g. `"user"`, `"distill"`). |
| `user_id` | Provenance user id (string; `""` when absent). **`semantic` is workspace-shared, never private-filtered by `user_id`.** |
| `occurred_at` | Business event time ISO `...Z` or `null` (**never fabricated from `recorded_at` when unknown**). |
| `valid_from` / `valid_until` | Validity window ISO or `null` (default `null`; not filtered by default — see `valid_at`). |
| `recorded_at` / `created_at` | Server-stamped UTC `...Z` time the entry was recorded. |
| `expires_at` | Expiry ISO or `null` (see TTL rules). |
| `supersedes` | Array of `entry_id` strings this entry explicitly replaces (default `[]`). |
| `relationship` | `null` (default) or `{ "subject": "...", "relation": "canonical_predicate", "object": "..." }` (exactly 3 keys). |
| `entry_id` | Server-generated entry id (so `data.supersedes` targets can be read directly from hits). |

`row.content` (embedding body, `snippet` and `data.text`) is clean `text`. When `relationship`
is non-null, `subject`/`relation`/`object` tokens are appended to the **FTS/vector index text**
only (not `snippet`/`text`), so searching for an entity name also finds memories about it.

### 2.3 `stm` — `data` AND `/read` items have EXACTLY 15 keys

`stm` `/read` returns a JSON array of items **identical** in key set and values to
`search.hits[].data` and `/retrieve` search `hits[].data` for `stm`:

```json
{
  "summary": "今晚只对灰度集群发布 Helios-Release-V9，不动主生产库。",
  "content": "今晚只对灰度集群发布 Helios-Release-V9，不动主生产库。",
  "covers_from_turn": 1,
  "covers_to_turn": 10,
  "round_id": "10",
  "conversation_id": "conv-1",
  "key_points": ["上限 15%"],
  "occurred_at": "2027-01-02T09:55:00Z",
  "occurred_from": "2027-01-02T09:00:00Z",
  "occurred_to": "2027-01-02T09:55:00Z",
  "recorded_at": "2027-01-02T10:00:05Z",
  "created_at": "2027-01-02T10:00:05Z",
  "expires_at": null,
  "relationship": null,
  "entry_id": "c3d4..."
}
```

* **Primary summary fallback**: `data.summary` → `data` (plain string) → `data.text` →
  `metadata.stm_summary.final_answer` → `metadata.stm_summary.summary` → `metadata.summary` →
  `content` → stringified `data` if `data` is a non-null non-object/non-string value.
  Both `summary` and `content` are set to this text, so old readers of `content` and new readers
  of `summary` both work and downstream summary assembly never sees an empty text field.
* **Metadata compatibility**: canonical fields (`summary`, `covers_from_turn`, `covers_to_turn`,
  `key_points`, `round_id`, `conversation_id`, `relationship`, time fields) are stored at
  top-level `metadata` **and** inside `metadata.stm_summary` (which also carries
  `final_answer: summary` and `content: summary`) so legacy `format_stm_section` readers work.
* **Turn coverage derivation**:
  * Explicit `covers_from_turn` (≥1) and `covers_to_turn` (≥ `covers_from_turn`) win (default `covers_to_turn = covers_from_turn` if only `from` given).
  * Else numeric `round_id = r`: `covers_to_turn = r`, and `covers_from_turn = max(1, r - chunk_rounds + 1)` when positive `chunk_rounds` (or `covered_turns`) is given, else `r`.
  * `round_id` in `data` is stored in `metadata.round_id` (string form when numeric).
* **`occurred_*` span**: `occurred_at` defaults to `occurred_to` when `occurred_at` is omitted
  and `occurred_to` is present; `occurred_from` / `occurred_to` stay `null` unless explicitly given.
* **`/read` order & limit**: items are sorted chronologically (oldest → newest by `created_at`,
  then append order `line`) and filtered for TTL / superseded / `as_of` / `valid_at` before
  `exclude_recent_turns` and before keeping the latest `limit` items (default 15).

### 2.4 `search` / `retrieve` hit outer shape

Every hit on `/v1/memory/search` (`data.hits[]`), and inside `/v1/memory/retrieve` search lanes
(`results[].data.hits[]`), keeps **all established outer fields**:

```text
score, snippet, path, line, entry_id, tier, scope, memory_kind, created_at, metadata
```

and adds **`data`**: the locked 11-key (`preferences`) or 15-key (`semantic` / `stm`) canonical
object above. `metadata` also carries the canonical fields (`text`/`category`/`tags`/`importance`/
`source`/`supersedes`/`relationship` or `summary`/`covers_*`/`stm_summary`) plus `recorded_at`,
`occurred_*`, `valid_*`, `expires_at` and (when superseded) `superseded_by`.

`/retrieve` read lanes (`kind: "read"`) return the exact `/read` `data` payload (`preferences`
map / native value; `stm` array of 15-key items; `semantic` lane `ok: false` code `422`).

### `relationship` normalization

* Shape in `data` and `metadata.relationship`: **`null` or `{"subject": string, "relation": string, "object": string}`** (exactly 3 keys in output; input aliases `predicate` / `rel` → `relation` and `obj` → `object` are normalized; extra keys dropped).
* Input subject/object: trimmed, preserve case (`billing-service` stays `billing-service`).
* Canonical `relation` predicate normalization:
  * English aliases mapped case-insensitively (`"Depends On"`, `"depends-on"`, `"depends on"` → `"depends_on"`, `"hosted in"` → `"hosted_in"`, `"deployed in"` → `"deployed_in"`, etc.) plus Chinese aliases (`"依赖于"`/`"依赖"` → `"depends_on"`, `"托管于"`/`"托管在"`/`"部署于"` → `"hosted_in"`, `"调用"` → `"calls"`, `"使用"` → `"uses"`, `"属于"` → `"belongs_to"`, `"汇报给"` → `"reports_to"`, …).
  * Non-Chinese predicates: lowercased, spaces/hyphens → `_`, repeated `_` collapsed, max 64 chars.
  * Non-mapped CJK predicates: kept verbatim (≤64 chars).
* Preferred vocabulary for extraction: `depends_on`, `calls`, `uses`, `hosted_in`, `deployed_in`, `owned_by`, `reports_to`, `belongs_to`, `part_of`, `caused_by`, `leads_to` (or short snake_case fallback).

### `entity` and `relation` search filters

`SearchRequest` (and `RetrieveQuery` flattened params in `/retrieve` `queries[]`, plus
`byrag-mcp` `memory_search` and `context_pack`) accept:
* **`entity`** (string, ≤256 chars): keeps hits where `relationship` is non-null and
  `relationship.subject == entity` OR `relationship.object == entity` (**case-insensitive
  ASCII comparison**). Entries without `relationship` are excluded when `entity` is set.
  `query` may be `""` (with `entity`/`relation` present) for a pure entity lookup.
* **`relation`** (string, ≤64 chars): canonicalized by the same predicate normalizer
  (`"Depends On"` → `"depends_on"`) and matched exactly against `relationship.relation`.

Both filters run in the post-filter stage on the over-fetched candidate set (so lexical and
vector recall both respect them).

### Supersede and conflict resolution

* **Explicit `supersedes`**: `data.supersedes` or top-level `supersedes` (array of `entry_id`s)
  on `semantic` (and `stm`) write marks those entries with `metadata.superseded_by = <new entry_id>`
  on disk and in the SQLite index in the same write lock.
  * Unknown target ids are ignored idempotently.
  * **Cross-user private guard**: if a target is a private entry (`preferences` / `stm`) belonging
    to another user and the caller is not privileged, the **entire write is rejected with 403
    before any mutation** (the victim's entry is never touched).
* **Automatic default filtering**: entries with non-null/non-empty `metadata.superseded_by` are
  excluded from `/search`, `/read` and `/retrieve` **by default** unless
  `include_superseded: true` is passed. `superseded_by` lives in `metadata` only, never inside `data`.
* **`auto_supersede` (default `false`)**: when `auto_supersede: true` on `tier: "semantic"` and
  `relationship.relation` is one of the **single-valued allowlist**:
  `["hosted_in", "deployed_in", "reports_to", "belongs_to"]` — active (non-superseded,
  non-expired) `semantic` entries in the same `(tenant_id, workspace_id)` with the same
  `relationship.subject` (case-insensitive), same `relationship.relation` and **different**
  `relationship.object` (case-insensitive) are automatically marked `superseded_by`.
  Multi-valued relations (`depends_on`, `calls`, `uses`, etc.) are **never** auto-superseded.
  Write `data` includes `superseded: [<actually superseded entry_ids>]` (omitted when empty).

### Bitemporal & TTL retrieval parameters (`ReadRequest` and `SearchRequest`)

All fields are optional `#[serde(default)]` and work identically inside `/v1/memory/retrieve`
`queries[]` items (flattened `RetrieveQuery.params` are deserialized straight into
`ReadRequest` / `SearchRequest` — never dropped by an intermediate struct):

| Parameter | Meaning ("双时态": system time vs event/valid time) |
|---|---|
| *(default)* | Filters **TTL-expired** (`expires_at_s` / `expires_at` ≤ now) and **superseded** (`metadata.superseded_by` set, unless `include_superseded: true`). Does **not** filter `valid_from`/`valid_until` by default, so future-effective rules aren't mysteriously hidden. |
| `as_of` (ISO string or epoch) | **Record / system time** — "what did we know at `as_of`?": keeps entries with `recorded_at <= as_of` (falls back to `created_at` if `recorded_at` absent). Does not inspect `occurred_*` or `valid_*`. |
| `valid_at` (ISO string or epoch) | **Event / valid time** — "what was true/occurred at `valid_at`?": entry event start (`occurred_from` if set else `occurred_at`) must be `<= valid_at` when set, `valid_from <= valid_at` when non-null, and (`valid_until` is null or `valid_until > valid_at`). Independent of `recorded_at`. |
| `include_superseded` (bool, default `false`) | Include superseded entries (TTL expiry is still always enforced). |

Example proving system vs event time independence: a fact with `occurred_at = "2027-01-01T23:40:00Z"`
recorded at `"2027-01-02T08:00:00Z"`:
* `as_of = "2027-01-01T23:59:00Z"` → **excluded** (not recorded yet at that system time);
* `valid_at = "2027-01-01T23:59:00Z"` → **included** (event happened before `valid_at`, regardless of when recorded);
* `valid_at = "2027-01-01T22:00:00Z"` → **excluded** (event happened after `valid_at`).

**Over-fetch before post-filters**: candidates are over-fetched with
`min(500, max(limit * 5, limit + 100))` before applying TTL / superseded / `as_of` / `valid_at` /
`entity` / `relation` post-filters so callers still receive up to `limit` valid items rather than
under-filled pages.

**TTL & `expires_at`**:
* Default `ttl_s` is `None` — nothing expires by default on any tier.
* `ttl_s` must be a positive integer (`<= 0` → `422`), stored as `metadata.ttl_s` and
  materialized to `metadata.expires_at` (ISO `Z`) and `metadata.expires_at_s` (epoch float/int)
  at `recorded_at + ttl_s`.
* Explicit `expires_at` (ISO string or positive epoch seconds) **wins over `ttl_s`** and stores
  both `expires_at` and `expires_at_s` consistently. Explicit `expires_at` in the past is allowed
  on write (useful for imports/tests) and immediately excluded from retrieval.

---

## 3. Tolerant Format Salvage & Audit Flags (`format_repaired`)

Memory is primarily consumed by LLMs as text. **LLM JSON format flaws never cause loss of
meaningful memory content** — fields are salvaged locally, never 422-failing over salvageable issues.

### 422 hard rejections (ONLY these)
1. **Removed memory tiers / targets**: `tier: "wm"`, `tier: "graph"` (or uppercase variants),
   `tiers` explicitly listing `"wm"` / `"graph"`, or `target: "wm"` / `"graph"`.
2. **Truly blank/missing primary text after ALL fallbacks** (`semantic` has no non-blank `text`
   from `data.text` / `data` string / `data.summary` / `content` / stringified `data`; `stm` has no
   non-blank summary from any fallback; `preferences` has no `key` anywhere).
3. **Malformed HTTP envelope / JSON**: non-JSON body or non-object body (`400`), missing/blank
   `tenant_id` or `workspace_id` (`400`), invalid `ttl_s <= 0` (`422`), invalid `entity` (>256
   chars or empty string when provided) or `relation` (>64 chars or empty) filter (`422`), invalid
   `as_of` / `valid_at` query parameter timestamp (`422`).

### Field-level salvage table (HTTP 200 + canonical `data`)

| Field | Salvage behavior (never 422) |
|---|---|
| Timestamps (`occurred_at`, `occurred_from`, `occurred_to`, `valid_from`, `valid_until`, `expires_at`) on write | Valid ISO 8601/RFC3339 or positive epoch → UTC `YYYY-MM-DDTHH:MM:SSZ`; unparseable string (`"昨晚十一点"`, `"yesterday"`), bool/array/object → `null`. |
| Inverted windows | `valid_from >= valid_until` → both `null`; `occurred_from > occurred_to` → both `null`; `covers_to_turn < covers_from_turn` or `< 1` → both coverage fields `null`. |
| `category` | Trimmed case-insensitive match; synonyms mapped (`rule`/`rules` → `constraint`, `choice` → `decision`, `interface`/`schema` → `contract`); unknown or non-string → `"fact"`. |
| `tags` | Array → non-empty strings (max 20, ≤64 chars); single string (`"release, canary"` or `"ops"`) → split on comma/whitespace; else `[]`. |
| `importance` | Number or numeric string (`"0.8"` → `0.8`) clamped to `0.0..=1.0` (`1.5` → `1.0`, `-1` → `0.0`); non-numeric → `0.7`. |
| `key_points` | Array of strings → kept (max 30); else `[]`. |
| `relationship` | Object with valid `subject` and `object` (alias `obj`) and missing/blank `relation` → `relation = "related_to"` (canonicalized); 3-token string `"A rel B"` → parsed triple; any other non-null string/shape → `relationship: null` (raw string stashed in `metadata.relationship_text`); missing `subject`/`object` → `null`. |
| `data` type | `WriteRequest.data` is `Option<Value>` (also accepts alias `json`), so `data` as string/number/array/object never fails serde deserialization. `data` plain string → used as text/summary (or `"k:v"` split for `preferences`). Object without `text`/`summary` → stringified compact JSON so text is never lost. |

### Audit marker `metadata.format_repaired` / `metadata.format_notes`

Validation and normalization live in `byrag-types/src/canonical.rs` (`validate_data_for_tier`,
`validate_write_input`, `normalize_preference` / `normalize_semantic` / `normalize_stm`,
`normalize_relationship_lenient`).
* When strict inspection finds format issues on provided non-null fields that had to be repaired,
  `metadata.format_repaired = true` and `metadata.format_notes = ["...", ...]` (up to 5 short
  reason strings). `superseded_by` and audit fields live in `metadata` **only**, never inside `data`.
* Clean canonical input (or clean legacy `content` / `metadata` without flawed fields) yields
  `metadata.format_repaired = false` and omits `format_notes`.

### Standalone format validation script

`scripts/validate_memory_format.py` (Python 3 stdlib `urllib.request` only, **no pip deps**, never
prints or hardcodes secrets) verifies all three buckets end-to-end against a running `byrag-mem`
and deletes everything it writes in a `finally` block (leaving zero test data):

```bash
BYRAG_MEM_URL=http://127.0.0.1:8010 \
MEMORY_SERVICE_API_KEY="$MEMORY_SERVICE_API_KEY" \
python3 scripts/validate_memory_format.py
```

* **Bucket A (clean canonical)**: exact 11/15/15 `data` keys, native JSON value types, `format_repaired == false`, `relationship: null` default, `entity`/`relation` filter, `exclude_recent_turns` on `/read`, STM `/read` items = search `data`.
* **Bucket B (LLM messy inputs, 8+ cases)**: HTTP 200, original text preserved & retrievable via `/search` and `/retrieve`, exact 11/15/15 `data` keys with canonical types, `format_repaired == true` and non-empty `format_notes`.
* **Bucket C (hard rejections)**: `tier: "wm"`, `tier: "graph"`, blank content with no fallback, missing preference key, and `/search` `tiers: ["wm"]` all return **HTTP 422** and persist zero garbage entries.
* Exit code `0` when all pass, `1` on any failure (`2` when API key env missing).

---

## 4. `exclude_recent_turns` (zero-overlap STM cache helper)

Supported on `/v1/memory/read` (`stm`), inside `/v1/memory/retrieve` `read` queries, and as a
`context_pack` tool argument (also accepts alias `skip_recent` in `byrag-mem` bodies):

Semantics for `exclude_recent_turns: N` (`N > 0`):

1. Filter candidates by lifecycle (TTL, superseded, `as_of`, `valid_at`) and visibility, then
   **sort chronologically ascending (oldest → newest)** by `(created_at, path, line)`.
2. If at least one surviving entry has numeric turn coverage (`covers_to_turn` derived from
   `covers_to_turn` or numeric `round_id`), let `max_turn` be the maximum end-turn across all
   surviving entries of that `(owner, conversation_id)`. Keep **only** entries with explicit
   `covers_to_turn <= max_turn - N` — i.e. summaries whose coverage ends strictly **before** the
   excluded recent window `[max_turn - N + 1, max_turn]`.
   * Entries that **partially overlap** (e.g. `covers 9..12` when `max_turn - N = 9`) are
     **excluded** — zero overlap with the agent's last-N-turns raw history window is guaranteed.
   * Entries without numeric turn coverage are also excluded when `max_turn` is known.
3. If **no** surviving entry has numeric turn coverage, fall back to skipping the last
   `min(N, len)` items by count.
4. Apply `limit` (default 15) keeping the latest `limit` items; return order remains
   **chronological (oldest → newest)**.

Example: entries covering `1..3`, `4..6`, `7..9`, `10..12` with `max_turn = 12` and
`exclude_recent_turns = 3` → cutoff `12 - 3 = 9` → returns summaries covering `1..3`, `4..6`,
`7..9` and excludes `10..12` (and any partial entry like `9..12`).

---

## 5. `byrag-mcp` Integration Summary

* **`context_pack`**:
  * `SUPPORTED_TIERS` = `["preferences", "semantic", "stm"]`, advertised as JSON Schema `enum`
    on `tiers.items`.
  * `tiers: ["wm"]` or `["graph"]` → rejected with validation error (`-32602` over MCP, or tool
    error) with message `Unsupported memory tier '<t>'; supported tiers: preferences, semantic, stm`
    and **zero** upstream HTTP calls.
  * Default lanes: `preferences` (read), `stm` (read when `conversation_id` given, else search),
    `semantic` (search). Zero `wm` / `graph` lanes in the request and zero `wm` / `graph` sections
    in `<memory_context>` (defensive output filter also skips any stray `wm`/`graph` items).
  * New optional args: `as_of` (ISO 8601 validated, placed inside **each `queries[]` item**, never
    on the `RetrieveRequest` envelope), `exclude_recent_turns` (integer ≥ 0, placed on the `stm`
    read query), `entity` and `relation` (placed on search queries).
  * `structuredContent.memories[]` items carry `{lane, tier, text, score?, source?, entry_id?, summary?, relationship?, occurred_at?, recorded_at?}` — text uses clean canonical summary/text/value (never raw metadata JSON blobs).
* **`memory_context`** (non-gateway default): lanes are `preferences` (read, limit 50), `stm`
  (read, limit 2, only with `conversation_id`), `semantic` (search, top_k 5). Rendered STM items
  show clean summary text.
* **`memory_write` / `memory_search` / `memory_read`**:
  * `tier` schema `enum` = `["preferences", "semantic", "stm"]` (`memory_read` `tier` enum
    `["preferences", "stm"]`, description points `semantic` to `memory_search`).
  * Removed `wm`-only tool params (`task_id`, `subject`, `relation`, `obj` on write/read — note
    `relation` is retained on `memory_search` with its new meaning: canonical relationship predicate filter).
  * `memory_write` accepts `data` (`object` or any JSON value via `Param::any`) plus canonical
    time/relationship/auto_supersede/supersedes fields; required = `["tier"]` plus body rule
    (`content` or `data`).
  * `memory_search` adds `entity`, `relation`, `as_of`, `valid_at`, `include_superseded`.
  * `memory_read` adds `exclude_recent_turns`, `include_superseded`, `as_of`, `valid_at`.
* **Document knowledge graph untouched**: `graph_search`, `graph_neighbors` and `graph_path`
  remain in `tools/list` and continue calling `byrag-rag`'s `/graph/*` Neo4j endpoints.
