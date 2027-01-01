# 企业租户投影与用户同步（Tenant Projection & User Sync）

English | [简体中文](TENANT_PROJECTION_AND_SYNC.zh-CN.md)

**适用对象：** 已经拥有自有租户 / 工作空间（workspace）/ 用户体系的企业或软件系统 —— 例如 **AMF（Agent-MemoryForge）**、企业内部 IAM、Keycloak、Auth0 或多租户 SaaS 控制面 —— 希望把文档、检索语料和知识图谱存储切换到 **BY_RAG**（即“把租户体系投影到 BY_RAG 去”），而**不需要在 BY_RAG 里逐个创建本地账号和密码**。

启用企业租户投影后，外部软件可以直接调用 BY_RAG 的所有受保护接口（`/api/retrieve`、`/api/query`、`/graph/*`、`/api/build`、`/api/jobs/*`、`/api/corpus/stats`、`/api/tenant/users` 等），支持两种身份接入方式：

1. **服务密钥投影请求头**（`X-Byrag-Tenant-Key` + `X-Tenant-Id`，可选 `X-Workspace-Id`、`X-Actor-User-Id`）；
2. **外部 OIDC JWT**（`Authorization: Bearer <RS256/ES256/EdDSA token>`），由 BY_RAG 直接从企业 IdP 的 JWKS 端点获取公钥验签。

两种方式会解析到**完全相同**的内部 `Principal { username, tenant_id }`，并且在**每一次请求**上都强制检查 `is_active` 状态。

---

## 1. 架构图

```
 +-----------------------------------+         +-----------------------------------+
 | 外部租户系统                       |         | 浏览器 / 终端用户客户端             |
 | （AMF 后端、企业 IAM、SaaS 应用）   |         | （已通过 SSO/OIDC 登录的用户）       |
 +----------------+------------------+         +------------------+----------------+
                  |                                               |
                  | X-Byrag-Tenant-Key: <主密钥或租户专属密钥>       | Authorization: Bearer <OIDC JWT>
                  | X-Tenant-Id: <外部租户 ID>                     | （含 iss、aud、exp、tenant_id、sub）
                  | X-Workspace-Id: <工作空间> （可选）             |
                  | X-Actor-User-Id: <用户 ID> （可选）             |
                  v                                               v
 +---------------------------------------------------------------------------------------+
 | byrag-rag  require_auth 中间件（所有受保护路由统一经过这一个鉴权入口）                     |
 |   1. 携带 Bearer Token：                                                              |
 |        a) BY_RAG 原生 HS256 JWT   -> 检查 users.is_active -> 得到 Principal            |
 |        b) 已配置的外部 OIDC JWKS  -> 仅允许非对称算法（RS/ES/EdDSA），严格校验           |
 |                                     iss / aud / exp / 签名 -> 提取租户/用户/工作空间 claim|
 |   2. 携带 X-Byrag-Tenant-Key（且无 Authorization 头）：                               |
 |        - 常量时间比对 BYRAG_TENANT_PROJECTION_KEY（平台主密钥，可投影任意 X-Tenant-Id）  |
 |          或 BYRAG_TENANT_SERVICE_KEYS[external_tenant_id]（越权租户返回 403）           |
 |   3. 仅携带 X-Tenant-Id 而无密钥/JWT -> 一律返回 401（即使 BYRAG_ALLOW_ANON=1 也一样）  |
 |   4. 任何已出示但无效的凭证          -> 返回 401/403，绝不降级为匿名访问                 |
 +-------------------------------------------+-------------------------------------------+
                                             v
 +---------------------------------------------------------------------------------------+
 | 确定性映射与投影存储（位于 AUTH_DB_PATH / auth.db 内的 SQLite 表）                        |
 |                                                                                       |
 |   (external_tenant_id, workspace_id) --BYRAG_TENANT_WORKSPACE_ISOLATION-->             |
 |        separate（默认）：每个 (租户, 工作空间) -> 各自独立的 internal_tenant_id         |
 |        shared：               同一租户下所有工作空间 -> 共享同一个 internal_tenant_id  |
 |        -> tenant_projections 表 + tenants(id = internal_tenant_id) 行                   |
 |                                                                                       |
 |   (internal_tenant_id, external_user_id)                                              |
 |        -> local_username = "ext_" + hex(SHA-256)[0..48]                               |
 |        -> external_user_mappings（is_active）+ users（username, is_active）            |
 |        -> 未传 actor_user_id 时：local_username = "svc_" + hex(SHA-256)[0..48]         |
 +-------------------------------------------+-------------------------------------------+
                                             v
                          Principal { username: local_username,
                                      tenant_id: internal_tenant_id }
                                             |
        +------------------------------------+------------------------------------+
        v                                    v                                    v
  SQLite FTS5 语料库                   Qdrant 向量库                       Neo4j / 图谱
  <TENANT_DATA_ROOT>/                 向量检索 payload 过滤条件            按 tenant_id 隔离的
  <internal_tenant_id>/...            `tenant_id == internal`              节点与查询语句
        |                                    |                                    |
        +-------- 现有全部 Handler 共用同一个 Principal，天然按租户隔离 --------+
```

**为什么在 `require_auth` 层统一接入：** `byrag-rag` 所有受保护路由都通过 `require_auth` 中间件鉴权，并从请求扩展中读取 `Principal`（`principal_from_extensions`）。在这个唯一边界完成外部身份投影后，文档入库、检索、异步任务、语料库、图谱读写和租户用户列表全部自动使用投影后的 `tenant_id` —— 不依赖逐个修改 Handler，因此不存在某个接口漏传 `tenant_id` 而越权读取其它租户数据的风险。

---

## 2. 环境变量配置

所有配置在 `byrag-rag-server` 启动时从环境变量读取（修改后需重启服务进程）。所有密钥均包装在 BY_RAG 的 `Secret` 类型中，`Debug` 打印、日志和 `/api/health` 均显示为 `<redacted>`，绝不泄露明文。

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `BYRAG_TENANT_PROJECTION_KEY` | 未设置 | **平台主服务密钥。** `X-Byrag-Tenant-Key` 等于该值时，可投影**任意** `X-Tenant-Id`，并拥有 `/api/tenant/sync/*` 的全部管理权限。 |
| `BYRAG_TENANT_SERVICE_KEYS` | 未设置 | JSON 对象，格式为 `{"外部租户ID": "密钥"}`，例如 `{"acme-corp":"key-acme","beta-corp":"key-beta"}`。每个租户专属密钥**只能**操作其绑定的 `external_tenant_id`（不匹配返回 **403**）。 |
| `BYRAG_TENANT_WORKSPACE_ISOLATION` | `separate` | 工作空间隔离模式：`separate`（每个 `(tenant, workspace)` 拥有独立的内部租户语料与图谱，默认更安全）或 `shared`（同一外部租户的所有工作空间共享同一内部租户知识库）。 |
| `BYRAG_OIDC_PROVIDERS` | 未设置 | 外部 OIDC Provider 的 JSON 数组（字段见下表），支持同时配置多个 Issuer。 |
| `BYRAG_OIDC_ISSUER` | 未设置 | 单 Provider 快捷配置的 Issuer URL（`iss`）。若 `BYRAG_OIDC_PROVIDERS` 已包含相同 Issuer，则不会重复添加。 |
| `BYRAG_OIDC_AUDIENCE` | 未设置 | 单 Provider 快捷配置期望的 `aud`（支持逗号分隔多个）。使用 `BYRAG_OIDC_ISSUER` 时必填。 |
| `BYRAG_OIDC_JWKS_URL` | `<issuer>/.well-known/jwks.json` | 单 Provider 快捷配置的 JWKS 地址。 |
| `BYRAG_OIDC_TENANT_CLAIM` | `tenant_id` | 单 Provider 快捷配置中读取外部租户 ID 的 claim 名（当值为默认 `tenant_id` 且 JWT 中不存在时，依次回退查找 `tid`、`org_id`）。 |
| `BYRAG_OIDC_WORKSPACE_CLAIM` | 未设置 | 单 Provider 快捷配置中读取外部工作空间 ID 的可选 claim 名。 |

### `BYRAG_OIDC_PROVIDERS` 数组元素字段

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

| 字段 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `issuer` | 是 | — | 必须与 JWT 的 `iss` 完全一致（尾部 `/` 会统一规范化）。未验签的 `iss` **仅**用于选择配置，随后会完整校验签名、`iss`、`aud`、`exp`。 |
| `audience` / `audiences` | 是 | — | 字符串、数组或逗号分隔字符串。JWT 的 `aud` 必须包含其中之一。 |
| `jwks_url` | 否 | `<issuer>/.well-known/jwks.json` | 返回标准 JWK Set（`{"keys":[...]}`）的 HTTPS 地址。 |
| `tenant_claim` | 否 | `tenant_id` | 外部租户 ID 的 claim 名。默认 `tenant_id` 不存在时自动回退到 `tid`（Azure AD）或 `org_id`（Auth0）。 |
| `workspace_claim` | 否 | 不设置 | 可选的工作空间 ID claim 名。不设置则投影到租户级内部空间。 |
| `user_claim` | 否 | `sub` | 外部用户 ID 的 claim 名（标准 OIDC 使用 `sub`）。 |
| `leeway_secs` | 否 | `30` | `exp` 与 `nbf` 校验允许的时钟偏差秒数。 |
| `jwks_cache_ttl_secs` | 否 | `300` | JWKS 缓存时间（秒）。遇到**未知 `kid`**（密钥轮换）时，会在 TTL 到期前立即触发一次由互斥锁串行保护的 JWKS 刷新。 |

### 服务端环境变量配置示例

```bash
export BYRAG_TENANT_PROJECTION_KEY="$(openssl rand -hex 32)"
export BYRAG_TENANT_SERVICE_KEYS='{"acme-corp":"请替换为ACME专属密钥"}'
export BYRAG_TENANT_WORKSPACE_ISOLATION="separate"
export BYRAG_OIDC_PROVIDERS='[{"issuer":"https://idp.example.com/realms/corp","audience":"byrag-api","jwks_url":"https://idp.example.com/realms/corp/protocol/openid-connect/certs","tenant_claim":"tenant_id","workspace_claim":"workspace_id"}]'
# BY_RAG 自身的 JWT 签名密钥保持独立：
export BYRAG_AUTH_SECRET_KEY="$(openssl rand -hex 32)"
```

---

## 3. 请求头说明

| 请求头 | 是否必填 | 说明 |
|---|---|---|
| `X-Byrag-Tenant-Key` | 服务密钥投影时必填 | 平台主密钥或 `BYRAG_TENANT_SERVICE_KEYS` 中配置的租户专属密钥。 |
| `X-Tenant-Id` | 非 sync 路由使用服务密钥时必填；`/api/tenant/sync/*` 上可选 | **外部**系统中的租户 ID（`1..=200` 字符，不能包含控制字符）。**不需要**满足 BY_RAG 本地 `validate_tenant_id` 的字符限制 —— 中文、点号、`@` 或超长字符串都会被确定性哈希映射为合法的内部 ID。 |
| `X-Workspace-Id` | 可选 | 外部工作空间 ID（`1..=200` 字符，不能包含控制字符）。 |
| `X-Actor-User-Id` | 可选 | 外部用户 ID，例如 `alice.chen@corp.com`、`user.123`、`zhang.san`。不传时使用该租户的租户级服务主体（`svc_<hash>`）。**如果下游涉及按用户隔离的私有记忆（如 `byrag-mem` 的个人记忆分层），则必须传该头。** |

`byrag-rag` **绝不会**把 `X-Byrag-Tenant-Key`、`X-Tenant-Id` 等入站请求头透传给上游 LLM、Embedding、Reranker、Qdrant 或 Neo4j 客户端（出站客户端只构造自身固定的请求头集合）。接口响应中也绝不会返回密码哈希或密钥明文。

---

## 4. 确定性映射规则

### 4.1 `(external_tenant_id, workspace_id)` → `internal_tenant_id`

每个内部 `internal_tenant_id` 都严格满足 `^[A-Za-z0-9_-]{1,64}$`（`validate_tenant_id`），保证磁盘目录（`<TENANT_DATA_ROOT>/<internal_tenant_id>/`）、Qdrant 过滤条件（`tenant_id == internal_tenant_id`）以及图谱 source 前缀绝对合法、无路径穿越风险。

* **干净的租户 ID 且为租户级或 shared 模式**：若 `external_tenant_id` 匹配 `^[A-Za-z0-9_-]{1,40}$`（且不是保留字 `anonymous`），并且 `workspace_id` 为空**或**当前生效隔离模式为 `shared`，则直接映射：
  ```
  internal_tenant_id = external_tenant_id          # 例如 "corp-alpha" -> "corp-alpha"
  ```
* **其他情况**（`separate` 模式下带 `workspace_id`，或包含中文/超长/点号/特殊符号）：
  ```
  clean_prefix = external_tenant_id 中 [A-Za-z0-9_-] 的前 <=48 个字符（若为空则为 "ext"）
  hash8        = SHA-256("{len(tenant)}:{tenant}|{len(ws)}:{ws}") 的前 8 位十六进制
  internal_tenant_id = "{clean_prefix}_{hash8}"      # 最长 48 + 1 + 8 = 57 字符 <= 64
  ```
  哈希原文使用**长度前缀编码**（`len:value|len:value`），彻底避免分隔符歧义：`("a_b", "c")` 与 `("a", "b_c")` 参与哈希的字符串分别是 `3:a_b|1:c` 和 `1:a|3:b_c`，必然得到不同的 `internal_tenant_id`。

* **保留字与冲突保护**：
  - `anonymous` 永不分配给投影租户（避免与 `BYRAG_ALLOW_ANON` 的匿名租户冲突）。
  - 自动推导**绝不会**抢占已存在的本地原生（非投影）租户 ID 或其它外部投影已占用的内部 ID：发生碰撞时按 `#retry:1`、`#retry:2`… 确定性重算哈希。
  - `tenant_projections` 表对 `internal_tenant_id` 建有 **UNIQUE** 唯一索引，确保两个不同的外部映射不会意外指向同一个内部语料目录。

### 4.2 工作空间隔离模式（`separate` vs `shared`）

| 模式 | 行为 | 适用场景 |
|---|---|---|
| `separate`（**默认**） | 每个 `(external_tenant_id, workspace_id)` 映射到不同的 `internal_tenant_id`。默认情况下，工作空间 `w2` 读不到 `w1` 上传的文档、检索结果和图谱（除非管理员显式配置共享映射）。不传 `workspace_id` 时使用租户级键 `''`。 | 企业内部按团队/部门/项目划分工作空间，默认要求彼此知识库严格隔离。 |
| `shared` | 同一外部租户的所有工作空间共享租户级映射（`tenant_projections` 中 `external_workspace_id = ''`），使用同一个 `internal_tenant_id`。 | 全公司统一共享一套文档知识库。 |

### 4.3 `external_user_id` → BY_RAG 本地 `Principal.username`

```
local_username = "ext_" + hex_lower(SHA-256("{len(internal_tenant_id)}:{internal_tenant_id}|{external_user_id}"))[0..48]
```

* 长度固定为 52 个字符（`4 + 48`），完全符合 `is_valid_username`（`[A-Za-z0-9_.@+-]{3,64}`）。
* 因为哈希输入包含 `internal_tenant_id`，**租户 A** 和 **租户 B** 各自同步同名外部用户 `alice` 或 `alice.chen@corp.com` 时，会得到**不同**的 `local_username` —— 永远不会撞库 `users.username UNIQUE` 全局唯一约束，也不会与人类注册的普通用户名冲突。
* 同时在 `users` 表中写入对应行（`INSERT ... ON CONFLICT DO NOTHING`），密码字段使用一个**密码学随机生成的 192 位秘密值**做 bcrypt 哈希（该随机值本身**不保存也不返回**，因此投影用户无法通过密码登录暴力破解，只能通过投影方式接入）。
* 返回给后续所有 Handler 的 `Principal` 为 `Principal { username: local_username, tenant_id: internal_tenant_id }`。由于 `local_username` 在 `users` 表中真实存在，`/api/me`、`/api/jobs`、图谱接口和 `/api/tenant/users` 都能无缝正常工作。
* 未提供 `X-Actor-User-Id` 时（纯后端服务密钥调用），`username` 为该 `internal_tenant_id` 对应的 `svc_<48位hex>`。

> **关于同步字段 `role` 的说明：** 用户同步中的 `role`（如 `member`、`admin`）仅作为描述性标签保存在 `external_user_mappings.role` 中。BY_RAG **不会**因为外部传了 `role: "admin"` 就授予 BY_RAG 平台管理员权限。跨租户同步权限完全由服务密钥（主密钥 / 租户密钥绑定关系）或租户归属明确的本地 JWT 决定。

### 4.4 停用（deactivate）立即生效

在**每一次**投影请求上，`byrag-rag` 都会检查：
1. 对应 `tenant_projections.is_active == 1` —— 否则返回 **HTTP 403**；
2. 对应 `(internal_tenant_id, external_user_id)` 的 `external_user_mappings.is_active == 1` —— 否则返回 **HTTP 403 `Inactive user`**；
3. 对应 `users.username = local_username` 的 `users.is_active == 1` —— 否则返回 **HTTP 403**。

通过 `/api/tenant/sync/users` 设置 `is_active: false` 会**同时**把 `external_user_mappings.is_active` 和 `users.is_active` 置为 `0`。因此：
* 正在飞行中的携带 `X-Actor-User-Id: <已停用用户>` 的服务密钥请求，下一次请求立即收到 **403**；
* 该用户手中**尚未过期的外部 OIDC JWT** 同样立即收到 **403**；
* 即使是给该本地用户签发的 **BY_RAG 原生 HS256 JWT** 也会立即收到 **403**（因为 `AuthStore::authenticate` 同样检查 `users.is_active`）；
* 重新发送 `is_active: true` 会同时恢复上述三处状态。同步接口（`/api/tenant/sync/*`）在入口处只校验服务密钥本身（以及租户专属密钥的绑定范围），不预先要求目标租户/目标用户处于启用状态，因此主密钥即使在请求头中带上已停用租户的 `X-Tenant-Id` 也能正常调用同步接口完成重新启用（普通业务路由如 `/api/me` 在恢复前仍会保持返回 403）。

---

## 5. 同步 API（`/api/tenant/sync/*`）

所有 4 个同步接口都要求**显式凭证**，**即使 `BYRAG_ALLOW_ANON=1` 也绝不允许匿名访问**。

**授权规则（`SyncCallerScope`）：**
* **`X-Byrag-Tenant-Key` = 平台主密钥**：可操作所有外部租户。设置 `internal_tenant_id` 显式覆盖值也必须使用主密钥。
* **`X-Byrag-Tenant-Key` = 租户专属密钥**（来自 `BYRAG_TENANT_SERVICE_KEYS`）：严格绑定到自身 `external_tenant_id`。请求中不传 `external_tenant_id` 时自动使用其绑定租户；传入其它 `external_tenant_id` 则返回 **403**。
* **`Authorization: Bearer <BY_RAG 原生用户 JWT>`**：本地用户可以查看/同步 `internal_tenant_id` 等于该用户自身 `Principal.tenant_id` 的外部租户投影。匿名身份或不属于该内部租户的请求返回 **401/403**。

| 方法与路径 | 功能 |
|---|---|
| `POST /api/tenant/sync/tenants` | 创建/更新外部租户（或工作空间）投影，并确保对应的 `tenants` 行存在。 |
| `GET /api/tenant/sync/tenants` | 列出当前凭证可见的租户投影（主密钥看全部；租户专属密钥只看自己绑定的租户；本地 JWT 只看其内部租户下的投影）。可选查询参数 `?external_tenant_id=...`。 |
| `POST /api/tenant/sync/users` | 批量幂等同步用户（每次 1..=500 个；超过 500 返回 **422**）。 |
| `GET /api/tenant/sync/users?external_tenant_id=...&workspace_id=...` | 列出已同步的外部用户，包含 `is_active`、`role`、`local_username`、`created_at`、`updated_at`。租户专属密钥可不传 `external_tenant_id`。 |

### 5.1 `POST /api/tenant/sync/tenants`

请求体：
```json
{
  "external_tenant_id": "acme-corp",
  "workspace_id": "engineering",
  "name": "Acme Corp",
  "workspace_isolation": "separate",
  "is_active": true
}
```
除 `external_tenant_id` 外所有字段均可选（`workspace_isolation` 默认取服务端 `BYRAG_TENANT_WORKSPACE_ISOLATION` 配置）。

响应（`200 OK`）：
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

如需企业统一知识库，推荐在创建投影时指定 `"workspace_isolation": "shared"`（此时映射存储在 `external_workspace_id = ''` 下），或将服务端环境变量 `BYRAG_TENANT_WORKSPACE_ISOLATION` 设为 `shared`。已有投影行的 `internal_tenant_id` 不可更改，也不能指向 `anonymous` 或已存在的非投影原生租户。

### 5.2 `POST /api/tenant/sync/users`

请求体：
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

* `external_user_id` 必填，非空，长度 `<= 200` 字符，不能包含控制字符或 NUL。
* `is_active` 可选，默认 `true`。
* 每批最多 500 人（`> 500` 返回 **422**；空数组返回 **422**）。更多用户请按每批 500 分片同步，重复调用幂等安全。

响应（`200 OK`）：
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

响应（`200 OK`）：
```json
{
  "external_tenant_id": "acme-corp",
  "internal_tenant_id": "acme-corp_2ae1dc93",
  "internal_tenant_ids": ["acme-corp_2ae1dc93"],
  "users": [
    {
      "external_user_id": "alice.chen@corp.com",
      "internal_tenant_id": "acme-corp_2ae1dc93",
      "local_username": "ext_9b3...<48位hex>",
      "is_active": true,
      "role": "member",
      "created_at": "2027-01-02T01:00:00+00:00",
      "updated_at": "2027-01-02T01:00:00+00:00"
    }
  ]
}
```

---

## 6. 端到端 `curl` 示例

先设置环境变量（生产密钥请通过密钥管理系统注入环境变量，不要硬编码在脚本或提交到仓库）：
```bash
export BYRAG_URL="http://127.0.0.1:18000"
export PROJ_KEY="<你的 BYRAG_TENANT_PROJECTION_KEY>"
export ACME_KEY="<acme 专属租户密钥>"
```

### 6.1 创建租户投影
```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/tenants" \
  -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "name": "Acme Corp"}'
```

### 6.2 批量用户同步 + 停用 / 恢复
```bash
# 批量同步用户（邮箱、带点 ID 均可直接作为 external_user_id）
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

# 立即停用 zhang.san
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "users": [{"external_user_id": "zhang.san@corp.com", "is_active": false}]}'

# 恢复 zhang.san
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "users": [{"external_user_id": "zhang.san@corp.com", "is_active": true}]}'
```

### 6.3 通过服务密钥投影入库文档
使用 `/api/build` JSON 格式 `{documents: [{name, text}], chunk_sizes, generate_questions, use_bm25}` 或 multipart 上传。注意 `/api/retrieve` 的请求字段名是 `"question"`（**不是** `"query"`），`top_k` 范围为 1..=20。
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

### 6.4 通过服务密钥投影检索
```bash
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "X-Actor-User-Id: alice.chen@corp.com" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR ingestion quorum", "top_k": 5, "use_graph": false, "auto_route": false}'
```

### 6.5 通过外部 OIDC JWT 检索
```bash
OIDC_JWT="<由 https://idp.example.com 签发、aud=byrag-api 且 tenant_id=acme-corp 的 JWT>"
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "Authorization: Bearer $OIDC_JWT" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR ingestion quorum", "top_k": 5, "use_graph": false, "auto_route": false}'
```

### 6.6 查看当前投影身份（`/api/me`）
```bash
curl -sS "$BYRAG_URL/api/me" \
  -H "X-Byrag-Tenant-Key: $ACME_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Actor-User-Id: alice.chen@corp.com"
```

---

## 7. 与 `byrag-mcp` `context_pack` 及 `byrag-mem` 的协同

`byrag-mcp` 中的 `context_pack` 工具支持通过投影请求头连接 `byrag-rag`（以及 AMF 中的文档检索扇出）。配置时请保持两端一致：

| 组件 | 配置项 | 行为说明 |
|---|---|---|
| `byrag-mcp` | `BYRAG_MCP_RAG_PROJECTION_KEY` | 调用 `byrag-rag` 时设置请求头 `X-Byrag-Tenant-Key`（需等于 `byrag-rag` 的 `BYRAG_TENANT_PROJECTION_KEY` 或 `BYRAG_TENANT_SERVICE_KEYS` 中该租户的密钥）。 |
| `byrag-mcp` | `BYRAG_MCP_TENANT_ID` 或工具参数 `tenant_id` | 设置发往 `byrag-rag` 的 `X-Tenant-Id`，同时作为外部租户上下文传给 `byrag-mem`。 |
| `byrag-mcp` / `context_pack` | 工具参数 `workspace_id` / `actor_user_id` | 透传时设置 `X-Workspace-Id` 和 `X-Actor-User-Id`（AMF PR #7 的文档扇出已使用 `X-Byrag-Tenant-Key`、`X-Tenant-Id`、`X-Workspace-Id`、`X-Actor-User-Id` 四个请求头，请求体为 `{"question": q, "top_k": top_k}`）。 |

由于 `byrag-mcp` 把**同一个外部 `tenant_id`** 分别传给 `byrag-mem` 和 `byrag-rag` 的 `X-Tenant-Id`，外部租户命名空间在私有记忆（`byrag-mem`）与文档/图谱 RAG（`byrag-rag`）之间保持完全一致；而在 `byrag-rag` 内部，该外部租户 ID 会被确定性地投影为符合 `validate_tenant_id` 规则的 `internal_tenant_id`。

> **用户级私有记忆提示：** 涉及用户个人记忆隔离的调用请务必传递 `X-Actor-User-Id`。未传 `X-Actor-User-Id` 时，`byrag-rag` 使用租户级 `svc_<hash>` 主体（适合共享文档知识库，不适合按个人隔离的私有记忆场景）。

---

## 8. 安全规则与威胁模型

1. **绝不单独信任 `X-Tenant-Id`。** 只要请求带有 `X-Tenant-Id` 而没有有效的 `X-Byrag-Tenant-Key` 或 `Authorization: Bearer`，一律返回 **401** —— 即使配置了 `BYRAG_ALLOW_ANON=1` 也一样。
2. **任何已出示的无效凭证都立即拒绝（Fail-Closed）。** `Authorization` 头存在但无效（JWT 过期、签名错误、非 Bearer 格式）时直接返回 `401`/`403`，绝不会回退到 `X-Byrag-Tenant-Key` 或匿名访问。已停用的本地原生用户（`users.is_active=0`）也不会因为附带其他请求头而被放行。
3. **租户专属密钥严格绑定。** 用 `BYRAG_TENANT_SERVICE_KEYS["A"]` 的密钥请求 `X-Tenant-Id: B` 会返回 **403**。密钥比对使用常量时间字节比较。
4. **外部 OIDC 严禁 HMAC 对称算法。** 仅允许 `RS256`、`RS384`、`RS512`、`ES256`、`ES384`、`EdDSA`。`HS256`/`HS384`/`HS512`、`none` 以及 `oct`（`kty=oct`）类型的 JWK 在**发起 JWKS 网络请求之前**就被拒绝，从根上防止“RSA 公钥被当作 HMAC 密钥”的算法混淆攻击（alg confusion）。`iss`、`aud`、`exp` 全部为必填项并强制校验，`nbf` 存在时也校验。
5. **对现有数据库只做增量扩展。** `tenant_projections` 和 `external_user_mappings` 建在现有的 `AUTH_DB_PATH` SQLite 库内（WAL 模式、设置 `busy_timeout`），建表使用 `CREATE TABLE IF NOT EXISTS`，列检查使用幂等的 `PRAGMA table_info`，不影响任何已有租户和用户数据。
6. **BY_RAG 原生注册与登录完全不受影响。** `POST /api/auth/register` 与 `/api/auth/token` 保持原有行为不变；原生租户（32 位 UUID hex）绝不会被自动投影逻辑抢占。
7. **密钥绝不泄露。** 所有密钥使用 `Secret` 脱敏包装（`Debug` 输出 `<redacted>`），不进入 `/api/health` 与日志；任何响应都不包含密码哈希。
8. **既有接口边界说明（本次刻意保持契约不变）：** `http_compat.rs` 中的 `POST /api/tenant/users` 会把原生密码用户添加到调用方的 `principal.tenant_id` 下，且本身不做管理员角色校验。在租户投影下，`principal.tenant_id` 是投影后的内部租户，因此它仍然只作用于该投影租户内部；但持有某个租户专属服务密钥的调用方可以通过这个旧接口在该租户内创建本地密码账号。如果不希望租户密钥具备此能力，可在反向代理层屏蔽 `POST /api/tenant/users`，或仅向可信后端下发服务密钥。
