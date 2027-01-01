# 企业租户投影与用户同步（Tenant Projection & User Sync）

English | [简体中文](TENANT_PROJECTION_AND_SYNC.zh-CN.md)

> **端到端对接总指南：** 三种账户接入模式（原生账号、租户投影、已有语料显式绑定）的选型、SOP、AMF 文档扇出、MCP `context_pack` 与安全最佳实践，请参阅 [企业账户对接与租户集成指南](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)（[English](ENTERPRISE_ACCOUNT_INTEGRATION.md)）。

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
  - “绝不抢占原生租户 ID”的**唯一例外**是显式授权的**语料绑定**（`binding_kind` 为 `master` 或 `invite`），由平台主密钥或原生租户邀请码显式发起 —— 见 [第 9 节](#9-显式语料绑定explicit-corpus-binding功能-a--功能-b)。自动投影与 `/api/tenant/sync/*` 永远不具备该权限。

### 4.2 工作空间隔离模式（`separate` vs `shared`）

| 模式 | 行为 | 适用场景 |
|---|---|---|
| `separate`（**默认**） | 每个 `(external_tenant_id, workspace_id)` 映射到不同的 `internal_tenant_id`。默认情况下，工作空间 `w2` 读不到 `w1` 上传的文档、检索结果和图谱（除非管理员显式配置共享映射）。不传 `workspace_id` 时使用租户级键 `''`。 | 企业内部按团队/部门/项目划分工作空间，默认要求彼此知识库严格隔离。 |
| `shared` | 同一外部租户的所有工作空间共享租户级映射（`tenant_projections` 中 `external_workspace_id = ''`），使用同一个 `internal_tenant_id`。 | 全公司统一共享一套文档知识库。 |

**显式绑定完全覆盖工作空间隔离模式。** 当 `(external_tenant_id, '')` 的 `binding_kind IS NOT NULL`（显式 master 或 invite 绑定）时，`resolve_tenant` 对**任何** `workspace_id` 都会**优先返回**该租户级绑定行 —— 即使在 `separate` 模式下，即使绑定前已产生过工作空间级自动映射行也不会被遮蔽（见 [第 9.5 节](#95-工作空间解析顺序防遮蔽shadowing与解绑安全性)）。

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
2. 当 `external_user_id` 非空时，若 `external_user_global_status` 中存在 `(external_tenant_id, external_user_id)` 记录，则要求其 **`is_active == 1`** —— 否则**跨所有工作空间**立即返回 **HTTP 403 `Inactive user`**（包括从未见过的新工作空间，防 JIT 绕过；该表由不传 `workspace_id` 的 `/api/tenant/sync/users` 写入）；
3. 对应 `(internal_tenant_id, external_user_id)` 的 `external_user_mappings.is_active == 1` —— 否则返回 **HTTP 403 `Inactive user`**；
4. 对应 `users.username = local_username` 的 `users.is_active == 1` —— 否则返回 **HTTP 403**。

通过 `/api/tenant/sync/users` 设置 `is_active: false` 会**同时**把 `external_user_mappings.is_active` 和 `users.is_active` 置为 `0`。因此：
* 正在飞行中的携带 `X-Actor-User-Id: <已停用用户>` 的服务密钥请求，下一次请求立即收到 **403**；
* 该用户手中**尚未过期的外部 OIDC JWT** 同样立即收到 **403**；
* 即使是给该本地用户签发的 **BY_RAG 原生 HS256 JWT** 也会立即收到 **403**（因为 `AuthStore::authenticate` 同样检查 `users.is_active`）；
* 重新发送 `is_active: true` 会同时恢复上述三处状态。同步接口（`/api/tenant/sync/*`）在入口处只校验服务密钥本身（以及租户专属密钥的绑定范围），不预先要求目标租户/目标用户处于启用状态，因此主密钥即使在请求头中带上已停用租户的 `X-Tenant-Id` 也能正常调用同步接口完成重新启用（普通业务路由如 `/api/me` 在恢复前仍会保持返回 403）。

> **停用契约（上生产前务必阅读）：**
> `byrag-rag` 只在每次请求时检查**它自己 SQLite 表**（`tenant_projections`、`external_user_mappings`、`users`）里的 `is_active`。外部 IAM（AMF、Okta、Entra ID、Keycloak、自研 ERP）**在它自己的数据库里**禁用某个用户，**不会自动同步到 `byrag-rag`**，除非身份源或网关主动把停用状态推送给 `byrag-rag`：
>
> 1. **主动推送停用（推荐，权威一致）：** 调用 `POST /api/tenant/sync/users` 并传 `is_active: false`。一旦写入成功，该用户之后的每一次请求都会被拒绝并返回 `403` —— 包括 `/api/retrieve`、`/api/query`、`/api/me`、带 `include_documents: true` 的 `context_pack`，**以及**带 `include_documents: false` 的 `context_pack`（投影鉴权下它会并发执行 `GET /api/me` 授权探测，`401`/`403` 会立即失败关闭、不返回任何记忆）。精确请求示例：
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
>    （`workspace_id` 可选 —— 对绑定租户而言，所有用户都在同一个绑定的 `internal_tenant_id = N` 内，因此不传 `workspace_id` 即可直接更新 `(N, external_user_id)`。）
> 2. **整个外部租户下线/停用：** 调用 `POST /api/tenant/sync/tenants` 传 `{"external_tenant_id": "acme-corp", "is_active": false}` → 所有工作空间（包括已绑定的语料库）都返回 `403 Projected tenant is deactivated`。
> 3. **Bearer JWT 调用方建议由网关做强一致 IAM 校验：** `byrag-rag` 不会在每个 Bearer 请求上回呼 AMF / OIDC 检查会话状态。外部 OIDC JWT 在本地按 JWKS 签名 + `exp` + BY_RAG 本地 `is_active` 校验（因此如果**不推送** `is_active: false`，OIDC 用户只能等 JWT `exp` 自然过期）。`byrag-mcp` 对 Bearer JWT 的 `/api/me` 结果还有 **20 秒缓存** —— 同步 `is_active: false` 后，MCP Bearer 会话最长 20 秒内全部失效；若要求秒级踢下线，请在 `byrag-rag` 前放置一个实时校验 IAM 会话状态的鉴权网关。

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
| `POST /api/tenant/sync/users` | 批量幂等同步用户（每次 1..=500 个；超过 500 返回 **422**）。**省略 `workspace_id` 表示在整个租户范围内生效（覆盖所有现存和未来的工作空间）**；指定 `workspace_id` 则只改该工作空间（但若存在全局 `is_active=false` 封禁仍会被全局拦截，见 §5.2）。 |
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

* `external_user_id` 必填、非空白、长度 `<= 200`、不能含控制字符 / NUL。
* `is_active` 可选（默认 `true`）。
* 单次最多 500 人（`> 500` → **422**；空数组 → **422**），人数更多请分批调用。

#### 租户级 vs 单工作空间语义（不传 `workspace_id` vs 传 `workspace_id`）

在默认的 `BYRAG_TENANT_WORKSPACE_ISOLATION=separate` 模式下，同一个外部用户可能在**多个工作空间**各有独立的 `external_user_mappings` 行 —— 例如 `u_leave@corp.com` 同时在 `(T, "eng")` 和 `(T, "finance")` 有映射（AMF 文档扇出总是带调用方的 `X-Workspace-Id`）。

* **省略 `workspace_id`（或传 `""`/空白）→ 租户级全局同步（企业 HR / IAM 离职封禁推荐方式）：**
  - 为本批次每个 `(external_tenant_id, external_user_id)` 写入/更新全局状态表 `external_user_global_status`（记录 `is_active` 与 `updated_at`）：
    ```sql
    CREATE TABLE IF NOT EXISTS external_user_global_status (
      external_tenant_id TEXT NOT NULL,
      external_user_id   TEXT NOT NULL,
      is_active          INTEGER NOT NULL,
      updated_at         TEXT NOT NULL,
      PRIMARY KEY (external_tenant_id, external_user_id)
    );
    ```
  - 与以前一样同步/更新 canonical 租户级映射行（顶层 `created`/`updated`/`activated`/`deactivated` 计数**仍只在 canonical 行上计算**，不会把工作空间副本重复计数，100% 向后兼容）。
  - **把 `is_active` 同步传播到该外部租户所有现存工作空间的映射行**（对该 `external_tenant_id` 在 `tenant_projections` 下的每个 `internal_tenant_id` 对应 `external_user_id` 已存在的 `external_user_mappings` 行，更新其 `is_active` 以及对应的 `users.is_active`）。
  - `principal_for_external_user`（服务密钥投影头和外部 OIDC JWT 两条路径共用）在检查完 `projection.is_active` 后还会检查 `external_user_global_status`：只要 `(external_tenant_id, external_user_id)` 存在 `is_active = 0` 记录，**立即返回 `403 "Inactive user"` —— 哪怕用户换了一个从未见过的全新 `X-Workspace-Id` 想靠 JIT 重新建号也会被拦死！**
  - 省略 `workspace_id` 发送 `is_active: true` 时对称地恢复：把 `external_user_global_status.is_active` 设回 `1`，并把所有现存工作空间的映射一起恢复为激活，所有工作空间（含新工作空间）立即恢复可用。
  - HTTP 响应新增一个增量字段 `"propagated_tenant_wide": true`（原有字段与计数完全不变）。
* **指定非空 `workspace_id` → 单工作空间同步（保持原有行为）：**
  - 只修改该工作空间对应 `internal_tenant_id` 下的映射行，**不会写入 `external_user_global_status`**（避免局部操作意外覆盖全局状态）。
  - **全局封禁优先（veto）：** 如果之前已经做过不传 `workspace_id` 的全局 `is_active: false`（全局状态为 `0`），那么此时单独给某个工作空间传 `is_active: true` 虽然会改该工作空间的行，但请求仍会被全局状态拦截返回 `403`；只有再做一次省略 `workspace_id` 的全局 `is_active: true` 才会解除全局封禁。规则一句话：**全局 `false` 一票否决；只有全局 `true` 能解除。**
  - HTTP 响应中 `"propagated_tenant_wide": false`。
* **`GET /api/tenant/sync/users` 展示有效状态：** 若某外部用户在 `external_user_global_status` 中为 `is_active = 0`，列表接口返回的用户条目 `is_active` 也会显示为 `false`，与真实鉴权状态一致。

响应（`200 OK`）—— 下面为指定了 `workspace_id` 的示例（`"propagated_tenant_wide": false`；省略 `workspace_id` 时该字段为 `true`）：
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

**企业 HR 离职 / 封禁推荐做法（跨工作空间绝不漏封）：**
```bash
# 停用 zhang.san —— 覆盖所有现存工作空间（"eng"、"finance"）以及未来新建的任意工作空间
curl -sS -X POST "$BYRAG_URL/api/tenant/sync/users" \
  -H "X-Byrag-Tenant-Key: $PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "users": [{"external_user_id": "zhang.san@corp.com", "is_active": false}]}'
```
这也是 **AMF PR #8 管理端 `disable` / `sync-users` 桥接接口**在请求中省略 `workspace_id` 时的默认行为 —— 修复后，一次停用即可可靠封禁该用户在所有工作空间、已绑定语料库以及未来新工作空间中的访问。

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
8. **投影身份只能通过 `/api/tenant/sync/users` 管理用户。** 对于投影凭证（包括 `X-Byrag-Tenant-Key` 服务密钥与外部 OIDC JWT），`POST /api/tenant/users` 一律返回 **403**，防止通过创建独立的本地密码账号绕过用户或租户级停用；原生 BY_RAG JWT 调用方仍保持原有 201 行为不变。

---

## 9. 显式语料绑定（Explicit Corpus Binding：功能 A + 功能 B）

### 9.1 为什么需要显式绑定（自动投影的安全默认值保持不变）

默认情况下，BY_RAG 原生用户通过 `POST /api/auth/register` 注册后，会在 `tenants` 表中获得一个随机的 32 位十六进制 `internal_tenant_id`（无连字符 UUID），并在该 ID 下构建文档语料库。而外部企业系统（AMF 租户 `acme-corp`、Entra ID 租户 GUID、SaaS 租户标识）通过投影方式（`X-Tenant-Id: acme-corp`）接入时：

自动投影**刻意拒绝**把 `acme-corp` 直接映射到该原生 UUID 租户：
- `derive_internal_tenant_id` 只在候选 ID 空闲时直接映射干净的外部 ID；一旦推导出的 ID 已作为原生非投影租户存在于 `tenants`（或已被其他投影占用），自动分配会改用 `<clean_prefix>_<hash8>`（`internal_id_taken`）。
- `POST /api/tenant/sync/tenants` 的 `internal_tenant_id` 覆盖参数同样拒绝指向已存在于 `tenants` 的原生租户 ID（返回 `"internal_tenant_id belongs to an existing non-projected tenant."`），且 `internal_tenant_id` 一经创建不可更改。

**这一安全默认值完全不变。** 它防止任何外部调用方猜测原生语料库 ID（或碰巧同名）就静默读到别人的文档。若要把外部租户身份挂接到**已经存在的原生语料库 `N`**，请使用以下两种**显式授权**的绑定方式：

| 功能 | 授权方 | 工作方式 | 适用场景 |
|---|---|---|---|
| **功能 A —— 平台主密钥绑定** | 持有 `BYRAG_TENANT_PROJECTION_KEY` 的调用方（仅 `ServiceKeyScope::Master`） | `POST /api/tenant/bindings` 把 `external_tenant_id` 绑定到已存在的原生 `internal_tenant_id` | 平台运维 / 企业 IAM 管理员把 `acme-corp` 挂到已有 BY_RAG 语料库 |
| **功能 B —— 原生邀请码自助绑定** | 语料库 `N` 的原生 BY_RAG 用户生成一次性邀请码，由外部租户凭码兑换 | `POST /api/tenant/bindings/invites`（原生 JWT）→ `POST /api/tenant/bindings/redeem` | 语料库所有者授权外部租户访问**已有语料库**，**无需交出平台主密钥** |

**无需新增任何环境变量。** 两个功能完全在运行时基于 `auth.db` 与现有凭证工作。

### 9.2 存储与审计模型

对现有 `AUTH_DB_PATH` SQLite 数据库只做幂等增量迁移（`PRAGMA table_info` 检查 + `ALTER TABLE ADD COLUMN`）：

- `tenant_projections` 新增两个可空列：
  - `binding_kind TEXT` —— 显式绑定时为 `'master'` 或 `'invite'`，普通自动/同步投影行为 `NULL`（老数据升级后全部为 `NULL`，行为完全不变）。
  - `bound_by TEXT` —— 审计标记：主密钥绑定为 `'platform_master_key'`；邀请绑定为生成该邀请的原生 `username`。
- 新增表 `tenant_binding_invites`：
  ```sql
  CREATE TABLE IF NOT EXISTS tenant_binding_invites (
    id                           INTEGER PRIMARY KEY AUTOINCREMENT,
    token_hash                   TEXT NOT NULL UNIQUE,
    internal_tenant_id           TEXT NOT NULL,
    external_tenant_id           TEXT,
    created_by                   TEXT NOT NULL,
    expires_at                   INTEGER NOT NULL,   -- Unix 秒
    redeemed_at                  INTEGER,            -- Unix 秒
    redeemed_by_external_tenant  TEXT,
    revoked                      INTEGER NOT NULL DEFAULT 0,
    created_at                   TEXT NOT NULL       -- RFC 3339
  );
  ```

绑定统一存储在**租户级行** `(external_tenant_id = T, external_workspace_id = '')` 上，并设置 `workspace_isolation = 'shared'`、`is_active = 1` 和 `binding_kind`。若 `(T, '')` 已存在普通未绑定行（例如之前自动投影生成），则**原地更新该行**（保留原 `created_at`），不会产生主键冲突。

### 9.3 功能 A —— 平台主密钥绑定 API

所有功能 A 管理接口都要求请求头 `X-Byrag-Tenant-Key` 为**平台主密钥**（`BYRAG_TENANT_PROJECTION_KEY`），直接与 `state.config.projection.master_key` 做常量时间字节比对。

**明确不接受：** `BYRAG_TENANT_SERVICE_KEYS` 中的租户专属密钥（→ `403`）、原生 BY_RAG JWT（→ `403`）、外部 OIDC JWT（→ `403`）。未带凭证 → `401`（即使 `BYRAG_ALLOW_ANON=1` 也一样）。绑定路由校验服务密钥时不要求必须携带 `X-Tenant-Id`，因此只用 `X-Byrag-Tenant-Key` 即可管理（带 `X-Tenant-Id` 也没问题）。

| 方法与路径 | 鉴权要求 | 功能说明 | 成功返回 |
|---|---|---|---|
| `POST /api/tenant/bindings` | 仅主密钥 | 把 `external_tenant_id` 绑定到**已存在**的原生 `internal_tenant_id`，覆盖该外部租户的所有工作空间。请求体中的 `workspace_id` 可选参数仅为前向兼容而接收，绑定始终作用于租户级（所有工作空间共享）。 | 新建 `201 Created`（`"created": true`）；重复确认 `200 OK`（`"created": false`） |
| `GET /api/tenant/bindings` | 仅主密钥 | 列出所有显式绑定（`binding_kind IS NOT NULL`），关联 `tenants.name` 显示名称。绝不返回任何密钥。 | `200 OK` |
| `POST /api/tenant/bindings/unbind` | 主密钥**或**原生 BY_RAG JWT | 请求体 `{"external_tenant_id": "..."}`。主密钥可解绑**任意**绑定（`master` 或 `invite`）。原生 JWT 只能解绑其**自身** `internal_tenant_id` 上的 **`invite`** 绑定（否则 `403`）。 | `200 OK`（`{"bound": false, "unbound": true, ...}`）；未绑定返回 `404` |
| `DELETE /api/tenant/bindings?external_tenant_id=...` | 仅主密钥 | 与主密钥解绑等效的 REST 风格接口。 | `200 OK`；未绑定返回 `404` |

**`POST /api/tenant/bindings` 请求体：**
```json
{
  "external_tenant_id": "acme-corp",
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432"
}
```

**响应（首次创建 `201`，幂等重复 `200`）：**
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

**`POST /api/tenant/bindings` 校验与错误：**
- 目标 `internal_tenant_id` **必须已存在于 `tenants`**（`SELECT 1 FROM tenants WHERE id = ?`）。不存在 → **`404`**（`"Target internal_tenant_id does not exist in tenants."`）。绑定绝不会伪造创建原生租户 —— 新建租户请用 `/api/auth/register` 或 `/api/tenant/sync/tenants`。
- `external_tenant_id` 为空 / 超长（>200 字符）/ 含控制字符 → `400`（JSON 字段类型不符为 `422`）。
- **一个原生语料库 ↔ 同一时刻最多绑定一个外部租户：** 若 `internal_tenant_id = N` 已被**另一个** `external_tenant_id` 绑定（无论通过 master 还是 invite），返回 **`409 Conflict`**：
  `"internal_tenant_id is already bound to external tenant '<已绑定外部租户>'."`
  请先用解绑接口解绑原外部租户，再绑定新的外部租户。（`tenant_projections` 上 `internal_tenant_id` 的 UNIQUE 唯一索引同时防止与普通投影冲突。）
- 把**同一个** `external_tenant_id` 重新绑定到另一个已存在的原生语料库 `N2`：会把该外部租户迁移绑定到 `N2`（并释放它原先在旧语料库上的绑定）。

**`GET /api/tenant/bindings` 响应示例：**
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

**`curl` 示例 —— 把 `acme-corp` 绑定到已有语料库 `N`：**
```bash
export BYRAG_URL="http://127.0.0.1:18000"
export MASTER_PROJ_KEY="<你的 BYRAG_TENANT_PROJECTION_KEY>"

# 1. 绑定外部租户 acme-corp 到原生语料库 N
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp", "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432"}'

# 2. 查看当前所有有效绑定
curl -sS "$BYRAG_URL/api/tenant/bindings" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY"

# 3. 以 acme-corp 身份带任意工作空间（或不带）检索 -> 直接读到语料库 N！
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "X-Actor-User-Id: alice@acme.example" \
  -H "Content-Type: application/json" \
  -d '{"question": "ingestion quorum", "top_k": 5, "use_bm25": true, "auto_route": false}'

# 4. 解绑（原生语料库 N 与其中文档不会被删除！）
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"external_tenant_id": "acme-corp"}'
```

### 9.4 功能 B —— 原生一次性邀请码自助绑定

典型场景：已有 BY_RAG 原生语料库 `N` 的所有者（使用普通 BY_RAG 账号密码登录获得的 JWT），希望授权某个外部 IAM / AMF 租户 `T` 接入语料库 `N`，但**不交出平台主密钥**，也不需要把内部 `N` 公开散播出去。

**谁可以创建 / 查看 / 撤销邀请：仅限 BY_RAG 原生用户 JWT**（`Authorization: Bearer <原生 JWT>`）：
- 投影身份（服务密钥、外部 OIDC JWT，带有 `ProjectionAuth` 标记）→ **`403`**。
- 未认证 / 匿名请求 → **`401`**（即使 `BYRAG_ALLOW_ANON=1` 也绝不允许）。
- 已停用原生用户（`users.is_active = 0`）→ `403`（或 JWT 校验返回 `401`）。
- 与 `POST /api/tenant/users` 一致，语料库 `N` 内**任意激活状态的原生成员**都可以为 `N` 创建邀请（`users` 表没有角色列；`BYRAG_ADMIN_USERS` 仅用于旧版图谱迁移，不在此混用）。

| 方法与路径 | 鉴权要求 | 功能说明 | 成功 / 错误 |
|---|---|---|---|
| `POST /api/tenant/bindings/invites` | 原生 BY_RAG JWT | 为调用方所在原生语料库创建一次性邀请。请求体（均可选）：`{"expires_in_secs": 1800, "external_tenant_id": "可选限定外部租户"}` | `201`，**仅在此返回一次**明文 `invite_token` |
| `GET /api/tenant/bindings/invites` | 原生 BY_RAG JWT | 列出调用方 `internal_tenant_id` 下的邀请元数据（`id`、`internal_tenant_id`、`external_tenant_id`、`created_by`、`expires_at`、`redeemed_at`、`redeemed_by_external_tenant`、`revoked`、`created_at`）。**绝不**返回 `token_hash` 或明文 token。 | `200` |
| `POST /api/tenant/bindings/invites/revoke` | 原生 BY_RAG JWT | 请求体 `{"id": <int>}` —— **仅当** `internal_tenant_id == principal.tenant_id` 时置 `revoked = 1`。其他租户的邀请 id → **`404`**（绝不触碰）。 | `200`（返回 `"revoked": true` 的元数据）；`404` |
| `POST /api/tenant/bindings/redeem` | 见下方兑换鉴权规则 | 凭邀请码为 `external_tenant_id` 兑换绑定。在单个事务中原子写入 `(external_tenant_id, '')` 映射并标记 `redeemed_at`。 | `200` |

**邀请码安全特性：**
- 格式：`byrag_inv_` + **64 位小写十六进制字符**（32 字节 = **256 位** CSPRNG 随机熵，来自 `rand::rng().random::<[u8; 32]>()`），总长 74 字符。
- **仅存哈希：** SQLite 中只保存 `SHA-256(token)` 的十六进制摘要（`token_hash`）。明文**只在** `POST /api/tenant/bindings/invites` 响应里出现一次，**绝不写入数据库或日志**。若遗失明文，按 `id` 撤销后重新生成即可。
- **有效期（`expires_in_secs`）：**
  - 不传默认 **`1800` 秒（30 分钟）**。
  - 自动夹取（clamp）到 **`60..=86400`** 秒（1 分钟到 24 小时）。传 `10`、`0` 或负数会夹到 `60`；传大于 `86400` 的值夹到 `86400`。
  - 过期（`expires_at <= now_unix`）→ 兑换返回 **`400`**。
- **一次性使用：** 兑换在**同一个 SQLite 原子事务**内写入绑定并 CAS 更新 `redeemed_at`（`WHERE redeemed_at IS NULL AND revoked = 0 AND expires_at > now`）。并发兑换同一 token 会在 SQLite 写锁上串行化，**恰好只有一个请求成功**；此后任何重放（哪怕用同一个外部租户）都返回 **`400`**。

**`POST /api/tenant/bindings/invites` → `201 Created` 响应：**
```json
{
  "invite_token": "byrag_inv_9f8c0000000000000000000000000000000000000000000000000000000000ab",
  "expires_at": 1767358800,
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432",
  "external_tenant_id": "partner-corp"
}
```
*（上面 `invite_token` 仅为格式示意，不是真实 token。）*

**`POST /api/tenant/bindings/redeem` 请求与响应：**
```json
{
  "invite_token": "byrag_inv_<64位hex>",
  "external_tenant_id": "partner-corp"
}
```
`200 OK` 响应：
```json
{
  "external_tenant_id": "partner-corp",
  "internal_tenant_id": "e2aad5b52b46484281f051ef6ad4f432",
  "binding_kind": "invite",
  "bound": true,
  "is_active": true
}
```

**兑换鉴权规则（`POST /api/tenant/bindings/redeem`）：**
允许以 `external_tenant_id` 身份兑换的调用凭证如下：
1. **平台主密钥**（`X-Byrag-Tenant-Key` == `BYRAG_TENANT_PROJECTION_KEY`）→ 可为任意 `external_tenant_id` 兑换。
2. **租户专属服务密钥**（`BYRAG_TENANT_SERVICE_KEYS` 中该租户的 key）→ **仅当**其绑定租户等于请求体 `external_tenant_id`（不一致 → `403`）。兑换接口的 `external_tenant_id` 在 JSON 请求体中，因此不强制要求 `X-Tenant-Id` 请求头。
3. **外部 OIDC JWT**（`Authorization: Bearer <OIDC JWT>`，经 JWKS 验证）→ **仅当** JWT 解析出的外部租户 claim 等于请求体 `external_tenant_id`（不一致 → `403`）。
4. **服务端未配置主密钥（`BYRAG_TENANT_PROJECTION_KEY` 未设置或为空）：** 若请求同时不带 `Authorization` 和 `X-Byrag-Tenant-Key` 头，则允许仅凭请求体 `{"invite_token", "external_tenant_id"}` 兑换 —— **持有未过期、未使用过的 256 位秘密本身就是能力凭证（capability token）**。这样自托管、未开启服务密钥投影的 BY_RAG 用户也能正常用邀请码接入。
   - **重要：** 当服务端**已配置** `BYRAG_TENANT_PROJECTION_KEY`（非空）时，匿名/仅凭 token 的兑换会被拒绝并返回 **`401`** —— 必须附带有效投影凭证（规则 1 或 2）。只配置了 `BYRAG_TENANT_SERVICE_KEYS` 而不会开启匿名兑换。
5. **BY_RAG 原生 JWT**（`Authorization: Bearer <原生 JWT>`）→ **`403`**（原生用户是邀请签发方，不能自己兑换自己的邀请）。
6. 兑换接口带**速率限制**（按目标 `external_tenant_id` 限 **30 次/分钟**，单进程内统计，超出返回 `429`；开发环境可用 `DISABLE_RATE_LIMIT=1` 关闭限流）。

**兑换错误码与是否消耗邀请（全部事务化执行）：**

| HTTP 状态 | 触发条件 | 邀请是否被消耗？ |
|---|---|---|
| `404` | `token_hash` 在 `tenant_binding_invites` 中不存在（含格式不对、从未签发过的 token） | 不适用（本来就不存在） |
| `403` | 邀请指定了 `external_tenant_id` 限定（如 `"only-this-corp"`），而请求体 `external_tenant_id` 不同（`"Invite is restricted to a specific external tenant."`） | **不消耗** —— 原限定租户之后仍可正常兑换 |
| `400` | 邀请 `revoked = 1`、已兑换（`redeemed_at IS NOT NULL`）或已过期（`expires_at <= now`）—— 统一返回 `"Invite is invalid, expired, revoked, or already used."` | 本身已失效（防枚举统一文案） |
| `404` | 目标 `internal_tenant_id` 已不在 `tenants` 表中 | 不消耗（事务回滚） |
| `409` | 目标原生语料库 `internal_tenant_id` 已被**另一个** `external_tenant_id` 绑定（一语料一绑定约束，或 UNIQUE 冲突） | **不消耗** —— 解绑冲突绑定后，在过期前仍可正常兑换本邀请 |
| `200` | 成功 —— 写入绑定并设置 `redeemed_at` | **已消耗** —— 严格单次使用 |

**端到端邀请码 `curl` 示例：**
```bash
# --- 第一步：原生语料库所有者创建限定租户的邀请（1800 秒） ---
NATIVE_JWT=$(curl -sS -X POST "$BYRAG_URL/api/auth/token" \
  -H "Content-Type: application/json" \
  -d '{"username": "corpus_boss", "password": "<原生账号密码>"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites" \
  -H "Authorization: Bearer $NATIVE_JWT" \
  -H "Content-Type: application/json" \
  -d '{"expires_in_secs": 1800, "external_tenant_id": "partner-corp"}'

# 可选：原生所有者查看 / 撤销邀请
curl -sS "$BYRAG_URL/api/tenant/bindings/invites" -H "Authorization: Bearer $NATIVE_JWT"
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites/revoke" \
  -H "Authorization: Bearer $NATIVE_JWT" -H "Content-Type: application/json" -d '{"id": 1}'

# --- 第二步：外部 IAM 管理员兑换邀请 ---
# 使用平台主密钥：
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/redeem" \
  -H "X-Byrag-Tenant-Key: $MASTER_PROJ_KEY" \
  -H "Content-Type: application/json" \
  -d '{"invite_token": "byrag_inv_<64位hex>", "external_tenant_id": "partner-corp"}'

# 或使用 partner-corp 自己的租户专属服务密钥（已绑定 partner-corp）：
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/redeem" \
  -H "X-Byrag-Tenant-Key: $PARTNER_SERVICE_KEY" \
  -H "Content-Type: application/json" \
  -d '{"invite_token": "byrag_inv_<64-hex>", "external_tenant_id": "partner-corp"}'

# --- 第三步：partner-corp 直接检索语料库 N 的文档 ---
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $PARTNER_SERVICE_KEY" \
  -H "X-Tenant-Id: partner-corp" \
  -H "X-Workspace-Id: any-workspace" \
  -H "Content-Type: application/json" \
  -d '{"question": "你的问题", "top_k": 5, "auto_route": false}'
```

### 9.5 工作空间解析顺序、防遮蔽（shadowing）与解绑安全性

`TenantProjectionStore::resolve_tenant(external_tenant_id, workspace_id)` 严格按以下顺序解析：

1. **显式绑定优先检查（最高优先级）：** 先读取租户级行 `(external_tenant_id, '')`。只要该行存在且 `binding_kind IS NOT NULL`，**立即返回该行** —— 不管 `workspace_isolation` 是什么，也不管本次请求传了什么 `workspace_id`。
   - 这保证了 100% 确定的语料解析：绑定到 `N` 的外部租户，无论上游传 `X-Workspace-Id: engineering`、`ws_default`、任意字符串还是不传工作空间头，也无论服务端默认 `BYRAG_TENANT_WORKSPACE_ISOLATION=separate`，都稳定落到 `N`。
   - **防遮蔽处理：** 创建绑定（master 或 invite）时，会把该 `external_tenant_id` 之前已存在的普通未绑定工作空间行（`binding_kind IS NULL AND external_workspace_id != ''`，例如在 `separate` 模式下提前调用自动创建的行）从 `tenant_projections` 中删除，同时上述第 1 步优先返回也从根上保证它们无法遮蔽绑定。那些旧的自动内部分配语料库目录 / Qdrant 向量**绝不会被删除**（管理员必要时仍可找回）。
   - **用户仍在 `N` 内按外部身份区分：** `external_user_id` / `X-Actor-User-Id` 通过 `external_user_mappings` 映射为 `internal_tenant_id = N` 下的 `local_username = ext_<hash>`。`byrag-rag` 不会把原生密码账号与投影用户合并为同一行 `users`：原生用户继续用原生 `users` 行，投影用户在租户 `N` 内拥有自己的 `ext_*` 用户记录 —— **双方读写的是同一个文档语料库 `N`**。
2. **停用状态仍然即时生效：** 若绑定行 `is_active = 0`（通过 `POST /api/tenant/sync/tenants` 设置 `is_active: false`），`resolve_tenant` 返回该行后，`principal_for_external_user` 立即拒绝并返回 **`403 Projected tenant is deactivated`**（覆盖所有工作空间）。
3. **未绑定行的回退逻辑（保持原样）：** 当 `(external_tenant_id, '')` 的 `binding_kind IS NULL`（普通投影）或解绑删除绑定行后，完全按原有逻辑回退：
   - 先看显式工作空间行 `(ext_tenant, requested_ws)`（除非租户根行已停用且无显式 ws 行，此时根行 `is_active=false` 拦截）；
   - 再看 canonical 工作空间行；
   - 再看 `workspace_isolation = 'shared'` 的租户级共享行 `(ext_tenant, '')`；
   - 最后走确定性 `allocate_internal_tenant_id`（**依然绝不**自动抢占原生 `tenants` ID 或已被其他绑定占用的 `internal_tenant_id`）。

**解绑绝不删除任何数据：**
- `unbind` 只删除 `tenant_projections` 中满足 `external_tenant_id = ? AND binding_kind IS NOT NULL` 的行。
- **绝不触碰** `tenants` 表行、`users` 表行、`external_user_mappings`、邀请审计记录 `tenant_binding_invites`、磁盘上的 `<TENANT_DATA_ROOT>/<N>/corpus.sqlite`、Qdrant 向量点或 Neo4j 节点。
- 原生用户 `N` 用自己的原生 JWT 照常读写文档。
- 解绑后，外部租户 `T` 回到隔离的自动分配 `internal_tenant_id`（≠ `N`），不再能读到 `N`（`T` 自己的新空语料库尚未 build 时 `/api/retrieve` 返回 `400 Missing required files: corpus metadata`，已 build 也绝不包含 `N` 的文档）。

### 9.6 显式绑定安全要点小结

- 主密钥绑定**直接**用常量时间比较校验 `X-Byrag-Tenant-Key` 是否等于 `BYRAG_TENANT_PROJECTION_KEY`；原生 JWT、租户专属密钥明确拒绝（`403`），缺失凭证拒绝（`401`）。
- 邀请明文是 256 位随机秘密，绝不写日志、绝不落盘（仅存 SHA-256 哈希），`GET /api/tenant/bindings/invites` 绝不返回哈希或明文。
- 邀请兑换在单个 SQLite 原子事务中执行并对 `redeemed_at` 做 CAS 更新，并发下严格单次使用。
- 一个原生语料库同一时刻最多被一个外部租户绑定（否则 `409`），杜绝两家企业意外共享同一语料库。
- 同一外部租户改绑到另一原生语料库时会原子迁移映射并清理其旧的非绑定工作空间行，不删除任何磁盘或向量数据。
