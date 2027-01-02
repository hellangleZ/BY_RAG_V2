# 企业账户对接与租户集成指南（Enterprise Account Integration）

[English](ENTERPRISE_ACCOUNT_INTEGRATION.md) | 简体中文

> 本文说明登录、投影、绑定和选库。库内文件的源系统读权限不会随上传自动同步。接入前先读[企业导入和权限边界](ENTERPRISE_INGESTION.zh-CN.md)。

**适用对象：** 希望把 **BY_RAG**（文档库、混合检索、知识图谱与记忆系统）接入企业已有账户 / 租户 / 身份体系的平台工程师、IAM 架构师与企业应用开发者 —— 外部身份体系可以是 **Agent-MemoryForge (AMF)**、Microsoft Entra ID（Azure AD）、Okta、Keycloak、Auth0、其他 OIDC 身份提供方，或自研 ERP / 多租户 SaaS 控制面。

**相关文档：**
- [企业租户投影与用户同步](TENANT_PROJECTION_AND_SYNC.zh-CN.md) —— 服务密钥、OIDC 配置、确定性映射规则与**显式语料绑定**（`/api/tenant/bindings*`、`/api/tenant/bindings/invites*`）的完整参数参考。
- [全栈部署指南（中文）](FULL_STACK_DEPLOYMENT.md) / [English](FULL_STACK_DEPLOYMENT.en.md) —— Docker Compose 一键部署、端口说明与 AMF 文档扇出配置。
- [`byrag-mcp` README](../rust/byrag-mcp/README.md) —— 14 个 MCP 工具、`context_pack` 参数与 MCP HTTP 鉴权说明。

---

## 1. 架构与身份映射全景

BY_RAG 由三个核心服务加一个 MCP 适配器组成：

| 组件 | 默认端口（compose 宿主机 / 单机默认） | 职责 | 接收的身份凭证 |
|---|---|---|---|
| **`byrag-rag`**（`byrag-rag-server`） | `18000`（compose）/ `8000`（单机默认） | 文档入库（`/api/build`）、纯检索（`/api/retrieve`）、LLM 问答（`/api/query`）、知识图谱（`/graph/*`）、原生账户（`/api/auth/*`）、租户投影同步（`/api/tenant/sync/*`）与**显式语料绑定**（`/api/tenant/bindings*`） | BY_RAG 原生 JWT（`Authorization: Bearer`）、外部 OIDC JWT（JWKS 验签）、服务密钥投影头（`X-Byrag-Tenant-Key` + `X-Tenant-Id` + 可选 `X-Workspace-Id` / `X-Actor-User-Id`） |
| **`byrag-mem`** | `18010`（compose）/ `8010`（单机） | 记忆服务（`/v1/memory/*`）：`preferences`、`semantic`、`stm` 三种记忆层级（规范 JSON + 双时态/TTL 过滤），服务密钥认证 + 按属主隔离的私有层级（`preferences`/`stm`） | `x-agent-memory-service-key` 服务密钥 + 信封里的 `tenant_id` / `workspace_id` / `actor_user_id` / `actor_role`。**绝不直接暴露给最终用户或浏览器。** |
| **`byrag-mcp`**（`byrag-mcp` stdio / `byrag-mcp-http`） | `18090`（compose，需显式 `--profile mcp`）/ 容器内 `8099` | Model Context Protocol 适配器：暴露记忆工具（`memory_*`）、融合工具 `context_pack` 与文档/图谱工具（`rag_build`、`rag_query`、`graph_*`），支持 stdio 与 Streamable HTTP（`POST /mcp`） | 每次请求的 `Authorization: Bearer <byrag-rag JWT>` 或 `X-Byrag-Tenant-Key` + `X-Tenant-Id`（用 `BYRAG_MCP_TENANT_SERVICE_KEYS` / `BYRAG_MCP_RAG_PROJECTION_KEY` 常数时间比对，并经 `byrag-rag` `/api/me` 验证） |
| **AMF 文档扇出（`amf-gateway`）** | `18080`（AMF 网关） | 开启 `AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1` 后，AMF 在处理用户请求时自动同时扇出到 BY_RAG `POST /api/retrieve` 拉取文档证据 | AMF 已认证的 JWT 调用方的 `tenant_id` / `workspace_id` / 用户 ID 作为 `X-Tenant-Id` / `X-Workspace-Id` / `X-Actor-User-Id`，配合 `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` |

### 1.1 端到端身份与数据流

```text
 外部身份与租户来源
 ┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐
 │ Agent-MemoryForge    │  │ 企业 OIDC IdP        │  │ BY_RAG 原生用户      │
 │ (AMF 租户/用户)      │  │ Entra ID / Okta /    │  │ + 自研 ERP / SaaS    │
 │  - JWT 调用方        │  │ Keycloak / Auth0     │  │   (密码登录或自有    │
 │  - AGENT_MEMORY_*    │  │  - RS256/ES256/EdDSA │  │   IAM 投影密钥接入)  │
 │                      │  │  - tenant_id / tid   │  │  - /api/auth/*       │
 └──────────┬───────────┘  └──────────┬───────────┘  └──────────┬───────────┘
            │                         │                         │
            │ ① 服务密钥请求头        │ ② Bearer OIDC JWT       │ ③ 原生 JWT
            │    X-Byrag-Tenant-Key   │    (JWKS 本地验签)      │    Authorization: Bearer
            │    X-Tenant-Id          │                         │
            │    X-Workspace-Id       │                         │
            │    X-Actor-User-Id      │                         │
            ▼                         ▼                         ▼
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ 客户端：BY_RAG 门户 │ 企业后端 / SaaS │ Claude Code / Codex │ AMF              │
 └─────────────┬────────────────────────────────────────────┬───────────────────┘
               │ HTTPS                                      │ MCP (stdio 或 HTTP POST /mcp)
               │                                            ▼
               │                            ┌──────────────────────────────────────┐
               │                            │ byrag-mcp（14 个工具）               │
               │                            │  - context_pack（记忆 + 文档融合）   │
               │                            │  - memory_*（纯记忆，不调 LLM）      │
               │                            │  - rag_query / rag_build / graph_*   │
               │                            └───────────────┬──────────────┬───────┘
               │                                            │              │
               ▼                                            │ (记忆)       │ (文档，Bearer 或
 ┌──────────────────────────────────────────────────────────▼──────────────▼───────┐
 │ byrag-rag  require_auth —— 所有受保护路由的唯一鉴权入口                          │
 │                                                                                  │
 │   凭证解析优先级：                                                               │
 │     Bearer -> 原生 HS256 JWT（校验 users.is_active）或 OIDC JWKS（仅 RS/ES/EdDSA）│
 │     X-Byrag-Tenant-Key -> 主密钥 或 BYRAG_TENANT_SERVICE_KEYS[ext_tenant]        │
 │   输出：Principal { username, tenant_id: internal_tenant_id }                    │
 │                                                                                  │
 │   内部语料库解析（resolve_tenant）：                                             │
 │     A. 存在显式绑定行 (ext_tenant, '') 且 binding_kind 非空？-> 立即返回绑定 N！  │
 │        （功能 A 主密钥绑定 或 功能 B 邀请码绑定；覆盖所有工作空间）               │
 │     B. 否则走确定性自动投影：                                                    │
 │        workspace_isolation = separate -> 每个 (租户, 工作空间) 独立内部 ID       │
 │        workspace_isolation = shared   -> 租户级共享内部 ID                       │
 │        冲突保护：自动投影绝不抢占已存在的原生 `tenants` ID！                      │
 └──────────┬───────────────────────────────┬──────────────────────────────────────┘
            │                               │                  (仅 byrag-mcp 调用)
            ▼                               ▼                               ▼
 ┌──────────────────────┐      ┌──────────────────────┐       ┌────────────────────────┐
 │ 每租户 SQLite FTS5   │      │ Qdrant 向量库        │       │ byrag-mem              │
 │ 语料库               │      │ byrag_documents /    │       │ (/v1/memory/retrieve)  │
 │ corpus.sqlite        │      │ byrag_questions      │       │ 与文档共享外部 tenant  │
 │ (BM25、元数据)       │      │ (过滤 tenant_id=N)   │       │ 命名空间               │
 │ + Neo4j 图谱         │      │                      │       │ actor_role="user"      │
 └──────────────────────┘      └──────────────────────┘       └────────────────────────┘
```

### 1.2 两层完全不同的隔离维度 —— 切勿混淆

1. **文档与图谱语料归属（`byrag-rag` 中的 `internal_tenant_id`）：**
   - SQLite FTS5 语料文件 `<TENANT_DATA_ROOT>/<internal_tenant_id>/corpus.sqlite`、Qdrant 过滤条件 `tenant_id == internal_tenant_id`、Neo4j 节点归属全部使用**解析后的内部 `tenant_id`**。
   - BY_RAG 原生账户注册时获得随机 32 位 hex UUID 作为 `internal_tenant_id`（即 `tenants.id`）。
   - 普通投影的外部租户按 `external_tenant_id` 和 `workspace_id` 确定性推导 `internal_tenant_id`（受 `separate`/`shared` 模式与冲突避让约束）。
   - **显式语料绑定（功能 A / B）**把 `(external_tenant_id, '')` 直接指向**你指定的已有原生语料库 `N`**，且对**所有工作空间**生效。
2. **语料库内部的“用户”身份（`Principal.username`）：** 在同一个内部租户 `N` 内，每个不同 `external_user_id` 映射到各自的 `local_username = ext_<48位hex>`（`external_user_mappings` + `users` 表），有独立的 `is_active` 开关。原生密码用户保留自己的用户名，投影用户是 `ext_*` 用户名 —— **他们共享文档/图谱语料 `N`**，但在 `byrag-mem` 私有记忆层级（`preferences`/`stm`/`wm`）中按各自用户隔离（见 [§6.4](#64-记忆层级私有-vs-共享切勿混淆) 与 [§7](#7-安全最佳实践)）。

---

## 2. 三种集成模式对比选型

| 对比维度 | 模式 1：BY_RAG 原生自建账户 | 模式 2：外部租户/用户投影 | 模式 3：外部租户绑定到已有 BY_RAG 语料库 |
|---|---|---|---|
| **账号密码与登录归谁管** | BY_RAG 自己管（`users` + bcrypt） | 外部系统管（AMF / OIDC IdP）；BY_RAG 为 `ext_*` 用户存随机不可猜密码哈希 | 原生用户保留 BY_RAG 密码；外部用户继续由外部 IAM 管 |
| **调用方出示什么凭证** | `Authorization: Bearer <原生 JWT>` | `X-Byrag-Tenant-Key` + `X-Tenant-Id`（+ `X-Workspace-Id`、`X-Actor-User-Id`）**或** OIDC Bearer JWT | 外部调用方使用模式 2 凭证；绑定授权来自功能 A（主密钥）或功能 B（邀请码） |
| **解析出的 `internal_tenant_id`** | 每个注册租户一个随机 32 位 hex UUID | 按 `(租户, 工作空间)` 推导（`separate`）或按租户推导（`shared`） | **你指定的已有原生语料库 ID `N`** |
| **能否读到已有原生语料库 `N`？** | 能，原生 `N` 的成员天然读写 | **不能** —— 冲突保护禁止自动投影抢占原生 `tenants` ID | **能 —— 这正是该功能存在的意义**（外部租户 `T` 直接检索原生语料库 `N`，无需重复入库） |
| **工作空间隔离（`separate`/`shared`）** | 不涉及（租户即 `tenants.id`） | 对未绑定投影生效 | 绑定后忽略 `separate`，所有工作空间统一解析到 `N` |
| **用户停用方式** | 改 `users.is_active = 0` | `POST /api/tenant/sync/users` 传 `is_active: false`（租户级用 `/api/tenant/sync/tenants`） | 原生用户改 `users.is_active`；外部用户/租户用 `/api/tenant/sync/*`（绑定租户停用后所有工作空间立即 `403`） |
| **最适合什么场景** | 自建应用直接用 BY_RAG 账号体系；或先建一个权威文档库 `N` 日后再对外开放 | 你已有租户/用户目录，希望各租户自动获得隔离或公司级共享的知识库 | 原生租户已经在 BY_RAG 建好了宝贵文档库 `N`，现在要让外部 IAM/AMF 租户 `T`（及其各个工作空间）**直接搜索这份语料** |

**三种模式可以自由组合。** 最常见的企业生产组合是：
1. 用原生租户 `N`（模式 1）一次性建好权威文档库；
2. 用模式 3（主密钥绑定或邀请码绑定）把外部合作方/子公司租户 `T` 挂到 `N` 上 —— 同时其他新租户走模式 2 投影到各自隔离的语料库。

---

## 3. 模式 1 —— BY_RAG 原生自建账户

### 3.1 注册、登录、查看当前身份

```bash
export BYRAG_URL="http://127.0.0.1:18000"

# 1. 注册 —— 创建全新的原生租户（随机 32 位 hex UUID）及首个用户（201 Created）。
#    请求体里即便塞 tenant_id 也会被忽略。
curl -sS -X POST "$BYRAG_URL/api/auth/register" \
  -H "Content-Type: application/json" \
  -d '{"username": "boss", "password": "Passw0rd_Strong!", "tenant_name": "企业研发知识库"}'

# 2. 获取 JWT（同时支持 application/x-www-form-urlencoded 表单格式）
curl -sS -X POST "$BYRAG_URL/api/auth/token" \
  -H "Content-Type: application/json" \
  -d '{"username": "boss", "password": "Passw0rd_Strong!"}'
# -> {"access_token":"<HS256 JWT>","token_type":"bearer"}

export JWT="<access_token>"

# 3. 查看身份：{"id":..., "username":"boss", "tenant_id":"<32位hex N>", "is_active":true}
curl -sS "$BYRAG_URL/api/me" -H "Authorization: Bearer $JWT"
```

注意事项：
- **密码强度规则（`validate_password`）：** 至少 **8 个字符**，且必须同时包含至少一个 **ASCII 大写字母**、一个 **ASCII 小写字母** 和一个 **数字**（bcrypt 输入按字符边界截断至 72 字节）。用户名规则：`^[A-Za-z0-9_.@+-]{3,64}$`。
- JWT 使用 `AUTH_SECRET_KEY` / `BYRAG_AUTH_SECRET_KEY` 做 HS256 签名。`AuthStore::authenticate` **忽略 JWT payload 里的 `tenant_id` claim**，每次都从数据库 `users` 行读取真实 `tenant_id` 并检查 `is_active`。

### 3.2 给同一个原生租户添加成员

语料库 `N` 的任意已激活原生成员都可以**向自己所在的租户 `N`** 添加本地密码账号（`tenant_id` 永远取自当前用户，而非请求体）：

```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/users" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{"username": "teammate", "password": "Passw0rd_Team1!"}'
# -> 201 Created: {"id":...,"username":"teammate","tenant_id":"<N>","is_active":true}

# 查看 N 的原生成员列表：
curl -sS "$BYRAG_URL/api/tenant/users" -H "Authorization: Bearer $JWT"
```

> **重要安全约束：** `POST /api/tenant/users` 对**投影凭证**（`X-Byrag-Tenant-Key` 服务密钥或外部 OIDC JWT，均带 `ProjectionAuth` 标记）一律返回 **`403`**。这是为了防止外部身份偷偷创建独立的本地密码账号，从而在租户或用户被停用后仍能绕过封禁登录。投影租户必须通过 `POST /api/tenant/sync/users` 管理用户。

### 3.3 用原生 JWT 入库、检索，以及调用 `context_pack`

```bash
# JSON 方式同步入库文档（generate_questions=false 不生成问题，纯文档入库更快）
curl -sS -X POST "$BYRAG_URL/api/build" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{
        "documents": [{"name": "runbook.md", "text": "CEDAR 集群仲裁节点数为 7，监听端口 19443。"}],
        "chunk_sizes": "500",
        "generate_questions": false,
        "use_bm25": true
      }'

# 纯检索（不调 LLM；注意字段名是 question 不是 query，top_k 范围 1..=20）
curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR 仲裁节点数", "top_k": 5, "use_bm25": true, "auto_route": false}'

# 用 BY_RAG 配置的 LLM 直接出答案：
curl -sS -X POST "$BYRAG_URL/api/query" \
  -H "Authorization: Bearer $JWT" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR 集群的仲裁配置是什么？", "top_k": 5}'
```

**在 MCP `context_pack` 中使用原生 JWT（HTTP `POST /mcp`）：**
`byrag-mcp` 会先调用 `byrag-rag` 的 `GET /api/me` 验证 Bearer JWT（按 token 的 SHA-256 缓存 20 秒），取出 `tenant_id`，用**调用方自己的 Bearer JWT** 调 `/api/retrieve`，并用 `tenant_id` + `actor_user_id = /api/me.username` + `actor_role = "user"` 查询 `byrag-mem`。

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
          "arguments": {"query": "CEDAR 集群的仲裁配置是什么？", "top_k": 5, "doc_top_k": 5}
        }
      }'
```

---

## 4. 模式 2 —— 外部租户与用户投影（Tenant Projection）

当外部身份（AMF 租户、企业 OIDC 用户、SaaS 组织 ID）希望**不创建 BY_RAG 密码账号**直接调用 BY_RAG 时，使用投影模式。完整细节见 [`TENANT_PROJECTION_AND_SYNC.zh-CN.md`](TENANT_PROJECTION_AND_SYNC.zh-CN.md)，核心摘要如下：

### 4.1 配置服务密钥环境变量

| `byrag-rag` 环境变量 | 含义 |
|---|---|
| `BYRAG_TENANT_PROJECTION_KEY` | 平台**主密钥** —— 对任意 `X-Tenant-Id` 有效；调用 `/api/tenant/bindings` 与跨租户同步必须用它 |
| `BYRAG_TENANT_SERVICE_KEYS` | JSON 字典 `{"acme-corp":"key-for-acme","beta-corp":"key-for-beta"}` —— 每个 key 只能操作它绑定的那个 `external_tenant_id`（越界返回 `403`） |
| `BYRAG_TENANT_WORKSPACE_ISOLATION` | `separate`（默认，每个 `(外部租户, 工作空间)` 一个独立语料库）或 `shared`（同一外部租户所有工作空间共享一份语料库） |

### 4.2 用服务密钥请求头调用受保护接口

```bash
export MASTER_KEY="<BYRAG_TENANT_PROJECTION_KEY>"

curl -sS -X POST "$BYRAG_URL/api/retrieve" \
  -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
  -H "X-Tenant-Id: acme-corp" \
  -H "X-Workspace-Id: engineering" \
  -H "X-Actor-User-Id: alice.chen@acme.example" \
  -H "Content-Type: application/json" \
  -d '{"question": "CEDAR 仲裁节点数", "top_k": 5, "use_bm25": true, "auto_route": false}'
```

**每次投影请求都会强制执行的规则：**
1. 只传 `X-Tenant-Id` 不传密钥/JWT **绝不信任** —— 即使 `BYRAG_ALLOW_ANON=1` 也返回 `401`。
2. 请求带了 `Authorization` 头时优先解析 `Authorization`；一旦无效立即失败关闭（`401`/`403`），**绝不回退**到 `X-Byrag-Tenant-Key` 或匿名身份。
3. 租户 A 的专属密钥配 `X-Tenant-Id: B` → `403`（密钥比对为常量时间比较）。
4. 不传 `X-Actor-User-Id` 时以该租户的 `svc_<48位hex>` 服务主体身份运行（适合共享文档检索；涉及私有记忆或用户审计时务必传 `X-Actor-User-Id`）。
5. 冲突保护：若推导出的内部 ID 已经是某个原生非投影 `tenants.id`，自动分配会改用 `<clean_prefix>_<hash8>` —— 未绑定的外部租户**永远读不到**原生租户文档。

### 4.3 外部 OIDC JWT（Entra ID / Okta / Keycloak / Auth0）

配置 `BYRAG_OIDC_PROVIDERS`（JSON 数组）或单提供方快捷变量 `BYRAG_OIDC_ISSUER` + `BYRAG_OIDC_AUDIENCE`：
- **只允许非对称签名算法**：`RS256`、`RS384`、`RS512`、`ES256`、`ES384`、`EdDSA`。`HS256`/`HS384`/`HS512`、`none` 以及 `oct` 类型 JWK 在**发起 JWKS 网络请求之前**就被拒绝，彻底防止“拿 RSA 公钥当 HMAC 密钥”的算法混淆攻击。
- 强制校验 `iss`、`aud`、`exp`，存在 `nbf` 时也校验（时钟偏差 `leeway_secs` 默认 30 秒）。
- 租户 claim 默认 `tenant_id`，缺省时依次回退到 `tid`（Entra ID）、`org_id`（Auth0）；用户 claim 默认 `sub`；可配 `workspace_claim`。
- JWKS 缓存默认 300 秒（`jwks_cache_ttl_secs`）；遇到未知 `kid`（密钥轮换）会立即在互斥锁保护下重新拉取 JWKS。

---

## 5. 模式 3 —— 把外部租户绑定到已有 BY_RAG 语料库

当外部 IAM/AMF 租户（如 `acme-corp`）需要直接检索一个**已经存在的 BY_RAG 原生语料库 `N`**（例如 `tenants.id = 6e2761254c594945a6d16c9a9ee89a3b`）时，使用**显式语料绑定（Explicit Corpus Binding）**。无需新增任何环境变量。

### 5.1 功能 A 与功能 B 共同遵守的硬保证

- **目标 `N` 必须已存在于 `tenants` 表**（否则 `404`；绑定绝不会凭空伪造原生租户）。
- **一个原生语料库同一时刻最多被一个外部租户绑定。** 在 `corp-A` 已绑定 `N` 时尝试把 `corp-B` 也绑到 `N` 会返回 **`409 Conflict`**（`"internal_tenant_id is already bound to external tenant 'corp-A'."`）。
- **所有工作空间 100% 确定解析（`resolve_tenant` 绑定优先检查）：** 绑定统一存在 `(external_tenant_id = T, external_workspace_id = '')` 行上，`binding_kind = 'master'|'invite'`、`workspace_isolation = 'shared'`，且 `resolve_tenant` **最先**返回该行 —— 即使服务器配的是 `BYRAG_TENANT_WORKSPACE_ISOLATION=separate`，即使 `T` 在绑定前已经用 `X-Workspace-Id: eng` 调用过接口并自动创建了空的工作空间映射行，也照样命中 `N`！绑定时还会顺手清理 `T` 旧的未绑定工作空间映射行。旧的自动分配内部语料目录**绝不删除**。
- **绑定后的停用仍然即时生效：** `POST /api/tenant/sync/tenants` 传 `{"external_tenant_id": "T", "is_active": false}` → 所有工作空间返回 `403 "Projected tenant is deactivated"`。用户级 `is_active: false`（`/api/tenant/sync/users`）屏蔽该用户 `ext_*` 主体在 `N` 内的访问。
- **解绑绝不删数据：** 只删除 `tenant_projections` 中该 `external_tenant_id` 的 `binding_kind IS NOT NULL` 行。`tenants` 行、`users` 行、SQLite 语料文件、Qdrant 向量、Neo4j 图谱 **100% 原样保留**；原生 JWT 用户照常读 `N`；`T` 回落到普通隔离的自动分配内部租户，从此读不到 `N`。

### 5.2 功能 A —— 分步演练（平台主密钥绑定）

适合持有 `BYRAG_TENANT_PROJECTION_KEY` 的平台运维人员或企业 IAM 管理员。

1. **拿到原生语料库 ID `N`** —— 原生所有者在 `GET /api/me` 里看到的 `tenant_id`。
2. **执行绑定** `external_tenant_id` → `N`（仅限主密钥；原生 JWT 或租户专属密钥 → `403`；不带密钥 → `401`；`N` 不存在 → `404`）：
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/bindings" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp", "internal_tenant_id": "6e2761254c594945a6d16c9a9ee89a3b"}'
   # 201 -> {"external_tenant_id":"acme-corp","internal_tenant_id":"...","binding_kind":"master","bound":true,"created":true,"is_active":true}
   ```
3. **查询与审计** 当前有效绑定（含 `tenants.name` 显示名和 `bound_by` 审计来源）：
   ```bash
   curl -sS "$BYRAG_URL/api/tenant/bindings" -H "X-Byrag-Tenant-Key: $MASTER_KEY"
   ```
4. **外部租户开始使用** —— 以 `acme-corp` 投影调用（主密钥、`acme-corp` 专属服务密钥、或 `tenant_id = acme-corp` 的 OIDC JWT 均可）：
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/retrieve" \
     -H "X-Byrag-Tenant-Key: $ACME_KEY" \
     -H "X-Tenant-Id: acme-corp" \
     -H "X-Workspace-Id: whatever-workspace" \
     -H "X-Actor-User-Id: alice@acme.example" \
     -H "Content-Type: application/json" \
     -d '{"question": "CEDAR 仲裁配置", "top_k": 5, "use_bm25": true, "auto_route": false}'
   ```
5. **不再需要时解绑**（主密钥）：
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp"}'
   # REST 风格亦可：curl -X DELETE "$BYRAG_URL/api/tenant/bindings?external_tenant_id=acme-corp" -H "X-Byrag-Tenant-Key: $MASTER_KEY"
   ```

### 5.3 功能 B —— 分步演练（原生一次性邀请码自助绑定）

适合 **BY_RAG 语料库所有者**想授权外部租户接入，但**手里没有也不该有平台主密钥**的场景。

**邀请码生命周期与安全特性：**
- Token 格式：`byrag_inv_` + **64 位小写十六进制字符**（**256 位** CSPRNG 密码学随机数）。
- **数据库只存 SHA-256 哈希**（`tenant_binding_invites.token_hash`）；明文**只在创建响应里出现一次**，绝不写日志、绝不在列表接口返回。
- **有效期 TTL：** `expires_in_secs` 默认 `1800`（30 分钟），自动夹取到 **`60..=86400`** 秒。返回的 `expires_at` 是 Unix 秒。
- **可选限定外部租户：** 创建时传 `external_tenant_id` 可以把邀请码锁死在唯一指定的外部租户上。
- **一次性、原子核销：** 兑换在**单个 SQLite 事务**内执行并对 `redeemed_at` 做 CAS 更新，并发兑换同一 token 保证**恰好只有一个成功**。

**第 1 步 —— 原生所有者创建邀请（必须原生 BY_RAG JWT；服务密钥/OIDC 一律 `403`）：**
```bash
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites" \
  -H "Authorization: Bearer $NATIVE_JWT" \
  -H "Content-Type: application/json" \
  -d '{"expires_in_secs": 1800, "external_tenant_id": "partner-corp"}'
# 201 -> {"invite_token":"byrag_inv_<64位hex>","expires_at":1767358800,"internal_tenant_id":"<N>","external_tenant_id":"partner-corp"}
```

**第 2 步 —— 外部侧凭码兑换（单次有效）：**
```bash
# 推荐用 partner-corp 自己的专属服务密钥（最小权限），也可用主密钥或匹配租户的 OIDC JWT：
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/redeem" \
  -H "X-Byrag-Tenant-Key: $PARTNER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"invite_token": "byrag_inv_<64位hex>", "external_tenant_id": "partner-corp"}'
# 200 -> {"external_tenant_id":"partner-corp","internal_tenant_id":"<N>","binding_kind":"invite","bound":true,"is_active":true}
```

**兑换鉴权规则矩阵（务必牢记）：**

| 服务端 `BYRAG_TENANT_PROJECTION_KEY` | 兑换请求携带的凭证 | 结果 |
|---|---|---|
| 已配置（非空） | 主密钥 `X-Byrag-Tenant-Key` | 可为任意 body `external_tenant_id` 兑换 |
| 已配置（非空） | 专属服务密钥 `X-Byrag-Tenant-Key` | **仅当**密钥绑定租户 == body `external_tenant_id`（否则 `403`） |
| 已配置（非空） | 外部 OIDC `Authorization: Bearer` | **仅当** OIDC 解析出的外部租户 == body `external_tenant_id`（否则 `403`） |
| 已配置（非空） | 不带任何凭证 | **`401`**（配置了主密钥时拒绝匿名/仅凭 token 兑换） |
| **未配置 / 为空** | 不带凭证（仅 body 传 `invite_token` + `external_tenant_id`） | **允许** —— 256 位未过期未使用的邀请码本身就是能力凭证（capability token），并按目标 `external_tenant_id` 限流 30 次/分钟 |
| 任意 | **BY_RAG 原生 JWT**（`Authorization: Bearer`） | **`403`** —— 原生用户是邀请签发方，绝不允许自己兑换 |

**兑换失败时“不消耗邀请码”的保证：**
- 邀请限定了外部租户而 body 传错 `external_tenant_id` → **`403`** `"Invite is restricted to a specific external tenant."` —— **token 不被消耗**，正确的外部租户随后仍能正常兑换！
- 目标原生语料库 `N` 已被另一个外部租户绑定 → **`409`** —— **token 不被消耗**；解绑冲突绑定后，在有效期内仍可兑换成功。
- Token 不存在（从未签发过或格式不对）→ **`404`**。
- 已过期 / 已撤销 / 已使用过 → **`400`**，统一非枚举文案 `"Invite is invalid, expired, revoked, or already used."`（绝不泄露是否已被别人用过）。

**第 3 步 —— 原生所有者查看或撤销邀请：**
```bash
# 只返回元数据（id、external_tenant_id、expires_at、redeemed_at、redeemed_by_external_tenant、revoked、created_by、created_at —— 无 token、无 hash）：
curl -sS "$BYRAG_URL/api/tenant/bindings/invites" -H "Authorization: Bearer $NATIVE_JWT"

# 按数字 id 撤销（仅限自己语料库的邀请；其他租户 id 一律返回 404）：
curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/invites/revoke" \
  -H "Authorization: Bearer $NATIVE_JWT" \
  -H "Content-Type: application/json" \
  -d '{"id": 1}'
```

**第 4 步 —— 解绑邀请绑定：**
- 主密钥可解绑任意邀请绑定（`POST /api/tenant/bindings/unbind` 或 `DELETE /api/tenant/bindings?external_tenant_id=...`）。
- 语料库 `N` 的**原生 JWT 用户也能解绑**指向自己语料库 `N` 的 `invite` 类型绑定：
  ```bash
  curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
    -H "Authorization: Bearer $NATIVE_JWT" \
    -H "Content-Type: application/json" \
    -d '{"external_tenant_id": "partner-corp"}'
  ```
  原生 JWT **不能**解绑 `master` 类型绑定（返回 `403` —— 主密钥创建的绑定归平台运营方管控）。

---

## 6. 账户生命周期与同步 SOP

### 6.1 开通用户：批量同步（Bulk Sync） vs 首次登录自动开通（JIT）

外部用户进入 `byrag-rag` 有两条路径，**两者都会创建带随机 192 位未知密码的 `ext_<48位hex>` 用户，并在每次请求上强制检查 `is_active`**：

| 对比项 | **批量同步**（`POST /api/tenant/sync/users`） | **JIT 自动开通**（首次带 `X-Actor-User-Id` 或 OIDC `sub` 请求） |
|---|---|---|
| 触发时机 | 身份源/管理员显式推送 `users[]`（每次 1..=500 人） | 某外部用户第一次拿着有效服务密钥投影头或有效外部 OIDC JWT 请求时 |
| 初始 `is_active` | 由请求字段指定（省略时默认 `true`） | 固定以 `is_active = true` 创建（`external_user_mappings` 和 `users` 两张表） |
| 能否提前预建 | 可以 —— 用户还没登录就能预建记录 | 不能 —— 首次请求时才懒创建 |
| 停用/封禁能力 | **权威来源：** 可预建为 `is_active: false`（之后该用户就算拿有效 OIDC JWT 来也会 `403 Inactive user`），随时双向切换 `is_active` | 一旦被 JIT 创建，之后要停用仍需调用批量同步传 `is_active: false` |
| `role` 字段 | 写入 `external_user_mappings.role`（**仅作展示标签，绝不授予 BY_RAG 管理员权限**） | `NULL` |
| 幂等与批量响应 | 返回 `created`、`updated`、`activated`、`deactivated` 与 `users[]`（`>500` 或空数组返回 `422`） | 原子 `INSERT ... ON CONFLICT DO NOTHING`（并发首次请求也安全） |

**推荐企业开通 SOP（SCIM 式主动推送模型）：**
1. 配置 `BYRAG_TENANT_PROJECTION_KEY`（主密钥）与面向各租户的 `BYRAG_TENANT_SERVICE_KEYS`（最小权限）。
2. 根据安全要求选择预同步还是允许 JIT：
   - **严格白名单企业（默认拒绝未同步人员）：** 注意 BY_RAG 的 JIT 默认会把**持有有效凭证的人**创建为活跃用户。若必须做到“只有在 HR/IdP 花名册里的员工才能用 BY_RAG”：
     - 方式一：只把**租户专属服务密钥**交给你们自己的可信后端，由后端先校验你们的 IAM 部门/组成员关系，再带上 `X-Actor-User-Id` 调 `byrag-rag`，并在员工离职时推送停用；
     - 方式二：定时从 IdP 拉取花名册全量同步 `POST /api/tenant/sync/users`，并运行对账脚本对比 `GET /api/tenant/sync/users?external_tenant_id=...` 与 IAM 中在职员工，把已离职/禁用人员设为 `is_active: false`。**预先把离职人员写为 `is_active: false` 也能挡住 JIT**，因为 `principal_for_external_user` 会先查 `external_user_mappings.is_active` 再进入 JIT 分支！
3. 对于**已绑定的语料库**（`external_tenant_id` 绑定到了原生 `N`）：调用 `/api/tenant/sync/users` 时不传 `workspace_id`（所有工作空间都解析到同一个 `N`）即可把用户同步进 `(N, external_user_id)`。未绑定的 `separate` 租户请传对应用户的 `workspace_id`。

### 6.2 离职/禁用单个用户（精确请求体与作用域规则）

**作用域规则（传不传 `workspace_id`）—— 在 `separate` 工作空间隔离模式下至关重要：**
- **省略 `workspace_id`（企业 HR / IAM 离职封禁强烈推荐，也是 AMF PR #8 管理端 `disable` / `sync-users` 桥接接口在省略 `workspace_id` 时的默认行为）：** 本次同步作用于该 `external_tenant_id` **所有现存工作空间以及未来新创建的工作空间**。
  - 把 `is_active` 写入全局状态表 `external_user_global_status(external_tenant_id, external_user_id)`，更新 canonical 租户级映射行（顶层 `created`/`updated`/`activated`/`deactivated` 计数仍只在 canonical 行上计算，与旧版完全一致），并把 `is_active` **传播到该外部用户在所有现存工作空间的映射行**（同步更新 `external_user_mappings` 与对应 `users.is_active`）。
  - **`principal_for_external_user` 全局否决（global veto）：** 即使用户接下来换一个**从未见过的新 `X-Workspace-Id`** 请求（若没有全局检查，JIT 会在新工作空间自动给他建一个激活的新用户），只要 `external_user_global_status.is_active = 0`，服务密钥投影与外部 OIDC JWT 两条鉴权路径都会立即返回 **`403 Inactive user`**。
  - **省略 `workspace_id` 传 `is_active: true` 对称恢复：** 清除全局封禁（`external_user_global_status.is_active = 1`）并把所有现存工作空间映射一起恢复为激活，所有工作空间（含新工作空间）立即可用。
  - HTTP 响应新增 `"propagated_tenant_wide": true`（原有字段和计数完全不变）。
- **指定非空 `workspace_id`：** **只修改该工作空间**的映射行，**不写** `external_user_global_status`（响应 `"propagated_tenant_wide": false`）。
  - **全局封禁仍然一票否决：** 如果此前已经设置了全局 `is_active: false`（`external_user_global_status.is_active = 0`），此时单工作空间传 `is_active: true` 虽会更新该行，但请求仍返回 `403`，直到调用一次省略 `workspace_id` 的全局 `is_active: true` 清除封禁。口诀：**全局 `false` 一票否决；只有全局 `true` 能解除。**
- **`GET /api/tenant/sync/users`** 返回有效状态 `is_active`（只要 `(external_tenant_id, external_user_id)` 存在全局 `is_active = 0` 记录，就显示 `false`）。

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

**生效范围与时机（对 `byrag-rag` 的下一次 HTTP 请求立即生效）：**
- 同时把 `external_user_mappings.is_active` 和 `users.is_active` 置为 `0`。
- 带 `X-Actor-User-Id: zhang.san@acme.example` 的服务密钥请求 → 立即 **`403`（`"Inactive user"`）**。
- 该用户**尚未过期的外部 OIDC JWT** → 立即 **`403`**。
- 为该用户签发的任何 BY_RAG 原生 HS256 JWT → 立即 **`403`**（`AuthStore::authenticate` 每次都查 `users.is_active`）。
- `context_pack` 且 `include_documents: true` → **失败关闭**（`isError: true`，不返回任何记忆或文档），因为 `/api/retrieve` 返回 `403`。
- `context_pack` 且 `include_documents: false`（投影鉴权下）→ `byrag-mcp` 会并发携带相同投影头向 `byrag-rag` 发起轻量 `GET /api/me` 授权探测，探测返回 `403` 时**立即失败关闭、零记忆泄露**。
- `context_pack` 且使用 **Bearer JWT** → `byrag-mcp` 查 `/api/me`（有最长 **20 秒**的 token 哈希缓存）。直接调 `byrag-rag` 的 Bearer JWT 请求则**即时被拦截**（`byrag-rag` 每次查 SQLite）。

**恢复启用（Reactivation）：** 发送相同请求但改为 `"is_active": true`，在一个事务内同时恢复两张表（响应中 `"activated": 1`）。

### 6.3 整个外部租户下线，或解除语料库绑定

1. **停用整个外部投影/绑定租户（保留绑定关系，立刻阻断所有访问）：**
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/sync/tenants" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp", "is_active": false}'
   ```
   - 所有投影请求（任何工作空间、主密钥/专属密钥/OIDC、`context_pack` 包括 `include_documents: false` 探测）都会收到 **`403 Projected tenant is deactivated`**。
   - 主密钥仍可调用 `/api/tenant/sync/tenants` 传 `is_active: true` **重新激活**（同步接口入口只校验服务密钥本身，不要求目标租户当前处于激活态）。
   - 对绑定租户执行 `is_active: true` 恢复后，会重新连回**原来的绑定语料库 `N`**（绑定关系从未丢失）。

2. **只撤销共享语料库的权限（解绑），而不用停用该外部租户本身的其他空间：**
   ```bash
   curl -sS -X POST "$BYRAG_URL/api/tenant/bindings/unbind" \
     -H "X-Byrag-Tenant-Key: $MASTER_KEY" \
     -H "Content-Type: application/json" \
     -d '{"external_tenant_id": "acme-corp"}'
   ```
   - 立即断开 `acme-corp` 与原生语料库 `N` 的连接。
   - `N` 的 `tenants` 行、原生用户、语料库文件、Qdrant 向量、图谱数据**完全不受影响**。
   - `acme-corp` 回落到自己独立的自动投影内部租户。

3. **BY_RAG 原生账号停用：**
   - 平台管理员可直接在 SQLite `auth.db` 执行 `UPDATE users SET is_active = 0 WHERE username = ...`；此后该用户所有 JWT 立即 `403`、密码登录立即 `401`。

### 6.4 记忆层级：私有 vs 共享（切勿混淆）

在 `byrag-mem`（以及 `byrag-mcp` 的 `context_pack` / `memory_*` 工具）中，**只有三种**记忆层级，可见范围完全不同：

| 层级（tier） | 可见范围 | 规范记录格式（`data` 对象） |
|---|---|---|
| `preferences`（偏好） | **属主私有**（按 `actor_user_id` 隔离） | 按 `(owner, key)` upsert；`value` 保留原生 JSON 类型；`/read` 返回 `{key: value}` 映射或单个原生值；`data` 固定 11 键 `{key, value, type, user_id, valid_from, valid_until, recorded_at, created_at, updated_at, expires_at, entry_id}` |
| `stm`（短期记忆） | **属主私有** | 会话滚动摘要（append），`summary` 与 `content` 内容一致；`/read` 项和搜索 `data` 均为固定 15 键 `{summary, content, covers_from_turn, covers_to_turn, round_id, conversation_id, key_points, occurred_at, occurred_from, occurred_to, recorded_at, created_at, expires_at, relationship, entry_id}`；`/read` 支持 `exclude_recent_turns`（排除最近 N 轮，保证零重叠） |
| `semantic`（语义记忆） | **`(tenant_id, workspace_id)` 内共享** | 长期事实（append），同租户同工作空间成员都能读到（`user_id` 仅作来源，不影响共享可见性）。用 `/search` 读取（`/read` 对 `semantic` 返回 `422`）。`data` 固定 15 键，含 `text`、`category`、`tags`、`importance`、`source`、`occurred_at`、`valid_*`、`recorded_at`/`created_at`/`expires_at`、`supersedes`、`relationship`（`{subject, relation, object}` 或 `null`）、`entry_id` |

**已删除的旧 `wm` 和 `graph` 记忆层级：** 任务工作态 `wm` 交给技能/Agent 任务状态管理，文本三元组 `graph` 记忆改为使用 BY_RAG 的 **Neo4j 文档知识图谱**（`/graph/*`、`graph_search` 等文档图谱接口/工具完全不变），或在 `semantic`/`stm` 的 `relationship` JSON 字段中记录。任何携带 `tier: "wm"`、`tier: "graph"`、`target: "wm"`、`target: "graph"` 或在 `tiers` 中显式包含 `wm`/`graph` 的请求都会返回 **HTTP 422**；不传 `tiers` 只检索上述 3 种层级。升级后旧 Qdrant 集合中遗留的 `wm`/`graph` 向量也绝不会被召回。三层均输出规范 JSON，支持**宽容格式容错清洗**（LLM 非文本字段格式瑕疵自动修复并在 `metadata.format_repaired: true` 标记，绝不丢弃有意义的正文）、双时态过滤（`as_of` 按记录时间、`valid_at` 按事件/生效时间）、全层级 TTL 过期过滤以及显式/单值自动取代（`supersedes` / `auto_supersede`）。完整 Schema 见 [`MEMORY_TIERS_AND_SCHEMAS.md`](MEMORY_TIERS_AND_SCHEMAS.md)。

> **特权角色陷阱（务必小心）：** `byrag-mem` 内部定义了特权角色 `PRIVILEGED_ROLES = ["admin", "owner", "system", "service"]` —— **这些角色可以读取任意属主的私有记忆！**
> - `byrag-mcp` 对所有经过验证的 HTTP 调用方**强制使用 `actor_role = "user"`**，且绝不允许通过工具参数 `actor_role` 覆盖，这正是为了堵死“调用方伪装 admin/service 读取他人私有记忆”的路径。
> - 你们自己写后端直接调用 `byrag-mem` 时，**绝不要为了省事给普通用户请求传 `actor_role: "service"` 或 `"admin"`**，否则私有层级隔离形同虚设！

---

### 6.5 AMF 如何集成 —— 两种具体方式

#### 6.5.1 方式 ①：AMF 文档扇出（`AGENT_MEMORY_BYRAG_DOCS_*`）

AMF（`amf-gateway`）可以在自身的检索链路里自动把 BY_RAG 文档检索与记忆检索合并返回。

在 `.env.full-stack` 中配置并重建 `amf-gateway`：

```bash
AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1
AGENT_MEMORY_BYRAG_DOCS_URL=http://byrag-api:8000
# 可选项（默认继承主密钥与 2000ms / top_k=5）：
# AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY=<与 BYRAG_TENANT_PROJECTION_KEY 一致>
# AGENT_MEMORY_BYRAG_DOCS_TIMEOUT_MS=2000
# AGENT_MEMORY_BYRAG_DOCS_TOP_K=5
```

**AMF 用户发起请求时发生什么：**
- AMF 先用 AMF 自己的 JWT 完成用户鉴权，拿到 `tenant_id`、`workspace_id` 和用户 ID。
- AMF 向 `byrag-rag` `POST /api/retrieve`（**只检索，绝不调用 `/api/query` 或 LLM 生成**）发起扇出请求：
  - `X-Byrag-Tenant-Key: <AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY>`（投影服务密钥 —— AMF 作为可信身份代理为身份背书）
  - `X-Tenant-Id: <AMF tenant_id>`
  - `X-Workspace-Id: <AMF workspace_id>`
  - `X-Actor-User-Id: <AMF user id>`
  - JSON 请求体 `{"question": q, "top_k": top_k}`。

**方式 ① 的安全与停用契约（生产必读）：**
- **信任模型：** 扇出请求里，`byrag-rag` 信任 AMF 断言的 `sub`/`tenant_id`/`workspace_id`，**前提是 AMF 持有有效的投影密钥**（默认主密钥 `BYRAG_TENANT_PROJECTION_KEY`）。
- **`byrag-rag` 仍然会拦截什么：** 每次扇出请求都会检查 `byrag-rag` 自己的 `tenant_projections.is_active`、`external_user_mappings.is_active` 和 `users.is_active`。只要在 `byrag-rag` 里把用户或租户设为 `is_active = false`，扇出检索立即得到 `403`。
- **`byrag-rag` 不会自动做什么（关键！）：** **在 AMF 自己的数据库里禁用某个用户，不会自动把 `byrag-rag` 里的 `is_active` 改成 `0`！**
  - **生产 IAM 一致性强烈建议：** 在你们权威 IAM（AMF 管理员事件、OIDC IdP 生命周期 webhook/SCIM，或定时对账任务）与 `byrag-rag` 的 `POST /api/tenant/sync/users` 之间建立**用户同步 / 停用桥接**（离职/禁用推 `is_active: false`，复职推 `is_active: true`；租户下线推 `/api/tenant/sync/tenants` 的 `is_active: false`）。**不要**只指望“他登不进 AMF 了”来保护语料库 —— 如果还有其他网关或集成路径能直达 `byrag-rag`，残留未停用的 BY_RAG 用户映射就成了敞口。
  - 同样注意上游传来的 `X-Workspace-Id` 一致性：在默认 `separate` 模式下不同 `X-Workspace-Id` 会对应不同内部语料库；如果你希望外部租户在所有工作空间共享同一个文档库，要么配置 `BYRAG_TENANT_WORKSPACE_ISOLATION=shared`（仅限新建未占用租户），要么使用**显式语料绑定**（模式 3）锁定到指定 `N`。

#### 6.5.2 方式 ②：通过 `byrag-mcp` `context_pack` 走 MCP（Claude Code / Codex / 自研 Agent）

Agent 通过 `byrag-mcp`（本地 `stdio`，或全栈 compose `--profile mcp` 下的 HTTP `POST http://127.0.0.1:18090/mcp`）调用 `context_pack`：
- **MCP HTTP 每次请求鉴权：**
  - `Authorization: Bearer <byrag-rag JWT>` → 向 `byrag-rag` `/api/me` 验证（缓存 20 秒）；记忆查询使用 `/api/me` 的 `tenant_id` 与 `username`（作为 `actor_user_id`），`actor_role="user"`；文档用调用方 Bearer JWT 调 `/api/retrieve`。
  - `X-Byrag-Tenant-Key` + `X-Tenant-Id`（可选 `X-Workspace-Id`、`X-Actor-User-Id`） → 用 `BYRAG_MCP_TENANT_SERVICE_KEYS[tenant_id]` 或主密钥 `BYRAG_MCP_RAG_PROJECTION_KEY` 常量时间校验；随后 `context_pack` 用**校验通过的 `tenant_id`** 同时调用 `byrag-mem` 和 `byrag-rag`（工具参数里的 `tenant_id` 永远被忽略）。
- **Compose 启动 MCP（opt-in profile）：**
  ```bash
  docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml \
    --profile infra --profile byrag --profile amf --profile mcp up -d
  ```
- **安全警告 —— `byrag-mcp-http` 的无请求头默认作用域：**
  **不带任何身份请求头**的请求也会被接受，并以环境变量默认作用域（`BYRAG_MCP_TENANT_ID` 默认 `tenant`、`BYRAG_MCP_WORKSPACE_ID` 默认 `workspace`）运行，使用 `BYRAG_MCP_RAG_PROJECTION_KEY` 读文档、`BYRAG_MCP_MEMORY_KEY` 读写记忆！`byrag-mcp-http` 对无请求头请求**没有内置鉴权**，因此务必保持宿主机绑定在 `BIND_ADDR=127.0.0.1`（compose 默认发布 `${BIND_ADDR:-127.0.0.1}:${BYRAG_MCP_HOST_PORT:-18090}`）或用防火墙限制来源；如需监听非 loopback，必须放在你们自己的鉴权网关之后。

---

## 7. 安全最佳实践

1. **绝不把 `byrag-mem` 直接暴露给最终用户或浏览器。** `byrag-mem` 是**服务到服务**的后端接口，仅靠一个共享服务密钥 `MEMORY_SERVICE_API_KEY`（请求头 `x-agent-memory-service-key`）加租户白名单保护。任何拿到 `MEMORY_SERVICE_API_KEY` 的人都能伪造任意 `tenant_id` 和任意 `actor_role`。只允许 `byrag-mcp`、`amf-gateway` 等可信后端在内网调用它。
2. **绝不在浏览器前端、App 或公开 JS 代码里使用服务密钥。** 无论是 `BYRAG_TENANT_PROJECTION_KEY`、`BYRAG_TENANT_SERVICE_KEYS` 还是 `MEMORY_SERVICE_API_KEY`，都是对应范围内的完全身份伪装凭证。浏览器端请使用 BY_RAG 原生 JWT 或带 PKCE 的 OIDC 授权码流程；服务密钥只放在后端服务器、AMF 网关或 `byrag-mcp` 服务端。
3. **用 `BYRAG_TENANT_SERVICE_KEYS` 做最小权限隔离。** 给租户 A 的后端只发 A 的专属密钥，绝不发主密钥。`BYRAG_TENANT_PROJECTION_KEY` 主密钥只留给平台控制面（同步、主密钥绑定、跨租户管理）。
4. **定期轮换密钥。**
   - 用 `openssl rand -hex 32` 生成 256 位密钥。
   - 轮换时同步修改所有关联服务的环境变量（`BYRAG_TENANT_PROJECTION_KEY`、`BYRAG_TENANT_SERVICE_KEYS`、`MEMORY_SERVICE_API_KEY`、`BYRAG_MCP_RAG_PROJECTION_KEY`、`BYRAG_MCP_TENANT_SERVICE_KEYS`、`AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY`），一起重启生效，并验证旧密钥返回 `401`。由于 `byrag-rag` 只认一个当前生效的主密钥值，建议在维护窗口内协调轮换。
   - OIDC 签名密钥在 IdP 侧正常轮换即可 —— `byrag-rag` 遇到未知 `kid` 会自动触发 JWKS 重新拉取（缓存 `jwks_cache_ttl_secs` 默认 300 秒）。
5. **OIDC 安全防线：**
   - 外部 OIDC **只允许非对称算法**（`RS256`、`RS384`、`RS512`、`ES256`、`ES384`、`EdDSA`）。算法混淆攻击（`HS256` 拿 RSA 公钥当 HMAC 密钥签 token）在选 key 之前就被 `alg` 白名单和 `kty=oct` 拒绝彻底拦截。
   - 务必精确配置期望的 `audience`（绝不关闭 `aud` 校验）和精确的 `issuer`。
   - **JWKS 缓存与轮换：** `byrag-rag` 缓存 IdP 的 JWKS（`jwks_cache_ttl_secs`，默认 `300` 秒），遇到未知 `kid` 会立即在互斥锁保护下只重新拉取一次 JWKS，保证 IdP 密钥轮换期间不会出验证中断窗口。
   - BY_RAG 原生会话 JWT 使用 `HS256`（密钥 `BYRAG_AUTH_SECRET_KEY` / `AUTH_SECRET_KEY`），与外部 OIDC 验签模块完全隔离，互不接受对方 token。
6. **网络监听与防火墙：**
   - `byrag-mcp` 始终用 `BIND_ADDR=127.0.0.1` 绑定回环地址（或用防火墙限制来源），因为无请求头默认作用域是无鉴权的。
   - `byrag-rag` 与 `byrag-mem` 监听内网地址（`BIND_ADDR`），只对可信后端开放；如需公网访问 `byrag-rag`，前面必须放带鉴权的反向代理（或网关校验 IAM 会话状态后转发）。**永远不要把 `byrag-mem` 裸奔到公网。**
7. **区分 `semantic` 共享记忆与 `preferences`/`stm` 私有记忆：** 见 [§6.4](#64-记忆层级私有-vs-共享切勿混淆)。核心原则：MCP 已强制 `actor_role="user"`；你们自己的后端直连 `byrag-mem` 时也必须传 `actor_role="user"` 和真实 `actor_user_id`（不要传 `"admin"`/`"service"`），并始终携带 `X-Actor-User-Id`（省略时文档侧变成 `svc_<hash>` 主体，私有记忆没有明确用户属主）。
8. **保护 `auth.db` 与语料文件：** `auth.db`（SQLite WAL 模式）存有 bcrypt 哈希、邀请码哈希与投影映射。放在本地磁盘、权限设 `0600`、定期一致性备份，多机集群切勿放在 NFS/EFS 上做多写者共享。
9. **像对待密码一样对待邀请码传输：** `byrag_inv_...` 必须通过加密且已认证的渠道（HTTPS / 企业 IM 私聊）从原生所有者交给指定外部管理员；建议每次创建都传 `external_tenant_id` 限定接收方、使用短 TTL（如 15–30 分钟），一旦送达失败立即按 `id` 撤销。
10. **主密钥绑定 vs 邀请码绑定的取舍：** 在你们自己的平台内部（主密钥保管已严格受控）用功能 A 最高效；把语料使用权授予一个**绝不能看到主密钥**的客户或团队时，一律用功能 B 邀请码绑定。

---

## 8. 完整参数与请求头参考表

### 8.1 HTTP 请求头

| 请求头 | 使用场景 | 说明 |
|---|---|---|
| `Authorization: Bearer <jwt>` | 所有受保护接口、`/api/tenant/bindings/invites*`、`/api/tenant/bindings/unbind`、`/api/tenant/bindings/redeem` | BY_RAG 原生 HS256 JWT（在普通接口与兑换接口也接受外部 OIDC JWT）。优先于 `X-Byrag-Tenant-Key`；无效 Bearer 直接失败关闭（`401`/`403`）。 |
| `X-Byrag-Tenant-Key` | 投影接口、`/api/tenant/sync/*`、`/api/tenant/bindings*`、`byrag-mcp` HTTP | 主密钥（`BYRAG_TENANT_PROJECTION_KEY`）或专属密钥（`BYRAG_TENANT_SERVICE_KEYS`）。`POST/GET/DELETE /api/tenant/bindings` 必填且必须是主密钥。 |
| `X-Tenant-Id` | 投影接口（非 sync/非 binding 接口用服务密钥时必填） | 外部租户 ID（`1..=200` 字符，无控制字符）。使用专属密钥时必须等于其绑定租户。 |
| `X-Workspace-Id` | 可选（投影接口） | 外部工作空间 ID（`<=200` 字符）。一旦存在显式绑定，语料选择忽略它；但在 `context_pack` 中仍会作为记忆工作空间作用域。 |
| `X-Actor-User-Id` | 可选（投影接口） | 外部用户 ID（`<=200` 字符、非空白）。省略 → 使用租户服务主体 `svc_<hash>`。 |
| `Content-Type` | 所有 `POST` JSON 接口 | 必须为 `application/json`，否则 `415 Unsupported Media Type`。 |
| `x-agent-memory-service-key` | `byrag-mem`（仅限服务间调用） | `byrag-mem` 服务密钥（`MEMORY_SERVICE_API_KEY`）。客户端永远不应直接发送。 |

### 8.2 显式绑定接口速查（`/api/tenant/bindings*`）

| 路径 | 方法 | 允许的调用方 | 请求参数 / 请求体 | 成功响应 | 主要错误码 |
|---|---|---|---|---|---|
| `/api/tenant/bindings` | `POST` | 仅主密钥 | `{"external_tenant_id": "...", "internal_tenant_id": "<已存在的N>"}`（`workspace_id` 可选，绑定范围恒为租户级） | `201` 新建 / `200` 已存在：`{external_tenant_id, internal_tenant_id, binding_kind:"master", bound:true, created, is_active}` | `401` 无密钥/错密钥；`403` 专属密钥/JWT/OIDC；`404` `N` 不在 `tenants`；`409` `N` 已绑定别的外部租户 |
| `/api/tenant/bindings` | `GET` | 仅主密钥 | — | `200` `{"bindings": [{external_tenant_id, internal_tenant_id, binding_kind, bound_by, is_active, tenant_name, created_at, updated_at}]}` | `401`/`403` |
| `/api/tenant/bindings` | `DELETE` | 仅主密钥 | 查询参数 `?external_tenant_id=...` | `200` `{external_tenant_id, internal_tenant_id, bound:false, unbound:true}` | `400` 缺查询参数；`404` 未绑定 |
| `/api/tenant/bindings/unbind` | `POST` | 主密钥（任意绑定）**或**原生 BY_RAG JWT（仅限自身语料库的 `invite` 绑定） | `{"external_tenant_id": "..."}` | `200` `{external_tenant_id, internal_tenant_id, bound:false, unbound:true}` | `401`/`403`（含原生 JWT 试图解绑 master 绑定）；`404` 未绑定 |
| `/api/tenant/bindings/invites` | `POST` | 仅原生 BY_RAG JWT | `{"expires_in_secs": 1800, "external_tenant_id": "可选限定"}`（全部可选） | `201` `{invite_token:"byrag_inv_<64hex>", expires_at, internal_tenant_id, external_tenant_id}` | `401` 未认证；`403` ProjectionAuth（服务密钥/OIDC）；`400` `external_tenant_id` 非法 |
| `/api/tenant/bindings/invites` | `GET` | 仅原生 BY_RAG JWT | — | `200` `{"invites": [元数据，不含 token 与 token_hash]}` | `401`/`403` |
| `/api/tenant/bindings/invites/revoke` | `POST` | 仅原生 BY_RAG JWT | `{"id": <整数>}` | `200` 邀请元数据，`revoked: true` | `404` id 不存在或不属于本租户；`403` ProjectionAuth |
| `/api/tenant/bindings/redeem` | `POST` | 主密钥、匹配的专属密钥、匹配的 OIDC JWT；当 `BYRAG_TENANT_PROJECTION_KEY` **未设置**时也允许仅凭邀请码 | `{"invite_token": "byrag_inv_...", "external_tenant_id": "..."}` | `200` `{external_tenant_id, internal_tenant_id, binding_kind:"invite", bound:true, is_active:true}` | `400` 过期/撤销/已用（非枚举文案）；`401` 主密钥已配置时匿名调用；`403` 原生 JWT、跨租户密钥或租户限定不符；`404` token 不存在；`409` 目标语料已被其他外部租户绑定；`429` 触发限流（30/分钟/目标租户） |

### 8.3 RAG 与同步参数速查

| 接口 / 工具 | 参数规则 |
|---|---|
| `POST /api/retrieve` | `question`（**必填**，**不是 `query`**；字符串 1–4000 字符，trim 后非空白）；`top_k`（**`1..=20`**，默认 `5`，越界 `422`）；`use_bm25`、`use_graph`、`use_rerank`（可选 bool）；`auto_route`（bool，在 `/api/retrieve` 默认 `true`）。`deny_unknown_fields`：多传未知字段直接 `422`。语料未构建返回 `400` `"Missing required files: corpus metadata. Please build the database first."` |
| `POST /api/query` | 同上，另支持 `check_groundedness`（可选 bool）与 `reasoning_effort`（`minimal`/`low`/`medium`/`high`），`auto_route` 默认 `false` |
| `POST /api/build`（JSON） | `documents: [{"name": "file.md", "text": "..."}]`（不能为空，空则 `422`），`chunk_sizes`（如 `"500"`、`"500,1000"`），`generate_questions`（JSON 默认 `false`），`use_bm25`（JSON 默认 `true`）。`multipart/form-data` 上传需 `files` 字段且 `generate_questions` 默认 `true` |
| `POST /api/tenant/sync/users` | `external_tenant_id`（主密钥/JWT 必填；专属密钥可省略默认用绑定租户）、`workspace_id`（**省略 = 全租户所有现存及未来工作空间生效**，写入 `external_user_global_status` 且返回 `propagated_tenant_wide: true`；非空 = 仅该工作空间生效，返回 `propagated_tenant_wide: false`，且全局 `is_active=false` 仍一票否决）、`users` 数组（**1..=500** 条；空数组或 `>500` 返回 `422`）。每项：`external_user_id`（必填，≤200 字符、无控制字符）、`is_active`（可选 bool，默认 `true`）、`role`（可选字符串 ≤100 字符，仅展示用途） |
| `POST /api/tenant/sync/tenants` | `external_tenant_id`（必填）、`workspace_id`、`name`（≤200 字符）、`workspace_isolation`（仅 `"separate"` 或 `"shared"`，否则 `422`）、`is_active`（可选 bool）、`internal_tenant_id`（仅主密钥可传，不可变，绝不能指向已存在的原生非投影租户 ID） |
| `context_pack`（MCP 工具） | `query`（**注意这里叫 `query`**，1–4000 字符）、`top_k`（`1..=50`，默认 `8`，记忆条数）、`doc_top_k`（入参 `1..=50`，自动夹到 `/api/retrieve` 的 `1..=20`，默认 `5`）、`tiers`（`preferences`、`semantic`、`stm` 的子集；`wm`/`graph` 会被拒绝）、`include_memory`（默认 `true`）、`include_documents`（默认 `true`，两者至少一个为 `true`）、`timeout_ms`（`50..=10000`，默认 `2000`）、`max_chars`（`200..=100000`，默认 `12000`）、`conversation_id`（可选，启用 `stm` read lane）、`use_bm25`/`use_graph`/`use_rerank`、`auto_route`（默认 `false`）。**不接受** `tenant_id`、`actor_user_id`、`actor_role` 作为工具参数（`additionalProperties: false`） |
| `byrag-mem` 逻辑 ID 与“点安全（dot-safe）”路径 | `tenant_id`、`workspace_id`、`actor_user_id` 逻辑值里**可以带`.` 点号、`@`、中文**（如 `zhang.san@corp.com`、`tenant.prod`）。`byrag-mem` **只在拼磁盘目录名时**把 `.` 转成 `%2E`、`%` → `%25`、`/` → `%2F`、`\` → `%5C` 和控制字符百分号编码（编码后总长上限 200 字节，超出 `422`；永远不会形成 `.` 或 `..`），元数据与 Qdrant 过滤始终保留原始字符串；`/read`、`/delete` 同时接受原始路径和编码路径。对比之下，`byrag-rag` 的内部语料目录 `internal_tenant_id` 必须匹配 `^[A-Za-z0-9_-]{1,64}$`，所以带`.`/中文的外部 ID 自动投影时会哈希成 `<prefix>_<hash8>`。 |

### 8.4 `byrag-mcp` 环境变量速查

| 变量 | 默认值 | 作用 |
|---|---|---|
| `BYRAG_MCP_MEMORY_URL` / `BYRAG_MCP_MEMORY_KEY` | `http://127.0.0.1:8080` / 未设置 | `byrag-mem` 地址与服务密钥（compose 中对应 `MEMORY_SERVICE_API_KEY`） |
| `BYRAG_MCP_RAG_URL` / `BYRAG_MCP_RAG_JWT` | `http://127.0.0.1:8000` / 未设置 | `byrag-rag` 地址与兜底静态 Bearer JWT |
| `BYRAG_MCP_RAG_PROJECTION_KEY` | 未设置 | 调 `byrag-rag` 用的投影密钥（compose 默认继承 `BYRAG_TENANT_PROJECTION_KEY`）；同时也是 MCP HTTP 上接受的主密钥 |
| `BYRAG_MCP_TENANT_SERVICE_KEYS` | 未设置 | MCP HTTP 接受的各租户专属密钥 JSON（`{"acme-corp":"key-a"}`） |
| `BYRAG_MCP_TENANT_ID` / `BYRAG_MCP_WORKSPACE_ID` | `tenant` / `workspace` | 无身份头（环境默认模式）下的默认租户/工作空间 |
| `BYRAG_MCP_BIND` | 本地 `127.0.0.1:8099`（compose 容器内设 `0.0.0.0:8099`、宿主机发布在 loopback） | `byrag-mcp-http` 监听地址 |
| `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` | stdio `true` / HTTP `false` | 未验证的默认模式调用方能否用工具参数覆盖作用域（已验证的 HTTP 调用方永远锁定在已验证 `tenant_id`） |

---

## 9. 常见排错速查表（Troubleshooting）

| HTTP 状态 / 现象 | 常见原因 | 解决办法 |
|---|---|---|
| `/api/retrieve`、`/api/me` 返回 **`401` "Could not validate credentials"** | 没带凭证、JWT 过期/无效、`X-Byrag-Tenant-Key` 错误、只带了 `X-Tenant-Id` 没带密钥 | 带有效原生/OIDC JWT（`Authorization: Bearer ...`），或带 `X-Byrag-Tenant-Key` + `X-Tenant-Id`。只传 `X-Tenant-Id` 永远 `401`（即使 `BYRAG_ALLOW_ANON=1`）。 |
| 绑定接口 `/api/tenant/bindings*` 返回 **`401`** | 没带 `Authorization` 也没带 `X-Byrag-Tenant-Key`（或密钥填错） | 按接口要求带 `X-Byrag-Tenant-Key: <主密钥>` 或 `Authorization: Bearer <原生JWT>`。绑定接口永远拒绝匿名访问。 |
| `POST /api/tenant/bindings/redeem` 返回 **`401`** | 服务端**配置了** `BYRAG_TENANT_PROJECTION_KEY`，而你在没带服务密钥/OIDC token 的情况下调用兑换 | 加上 `X-Byrag-Tenant-Key`（主密钥，或该租户在 `BYRAG_TENANT_SERVICE_KEYS` 中的专属密钥）或有效 OIDC Bearer。仅凭 token 免密钥兑换只在服务端**未配置** `BYRAG_TENANT_PROJECTION_KEY` 时开放。 |
| `byrag-mem` 返回 **`401`** | `x-agent-memory-service-key` 缺失或不一致 | `byrag-mem` 只应由 `byrag-mcp` / `amf-gateway` 调用；检查 `BYRAG_MCP_MEMORY_KEY` 与 `MEMORY_SERVICE_API_KEY` 一致。 |
| `POST /api/tenant/bindings` 返回 **`403`** | 用了租户专属密钥（`BYRAG_TENANT_SERVICE_KEYS`）、原生 JWT 或 OIDC JWT | `POST/GET/DELETE /api/tenant/bindings` **只认平台主密钥**（`BYRAG_TENANT_PROJECTION_KEY`）。没有主密钥请改用功能 B 邀请码流程。 |
| `POST /api/tenant/users` 返回 **`403`** | 用投影凭证（`ProjectionAuth`：服务密钥或外部 OIDC JWT）调用 | 投影租户必须用 `POST /api/tenant/sync/users` 管用户。`POST /api/tenant/users` 仅限原生 BY_RAG JWT（在本租户创建本地密码账号）。 |
| 返回 **`403` "Inactive user"** 或 **"Projected tenant is deactivated"** | 用户 `external_user_mappings.is_active` / `users.is_active` 为 `0`，或租户 `tenant_projections.is_active` 为 `0` | 用主密钥或绑定的专属密钥调 `POST /api/tenant/sync/users`（`is_active: true`）或 `POST /api/tenant/sync/tenants`（`is_active: true`）恢复。千万不要试图通过创建本地账号绕过 —— 这正是投影调用 `POST /api/tenant/users` 返回 `403` 的原因。 |
| 返回 **`403` "Service key is bound to a different external_tenant_id"** | A 租户的专属密钥配了 `X-Tenant-Id: B`（或兑换 body 里写了 `B`） | 把 `X-Tenant-Id` / body `external_tenant_id` 改成该专属密钥绑定的租户 A，或换用 B 的有效密钥/主密钥。 |
| 返回 **`403` "Invite is restricted to a specific external tenant."** | 邀请创建时锁死了 `external_tenant_id: "X"`，但兑换时传了 `"Y"` | 改用匹配的 `external_tenant_id`（`X`）重新兑换。放心，这次 `403` **没有消耗**你的邀请码！ |
| 原生 JWT 兑换返回 **`403`** | 带原生 BY_RAG `Authorization: Bearer` 调用 redeem | 改从外部侧用 `X-Byrag-Tenant-Key`（服务密钥）或外部 OIDC JWT 兑换 —— 若服务端未设主密钥也可不带任何头兑换。 |
| `POST /api/tenant/bindings` 返回 **`404`** | 目标 `internal_tenant_id` 不在 `tenants` 表中 | 去原生用户 `GET /api/me` 里复制精确的 32 位 hex `tenant_id`。绑定绝不会替你创建新原生租户。 |
| 兑换返回 **`404`** | `invite_token` 复制不完整、前缀不对或从未签发 | 检查是否为完整的 `byrag_inv_<64位hex>`（总长 74 字符）。 |
| 撤销或解绑返回 **`404`** | 邀请 `id` 属于别的租户，或该 `external_tenant_id` 当前没有生效绑定 | 先调 `GET /api/tenant/bindings/invites`（原生 JWT）或 `GET /api/tenant/bindings`（主密钥）核对。跨租户撤销故意返回 `404` 而非 `403`（防枚举探测他人邀请 ID）。 |
| **`409` "internal_tenant_id is already bound to external tenant '...'"** | 一语料一绑定原则：`N` 已绑定到另一个外部租户 | 确认需要更换的话，先 `POST /api/tenant/bindings/unbind` 解绑当前外部租户（`N` 和数据完全安全），再给新租户绑定/兑换。**因 `409` 失败的邀请码不会被消耗！** |
| **`400` "Invite is invalid, expired, revoked, or already used."** | 邀请码已被兑换（一次性）、已撤销或已过期（`expires_at <= now`） | 重新创建邀请（`POST /api/tenant/bindings/invites`）。该文案刻意不区分原因以防枚举。 |
| **`422` "Failed to deserialize the JSON body" / "Invalid request body"** | JSON 字段类型不对或漏必填字段（如把整数 `id` 传成字符串、漏 `question`、漏 `invite_token`） | 对照 §8 参数表。撤销接口的 `id` 必须是整数。 |
| `/api/retrieve` 报 **`422` `top_k` 或未知字段** | `top_k > 20` 或 `< 1`，或者把问题字段写成了 `query` 而不是 `question`（多传未知字段 `query` 也会 `422`！） | `/api/retrieve` 字段名是 **`question`**，`top_k` 必须在 **`1..=20`**。（MCP 工具 `context_pack` 的参数名才叫 `query`，且会自动把 `doc_top_k` 夹到 `20` 以内。） |
| `/api/tenant/sync/users` 返回 **`422`** | `users` 为空或超过 `500` 条，或 `external_user_id` 超长/含非法字符 | 按每次 `1..=500` 条分批推送。 |
| `/api/retrieve` 返回 **`400` "Missing required files: corpus metadata..."** | 该 `internal_tenant_id` 下还没有构建过语料（典型场景：刚解绑后外部租户回到自己的空租户；或投影落到了自动分配的租户） | 检查是否绑定到了**预期的**原生 `N`（`GET /api/tenant/bindings` 或 `/api/me` 核对），或先用 `POST /api/build` / `/api/jobs/build` 入库文档。在 `context_pack` 中这种 `400` 会按优雅降级处理（`degraded: true`），而不是鉴权失败。 |
| **禁用用户在别的工作空间还能访问** | 旧版本未做跨工作空间传播；或先全局停用后又传了非空 `workspace_id`（全局状态为 `0` 时单工作空间 `true` 不会解除全局封禁） | 使用当前版本，离职/封禁时**省略 `workspace_id`** 调 `/api/tenant/sync/users`：写入 `external_user_global_status`、更新所有现存工作空间映射，并封死未来任何新工作空间的 JIT 绕过 |
| **IAM 里改了人，BY_RAG 访问状态没跟着变** | 停用状态没推给 `byrag-rag`，或命中 `byrag-mcp` 对 Bearer JWT 的 20 秒 `/api/me` 缓存 | 主动调 `/api/tenant/sync/users` 推 `is_active: false`（整租户下线推 `is_active: false` 到 `/api/tenant/sync/tenants`）。MCP Bearer JWT 调用方最多等 20 秒缓存过期（投影密钥方式每次查 DB，立即生效）。 |
| `byrag-mem` 对带点号/斜杠的 ID 报 **`422`** | 编码后超过 200 字节，或 trim 后为空 | 注意：`.` 点号本身（如 `tenant.prod`、`zhang.san@corp.com`）**完全支持**，在磁盘上会被安全编码为 `%2E`！请检查字符串非空且长度不过长，`workspace_id` 尽量使用干净短标识。 |
