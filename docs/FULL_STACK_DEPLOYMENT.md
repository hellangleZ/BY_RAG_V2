# BY_RAG + AMF 全栈部署指南（Rust 版）

[English](FULL_STACK_DEPLOYMENT.en.md) | **简体中文**

本文档对应 `docker-compose.full-stack.yml`，把 **BY_RAG（文档/图谱 RAG + 后台 worker + `byrag-mem` 记忆服务）+ AMF（统一网关 + 异步蒸馏 worker）+ Redis + Qdrant + Neo4j** 用一套编排管起来。

## 客户要准备什么（只有 3 步）

1. **两个仓库放同级目录**（客户机装有 Docker 24+、Docker Compose v2、`openssl`、`bash`）：
   ```bash
   git clone https://github.com/hellangleZ/BY_RAG_V2.git
   git clone https://github.com/hellangleZ/Agent-MemoryForge.git
   cd BY_RAG_V2
   ```
   如果两个仓库不在同级目录，在 `.env.full-stack` 里设置 `BYRAG_BUILD_DIR` 和 `AMF_BUILD_DIR` 的绝对路径即可。

2. **生成配置文件（密码全部自动生成，不用手编）**：
   ```bash
   ./scripts/init-full-stack-env.sh
   ```
   它会生成 `.env.full-stack`（权限 `600`），每个密钥都是独立随机值。
   打开 `.env.full-stack`，**你只需要改模型配置这几项**：
   - `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（如 `openai_responses` 协议的模型网关）
   - `EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`（以及 `QDRANT_VECTOR_SIZE`，默认 `1024`）
   - 可选：`RERANK_BASE_URL`、`RERANK_API_KEY`、`RERANK_MODEL`、`DECISION_API_URL`、`DECISION_API_KEY`

3. **一条命令启动**：
   ```bash
   ./scripts/deploy-full-stack.sh up
   ```
   脚本会自动：校验 compose 配置 → 构建镜像 → 后台启动全部服务 → 等待健康检查 → **自动做一轮真实冒烟测试**（验证 `byrag-api` 健康、`byrag-mem` 鉴权拦截、`AMF -> byrag-mem` 写入+召回闭环），全过才打印 `Smoke checks PASSED.`。

常用维护命令：
```bash
./scripts/deploy-full-stack.sh status   # 查看容器状态
./scripts/deploy-full-stack.sh smoke    # 再跑一次跨服务冒烟测试
./scripts/deploy-full-stack.sh logs     # 查看日志
./scripts/deploy-full-stack.sh down     # 停止并移除容器（保留数据卷）
```

## 跨机部署（AMF 和 BY_RAG 不在同一台机器）

**推荐拆法**（最省事，只跨一条记忆链路）：
- **机器 A（BY_RAG 机）**：跑 `infra`（Redis/Qdrant/Neo4j）+ `byrag`（`byrag-api`、`byrag-worker`、`byrag-mem`）。
- **机器 B（AMF 机）**：只跑 `amf`（`amf-gateway`、`amf-distill-worker`）。

**机器 A 操作**：
```bash
./scripts/init-full-stack-env.sh
# 编辑 .env.full-stack 填模型配置；把 BIND_ADDR 和 INFRA_BIND_ADDR 改为机器 A 的内网 IP（如 192.168.1.20），
# 防火墙只放行机器 B 的内网 IP（切勿对公网开放 Redis/Qdrant/Neo4j 端口！）
./scripts/deploy-full-stack.sh up --roles infra,byrag
```

**机器 B 操作**：
```bash
# 把机器 A 的 .env.full-stack 原样复制一份到机器 B（保证密钥一致），然后改下面这几项指向机器 A：
#   BYRAG_MEM_URL=http://<机器A内网IP>:8010
#   REDIS_HOST=<机器A内网IP>
#   REDIS_PORT=6379
# 如果 BYRAG_REDIS_URL 用了容器名 redis，也改成机器 A 的内网 IP（或者不设 BYRAG_REDIS_URL，只设 REDIS_HOST）
./scripts/deploy-full-stack.sh up --roles amf
```

> **超时已经按跨机环境放宽**：最新 `main` 中 LLM 默认超时为 `1200s`（20 分钟），非 LLM 网络/检索默认超时已 ×3（AMF 融合上下文预算 `2700ms`、上限 `3000ms`，AMF 调 `byrag-mem` HTTP 超时 `7500ms`，`byrag-mem` 批量检索默认预算 `4500ms`、上限 `15000ms`）。跨机专网延迟在几十毫秒级即可稳定工作。

## 架构与存储边界（重要）

- **两套数据严格分卷**：
  - `byrag_shared_data`（`/shared`）：`byrag-rag` 的文档语料 `corpus.sqlite`（WAL）和 `auth.db`。`byrag-rag` 和 `byrag-worker` **必须共用这一份本地卷**（如果在两台机器上分别跑 `byrag-api` 和 `byrag-worker`，需要 `JOB_BACKEND=redis` 并让它们指向同一台机器上的存储目录，或者只用单机部署 BY_RAG）。
  - `byrag_mem_data`（`/data/mem_workspaces`）：`byrag-mem` 的记忆 Markdown + SQLite FTS 索引。与语料完全隔离，`DELETE /api/corpus` 清空文档不会误删 Agent 记忆。
  - `amf_gateway_runtime`：AMF Portal 的 `portal_auth.db`、`portal_config.json`、`usage.db`（只存登录用户/租户配置/配额；记忆数据存在 `byrag-mem`）。
- **SQLite WAL 绝不能放 NFS / EFS / SMB 网络盘**：WAL 共享内存与文件锁在网络文件系统上不可靠，会导致数据库损坏。跨机共享请走 HTTP API 或 Redis，不要共享 WAL 文件。
- **端口默认只绑 `127.0.0.1`**：单机启动后外部电脑默认访问不到，安全优先。要给其他机器调用再改 `BIND_ADDR`。
- **镜像与构建入口**：
  - BY_RAG 使用本仓库 `Dockerfile.rust`（包含 `byrag-rag-server`、`byrag-worker`、`byrag-mem`，以及 **`byrag-mcp` / `byrag-mcp-http`** 共五个 Rust 二进制；`byrag-mcp` 服务默认不启动，需显式 `--profile mcp`）。
  - AMF 使用 AMF 仓库的 `Dockerfile.rust`（`amf` 与 `amf-distill-worker`）。
  - 部署脚本显式启用了 `profile=byrag` 和跨容器网络连通的健康检查（AMF 网关用 `/health` 而非检查本地依赖的 `/readyz`）。

## 企业租户投影与 `context_pack` MCP

在 `docker-compose.full-stack.yml` 中，企业租户投影（`/api/tenant/sync/*`、服务密钥 `X-Byrag-Tenant-Key`、OIDC）、AMF 文档扇出和 MCP HTTP 适配器**默认全部关闭/向后兼容**，按需开启即可。完整背景见[企业租户投影与同步指南](TENANT_PROJECTION_AND_SYNC.zh-CN.md)。

### 1. 配置共享投影密钥 `BYRAG_TENANT_PROJECTION_KEY`

- **全新部署**：执行 `./scripts/init-full-stack-env.sh` 生成的 `.env.full-stack` 已包含随机生成的 `BYRAG_TENANT_PROJECTION_KEY`（`chmod 600`）。
- **已有 `.env.full-stack`（老部署升级）**：`init-full-stack-env.sh` 不会覆盖已有文件。请手动在 `.env.full-stack` 中添加：
  ```bash
  BYRAG_TENANT_PROJECTION_KEY=<openssl rand -hex 32 生成的随机值>
  ```
  这一个密钥默认在三处自动共享（无需重复填写）：
  - `byrag-api`：接收 `BYRAG_TENANT_PROJECTION_KEY`（同时透传 `BYRAG_TENANT_SERVICE_KEYS`、`BYRAG_TENANT_WORKSPACE_ISOLATION` 以及 `BYRAG_OIDC_PROVIDERS` / `BYRAG_OIDC_ISSUER` / `BYRAG_OIDC_AUDIENCE` / `BYRAG_OIDC_JWKS_URL` / `BYRAG_OIDC_TENANT_CLAIM`；留空即关闭，未设 `BYRAG_OIDC_TENANT_CLAIM` 时服务端默认用 `tenant_id`）。
  - `amf-gateway` 文档扇出：`AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` 默认回退到 `${BYRAG_TENANT_PROJECTION_KEY}`（可用 `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` 单独覆盖）。
  - `byrag-mcp`：`BYRAG_MCP_RAG_PROJECTION_KEY` 默认回退到 `${BYRAG_TENANT_PROJECTION_KEY}`（可用 `BYRAG_MCP_RAG_PROJECTION_KEY` 单独覆盖）。
  - 跨机部署时，把同一 `BYRAG_TENANT_PROJECTION_KEY` 放到各台机器的 `.env.full-stack` 中。

### 2. `BYRAG_TENANT_WORKSPACE_ISOLATION`：`separate`（默认）与 `shared` 的选择

Compose 默认 `${BYRAG_TENANT_WORKSPACE_ISOLATION:-separate}`，与服务端默认值完全一致：

| 模式 | 映射行为 | 适用场景 |
|---|---|---|
| `separate`（默认） | 每个 `(X-Tenant-Id, X-Workspace-Id)` 映射到各自独立的 `internal_tenant_id` 文档语料/图谱；不发送 `X-Workspace-Id` 时用租户级 key `""`。不同 workspace 的文档互相隔离。 | 一个企业内部多个部门/工作区各自维护独立知识库，彼此不可见。 |
| `shared` | `X-Tenant-Id` 直接映射到该外部租户的**统一文档语料，不受 workspace 影响**（存储的 `external_workspace_id = ''`，所有 workspace 共用同一 `internal_tenant_id`）。当 `X-Tenant-Id` 是干净的 `1..=40` 位 `[A-Za-z0-9_-]`（且非保留字 `anonymous`）时，候选 `internal_tenant_id = X-Tenant-Id` **逐字 1:1 相等**。 | 企业希望所有 workspace 共享同一个公司级文档库；或外部系统的 `tenant_id` 本身就是干净的 BY_RAG 租户标识（如 UUID）。 |

> **“AMF `tenant_id` == BY_RAG 原生 `tenant_id` 直接复用已有语料”的精确说明（含防碰撞保护）**
> - 映射规则（`derive_internal_tenant_id`）：当 `BYRAG_TENANT_WORKSPACE_ISOLATION=shared`（或请求不带 `workspace_id`）且 `tenant_id` 满足 `^[A-Za-z0-9_-]{1,40}$`（非 `anonymous`）时，`derive_internal_tenant_id` 返回的候选值就是 **`internal_tenant_id = tenant_id` 原字符串**，因此 `shared` 下不同 workspace 都解析到同一个 `internal_tenant_id`，`X-Tenant-Id: <该 tenant_id>` 不需要重新入库即可直接检索该 `internal_tenant_id` 下的文档语料。
> - **原生非投影租户碰撞保护**：为避免外部系统静默抢占 BY_RAG 本地原生账号数据，`allocate_internal_tenant_id` → `internal_id_taken`（`tenant_projection/store.rs`）**不会**自动认领 `tenants` 表中已存在的、**非投影的原生 BY_RAG 租户行**（同样不会认领 `anonymous` 或已绑定给其他投影行的 `internal_tenant_id`），而是回退到确定性的 `<clean_prefix>_<hash8>`（同理 `POST /api/tenant/sync/tenants` 显式指定指向原生非投影租户的 `internal_tenant_id` 也会被拒绝）。
> - **实操建议**：
>   1. 若外部 `tenant_id` 本身是干净的 UUID/标识、且该 `internal_tenant_id` 尚未作为非投影原生租户行存在于 `auth.db`（例如外部系统与 BY_RAG 投影共同使用这套干净 ID 建库），则 `shared` 模式直接实现 `internal_tenant_id = tenant_id`、**跨 workspace 共享同一份 BY_RAG 文档语料而无需重新入库**。
>   2. 如果该 `tenant_id` 已经在 BY_RAG 里作为**非投影原生租户**注册在 `tenants` 表中，直接投影会被防碰撞保护改派到 `<clean_prefix>_<hash8>`，而**不会**指向原生租户原有目录。此时若希望复用那份原生语料，可先通过 `GET /api/tenant/sync/tenants` 确认映射结果，或在受控迁移下把原文档语料目录 / Qdrant payload `tenant_id` 归并到新映射的 `internal_tenant_id`（原生账号方式请继续使用原有 JWT 登录，不走外部投影）。
>   3. 若 `tenant_id` 含 `.` / `:` 等符号或超过 40 字符，哈希规则同样会得到 `<clean_prefix>_<hash8>`。详见[租户投影文档](TENANT_PROJECTION_AND_SYNC.zh-CN.md) §4.1。

### 3. 开启 AMF 文档扇出（让 AMF 记忆检索同时召回 BY_RAG 文档）

默认 `AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=0`（关闭，100% 向后兼容）。在 `.env.full-stack` 中修改后重启（或 `up -d` 重建 `amf-gateway`）：

```dotenv
BYRAG_TENANT_PROJECTION_KEY=<与 byrag-api 相同的密钥>   # 新环境已由 init 脚本生成
AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1
# 以下三项默认值在 Compose 中已配好，单机部署通常无需改动：
AGENT_MEMORY_BYRAG_DOCS_URL=http://byrag-api:8000
# AGENT_MEMORY_BYRAG_DOCS_TIMEOUT_MS=2000
# AGENT_MEMORY_BYRAG_DOCS_TOP_K=5
```

- 开启后，AMF 在处理记忆/上下文请求时会额外调用 BY_RAG `POST /api/retrieve`（纯检索，**绝不调用 `/api/query` 或 LLM**），携带调用方的 `X-Byrag-Tenant-Key`（即上面的投影密钥）、`X-Tenant-Id`、`X-Workspace-Id`（及 `X-Actor-User-Id`）。
- `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` 未单独设置时自动继承 `BYRAG_TENANT_PROJECTION_KEY`；`AGENT_MEMORY_BYRAG_DOCS_URL` 默认 `http://byrag-api:8000`（容器网络内 `byrag-api` 监听 `8000`），因此单机只需把开关设为 `1` 即可开箱工作。跨机拆分时若 `byrag-api` 不在本机，把 `AGENT_MEMORY_BYRAG_DOCS_URL` 改为 `http://<BY_RAG机器内网IP>:8000`（并相应调整 `BIND_ADDR` 与防火墙）。

### 4. 启用 `byrag-mcp` HTTP 服务并调用 `context_pack`（`--profile mcp`）

`byrag-mcp` 服务**只属于 `mcp` profile**（不属于 `byrag`/`amf`/`infra`），因此普通 `deploy-full-stack.sh up` 不会启动它，也不会改变现有端口暴露面。

- **启动方式**（`deploy-full-stack.sh` 仅管理 `infra,byrag,amf` 角色；开启 MCP 请直接用 `docker compose` 加上 `--profile mcp`）：
  ```bash
  # 单机全量 + MCP（也可只写 --profile infra --profile byrag --profile mcp）：
  docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml \
    --profile infra --profile byrag --profile amf --profile mcp up -d --build
  ```
- **监听与端口**：容器内 `BYRAG_MCP_BIND=0.0.0.0:8099`，宿主机映射 `${BIND_ADDR:-127.0.0.1}:${BYRAG_MCP_HOST_PORT:-18090}:8099`，默认访问地址 `http://127.0.0.1:18090`（健康检查 `GET http://127.0.0.1:18090/mcp/health`，MCP 端点 `POST http://127.0.0.1:18090/mcp`）。绝不会占用宿主机 `8000` 端口。
- **调用 `context_pack`（携带按请求租户身份头）**：
  - 客户端每次请求发送 `X-Byrag-Tenant-Key` + `X-Tenant-Id`（可选 `X-Workspace-Id`、`X-Actor-User-Id`，或 `Authorization: Bearer <BY_RAG JWT>`）。`X-Byrag-Tenant-Key` 可以是主密钥 `BYRAG_TENANT_PROJECTION_KEY`，也可以是 `BYRAG_MCP_TENANT_SERVICE_KEYS`（JSON `{"tenant":"key"}` 或 `tenant=key`）中为该租户配置的专属 MCP 密钥（用按租户 key 时，建议同时设置 `BYRAG_MCP_RAG_PROJECTION_KEY` 或确保 `byrag-api` 也配了对应的 `BYRAG_TENANT_SERVICE_KEYS`/`BYRAG_TENANT_PROJECTION_KEY` 以便上游 `byrag-api` 鉴权通过）。
  - 错误/缺失 key 返回 `401`，跨租户 key 返回 `403`；已验证的 `X-Tenant-Id` 会覆盖一切工具参数。

  ```bash
  KEY="$(grep '^BYRAG_TENANT_PROJECTION_KEY=' .env.full-stack | cut -d= -f2-)"
  curl -fsS -X POST http://127.0.0.1:18090/mcp \
    -H 'Content-Type: application/json' \
    -H "X-Byrag-Tenant-Key: ${KEY}" \
    -H 'X-Tenant-Id: acme-corp' \
    -H 'X-Workspace-Id: default' \
    -d '{
      "jsonrpc": "2.0",
      "id": 1,
      "method": "tools/call",
      "params": {
        "name": "context_pack",
        "arguments": {
          "query": "gRPC 客户端超时是多少？",
          "top_k": 5,
          "doc_top_k": 5,
          "timeout_ms": 2000
        }
      }
    }'
  ```
  （健康检查：`curl -fsS http://127.0.0.1:18090/mcp/health`；也可发 JSON-RPC `{"jsonrpc":"2.0","id":0,"method":"tools/list","params":{}}` 查看工具列表。）

- **安全警告 —— 无身份头请求与默认作用域**：
  - 客户端**不发送任何身份头**时，`byrag-mcp-http` 会直接接受请求并使用 Compose 默认作用域执行（`BYRAG_MCP_TENANT_ID=tenant`、`BYRAG_MCP_WORKSPACE_ID=workspace`、`BYRAG_MCP_ACTOR_USER_ID` 空），对 `byrag-api` 使用 `BYRAG_MCP_RAG_PROJECTION_KEY`（默认即主投影密钥）、对 `byrag-mem` 使用 `MEMORY_SERVICE_API_KEY`。**无身份头请求在 `byrag-mcp-http` 层没有密码保护**（`HTTP` 默认 `allow_actor_override=false`，但固定默认租户/工作区的记忆和文档仍可被读取）。
  - 因此：**只要配置了默认作用域（默认配置即是），就必须保持 `BIND_ADDR=127.0.0.1`**，只允许本机回环访问。切勿在配置了 `BYRAG_MCP_RAG_PROJECTION_KEY` 的情况下把 `BIND_ADDR` 改为 `0.0.0.0` 暴露到局域网或公网；远程调用请走自己的反向代理/网关做 TLS 与鉴权，并要求调用方携带 `X-Byrag-Tenant-Key` + `X-Tenant-Id` 或 `Authorization: Bearer`。

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `docker compose config` 报 `Set REDIS_PASSWORD` / `AUTH_SECRET_KEY` 缺失 | 没运行 `./scripts/init-full-stack-env.sh` 生成随机密钥，或 `--env-file` 指错了文件。 |
| `byrag-mem` 写入返回 403 | `BYRAG_MEMORY_ALLOWED_TENANTS` 默认是 `*`（全部允许）；如果你改成了逗号分隔白名单，确保请求里的 `tenant_id` 在白名单内。 |
| `byrag-mem` 向量未开启（只用 FTS） | `QDRANT_URL` 和 `EMBEDDING_BASE_URL` 必须同时非空才会启用向量召回；检查 `.env.full-stack` 是否填了 embedding 地址。 |
| 跨机 AMF 能启动但读写记忆超时 | 检查机器 A 的 `BIND_ADDR` / 防火墙是否放行了 `8010`（`byrag-mem`）和 `6379`（Redis，供蒸馏入队）给机器 B。 |
