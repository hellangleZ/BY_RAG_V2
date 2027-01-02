# BY_RAG_V2

[English](README.md) | **简体中文**

**BY_RAG 让企业 Agent 找到适用的规则，并把结论追溯到原文。核心能力是 Ontology、Q2Q 和 Decision 路由加速。**

问“OrcaPay 周五能上线吗？”手册可能只写了“EastCluster 周五冻结发布”。直接搜产品名很容易错过这条规定。

| 核心能力 | 对业务的价值 |
|---|---|
| **Ontology 本体约束** | 企业定义服务、集群和部署关系。Agent 沿着 OrcaPay 的部署关系找到 EastCluster，再引用集群手册中的冻结条款。 |
| **Q2Q 问题匹配** | 把员工口中的“能上线吗”和制度隐含的“哪些时段禁止发布”匹配起来，答案仍有原文可查。 |
| **Decision 路由加速** | 在分析问题的同时计算查询向量，按需选择关键词、图谱和重排，减少简单问题的等待。 |

## 一个问题，如何找到没有提到产品名的原文？

```mermaid
flowchart TD
    Q["OrcaPay 周五能上线吗？"] --> D["Decision 选择检索通道"]
    Q --> V["并行计算问题向量"]
    D --> S["检索当前租户的共享资料"]
    V --> S
    S --> A["Ontology 本体与图谱<br/>OrcaPay 部署在 EastCluster"]
    S --> B["Q2Q 问题匹配<br/>什么时候冻结发布？"]
    S --> C["正文向量与 BM25<br/>周五发布窗口"]
    A --> R["融合段落排名 · 按需重排"]
    B --> R
    C --> R
    R --> P["运维手册第 4 节 · EastCluster 周五冻结发布"]
    classDef focus fill:#dcfce7,stroke:#15803d,color:#14532d
    class P focus
```

**相比只按正文向量找相似段落，多了什么？** 上图以共享库为例。问题里缺少集群名，图谱补出部署关系。用户说“上线”，手册写“冻结发布”，Q2Q 用两种问法找到同一段。简单问题可以跳过额外通道。最终引用来自手册，业务系统仍需核对是否有例外审批。

## 开发者如何接入自己的应用？

```mermaid
flowchart TD
    A["全库共享的手册"] --> B["索引原文与问题<br/>按需构建关系图谱"]
    C["受限文件"] --> D["提交候选并同步读权<br/>按范围和时间发布"]
    B --> E["BY_RAG · 为调用者检索可读依据"]
    D --> E
    E --> F["POST /api/retrieve<br/>返回段落给自有模型"]
    E --> G["POST /api/query<br/>生成带引用的回答"]
    E --> H["MCP 工具<br/>接入现有 Agent"]
```

**按产品需要选择输出。** 自研应用从 `source_documents` 展示原文，聊天界面可使用 `/api/query/stream` 流式回答，已有 Agent 可以通过 MCP 调用。受控文档只在授权集合内检索，不进入共享图谱或公共问题建议。

[产品原理与控制台实操](docs/PRODUCT_GUIDE.zh-CN.md) · [企业导入、版本与权限](docs/ENTERPRISE_INGESTION.zh-CN.md) · [本体与事实契约](docs/FACT_SCHEMA.zh-CN.md) · [Agent-MemoryForge](https://github.com/hellangleZ/Agent-MemoryForge)

BY_RAG 可独立提供文档检索与问答。需要跨会话保留决定与偏好时接入 AMF。Agent 应分别展示“团队计划周五上线”和“手册要求冻结”，拿到例外审批再行动。

## 谁能查到哪一版制度？

**巴黎团队问“周五可以上线吗？”** 总部制度 v2 要求周五冻结。法国分支已批准 v3，允许完成审批的项目在周五上线，3 月 1 日起生效。2 月底查询仍需遵守冻结要求。3 月起，选择法国业务范围的员工能看到当地例外条款，其他地区继续执行总部制度。两次查询都要先有阅读权限。

[![全球和法国发布制度的生效时间线，以及撤权后的查询结果](docs/assets/policy-timeline-zh.png)](docs/assets/policy-timeline-zh.png)

### 让企业的阅读权限跟着资料走

企业可以沿用已有身份系统，把员工映射到对应租户和知识库。**租户决定可进入的知识库，文档权限决定能读的内容，业务范围决定适用的版本。** 员工选择法国范围也无法获得额外阅读权限。

| 资料来源 | 如何确定读者 | 适合的业务场景 |
|---|---|---|
| 直接上传 | 初始仅创建者可读，所有者可指定同库读者 | 法务先审阅合同，再向项目成员开放 |
| Microsoft 365 | Microsoft Graph 以员工委托身份读取 SharePoint 或 OneDrive 文件，只为实际能下载该文件的绑定员工同步读权 | 给员工的助手接入本人可读的团队资料 |
| 文件服务器 | 通过员工的 SMB 挂载会话打开文件，为绑定员工同步读权 | 保留部门共享盘和现有文件访问控制 |
| 自有业务系统 | 通过开放 SDK 同步用户、组、拒绝规则、继承来源和授权有效期。连接器负责计算父目录或业务角色带来的有效权限 | 财务文件夹授权给整个财务组，单份文件仍可排除特定成员 |

例如，Alice 通过财务组继承了文件夹的阅读权，Bob 被该文件单独拒绝。通过 SDK 同步这些规则后，拒绝优先，Bob 查不到正文。Alice 调岗后，只需同步组成员变更，无需重新索引文档。**撤权同步后，旧引用和历史查询也无法再取回正文。** 已经下载的副本仍由企业管理。

Graph 和 SMB 内置连接器按单个员工的实际访问权定期同步，默认授权有效期为 5 分钟。源端变更到同步完成之间有时间差。权限快照缺失、过期或标记为不完整时，系统停止返回该来源文件。需要全员权限表、嵌套组或目录继承时，通过 SDK 对接企业授权系统。

> **导入前先选择共享范围。** 受限资料请使用受控文档。兼容共享库的批量构建和 URL 导入面向全库读者，不继承文件权限。迁移时需一并处理共享库里的旧副本。

### 从草稿、发布到回滚

1. **同名文件独立管理。** 两个部门各上传一份 `policy.txt`，各自保留文档 ID、读者和历史。从已有文档选择“提交修订”，即使文件改名，也能沿用原文档 ID。
2. **把审核与生效分开。** 索引完成后得到候选版本。负责人核对正文、提交人、变更说明和内容指纹，选择适用范围与起止时间，再明确发布。回滚会新增一条发布记录，保留原记录和原因。
3. **给出可追溯的答案。** 默认查询当前生效的全球版。指定地区时，该地区的有效版优先，否则沿用有效的全球版。历史查询沿用今天的权限。引用可追溯到文档、修订、发布记录和原文段落。
4. **冲突交给有权决定的人。** 两人同时基于旧版本发布时，系统拒绝过期提交。同一文档同一范围出现冲突时停止选版。两份独立制度都命中且互相矛盾时，业务负责人应核对两处原文和例外审批，不能靠上传时间裁决。

**控制台中的版本历史** · 前两行的文档 ID 相同，展示改名后的生效版和可回滚的旧版。第三行虽然同名，却有独立的发布历史。点击图片查看原图。

[![控制台展示生效版、历史版、独立同名文件和回滚操作](docs/assets/revision-history.png)](docs/assets/revision-history.png)

[发布与回滚操作手册](docs/DOCUMENT_VERSIONS.md) · [连接器和开放 SDK](connectors/python/README.md) · [企业身份与租户接入](docs/ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md) · [控制台图解](docs/PRODUCT_GUIDE.zh-CN.md)

## 企业扩容与运维分工

入库积压时可以增加 Redis 任务消费者，处理相互独立的任务。在线检索可并行运行选路和问题向量化，批量入库可分别调节问题生成与向量请求的并发。

| 责任方 | 职责 |
|---|---|
| BY_RAG 应用层 | 请求并发、队列消费、模型接口调用、租户隔离和业务写入一致性 |
| 企业平台或托管服务商 | 数据库、Redis、Qdrant、Neo4j 的集群部署、复制、选主、故障转移、备份恢复与容量规划 |

企业提供兼容的服务地址、凭据和网络策略。部署前需核对客户端支持的协议与故障切换方式。随附 Compose 使用单实例依赖。语料库 SQLite 与发布记录由所属实例管理。同一分区应保留单一写入者。多机扩展可按租户分区并固定路由，不能通过共享 SQLite 目录获得多主写入能力。

## 核心亮点

- **纯 Rust 生产级实现**：`byrag-rag-server`（Axum HTTP API + Web 控制台）、`byrag-worker`（Redis 队列分布式 Worker）、`byrag-mem`（Agent 记忆服务）、`byrag-mcp`（14 个工具的 MCP 适配器）。全量测试 1,250+ 项全部通过，`clippy -D warnings` 零警告。
- **用不用我们的 LLM 都可以，三种清晰的接入模式**：
  1. **客户自带 LLM（最常见）** → 调 `POST /api/retrieve` 拿到混合检索证据、Q2Q 相关问题与图谱上下文。该接口不生成答案。设置 `auto_route: false` 可关闭 Decision 路由。
  2. **用我们内置的 LLM 直接拿答案** → 调 `POST /api/query`（JSON）或 `POST /api/query/stream`（SSE 流式），返回引用证据、路由决策元信息、分阶段耗时（`timings_ms`）和逐条忠实度核验 `groundedness`；支持用 `reasoning_effort` 控制思考模型的思考长度。
  3. **Agent 长期记忆** → 部署 `byrag-mem`（`/v1/memory/*`）或通过 MCP `memory_*` 工具接入。**记忆路径绝不调用 LLM 或 Decision**。
- **60fps Canvas 图谱画布 + 可审核、可撤销的实体去重**：
  - 高性能 Canvas 2D 画布（`static/graph_canvas.js`）：力导向网状布局、Top-N 筛选、缩放/平移、点击展开邻居、高亮邻居、边标签开关。
  - Ontology 预设（`general`、`enterprise`、`literature`、`legal_finance`）+ 自定义 Schema + LLM 建议 + 合规审计。
  - **可逆去重**：假别名/噪声词过滤，`preview`（预览）→ `apply`（勾选部分提案执行）与 `undo`（快照回滚撤销）——绝不静默合并误删数据。
- **专为思考模型优化的速度与超时设计**：
  - `reasoning_effort`（`minimal` / `low` / `medium` / `high`）控制思考模型的思考链长度，避免“内心独白上万 token、一个问题干等 30 秒”，将常规问答控制在约 1 秒；**非思考模型（如 `gpt-4o`）完全不受影响**。
  - 默认 `LLM_TIMEOUT` 为 **1200s（20 分钟）**，兼容复杂推理与多工具调度；网络与检索超时按跨机部署放宽 3 倍。
  - 可配置上游 Embedding 并发闸门（`EMBEDDING_MAX_WORKERS`，默认 **4**）与跨请求查询合并（批量 coalescing）。
- **多租户隔离与安全默认**：JWT + bcrypt 认证（支持 OAuth2 表单与 JSON 登录），按 `tenant_id` 隔离 Qdrant / Neo4j / SQLite，防 SSRF 的 URL 抓取，`extra="forbid"` 严格校验（携带 `vectorizer_params` 直接 **422**，杜绝密钥外泄），按租户限流，错误信息脱敏（不泄露上游 host 或密钥）。

---

## 快速启动

### 方式一：一键全栈部署（BY_RAG + Agent-MemoryForge，Docker 推荐）

将 **BY_RAG（API + worker + `byrag-mem`）+ AMF（网关 + 蒸馏 worker）+ Redis + Qdrant + Neo4j** 用一套 Compose 拉起，**所有密码自动生成**，客户只需填模型地址和 Key。

**第 1 步 —— 将两个仓库克隆到同一父目录**（需安装 Docker 24+ 与 Docker Compose v2）：

```bash
git clone https://github.com/hellangleZ/BY_RAG_V2.git
git clone https://github.com/hellangleZ/Agent-MemoryForge.git
cd BY_RAG_V2
```

**第 2 步 —— 生成配置文件并只填写模型参数**：

```bash
./scripts/init-full-stack-env.sh
# 打开生成的 .env.full-stack（权限 600），所有密码已自动随机填好。
# 只需设置：LLM_BASE_URL / LLM_API_KEY / LLM_MODEL，
# EMBEDDING_BASE_URL / EMBEDDING_API_KEY / EMBEDDING_MODEL，
# （可选：RERANK_*、DECISION_API_URL / DECISION_API_KEY、LLM_REASONING_EFFORT）。
```

**第 3 步 —— 一键启动并自动跑冒烟测试**：

```bash
./scripts/deploy-full-stack.sh up
```

- **Web 控制台**：`http://localhost:8000`（可用 `BYRAG_API_HOST_PORT` 修改宿主机端口）
- **AMF 网关**：`http://localhost:8080` · **`byrag-mem`**：`http://localhost:8010`
- **离线接口文档**：`http://localhost:8000/docs`（机器可读规范见 `/openapi.json`）

**拆分到两台机器（AMF 与 BY_RAG 分开部署）**：

```bash
# 机器 A（基础设施 + BY_RAG）：
./scripts/deploy-full-stack.sh up --roles infra,byrag
# 机器 B（只跑 AMF）：将 .env.full-stack 中 BYRAG_MEM_URL 和 REDIS_HOST 改为机器 A 内网 IP，然后：
./scripts/deploy-full-stack.sh up --roles amf
```

完整文档：[中文全栈部署指南](docs/FULL_STACK_DEPLOYMENT.md)（另见[企业租户投影与 `context_pack` MCP](docs/FULL_STACK_DEPLOYMENT.md#企业租户投影与-context_pack-mcp)） · [Full-Stack Deployment Guide (English)](docs/FULL_STACK_DEPLOYMENT.en.md)

---

### 方式二：单独部署 BY_RAG（Docker 或 Cargo）

Docker：

```bash
cp .env.example .env
# 至少填写 AUTH_SECRET_KEY、QDRANT_API_KEY 以及 LLM / EMBEDDING 端点与密钥。
docker compose -f docker-compose.rust.yml up -d --build
```

Cargo 原生构建运行：

```bash
cargo build --release -p byrag-rag --bins
export AUTH_SECRET_KEY="<32字节以上随机密钥>"
export LLM_PROVIDER=openai_responses LLM_BASE_URL=https://your-llm/v1 LLM_API_KEY=... LLM_MODEL=...
export EMBEDDING_BASE_URL=https://your-embedding/v1 EMBEDDING_API_KEY=... EMBEDDING_MODEL=...
export QDRANT_URL=http://localhost:6333 QDRANT_API_KEY=...
./rust/target/release/byrag-rag-server
```

---

## API 使用说明（如何选择正确的接口）

先获取 JWT Token：

```bash
curl -X POST http://localhost:8000/api/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"alice","password":"Passw0rd!2027"}'

TOKEN=$(curl -s -X POST http://localhost:8000/api/auth/token \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'username=alice&password=Passw0rd!2027' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
```

### 模式 A：你自己有 LLM —— 用 `/api/retrieve`（只取证据）

```bash
curl -X POST http://localhost:8000/api/retrieve \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"RadixAttention 如何复用 KV 缓存？","top_k":5,"use_bm25":true,"use_graph":true}'
```

返回 `source_documents`、`related_questions`、`graph_context`、`graph_enhanced` 与 `routing_decision`。此接口跳过答案生成。设置 `auto_route: false` 可关闭 Decision 自动选路。

### 模式 B：用我们的 LLM 直接出答案 —— `/api/query` 或 `/api/query/stream`

```bash
# 非流式，指定思考强度：
curl -X POST http://localhost:8000/api/query \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{
        "question": "对比 SGLang 与 DeepSeek 的 KV Cache 优化",
        "auto_route": true,
        "top_k": 5,
        "reasoning_effort": "low"
      }'

# 流式 SSE（事件顺序：meta → delta → verifying → done）：
curl -N -X POST http://localhost:8000/api/query/stream \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"SGLang 是什么？","use_bm25":true,"reasoning_effort":"minimal"}'
```

- **`reasoning_effort`**（可选）：取值 `minimal` | `low` | `medium` | `high`（传 `off` 可关闭思考）。生效优先级：请求显式 `reasoning_effort` > 环境变量 `LLM_REASONING_EFFORT` > 思考模型默认档位（手动档 `minimal`、自动路由档 `low`，仅对 Muse/Glimmer 思考模型生效）。非思考模型默认不带 `reasoning` 字段。
- **请求安全边界**：任何未知字段以及 `vectorizer_params` 都会被直接 **422 拒绝**（`extra="forbid"`）——Embedding 地址和密钥**永远只由服务端环境变量决定**，客户端无法指定，彻底杜绝 SSRF 和密钥外泄。

### 文档入库（支持异步实时进度或同步）

```bash
# 异步提交构建任务（HTTP 202），可同时抽取知识图谱：
curl -X POST http://localhost:8000/api/jobs/build \
  -H "Authorization: Bearer $TOKEN" \
  -F "files=@notes.pdf" -F "chunk_sizes=500" -F "use_bm25=true" -F "also_build_graph=true"

# 查询任务实时进度：
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/api/jobs/<job_id>
```

任务 `progress` 与 `message` 会在 Q2Q 生成和图谱抽取过程中**按完成的块数实时更新**（`0% → 35% … 65% → 70%–99% → 100%`），不会假死在某个百分比不动。

---

## 主要 API 端点一览

| 分组 | 端点 | 说明 |
|---|---|---|
| 认证与租户 | `POST /api/auth/register`, `POST /api/auth/token`, `GET /api/me`, `GET`/`POST /api/tenant/users` | OAuth2 表单 & JSON 登录、JWT、bcrypt |
| 检索与问答 | `POST /api/retrieve`, `POST /api/query`, `POST /api/query/stream` | `/api/retrieve` 跳过答案生成，可启用 Decision 自动选路。问答支持 `reasoning_effort`、`groundedness`、SSE 流式 |
| 文档入库 | `POST /api/build`, `POST /api/build/upload`, `POST /api/build-url` | `.txt` `.md` `.pdf` `.docx` `.csv`（UTF-8/BOM/GBK/GB18030 回退）、URL 防 SSRF、上下文分块、Q2Q |
| 任务与集群 | `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/cluster/status` | 本地 + Redis 队列、崩溃恢复、Worker 心跳、死任务回收重投 |
| 语料治理 | `GET /api/corpus/stats`, `GET /api/questions`, `GET /api/consistency`, `DELETE /api/corpus` | 清空语料保留本体 `ontology.json` 与任务暂存目录 |
| 图谱与本体 | 20+ 个 `/graph/*` 接口：`build`, `build-file`, `data`, `search`, `path`, `neighbors`, `relations`, `stats`, `documents`, `ontology` CRUD/presets/suggest/audit, `health` | Neo4j HTTP Transaction API，按 `tenant_id` 隔离 |
| 实体去重 | `/graph/dedup/candidates`, `confirm`, `merge`（`preview`、`undo_id`）、`preview`, `apply`, `undo`, `dismiss` | 基于快照、可撤销的可审核合并 |
| 记忆服务（独立） | `byrag-mem` 的 `/v1/memory/*`（`write`、`search`、`read`、`retrieve`、`status`、`stats`） | 独立服务密钥 `x-agent-memory-service-key`，**绝不调 LLM/Decision** |
| 运维与文档 | `/`, `/static/*`, `/health`, `/api/health`, `/metrics`, `/api/metrics`, `/docs`, `/openapi.json` | 60fps Portal、离线文档、Prometheus 指标 |

完整逐条映射与环境变量参考见 [`docs/RUST_PARITY.md`](docs/RUST_PARITY.md) 及运行实例上的 `/openapi.json`。

---

## 架构与存储说明

- **Rust 存储选型**：
  - **Qdrant**（`byrag_documents`、`byrag_questions`）：向量与 Q2Q 问题索引（upsert 使用 `PUT /collections/<name>/points`，代理 `/qdrant` 路径自动使用 Bearer 认证）。
  - **每租户 SQLite + FTS5**（`<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`）：BM25 词法检索与元数据。
  - **Neo4j**：文档知识图谱（`(:Entity)` / `[:RELATES]`，按租户隔离，通过 Neo4j HTTP Transaction API 访问）。
  - **SQLite `auth.db` + bcrypt + HS256 JWT**：用户账号；每个租户独立的 `ontology.json` 本体文件。
- **多租户隔离**：所有 Qdrant 查询/删除和 Cypher 语句都强制按 JWT 中的 `tenant_id` 过滤，绝不信任请求体中的 `tenant_id`。
- **跨机 / 集群部署注意事项**：
  - `auth.db` 与 `corpus.sqlite`（SQLite WAL）**必须放在本机磁盘**，不要跨机挂 NFS/EFS。
  - 多副本部署**必须**显式设置一致的 `AUTH_SECRET_KEY`、`REDIS_PASSWORD`、`NEO4J_PASSWORD`、`QDRANT_API_KEY`（Compose 已通过 `${VAR:?}` 强制校验，缺失拒绝启动）。

---

## MCP 接入

`byrag-mcp` 提供 14 个 MCP 工具：
- **记忆工具**（`memory_write`、`memory_search`、`memory_read`、`memory_get`、`memory_delete`、`memory_stats`、`memory_status`、`memory_context`）：只访问 `/v1/memory/*` 记忆后端（BY_RAG `byrag-mem` 或 AMF 网关），**绝不调用文档问答或 LLM**。
- **融合上下文工具**（`context_pack`）：**并发**检索记忆（`byrag-mem` `POST /v1/memory/retrieve`）与文档证据（`POST /api/retrieve`），共享同一个有上限的时间预算。**纯检索 —— 绝不调用 `/api/query`、`/api/query/stream`、Decision 忠实度核验或任何 LLM 生成**（可能调用 Embedding / Reranker HTTP 服务；`auto_route` 默认为 `false`，显式设为 `true` 时才会走 Decision 通道路由）。
- **文档 / 图谱工具**（`rag_build`、`rag_query`、`graph_search`、`graph_neighbors`、`graph_path`）：访问 `byrag-rag-server`。其中只有 `rag_query` 会调用 LLM 生成答案。

### `context_pack` —— 一次调用同时获取记忆与文档上下文

三场景 A/B/C 实验表明：AMF 本地 FTS 得分 5.3/10 → AMF `byrag` profile 7.3/10 → **记忆 + BY_RAG 文档双路融合 9.7/10**（记忆提供用户偏好、语义事实及其可选实体关系与 STM 滚动摘要，文档 `/api/retrieve` 提供记忆里不存在的精确参数如 `gRPC timeout = 120ms`）。`context_pack` 将两路检索合并为一个非 LLM 工具调用。

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---|---|
| `query`（必填） | string | — | 非空查询（1–4000 字符），同时用于两路检索 |
| `top_k` | integer | `8` | 每路记忆命中数 / 偏好上限，自动夹在 `1..=50` |
| `doc_top_k` | integer | `5` | 文档分片数（接受 `1..=50`），发给 `/api/retrieve` 时自动夹在 `1..=20` |
| `tiers` | string[] | 全部 tier | `preferences`、`semantic`、`stm` 的子集（`wm`/`graph` 记忆层级已移除，传入报错） |
| `include_memory` | boolean | `true` | 是否查询 `byrag-mem` `/v1/memory/retrieve` |
| `include_documents` | boolean | `true` | 是否查询 `byrag-rag` `/api/retrieve` |
| `timeout_ms` | integer | `2000` | 每个后端各自的超时预算（ms），夹在 `50..=10000`（绝不无限等待） |
| `workspace_id` | string | `BYRAG_MCP_WORKSPACE_ID` | 传给记忆（以及租户投影文档）的 workspace；**不能**修改 `tenant_id` |
| `conversation_id` | string | 未设置 | 指定时 `stm` 走 `read`；不指定时 `stm` 走 `search` |
| `exclude_recent_turns` | integer | 未设置 | 排除覆盖最近 N 轮对话的 STM 摘要（与最近原文窗口零重叠） |
| `as_of` | string（ISO 8601） | 未设置 | 记录时间点过滤（`recorded_at <= as_of`），放在每个 retrieve query 内部转发 |
| `entity` / `relation` | string | 未设置 | 按实体关系（`subject` 或 `object`）与规范化关系谓词过滤记忆搜索 lane |
| `max_chars` | integer | `12000` | 文本块最大字符数（最小 `200`） |
| `use_bm25` / `use_graph` / `use_rerank` | boolean | 未设置 | 可选透传给 `/api/retrieve` 的布尔开关 |
| `auto_route` | boolean | `false` | `/api/retrieve` 的 Decision 通道路由（默认关闭以降低延迟、避免外部 Decision 调用） |

`context_pack` **不接受**工具参数 `tenant_id`、`actor_user_id`、`actor_role`（`additionalProperties: false`）。

**输出**
- 文本块包含清晰标签段落：
  ```text
  <memory_context>
  [tier: preferences]
  - [M1] (score=n/a) style: 简洁要点 — preferences/alice.md
  </memory_context>

  <document_context>
  - [D1] (source=networking.md, id=networking_size_500_chunk_0, score=0.9812) The gRPC client timeout is fixed at 120ms.
  </document_context>
  ```
- MCP `structuredContent`：
  - `memories`：`{lane, tier, score?, text, source?, entry_id?, summary?, relationship?, occurred_at?, recorded_at?}` 数组
  - `documents`：`{id?, source, text, score?}` 数组
  - `timings_ms`：`{memory_ms, documents_ms, total_ms}`
  - `degraded`：`boolean`
  - `warnings`：`string[]`

**优雅降级与鉴权失败关闭（Fail-Closed）语义**
- **401/403 一律失败关闭（fail-closed）**：只要任一后端（`byrag-mem` `/v1/memory/retrieve` 或 `byrag-rag` `/api/retrieve`）返回 HTTP `401` 或 `403`，`context_pack` 立即返回 `isError: true`，且文本与 `structuredContent` 中**均不包含任何 `memories` 或 `documents`**（`degraded: false`）。`401`/`403` 代表调用方身份或授权被拒绝（如用户/租户已被停用、密钥无效），而非瞬时故障 —— 绝不会在一侧拒绝授权时泄露另一侧的私有记忆或文档。
- **投影模式下的纯记忆读取（`include_documents: false`）**：当 `include_documents=false` 且使用租户投影鉴权（`RagAuth::Projection`）时，`context_pack` 会并发携带同一组投影请求头（`X-Byrag-Tenant-Key`、`X-Tenant-Id`、`X-Workspace-Id` 及已设置的 `X-Actor-User-Id`）轻量探测 `GET {BYRAG_MCP_RAG_URL}/api/me`，确认租户/用户在 `byrag-rag` 中仍处于激活状态：返回 `401`/`403` 则失败关闭（零记忆泄露）；返回 `200` 则正常返回记忆且不调用 `/api/retrieve`（非 401/403 的探测异常按优雅降级处理并写入 `warnings`）。Bearer JWT 调用方在 MCP HTTP 入口已完成 `/api/me` 验证；`include_documents=true` 时 `/api/retrieve` 本身即执行激活校验，无需额外探测。
- **非鉴权类的局部故障优雅降级**：仅一个后端出现非鉴权失败或超时（连接错误、HTTP `5xx`、未建库 HTTP `400` `"Missing required files: corpus metadata"`、其他非 401/403 `4xx`，或 `/api/retrieve` HTTP `200` 但 `channel_errors` 非空）：正常返回成功结果（`isError: false`），包含成功一侧的上下文，并带 `degraded: true`、`warnings` 数组以及文本中的 `DEGRADED` 提示。
- 两个请求的后端均因非鉴权错误失败：返回明确的工具错误（`isError: true`），绝不返回伪装成功的空上下文。

**配置与环境变量**

| 变量 | 默认值 | 含义 |
|---|---|---|
| `BYRAG_MCP_MEMORY_URL` | `http://127.0.0.1:8080` | `byrag-mem` 基础 URL |
| `BYRAG_MCP_MEMORY_KEY` | 未设置 | 发送给 `byrag-mem` 的 `x-agent-memory-service-key` |
| `BYRAG_MCP_RAG_URL` | `http://127.0.0.1:8000` | `byrag-rag-server` 基础 URL |
| `BYRAG_MCP_RAG_JWT` | 未设置 | `byrag-rag` 的静态 Bearer JWT（调用方未提供按请求身份时使用） |
| `BYRAG_MCP_RAG_PROJECTION_KEY` | 未设置 | `byrag-rag` 的租户投影密钥（`X-Byrag-Tenant-Key`）。配置后（在调用方使用默认作用域时），`context_pack` 用 `X-Byrag-Tenant-Key`、`X-Tenant-Id`、`X-Workspace-Id`（以及已知的 `X-Actor-User-Id`）调用 `byrag-rag`，替代 `BYRAG_MCP_RAG_JWT`，保证记忆与文档使用完全相同的 `tenant_id`/`workspace_id` |
| `BYRAG_MCP_TENANT_SERVICE_KEYS` | 未设置 | JSON 映射 `{"tenant-a": "<key-a>"}`（或 `tenant-a=key-a,...`），将外部 `tenant_id` 绑定到其专属 MCP HTTP 密钥 |
| `BYRAG_MCP_TENANT_ID` / `BYRAG_MCP_WORKSPACE_ID` | `tenant` / `workspace` | 默认作用域 |
| `BYRAG_MCP_ACTOR_USER_ID` / `BYRAG_MCP_ACTOR_ROLE` | 未设置 / `user` | 默认记忆 actor 与角色（工具参数**永远不能**覆盖 `actor_role`） |
| `BYRAG_MCP_ALLOW_ACTOR_OVERRIDE` | stdio `true`，HTTP `false` | 未鉴权/环境默认调用方能否通过工具参数覆盖 `memory_*` 的 `tenant_id`/`workspace_id`/`actor_user_id`。已鉴权的 HTTP 调用方**始终**被绑定在其已验证租户上，不受此开关影响 |
| `BYRAG_MCP_MEMORY_TIMEOUT_MS` | `45000` | 非 `context_pack` 记忆调用的默认超时（`context_pack` 使用自身的 `timeout_ms`） |
| `BYRAG_MCP_RAG_TIMEOUT_MS` | `1200000` | RAG/图谱调用默认超时（`context_pack` 会将 `/api/retrieve` 限制在 `timeout_ms` 内） |

**MCP HTTP 传输（`POST /mcp`）的按请求多租户鉴权**

单个 `byrag-mcp-http` 实例可安全服务多个租户：
1. **`X-Byrag-Tenant-Key` + `X-Tenant-Id`**（可选 `X-Workspace-Id`、`X-Actor-User-Id`）：
   - 使用常量时间比较校验：必须与 `BYRAG_MCP_TENANT_SERVICE_KEYS` 中该 `tenant_id` 绑定的 key 一致，或与主密钥 `BYRAG_MCP_RAG_PROJECTION_KEY` 一致。缺失/未知 key 返回 **HTTP 401**；拿租户 B 的 key 访问 `X-Tenant-Id: tenant-a` 返回 **HTTP 403** —— **在任何工具或上游调用执行之前**直接拒绝。
   - 所有 `context_pack` 与 `memory_*` 调用都强制使用**已验证的** `X-Tenant-Id`（忽略工具参数里的 `tenant_id`）以及 `actor_role: "user"`。
   - 发往 `byrag-rag` 的请求携带 `X-Byrag-Tenant-Key`（未配置主密钥时透传调用方 key，否则使用 `BYRAG_MCP_RAG_PROJECTION_KEY`）、`X-Tenant-Id`、`X-Workspace-Id`、`X-Actor-User-Id`，**不再发送** `BYRAG_MCP_RAG_JWT`。
2. **`Authorization: Bearer <byrag-rag JWT>`**：
   - 通过 `byrag-rag` `GET /api/me` 校验（按 token 的 SHA-256 缓存 20 秒）；`/api/me` 返回 `401` 时 MCP HTTP 直接返回 `401`，不调用 `byrag-mem`。
   - 记忆调用使用 `/api/me` 返回的 `tenant_id` 与 `username`（`actor_user_id = username`、`actor_role = "user"`）；`/api/retrieve` 使用**调用方自己的** `Authorization: Bearer` token（不混入投影头），因此两边严格落在同一个数据库解析出的租户上。
3. 不携带任何身份头的请求使用 `Config` 默认作用域（HTTP 默认 `allow_actor_override=false`，本地 stdio 默认 `true`）。非 loopback 绑定请务必置于你自己的网关之后。

完整说明见 [`rust/byrag-mcp/README.md`](rust/byrag-mcp/README.md)。

### 全栈 Compose：企业租户投影、AMF 文档扇出与 `context_pack` MCP

> **从 PR #14（PR #16 之前）升级现有部署请注意**：请务必使用包含本热修复代码重新构建/拉取的 `byrag-api` 与 `byrag-worker` 镜像。PR #16 存在启动迁移缺陷（在 `ALTER TABLE` 添加 `binding_kind` 列之前就执行 `CREATE INDEX`），会导致旧版 `auth.db` 启动时报 `no such column: binding_kind` 而崩溃重启。本修复在原库上原地完成迁移，完整保留已有数据与映射记录。

`Dockerfile.rust` 现已在 `byrag-rag-server`、`byrag-worker`、`byrag-mem` 之外同时打包 `byrag-mcp` 和 `byrag-mcp-http`。在 `docker-compose.full-stack.yml` 中，所有投影/扇出变量默认关闭或不改变现有行为，且 `byrag-mcp` 归属于**独立的 `mcp` profile（仅此一个 profile）**——默认的 `infra`/`byrag`/`amf` 启动绝不会拉起它。

1. **租户投影密钥（`BYRAG_TENANT_PROJECTION_KEY`）**
   - 全新部署：运行 `./scripts/init-full-stack-env.sh` 会在 `.env.full-stack` 中自动生成随机 `BYRAG_TENANT_PROJECTION_KEY`。它会同时传给 `byrag-api`、被 `byrag-mcp` 复用（`BYRAG_MCP_RAG_PROJECTION_KEY` 默认继承它）、被 `amf-gateway` 文档扇出复用（`AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` 默认继承它）。
   - **已有 `.env.full-stack` 不会被覆盖**：老部署请在 `.env.full-stack` 手动添加 `BYRAG_TENANT_PROJECTION_KEY=<openssl rand -hex 32 生成的值>`（跨机部署时各台机器必须填**同一个值**）。可选按租户密钥：`BYRAG_TENANT_SERVICE_KEYS='{"acme-corp":"key-acme"}'`。外部 OIDC 透传变量（`BYRAG_OIDC_PROVIDERS`、`BYRAG_OIDC_ISSUER`、`BYRAG_OIDC_AUDIENCE`、`BYRAG_OIDC_JWKS_URL`、`BYRAG_OIDC_TENANT_CLAIM`）也已接入（留空即禁用；`BYRAG_OIDC_TENANT_CLAIM` 留空时服务端默认使用 `tenant_id`）。

2. **`BYRAG_TENANT_WORKSPACE_ISOLATION`：`separate`（默认）与 `shared` 的区别**
   - **`separate`**（服务端与 Compose 默认值一致，透传 `${BYRAG_TENANT_WORKSPACE_ISOLATION:-separate}`）：每个 `(X-Tenant-Id, X-Workspace-Id)` 组合映射到独立的 `internal_tenant_id` 文档语料与图谱，不同 workspace 之间文档互相隔离、互不可见。
   - **`shared`**：`X-Tenant-Id` 直接映射到该租户的文档语料，**不受 workspace 影响**（`tenant_projections` 中 `external_workspace_id = ''`，该外部租户下所有 workspace 共享同一语料）。干净的 `X-Tenant-Id`（`1..=40` 位 `[A-Za-z0-9_-]`，且非保留字 `anonymous`）会 **1:1 原样映射**为 `internal_tenant_id = X-Tenant-Id`（见 `derive_internal_tenant_id`）。因此，当企业的 AMF `tenant_id` 等于一个仅由 `[A-Za-z0-9_-]` 组成的干净 BY_RAG 租户 ID（UUID 形式，不含点号/冒号，且未作为独立的非投影原生账号注册——见下方防碰撞保护）时，候选 `internal_tenant_id` 与该 ID 完全一致，**无需重新入库即可直接读取该 `internal_tenant_id` 下的文档语料**（所有 workspace 共享）。
     - *防碰撞保护（重要细节）*：自动分配逻辑绝不会抢占在 `tenants` 表中**已存在的非投影原生（native）BY_RAG 账号租户 ID** 或已绑定给其他投影的 ID——若该 ID 已被这类原生租户占用，会回退为 `<clean_prefix>_<hash8>`（见 `tenant_projection/store.rs` 的 `internal_id_taken` 与[租户投影指南](docs/TENANT_PROJECTION_AND_SYNC.zh-CN.md) §4.1）。因此，`shared` 模式下：干净的 `tenant_id` 若尚未作为非投影原生租户存在，则严格 `internal_tenant_id = tenant_id`；若 `tenant_id` 含点号等符号或撞上已有原生非投影租户，则会哈希为 `<clean_prefix>_<hash8>`（可通过 `GET /api/tenant/sync/tenants` 查看实际映射的 `internal_tenant_id`）。

3. **开启 AMF 文档扇出（`AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED`）**
   - 默认 `0`（关闭 —— 100% 向后兼容，AMF 只查 `byrag-mem`）。在 `.env.full-stack` 中改为 `AGENT_MEMORY_BYRAG_DOCS_FANOUT_ENABLED=1` 后，AMF 会在处理记忆/上下文请求时额外并发调用 BY_RAG `POST /api/retrieve`（纯检索，绝不调用 `/api/query` 或 LLM），并透传调用方的 `tenant_id` / `workspace_id` / `actor_user_id` 身份头。
   - Compose 默认值开箱即用：`AGENT_MEMORY_BYRAG_DOCS_URL` 默认 `http://byrag-api:8000`（容器内网端口 `8000`），`AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY` 默认回退到 `BYRAG_TENANT_PROJECTION_KEY`（只需在 `.env` 配一个密钥）。另有 `AGENT_MEMORY_BYRAG_DOCS_TIMEOUT_MS`（默认 `2000`）和 `AGENT_MEMORY_BYRAG_DOCS_TOP_K`（默认 `5`）可调。

3b. **AMF → BY_RAG 用户同步桥接（`AGENT_MEMORY_BYRAG_USER_SYNC_ENABLED`）**
   - 默认 `0`（关闭 —— 对旧版 AMF 网关镜像 100% 向后兼容）。在 `.env.full-stack` 中设置 `AGENT_MEMORY_BYRAG_USER_SYNC_ENABLED=1` 可启用 AMF `POST /portal/v1/admin/users/disable` → BY_RAG 用户停用同步，以及 AMF `POST /portal/v1/admin/byrag/sync-users` 批量用户同步。
   - 需要 **包含 AMF PR #8（用户同步桥接）的 AMF 网关镜像**；旧版 AMF 镜像会自动忽略这些变量。Compose 已透传 `AGENT_MEMORY_BYRAG_USER_SYNC_ENABLED`、`AGENT_MEMORY_BYRAG_RAG_URL`（留空/不设置时自动回退到 `AGENT_MEMORY_BYRAG_DOCS_URL`，即 `http://byrag-api:8000`）与 `AGENT_MEMORY_BYRAG_USER_SYNC_TIMEOUT_MS`（默认 `2000`），并复用 `AGENT_MEMORY_BYRAG_TENANT_PROJECTION_KEY`（默认继承 `BYRAG_TENANT_PROJECTION_KEY`）。

4. **以 HTTP 启动 `byrag-mcp` 并调用 `context_pack`（`--profile mcp`）**
   - `byrag-mcp` 容器内监听 `8099`，宿主机发布为 `${BIND_ADDR:-127.0.0.1}:${BYRAG_MCP_HOST_PORT:-18090}`，即 `POST http://127.0.0.1:18090/mcp`（存活检查 `GET /mcp/health`）。`deploy-full-stack.sh` 只管理 `infra,byrag,amf` 三种角色；要额外启用 MCP，请直接用 Compose 指定 profile：
     ```bash
     # 包含默认 infra/byrag/amf 并额外开启 mcp（不需要的 profile 可省略）：
     docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml \
       --profile infra --profile byrag --profile amf --profile mcp up -d --build
     ```
   - 按请求携带租户身份调用 `context_pack`（`X-Byrag-Tenant-Key` 填 `BYRAG_TENANT_PROJECTION_KEY` 或 `BYRAG_MCP_TENANT_SERVICE_KEYS` 中该租户的专属 key，并携带 `X-Tenant-Id`）：
     ```bash
     KEY="$(grep '^BYRAG_TENANT_PROJECTION_KEY=' .env.full-stack | cut -d= -f2-)"
     curl -fsS -X POST http://127.0.0.1:18090/mcp \
       -H 'Content-Type: application/json' \
       -H "X-Byrag-Tenant-Key: ${KEY}" \
       -H 'X-Tenant-Id: acme-corp' \
       -H 'X-Workspace-Id: default' \
       -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"context_pack","arguments":{"query":"gRPC 客户端超时是多少？","top_k":5,"doc_top_k":5,"timeout_ms":2000}}}'
     ```
   - **安全警告 —— 无身份头时的默认作用域**：不携带任何身份头的请求也会被接受，并使用环境变量默认作用域执行（`BYRAG_MCP_TENANT_ID`=`tenant`、`BYRAG_MCP_WORKSPACE_ID`=`workspace`），文档侧使用 `BYRAG_MCP_RAG_PROJECTION_KEY`、记忆侧使用 `BYRAG_MCP_MEMORY_KEY`。`byrag-mcp-http` 对无身份头请求**没有额外的内置鉴权**——配置了默认作用域时务必保持 `BIND_ADDR=127.0.0.1`（仅本机回环），切勿直接暴露到局域网/公网（除非放在你自己的鉴权网关之后）。Compose 绝不会把 MCP 映射到宿主机 `8000` 端口。

---

### 企业账户对接与租户集成

需要把已有的身份体系（AMF、Entra ID、Okta、Keycloak、自研 IAM）接入 BY_RAG，或者把**已有的 BY_RAG 文档语料库**授权给外部企业租户使用？请阅读以下双语指南：

- **[企业账户对接与租户集成指南](docs/ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)**（[English](docs/ENTERPRISE_ACCOUNT_INTEGRATION.md)）—— 架构与身份映射图、三种集成模式对比（原生自建账户、外部租户投影、外部租户绑定已有语料库）、账号开通/停用/恢复 SOP、AMF 文档扇出、`context_pack` 接入、安全最佳实践、完整参数表与排错手册。
- **[企业租户投影、同步与显式语料绑定](docs/TENANT_PROJECTION_AND_SYNC.zh-CN.md)**（[English](docs/TENANT_PROJECTION_AND_SYNC.md)）—— 服务密钥与 OIDC 投影细节，以及**显式语料绑定**：主密钥绑定与解绑（`POST/GET /api/tenant/bindings`、`POST /api/tenant/bindings/unbind`），以及原生一次性邀请码自助绑定（`POST /api/tenant/bindings/invites` → `POST /api/tenant/bindings/redeem`）。自动投影永不抢占原生 `tenants` ID；只有显式主密钥授权或有效邀请码才能把外部租户挂到已有原生语料库，解绑绝不删除任何数据。

---

## 记忆层级、规范 JSON 格式与容错清洗（`byrag-mem`）

`byrag-mem`（`/v1/memory/*`）只保留**三种**记忆层级 —— 旧的 `wm` 和 `graph` 记忆层级已从代码中彻底移除，传入一律返回 **HTTP 422**（`preferences` 与 `stm` 按属主私有，`semantic` 在工作空间内共享）。这与 `byrag-rag` 的 Neo4j 文档知识图谱（`/graph/*`、`graph_search`、`graph_neighbors`、`graph_path`）完全无关，**文档图谱保持不变**。

* **规范 JSON Schema**（`/search` 的 `hits[].data` 三层全带；`stm` 的 `/read` 数组项也正好是这 15 个键；`preferences` 的 `/read` 仍返回 `{key: 原生值}` 字典或单值；`semantic` 请用 `/search`，`/read` 返回 422）：
  - `preferences` `data`（**11 键**）：`{key, value, type, user_id, valid_from, valid_until, recorded_at, created_at, updated_at, expires_at, entry_id}`。`value` 保留原生 JSON 类型（字符串 `"123"` 不会变成数字 `123`）；upsert 保留首次 `created_at`，`recorded_at`/`updated_at` 更新。
  - `semantic` `data`（**15 键**）：`{text, category, tags, importance, source, user_id, occurred_at, valid_from, valid_until, recorded_at, created_at, expires_at, supersedes, relationship, entry_id}`（`user_id` 仅作来源记录，不会把 `semantic` 变成私有）。
  - `stm` `data` / `/read` 项（**15 键**）：`{summary, content, covers_from_turn, covers_to_turn, round_id, conversation_id, key_points, occurred_at, occurred_from, occurred_to, recorded_at, created_at, expires_at, relationship, entry_id}`（`content` 恒等于 `summary`，新老调用方都能读）。
* **双时态字段**（统一输出 UTC `YYYY-MM-DDTHH:MM:SSZ`；输入兼容带时区的 ISO 8601 和 Unix 秒时间戳）：`recorded_at` 是**系统记录时间**，`occurred_at` / `occurred_from` / `occurred_to` 是**事件发生时间**（未知就存 `null`，绝不瞎编），`valid_from` / `valid_until` 是**业务生效窗口**。查询参数 `as_of`（`recorded_at <= as_of`，“当时我们知道什么”）与 `valid_at`（“某事件时刻什么为真”）相互独立，可单独或组合使用。
* **生命周期与新旧冲突**：默认在所有 `/read`、`/search`、`/retrieve` 中过滤已过期 TTL（`ttl_s` 或显式 `expires_at`，显式 `expires_at` 优先）与已被取代（`metadata.superseded_by`）的记录（采用 `min(500, max(limit*5, limit+100))` 超量预取再后过滤，不会少给结果；传 `include_superseded: true` 可查历史）。显式 `supersedes: [entry_id, ...]` 标记旧条目被谁取代，且**禁止跨用户取代他人私有记忆**（直接 403，绝不篡改受害者数据）。`auto_supersede: true` 只对单值关系（`hosted_in`、`deployed_in`、`reports_to`、`belongs_to`）自动取代同主体同关系但客体不同的旧 `semantic`，**绝不**自动取代 `depends_on` 等多值关系。
* **`relationship` 字段（用字段表达关系，不复活 `graph` 记忆层）**：取值为 `null` 或 `{"subject": "...", "relation": "规范谓词", "object": "..."}`（自动归一化如 `"Depends On"` → `"depends_on"`、`"托管于"` → `"hosted_in"`，输入别名 `obj`/`predicate`/`rel` 兼容）。`/search` 与 `/retrieve` 支持 `entity`（匹配 `subject` 或 `object`，大小写不敏感）和 `relation` 过滤。
* **宽容容错清洗（LLM 抽歪了也不会废掉整段记忆）**：`WriteRequest` 支持 `data`（兼容别名 `json`）或旧式 `content` / `metadata.key` / `metadata.value` / `metadata.stm_summary` 输入，统一规整为上述 JSON。非文本字段的格式瑕疵一律就地修复（非法时间戳 → `null`、倒置窗口 → `null`、字符串 `tags` 按逗号/空格切分、`category` 同义词归一未知归 `"fact"`、`importance` 夹在 `0..1`、`relation` 缺失补 `"related_to"`、三元组字符串解析或回退 `null`），并在 `metadata` 标记 `format_repaired: true` 和 `format_notes` —— **绝不因可修复的格式问题返回 422**。**仅以下情况返回 422**：① 已删除的 `wm`/`graph` 层级或 `target`（包括 `tiers` 里显式含 `wm`/`graph`）；② 经过所有兜底后正文仍为空或偏好 `key` 缺失；③ 非法查询过滤参数（如 `as_of`/`valid_at` 时间格式错）。
* **兼容字段与存量数据保护**：`task_id`（和 `target`）仍作为可选字段保留在 `WriteRequest` / `ReadRequest` 上，只为让旧客户端发 `task_id` 不报未知字段错误；`task_id` 只作信息元数据，**绝不**创建 `wm/` 路径或路由到 `wm`。通过 SQL 和 Qdrant 双重 `tier` 白名单过滤与索引重建过滤，旧库里遗留的 `wm`/`graph` 向量与 Markdown 文件在升级后也绝不会被召回。
* **独立格式校验脚本**：`BYRAG_MEM_URL=http://127.0.0.1:8010 MEMORY_SERVICE_API_KEY="$MEMORY_SERVICE_API_KEY" python3 scripts/validate_memory_format.py`（纯 Python 标准库、随机测试租户、`finally` 清理全部写入数据，退出码 0/1）。

完整字段规则、`exclude_recent_turns` 零重叠语义与容错清洗表见 **[`docs/MEMORY_TIERS_AND_SCHEMAS.md`](docs/MEMORY_TIERS_AND_SCHEMAS.md)**。

---

## 测试与验证

```bash
cargo clippy --workspace --all-targets -- -D warnings   # 0 警告
cargo test --workspace                                  # 1250+ 项测试
```

CI 工作流 `.github/workflows/full-stack-compose.yml` 会在相关文件变更时自动构建全栈镜像并运行容器冒烟检查。

## 仓库结构

```
rust/
  byrag-rag/      # 文档/图谱 RAG HTTP 服务 + 分布式 Worker（Axum）
  byrag-memory/   # Agent 记忆服务二进制（byrag-mem）与库
  byrag-mcp/      # MCP 适配器（stdio / HTTP，14 个工具）
  byrag-vector/   # 向量索引、批量合并与重排
  byrag-types/    # 共享契约类型
static/           # 60fps Canvas 图谱画布与 Portal（无需前端构建步骤）
scripts/          # 一键全栈部署、冒烟、一致性验证脚本
docs/             # 对齐参考与全栈部署文档
```

## 企业扩容与模型池

独立的入库任务可以增加 Redis 消费者并行处理。生成、向量、重排、Decision 和 AMF 蒸馏可分别配置模型池。[扩容部署指南](deploy/model-pool/README.md)提供轮询分流、单节点并发阈值与故障节点临时隔离。每个本地数据分区保留单一写入者。
