# BY_RAG_V2

[English](README.md) | **简体中文**

**用 Rust 编写的高性能、多租户隔离混合检索（Hybrid RAG）、本体（Ontology）与知识图谱平台。**

BY_RAG_V2 将 **混合检索（Q2Q 问题匹配 + 向量检索 + 双语 BM25 + RRF 融合）**、**Ontology 驱动的知识图谱引擎（Neo4j）**、**逐条主张忠实度核验（groundedness）** 与 **60fps Canvas 知识图谱画布**融为一体，既可作为**独立的 RAG API 与 Web 控制台**运行，也可作为 **[Agent-MemoryForge (AMF)](https://github.com/hellangleZ/Agent-MemoryForge)** 的文档检索与记忆后端。

---

## 核心亮点

- **纯 Rust 生产级实现**：`byrag-rag-server`（Axum HTTP API + Web 控制台）、`byrag-worker`（Redis 队列分布式 Worker）、`byrag-mem`（Agent 记忆服务）、`byrag-mcp`（13 个工具的 MCP 适配器）。全量测试 1,250+ 项全部通过，`clippy -D warnings` 零警告。
- **用不用我们的 LLM 都可以，三种清晰的接入模式**：
  1. **客户自带 LLM（最常见）** → 调 `POST /api/retrieve` 毫秒级拿到混合检索证据、Q2Q 相关问题与图谱上下文。**此接口绝不调用任何 LLM**。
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

完整文档：[中文全栈部署指南](docs/FULL_STACK_DEPLOYMENT.md) · [Full-Stack Deployment Guide (English)](docs/FULL_STACK_DEPLOYMENT.en.md)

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

### 模式 A：你自己有 LLM —— 用 `/api/retrieve`（不调 LLM，毫秒级）

```bash
curl -X POST http://localhost:8000/api/retrieve \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"RadixAttention 如何复用 KV 缓存？","top_k":5,"use_bm25":true,"use_graph":true}'
```

返回 `source_documents`、`related_questions`、`graph_context`、`graph_enhanced` 与 `routing_decision`。**此接口不调用 LLM**。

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
| 检索与问答 | `POST /api/retrieve`, `POST /api/query`, `POST /api/query/stream` | `/api/retrieve` 不调 LLM；问答支持 `reasoning_effort`、`groundedness`、SSE 流式 |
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

`byrag-mcp` 提供 13 个 MCP 工具：
- **记忆工具**（`memory_write`、`memory_search`、`memory_read`、`memory_get`、`memory_delete`、`memory_stats`、`memory_status`、`memory_context`）：只访问 `/v1/memory/*` 记忆后端（BY_RAG `byrag-mem` 或 AMF 网关），**绝不调用文档问答或 LLM**。
- **文档 / 图谱工具**（`rag_build`、`rag_query`、`graph_search`、`graph_neighbors`、`graph_path`）：访问 `byrag-rag-server`。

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
  byrag-mcp/      # MCP 适配器（stdio / HTTP，13 个工具）
  byrag-vector/   # 向量索引、批量合并与重排
  byrag-types/    # 共享契约类型
static/           # 60fps Canvas 图谱画布与 Portal（无需前端构建步骤）
scripts/          # 一键全栈部署、冒烟、一致性验证脚本
docs/             # 对齐参考与全栈部署文档
```
