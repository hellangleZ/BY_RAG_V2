# BY_RAG_V2 — Unified Hybrid RAG, Ontology & Knowledge Graph Platform

BY_RAG_V2 是融合了 **Hybrid RAG（Q2Q + Vector + 双语 BM25 + RRF）** 与 **Ontology 驱动的知识图谱引擎（Neo4j）** 的多租户高性能问答与知识治理平台，支持**单机零依赖开箱即用**与**多机水平扩展集群部署**，内置零构建依赖的现代 Web 控制台（`/`）。

## Rust 实现（推荐运行方式）

本仓库提供完整的 Rust 实现（`byrag-rag` crate，Axum 服务）。**Rust 二进制是推荐的运行方式**；仓库中的 Python 文件（`api.py`、`worker.py` 等）保留作为接口契约参考与黑盒一致性测试基准。

- **两个二进制**（均来自 workspace 包 `byrag-rag`）：
  - `byrag-rag-server` — HTTP API + Web 控制台服务（默认监听 `0.0.0.0:8000`）；
  - `byrag-worker` — 独立分布式构建/构图 Worker（消费 Redis 队列 `byrag:jobs:queue` 并写入心跳 `byrag:workers:hb:*`）。
- **内部存储差异（HTTP 契约保持一致）**：Python 的本地 FAISS `.faiss` + pickle + `bm25_model.pkl` 在 Rust 中替换为 **Qdrant（`byrag_documents` + `byrag_questions` 两个向量集合）+ 每租户 SQLite FTS5（`<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`）**；Ontology 仍持久化于 `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json`；Neo4j 节点/关系模型同为 `(:Entity)` / `[:RELATES]` 且按 `tenant_id` 隔离。注意：**Neo4j 需同时配置 `NEO4J_HTTP_URL`（Rust 通过 HTTP Transaction API 执行 Cypher）和 `NEO4J_HTTP_AUTH`（原样发送的 `Basic ...` 头）**，Python 原生的 Bolt `NEO4J_USER`/`NEO4J_PASSWORD` 方式在 Rust 中仅用于 TCP 探活。
- **完整对照参考**（全部 44 个 Python 路由、Worker、Redis 键、全部环境变量、内部存储差异说明）：见 **[`docs/RUST_PARITY.md`](docs/RUST_PARITY.md)**。

### 1. 原生构建与运行（cargo）

`.cargo/config.toml` 将 workspace 的 `target-dir` 设为 `rust/target`，因此编译产物位于 `rust/target/{debug,release}/`（若设置了环境变量 `CARGO_TARGET_DIR` 则以该变量为准）：

```bash
# 编译 server + worker 两个 release 二进制（MSRV 1.89；workspace 声明 rust-version = 1.85）
cargo build --release --locked -p byrag-rag --bins

# 产物路径：
#   rust/target/release/byrag-rag-server
#   rust/target/release/byrag-worker

# 准备环境变量（复制模板并填写密钥与模型端点）
cp .env.example .env
# Rust 二进制本身不自动加载 .env 文件（Python 使用 python-dotenv），启动前请先导出：
set -a; source .env; set +a
# 至少设置认证密钥（Rust 同时识别 BYRAG_AUTH_SECRET_KEY 与 AUTH_SECRET_KEY）：
export AUTH_SECRET_KEY="请替换为随机生成的32字节以上密钥"

# 1) 单机模式（零额外服务：本地任务线程池 + L1 内存缓存；如配置了 Qdrant/Neo4j 则自动接入）
./rust/target/release/byrag-rag-server
# 自定义监听地址：BYRAG_BIND=0.0.0.0:8000（或 PORT=8000）./rust/target/release/byrag-rag-server

# 2) 多机集群模式（多 API 节点 + 独立 Worker 节点 + Redis + Qdrant + Neo4j + 共享存储）
export REDIS_URL=redis://<redis-host>:6379/0
export JOB_BACKEND=redis
export TENANT_DATA_ROOT=/mnt/shared/tenant_data          # 所有 API 与 Worker 共享的目录（NFS/EFS）
export QDRANT_URL=http://<qdrant-host>:6333
export NEO4J_HTTP_URL=http://<neo4j-host>:7474/db/neo4j/tx/commit
export NEO4J_HTTP_AUTH="Basic $(printf 'neo4j:<password>' | base64)"
export NEO4J_URI=bolt://<neo4j-host>:7687

# API 节点（可跨机器启动 N 份，前置 Caddy/Nginx 负载均衡）
./rust/target/release/byrag-rag-server

# Worker 节点（可跨机器启动 M 份；消费 Redis 分布式任务队列）
JOB_BACKEND=redis REDIS_URL=redis://<redis-host>:6379/0 \
TENANT_DATA_ROOT=/mnt/shared/tenant_data \
./rust/target/release/byrag-worker
```

> **多节点共享目录提示**：异步任务（`/api/jobs/build`）会把待处理文件暂存在 `<TENANT_DATA_ROOT>/<tenant_id>/.job_staging/` 下。要让远程 Worker 读到 API 节点写入的暂存文件，`TENANT_DATA_ROOT` 必须指向共享文件系统（或 Docker 中的同一个卷挂载到相同路径）。
> **多节点认证一致性**：所有 API 节点与 Worker 节点必须使用相同的 `AUTH_SECRET_KEY`（或 `BYRAG_AUTH_SECRET_KEY`）、相同的 `AUTH_DB_PATH`（共享文件系统上的 SQLite），否则跨节点签发的 JWT 无法互相验证。`REDIS_URL` 启用 L2 缓存与跨节点 `corpus_version` 失效同步（无需 Redis 时仅单机 L1 缓存有效）。

### 2. Docker 部署（`Dockerfile.rust` + Compose）

`Dockerfile.rust` 是多阶段构建：产出单一运行时镜像（内置 `byrag-rag-server`、`byrag-worker` 与 `/app/static` 控制台静态文件，默认用户 `byrag` uid 10001，`CMD` 默认为 `byrag-rag-server`，Worker 服务通过 `command:` 覆盖为 `byrag-worker`）。

**单机轻量模式（`api` + `neo4j` + `qdrant`，无 Redis，`JOB_BACKEND=local`）**：

```bash
cp .env.example .env
# 编辑 .env：填入模型/Embedding/Rerank 端点与密钥，以及：
#   NEO4J_HTTP_AUTH=Basic <base64 of "neo4j:<NEO4J_PASSWORD>">  (可用 printf 'neo4j:你的密码' | base64 生成)
# 或用环境变量直接传给 compose：
export NEO4J_HTTP_AUTH="Basic $(printf 'neo4j:password123' | base64)"
docker compose -f docker-compose.rust.single.yml up -d --build
```

**多机水平扩展集群模式（`redis` + `neo4j` + `qdrant` + 可伸缩 `api` / `worker`）**：

```bash
cp .env.example .env   # 同上，填写模型密钥和 NEO4J_HTTP_AUTH
docker compose -f docker-compose.rust.yml up -d --build --scale api=2 --scale worker=3
```

访问与扩容说明：
- **Web 控制台**：`http://localhost:8000/`（静态资源位于 `/static/*`）。集群 compose 中 `api` 映射 `8000-8009:8000`，扩容后建议前置 Nginx/Caddy 分发到多个 API 容器端口。
- **原生零额外服务启动**（连 Qdrant/Neo4j 都不启动）：直接在本机运行 `./rust/target/release/byrag-rag-server`（不设置 `QDRANT_URL`、`NEO4J_HTTP_URL`、`REDIS_URL` 时，向量与图谱通道优雅降级跳过，认证、控制台、健康检查、本地任务照常工作）。若需纯内存/本地向量开箱体验而不部署 Qdrant，向量语义通道需要 Qdrant 才能写入与召回（词法 BM25/FTS5 通道本地可用，只要 `use_bm25=true` 或开启自动路由）。
- **镜像体积与构建上下文**：`Dockerfile.rust` 只拷贝 `Cargo.toml`、`Cargo.lock`、`.cargo/`、`rust/` 与 `static/`，不会把本地 `target/` 或 Python 缓存打进镜像。
- **Worker 覆盖命令的原理**：`Dockerfile.rust` 使用 `CMD ["/usr/local/bin/byrag-rag-server"]`（无 `ENTRYPOINT`），因此 compose 中 `command: ["/usr/local/bin/byrag-worker"]` 或 `docker run <image> /usr/local/bin/byrag-worker` 可直接切换角色。

### 3. 原生 Smoke 测试脚本

```bash
# 自动找到已编译二进制（或自动 cargo build debug），在临时目录+空闲端口启动并验证：
# /api/health、注册、form-urlencoded 登录 /api/auth/token、/ HTML 控制台、/api/corpus/stats
scripts/rust-smoke.sh

# 指定二进制（例如 release 版）：
BINARY=rust/target/release/byrag-rag-server scripts/rust-smoke.sh
```

### 4. 主要能力与端点对照速览

| 能力 | 主要端点 / 组件 | Rust 实现位置 |
| --- | --- | --- |
| Web 控制台 & 静态资源 | `GET /`, `GET /static/{path}` | `byrag-rag-server`（`BYRAG_STATIC_DIR`，镜像内 `/app/static`） |
| 认证与多租户 | `POST /api/auth/register`, `POST /api/auth/token`（form 表单）, `GET /api/me`, `GET/POST /api/tenant/users` | SQLite `tenants`/`users` + bcrypt + HS256 JWT（`AUTH_DB_PATH`） |
| 健康、指标、集群状态 | `GET /api/health`, `GET /metrics`, `GET /api/metrics`, `GET /api/consistency`, `GET /api/cluster/status` | Axum handlers（公开健康检查/指标，其余需 JWT） |
| 混合问答（Q2Q + Doc Vector + BM25 → RRF → Rerank + Graph + Decision） | `POST /api/query`, `POST /api/query/stream`（SSE：`meta` → `delta` → `done`） | Qdrant 双向量通道 + SQLite FTS5 BM25 + RRF + Cross-Encoder + Neo4j 上下文 |
| 同步/URL 入库 | `POST /api/build`（multipart `files` 或 JSON `documents`）, `POST /api/build-url`（SSRF 防护） | 分块 → SQLite FTS5 + Qdrant upsert（可选 Q2Q 问题生成） |
| 异步任务与 Worker | `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{job_id}` | `JOB_BACKEND=local`（进程内线程池）或 `redis`（`byrag-worker` 分布式消费） |
| 知识库管理 | `GET /api/corpus/stats`, `GET /api/questions`, `DELETE /api/corpus` | 按 `tenant_id` 隔离操作 SQLite + Qdrant 点删除 |
| Ontology 本体 | `GET/PUT /graph/ontology`, `GET /graph/ontology/presets`, `POST /graph/ontology/presets/{preset_name}`, `POST /graph/ontology/suggest`, `GET /graph/ontology/audit` | 4 套内置预设 + `ontology.json` 持久化 + LLM 推荐/校验 + Neo4j 审计 |
| 知识图谱治理与去重 | `/graph/health`, `/graph/build`, `/graph/build-file`, `/graph/data`, `/graph/documents`, `DELETE /graph/documents/{source}`, `DELETE /graph`, `/graph/dedup/*`, `/graph/migrate-legacy`, `/graph/search`, `/graph/entity/{name}/relations`, `/graph/entity/{name}/neighbors`, `/graph/path`, `/graph/stats` | Neo4j HTTP Transaction API + 租户级 `(:Entity)`/`[:RELATES]` 隔离 |

> **与 Python 版的接口差异提醒**：Python FastAPI 自动挂载了 Swagger `/docs` 与 `/openapi.json`；Rust 服务专注运行时 API 与内置 Web 控制台（`/`），未内置 Swagger UI 页面。Rust 额外支持 `POST /api/build/upload` 与 JSON 格式 `POST /api/build`（`{"documents":[{"name":"a.md","text":"..."}]}`）。

## 架构总览（支持单机 & 多机水平扩展）

```text
                       ┌─────────────────────────────┐
                       │  Load Balancer (Caddy/Nginx)│
                       └──────────────┬──────────────┘
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
         ┌──────────────────────┐            ┌──────────────────────┐
         │  Stateless API Node  │  × N 扩容   │  Stateless API Node  │
         │  (FastAPI + SSE + L1)│            │  (FastAPI + SSE + L1)│
         └──────────┬───────────┘            └──────────┬───────────┘
                    └───────────┬───────────────────────┘
                                ▼
             ┌──────────────────────────────────────┐
             │  Redis (L2 Query/Embedding Cache +   │
             │  Corpus Versioning + Job Queue)      │
             └──────────────────┬───────────────────┘
               ┌────────────────┴────────────────┐
               ▼                                 ▼
    ┌──────────────────────┐          ┌──────────────────────┐
    │ Ingest/Graph Worker  │ × M 扩容  │ Ingest/Graph Worker  │
    │  (python worker.py)  │          │  (python worker.py)  │
    └──────────┬───────────┘          └──────────┬───────────┘
               └────────────┬────────────────────┘
                            ▼
       ┌────────────────────────────────────────────┐
       │ Shared Storage (FAISS HNSW / BM25 / Ont)   │
       │ + Neo4j Graph DB (Pooled + Indexed)        │
       └────────────────────────────────────────────┘
```

## 核心能力

### 1. 高性能混合检索、多模型栈与流式问答
- **四路召回 + RRF + Cross-Encoder 精排**：Q2Q 问题向量检索 + 文档语义向量检索 + 中英文双语 `BM25Plus(delta=0.0)` → RRF 融合 → **Jina Reranker Cross-Encoder 精排（`reranker.py`）**；
- **零输出 Token 智能路由 & 忠实度守卫（`decision_client.py`）**：接入 **NVIDIA Nemotron-3.5-Decision-8B**，~75ms 自适应决策是否开启 `BM25` / `Rerank` / `Graph`，并在回答后 ~45ms 验证答案忠实度（`grounded / partial / ungrounded`），同时加速实体去重判定；
- **多协议 LLM & Embedding 适配**：
  - LLM 支持 **OpenAI Responses API**（原生适配 Muse-Glimmer / SGLang `/v1/responses` 及 SSE `response.output_text.delta` 流式）、**OpenAI-Compatible**（Qwen4 / vLLM / DeepSeek）与 **Azure OpenAI**；
  - Embedding 支持 **OpenAI-Compatible 远程服务**（如 Jina v5 1024-dim + 查询前缀）、Azure OpenAI 与本地 `sentence-transformers`（详见 `.env.example`）；
- **检索与图谱并行扇出 & SSE 流式问答（`POST /api/query/stream`）**：混合检索与 Neo4j 本体图谱并发执行，检索结束秒推证据，Token 级流式输出答案；
- **L1 内存 LRU + L2 可选 Redis 分布式缓存**：缓存 Query Embedding 与按 `tenant_id + corpus_version` 键控的查询结果，多机跨节点瞬时失效；
- **并发 Batch Embedding + 自适应 FAISS HNSW**：多批次并发向量化；语料超过 `FAISS_HNSW_THRESHOLD`（默认 5000）自动升级为 $O(\log N)$ 的 `IndexHNSWFlat`；
- **全格式与网页入库**：支持 `.txt` / `.md` / `.pdf` / `.docx`（段落+表格）/ `.csv` 与 SSRF 防护的公网 URL 抓取（`POST /api/build-url`），章节与句子边界感知分块，增量构建仅向量化新增内容。

### 2. Ontology（本体）体系与知识图谱治理
- **租户级持久化本体（`ontology.py`）**：
  - 定义实体类型（名称、描述、同义别名、属性 Schema、配色）与关系类型（名称、描述、别名、**Domain/Range 源/目标类型约束**、对称性、反向关系）；
  - 内置 4 套领域预设：**`general`**（通用）、**`enterprise`**（企业/技术架构）、**`literature`**（文学/历史）、**`legal_finance`**（金融/法务）；
  - **Ontology 引导抽取 + 自动归一化校验**：提取实体 `aliases`、结构化 `attributes` 与关系 `confidence`，自动按别名归一化并检测 Domain/Range 约束违规（支持 `strict_mode`）；
  - **LLM 智能推荐本体（`POST /graph/ontology/suggest`）** 与 **图谱合规审计（`GET /graph/ontology/audit`）**。
- **完整图谱治理能力**：
  - 全局 Neo4j 驱动连接池复用 + 自动建 `(tenant_id, name)` / `(tenant_id, type)` 复合索引 + 毫秒级 TCP 探活与离线优雅降级；
  - 单次聚合全图查询（`GET /graph/data`，支持按来源/实体类型过滤，无 N+1 查询）；
  - **实体去重合并中心**：字符倒排索引候选扫描 + 精确/别名交集/保守中英文相似度 + LLM 智能复核 + 严格租户隔离的事务级无损合并；
  - **旧 Graphiti 数据一键迁移（`POST /graph/migrate-legacy`）**：将旧版 Graphiti 的 `group_id` + `RELATES_TO` 数据按当前租户 Ontology 平滑导入。

## 快速启动（Python 参考实现）

> 以下为原始 Python（FastAPI）参考实现的启动方式，保留用于对照与 parity 测试；生产与集群部署推荐使用上文 **Rust 实现（推荐运行方式）**。

### 单机模式（零额外依赖）

```bash
pip install -r requirements.txt
uvicorn api:app --host 0.0.0.0 --port 8000
```

访问：
- **一体化 Web 控制台**：`http://localhost:8000/`
- **OpenAPI / Swagger**：`http://localhost:8000/docs`
- **Prometheus 指标**：`http://localhost:8000/metrics`

### 多机水平扩展集群模式

配置 `REDIS_URL` 与 `JOB_BACKEND=redis` 后，可跨多台机器独立扩容 API 节点与 Worker 节点：

```bash
# 示例：使用 Docker Compose 启动 2 个 API 节点 + 3 个独立构建/构图 Worker + Redis + Neo4j
docker compose -f docker-compose.cluster.yml up -d --scale api=2 --scale worker=3

# 或在独立 GPU/CPU 机器直接运行 Worker：
JOB_BACKEND=redis REDIS_URL=redis://<redis-host>:6379/0 \
TENANT_DATA_ROOT=/mnt/shared/tenant_data \
NEO4J_URI=bolt://<neo4j-host>:7687 \
python worker.py
```

## 主要 API 端点

| 分类 | 端点 |
| --- | --- |
| 控制台 & 监控 | `GET /`, `GET /api/health`, `GET /api/metrics`, `GET /metrics`, `GET /api/cluster/status` |
| 认证 & 租户 | `POST /api/auth/register`, `POST /api/auth/token`, `GET /api/me`, `GET/POST /api/tenant/users` |
| 混合问答 | `POST /api/query`, `POST /api/query/stream` (SSE) |
| 知识库 & 任务 | `POST /api/build`, `POST /api/build-url`, `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/corpus/stats`, `GET /api/questions`, `DELETE /api/corpus`, `GET /api/consistency` |
| Ontology 本体 | `GET/PUT /graph/ontology`, `GET /graph/ontology/presets`, `POST /graph/ontology/presets/{name}`, `POST /graph/ontology/suggest`, `GET /graph/ontology/audit` |
| 知识图谱 & 去重 | `GET /graph/health`, `GET /graph/data`, `GET /graph/stats`, `POST /graph/build`, `POST /graph/build-file`, `GET /graph/search`, `GET /graph/entity/{name}/relations`, `GET /graph/entity/{name}/neighbors`, `GET /graph/path`, `GET /graph/documents`, `DELETE /graph/documents/{source}`, `DELETE /graph`, `GET /graph/dedup/candidates`, `POST /graph/dedup/confirm`, `POST /graph/dedup/merge`, `POST /graph/migrate-legacy` |

## 运行测试

```bash
pytest -v
```
