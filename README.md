# BY_RAG_V2 — Unified Hybrid RAG, Ontology & Knowledge Graph Platform

BY_RAG_V2 是融合了 **Hybrid RAG（Q2Q + Vector + 双语 BM25 + RRF）** 与 **Ontology 驱动的知识图谱引擎（Neo4j）** 的多租户高性能问答与知识治理平台，支持**单机零依赖开箱即用**与**多机水平扩展集群部署**，内置零构建依赖的现代 Web 控制台（`/`）。

## Rust 实现（推荐运行方式）

本仓库提供完整的 Rust 实现（`byrag-rag` crate，Axum 服务），与原始 Python `api.py` / `worker.py` 保持 **HTTP 接口契约一致**（全部 **44** 个 Python 路由 + `/static/*` + OAuth2 form 登录与 JSON 登录 + `AUTH_SECRET_KEY` 别名）。**Rust 二进制是推荐的运行方式**；仓库中的 Python 文件保留作为接口契约参考与黑盒一致性测试基准。

- **两个二进制**（均来自 workspace 包 `byrag-rag`）：
  - `byrag-rag-server` — HTTP API + Web 控制台服务（默认监听 `BYRAG_BIND`，或 `0.0.0.0:${PORT}`，默认 `0.0.0.0:8000`）；
  - `byrag-worker` — 独立分布式构建/构图 Worker（消费 Redis 队列 `byrag:jobs:queue` 并写入 20s TTL 心跳 `byrag:workers:hb:*`，收到 `SIGINT`/`SIGTERM` 干净退出）。
- **LLM 协议原生支持三种**：`openai_responses`（OpenAI Responses API `/responses`）、`openai_compatible`（Chat Completions `/chat/completions`，也可在设置 `LLM_BASE_URL` 时通过 `LLM_USE_RESPONSES_API=0` 自动选中）以及 **`azure_openai`**（别名 `azure`，原生 Azure Chat Completions，支持 `api-key` 请求头与 `?api-version=`）。
- **内部存储差异（HTTP 契约保持一致）**：Python 的本地 FAISS `.faiss` + pickle + `bm25_model.pkl` 在 Rust 中替换为 **Qdrant（`byrag_documents` + `byrag_questions` 两个向量集合）+ 每租户 SQLite FTS5（`<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`）**；Ontology 仍持久化于 `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json`（格式与 Python 兼容）；Neo4j 节点/关系模型同为 `(:Entity)` / `[:RELATES]` 且按 `tenant_id` 隔离，**但 Rust 通过 Neo4j HTTP Transaction API 执行 Cypher**（`POST {NEO4J_HTTP_URL}`，请求头 `Authorization: {NEO4J_HTTP_AUTH}` 原样发送），Bolt `NEO4J_URI` 仅用于 TCP 连通性探活。用户库仍是兼容的 SQLite `AUTH_DB_PATH` + bcrypt + HS256 JWT。
- **完整对照参考与验证状态**（44 路由逐条映射、Worker、Redis 键、全部环境变量、内部存储差异、错误码与脱敏规则、验证清单）：见 **[`docs/RUST_PARITY.md`](docs/RUST_PARITY.md)**。

### 1. 原生构建与运行（cargo）

`.cargo/config.toml` 将 workspace 的 `target-dir` 设为 `rust/target`，因此编译产物位于 `rust/target/{debug,release}/`（若设置了环境变量 `CARGO_TARGET_DIR` 则以该变量为准）：

```bash
# 编译 server + worker 两个 release 二进制（CI 可加 --locked）
cargo build --release -p byrag-rag --bins

# 产物路径：
#   rust/target/release/byrag-rag-server
#   rust/target/release/byrag-worker

# 准备环境变量：Rust 二进制本身不自动加载 .env（Python 使用 python-dotenv），启动前请导出。
# 注意：仓库内 .env.example 若为 CRLF 换行，可先转为 LF 再 source：
tr -d '\r' < .env.example > .env
# 编辑 .env 填入真实密钥与模型端点后导出：
set -a; source .env; set +a
# 至少设置认证密钥（同时识别 BYRAG_AUTH_SECRET_KEY 与 AUTH_SECRET_KEY，前者优先）：
export AUTH_SECRET_KEY="请替换为随机生成的32字节以上密钥"

# 1) 单机启动（本地任务线程池 JOB_BACKEND=local + L1 内存缓存）
./rust/target/release/byrag-rag-server
# 自定义监听地址：BYRAG_BIND=0.0.0.0:8000（或 PORT=8000）./rust/target/release/byrag-rag-server

# 2) 多机集群模式（多 API 节点 + 独立 Worker 节点 + Redis + Qdrant + Neo4j + 共享存储）
export REDIS_URL=redis://<redis-host>:6379/0
export JOB_BACKEND=redis
export TENANT_DATA_ROOT=/mnt/shared/tenant_data          # 所有 API 与 Worker 共享的目录（NFS/EFS）
export AUTH_DB_PATH=/mnt/shared/auth/auth.db             # 共享同一 auth.db 使跨节点 JWT 与账户一致
export QDRANT_URL=http://<qdrant-host>:6333
export NEO4J_HTTP_URL=http://<neo4j-host>:7474/db/neo4j/tx/commit
# 原生二进制直接原样发送 NEO4J_HTTP_AUTH，因此需手动带上 Basic 或 Bearer 前缀：
export NEO4J_HTTP_AUTH="Basic $(printf '%s:%s' 'neo4j' '<password>' | base64)"
export NEO4J_URI=bolt://<neo4j-host>:7687

# API 节点（可跨机器启动 N 份，前置 Caddy/Nginx 负载均衡）
./rust/target/release/byrag-rag-server

# Worker 节点（可跨机器启动 M 份；需 JOB_BACKEND=redis 或已设置 REDIS_URL）
JOB_BACKEND=redis REDIS_URL=redis://<redis-host>:6379/0 \
TENANT_DATA_ROOT=/mnt/shared/tenant_data \
AUTH_DB_PATH=/mnt/shared/auth/auth.db \
./rust/target/release/byrag-worker
```

> **零外部服务与入库前置条件**：不配置 `QDRANT_URL`、`NEO4J_HTTP_URL`、`REDIS_URL` 直接运行 `byrag-rag-server` 时，Web 控制台 `/`、注册登录/JWT、健康检查/指标、Ontology 读写/预设、corpus 统计与本地任务队列均可正常工作；**但 `POST /api/build`、`/api/jobs/build` 需要向量入库，要求已配置 `EMBEDDING_BASE_URL` 和 `QDRANT_URL`（未配置返回 HTTP 503）**。图谱写查询在未配置 `NEO4J_HTTP_URL` 时返回 503，而 `/graph/health` 返回 `{configured: false, neo4j_available: false}`，`/graph/stats` 等只读接口优雅返回空数据。
>
> **多节点一致性提示**：异步任务会把待处理文件暂存在 `<TENANT_DATA_ROOT>/<tenant_id>/.job_staging/` 下，因此所有 API 与 Worker 的 `TENANT_DATA_ROOT` 必须指向同一共享文件系统（或 Docker 中挂载同一卷到相同路径），并使用相同的 `AUTH_SECRET_KEY` 与 `AUTH_DB_PATH`。设置 `REDIS_URL` 可启用跨节点共享的 L2 答案缓存与 `corpus_version`（`byrag:ver:<tenant>`）同步。
>
> **状态码与错误脱敏**：上游服务失败（LLM / Embedding / Neo4j / Qdrant 调用出错）返回 **HTTP 500**，`detail` 形如 `"The llm service failed (Reference: <id>)"`，绝不外泄上游原始响应体、密钥或内网地址；依赖未配置/不可用返回 **503**；参数校验失败返回 **422**；未构建语料的租户（包括 `DELETE /api/corpus` 之后）调用 `/api/query` 返回 **400** `"Missing required files: corpus index. Please rebuild the database."`（`/api/query/stream` 在开启 SSE 流之前同样以 JSON 返回 400/422）；已构建租户但无匹配文档时返回 **200** `"No relevant documents found for your query."`。重复用户名在密码强度校验之前判定，返回 400 `"Username already exists."`。

### 2. 模型端点配置（含原生 Azure OpenAI）

**OpenAI Responses（默认）** 或 **OpenAI 兼容 Chat Completions**：

```bash
# Responses API
export LLM_PROVIDER=openai_responses LLM_BASE_URL=http://gpu-host:8000/v1 LLM_API_KEY=... LLM_MODEL=...
# Chat Completions（也可不设 LLM_PROVIDER，设 LLM_BASE_URL 且 LLM_USE_RESPONSES_API=0）
export LLM_PROVIDER=openai_compatible LLM_BASE_URL=http://gpu-host:8000/v1 LLM_API_KEY=... LLM_MODEL=...
```

**Azure OpenAI Chat Completions（原生支持）**：使用 `api-key` 请求头调用 `{AZURE_OPENAI_ENDPOINT}/openai/deployments/<model>/chat/completions?api-version=<version>`，不发送 `Bearer` 头：

```bash
export LLM_PROVIDER=azure_openai            # 别名 azure 亦可；若省略 LLM_PROVIDER 且未设 LLM_BASE_URL、设置了 AZURE_OPENAI_ENDPOINT，会自动识别为 azure_openai
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com"
export AZURE_OPENAI_API_KEY="<your-azure-api-key>"   # azure_openai 读取此变量（非 LLM_API_KEY）
export DEPLOYMENT_NAME="gpt-4o"                      # 部署名；也可用 LLM_MODEL（LLM_MODEL 优先于 DEPLOYMENT_NAME）
export AZURE_OPENAI_API_VERSION="2024-10-21"         # 默认值即 2024-10-21，可省略
# 注意：azure_openai 的超时/重试沿用 LLM_TIMEOUT（Rust 默认 1200s（20 分钟），Python 原版默认 120s）与 LLM_MAX_RETRIES（默认 2）；
# Azure Embedding 请使用通用 EMBEDDING_BASE_URL / EMBEDDING_API_KEY / EMBEDDING_MODEL 配置。
```

> **Qdrant 维度匹配**：`QDRANT_VECTOR_SIZE` 默认 `1024`（适配 Jina v5 small）。若你的 `EMBEDDING_MODEL` 输出维度不同，请务必同步设置 `QDRANT_VECTOR_SIZE`（对已有集合更改维度需重建集合）。

### 3. Docker 部署（`Dockerfile.rust` + Compose）

`Dockerfile.rust` 是多阶段构建（运行时基于 `debian:bookworm-slim`，非 root 用户 `byrag` uid/gid `10001`）：产出单一镜像（约 135MB，内置 `/usr/local/bin/byrag-rag-server`、`/usr/local/bin/byrag-worker` 与 `/app/static` 控制台静态文件，`ENV BYRAG_STATIC_DIR=/app/static`，默认 `CMD ["/usr/local/bin/byrag-rag-server"]`、无 `ENTRYPOINT`，Worker 通过 `command:` 覆盖）。

**单机轻量模式（`api` + `neo4j` + `qdrant`，无 Redis，`JOB_BACKEND=local`）**：

```bash
cp .env.example .env
# 编辑 .env：填写模型/Embedding 端点、EMBEDDING_MODEL 对应维度的 QDRANT_VECTOR_SIZE 与 AUTH_SECRET_KEY
docker compose -f docker-compose.rust.single.yml up -d --build
# 或使用预构建镜像名（compose 默认镜像名 byrag-rust:latest）：
docker compose -f docker-compose.rust.single.yml up -d
```

**多机水平扩展集群模式（`redis` + `neo4j` + `qdrant` + 可伸缩 `api` / `worker`）**：

```bash
cp .env.example .env   # 填写模型端点与密钥（NEO4J_HTTP_AUTH 可留空，compose 会自动生成）
docker compose -f docker-compose.rust.yml up -d --build --scale api=2 --scale worker=3
# 不带 --build 时也可直接拉取/复用已构建镜像启动：
docker compose -f docker-compose.rust.yml up -d --scale api=2 --scale worker=3
```

**`NEO4J_HTTP_AUTH` 如何设置（重要）**：
- Rust 客户端把 `NEO4J_HTTP_AUTH` **原样**放进 HTTP `Authorization` 头，因此它的值必须包含认证方案前缀（`Basic ...` 或 `Bearer ...`），Neo4j Transaction HTTP 接口要求 `Basic base64(user:password)`（不是裸 base64，也不是 Bearer）。
- **Docker Compose 自动处理**：两份 compose 文件（`docker-compose.rust.yml` 的 `api`/`worker` 与 `docker-compose.rust.single.yml` 的 `api`）都在 `entrypoint` 中内置了一小段 `/bin/sh` 包装脚本：当容器内 `NEO4J_HTTP_AUTH` 为空时，自动根据 `NEO4J_USER` / `NEO4J_PASSWORD` 计算并导出 `NEO4J_HTTP_AUTH="Basic $(printf '%s:%s' ... | base64)"`，与同一 compose 里 `neo4j` 服务的 `NEO4J_AUTH=${NEO4J_USER:-neo4j}/${NEO4J_PASSWORD:-password123}` 保持一致（镜像内自带 `base64` 核心工具，无需额外依赖）。因此使用内置 Neo4j 时**只需在 `.env` 设置 `NEO4J_USER` 和 `NEO4J_PASSWORD`**（未设置时默认占位开发值 `neo4j` / `password123`，生产环境务必修改 `NEO4J_PASSWORD` 和 `AUTH_SECRET_KEY`）。
- **覆盖方式**：连接外部 Neo4j 或网关时，在 `.env` 显式设置 `NEO4J_HTTP_AUTH` 即可覆盖自动推导（显式非空值优先级最高），同时把 `NEO4J_HTTP_URL`、`NEO4J_URI` 指向外部地址。例如 `export NEO4J_HTTP_AUTH="Basic $(printf 'neo4j:你的密码' | base64)"` 后执行 `docker compose ... up -d`。
- **`.env` 中的 URL 注意事项**：`.env` 会作为 `env_file` 注入容器，非空值会覆盖 compose 的 `${VAR:-...}` 默认值。`.env.example` 已将 `QDRANT_URL`、`NEO4J_HTTP_URL`、`NEO4J_URI`、`NEO4J_HTTP_AUTH` 注释掉（或留空），确保容器默认使用 `http://qdrant:6333` 与 `http://neo4j:7474/db/neo4j/tx/commit` 而非 `localhost`。若你在 `.env` 里为宿主机本地运行填了 `http://localhost:6333`，在容器里会指向容器自身而连接失败。

访问、扩容与运维说明：
- **Web 控制台**：`http://localhost:8000/`（HTML 页面由 `/` 提供，JS/CSS 在 `/static/*`）。集群 compose 中 `api` 映射 `8000-8009:8000`，扩容后建议前置 Nginx/Caddy 分发到多个 API 容器端口。
- **Worker 覆盖命令的原理**：镜像只有 `CMD` 没有 `ENTRYPOINT`（compose 中的 `entrypoint` 包装脚本最后 `exec "$@"` 执行 `command`），因此 `command: ["/usr/local/bin/byrag-worker"]` 或 `docker run --rm -e JOB_BACKEND=redis -e REDIS_URL=... byrag-rust:latest /usr/local/bin/byrag-worker` 可直接以 Worker 角色启动。
- **健康检查与 Worker 探活**：镜像自带 `HEALTHCHECK` 探测 `http://127.0.0.1:8000/api/health`；Worker 不监听 HTTP，因此集群 compose 对 `worker` 显式设置了 `healthcheck: {disable: true}`，Worker 存活性通过 Redis 心跳（20s TTL）与 `/api/cluster/status` 的 `workers` 字段观测（单独 `docker run` 启动 Worker 时请加 `--no-healthcheck`）。
- **共享卷与权限**：集群中 `api` 和 `worker` 都挂载命名卷 `shared_data` 到 `/shared`（`TENANT_DATA_ROOT=/shared/tenant_data`，`AUTH_DB_PATH=/shared/auth/auth.db`）。`Dockerfile.rust` 已预建 `/shared/tenant_data`、`/shared/auth` 并属主设为 `byrag`（10001），新建命名卷自动继承可写权限；若挂载宿主机已有目录遇到权限问题，可执行 `docker compose -f docker-compose.rust.yml run --rm --user root api chown -R byrag:byrag /shared`。跨物理机部署时请把 `shared_data` 指向 NFS/EFS（或外部挂载 NFS 到 `/shared`），并保证各节点 `AUTH_SECRET_KEY` 一致。
- **镜像构建上下文**：`Dockerfile.rust` 只拷贝 `Cargo.toml`、`Cargo.lock`、`.cargo/`、各 crate `Cargo.toml`（用于依赖缓存预热）及 `rust/` 与 `static/`，不会把本地 `rust/target/` 或 Python 缓存打进镜像。

### 4. Smoke 测试与黑盒一致性验证

```bash
# 1) 原生二进制快速冒烟（无外部依赖，临时目录启动，验证 /api/health、注册、form 登录、/ HTML、/api/corpus/stats）
scripts/rust-smoke.sh
# 指定二进制（输出 SMOKE OK 即通过）：
BINARY=rust/target/release/byrag-rag-server scripts/rust-smoke.sh

# 2) 原始 Python 契约黑盒验收套件（纯 Python 标准库 + mock 上游，覆盖全部 44 路由、SSRF、文档解析、增量去重、Ontology/图谱、本地与 Redis 跨进程任务）
python3 scripts/original_parity/run_original_parity.py \
  --bin rust/target/release/byrag-rag-server \
  --worker-bin rust/target/release/byrag-worker
```

### 5. 主要能力与端点对照速览

| 能力 | 主要端点 / 组件 | 说明 / Rust 实现要点 |
| --- | --- | --- |
| Web 控制台 & 静态资源 | `GET /`, `GET /static/{path}` | `BYRAG_STATIC_DIR`（镜像内 `/app/static`），带路径穿越防护 |
| 认证与多租户 | `POST /api/auth/register`, `POST /api/auth/token`（form 表单或 JSON）, `GET /api/me`, `GET/POST /api/tenant/users` | SQLite `tenants`/`users` + bcrypt + HS256 JWT（`AUTH_DB_PATH`；密钥读 `BYRAG_AUTH_SECRET_KEY` 或 `AUTH_SECRET_KEY`） |
| 健康、指标、集群状态 | `GET /api/health`, `GET /metrics`, `GET /api/metrics`, `GET /api/consistency`, `GET /api/cluster/status` | 公开健康检查与指标；`/api/cluster/status` 返回 `models.llm.provider`（`azure_openai` / `openai_compatible` / `openai_responses`）、`cache.backend`、`corpus_version`、活跃 `workers` |
| 混合问答（Q2Q + Doc Vector + BM25 → RRF → Rerank + Graph + Decision） | `POST /api/query`, `POST /api/query/stream`（SSE：`meta` → `delta` → `done`） | Qdrant 双向量通道 + SQLite FTS5 BM25 + RRF + Cross-Encoder + Neo4j 上下文；流前校验失败直接返回 JSON 400/422 |
| 同步/URL 入库 | `POST /api/build`（multipart `files` 增量哈希追加；JSON `documents` 按名替换扩展）, `POST /api/build-url`（SSRF 防护） | multipart 默认 `chunk_sizes="500"`、`use_bm25=false`、`generate_questions=true`；重复哈希跳过、同名异内容存为 `<stem>_<hash8><ext>`；PDF/DOCX/CSV/多编码解析 |
| 异步任务与 Worker | `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{job_id}` | `JOB_BACKEND=local`（进程内线程池）或 `redis`（`byrag-worker` 消费 `LPUSH`/`BRPOP` 队列），租户隔离，跨租户 404 |
| 知识库管理 | `GET /api/corpus/stats`, `GET /api/questions`, `DELETE /api/corpus` | 按 `tenant_id` 隔离；删除后清理本地目录与 Qdrant 向量、bump `corpus_version` |
| Ontology 本体 | `GET/PUT /graph/ontology`, `GET /graph/ontology/presets`, `POST /graph/ontology/presets/{preset_name}`, `POST /graph/ontology/suggest`, `GET /graph/ontology/audit` | 4 套内置预设（`general`、`enterprise`、`literature`、`legal_finance`）+ `ontology.json` 持久化 + LLM 推荐/校验 + Neo4j 审计（Neo4j 不可达 503） |
| 知识图谱治理与去重（22 个 `/graph/*` 端点） | `/graph/health`, `/graph/build`, `/graph/build-file`, `/graph/data`, `/graph/documents`, `DELETE /graph/documents/{source}`, `DELETE /graph`, `/graph/dedup/*`, `/graph/migrate-legacy`, `/graph/search`, `/graph/entity/{name}/relations`, `/graph/entity/{name}/neighbors`, `/graph/path`, `/graph/stats` | Neo4j HTTP Transaction API + 租户级 `(:Entity)`/`[:RELATES]` 隔离；`/graph/health` 仅返回 `{configured, neo4j_available}`；`/graph/search` 支持 `keyword`（及 `q`），`/graph/path` 支持 `from_entity`/`to_entity`（及 `from`/`to`） |

> **与 Python 版的接口差异提醒**：Python FastAPI 自动挂载了 Swagger `/docs` 与 `/openapi.json`；Rust 服务专注运行时 API 与内置 Web 控制台（`/`），未内置 Swagger UI 页面。Rust 额外支持 `POST /api/build/upload` 和 `POST /api/build` 的 JSON `{"documents":[{"name":"a.md","text":"..."}]}` 请求体（默认 `use_bm25=true`、`generate_questions=false`），以及 `/api/auth/token` 的 JSON 登录体。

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
- **全格式与网页入库**：支持 `.txt` / `.md` / `.pdf` / `.docx`（段落+表格）/ `.csv` 与 SSRF 防护的公网 URL 抓取（`POST /api/build-url`），章节与句子边界感知分块，增量构建仅向量化新增内容；
- **入库配额保护**：分块大小必须是 `[100, 50000]` 的整数（最多 3 个），单次构建新增分块上限 `MAX_CHUNKS_PER_BUILD`（默认 5000）、单次图谱抽取分块上限 `MAX_GRAPH_CHUNKS`（默认 500），超限返回 `422`，避免 LLM 调用量放大。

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

> 本地 Embedding（未配置 `EMBEDDING_BASE_URL` / `AZURE_OPENAI_ENDPOINT` 时的默认 `model_type=local`）需要额外安装 `pip install sentence-transformers`（未列入 `requirements.txt` 以保持镜像精简）；未安装时会给出明确的报错提示。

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

### 多进程 / 多节点部署（重要）

以下状态都是**进程内**的：JWT 签名密钥的回退值（未设置 `AUTH_SECRET_KEY` 时每个进程随机生成）、`JOB_BACKEND=local` 的任务记录、租户级文件锁与缓存、Prometheus 指标。

- **推荐**：每个容器/进程只跑 **1 个 worker**（镜像默认 `--workers 1`），通过增加容器数量水平扩容（`--scale api=N`）。
- 若确实需要 `uvicorn --workers N` / `gunicorn -w N`（`N > 1`）或 `WEB_CONCURRENCY > 1`，必须同时满足：
  1. 设置 `AUTH_SECRET_KEY`（所有进程共享同一密钥，否则不同 worker 签发的 JWT 互相不认）；
  2. `JOB_BACKEND=redis` 且 `REDIS_URL` 可达（否则任务状态只存在于提交它的那个进程）。
- 不满足上述条件时，服务会在启动阶段**直接拒绝启动**并说明原因；如需临时放行，设置 `ALLOW_UNSAFE_MULTI_WORKER=1`（仅降级为警告）。可用 `API_WORKERS` 显式声明 worker 数。
- 进程数检测顺序：`API_WORKERS` → `WEB_CONCURRENCY` → 父进程命令行中的 `--workers N`。使用 gunicorn（fork 模型）时请显式设置 `WEB_CONCURRENCY` 或 `API_WORKERS`，否则无法推断 worker 数（会按 1 处理并打印警告）。
- 多容器共享同一份 `TENANT_DATA_ROOT` 时，租户文件锁仍是单进程内的，跨容器并发构建同一租户仍需上层串行化（建议由 Redis 任务队列统一执行构建）。
- `.dockerignore` 已排除 `.env`、`auth.db`、`tenant_data/`、`*.pkl`、`*.faiss` 等，镜像内不会烘焙密钥与租户数据；配置请在运行时通过环境变量 / `env_file` 注入。

## 主要 API 端点

| 分类 | 端点 |
| --- | --- |
| 控制台 & 监控 | `GET /`, `GET /api/health`, `GET /api/metrics`, `GET /metrics`, `GET /api/cluster/status` |
| 认证 & 租户 | `POST /api/auth/register`, `POST /api/auth/token`, `GET /api/me`, `GET/POST /api/tenant/users` |
| 混合问答 | `POST /api/query`, `POST /api/query/stream` (SSE)。请求体不接受 `vectorizer_params`：Embedding 端点与密钥始终取服务端配置（防止 SSRF / 密钥外泄） |
| 知识库 & 任务 | `POST /api/build`, `POST /api/build-url`, `POST /api/jobs/build`, `POST /api/jobs/graph-build`, `GET /api/jobs`, `GET /api/jobs/{id}`, `GET /api/corpus/stats`, `GET /api/questions`, `DELETE /api/corpus`（仅清除向量索引 / BM25 / 已上传文档，保留 `ontology.json` 与进行中的任务暂存区）, `GET /api/consistency` |
| Ontology 本体 | `GET/PUT /graph/ontology`, `GET /graph/ontology/presets`, `POST /graph/ontology/presets/{name}`, `POST /graph/ontology/suggest`, `GET /graph/ontology/audit` |
| 知识图谱 & 去重 | `GET /graph/health`, `GET /graph/data`, `GET /graph/stats`, `POST /graph/build`, `POST /graph/build-file`, `GET /graph/search`, `GET /graph/entity/{name}/relations`, `GET /graph/entity/{name}/neighbors`, `GET /graph/path`, `GET /graph/documents`, `DELETE /graph/documents/{source}`, `DELETE /graph`, `GET /graph/dedup/candidates`, `POST /graph/dedup/confirm`, `POST /graph/dedup/merge`, `POST /graph/migrate-legacy` |

## 限流与配额

- 限流（slowapi，`DISABLE_RATE_LIMIT=1` 可关闭）按 **租户** 计（已认证请求取 JWT 中的 `tenant_id`，未认证回退到客户端 IP），避免同一 NAT/代理出口下的用户互相影响。
- 覆盖所有 LLM / Neo4j 写操作端点：`/api/query*`、`/api/build*`、`/api/jobs/*`、`/graph/build*`、`/graph/ontology/suggest`、`PUT /graph/ontology`、`/graph/dedup/*`、`/graph/migrate-legacy`、`DELETE /graph*`、`POST /api/tenant/users`。
- `POST /graph/build`、`POST /api/jobs/graph-build` 的 `text` 上限 200000 字符；`chunk_size` 范围 `[100, 50000]`。

## 运行测试

```bash
pytest -v
```
