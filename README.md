# BY_RAG_V2 — Unified Hybrid RAG, Ontology & Knowledge Graph Platform

BY_RAG_V2 是融合了 **Hybrid RAG（Q2Q + Vector + 双语 BM25 + RRF）** 与 **Ontology 驱动的知识图谱引擎（Neo4j）** 的多租户高性能问答与知识治理平台，支持**单机零依赖开箱即用**与**多机水平扩展集群部署**，内置零构建依赖的现代 Web 控制台（`/`）。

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

## 快速启动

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
