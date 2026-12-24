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
       │ Vector Engine: Local C++ FAISS (default)   │
       │             OR Rust Qdrant (QDRANT_URL)    │
       │ + Neo4j Graph DB (Pooled + Indexed)        │
       └────────────────────────────────────────────┘
```

### 双态部署与开源架构说明

| 能力维度 | 单机零依赖模式（默认开箱即用） | 高性能多机集群模式（`docker-compose.cluster.yml`） |
| --- | --- | --- |
| **向量引擎** | 本地 C++ **FAISS**（小语料精确 `FlatL2`，大语料自动升 `IndexHNSWFlat`） | **Rust Qdrant**（`VECTOR_BACKEND=qdrant` + `QDRANT_URL`，支持多机无锁并发写与租户/文件级过滤） |
| **关键词检索** | 中英文双语 **`BM25Plus(delta=0.0)`**（支持 CJK 单字/二元词 + 英文词元） | 同上，融合进 Q2Q + Vector + BM25 三路 RRF 召回 |
| **缓存与失效** | L1 进程内 LRU（Query Embedding + 查询结果） | L1 + **Redis L2 分布式缓存** + 跨节点 `corpus_version` 原子失效 |
| **异步构建** | 本地多线程池（`JOB_BACKEND=local`） | **Redis 分布式任务队列** + N 台独立 `python worker.py` 水平消费 |
| **远端模型直连** | 支持 OpenAI Responses API / OpenAI-Compatible / Azure OpenAI | 推荐直接暴露统一 HTTPS/HTTP 推理网关（如 SGLang + Jina Embedding/Rerank + Nemotron Decision 同网关直连，避免 SSH 隧道 RTT 开销） |
| **语言架构取舍** | Python 负责轻薄 I/O 编排（<1% 总耗时），重计算全部下沉至 **C++ (FAISS) / Rust (Qdrant) / CUDA (SGLang/Jina/Nemotron) / JVM (Neo4j)** | 无需全量重写 Rust，兼具极速开发迭代与生产级低延迟 |

## 核心能力

### 1. 高性能六阶混合检索、多模型栈与流式问答
- **章节感知上下文切块（Contextual Chunking）**：自动识别中英文章节/Markdown 标题，绝不跨章硬切，为每个 chunk 注入 `[文档名 | 所属章节]` 语境头，支持多粒度双索引（如 `1000,2500`）；
- **四路召回 + RRF + Cross-Encoder 精排**：Q2Q 问题向量检索 + 文档语义向量检索（FAISS 或 **Rust Qdrant**） + 中英文双语 `BM25Plus(delta=0.0)` → RRF 融合 → **Jina Reranker Cross-Encoder 精排（`reranker.py`）**；
- **零输出 Token 智能路由、自动去重与忠实度守卫（`decision_client.py`）**：接入 **NVIDIA Nemotron-3.5-Decision-8B**，~75ms 自适应决策是否开启 `BM25` / `Rerank` / `Graph`，回答后 ~45ms 验证答案忠实度（`grounded / partial / ungrounded`），并驱动全本自动实体去重合并（`POST /graph/dedup/auto-resolve`）；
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
