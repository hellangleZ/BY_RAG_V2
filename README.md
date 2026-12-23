# BY_RAG_V2 — Multi-Tenant Hybrid RAG & Knowledge Graph System

BY_RAG_V2 是一个基于 FastAPI 的多租户混合检索问答（Hybrid RAG）与知识图谱系统，内置零构建依赖的现代 Web 控制台。

## 核心特性

- **三路混合检索 + RRF 融合**：
  1. **Q2Q（Doc2Question2Question）向量检索**：预生成与文档块强关联的潜在问题，召回后解析回对应源文档片段参与答案生成；
  2. **文档语义向量检索（FAISS）**：支持 Azure OpenAI Embeddings 与本地 `sentence-transformers`（模型实例自动缓存）；
  3. **中英文双语 BM25 关键词检索**：内置 CJK 单字/二元词 + 英文词元分词器，使用 `BM25Plus(delta=0.0)` 保证小语料与大语料下均稳定打分；
  4. **Reciprocal Rank Fusion (RRF)**：统一融合三路排序，返回每条证据的来源、RRF 得分与命中通道。
- **可选知识图谱增强（Neo4j）**：
  - 单次 LLM 调用按 chunk 并发抽取实体与关系，批量 `UNWIND` 写入 Neo4j；
  - 查询开启 `use_graph=true` 时，在生成答案前自动检索当前租户图谱上下文并注入 Prompt。
- **多租户与安全**：
  - PyJWT HS256 认证 + bcrypt 密码哈希 + SQLite WAL 模式存储；
  - 文件系统语料（`tenant_data/<tenant_id>/`）与 Neo4j 图谱节点/关系均按 `tenant_id` 严格隔离；
  - HMAC-SHA256 完整性校验 + 原子写入保护 Pickle 与 FAISS 索引文件；
  - 可选 `slowapi` 速率限制。
- **高性能增量构建与缓存**：
  - 增量上传仅对新增文档并发生成 Q2Q 问题并仅向量化新增部分，直接 `index.add()` 追加写入；
  - 基于文件 `mtime/size` 校验的按租户内存 LRU 缓存 + 租户级并发锁；
  - 异步接口后台线程池卸载重计算，不阻塞事件循环。
- **内置 Web 控制台（`/`）**：
  - 零构建、零外部 CDN 依赖；支持暗色/亮色主题切换、智能问答（含证据卡片与命中通道）、拖拽上传与语料管理、交互式 SVG 图谱探索、实时指标与租户成员管理。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

在项目根目录创建 `.env`：

```ini
# JWT 签名密钥（生产环境务必配置 >= 32 字节随机串）
AUTH_SECRET_KEY=replace-with-a-strong-32-byte-secret
PICKLE_HMAC_SECRET=replace-with-a-strong-hmac-secret

# Azure OpenAI 配置
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-api-key>
AZURE_OPENAI_API_VERSION=2024-10-21
DEPLOYMENT_NAME=<your-chat-deployment>
AZURE_OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# 可选：Neo4j 知识图谱配置
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password
```

### 3. 启动服务

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

启动后访问：
- **Web 控制台**：`http://localhost:8000/`
- **OpenAPI / Swagger**：`http://localhost:8000/docs`
- **Prometheus 指标**：`http://localhost:8000/metrics`

## 主要 API 端点

| 分类 | 方法 & 路径 | 说明 |
| --- | --- | --- |
| Web UI | `GET /` | 内置 Web 控制台 |
| 认证/租户 | `POST /api/auth/register` | 注册新用户并创建独立租户 |
| 认证/租户 | `POST /api/auth/token` | OAuth2 密码登录获取 JWT |
| 认证/租户 | `GET /api/me` | 获取当前用户信息 |
| 认证/租户 | `GET / POST /api/tenant/users` | 查看 / 添加当前租户成员 |
| 知识库 | `POST /api/build` | 上传 `.txt/.md/.pdf/.csv` 并构建/增量更新向量与 BM25 索引 |
| 知识库 | `GET /api/corpus/stats` | 查看当前租户语料库文件与分块统计 |
| 知识库 | `GET /api/questions` | 获取预生成的推荐问题 |
| 知识库 | `DELETE /api/corpus` | 清空当前租户语料与缓存 |
| 知识库 | `GET /api/consistency` | 校验当前租户 FAISS / Pickle 数据一致性 |
| 问答 | `POST /api/query` | 混合检索问答（`use_bm25`, `use_graph`, `top_k`） |
| 知识图谱 | `POST /graph/build`, `POST /graph/build-file` | 从文本或文件抽取实体关系写入当前租户图谱 |
| 知识图谱 | `GET /graph/search`, `/graph/entity/{name}/relations`, `/graph/entity/{name}/neighbors`, `/graph/path`, `/graph/stats` | 租户隔离的图谱检索、邻居展开、最短路径与统计 |
| 监控 | `GET /api/health`, `GET /api/metrics`, `GET /metrics` | 健康检查与 JSON / Prometheus 指标 |

## 运行测试

```bash
pytest -v
```
