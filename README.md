# BY_RAG_V2

多租户知识库问答服务。FastAPI 提供 Web 控制台、普通问答和 SSE 流式问答。文档与生成问题分别在 Qdrant 中检索，按倒数排名融合（RRF）合并候选。可选双语 BM25、精排、决策服务和 Neo4j 图谱。

## 在 WSL 或 Linux 启动

使用 Python 3.12。在项目目录执行以下命令。已有虚拟环境可以直接安装依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

1. 新部署为 `AUTH_SECRET_KEY` 和 `PICKLE_HMAC_SECRET` 分别生成不同的随机值，可各运行一次 `python -c "import secrets; print(secrets.token_urlsafe(48))"`。已有部署沿用原值，尤其需要保留签名密钥以便读取存量知识库。
2. 按下文在服务端 `.env` 或进程环境中设置生成模型、向量模型和 Qdrant 连接。进程环境优先。
3. 已有 Qdrant 服务可直接复用。新建本地服务可运行下面的 Docker 命令。Qdrant 是向量检索的必需服务。用命名卷保存数据。
4. 用一个 API 进程启动本地队列。访问 [控制台](http://127.0.0.1:8000/) 注册、上传文档并提问。接口参数见 [OpenAPI](http://127.0.0.1:8000/docs)。

```bash
docker run -d --name byrag-qdrant -p 127.0.0.1:6333:6333 \
  -v byrag_qdrant:/qdrant/storage qdrant/qdrant:v1.20.4
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

## 全站统一模型

只有服务端选择协议、地址、密钥和模型。API 和所有 worker 使用同一份配置，变更后一起重启。控制台「集群与监控」显示配置状态和模型名，不发起付费连通性探测。`/api/query` 和 `/api/query/stream` 收到 `model`、`provider` 或 `vectorizer_params` 等额外字段时返回 HTTP 422。前端可选择检索策略。

### 生成模型

问答、生成检索问题、图谱抽取、本体推荐和生成式实体判定共用 `LLM_PROVIDER`、`LLM_BASE_URL`、`LLM_API_KEY` 和 `LLM_MODEL`。三种协议均支持普通和流式文本输出。

| `LLM_PROVIDER` | 协议 | 默认根地址 | 操作路径 | 认证 |
| --- | --- | --- | --- | --- |
| `responses` | OpenAI Responses | `https://api.openai.com/v1` | `/responses` | Bearer |
| `chat` | Chat Completions | `https://api.openai.com/v1` | `/chat/completions` | Bearer |
| `claude` | Anthropic Messages | `https://api.anthropic.com/v1` | `/messages` | `x-api-key` 和 `anthropic-version` |

例如，使用一个支持 Claude Messages 的网关时，在服务端填写该网关的地址、密钥和真实模型 ID。

```dotenv
LLM_PROVIDER=claude
LLM_BASE_URL=https://gateway.example.com/v1
LLM_MODEL=<网关提供的模型 ID>
LLM_API_KEY=<网关密钥>
ANTHROPIC_VERSION=2023-06-01
```

- 官方服务可以留空 `LLM_BASE_URL`。自建网关建议填写包含版本的根地址。只写主机时自动添加 `/v1`，也可填完整操作 URL。切换服务时同步替换地址、密钥和模型名，避免沿用旧服务的配置。
- `openai_responses`、`openai_compatible` 和 `anthropic` 仍可用。未填写通用密钥时，OpenAI 读取 `OPENAI_API_KEY`，Claude 读取 `ANTHROPIC_API_KEY`。Claude 也支持 `ANTHROPIC_BASE_URL` 和 `ANTHROPIC_MODEL`。
- Responses 只在配置 `LLM_REASONING_EFFORT` 时传推理强度。Chat 可用 `LLM_CHAT_TOKEN_FIELD=max_completion_tokens` 切换令牌参数。上游不支持温度时设置 `LLM_SEND_TEMPERATURE=0`。`LLM_MIN_OUTPUT_TOKENS` 可调整请求的输出预算下限。
- 已有 Azure 部署使用 `LLM_PROVIDER=azure_openai`、`AZURE_OPENAI_ENDPOINT`、`AZURE_OPENAI_API_KEY`、`AZURE_OPENAI_API_VERSION`。生成部署名优先使用 `LLM_MODEL`，留空时读取 `DEPLOYMENT_NAME`。
- 只更换生成模型无需重建文档向量。原有检索问题会保留，新问题和新回答使用新模型。答案缓存按协议、模型、服务地址、知识库版本等区分。

### 向量和可选服务

| 用途 | 服务端配置 |
| --- | --- |
| Qdrant | `QDRANT_URL`、`QDRANT_COLLECTION_PREFIX`，按需设置 `QDRANT_API_KEY`。默认集合为 `byrag_documents` 和 `byrag_questions` |
| OpenAI 兼容向量服务 | `EMBEDDING_PROVIDER=openai_compatible`，填写 `EMBEDDING_BASE_URL`（含版本路径）、`EMBEDDING_MODEL` 和服务所需的 `EMBEDDING_API_KEY`。按模型要求设置 `EMBEDDING_QUERY_PREFIX` |
| Azure 向量服务 | `EMBEDDING_PROVIDER=azure_openai`，配置 Azure 连接和 `AZURE_OPENAI_EMBEDDING_MODEL` 部署名 |
| 本地向量模型 | `EMBEDDING_PROVIDER=local`，设置 `DEFAULT_LOCAL_MODEL_NAME`、`DEFAULT_LOCAL_DEVICE`，自行安装 `sentence-transformers` |
| 精排 | `RERANK_BASE_URL` 加 `/rerank`，可指定 `RERANK_MODEL`、`RERANK_API_KEY` |
| 路由、依据校验和实体判定 | `DECISION_API_URL` 为接收 `state` 和 `questions` 的完整决策地址，可指定 `DECISION_MODEL`、`DECISION_API_KEY` |
| Neo4j 图谱 | `NEO4J_URI`、`NEO4J_USER`、`NEO4J_PASSWORD` |

精排和决策地址留空即停用对应服务。已配置地址但未填写模型名时，使用该上游的默认模型。生成模型协议不会改变这些服务的接口。

### 切换模型与预检

`python check_models.py` 只输出模型配置状态和配置标识。`python check_models.py --probe` 会用合成问题调用普通生成、流式生成、JSON 输出和向量接口，报告各步骤耗时及向量维度，可能产生费用。遇到缺失配置或调用失败时退出码为 1。脚本不打印返回正文和密钥。

修改代码或环境变量后重启 API 和所有 worker。原来的 Uvicorn 进程可能继续使用旧模块，直到首次查询时才加载新检索函数。更新后用 `/api/health`、`/openapi.json` 和一次真实问答确认版本，再刷新浏览器。「集群与监控」对比 API 和 worker 的模型配置标识。标识不纳入密钥，不用于判断密钥是否有效。

### 依据核验与独立评估

回答按最终顺序用 `[1]`、`[2]` 引用分块，`[G]` 代表图谱。普通和流式接口返回每个候选的 `channel_ranks`、`retrieval_rank`、`final_rank`。启用决策服务且请求打开 `check_groundedness` 时，按语句检查所引用的资料，长文本分窗核验。`groundedness.checks` 包含正文位置、证据范围、结论和未检查原因。超过 `GROUNDING_MAX_CALLS` 的部分保留未核验标记。核验结论由配置的决策服务给出。

`rag_eval.py` 默认使用你指定的文件进行离线评估。下面的合成样例包含两道可回答的问题和一道应当拒答的问题。样例分数只用于核对计算方法。

```bash
python rag_eval.py --gold tests/fixtures/gold.jsonl --runs tests/fixtures/predictions.jsonl -k 2
```

- 标注文件每行提供 `id`、`question`、相关分块 ID 列表 `relevant`，按需提供 `refusal_markers` 和 `graph_relevant`。结果文件使用同一 `id`、`answer`、按顺序排列的 `source_documents`。`--runs` 可接多个 JSONL 文件。
- 报告含 Recall@K、nDCG@K、被引用分块命中标注的比例、引用覆盖率、拒答准确率、P95 延迟和失败率。拒答优先使用布尔标注 `refused`，其次匹配预设短语。`latency_ms`、`total_tokens`、`cost_usd` 仅统计已提供的值，同时返回样本数。
- 将 `--runs` 换为 `--tenant TENANT_ID` 时，对指定测试租户依次执行文档与问题向量、增加 BM25、再增加图谱的比较。使用与你的测试语料对应的标注。这会调用配置的服务，关闭查询结果缓存和精排。单独运行 `test_hybrid_search.py` 提供辅助的模型自评，分开统计查询失败和评分失败。相对提升仅比较两边都有有效分数的题目。

## 存量知识库与重建

新入库流程只向 Qdrant 写向量。租户目录保留原文、签名元数据、问答映射、可选 BM25 和本体。写入方按租户加锁，文档和问题向量都写完且数量核对成功后，原子替换 `corpus.pkl`。检索只读取该快照列出的批次。

- 已有签名元数据且 Qdrant 数据齐全时可直接读取。旧版未记录向量模型，数量一致无法证明向量空间一致。确认原向量模型与当前配置相同后再增量入库。仅有旧本地向量文件时需要重建。
- 检查会校验签名、问答映射和可见向量数量。出现警告或错误时退出码为 1。默认不写入数据、不调用模型。
- 执行重建前备份租户目录与 Qdrant，确认 `TENANT_DATA_ROOT`、签名密钥和向量配置。仅指定 `--apply` 会基于已验证的元数据重新向量化。增加 `--from-files` 会从留存文件重新解析并调用生成和向量模型，可能产生费用。签名错误先核实原密钥及源文件完整性。
- 更换向量模型、地址或前缀后，已记录配置的知识库会阻止混用。向量维度改变时使用新 `QDRANT_COLLECTION_PREFIX`，再逐租户重建。新旧批次可共存，重建不会自动清理旧批次。回退时恢复对应快照、集合及配置。

```bash
python reindex_qdrant.py
python reindex_qdrant.py --tenant TENANT_ID
# 确认备份、目标租户和调用成本后，按情况选择以下一种重建方式
python reindex_qdrant.py --tenant TENANT_ID --apply
python reindex_qdrant.py --tenant TENANT_ID --from-files --chunk-sizes 1000 --apply
```

### 增量上传与批次整理

未指定 `use_bm25` 时，新知识库默认启用 BM25，已有知识库沿用原设置。开启后只对新增分块分词，合并词频后重新计算全库权重。`corpus.pkl` 是签名清单，增量数据写入 `.corpus-segments/` 下的签名分段。达到 `CORPUS_COMPACT_AFTER` 指定的分段数量后，下次入库合并本地分段。备份与恢复需要同时包含清单、分段、原文和对应的 Qdrant 集合。知识库页面及 `GET /api/corpus/stats` 提供快照大小、构建耗时、活跃批次和未引用向量数。

```bash
# 只读预览
python corpus_maintenance.py --tenant TENANT_ID --compact
# 核对并备份后，复制已发布向量到新批次，核对数量，再发布清单
python corpus_maintenance.py --tenant TENANT_ID --compact --apply
# 至少间隔 24 小时，先看 eligible，再按需回收
python corpus_maintenance.py --tenant TENANT_ID
python corpus_maintenance.py --tenant TENANT_ID --apply
```

整理无需调用模型，需要预留一份活跃向量和元数据的空间。首次 `--apply` 会在签名台账中记录未引用批次和分段。后续 `--apply` 只清理达到保留期且仍未引用的项目。`--retention-hours` 默认 24，最短 1 小时，应长于最慢的在途读取。预览不会启动计时。若签名、配置标识或可见数量异常，先排查并修复再整理。

### 图谱来源、合并与撤销

每次图谱写入、合并、撤销、清空和按来源删除都在租户事务中更新图谱版本。查询缓存按该版本隔离。实体和关系保存来源、分块、抽取文本版本及本体依据。按来源删除只撤回该来源的证据。旧图谱中无法区分多来源的关系会阻止删除，返回 HTTP 409。先备份并从原文补充各来源证据。

`POST /graph/dedup/merge` 传 `preview=true` 可先查看属性冲突和关系变更。正式合并保留来源、原始属性、别名和最强关系置信度，返回 `undo_id`。用该标识调用 `POST /graph/dedup/undo` 可按倒序撤销最近 20 次连续合并。其他图谱写入会使撤销记录失效。最短路径返回真实起点、终点和遍历方向。

## 集群运行

多进程使用 `JOB_BACKEND=redis` 和统一的 `REDIS_URL`。API 与 worker 需要共享支持 Linux 文件锁和原子重命名的 `TENANT_DATA_ROOT`，所有 API 还需共享认证库。使用相同的签名密钥。容器内的 `127.0.0.1` 指向容器自身，模型网关地址需能从容器访问。

Compose 提供 Qdrant、Redis、Neo4j、API 和 worker。首次部署填写 `.env` 中的 Neo4j 密码和两项签名密钥。Compose 指向栈内数据库和独立命名卷。已有外部服务和数据时先核对地址和卷映射。

```bash
docker compose -f docker-compose.cluster.yml config -q
docker compose -f docker-compose.cluster.yml up -d --build --scale api=2 --scale worker=3
```

Compose 默认仅向本机映射数据库端口，API 和 worker 通过容器网络访问。API 和 worker 都要配置相同的 `AUTH_SECRET_KEY`、`PICKLE_HMAC_SECRET` 和 `NEO4J_PASSWORD`。已有 Neo4j 卷的口令需要在数据库内同步修改。更新 `.env` 不会修改已有数据库的登录口令。避免把 `docker compose config` 的展开结果发到日志或聊天中。

Redis 任务使用独立心跳、可续期的租约和结果确认。`JOB_LEASE_SECONDS`、`JOB_HEARTBEAT_TTL`、`JOB_MAX_ATTEMPTS` 默认分别为 60 秒、20 秒和 3 次。进程退出后其他节点可以接管。构建按文件内容去重，清库会让此前排队的上传失效。阶段状态包括 `retrying`、`partial_success` 和 `cancelled`。失败队列 `byrag:jobs:dead` 保留最近 500 个失败标识，终态详情保留 24 小时。选择 Redis 后服务不可用会明确报错。升级时先停止旧版消费进程，避免旧 worker 取走未确认任务。本地线程池的记录随进程退出而失效。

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
python -m pytest -q
# 可选，使用独立的 Qdrant 测试实例。测试创建并删除随机前缀的测试集合。
BYRAG_TEST_QDRANT_URL=http://127.0.0.1:16333 python -m pytest -q
```

默认测试使用隔离目录和模拟模型服务。真实集成用例仅在指定独立测试服务时运行。除了 `BYRAG_TEST_QDRANT_URL`，还支持 `BYRAG_TEST_REDIS_URL` 和成对的 `BYRAG_TEST_NEO4J_URI`、`BYRAG_TEST_NEO4J_PASSWORD`。不要指向正式服务。`test_hybrid_search.py` 作为单独脚本运行时会写入测试知识库并调用模型，需要专用的测试配置。
