# BY_RAG 产品与操作指南

[首页](../README.zh-CN.md) · [批量入库与权限设计](ENTERPRISE_INGESTION.zh-CN.md) · [企业账户操作手册](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md) · [AMF](https://github.com/hellangleZ/Agent-MemoryForge)

## 为什么还需要一个检索服务

值班人员知道服务叫 OrcaPay，运维手册却按集群编排。关键问题有三个。如何跨过实体名称差异，如何跨过问法与正文的措辞差异，如何在时延预算内找到可复核的证据。BY_RAG 用本体、问题索引与按需路由分别处理。业务应用仍负责审批与执行。

```mermaid
flowchart TD
    A[原文分块] --> B[正文向量与关键词索引]
    A -->|可选| C[生成问题并关联原文]
    D[用户问题] --> E[查询向量]
    D --> F[Decision 选路]
    G[租户本体与图谱] -->|关系找到邻居名称| H[在语料中寻找相关段落]
    F --> H
    E --> B
    E --> C
    B --> I[RRF 按各通道名次融合]
    C --> I
    H --> I
    I --> J[可选重排]
    J --> K[返回原文、指纹和通道状态]
```

### Ontology 让关系有明确含义

先由业务负责人定义 `Service → DEPLOYED_IN → Cluster`。在 BY_RAG 保存实体类型、允许属性、关系方向和端点类型。图谱用来发现 EastCluster，证明冻结规则仍需手册。通过 `GET /graph/facts/schema` 读取已保存版本。AMF 审核后调用 `POST /graph/facts/publish`，撤回使用 `POST /graph/facts/retract`。若本体已变化，重新读规则并人工核对映射。严格事实发布与文档自动抽取的 `strict_mode` 是两条流程。详见[约束、失败处理与完整示例](FACT_SCHEMA.zh-CN.md)。

### Q2Q 改善问法不一致的召回

入库时从段落生成候选问题并存储问题向量和分块关联。提问时并行查正文与问题向量，按配置加入双语 BM25。RRF 按各路名次合并，避免直接比较不同打分尺度。重排只对已有候选重新排序。生成问题可能遗漏条件或引入假设，引用必须指向原段落。关闭生成问题后仍可检索正文。

验证时给同一组政策准备口语问法、精确代号、跨实体问题和无答案问题。分别在两个隔离库导入相同数据，一边开启 Q2Q，一边关闭。固定模型、切块和 top_k，记录正确段落进前五的比例、错误引用、入库成本和查询 p95。相关问题数量只衡量生成量。

### Decision 加速的是选路

开启自动路由且配置 Decision 后，远程通道选择与向量化并发执行。超过一秒转本地选择，向量化、检索、重排和生成仍各自花时间。若已知只搜故障编号，可以固定 `auto_route=false`、`use_bm25=true`、`use_graph=false`、`use_rerank=false`。这仍允许正文向量通道。检查 `route_source`、`graph_reason`、`timings_ms`、`channel_errors`，比较手动与自动的相同问题集。外部模型性能与缓存会影响结果，不能承诺固定加速比。

| 需求 | 入口 | 调用方要做的事 |
|---|---|---|
| 自带模型，需要证据 | `POST /api/retrieve` | 核对 `source_documents`、`evidence_status`、实际通道和错误。默认自动路由可能调用 Decision，不生成答案 |
| 需要生成与引用 | `POST /api/query` 或 `/api/query/stream` | 查看引用和可选的逐项 groundedness 核验。核验回答是否有依据，无法替业务签署审批 |
| 核对一次引用 | `POST /api/passage` | 传入原 `id` 与 `passage_revision`。找不到或内容变化时重新取证，不能偷偷换成新句子 |
| Agent 恢复工作 | AMF `/v1/memory/context` 或 MCP `context_pack` | 每轮选一个组合入口。记忆用于延续偏好与决定，文档用于核对规则。`byrag-mem` 记忆召回不走 Decision 或图谱 |

## 从空库到可以引用

这里展示原共享库的流程。部署 [PR #21](https://github.com/hellangleZ/BY_RAG_V2/pull/21) 后，普通文件上传默认先成为候选，需核对范围并另行发布，详见[新版截图与操作手册](https://github.com/hellangleZ/BY_RAG_V2/blob/48773255a40281712d2a1daea885cc9dd99b9440/docs/DOCUMENT_VERSIONS.md)。下方 JSON 示例用于可全库共享的资料。

在测试租户完成以下步骤。截图使用虚构账号与两份演示材料，点击打开原图。

1. **确认身份**。注册或登录后用 `GET /api/me` 核对实际租户。在系统管理区添加同一租户的测试成员。成员进入本库后可能看到库内全部资料。仅 A 可读的文件不要放到 A、B 共享库。

[![系统管理里的租户成员](assets/tenant-members.png)](assets/tenant-members.png)

2. **准备入库**。知识库可一次选择或拖入多个文件。核对文件数、切块大小、BM25 与任务模式。生产批处理适合队列，先看任务终态再核对索引。已有主线控制台截图展示提交前的选项。

[![一次选择两份 Markdown 并核对高级选项](assets/corpus-upload.png)](assets/corpus-upload.png)

3. **核对结果**。下图是通过 JSON 接口关闭 Q2Q 导入同样两份内容后的状态。2 个文件、2 个分块、0 个生成问题。若希望启用 Q2Q，还需验证问题数和通道。截图示例使用隔离 Qdrant 与测试向量服务，只验证流程。

[![索引后的文件名和各项计数](assets/corpus-index.png)](assets/corpus-index.png)

4. **回查**。按[导入示例](ENTERPRISE_INGESTION.zh-CN.md)请求 EastCluster，逐段用指纹核对。若只能找到部署关系，应回报“已知所属集群，未取得冻结条款”。外部通道超时与完整检索无命中分开处理。

## 接入企业账号时先画清映射

| 模式 | 鉴权与映射 | 常见误区 |
|---|---|---|
| 原生账号 | `POST /api/auth/register`、`POST /api/auth/token`，原生 JWT 对应内部租户 N | 相同显示名不能让外部用户自动进入 N |
| 可信服务投影 | `X-Byrag-Tenant-Key` 配合 `X-Tenant-Id`、`X-Workspace-Id`、`X-Actor-User-Id`。优先使用 `BYRAG_TENANT_SERVICE_KEYS` 逐租户授权 | 平台 `BYRAG_TENANT_PROJECTION_KEY` 跨租户，禁止交给浏览器。身份头必须由已认证的后端生成 |
| 外部 OIDC | `BYRAG_OIDC_PROVIDERS` 配置 issuer、audience、JWKS 和声明映射，核对租户、sub 与空间 | Bearer 鉴权失败不能指望再用投影头兜底。组成员关系不会自动变成文档 ACL |
| 绑定已有语料库 | 管理主密钥调用 `POST /api/tenant/bindings`，或库所有者发一次性邀请码 | 明确绑定会使外部租户的各空间共用已存在的 N，优先于默认隔离。绑定不迁移旧内容，解绑也不删除原库 |

`BYRAG_TENANT_WORKSPACE_ISOLATION=separate` 默认按外部租户和空间选库。`shared` 只按外部租户选库。上线前用两个组织各两个空间同名文档实测，分别检查原生令牌、投影头、OIDC 与显式绑定结果。停用投影用户后测试文档检索和 MCP。另查原生账号、IdP 以及独立 `byrag-mem` 服务钥匙。详见[映射顺序、邀请、停用与恢复](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)。
