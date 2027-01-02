# BY_RAG 本体、事实发布与可核验检索

BY_RAG 为租户管理语料、本体和检索能力。文本来自会话还是文件，对向量匹配和重排没有本质区别。差异出现在访问、更新和使用时。调用方需要知道某条结果是用户偏好、工作约定，还是可以引用的原文。AMF 在记忆路径上维护身份、范围、版本和遗忘。BY_RAG 在文档路径上返回真实片段和可复查的来源。

参见[产品流程](PRODUCT_GUIDE.zh-CN.md)和 [AMF 的事实审核与共享范围](https://github.com/hellangleZ/Agent-MemoryForge/blob/main/docs/AGENT_EVIDENCE.zh-CN.md)。

## 先定义允许说什么

本体是租户对业务概念和关系的定义。Schema 是写入时能执行的那部分约束。业务负责人确定概念含义与允许的陈述，租户维护者在 BY_RAG 保存版本，AMF 读取并映射。不同工作空间可向同一租户提交事实，必须先确认租户级可见性。

从一条能验证的业务问题开始。例如“OrcaPay 所在的集群周五冻结吗？”已知服务名，要经由部署关系找到集群，再查该集群的生效维护手册。只需要两种实体和一种有方向的关系。

在本体编辑器里先核对方向，再保存。若维护区只有草稿，发布方应等待审核人保存，避免用默认推断写入生产图。

[![本体编辑器中服务到集群的关系规则](assets/ontology-rules.png)](assets/ontology-rules.png)

| 要定义的内容 | 示例 | 约束 |
|---|---|---|
| 规范实体类型 | `Service`、`Cluster` | 同一租户内规范实体名是图节点的匹配键。两个系统若同名，先在业务上消歧 |
| 关系与方向 | `DEPLOYED_IN` | `source_types` 只允许 `Service`，`target_types` 只允许 `Cluster`。反向陈述不能直接写入 |
| 允许的属性 | `Service.owner_team`、`Cluster.region` | 事实入口只接受类型定义中列出的属性键。值为非空字符串，最多 512 字符，经过已有属性合理性校验 |
| 版本 | `production`、`1.0` | 可读版本供人识别。写入再用服务返回的 `schema_revision` 精确绑定本体内容 |
| 事实来源 | 工作空间里的 `entry_id` | 同一来源重试可合并。修订或撤回只移除该来源，其他独立来源可继续支撑同一关系 |

先评审正例、反例、同名实体和谁有权确认，再增加类型。`properties` 目前只描述属性名，不能声明必填、枚举、数值区间、关系基数或跨字段不变量。若业务依赖这些约束，需要在本体模型和写入校验中显式增加，不能把它们写在描述里就认为已经执行。模式合规也无法判断“OrcaPay 是否真的部署在 EastCluster”，事实真伪仍需来源与审批。

## 第一步，在 BY_RAG 保存本体

使用图谱控制台的本体编辑区，或以授权租户身份调用 `PUT /graph/ontology`。该接口保存整份本体。已有租户请先读 `GET /graph/ontology`，评估已有数据，合并变更后保存。下面是独立测试租户的最小示例。

```json
{
  "name": "production",
  "version": "1.0",
  "strict_mode": true,
  "entity_types": [
    {"name": "Service", "label": "服务", "properties": ["owner_team"]},
    {"name": "Cluster", "label": "集群", "properties": ["region"]}
  ],
  "relation_types": [
    {
      "name": "DEPLOYED_IN",
      "label": "部署于",
      "source_types": ["Service"],
      "target_types": ["Cluster"]
    }
  ]
}
```

`GET /graph/facts/schema` 返回当前租户已保存的规范类型、可发布关系和 `schema_revision`。只有明确声明两端约束的关系可用。没有保存本体、类型重名或关系指向不存在的类型时，先修订本体。默认展示的样例不能当作已保存的发布规则。手动选择并保存预设后同样需要检查其关系约束。

文档抽取仍按本体的 `strict_mode` 配置运行。**受控事实接口始终严格校验**，即便老租户的抽取设置较宽松。事实接口只接受规范名，拒绝别名自动猜测、未知字段、越界属性、未声明的实体或关系、自环、起止类型不符。名称或描述变化也可能令内容摘要变化，客户端应重新读取并审核映射。变更本体不会自动迁移历史事实。

## 第二步，校验后才发布

使用 AMF 控制台时，在项目记忆中保存 `relationship`，确认主体和客体后映射类型，再确认扩大可见范围。AMF 的 `POST /v1/memory/graph/publish` 默认只预检，显式 `confirm_tenant_share: true` 才请求落图。仅当前有效、无到期限制、含关系的项目语义事实可提交。个人偏好和对话摘要不会直接进入图谱。写入失败时 AMF 仍保留原记忆。

直接使用 BY_RAG 的投影服务需从服务端发送 `X-Byrag-Tenant-Key`、`X-Tenant-Id`、`X-Workspace-Id`，以及可选的 `X-Actor-User-Id`。这些请求沿用[租户投影认证](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)。密钥仅在受信服务端使用。读写均须指向同一个映射租户。

`POST /graph/facts/publish` 的预检示例如下。把 `schema_revision` 替换为上一步的原值。

```json
{
  "entry_id": "entry_01",
  "schema_revision": "<GET /graph/facts/schema 返回值>",
  "subject": {"name": "OrcaPay", "type": "Service"},
  "relation": "DEPLOYED_IN",
  "object": {"name": "EastCluster", "type": "Cluster"},
  "dry_run": true
}
```

1. `dry_run: true` 只核对身份和本体，不触碰 Neo4j。预检通过返回 `validated: true`、`published: false`。
2. 省略 `dry_run` 也只预检。获得批准后显式传 `dry_run: false`。提交时再次校验版本、已有节点的类型和同一来源的关系。在同一进程内，保存本体与发布在同一个租户锁下执行。图存储还要核对修订号。
3. 未知类型、方向错误、额外属性等通常返回 422。本体缺失、过期或现存类型冲突返回 409。发生冲突先重新核验，保留原始记忆。服务不可用时不要降级为无约束写入。
4. `POST /graph/facts/retract` 传 `{"entry_id":"entry_01"}` 和原来的租户、空间身份即可撤回。来源标识由外部租户、工作空间和记录 ID 派生。记录 ID 允许 1 至 128 位字母、数字、下划线或连字符。撤回无需旧版本本体仍然可用。

## 第三步，用图找原文

`POST /api/retrieve` 传 `{"question":"OrcaPay","use_graph":true,"auto_route":false,"use_bm25":true}`。在启用图的查询里，邻居实体名可补充一次限定租户的词法查询。最多使用 8 个新增名称。若 `manual.md` 中写有 `EastCluster freezes every Friday.`，可以返回该片段并标明 `matched_via` 包含 `graph`。图边自身不会变成文档片段。若没有支持的原文，调用方不可把发布的关系当成文档对自身的独立证明。

- `evidence_status` 区分 `complete`、`empty`、`partial`、`unavailable`。`channels_used` 与 `channel_errors` 用于区分真实空结果、部分成功、检索服务失败。
- 记录返回的 `id`、`document_id`、`chunk_index`（可空）和 `passage_revision`。`POST /api/passage` 传 `id` 与 `passage_revision`，按当前租户核对原文。找不到返回 404，内容变更返回 409。版本摘要不能还原已删除的原文。
- 仅检索个人记忆时，AMF 使用本地存储或 `byrag-mem`。即使配置了事实发布和文档图检索，也不会为了查个人记忆调用 Neo4j。

## 验证

```sh
cargo test --locked -p byrag-rag --test tenant_projection --test query
cargo test --locked -p byrag-memory --test retrieve
```

跨服务场景在 AMF 仓库的 `scripts/verify_memory_product.py`。它启动两个实际 Rust 服务和 AMF，模拟外部存储与模型网络接口。多实例同时变更本体、真实图数据库和模型质量另需在目标环境验证。
