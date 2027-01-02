# 企业导入、版本与权限边界

[产品指南](PRODUCT_GUIDE.zh-CN.md) · [身份与租户映射](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md) · [事实 Schema](FACT_SCHEMA.zh-CN.md)

## 上线前的三个问题

1. **谁有权看这批材料？** 当前按身份解析到语料库。共享库内没有自动继承源文件逐份读权限的保障。先按读者集合分库，确保所有读者本来就能读该库所有文件。无法分库时暂缓导入受限数据。
2. **哪一份是正式依据？** 记录库、来源标识、发布人和适用范围。文件名、上传时间、内容相似度均不能决定版本关系。当前仍在旧版部署时，禁止自动覆盖同名资料。用独立测试库做预演。
3. **如何证明导入成功？** 保存批次与输入清单，比对成功数、跳过项、失败项、分块、问题、索引状态，再用典型问题回查原文。只看到 HTTP 200、任务已入队或终态 completed 都不够。

## 先确认部署版本

[代码 PR #21](https://github.com/hellangleZ/BY_RAG_V2/pull/21) 引入受控文档、权限同步和 Python SDK。可先读[固定版本的发布操作手册](https://github.com/hellangleZ/BY_RAG_V2/blob/48773255a40281712d2a1daea885cc9dd99b9440/docs/DOCUMENT_VERSIONS.md)与[连接器安装、权限事件和测试](https://github.com/hellangleZ/BY_RAG_V2/blob/48773255a40281712d2a1daea885cc9dd99b9440/connectors/python/README.md)。下表区分兼容入口与这次新增的受控入口。部署旧镜像时不会获得新保障。

| 新入口 | 用途 | 如何验收 |
|---|---|---|
| 控制台普通上传或 `POST /api/documents/stage` | 同名可独立，指定 ID 和基线才提交修订 | 候选有指纹、有变更说明，但不可检索 |
| `GET /api/documents` 和 `POST /api/documents/publish` | 核对版本，在指定业务范围发布或回滚 | 现在可见 v2，明天生效的 v3 不会提前替换。过期发布令牌被拒绝 |
| `POST /api/documents/readers` | 手工文档所有者维护同库读者 | 移除 B 后，旧引用也不再可读 |
| `POST /api/documents/acl` 和 `/api/documents/groups` | 来源适配器分别同步对象授权与组成员 | 不更新文件即可撤组，缺失、过期或明确不完整的快照不能授权 |
| `byrag-sync` | Microsoft Graph 委托用户、SMB 挂载用户试点 | 实际用户能读取才建立短期授权，文件消失时对账撤权。尚未用生产租户或 Windows 域验证 |

受控文档向量在授权范围内精确扫描，不投到旧共享图谱或公共问题建议。共享入口继续使用 Qdrant。迁移前核对共享副本和历史记录，给一个副本加权限不会改变其他副本。

## 兼容共享入口与旧版操作

| 入口 | 适用场景 | 操作要点 |
|---|---|---|
| 控制台多选或拖入 | 人工整理少量文件 | 核对队列数量与格式。旧版 UI 同批重名可能漏选，API 同批重名会拒绝。先显式分配唯一标识 |
| `POST /api/build` JSON | 系统已有干净文本 | documents 一次传多条，默认关闭生成问题。旧版同名会替换，更新前备份 |
| `POST /api/build` multipart | TXT、Markdown、PDF、DOCX、CSV | 重复 files 字段。旧版跨批可能为同名变更生成哈希后缀，导致两份同时可检索。不要把这种行为当成版本管理 |
| `POST /api/jobs/build` | 较长批次、可选后续构图 | 保留 job_id，跟踪 `GET /api/jobs/{job_id}`，检查向量与图谱子任务、失败和部分成功。重试前先对账 |
| `POST /api/build-url` | 导入一份允许访问的公开页面 | 不能代替带用户授权的内网爬取、目录监听或变更订阅 |

旧版服务不会识别全部新字段。升级时同时更新 API 与 worker，隔离旧队列并备份数据库及原始文件。

### 最小验证

创建空测试租户并在受信环境设置 `BYRAG_URL` 和 `BYRAG_TOKEN`。需要 Embedding 与 Qdrant，即使启用 BM25 也要满足入库依赖。将以下代码保存为 `verify.py` 并运行 `python3 verify.py`。示例向测试库写入两份文件。

```python
import json
import os
import urllib.request

def post(path, body):
    req = urllib.request.Request(
        os.environ["BYRAG_URL"].rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + os.environ["BYRAG_TOKEN"]},
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)

result = post("/api/build", {
    "documents": [
        {"name": "release-policy.md", "text": "EastCluster 每周五冻结发布。例外须由当班负责人审批。"},
        {"name": "services.md", "text": "OrcaPay 部署在 EastCluster。"}
    ],
    "generate_questions": False, "use_bm25": True
})
print(result["detail"]["new_files_processed_count"], result["detail"]["skipped_files"])
hits = post("/api/retrieve", {
    "question": "EastCluster 周五冻结发布", "auto_route": False,
    "use_bm25": True, "use_graph": False, "use_rerank": False, "top_k": 5
})
print(hits["evidence_status"], hits["channels_used"], hits["channel_errors"])
for h in hits["source_documents"]:
    doc = post("/api/passage", {"id": h["id"], "passage_revision": h["passage_revision"]})
    print(h["document_id"], h["passage_revision"][:12], doc["text"])
```

空库首批应新增两份。重复相同请求查看跳过项。首轮至少核对冻结条款与审批条件。若希望测试 Q2Q，在另一个空库配置模型、开启生成后重复。multipart 默认请求 Q2Q。没有生成任何问题时可能返回 HTTP 200 且新增数为零，先检查模型和内容，无需反复上传。

### 目录和队列运行约定

来源管理者维护目录白名单和稳定来源编号。先预览、分批提交，再用只读查询对账。短暂断网或队列繁忙可退避重试，输入非法时修复原文件，版本冲突时必须重新审阅。不能把一次空扫描认作源端删除。重命名、移动、恢复备份与目录挂载失败都需单独处理。

## 版本设计与冲突判定

```mermaid
flowchart TD
    A[收到文件] --> B{明确指向已存在的文档吗}
    B -->|没有| C[独立新文档 ID]
    B -->|有| D{原版和送审内容是否匹配}
    D -->|已被他人更新| E[拒绝并展示差异]
    D -->|相同内容| F[记录重复提交]
    D -->|确认修订| G[准备索引]
    C --> G
    G -->|准备失败| H[保留原有生效状态]
    G -->|发布成功| I[检索当前版，历史另查]
```

- **文件名是展示信息**。法务与人事可以各有一份 `制度.pdf`。即使字节相同也可能有不同读者、所有者和保留期。重复检测只能在明确的文档身份内决定是否省略一次写入。
- **发布顺序与业务时效分开**。v3 可能是恢复 v1 的内容，也可能下月才生效。PR #21 按文档和范围记录起止时刻。用 `X-Business-Scope` 选择业务范围，指定范围的有效版优先于该文档的 global 版。`X-As-Of-Ms` 可回查历史时点，访问权限仍按现在计算。范围不能替代授权。双人审批与法规适用性的判断仍由企业负责。禁止按最后修改时间推断批准。
- **一次检索只使用一致的版本集合**。检索期间切换要重新获取候选。已撤销的引用不能自动转指新版。若两个独立来源说法不同，应逐条显示原文和适用条件。项目例外是否高于总部通则取决于授权和生效范围，向量分数只衡量相关性。
- **业务冲突示例**。总部规定观察 30 分钟，项目记录写 15 分钟。先核对例外批准人、服务、地区、有效期。证据不足时应告知两份材料各写了什么并暂停缩短观察期。不能简单平均成 22.5 分钟。历史查询必须显式发起并仍受当前访问权限约束。

## 连接器与源权限继承

### 首批适配器的保证

Microsoft Graph 适配器校验委托用户的 `/me`，按 drive 与 item 识别来源，遍历分页并读取正文，核对 eTag。只有被绑定的用户实际能下载，才为该用户建立短期读权。[权限枚举](https://learn.microsoft.com/en-us/graph/api/driveitem-list-permissions?view=graph-rest-1.0)会受查询者身份限制，[SharePoint 文档库不能依赖 inheritedFrom](https://learn.microsoft.com/en-us/graph/api/resources/permission?view=graph-rest-1.0)。不能从一个服务账号的可见列表推导全体员工权限。

文件服务器适配器以挂载会话打开允许目录中的文件，使用稳定的文件 ID。先验证当前操作系统身份与实际 SMB 连接会话确属同一个人。管理员代挂的共享不能代表普通员工。两种适配器都按完整扫描对账，默认租期 300 秒。源端变化到下次同步之间存在窗口，不能满足逐请求实时验权要求。

### 企业扩展方式

官方适配器与自建适配器使用同一权限接口。SDK 运行在客户网络中，企业管理身份映射和秘密。适配器提交来源对象、受控候选和有效权限快照。需要支持 Box 时可用[文件协作者](https://developer.box.com/reference/get-files-id-collaborations/)、[文件夹协作者](https://developer.box.com/reference/get-folders-id-collaborations/)和[组成员](https://developer.box.com/reference/get-groups-id-memberships/)作为输入，仍须考虑共享链接和组织限制。Box 暂无内置适配器。

下表列出完整集成的设计目标。S3 和 Azure Storage 留到第二批，首批适配器也尚未实现企业全量权限展开或逐次回源。



独立部署也应支持原生文档授权。以企业身份的发行方和稳定主体 ID 作为用户键，外部组映射到库内组。租户、空间、文档读权限同时成立才允许返回。手工创建时显式选读者，未分配时仅创建者和授权管理者可见。外部来源以源系统为权限上限，本地只能收紧。服务账号能抓取文件不代表任意员工有权检索。

| 来源 | 标识与增量 | 权限判断 |
|---|---|---|
| 本地目录或文件共享 | 受控客户端读取允许目录，优先卷与文件 ID，路径仅作线索。变更通知配周期扫描 | POSIX 用户、组和 ACL，或 NTFS 有效权限含继承与拒绝项。身份不能映射时隔离 |
| S3 | 账号、桶和对象键，启用 VersionId 时记录它。事件去重后对账当前对象，ETag 不能当通用内容哈希 | 以请求者映射的角色及会话验证 GetObject，考虑桶策略、显式拒绝及 KMS。只复制对象 ACL 会漏掉限制 |
| Azure Blob 或 ADLS Gen2 | 账户、容器、对象标识与版本或 ETag。变更流配周期对账 | 按 Entra 主体、数据平面 RBAC、适用的路径 ACL 与目录遍历权限验证 |
| SharePoint 或 OneDrive | site、drive、item ID，跟踪 delta 游标、移动、删除和权限变化 | 同步用户组、继承中断与共享链接。敏感结果用用户委托身份回源验证实际可读性 |

### 以 A 可读、B 不可读为验收标准

1. 采集内容修订与独立的权限修订。即使 SHA-256 没变，权限变动仍需更新。来源连接失败、权限过期或主体无法确认时默认拒绝。
2. 在 Qdrant 正文与问题向量、SQL 全文检索和图谱扩展**进入候选前**限制授权集合。Q2Q 问题也可能泄露合同细节，共享关系只使用可见来源。禁止将未授权文本发给外部重排或生成模型。
3. 引用、历史、预览、原件、任务日志、建议问题与统计都要复核。缓存键包含主体授权范围、权限修订和内容发布版本。派生到 AMF 的摘要或事实保留来源，撤权时同步失效或重新验证。
4. A 先搜索并预热缓存。B 用同问、精确编号、图谱关系、引用 ID 和历史接口尝试，均不能看到标题或正文。移除 A 的组成员关系后，即使文件没有变化，A 也必须失去访问。模拟权限服务中断与延迟通知，记录最坏撤权延迟。
5. 删除应先撤销检索与访问，再异步清理副本、向量、问题、图谱来源和缓存。审计保留与法定留存需单独制定策略。普通目录导入工具不传播删除或撤权。适配器完整扫描后会撤销消失对象的读权，物理清理和跨系统留存另行管理。
