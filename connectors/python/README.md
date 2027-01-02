# BY_RAG Connector SDK · Python 3.10+

[文档与发布时间线](../../docs/DOCUMENT_VERSIONS.md) · [SDK 源码](byrag_connector.py) · [Graph 和挂载目录适配器](byrag_sources.py) · [契约测试](test_connectors.py)

适配器在客户网络中运行。BY_RAG 只接收文件、来源标识与已经映射的有效权限。SDK 无第三方运行时依赖。当前两个适配器都是**单个已绑定读者的试点实现**。它们逐文件验证读取成功，绝不从采集账号推断其他用户也可读。没有实现一份企业应用令牌下完整还原全公司 ACL、实时回源或源系统写回。

## 安装和身份

```sh
python3 -m pip install ./connectors/python
python3 -B -m unittest discover -s connectors/python
byrag-sync --help
```

以受信运行器注入 `BYRAG_URL` 和 `BYRAG_TOKEN`。只允许 HTTPS 或本机开发 HTTP。每个运行器使用独立、稳定的管理身份。`--reader` 是已核验的 BY_RAG 同库账号，投影登录需使用实际解析后的用户名。由企业管理员校验源主体与 BY_RAG 用户的对应关系，禁止终端用户自行任意指定映射。所用凭证不得写入配置仓库或任务日志。一个 `--origin` 唯一对应来源根、账号和读者绑定，不能在不同任务间复用。不同读者独立采集会产生不同副本。大规模多用户请由自定义适配器提交同一对象的完整有效 ACL。

## Microsoft Graph

支持 SharePoint Online 文档库及 OneDrive for Business 的 drive 文件夹。由企业身份代理取得受委托的 `GRAPH_TOKEN`，可读取 `/me`、指定文件夹及正文。传入真实的 Entra 主体对象 ID 供核对。应用令牌不能替代用户委托。默认预览也会读取源文件，不会写 BY_RAG。

```sh
byrag-sync --origin hr-sp-alice --reader alice graph --drive "$DRIVE_ID" --folder "$FOLDER_ID" --subject "$ENTRA_OBJECT_ID"
byrag-sync --origin hr-sp-alice --reader alice --apply graph --drive "$DRIVE_ID" --folder "$FOLDER_ID" --subject "$ENTRA_OBJECT_ID"
```

遍历 [children](https://learn.microsoft.com/en-us/graph/api/driveitem-list-children?view=graph-rest-1.0) 与分页，使用 drive ID 加 item ID 标识对象，跳过跨库快捷方式。以当前用户读取 [content](https://learn.microsoft.com/en-us/graph/api/driveitem-get-content?view=graph-rest-1.0)，下载重定向不转发授权头，检查 eTag 防止读到交叉版本。仅预览、禁止下载的文件不会据此授权。Graph 的 [permissions](https://learn.microsoft.com/en-us/graph/api/driveitem-list-permissions?view=graph-rest-1.0) 对非所有者可能只返回适用于自己的条目，[SharePoint 文档库也不返回 inheritedFrom](https://learn.microsoft.com/en-us/graph/api/resources/permission?view=graph-rest-1.0)。适配器不把这些信息当作完整读者表。令牌刷新、租户审批和采集调度由部署方负责。当前只使用公有云 Graph 端点。

## 文件服务器与 SMB

使用真实用户会话挂载 SMB 共享或打开 Windows UNC 目录。由系统负责 SMB 认证，命令不接收 SMB 密码。

```sh
byrag-sync --origin team-smb-alice --reader alice --apply smb --root /mnt/team --account "$(whoami)"
```

Windows 上可使用 `--root '\\server\share\policies'`，`--account` 取当前 `whoami` 返回的域账号。运行器检查操作系统主体并实际打开文件。**操作系统用户名无法证明挂载使用的远端身份**，上线前必须在同一会话验证共享确实使用该用户凭证。不得使用管理员代挂、共享服务账号或映射到其他账号的缓存会话为员工授权。此适配器不枚举 NTFS DACL、AD 嵌套组或共享级权限表。只支持提供稳定文件 ID 的单一卷或挂载。跳过符号链接、重解析点及隐藏路径。改名保留文件 ID，跨卷移动、复制替换和不稳定 inode 可能成为新对象。源目录应由受信管理员控制。

## 自定义连接器

```python
from byrag_connector import Connector, Item

client = Connector("reviewed-archive")
# 每次传入该来源的完整枚举，读取人须使用经过校验的稳定账号映射
objects = [Item("item-425", "policy.md", b"Release policy", ("alice",))]
print(client.reconcile(objects))  # preview
print(client.reconcile(objects, apply=True, lease=300))
```

在空测试来源运行。`reconcile` 只适合完整枚举。不要把分页片段或增量事件当成全量清单。单来源只跑一个写入者。同步先查属于当前持有者的版本清单，新增和变更只创建候选，人工另行发布。提交成功后再使用相同主体在控制台检查版本。已绑定来源只允许在有效 ACL 的内容指纹与已发布修订一致时读取。正文变更先暂停旧授权，待新内容核对发布。没有自动回滚权限。枚举成功后对消失的对象发送拒绝快照。网络中断不推断整库删除，已完成的操作保留，未完成部分等下次对账。重新扫描会读取完整文件；哈希相同省略重复索引，仍刷新权限。

### 独立权限事件

```python
import time
from byrag_connector import Connector, request

client = Connector("reviewed-archive")
rows = request("/api/documents")["revisions"]
doc = next(r for r in rows if r["origin"] == client.origin and r["object_key"] == "item-425")
expires = int(time.time() * 1000) + 300_000
client.group("finance", 1, expires, ["alice", "bob"])
client.policy("item-425", doc["document_id"], doc["acl_seq"] + 1, expires,
              complete=True, groups=["finance"], denied_users=["bob"],
              inherited_from="folder-7", digest=doc["sha256"])
client.group("finance", 2, expires, ["bob"])  # remove alice without reindexing
```

- `POST /api/documents/acl` 使用对象独立的递增 `seq`，`POST /api/documents/groups` 使用各组独立的递增 `seq`。示例序号仅适用于新建组。生产中由连接器持久化来源水位并按源事件顺序分配。旧序号返回 409，不能给迟到的旧事件重编号后重投。
- 两者都提交完整快照。先把 SID、Entra 对象或组成员映射成稳定主体，展开嵌套组和继承规则。`inherited_from` 用于追踪来源。父目录变化需重算子对象。无法还原时发 `complete=false`，新快照将阻止访问。用户与组拒绝优先，缺组或过期均拒绝。
- 内置适配器将授权范围收窄到一个确认可读的主体。每次完整扫描对账，默认租期 300 秒，命令允许 1 至 3600 秒。收到变更后下一次检索和引用回查使用新状态。源修改到通知到达之间仍有窗口。租期必须短于允许的撤权时限，调度周期加扫描耗时应短于租期。要求逐次回源的资料请勿接入此快照模式。
- 权限版本独立于正文，离组无需重新生成向量。`complete` 由可信连接器声明，BY_RAG 无法独立证明映射正确。管理员必须验证 A 可读、B 不可读、移除 A 后旧引用失效、过期和重复消息拒绝。SDK 不负责推断上游许可、替客户授权或发布文档。
- 当前适配器仅做离线契约与本地集成验证。真实 Graph 租户、Windows 域与 SMB 服务端需用客户测试环境单独验收。S3 和 Azure Blob/ADLS 尚未实现。
