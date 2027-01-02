# 受控文档、修订和业务生效

[连接器 SDK 和首批适配器](../connectors/python/README.md) · [账户与租户边界](ENTERPRISE_ACCOUNT_INTEGRATION.zh-CN.md)

## 先选对入口

| 入口 | 文档身份与读取范围 | 何时可检索 |
|---|---|---|
| 控制台普通上传、`POST /api/documents/stage` | 服务端产生固定 `document_id`。同名可独立存在。手工文档初始仅创建者可读，所有者可设置同库读者 | 索引成功只创建候选。必须选择版本、范围、时间并明确发布 |
| SDK 的来源对象 | 连接器持有者、来源命名空间和稳定对象键关联文档。外部读者由权限快照控制 | 已发布且符合当前授权。没有有效快照时无人可查 |
| 兼容共享库 `/api/build`、`/api/build/upload`、`/api/jobs/build`、URL 导入 | 原有库内源键。全库可见，普通检索仅使用当前内容。不要导入受限资料 | 直接发布。文件和 JSON 同一源键、不同内容必须带预期版本。无此保护的老客户端会收到 409 |

受控文档与共享库在同一租户内分别存储。旧库升级不会自动认定历史哈希后缀文件属于同一文档，也不会自动加上文件权限。先对账并移出不应共享的副本，避免受控副本已撤权、共享副本仍能被找到。

## 控制台演练

1. 拖入两份 `policy.txt`，填写变更说明，点“提交候选版本”。未发布时测试问题不应返回它们。逐一核对正文、身份和读者。
2. 填写发布依据，选择 `global` 或业务范围代码，按需填写本地起止时间。逐个点击“发布”并确认。两份同名资料有不同 ID，不能互相覆盖。
3. 从其中一份点“提交修订”，选取 `policy-v2.txt`，提交候选。改名后仍保留原文档 ID。选择发布范围，在确认前检查基线和时间。
4. 下图第一行 v2 与第二行 v1 的 ID 前缀相同，第三行属于另一个文档。回滚时点历史记录的“回滚到此版”，填写原因并确认。发布状态与可读性分别判断，外部撤权不会删除发布记录。

[![同名文件、当前修订和可回滚的历史](assets/revision-history.png)](assets/revision-history.png)

## 状态与冲突规则

- `revision_id` 标识不可变候选，记录 `parent`、`author`、`sha256`、`note`、提交时间、展示名与序号。序号表示入库顺序。禁止仅依据上传时间、路径、语义相似度或哈希决定谁替代谁。仅保存分块快照，原始二进制的归档需由来源系统负责。
- `release_id` 是每一次发布动作的 ID。同一修订被回滚恢复时会生成新的发布记录，保留操作者与批准依据。所有者可以提交和发布，尚无强制双人审批。
- 同一文档、同一范围的时间线按开始时刻追加。区间左闭右开，结束取显式截止和下一次发布开始中的较早者。下一版未来生效时当前版继续可查。已排期的下一版不能被插队，当前接口不支持删除排期或回填过去。截止后不自动复活旧版。
- 写入需提交该范围最后一条发布记录的 `expected_release_id`，包括已排期的记录。首次传 null。过期基线、并发写入旧令牌、重复开始时刻、分叉替换会拒绝。收到 409 后重新查看时间线和正文，不能自动换新令牌重试。回滚目标须在该范围曾发布。
- 查询默认当前 UTC 时刻与 `global`。请求头 `X-Business-Scope: eu` 选择业务范围，精确范围当前有效版优先于同一文档的 global 版。范围用于选择业务规则，不能授予读权限。`X-As-Of-Ms` 可指定过去的 Unix 毫秒时点，仍使用**现在**的访问权限。兼容共享库只提供当前版，不能用此请求重建过去整个库。
- `/api/retrieve`、`/api/query` 与流式问答共享选版。结果带 `document_id`、`document_revision`、`document_version`、`publication` 与 `passage_revision`。同一范围的有效版冲突返回错误。检索期间可见版本集合切换时丢弃并重试一次，持续变化则拒绝。不同文档可能各有依据，检索按相关性和 top_k 返回，不能保证穷尽矛盾条款。执行高风险操作前应按适用制度清单补查并核验批准条件。
- `POST /api/passage` 传原始 `id` 和 `passage_revision`，携带相同的范围与时点。权限撤销后旧引用不能重新取回正文。已送达客户端的内容无法追收。

## API 操作

用测试账号的 `BYRAG_TOKEN` 与服务根地址 `BYRAG_URL`。以下命令用 jq 提取服务端 ID。表单中的 `d1.txt` 仅为当批唯一的传输键。

```sh
auth="Authorization: Bearer $BYRAG_TOKEN"
candidate=$(curl -fsS "$BYRAG_URL/api/documents/stage" -H "$auth" \
  -F 'files=@policy.txt;filename=d1.txt' \
  -F 'display_names={"d1.txt":"制度.txt"}' \
  -F 'submissions={"d1.txt":{"note":"试行稿","client_key":"manual-001"}}' \
  -F 'generate_questions=false' | jq -ce '.candidates[0]')
curl -fsS "$BYRAG_URL/api/documents" -H "$auth"
curl -fsS "$BYRAG_URL/api/documents?revision_id=$(echo "$candidate" | jq -r .revision_id)" -H "$auth"
```

`client_key` 为创建者范围内的可选防重复键。网络中断后先读清单核对。更新时在对应 submission 中传 `document_id` 与 `base_revision`。检查候选后，首次发布到默认范围。

```sh
echo "$candidate" | jq '{document_id,revision_id,scope:"global",reason:"已核对批准单",expected_release_id:null}' |
  curl -fsS "$BYRAG_URL/api/documents/publish" -H "$auth" -H 'Content-Type: application/json' --data-binary @-
```

可附加 `starts_ms` 和 `ends_ms`。`GET /api/documents` 返回持有者的修订与发布记录，展示前应按文档和范围分组。持有者可预览手工文档的候选正文。受外部 ACL 管理的来源禁止通过这个管理预览路径读取，需回原系统审核。`POST /api/documents/readers` 接受 `document_id`、`expected_seq` 和 `readers` 的完整同库用户名数组。预期序号取自 `acl_seq`，清空读者后仅持有者可读。请使用稳定且不复用的用户名。同步外部 ACL 另见 SDK。

### 本地可信目录导入

```sh
python3 scripts/import_folder.py ./policies --source finance
python3 scripts/import_folder.py ./policies --source finance --apply
python3 scripts/import_folder.py ./policies --source finance --plan review.json
# 在源端核对变化，移除不批准的条目，将清单保存在扫描目录外
python3 scripts/import_folder.py ./policies --source finance --apply --approve review.json
```

默认只预览。按来源与相对路径生成防重复键，跳过隐藏文件和符号链接。每批最多 10 文件、合计 30 MiB，服务端可设置更低上限。变化须核对基线和送审字节，两者任一变化均需重审。未批准项保留并报告非零退出码，其他批次可能已完成。脚本只提交私有候选，不自动发布、迁移、删除或同步文件权限。移动文件视为新来源。需要跟随文件权限请使用 SDK 适配器。

### 共享库兼容与升级

`GET /api/corpus/versions?source=notes.md` 列出共享版本，附加 `&version=1` 显式查分块快照。未迁移文档以旧内容作为首版，首次替换时归档。新内容必须携带 `expected_revisions` 的源键到当前 `revision` 映射。JSON 传对象，multipart 传 JSON 字符串。相同字节重传报告 `skipped_files`。同一批重复传输键为 422。URL 路径无法附带修订令牌时请改用条件更新。所有历史都沿用全库读取范围。

停写并清空旧 worker 队列，备份租户目录、向量及图谱，API 与 worker 一起升级。共享库仍使用 Qdrant，旧向量清理失败时通过本地生效记录验证命中。索引、磁盘与远端之间没有分布式事务，中断后核对清单和索引。数据库升级是增量建表。降级需恢复整套备份，旧程序无法执行新发布规则。清库也会删除历史，发布日志没有独立合规留存。

### 性能与安全边界

受控候选在租户 SQLite 中保存分块、FTS5、正文向量与可选问题向量。按权限与时间线选出可见修订后才做向量比较、关键词匹配和融合。它们不写入共享图谱、问题建议或公共向量集合。存在受控文档时禁用答案缓存，避免共享答案穿透读者权限。受控向量采用精确扫描，成本随可见分块数增长。该实现需要用客户库规模验证吞吐和时延，不能套用共享 Qdrant 的性能数据。入库前须批准 Embedding、Q2Q、重排与问答服务的数据处理范围。
