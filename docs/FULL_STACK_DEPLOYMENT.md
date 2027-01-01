# BY_RAG + AMF 全栈部署指南（Rust 版）

[English](FULL_STACK_DEPLOYMENT.en.md) | **简体中文**

本文档对应 `docker-compose.full-stack.yml`，把 **BY_RAG（文档/图谱 RAG + 后台 worker + `byrag-mem` 记忆服务）+ AMF（统一网关 + 异步蒸馏 worker）+ Redis + Qdrant + Neo4j** 用一套编排管起来。

## 客户要准备什么（只有 3 步）

1. **两个仓库放同级目录**（客户机装有 Docker 24+、Docker Compose v2、`openssl`、`bash`）：
   ```bash
   git clone <BY_RAG_V2_REPO_URL>
   git clone <Agent-MemoryForge_REPO_URL>
   cd BY_RAG_V2
   ```
   如果两个仓库不在同级目录，在 `.env.full-stack` 里设置 `BYRAG_BUILD_DIR` 和 `AMF_BUILD_DIR` 的绝对路径即可。

2. **生成配置文件（密码全部自动生成，不用手编）**：
   ```bash
   ./scripts/init-full-stack-env.sh
   ```
   它会生成 `.env.full-stack`（权限 `600`），每个密钥都是独立随机值。
   打开 `.env.full-stack`，**你只需要改模型配置这几项**：
   - `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`（如 `openai_responses` 协议的模型网关）
   - `EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`（以及 `QDRANT_VECTOR_SIZE`，默认 `1024`）
   - 可选：`RERANK_BASE_URL`、`RERANK_API_KEY`、`RERANK_MODEL`、`DECISION_API_URL`、`DECISION_API_KEY`

3. **一条命令启动**：
   ```bash
   ./scripts/deploy-full-stack.sh up
   ```
   脚本会自动：校验 compose 配置 → 构建镜像 → 后台启动全部服务 → 等待健康检查 → **自动做一轮真实冒烟测试**（验证 `byrag-api` 健康、`byrag-mem` 鉴权拦截、`AMF -> byrag-mem` 写入+召回闭环），全过才打印 `Smoke checks PASSED.`。

常用维护命令：
```bash
./scripts/deploy-full-stack.sh status   # 查看容器状态
./scripts/deploy-full-stack.sh smoke    # 再跑一次跨服务冒烟测试
./scripts/deploy-full-stack.sh logs     # 查看日志
./scripts/deploy-full-stack.sh down     # 停止并移除容器（保留数据卷）
```

## 跨机部署（AMF 和 BY_RAG 不在同一台机器）

**推荐拆法**（最省事，只跨一条记忆链路）：
- **机器 A（BY_RAG 机）**：跑 `infra`（Redis/Qdrant/Neo4j）+ `byrag`（`byrag-api`、`byrag-worker`、`byrag-mem`）。
- **机器 B（AMF 机）**：只跑 `amf`（`amf-gateway`、`amf-distill-worker`）。

**机器 A 操作**：
```bash
./scripts/init-full-stack-env.sh
# 编辑 .env.full-stack 填模型配置；把 BIND_ADDR 和 INFRA_BIND_ADDR 改为机器 A 的内网 IP（如 192.168.1.20），
# 防火墙只放行机器 B 的内网 IP（切勿对公网开放 Redis/Qdrant/Neo4j 端口！）
./scripts/deploy-full-stack.sh up --roles infra,byrag
```

**机器 B 操作**：
```bash
# 把机器 A 的 .env.full-stack 原样复制一份到机器 B（保证密钥一致），然后改下面这几项指向机器 A：
#   BYRAG_MEM_URL=http://<机器A内网IP>:8010
#   REDIS_HOST=<机器A内网IP>
#   REDIS_PORT=6379
# 如果 BYRAG_REDIS_URL 用了容器名 redis，也改成机器 A 的内网 IP（或者不设 BYRAG_REDIS_URL，只设 REDIS_HOST）
./scripts/deploy-full-stack.sh up --roles amf
```

> **超时已经按跨机环境放宽**：最新 `main` 中 LLM 默认超时为 `1200s`（20 分钟），非 LLM 网络/检索默认超时已 ×3（AMF 融合上下文预算 `2700ms`、上限 `3000ms`，AMF 调 `byrag-mem` HTTP 超时 `7500ms`，`byrag-mem` 批量检索默认预算 `4500ms`、上限 `15000ms`）。跨机专网延迟在几十毫秒级即可稳定工作。

## 架构与存储边界（重要）

- **两套数据严格分卷**：
  - `byrag_shared_data`（`/shared`）：`byrag-rag` 的文档语料 `corpus.sqlite`（WAL）和 `auth.db`。`byrag-rag` 和 `byrag-worker` **必须共用这一份本地卷**（如果在两台机器上分别跑 `byrag-api` 和 `byrag-worker`，需要 `JOB_BACKEND=redis` 并让它们指向同一台机器上的存储目录，或者只用单机部署 BY_RAG）。
  - `byrag_mem_data`（`/data/mem_workspaces`）：`byrag-mem` 的记忆 Markdown + SQLite FTS 索引。与语料完全隔离，`DELETE /api/corpus` 清空文档不会误删 Agent 记忆。
  - `amf_gateway_runtime`：AMF Portal 的 `portal_auth.db`、`portal_config.json`、`usage.db`（只存登录用户/租户配置/配额；记忆数据存在 `byrag-mem`）。
- **SQLite WAL 绝不能放 NFS / EFS / SMB 网络盘**：WAL 共享内存与文件锁在网络文件系统上不可靠，会导致数据库损坏。跨机共享请走 HTTP API 或 Redis，不要共享 WAL 文件。
- **端口默认只绑 `127.0.0.1`**：单机启动后外部电脑默认访问不到，安全优先。要给其他机器调用再改 `BIND_ADDR`。
- **镜像与构建入口**：
  - BY_RAG 使用本仓库 `Dockerfile.rust`（现已包含 `byrag-rag-server`、`byrag-worker` 和 **`byrag-mem`** 三个 Rust 二进制）。
  - AMF 使用 AMF 仓库的 `Dockerfile.rust`（`amf` 与 `amf-distill-worker`）。
  - 部署脚本显式启用了 `profile=byrag` 和跨容器网络连通的健康检查（AMF 网关用 `/health` 而非检查本地依赖的 `/readyz`）。

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `docker compose config` 报 `Set REDIS_PASSWORD` / `AUTH_SECRET_KEY` 缺失 | 没运行 `./scripts/init-full-stack-env.sh` 生成随机密钥，或 `--env-file` 指错了文件。 |
| `byrag-mem` 写入返回 403 | `BYRAG_MEMORY_ALLOWED_TENANTS` 默认是 `*`（全部允许）；如果你改成了逗号分隔白名单，确保请求里的 `tenant_id` 在白名单内。 |
| `byrag-mem` 向量未开启（只用 FTS） | `QDRANT_URL` 和 `EMBEDDING_BASE_URL` 必须同时非空才会启用向量召回；检查 `.env.full-stack` 是否填了 embedding 地址。 |
| 跨机 AMF 能启动但读写记忆超时 | 检查机器 A 的 `BIND_ADDR` / 防火墙是否放行了 `8010`（`byrag-mem`）和 `6379`（Redis，供蒸馏入队）给机器 B。 |
