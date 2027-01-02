# Model pools and worker capacity · 模型池与横向扩容

Scale document processing independently from online search. Keep interactive generation, embeddings, reranking, Decision and optional AMF distillation on separate capacity budgets. Use the overlay with the full stack and Redis jobs.

```mermaid
flowchart LR
  A["Questions"] --> B["BY_RAG API"]
  B --> C["Decision and reranking pools"]
  B --> D["Generation and embedding pools"]
  E["Redis jobs"] --> F["Ingestion workers"]
  F --> D
  G["AMF workers"] --> H["Distillation pool"]
```

Example settings to merge into the deployment environment. Enable only the roles you operate. Preserve the API path expected by each provider.

```dotenv
LLM_BASE_URL=http://model-pool:9101/v1
LLM_UPSTREAMS="https://chat-a.example.org https://chat-b.example.org"
EMBEDDING_BASE_URL=http://model-pool:9102/v1
EMBEDDING_UPSTREAMS="https://embed-a.example.org https://embed-b.example.org"
RERANK_BASE_URL=http://model-pool:9103/v1
RERANK_UPSTREAMS="https://rank-a.example.org https://rank-b.example.org"
DECISION_API_URL=http://model-pool:9104/decide
DECISION_UPSTREAMS="https://route-a.example.org https://route-b.example.org"
DISTILL_BASE_URL=http://model-pool:9105/v1
DISTILL_UPSTREAMS="https://summary-a.example.org https://summary-b.example.org"
MODEL_MAX_INFLIGHT=32
BYRAG_WORKER_REPLICAS=2
LOCAL_JOB_WORKERS=2
QUESTION_GEN_CONCURRENCY=4
EMBEDDING_MAX_WORKERS=4
DISTILL_WORKER_REPLICAS=2
```

Retain the existing role-specific model and API key settings. For separate distillation use `DISTILL_API_KEY` and `DISTILL_MODEL` as well as `DISTILL_BASE_URL`. Each missing setting inherits its LLM counterpart. Set all three explicitly before switching trust domains. Embedding replicas must use identical weights, preprocessing, dimensions and normalization. A change of embedding space requires a reindex.

```sh
docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml -f docker-compose.model-pool.yml --profile "*" config -q
docker compose --env-file .env.full-stack -f docker-compose.full-stack.yml -f docker-compose.model-pool.yml --profile "*" up -d
```

`BYRAG_WORKER_REPLICAS` scales Redis consumers. `LOCAL_JOB_WORKERS` bounds concurrent jobs per worker. Two replicas with two slots offer up to four job slots. Question generation and embedding requests have their own limits. Plan for fan-out. Use different tenants or independent jobs and serialize updates to the same corpus. Preserve unique worker hostnames. Keep SQLite and its WAL on local disk. For multiple hosts, partition tenants with stable routing to separate stacks and isolated data and queue namespaces. Never mount a shared SQLite directory across hosts. Keep one owner for each document release timeline and each AMF review journal.

## Operating limits

The overlay adds a private Caddy service. Existing single-endpoint deployments stay unchanged without it. Replace example hosts with trusted replicas. Each upstream list contains origins only, separated by spaces, all using the same scheme. The service forwards the request path and caller credential to the selected replica. Never include keys in an origin. Use a private application network and TLS to remote replicas. Protect the environment file as privileged deployment configuration.

- Round robin distributes requests among eligible replicas. A 429, 500, 502, 503 or 504 excludes the endpoint for 15 seconds. The failing response reaches the caller. The proxy does not automatically resubmit that generation. Application retry policies still apply.
- The default overload threshold is 32 active requests per upstream per proxy instance. This is a load-balancing signal, not a cluster-wide quota. If every replica is unavailable, expect 503. Gate retries and preserve the caller deadline. Monitor queue age, tail latency, 429 and 503 rates, and provider spend.
- The sample uses one proxy. For proxy redundancy, run independent proxies behind an internal load balancer and account for the aggregate concurrency. Worker replicas on one Compose host do not protect against host loss.
- Keep the original direct URLs for rollback. Drain in-flight work, restore direct URLs, and run the base Compose configuration again. Remove the unused proxy after traffic has moved.

## 企业部署建议

按负载分别扩容。交互请求和后台处理使用不同的模型池，避免批量任务占满在线容量。在同一角色内只接入可信、接口兼容、可共用同一凭据的副本。多个独立密钥需由上游网关管理。代理按轮询分流，遇到限流或上述服务端错误后暂停选择故障节点 15 秒。当前请求的错误交给调用方处理，避免重复生成和计费。

先观察队列积压和尾延迟，再增加消费者副本。单机多进程可提高并发能力。跨主机部署时按租户分区，固定每个分区的写入服务与队列。不要把本地数据库挂在多台主机上并发写。每个代理的并发阈值独立计算，企业总配额需要统一管理。

Run `python3 deploy/model-pool/check.py` with Docker to exercise isolated synthetic replicas. No model account is needed.

## Infrastructure boundary · 基础设施边界

The enterprise platform operates the database and Redis clusters, including the Qdrant and Neo4j services. Use the vendor’s supported replication, failover, backup and disaster recovery procedures. The overlay only controls applications and model routing. It does not provision clusters, enable Redis Cluster or Sentinel discovery, or turn SQLite into shared storage. Check the chosen endpoint with the actual client, queue operations and failover scenario. In particular, multi-key operations must retain their required atomic semantics. Protect each local state partition separately.

数据库和 Redis 等基础设施的集群配置、复制、选主、故障转移、备份恢复由相应产品和企业运维平台负责。应用通过兼容端点接入。使用托管地址前应核对驱动、队列多键操作和故障切换行为。模型池与 worker 扩容不会自动开启 Redis Cluster、Sentinel 发现或本地数据库高可用。
