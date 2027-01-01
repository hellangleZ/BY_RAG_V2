//! Async job queue parity (`job_queue.py` + `worker.py`) and Redis distributed
//! queue tests.
//!
//! Local-mode jobs run against the in-process HTTP router over TCP. Redis-mode
//! jobs spawn the real `byrag-rag-server` and `byrag-worker` binaries with
//! `JOB_BACKEND=redis REDIS_URL=<fake RESP Redis>` so both processes construct
//! their queues from their own process environment (matching `worker.py`).

use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde_json::{json, Value};

use super::harness::TEST_SECRET;
use super::redis_mock::FakeRedisServer;
use super::test_app::{closed_tcp_port, AppOptions, TestApp};

async fn poll_job_until_done(app: &TestApp, token: &str, job_id: &str, timeout_secs: u64) -> Value {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(timeout_secs);
    let mut last = Value::Null;
    while tokio::time::Instant::now() < deadline {
        let r = app.get(&format!("/api/jobs/{job_id}"), Some(token)).await;
        assert_eq!(r.status, 200, "GET /api/jobs/{job_id} failed: {}", r.text());
        last = r.json();
        if last["status"] == "completed" || last["status"] == "failed" {
            return last;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    panic!("job {job_id} did not finish within {timeout_secs}s; last={last}");
}

#[tokio::test]
async fn test_async_build_job_record_schema_and_lifecycle() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (user, token) = app.register_and_login("alice", "Secret123").await;
    let tid = user["tenant_id"].as_str().unwrap().to_string();

    let submit = app.multipart(
        "POST",
        "/api/jobs/build",
        Some(&token),
        &[("chunk_sizes", "500"), ("use_bm25", "true"), ("also_build_graph", "false")],
        &[("files", "async_doc.txt", b"Async cluster test document.")],
    ).await;
    assert_eq!(submit.status, 202, "jobs/build must return 202, got {} {}", submit.status, submit.text());
    let sj = submit.json();

    for key in ["job_id", "job_type", "tenant_id", "status", "progress", "message", "worker_id", "created_at", "updated_at", "duration_seconds", "result", "error"] {
        assert!(sj.get(key).is_some(), "job record missing key '{key}': {sj}");
    }
    let jid = sj["job_id"].as_str().expect("job_id").to_string();
    assert_eq!(jid.len(), 16);
    assert!(jid.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(sj["job_type"], json!("build_corpus"));
    assert_eq!(sj["tenant_id"], json!(tid));
    assert_eq!(sj["status"], json!("queued"));

    let final_job = poll_job_until_done(&app, &token, &jid, 30).await;
    assert_eq!(final_job["status"], json!("completed"), "job failed: {final_job}");
    assert_eq!(final_job["progress"], json!(100));
    assert!(final_job["worker_id"].is_string());
    assert!(final_job["result"].get("corpus").is_some(), "result.corpus present: {final_job}");

    // Cross-tenant isolation
    let (_, other_tok) = app.register_and_login("bob", "Secret123").await;
    let other_read = app.get(&format!("/api/jobs/{jid}"), Some(&other_tok)).await;
    assert_eq!(other_read.status, 404, "cross-tenant job read must return 404: {}", other_read.text());
    assert_eq!(other_read.json()["detail"], json!("Job not found."));

    // Nonexistent job → 404 Job not found.
    let missing = app.get("/api/jobs/ffffffffffffffff", Some(&token)).await;
    assert_eq!(missing.status, 404);
    assert_eq!(missing.json()["detail"], json!("Job not found."));

    // List jobs scoped to tenant
    let list = app.get("/api/jobs", Some(&token)).await.json();
    assert!(list["jobs"].as_array().unwrap().iter().any(|j| j["job_id"] == json!(jid)));
    let other_list = app.get("/api/jobs", Some(&other_tok)).await.json();
    assert!(other_list["jobs"].as_array().unwrap().iter().all(|j| j["job_id"] != json!(jid)));

    // Job validation: bad chunk_sizes and unsupported extension → 422
    assert_eq!(app.multipart("POST", "/api/jobs/build", Some(&token), &[("chunk_sizes", "0")], &[("files", "a.txt", b"hi")]).await.status, 422);
    assert_eq!(app.multipart("POST", "/api/jobs/build", Some(&token), &[("chunk_sizes", "100")], &[("files", "a.exe", b"MZ")]).await.status, 422);
}

#[tokio::test]
async fn test_graph_build_job_and_also_build_graph() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;

    // graph-build job with GraphBuildRequest body
    let sub = app.post_json("/api/jobs/graph-build", Some(&token), json!({
        "text": "白嘉轩是白鹿村的族长，白孝文是他的儿子。",
        "source": "graph_job.txt",
        "chunk_size": 4000
    })).await;
    assert_eq!(sub.status, 202, "graph-build job must return 202: {}", sub.text());
    assert_eq!(sub.json()["job_type"], json!("build_graph"));
    let jid = sub.json()["job_id"].as_str().unwrap().to_string();
    let done = poll_job_until_done(&app, &token, &jid, 30).await;
    assert_eq!(done["status"], json!("completed"), "graph job failed: {done}");
    assert_eq!(done["result"]["status"], json!("success"), "graph job result has GraphBuildResult status: {done}");
    assert_eq!(done["progress"], json!(100));

    // Corpus job with also_build_graph=true
    let sub2 = app.multipart(
        "POST",
        "/api/jobs/build",
        Some(&token),
        &[("chunk_sizes", "500"), ("use_bm25", "true"), ("also_build_graph", "true")],
        &[("files", "with_graph.txt", "白嘉轩是白鹿村的族长。".as_bytes())],
    ).await;
    assert_eq!(sub2.status, 202, "also_build_graph=true job submit failed: {}", sub2.text());
    let jid2 = sub2.json()["job_id"].as_str().unwrap().to_string();
    let done2 = poll_job_until_done(&app, &token, &jid2, 30).await;
    assert_eq!(done2["status"], json!("completed"), "also_build_graph job failed: {done2}");
    assert!(done2["result"]["corpus"].is_object(), "result.corpus present: {done2}");
    assert!(done2["result"]["graph"].is_array() || done2["result"]["graph"].is_object(), "result.graph present for also_build_graph=true: {done2}");
}

#[tokio::test]
async fn test_cluster_status_keys_and_no_secrets() {
    let app = TestApp::start_with(AppOptions::all_services()).await;
    let (_, token) = app.register_and_login("alice", "Secret123").await;
    let r = app.get("/api/cluster/status", Some(&token)).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let j = r.json();
    for key in ["node_id", "node_role", "models", "cache", "corpus_version", "job_queue_backend", "workers", "vector_engine", "neo4j"] {
        assert!(j.get(key).is_some(), "/api/cluster/status missing '{key}': {j}");
    }
    assert_eq!(j["job_queue_backend"], json!("local"));
    for mkey in ["llm", "embedding", "reranker", "decision"] {
        assert!(j["models"].get(mkey).is_some(), "models.{mkey} missing: {}", j["models"]);
    }
    for ckey in ["backend", "query_cache", "embedding_cache"] {
        assert!(j["cache"].get(ckey).is_some(), "cache.{ckey} missing: {}", j["cache"]);
    }
    let text = j.to_string();
    assert!(!text.contains("mock-llm") && !text.contains(TEST_SECRET), "cluster status leaks credentials: {text}");
}

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Redis distributed mode with real server + real worker child processes.
#[tokio::test]
async fn test_redis_distributed_jobs_with_worker_process() {
    let redis = FakeRedisServer::start().await;

    // Start a TestApp purely for its stateful mock upstream HTTP server (LLM/embed/Qdrant/Neo4j).
    let mock_host_app = TestApp::start_with(AppOptions::all_services()).await;
    let mock_base = mock_host_app.mock_base.clone();
    let dir = tempfile::tempdir().expect("tempdir");

    let port = closed_tcp_port();
    let base_url = format!("http://127.0.0.1:{port}");

    let server_bin = PathBuf::from(env!("CARGO_BIN_EXE_byrag-rag-server"));
    let worker_bin = PathBuf::from(env!("CARGO_BIN_EXE_byrag-worker"));

    let common_env: Vec<(&str, String)> = vec![
        ("AUTH_SECRET_KEY", TEST_SECRET.to_string()),
        ("AUTH_DB_PATH", dir.path().join("auth.db").to_string_lossy().into_owned()),
        ("TENANT_DATA_ROOT", dir.path().join("tenant_data").to_string_lossy().into_owned()),
        ("BYRAG_BCRYPT_COST", "4".into()),
        ("LLM_PROVIDER", "openai_responses".into()),
        ("LLM_BASE_URL", format!("{mock_base}/v1")),
        ("LLM_API_KEY", "mock-llm".into()),
        ("LLM_MODEL", "mock-model".into()),
        ("EMBEDDING_BASE_URL", format!("{mock_base}/v1")),
        ("EMBEDDING_API_KEY", "mock-emb".into()),
        ("EMBEDDING_MODEL", "mock-emb".into()),
        ("QDRANT_URL", format!("{mock_base}/qdrant")),
        ("QDRANT_API_KEY", "mock-qdrant".into()),
        ("QDRANT_VECTOR_SIZE", "8".into()),
        ("DECISION_API_URL", format!("{mock_base}/decide")),
        ("NEO4J_HTTP_URL", format!("{mock_base}/neo4j/db/neo4j/tx/commit")),
        ("NEO4J_HTTP_AUTH", "Basic bW9jazptb2Nr".into()),
        ("DISABLE_RATE_LIMIT", "1".into()),
        ("BYRAG_ALLOW_ANON", "0".into()),
        ("JOB_BACKEND", "redis".into()),
        ("REDIS_URL", redis.url.clone()),
    ];

    let mut server_cmd = Command::new(&server_bin);
    server_cmd
        .env("PORT", port.to_string())
        .env("BYRAG_BIND", format!("127.0.0.1:{port}"))
        .current_dir(dir.path())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in &common_env {
        server_cmd.env(k, v);
    }
    let mut server_proc = ChildGuard(server_cmd.spawn().expect("spawn byrag-rag-server"));

    let client = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(10)).build().unwrap();

    // Wait for health
    let mut healthy = false;
    for _ in 0..200 {
        if let Ok(resp) = client.get(format!("{base_url}/api/health")).send().await {
            if resp.status().is_success() {
                healthy = true;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(healthy, "spawned byrag-rag-server did not become healthy");

    // Register & OAuth2 form login
    let reg = client.post(format!("{base_url}/api/auth/register"))
        .json(&json!({"username": "redisuser", "password": "Secret123"}))
        .send().await.unwrap();
    assert_eq!(reg.status(), 201);
    let login = client.post(format!("{base_url}/api/auth/token"))
        .form(&[("username", "redisuser"), ("password", "Secret123")])
        .send().await.unwrap();
    let token = login.json::<Value>().await.unwrap()["access_token"].as_str().unwrap().to_string();

    // Submit build job over multipart HTTP (manual multipart body bytes)
    let boundary = "RedisJobBoundary99";
    let mut body = Vec::new();
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"redis_doc.txt\"\r\n\r\nRedis distributed job content.\r\n").as_bytes());
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"chunk_sizes\"\r\n\r\n500\r\n").as_bytes());
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"use_bm25\"\r\n\r\ntrue\r\n").as_bytes());
    body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"also_build_graph\"\r\n\r\nfalse\r\n").as_bytes());
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    let sub = client.post(format!("{base_url}/api/jobs/build"))
        .bearer_auth(&token)
        .header("content-type", format!("multipart/form-data; boundary={boundary}"))
        .body(body)
        .send().await.unwrap();
    let sub_status = sub.status();
    let sub_json: Value = sub.json().await.unwrap_or(Value::Null);
    assert_eq!(sub_status, 202, "job submit response: {sub_json}");
    let jid = sub_json["job_id"].as_str().expect("job_id string in submit response").to_string();

    // Verify Redis keys before starting worker
    let state_key = format!("byrag:jobs:state:{jid}");
    assert!(redis.get_json(&state_key).is_some(), "job record stored in Redis string key {state_key}");
    {
        let g = redis.data.lock().unwrap();
        assert!(g.pushed_queue_keys.iter().any(|k| k == "byrag:jobs:queue"), "LPUSH to 'byrag:jobs:queue' recorded: {:?}", g.pushed_queue_keys);
    }

    // Spawn standalone byrag-worker binary (consumes via BRPOP, updates state to completed)
    let mut worker_cmd = Command::new(&worker_bin);
    worker_cmd
        .env("NODE_ID", "rust-test-worker-1")
        .current_dir(dir.path())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (k, v) in &common_env {
        worker_cmd.env(k, v);
    }
    let mut worker_proc = ChildGuard(worker_cmd.spawn().expect("spawn byrag-worker"));

    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    let mut final_job = Value::Null;
    while tokio::time::Instant::now() < deadline {
        if let Ok(r) = client.get(format!("{base_url}/api/jobs/{jid}")).bearer_auth(&token).send().await {
            if r.status().is_success() {
                final_job = r.json::<Value>().await.unwrap_or(Value::Null);
                if final_job["status"] == "completed" || final_job["status"] == "failed" {
                    break;
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    // Cluster status while both processes still run: job_queue_backend must be "redis".
    let cs_r = client.get(format!("{base_url}/api/cluster/status")).bearer_auth(&token).send().await.unwrap();
    let cs: Value = cs_r.json().await.unwrap_or(Value::Null);

    let _ = worker_proc.0.kill();
    let _ = worker_proc.0.wait();
    let _ = server_proc.0.kill();
    let _ = server_proc.0.wait();

    assert_eq!(final_job["status"], json!("completed"), "separate byrag-worker must complete Redis job: {final_job}");
    assert_eq!(final_job["progress"], json!(100));
    assert!(final_job["result"].get("corpus").is_some(), "worker job result.corpus populated: {final_job}");
    assert_eq!(cs["job_queue_backend"], json!("redis"), "job_queue_backend must report 'redis': {cs}");
}

/// `runtime_cache.py` contract: Redis corpus version keys are `byrag:ver:<tenant_id>` (monotonic `INCR`)
/// and `byrag_rag::cache_tiered::TieredCache` L2 writes keys with `SETEX`/`GET`.
#[tokio::test]
async fn test_runtime_cache_redis_version_keys() {
    let redis = FakeRedisServer::start().await;
    let dir = tempfile::tempdir().unwrap();

    let versions = byrag_rag::cache_tiered::CorpusVersions::with_redis(dir.path().to_path_buf(), Some(redis.url.clone()));
    let v0 = versions.bump_async("tenant_xyz").await;
    assert_eq!(v0, 1, "first corpus version bump in Redis returns 1");
    let v1 = versions.bump_async("tenant_xyz").await;
    assert_eq!(v1, 2, "second corpus version bump increments to 2");
    assert_eq!(redis.get_string("byrag:ver:tenant_xyz").as_deref(), Some("2"), "Redis key must be 'byrag:ver:<tenant_id>' per runtime_cache.py");

    let cache = byrag_rag::cache_tiered::TieredCache::with_redis(Duration::from_secs(60), 32, dir.path().to_path_buf(), Some(redis.url.clone()));
    let k = byrag_rag::cache_tiered::TieredCache::make_query_key("tenant_xyz", v1, "hello", "flags");
    assert!(k.starts_with(&format!("byrag:q:tenant_xyz:v{v1}:")), "query cache key must have Python prefix 'byrag:q:<tenant>:v<ver>:': {k}");
    cache.insert(k.clone(), json!({"answer": "redis-cached"})).await;
    assert_eq!(cache.get(&k).await, Some(json!({"answer": "redis-cached"})));
}
