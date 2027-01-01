//! B2 hermetic Redis tests against an in-process RESP2 Redis server (zero external dependencies).
//! Covers `TieredCache` L1+L2, `CorpusVersions` Redis sharing, and `JobQueue` Redis protocol.

#[path = "parity_b2_support.rs"]
mod parity_b2_support;
use parity_b2_support::common;

use std::time::{Duration, Instant};

use byrag_rag::cache_tiered::{CorpusVersions, TieredCache};
use byrag_rag::jobs::JobQueue;
use parity_b2_support::FakeRedis;
use serde_json::{json, Value};

#[tokio::test]
async fn tiered_cache_l2_shared_across_instances_via_redis() {
    let server = FakeRedis::start().await;
    let dir = tempfile::tempdir().unwrap();
    let cache_a = TieredCache::with_redis(
        Duration::from_secs(300),
        128,
        dir.path().join("a"),
        Some(server.url.clone()),
    );
    assert_eq!(cache_a.backend_mode(), "l1+redis");
    cache_a
        .insert(
            "t1\u{1f}v0\u{1f}q1".into(),
            json!({"answer": "cached answer"}),
        )
        .await;

    // Assert SETEX was written into fake Redis for our key.
    assert!(server.get_string("t1\u{1f}v0\u{1f}q1").is_some());
    let setex_cmds = server.commands_named("SETEX");
    assert!(
        setex_cmds.iter().any(|args| {
            args.first().map(|k| k.as_slice()) == Some(b"t1\x1fv0\x1fq1".as_slice())
                && args.get(1).map(|t| t.as_slice()) == Some(b"300".as_slice())
        }),
        "expected SETEX with ttl=300"
    );

    // A fresh instance (separate L1, same Redis) reads the cached answer from L2.
    let cache_b = TieredCache::with_redis(
        Duration::from_secs(300),
        128,
        dir.path().join("b"),
        Some(server.url.clone()),
    );
    let hit = cache_b.get("t1\u{1f}v0\u{1f}q1").await;
    assert_eq!(hit, Some(json!({"answer": "cached answer"})));

    // Embedding cache L2 roundtrip across instances too.
    let emb_key = TieredCache::make_embedding_key("model-x", "hello");
    assert!(emb_key.starts_with("byrag:emb:"));
    cache_a
        .set_embedding(&emb_key, &[0.25, 0.75, -1.0], 3600)
        .await;
    assert_eq!(
        cache_b.get_embedding(&emb_key).await,
        Some(vec![0.25, 0.75, -1.0])
    );
}

#[tokio::test]
async fn corpus_versions_redis_incr_visible_across_nodes() {
    let server = FakeRedis::start().await;
    let dir = tempfile::tempdir().unwrap();
    let node_a = CorpusVersions::with_redis(dir.path().join("a"), Some(server.url.clone()));
    let node_b = CorpusVersions::with_redis(dir.path().join("b"), Some(server.url.clone()));

    assert_eq!(node_a.get_async("t1").await, 0);
    assert_eq!(node_a.bump_async("t1").await, 1);
    assert_eq!(node_a.bump_async("t1").await, 2);
    // Node B sees node A's bumps without any local bump on B!
    assert_eq!(node_b.get_async("t1").await, 2);
    assert_eq!(node_b.bump_async("t1").await, 3);
    assert_eq!(node_a.get_async("t1").await, 3);
    assert!(server.command_count("INCR") >= 3);
}

#[tokio::test]
async fn job_queue_redis_wire_protocol_enqueue_worker_complete_and_cross_node_get() {
    let server = FakeRedis::start().await;
    let app =
        parity_b2_support::B2App::start(common::Options::default(), Some(server.url.clone())).await;

    // Use `app.state.jobs` which was constructed with the fake Redis URL in `B2App::start`.
    let jobs = &app.state.jobs;
    assert_eq!(jobs.active_backend(), "redis");

    // Stage a real file on shared disk (both API node and worker node can read it).
    let tmp_dir = app
        .dir
        .path()
        .join(".job_staging")
        .join(format!("job_{}", uuid::Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let staged_file = tmp_dir.join("redis_doc.txt");
    std::fs::write(
        &staged_file,
        b"Document ingested by standalone Redis worker node.",
    )
    .unwrap();
    app.mock.always(
        "llm.responses",
        common::responses_reply("What is the Redis doc about?"),
    );

    let record = jobs
        .submit(
            "build_corpus",
            "tenant_r",
            json!({
                "saved_paths": [staged_file.to_string_lossy()],
                "tmp_dir": tmp_dir.to_string_lossy(),
                "chunk_sizes": [1000],
                "use_bm25": true,
                "generate_questions": true,
                "also_build_graph": false,
            }),
        )
        .await
        .expect("submit redis job");
    let job_id = record["job_id"].as_str().unwrap().to_string();
    assert_eq!(job_id.len(), 16);
    assert!(job_id.chars().all(|c| c.is_ascii_hexdigit()));

    // State key `byrag:jobs:state:<id>` stored via SETEX with TTL 86400.
    let state_key = format!("byrag:jobs:state:{job_id}");
    let raw_state = server
        .get_string(&state_key)
        .expect("job state in fake redis");
    let parsed: Value = serde_json::from_str(&raw_state).unwrap();
    assert_eq!(parsed["tenant_id"], "tenant_r");
    assert_eq!(parsed["status"], "queued");
    assert!(
        server.commands_named("SETEX").iter().any(|args| {
            args.first().map(|k| k.as_slice()) == Some(state_key.as_bytes())
                && args.get(1).map(|t| t.as_slice()) == Some(b"86400".as_slice())
        }),
        "job state must use SETEX ... 86400"
    );

    // Envelope pushed to `byrag:jobs:queue` via LPUSH.
    assert!(server.command_count("LPUSH") >= 2);

    // Run a standalone worker against fake Redis (separate AppState + its own mock services).
    let worker_app =
        parity_b2_support::B2App::start(common::Options::default(), Some(server.url.clone())).await;
    worker_app.mock.always(
        "llm.responses",
        common::responses_reply("What is the Redis doc about?"),
    );
    let (stop_tx, stop_rx) = tokio::sync::watch::channel(false);
    let worker_handle = tokio::spawn({
        let jq = worker_app.state.jobs.clone();
        let st = worker_app.state.clone();
        async move { jq.run_redis_worker_until(st, stop_rx).await }
    });

    // Poll from a SEPARATE JobQueue instance (simulating another API node reading Redis only).
    let observer = JobQueue::with_backend(Some(server.url.clone()), false);
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut final_rec = Value::Null;
    while Instant::now() < deadline {
        if let Some(rec) = observer.get_job(&job_id, "tenant_r").await {
            if rec["status"] == "completed" || rec["status"] == "failed" {
                final_rec = rec;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let _ = stop_tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(3), worker_handle).await;

    assert_eq!(
        final_rec["status"], "completed",
        "job did not complete: {final_rec}"
    );
    assert_eq!(final_rec["progress"], 100);
    assert_eq!(
        final_rec["result"]["corpus"]["new_files_processed_count"], 1,
        "{final_rec}"
    );
    assert_eq!(
        worker_app.mock.count("qdrant.documents.upsert"),
        1,
        "worker upserted document points to Qdrant"
    );
    assert!(!tmp_dir.exists(), "worker removed staged tmp_dir");
    // `list_jobs` on another API node lists it via tenant index LRANGE.
    let listed = observer.list_jobs("tenant_r", 10).await;
    assert!(listed.iter().any(|j| j["job_id"] == job_id));
    // Cross-tenant lookup returns None (never leaks across tenants in Redis).
    assert!(jobs.get_job(&job_id, "other_tenant").await.is_none());

    // Heartbeat `byrag:workers:hb:*` with 20s TTL was SETEX'd.
    assert!(
        server.key_prefix_count("byrag:workers:hb:") >= 1,
        "worker heartbeat key expected"
    );
    let setex = server.commands_named("SETEX");
    assert!(
        setex.iter().any(|args| {
            args.first()
                .map(|k| k.starts_with(b"byrag:workers:hb:"))
                .unwrap_or(false)
                && args.get(1).map(|t| t.as_slice()) == Some(b"20".as_slice())
        }),
        "heartbeat SETEX must have 20s TTL"
    );

    // `active_workers` reads heartbeat keys from Redis.
    let workers = jobs.active_workers().await;
    assert!(
        !workers.is_empty(),
        "workers list from Redis heartbeats should be non-empty"
    );
}

#[tokio::test]
async fn unreachable_redis_jobs_fall_back_to_local_pool() {
    let closed_port_url = "redis://127.0.0.1:1/0".to_string();
    let q = JobQueue::with_backend(Some(closed_port_url), false);
    let start = Instant::now();
    let rec = q
        .submit(
            "build_graph",
            "tenant_local",
            json!({"text": "hello world", "source": "s", "chunk_size": 4000}),
        )
        .await
        .expect("local fallback submit succeeds");
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "unreachable Redis submit must be fast: {:?}",
        start.elapsed()
    );
    assert_eq!(
        q.active_backend(),
        "local",
        "falls back to local backend when Redis unreachable"
    );
    assert!(q
        .get_job(rec["job_id"].as_str().unwrap(), "tenant_local")
        .await
        .is_some());

    // Subsequent calls during cooldown complete well under 50ms.
    let t2 = Instant::now();
    let _ = q.list_jobs("tenant_local", 10).await;
    let _ = q.active_workers().await;
    assert!(
        t2.elapsed() < Duration::from_millis(50),
        "cooldown calls must be instant: {:?}",
        t2.elapsed()
    );
}

#[tokio::test]
async fn fake_redis_speaks_resp_to_redis_crate_client() {
    let server = FakeRedis::start().await;
    let client = redis::Client::open(server.url.clone()).unwrap();
    let mut conn = client.get_multiplexed_async_connection().await.unwrap();
    let pong: String = redis::cmd("PING").query_async(&mut conn).await.unwrap();
    assert_eq!(pong, "PONG");
    redis::cmd("SETEX")
        .arg("foo")
        .arg(60)
        .arg("bar")
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    let val: Option<String> = redis::cmd("GET")
        .arg("foo")
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(val.as_deref(), Some("bar"));
    let ver: i64 = redis::cmd("INCR")
        .arg("byrag:ver:t1")
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(ver, 1);
    redis::cmd("LPUSH")
        .arg("q")
        .arg("hello")
        .query_async::<()>(&mut conn)
        .await
        .unwrap();
    let popped: Option<(String, String)> = redis::cmd("BRPOP")
        .arg("q")
        .arg(1)
        .query_async(&mut conn)
        .await
        .unwrap();
    assert_eq!(popped, Some(("q".to_string(), "hello".to_string())));
}

#[tokio::test]
async fn byrag_worker_binary_processes_redis_job_end_to_end() {
    let server = FakeRedis::start().await;
    let mock = common::Mock::start().await;
    mock.always("embeddings", common::embeddings_reply(4));
    mock.always(
        "qdrant.collection.get",
        common::Reply::ok(json!({"result": {"status": "green"}})),
    );
    mock.always(
        "qdrant.documents.upsert",
        common::Reply::ok(json!({"result": {"status": "completed"}})),
    );
    mock.always("llm.responses", common::responses_reply("What is tested?"));

    let root = tempfile::tempdir().unwrap();
    let staging = root
        .path()
        .join("tenant_bin")
        .join(".job_staging")
        .join("job_bin1");
    std::fs::create_dir_all(&staging).unwrap();
    let src_file = staging.join("bin_doc.txt");
    std::fs::write(
        &src_file,
        b"End to end worker binary ingestion document content.",
    )
    .unwrap();

    let envelope = json!({
        "job_id": "binjob0000000001",
        "job_type": "build_corpus",
        "tenant_id": "tenant_bin",
        "payload": {
            "saved_paths": [src_file.to_string_lossy()],
            "tmp_dir": staging.to_string_lossy(),
            "chunk_sizes": [1000],
            "use_bm25": true,
            "generate_questions": false,
            "also_build_graph": false,
        }
    })
    .to_string();
    {
        let client = redis::Client::open(server.url.clone()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("LPUSH")
            .arg("byrag:jobs:queue")
            .arg(&envelope)
            .query_async::<()>(&mut conn)
            .await
            .unwrap();
    }

    let bin_path = env!("CARGO_BIN_EXE_byrag-worker").to_string();
    let server_url = server.url.clone();
    let fake_state = server.state.clone();
    let root_path = root.path().to_path_buf();
    let mock_base = mock.base_url.clone();

    // Run the worker binary + polling + kill/wait inside a blocking thread (std::process, no unsafe).
    let final_json = tokio::task::spawn_blocking(move || {
        let mut child = std::process::Command::new(&bin_path)
            .env("JOB_BACKEND", "redis")
            .env("REDIS_URL", &server_url)
            .env("TENANT_DATA_ROOT", root_path.to_string_lossy().to_string())
            .env(
                "AUTH_DB_PATH",
                root_path.join("auth.db").to_string_lossy().to_string(),
            )
            .env("EMBEDDING_BASE_URL", format!("{mock_base}/v1"))
            .env("EMBEDDING_API_KEY", "mock-key")
            .env("QDRANT_URL", format!("{mock_base}/qdrant"))
            .env("QDRANT_API_KEY", "mock-key")
            .env("LLM_BASE_URL", format!("{mock_base}/v1"))
            .env("LLM_API_KEY", "mock-key")
            .env("LLM_MODEL", "mock-model")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn byrag-worker binary");

        let deadline = std::time::Instant::now() + Duration::from_secs(15);
        let mut found: Option<Value> = None;
        while std::time::Instant::now() < deadline {
            {
                let st = fake_state.lock().unwrap();
                if let Some((val, _)) = st.strings.get("byrag:jobs:state:binjob0000000001").cloned()
                {
                    if let Ok(rec) = serde_json::from_str::<Value>(&String::from_utf8_lossy(&val)) {
                        if rec["status"] == "completed" || rec["status"] == "failed" {
                            found = Some(rec);
                            break;
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
        found
    })
    .await
    .expect("join worker runner");

    let final_json = final_json.expect("byrag-worker binary updated job state in Redis");
    assert_eq!(
        final_json["status"], "completed",
        "worker binary job result: {final_json}"
    );
    assert_eq!(final_json["progress"], 100);
    assert!(
        server.key_prefix_count("byrag:workers:hb:") >= 1,
        "worker binary published heartbeat"
    );
    assert!(
        mock.count("qdrant.documents.upsert") >= 1,
        "worker binary upserted points to Qdrant"
    );
    assert!(!staging.exists(), "worker binary cleaned staged tmp_dir");
    // Corpus version key incremented in shared Redis (cross-node cache invalidation).
    assert!(server.get_string("byrag:ver:tenant_bin").is_some());
}
