//! B2 integration tests: async jobs (`/api/jobs/*`), local execution, `build_graph` and cross-tenant 404.

#[path = "parity_b2_support.rs"]
mod parity_b2_support;
use parity_b2_support::common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::http::StatusCode;
use byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome;
use byrag_rag::jobs::{execute_job_payload, JobExecutorHooks, ProgressCallback};
use byrag_rag::url_fetch::GraphBuildFn;
use common::Options;
use parity_b2_support::B2App;
use serde_json::{json, Value};

fn synthetic_graph_outcome() -> OntologyGraphBuildOutcome {
    OntologyGraphBuildOutcome {
        status: "success".into(),
        total_entities: 10,
        total_relations: 8,
        unique_entities: 6,
        unique_relations: 5,
        chunks_processed: 2,
        duration_seconds: 0.12,
        ontology_name: "general".into(),
        ontology_version: "2.0".into(),
        ontology_warnings: vec![],
        errors: vec![],
    }
}

async fn poll_job_until(app: &B2App, job_id: &str, token: &str, timeout: Duration) -> Value {
    let deadline = Instant::now() + timeout;
    let path = format!("/api/jobs/{job_id}");
    while Instant::now() < deadline {
        let (status, rec) = app.get_json(&path, Some(token)).await;
        assert_eq!(status, StatusCode::OK, "poll failed: {rec}");
        if rec["status"] == "completed" || rec["status"] == "failed" {
            return rec;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    panic!("job {job_id} did not finish within {timeout:?}");
}

#[tokio::test]
async fn submit_build_job_runs_to_completion_and_cleans_staging() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, token, _) = app.register("jobowner").await;
    app.mock.always(
        "llm.responses",
        common::responses_reply("1. First question?\n2. Second question?\n3. Third question?"),
    );

    let text = "Async job document content used for building the vector corpus.";
    let (status, rec) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&token),
            &[
                ("files", Some("jobdoc.txt"), text.as_bytes()),
                ("use_bm25", None, b"true"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{rec}");
    assert_eq!(rec["job_type"], "build_corpus");
    assert_eq!(rec["tenant_id"], tenant);
    let job_id = rec["job_id"].as_str().expect("job_id").to_string();
    assert_eq!(job_id.len(), 16);
    assert!(job_id.chars().all(|c| c.is_ascii_hexdigit()));
    assert!(rec["status"] == "queued" || rec["status"] == "running");
    assert!(rec.get("worker_id").is_some());
    assert!(rec.get("duration_seconds").is_some());
    assert!(rec.get("result").is_some());
    assert!(rec.get("error").is_some());
    assert!(rec["progress"].is_i64() || rec["progress"].is_u64());

    let final_rec = poll_job_until(&app, &job_id, &token, Duration::from_secs(8)).await;
    assert_eq!(final_rec["status"], "completed", "{final_rec}");
    assert_eq!(final_rec["progress"], 100);
    assert_eq!(
        final_rec["result"]["corpus"]["new_files_processed_count"], 1,
        "{final_rec}"
    );
    assert!(final_rec["result"]["graph"].is_array());
    assert!(final_rec["duration_seconds"].as_f64().is_some());

    // Corpus has the chunks and Qdrant got PUT upserts.
    assert!(app.mock.count("qdrant.documents.upsert") >= 1);
    let corpus = app.state.corpus.get(&tenant, false).unwrap().unwrap();
    assert!(corpus.chunk_count().unwrap() >= 1);

    // Staging dir cleaned up.
    let staging_root = app
        .state
        .tenant_data
        .tenant_dir(&tenant)
        .unwrap()
        .join(".job_staging");
    let staging_left = std::fs::read_dir(&staging_root)
        .map(|it| it.count())
        .unwrap_or(0);
    assert_eq!(
        staging_left, 0,
        "staged .job_staging subdirectories must be removed"
    );

    // `GET /api/jobs` lists it (tenant scoped).
    let (status, list) = app.get_json("/api/jobs?limit=10", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert!(list["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|j| j["job_id"] == job_id));
}

#[tokio::test]
async fn job_cross_tenant_access_returns_404_and_lists_are_isolated() {
    let app = B2App::start(Options::default(), None).await;
    let (_, alice_token, _) = app.register("alice_jobs").await;
    let (_, bob_token, _) = app.register("bob_jobs").await;

    let (status, rec) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&alice_token),
            &[("files", Some("secret.txt"), b"alice confidential payload")],
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let job_id = rec["job_id"].as_str().unwrap();

    let (status, body) = app
        .get_json(&format!("/api/jobs/{job_id}"), Some(&bob_token))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["detail"], "Job not found.");

    let (_, list_bob) = app.get_json("/api/jobs", Some(&bob_token)).await;
    assert!(list_bob["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .all(|j| j["job_id"] != job_id));

    let (status, missing) = app
        .get_json("/api/jobs/nonexistent1234", Some(&alice_token))
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(missing["detail"], "Job not found.");
}

#[tokio::test]
async fn job_build_input_validation_rejects_bad_payloads_with_422() {
    let app = B2App::start(Options::default(), None).await;
    let (_, token, _) = app.register("jobval").await;

    // chunk_sizes invalid.
    let (status, _) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&token),
            &[
                ("files", Some("a.txt"), b"text"),
                ("chunk_sizes", None, b"abc"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Unsupported `.exe`.
    let (status, _) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&token),
            &[("files", Some("x.exe"), b"MZ")],
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Blank text on graph job.
    let (status, _) = app
        .post_json(
            "/api/jobs/graph-build",
            Some(&token),
            json!({"text": "   "}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Out of range chunk_size.
    let (status, _) = app
        .post_json(
            "/api/jobs/graph-build",
            Some(&token),
            json!({"text": "valid text", "chunk_size": 10}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = app
        .post_json(
            "/api/jobs/graph-build",
            Some(&token),
            json!({"text": "valid text", "chunk_size": 60000}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (_, list) = app.get_json("/api/jobs", Some(&token)).await;
    assert!(
        list["jobs"].as_array().unwrap().is_empty(),
        "no jobs should have been enqueued"
    );
}

#[tokio::test]
async fn graph_job_submits_202_and_fails_cleanly_without_neo4j_or_llm() {
    let app = B2App::start(Options::default(), None).await; // neo4j NOT configured
    let (tenant, token, _) = app.register("graphjob").await;

    // In our isolated worktree Worker A's `build_ontology_graph` is an `unimplemented!()` stub.
    // Override JobQueue's graph hook with the exact error A returns when Neo4j/LLM are unconfigured.
    app.state.jobs.set_hooks(JobExecutorHooks {
        graph_builder: Arc::new(|_, _, _, _, _| {
            Box::pin(async {
                Err(byrag_rag::ApiError::unavailable(
                    "Graph build requires LLM (LLM_BASE_URL) and Neo4j (NEO4J_HTTP_URL).",
                ))
            })
        }),
    });

    let (status, rec) = app
        .post_json(
            "/api/jobs/graph-build",
            Some(&token),
            json!({"text": "Alice built a graph engine.", "source": "notes", "chunk_size": 4000}),
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{rec}");
    assert_eq!(rec["job_type"], "build_graph");
    let job_id = rec["job_id"].as_str().unwrap().to_string();

    let final_rec = poll_job_until(&app, &job_id, &token, Duration::from_secs(5)).await;
    assert_eq!(final_rec["tenant_id"], tenant);
    assert_eq!(final_rec["status"], "failed", "{final_rec}");
    assert!(
        final_rec["error"].as_str().is_some_and(|e| !e.is_empty()),
        "{final_rec}"
    );
    assert!(final_rec["duration_seconds"].as_f64().is_some());
}

#[tokio::test]
async fn execute_job_payload_completed_build_graph_and_corpus_with_graph_hooks() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, _token, _) = app.register("hookowner").await;

    let graph_builder: GraphBuildFn = Arc::new(move |_state, _tid, _text, source, chunk_size| {
        Box::pin(async move {
            assert_eq!(chunk_size, 4000);
            assert!(
                source.contains(':'),
                "source format <tenant>:<name>: {source}"
            );
            Ok(OntologyGraphBuildOutcome {
                status: "success".into(),
                total_entities: 10,
                total_relations: 8,
                unique_entities: 6,
                unique_relations: 5,
                chunks_processed: 2,
                duration_seconds: 0.12,
                ontology_name: "general".into(),
                ontology_version: "2.0".into(),
                ontology_warnings: vec![],
                errors: vec![],
            })
        })
    });
    let hooks = JobExecutorHooks {
        graph_builder: graph_builder.clone(),
    };
    let noop_cb: ProgressCallback = Arc::new(|_, _| Box::pin(async {}));

    let g_res = execute_job_payload(
        &app.state,
        "build_graph",
        &format!("{tenant}_g"),
        &json!({"text": "Some source text", "source": "s", "chunk_size": 4000}),
        noop_cb.clone(),
        &hooks,
    )
    .await
    .expect("build_graph payload ok");
    assert_eq!(g_res["status"], "success");
    assert_eq!(g_res["total_entities"], 10);
    assert_eq!(g_res["unique_entities"], 6);
    assert_eq!(g_res["unique_relations"], 5);
    assert_eq!(g_res["ontology_name"], "general");
    assert_eq!(g_res["ontology_version"], "2.0");
    assert!(g_res.get("ontology_warnings").is_some());
    assert!(g_res.get("errors").is_some());

    // build_corpus + also_build_graph = true produces {"corpus": ..., "graph": [...]} and cleans tmp_dir.
    let tmp_dir = app
        .state
        .config
        .tenant_data_root
        .join(&tenant)
        .join(".job_staging")
        .join("job_hooktest");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let p1 = tmp_dir.join("doc1.txt");
    std::fs::write(&p1, b"Document one content for graph orchestration.").unwrap();

    let corpus_res = execute_job_payload(
        &app.state,
        "build_corpus",
        &tenant,
        &json!({
            "saved_paths": [p1.to_string_lossy()],
            "tmp_dir": tmp_dir.to_string_lossy(),
            "chunk_sizes": [1000],
            "use_bm25": true,
            "generate_questions": false,
            "also_build_graph": true,
        }),
        noop_cb,
        &hooks,
    )
    .await
    .expect("build_corpus with graph hook ok");
    assert!(corpus_res["corpus"]["total_documents"].as_u64().unwrap() >= 1);
    assert_eq!(corpus_res["graph"].as_array().unwrap().len(), 1);
    assert_eq!(corpus_res["graph"][0]["source"], "doc1.txt");
    assert_eq!(corpus_res["graph"][0]["ontology"], "general@2.0");
    assert!(!tmp_dir.exists(), "tmp_dir cleaned up after job");
}

#[tokio::test]
async fn local_job_queue_supports_non_default_worker_and_get_methods() {
    // Direct JobQueue tests with hooks (local pool).
    let app = B2App::start(Options::default(), None).await;
    let (tenant, _t, _) = app.register("jqdirect").await;
    app.state.jobs.bind_state(&app.state);
    app.state.jobs.set_hooks(JobExecutorHooks {
        graph_builder: Arc::new(|_, _, _, _, _| Box::pin(async { Ok(synthetic_graph_outcome()) })),
    });
    let rec = app
        .state
        .jobs
        .submit(
            "build_graph",
            &tenant,
            json!({"text": "Hello graph", "source": "direct", "chunk_size": 4000}),
        )
        .await
        .unwrap();
    let id = rec["job_id"].as_str().unwrap().to_string();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut last = Value::Null;
    while Instant::now() < deadline {
        if let Some(r) = app.state.jobs.get_job(&id, &tenant).await {
            if r["status"] == "completed" {
                last = r;
                break;
            }
            last = r;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(last["status"], "completed", "{last}");
    assert_eq!(last["result"]["unique_entities"], 6);
}

#[tokio::test]
async fn submit_build_job_with_also_build_graph_runs_full_local_orchestration() {
    let app = B2App::start(Options::default(), None).await;
    let (_tenant, token, _) = app.register("jobgraph").await;
    app.state.jobs.bind_state(&app.state);
    app.state.jobs.set_hooks(JobExecutorHooks {
        graph_builder: Arc::new(|_, tid, _text, source, chunk_size| {
            Box::pin(async move {
                assert_eq!(chunk_size, 4000);
                assert_eq!(source, format!("{tid}:graphdoc.txt"));
                Ok(OntologyGraphBuildOutcome {
                    status: "success".into(),
                    total_entities: 8,
                    total_relations: 6,
                    unique_entities: 4,
                    unique_relations: 3,
                    chunks_processed: 1,
                    duration_seconds: 0.02,
                    ontology_name: "general".into(),
                    ontology_version: "2.0".into(),
                    ontology_warnings: vec![],
                    errors: vec![],
                })
            })
        }),
    });

    let (status, rec) = app
        .post_multipart(
            "/api/jobs/build",
            Some(&token),
            &[
                (
                    "files",
                    Some("graphdoc.txt"),
                    b"Graph-enabled job document body content.",
                ),
                ("chunk_sizes", None, b"500"),
                ("use_bm25", None, b"true"),
                ("also_build_graph", None, b"true"),
                ("generate_questions", None, b"false"),
            ],
        )
        .await;
    assert_eq!(status, StatusCode::ACCEPTED, "{rec}");
    let job_id = rec["job_id"].as_str().unwrap();
    let final_rec = poll_job_until(&app, job_id, &token, Duration::from_secs(8)).await;
    assert_eq!(final_rec["status"], "completed", "{final_rec}");
    assert_eq!(final_rec["result"]["graph"][0]["unique_entities"], 4);
    assert_eq!(final_rec["result"]["graph"][0]["unique_relations"], 3);
    assert_eq!(final_rec["result"]["graph"][0]["ontology"], "general@2.0");
    assert_eq!(final_rec["result"]["graph"][0]["source"], "graphdoc.txt");
}
