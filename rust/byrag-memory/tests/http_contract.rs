//! End-to-end HTTP tests against the in-process router (`tower::ServiceExt::oneshot`).
//!
//! No network, no LLM/embedding configuration: search here is pure SQLite FTS5
//! retrieval.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use byrag_memory::{http, MemoryConfig, MemoryService, TenantAllowList};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const KEY: &str = "test-service-key";

struct Harness {
    router: axum::Router,
    _dir: tempfile::TempDir,
}

fn harness_with(key: Option<&str>, tenants: &str) -> Harness {
    let dir = tempfile::tempdir().unwrap();
    let config = MemoryConfig::new(
        dir.path(),
        key.map(str::to_string),
        TenantAllowList::parse(tenants),
    );
    let service = Arc::new(MemoryService::new(config));
    Harness {
        router: http::router(service),
        _dir: dir,
    }
}

fn harness() -> Harness {
    harness_with(Some(KEY), "*")
}

impl Harness {
    async fn post(&self, path: &str, key: Option<&str>, body: Value) -> (StatusCode, Value) {
        let mut builder = Request::builder()
            .method("POST")
            .uri(path)
            .header("content-type", "application/json");
        if let Some(key) = key {
            builder = builder.header("x-agent-memory-service-key", key);
        }
        let request = builder.body(Body::from(body.to_string())).unwrap();
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    async fn call(&self, path: &str, body: Value) -> (StatusCode, Value) {
        self.post(path, Some(KEY), body).await
    }

    async fn get(&self, path: &str) -> (StatusCode, String) {
        let request = Request::builder()
            .method("GET")
            .uri(path)
            .body(Body::empty())
            .unwrap();
        let response = self.router.clone().oneshot(request).await.unwrap();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).to_string())
    }

    async fn write(&self, body: Value) -> Value {
        let (status, value) = self.call("/v1/memory/write", body).await;
        assert_eq!(status, StatusCode::OK, "write failed: {value}");
        assert_eq!(value["status"], "success");
        value["data"].clone()
    }

    async fn search(&self, body: Value) -> Vec<Value> {
        let (status, value) = self.call("/v1/memory/search", body).await;
        assert_eq!(status, StatusCode::OK, "search failed: {value}");
        assert_eq!(value["status"], "success");
        value["data"]["hits"]
            .as_array()
            .cloned()
            .unwrap_or_default()
    }

    async fn read(&self, body: Value) -> Value {
        let (status, value) = self.call("/v1/memory/read", body).await;
        assert_eq!(status, StatusCode::OK, "read failed: {value}");
        value["data"].clone()
    }
}

fn scope(extra: Value) -> Value {
    let mut body = json!({"tenant_id": "tenant-a", "workspace_id": "ws-1"});
    if let Value::Object(extra) = extra {
        for (key, value) in extra {
            body[key] = value;
        }
    }
    body
}

// ---------------------------------------------------------------- auth / scope

#[tokio::test]
async fn auth_missing_or_wrong_header_is_401() {
    let harness = harness();
    let body = scope(json!({"tier": "semantic", "content": "x"}));

    let (status, value) = harness.post("/v1/memory/write", None, body.clone()).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(
        value,
        json!({"status": "error", "message": "Unauthorized", "code": 401})
    );

    let (status, value) = harness
        .post("/v1/memory/write", Some("wrong-key"), body.clone())
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(value["code"], 401);

    for path in [
        "/v1/memory/search",
        "/v1/memory/read",
        "/v1/memory/get",
        "/v1/memory/delete_by_path",
    ] {
        let (status, value) = harness.post(path, None, body.clone()).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        assert_eq!(value["status"], "error", "{path}");
    }
}

#[tokio::test]
async fn auth_unset_key_fails_closed_with_503() {
    let harness = harness_with(None, "*");
    let (status, value) = harness
        .post(
            "/v1/memory/write",
            Some("anything"),
            scope(json!({"tier": "semantic", "content": "x"})),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(value["status"], "error");
    assert_eq!(value["code"], 503);
    assert!(value["message"].as_str().unwrap().contains("API_KEY"));
}

#[tokio::test]
async fn auth_tenant_not_allowed_is_403() {
    let harness = harness_with(Some(KEY), "tenant-a,tenant-b");
    let body = json!({"tenant_id": "tenant-c", "workspace_id": "ws-1", "tier": "semantic", "content": "x"});
    let (status, value) = harness.call("/v1/memory/write", body).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(
        value,
        json!({
            "status": "error",
            "message": "tenant is not allowed to use this service",
            "code": 403
        })
    );

    let (status, value) = harness
        .call(
            "/v1/memory/search",
            json!({"tenant_id": "tenant-c", "workspace_id": "ws-1", "query": "x"}),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);
}

#[tokio::test]
async fn missing_scope_fields_are_400_and_bad_paths_are_422() {
    let harness = harness();
    for body in [
        json!({"workspace_id": "ws-1", "tier": "semantic", "content": "x"}),
        json!({"tenant_id": "tenant-a", "tier": "semantic", "content": "x"}),
        json!({"tenant_id": "  ", "workspace_id": "ws-1", "tier": "semantic", "content": "x"}),
    ] {
        let (status, value) = harness.call("/v1/memory/write", body.clone()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(value["code"], 400);
    }

    // Traversal-shaped workspace ids are percent-encoded into a literal folder
    // inside the tenant root (never escaping it), not written to `../ws`.
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            json!({"tenant_id": "tenant-a", "workspace_id": "../ws", "tier": "semantic", "content": "x"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let root = harness._dir.path().join("tenant-a");
    assert!(root.join("%2E%2E%2Fws").is_dir());
    assert!(!harness._dir.path().join("ws").exists());

    let (status, value) = harness
        .call(
            "/v1/memory/write",
            json!({"tenant_id": "tenant-a", "workspace_id": "ws-1"}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(value["message"]
        .as_str()
        .unwrap()
        .contains("Invalid request body"));
}

#[tokio::test]
async fn malformed_json_is_400_with_the_error_envelope() {
    let harness = harness();
    let request = Request::builder()
        .method("POST")
        .uri("/v1/memory/write")
        .header("content-type", "application/json")
        .header("x-agent-memory-service-key", KEY)
        .body(Body::from("{not json"))
        .unwrap();
    let response = harness.router.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["status"], "error");
    assert_eq!(value["code"], 400);
}

#[tokio::test]
async fn health_and_metrics_are_public() {
    let harness = harness();
    let (status, body) = harness.get("/health").await;
    assert_eq!(status, StatusCode::OK);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "healthy");
    assert_eq!(health["message"], "Memory service is running");
    assert_eq!(health["mode"], "byrag");
    assert_eq!(health["profile"], "byrag");
    assert_eq!(health["backend"], "byrag_memory");
    assert_eq!(health["degraded"], false);
    let checks = &health["checks"];
    assert_eq!(checks["store"], true);
    assert_eq!(checks["retrieve"], true);
    assert_eq!(checks["fts"], true);
    // The optional endpoints depend on the environment; only their presence and
    // type are asserted here (see the unit tests for the mapping itself).
    for key in ["vector", "rerank", "decision", "llm"] {
        assert!(checks[key].is_boolean(), "{key}");
    }

    harness
        .write(scope(
            json!({"tier": "semantic", "content": "hello metrics"}),
        ))
        .await;
    harness
        .search(scope(json!({"query": "hello metrics"})))
        .await;

    let (status, body) = harness.get("/metrics").await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("byrag_memory_requests_total"));
    assert!(body.contains("byrag_memory_writes_total 1"));
    assert!(body.contains("byrag_memory_searches_total 1"));
    assert!(body.contains("byrag_memory_search_ms_bucket"));
    assert!(body.contains("byrag_memory_search_ms_count 1"));
}

// ---------------------------------------------------------------- write rules

#[tokio::test]
async fn write_response_shape_matches_the_contract() {
    let harness = harness();
    let data = harness
        .write(scope(json!({"tier": "semantic", "content": "shape check"})))
        .await;
    let object = data.as_object().unwrap();
    let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(keys, ["created_at", "entry_id", "line_start", "path"]);
    assert!(data["path"].as_str().unwrap().starts_with("memory/"));
    assert!(data["path"].as_str().unwrap().ends_with(".md"));
    assert_eq!(data["line_start"], 1);
    assert!(data["entry_id"].as_str().unwrap().len() >= 16);
    assert!(data["created_at"].as_str().unwrap().ends_with("+00:00"));
}

#[tokio::test]
async fn write_validation_per_tier() {
    let harness = harness();

    let cases: Vec<(Value, &str)> = vec![
        (
            json!({"tier": "unknown", "content": "x"}),
            "Unsupported tier",
        ),
        (
            json!({"tier": "semantic"}),
            "semantic write requires content",
        ),
        (
            json!({"tier": "stm", "content": "x", "actor_user_id": "alice"}),
            "conversation_id",
        ),
        (
            json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "alice"}),
            "content",
        ),
        (
            json!({"tier": "wm", "content": "{}", "actor_user_id": "alice"}),
            "task_id",
        ),
        (json!({"tier": "wm", "task_id": "t1"}), "private memory"),
        (
            json!({"tier": "preferences", "actor_user_id": "alice"}),
            "key",
        ),
        (
            json!({"tier": "graph", "content": "x"}),
            "subject/relation/obj",
        ),
        (
            json!({"tier": "semantic", "content": "x", "scope": "bad\nscope"}),
            "scope",
        ),
        (
            json!({"tier": "semantic", "content": "x", "scope": "x".repeat(200)}),
            "scope",
        ),
        (
            json!({"tier": "semantic", "content": "x", "target": "stm"}),
            "target",
        ),
    ];
    for (extra, needle) in cases {
        let (status, value) = harness.call("/v1/memory/write", scope(extra.clone())).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{extra}");
        assert!(
            value["message"].as_str().unwrap().contains(needle),
            "{extra} -> {value}"
        );
    }

    // private tiers require an actor
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({"tier": "stm", "conversation_id": "c1", "content": "x"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(value["message"]
        .as_str()
        .unwrap()
        .contains("private memory"));

    // graph defaults its content from the triple
    let data = harness
        .write(scope(json!({
            "tier": "graph",
            "metadata": {"subject": "甲", "relation": "喜欢", "obj": "茶"}
        })))
        .await;
    assert!(data["path"]
        .as_str()
        .unwrap()
        .starts_with("graph/relations/"));
}

#[tokio::test]
async fn write_accepts_every_scope_and_stm_metadata_ids() {
    let harness = harness();
    for scope_name in ["user", "project", "workspace"] {
        let data = harness
            .write(scope(json!({
                "tier": "semantic",
                "content": format!("scoped {scope_name}"),
                "scope": scope_name
            })))
            .await;
        assert!(data["entry_id"].is_string());
    }
    let hits = harness
        .search(scope(json!({"query": "scoped", "scopes": ["workspace"]})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["scope"], "workspace");

    let data = harness
        .write(scope(json!({
            "tier": "stm",
            "content": "from metadata ids",
            "actor_user_id": "alice",
            "metadata": {"conversation_id": "c-meta"}
        })))
        .await;
    assert_eq!(data["path"], "stm/alice/c-meta.md");
}

#[tokio::test]
async fn chinese_preference_key_is_preserved_and_upserted() {
    let harness = harness();
    let body = scope(json!({
        "tier": "preferences",
        "actor_user_id": "alice",
        "metadata": {"key": " 语言   偏好 ", "value": "中文"}
    }));

    let first = harness.write(body.clone()).await;
    let second = harness.write(body).await;
    assert_eq!(first["path"], "preferences/alice.md");
    assert_eq!(second["path"], "preferences/alice.md");
    assert_ne!(first["entry_id"], second["entry_id"]);

    let listing = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(listing, json!({"语言 偏好": "中文"}));

    let single = harness
        .read(scope(json!({
            "tier": "preferences",
            "actor_user_id": "alice",
            "key": "语言 偏好"
        })))
        .await;
    assert_eq!(single, json!("中文"));

    // one logical entry: the superseded version must not be searchable
    let hits = harness
        .search(scope(
            json!({"query": "语言 偏好", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], second["entry_id"]);
}

#[tokio::test]
async fn wm_overwrite_leaves_no_stale_hit() {
    let harness = harness();
    let first = harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t1",
            "actor_user_id": "alice",
            "metadata": {"state": {"phase": "draft", "obsolete": true}}
        })))
        .await;
    let second = harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t1",
            "actor_user_id": "alice",
            "metadata": {"state": {"phase": "final"}}
        })))
        .await;
    assert_eq!(first["line_start"], 1);
    assert_eq!(second["line_start"], 1);

    let hits = harness
        .search(scope(
            json!({"query": "draft obsolete", "actor_user_id": "alice"}),
        ))
        .await;
    assert!(hits.is_empty(), "stale hit survived: {hits:?}");

    let hits = harness
        .search(scope(json!({"query": "final", "actor_user_id": "alice"})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], second["entry_id"]);
    assert_eq!(hits[0]["tier"], "wm");
    assert_eq!(hits[0]["memory_kind"], "working_state");

    let state = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(state, json!({"phase": "final"}));
}

// ---------------------------------------------------------------- search

#[tokio::test]
async fn search_hit_shape_matches_the_contract() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "semantic",
            "content": "用户偏好使用中文回答，喜欢简洁格式",
            "metadata": {"source": "test"}
        })))
        .await;
    let hits = harness.search(scope(json!({"query": "中文回答"}))).await;
    assert_eq!(hits.len(), 1);
    let hit = hits[0].as_object().unwrap();
    let mut keys: Vec<&str> = hit.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "created_at",
            "entry_id",
            "line",
            "memory_kind",
            "metadata",
            "path",
            "scope",
            "score",
            "snippet",
            "tier",
        ]
    );
    assert_eq!(hit["tier"], "semantic");
    assert_eq!(hit["scope"], "project");
    assert_eq!(hit["memory_kind"], "semantic_fact");
    assert_eq!(hit["metadata"]["source"], "test");
    assert_eq!(hit["metadata"]["memory_kind"], "semantic_fact");
    assert_eq!(hit["line"], 1);
    assert!(hit["score"].as_f64().unwrap() > 0.0);
    assert!(hit["snippet"].as_str().unwrap().contains("中文回答"));
}

#[tokio::test]
async fn chinese_query_recall() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "semantic",
            "content": "用户偏好使用中文回答，喜欢简洁格式"
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "semantic",
            "content": "The deployment pipeline runs on Kubernetes."
        })))
        .await;

    let hits = harness
        .search(scope(json!({"query": "中文回答 偏好"})))
        .await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["snippet"].as_str().unwrap().contains("中文回答"));

    let hits = harness.search(scope(json!({"query": "kubernetes"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0]["snippet"],
        "The deployment pipeline runs on Kubernetes."
    );

    // single CJK character falls back to unigram recall
    let hits = harness.search(scope(json!({"query": "答"}))).await;
    assert_eq!(hits.len(), 1);

    // punctuation-only query is a valid, empty result
    let hits = harness.search(scope(json!({"query": "  -- "}))).await;
    assert!(hits.is_empty());
}

#[tokio::test]
async fn search_is_pure_retrieval_without_llm_configuration() {
    // Nothing in this process configures an LLM, embedding or groundedness client;
    // search must still work, because it only reads the local SQLite index.
    for name in [
        "OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "JINA_API_KEY",
        "QDRANT_URL",
    ] {
        assert!(
            std::env::var(name).is_err(),
            "{name} must not be set for the pure-retrieval test"
        );
    }
    let harness = harness();
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "pure retrieval works"}),
        ))
        .await;
    let hits = harness
        .search(scope(json!({"query": "pure retrieval"})))
        .await;
    assert_eq!(hits.len(), 1);
}

#[tokio::test]
async fn tenant_isolation() {
    let harness = harness();
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "tenant a secret"}),
        ))
        .await;
    harness
        .write(json!({
            "tenant_id": "tenant-b",
            "workspace_id": "ws-1",
            "tier": "semantic",
            "content": "tenant b secret"
        }))
        .await;

    let hits = harness.search(scope(json!({"query": "secret"}))).await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["snippet"].as_str().unwrap().contains("tenant a"));

    let hits = harness
        .search(json!({"tenant_id": "tenant-b", "workspace_id": "ws-1", "query": "secret"}))
        .await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["snippet"].as_str().unwrap().contains("tenant b"));

    let hits = harness
        .search(json!({"tenant_id": "tenant-c", "workspace_id": "ws-1", "query": "secret"}))
        .await;
    assert!(hits.is_empty());
}

#[tokio::test]
async fn workspace_isolation() {
    let harness = harness();
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "workspace one note"}),
        ))
        .await;
    harness
        .write(json!({
            "tenant_id": "tenant-a",
            "workspace_id": "ws-2",
            "tier": "semantic",
            "content": "workspace two note"
        }))
        .await;

    let hits = harness
        .search(scope(json!({"query": "workspace note"})))
        .await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["snippet"].as_str().unwrap().contains("one"));

    let hits = harness
        .search(json!({"tenant_id": "tenant-a", "workspace_id": "ws-2", "query": "workspace note"}))
        .await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["snippet"].as_str().unwrap().contains("two"));
}

#[tokio::test]
async fn actor_isolation_for_private_tiers() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "alice private keyword",
            "actor_user_id": "alice"
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t1",
            "content": "alice working keyword",
            "actor_user_id": "alice"
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "preferences",
            "content": "alice preference keyword",
            "actor_user_id": "alice",
            "metadata": {"key": "lang", "value": "zh"}
        })))
        .await;
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "shared keyword"}),
        ))
        .await;
    harness
        .write(scope(json!({
            "tier": "graph",
            "content": "shared keyword edge",
            "metadata": {"subject": "a", "relation": "r", "obj": "b"}
        })))
        .await;

    let bob_hits = harness
        .search(scope(json!({"query": "keyword", "actor_user_id": "bob"})))
        .await;
    let tiers: Vec<&str> = bob_hits
        .iter()
        .map(|hit| hit["tier"].as_str().unwrap())
        .collect();
    assert_eq!(tiers.len(), 2);
    assert!(tiers.contains(&"semantic"));
    assert!(tiers.contains(&"graph"));

    let alice_hits = harness
        .search(scope(json!({"query": "keyword", "actor_user_id": "alice"})))
        .await;
    assert_eq!(alice_hits.len(), 5);

    let anon_hits = harness.search(scope(json!({"query": "keyword"}))).await;
    assert_eq!(anon_hits.len(), 2);

    let admin_hits = harness
        .search(scope(json!({
            "query": "keyword",
            "actor_user_id": "root",
            "actor_role": "admin"
        })))
        .await;
    assert_eq!(admin_hits.len(), 5);

    // bob cannot read alice's stm / wm / preferences
    let (status, _) = harness
        .call(
            "/v1/memory/read",
            scope(json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK); // bob's own namespace is simply empty
    let (status, value) = harness
        .call(
            "/v1/memory/read",
            scope(json!({
                "tier": "stm",
                "conversation_id": "c1",
                "actor_user_id": "bob",
                "user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);
}

#[tokio::test]
async fn top_k_is_applied_after_visibility_filter() {
    let harness = harness();
    for index in 0..5 {
        harness
            .write(scope(json!({
                "tier": "stm",
                "conversation_id": format!("c{index}"),
                "content": format!("alice note {index} budget"),
                "actor_user_id": "alice"
            })))
            .await;
    }
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "shared budget note"}),
        ))
        .await;

    for top_k in [1, 2, 3] {
        let hits = harness
            .search(scope(json!({
                "query": "budget",
                "top_k": top_k,
                "actor_user_id": "bob"
            })))
            .await;
        assert_eq!(hits.len(), 1, "top_k={top_k}");
        assert_eq!(hits[0]["tier"], "semantic");
    }

    let hits = harness
        .search(scope(json!({
            "query": "budget",
            "top_k": 1000,
            "actor_user_id": "alice"
        })))
        .await;
    assert_eq!(hits.len(), 6);

    // clamped at the lower bound too
    let hits = harness
        .search(scope(
            json!({"query": "budget", "top_k": 0, "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(hits.len(), 1);
}

#[tokio::test]
async fn search_filters_apply_server_side() {
    let harness = harness();
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "alpha filter note"}),
        ))
        .await;
    harness
        .write(scope(json!({
            "tier": "graph",
            "content": "alpha filter edge",
            "metadata": {"subject": "a", "relation": "r", "obj": "b"}
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "semantic",
            "content": "alpha filter scoped",
            "scope": "user"
        })))
        .await;

    let hits = harness
        .search(scope(json!({"query": "alpha filter", "tiers": ["graph"]})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["tier"], "graph");

    let hits = harness
        .search(scope(json!({
            "query": "alpha filter",
            "memory_kinds": ["semantic_fact"],
            "scopes": ["user"]
        })))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["scope"], "user");

    let hits = harness
        .search(scope(json!({
            "query": "alpha filter",
            "path_prefixes": ["graph/relations/"]
        })))
        .await;
    assert_eq!(hits.len(), 1);

    let (status, value) = harness
        .call(
            "/v1/memory/search",
            scope(json!({"query": "alpha", "tiers": ["nope"]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(value["code"], 422);

    let (status, _) = harness
        .call(
            "/v1/memory/search",
            scope(json!({"query": "alpha", "path_prefixes": ["../etc"]})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

// ---------------------------------------------------------------- read / get / delete

#[tokio::test]
async fn read_shapes_per_tier() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "turn one",
            "actor_user_id": "alice",
            "metadata": {"stm_summary": {"final_answer": "one"}}
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "turn two",
            "actor_user_id": "alice",
            "metadata": {"stm_summary": {"final_answer": "two"}}
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t1",
            "actor_user_id": "alice",
            "content": "```json\n{\"step\":2}\n```"
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "graph",
            "metadata": {"subject": "甲", "relation": "喜欢", "obj": "茶"}
        })))
        .await;

    let stm = harness
        .read(scope(
            json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(
        stm,
        json!([{"final_answer": "one"}, {"final_answer": "two"}])
    );

    let stm_limited = harness
        .read(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "actor_user_id": "alice",
            "limit": 1
        })))
        .await;
    assert_eq!(stm_limited, json!([{"final_answer": "two"}]));

    let wm = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(wm, json!({"step": 2}));

    let wm_missing = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "nope", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(wm_missing, Value::Null);

    let graph = harness
        .read(scope(json!({"tier": "graph", "query": "甲"})))
        .await;
    assert_eq!(graph["hits"].as_array().unwrap().len(), 1);
    assert_eq!(graph["hits"][0]["tier"], "graph");
    assert_eq!(graph["hits"][0]["memory_kind"], "kg_relation");

    let (status, value) = harness
        .call("/v1/memory/read", scope(json!({"tier": "semantic"})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        value["message"],
        "semantic memories are read through search"
    );

    let (status, _) = harness
        .call("/v1/memory/read", scope(json!({"tier": "graph"})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn read_graph_forwards_actor_identity() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "graph",
            "content": "alice private graph keyword",
            "actor_user_id": "alice",
            "metadata": {"subject": "alice", "relation": "knows", "obj": "bob", "user_id": "alice"}
        })))
        .await;
    // A graph entry is shared, but the forwarded actor still has to reach the
    // search path with the same identity the caller used.
    let shared = harness
        .read(scope(
            json!({"tier": "graph", "query": "graph keyword", "actor_user_id": "bob"}),
        ))
        .await;
    assert_eq!(shared["hits"].as_array().unwrap().len(), 1);

    let hits = harness
        .search(scope(
            json!({"query": "graph keyword", "actor_user_id": "bob"}),
        ))
        .await;
    assert_eq!(hits.len(), 1);
}

#[tokio::test]
async fn get_returns_file_content_and_enforces_isolation() {
    let harness = harness();
    let stm = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "alice private line",
            "actor_user_id": "alice"
        })))
        .await;
    let semantic = harness
        .write(scope(json!({"tier": "semantic", "content": "shared line"})))
        .await;

    let (status, value) = harness
        .call(
            "/v1/memory/get",
            scope(json!({"path": semantic["path"].clone(), "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["status"], "success");
    assert_eq!(value["data"]["path"], semantic["path"]);
    assert!(value["data"]["content"]
        .as_str()
        .unwrap()
        .starts_with("<!-- am:entry {"));
    assert!(value["data"]["content"]
        .as_str()
        .unwrap()
        .contains("shared line"));

    // line window
    let (status, value) = harness
        .call(
            "/v1/memory/get",
            scope(json!({
                "path": semantic["path"].clone(),
                "start_line": 2,
                "max_lines": 1,
                "actor_user_id": "bob"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["content"], "shared line");

    // private file by another actor -> 403
    let (status, value) = harness
        .call(
            "/v1/memory/get",
            scope(json!({"path": stm["path"].clone(), "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);

    // owner and admin may read it
    let (status, _) = harness
        .call(
            "/v1/memory/get",
            scope(json!({"path": stm["path"].clone(), "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _) = harness
        .call(
            "/v1/memory/get",
            scope(json!({
                "path": stm["path"].clone(),
                "actor_user_id": "root",
                "actor_role": "admin"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn get_rejects_path_traversal() {
    let harness = harness();
    harness
        .write(scope(json!({"tier": "semantic", "content": "x"})))
        .await;
    for path in [
        "../escape.md",
        "/etc/passwd",
        "memory/../../etc/passwd.md",
        "..",
        "memory/./x.md",
        "memory/x.txt",
        "",
    ] {
        let (status, value) = harness
            .call("/v1/memory/get", scope(json!({"path": path})))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{path:?}");
        assert_eq!(value["code"], 422, "{path:?}");
    }

    let (status, value) = harness
        .call(
            "/v1/memory/get",
            scope(json!({"path": "memory/1999-01-01.md"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(value["code"], 404);
}

#[tokio::test]
async fn get_rejects_symlink_escape() {
    let harness = harness();
    harness
        .write(scope(json!({"tier": "semantic", "content": "x"})))
        .await;
    let outside = harness._dir.path().join("outside.md");
    std::fs::write(&outside, "secret").unwrap();
    let inside = harness._dir.path().join("tenant-a/ws-1/memory/link.md");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, &inside).unwrap();

    let (status, value) = harness
        .call("/v1/memory/get", scope(json!({"path": "memory/link.md"})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(value["code"], 422);
}

#[tokio::test]
async fn delete_by_path_compacts_files_and_index() {
    let harness = harness();
    let first = harness
        .write(scope(
            json!({"tier": "semantic", "content": "delete me one"}),
        ))
        .await;
    let second = harness
        .write(scope(
            json!({"tier": "semantic", "content": "delete me two"}),
        ))
        .await;
    // A different tier lands in a different file, so the untouched-file check is
    // meaningful (semantic entries of the same day share one file).
    let keep = harness
        .write(scope(json!({
            "tier": "graph",
            "content": "keep me",
            "metadata": {"subject": "k", "relation": "r", "obj": "v"}
        })))
        .await;
    let shared_path = first["path"].clone();
    assert_eq!(second["path"], shared_path);
    assert_ne!(keep["path"], shared_path);

    // one entry by id
    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": shared_path.clone(), "entry_id": first["entry_id"].clone()})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value, json!({"status": "success", "data": {"deleted": 1}}));

    // Queries are OR-of-tokens ranked by BM25, so search a token that only the
    // deleted entries carry ("me" also occurs in "keep me").
    let hits = harness.search(scope(json!({"query": "delete"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], second["entry_id"]);

    // remaining entry of the file
    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": shared_path.clone()})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 1);
    assert!(harness
        .search(scope(json!({"query": "delete"})))
        .await
        .is_empty());

    // the untouched file is still there, with its line numbers intact
    let hits = harness.search(scope(json!({"query": "keep me"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], keep["entry_id"]);
    assert_eq!(hits[0]["path"], keep["path"]);
    assert_eq!(hits[0]["line"], keep["line_start"]);

    // deleting a missing path is a no-op
    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": "memory/1999-01-01.md"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 0);

    // by entry id alone
    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"entry_id": keep["entry_id"].clone()})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 1);
}

#[tokio::test]
async fn delete_by_path_enforces_isolation_and_path_rules() {
    let harness = harness();
    let stm = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "alice private",
            "actor_user_id": "alice"
        })))
        .await;

    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": stm["path"].clone(), "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);

    let (status, _) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": "../escape.md"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (status, value) = harness
        .call("/v1/memory/delete_by_path", scope(json!({})))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(value["code"], 400);

    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"entry_id": "does-not-exist"})),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(value["code"], 404);

    // owner may delete
    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": stm["path"].clone(), "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 1);
}

#[tokio::test]
async fn preference_upsert_and_delete_leave_a_consistent_file() {
    let harness = harness();
    for (key, value) in [("lang", "zh"), ("theme", "dark")] {
        harness
            .write(scope(json!({
                "tier": "preferences",
                "actor_user_id": "alice",
                "metadata": {"key": key, "value": value}
            })))
            .await;
    }
    let (status, value) = harness
        .call(
            "/v1/memory/delete_by_path",
            scope(json!({"path": "preferences/alice.md", "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 2);

    let listing = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(listing, json!({}));
}

// ------------------------------------------------- AMF gateway contract gaps

#[tokio::test]
async fn delete_alias_matches_delete_by_path() {
    let harness = harness();
    let first = harness
        .write(scope(json!({"tier": "semantic", "content": "alias one"})))
        .await;
    let second = harness
        .write(scope(json!({"tier": "semantic", "content": "alias two"})))
        .await;
    let path = first["path"].clone();
    assert_eq!(second["path"], path);

    // AMF sends `path` as a string plus optional key/entry_id/actor fields.
    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({
                "path": path.clone(),
                "key": null,
                "entry_id": first["entry_id"].clone(),
                "actor_user_id": "alice",
                "actor_role": "user"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value, json!({"status": "success", "data": {"deleted": 1}}));
    let hits = harness.search(scope(json!({"query": "alias"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], second["entry_id"]);

    // Whole file, same response as delete_by_path.
    let (status, value) = harness
        .call("/v1/memory/delete", scope(json!({"path": path.clone()})))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value, json!({"status": "success", "data": {"deleted": 1}}));
    assert!(harness
        .search(scope(json!({"query": "alias"})))
        .await
        .is_empty());
}

#[tokio::test]
async fn delete_alias_accepts_an_empty_path_with_an_entry_id() {
    let harness = harness();
    let entry = harness
        .write(scope(json!({"tier": "semantic", "content": "by id only"})))
        .await;

    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({"path": "", "entry_id": entry["entry_id"].clone()})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 1);
    assert!(harness
        .search(scope(json!({"query": "by id only"})))
        .await
        .is_empty());

    // Nothing to delete by and no selector is a 400, like delete_by_path.
    let (status, value) = harness
        .call("/v1/memory/delete", scope(json!({"path": ""})))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(value["code"], 400);

    // Path rules still apply.
    let (status, value) = harness
        .call("/v1/memory/delete", scope(json!({"path": "../escape.md"})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(value["code"], 422);
}

#[tokio::test]
async fn delete_alias_enforces_private_scope() {
    let harness = harness();
    let stm = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "alice private",
            "actor_user_id": "alice"
        })))
        .await;

    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({"path": stm["path"].clone(), "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);

    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({"path": stm["path"].clone(), "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["deleted"], 1);
}

#[tokio::test]
async fn stats_counts_come_from_the_index() {
    let harness = harness();
    let (status, value) = harness.call("/v1/memory/stats", scope(json!({}))).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["status"], "success");
    assert_eq!(value["data"]["entries"], 0);
    assert_eq!(value["data"]["by_tier"], json!({}));
    assert_eq!(value["data"]["files"], 0);
    assert_eq!(value["data"]["index"]["ok"], true);
    assert_eq!(value["data"]["index"]["vector_enabled"], false);

    harness
        .write(scope(json!({"tier": "semantic", "content": "fact one"})))
        .await;
    harness
        .write(scope(json!({"tier": "semantic", "content": "fact two"})))
        .await;
    harness
        .write(scope(json!({
            "tier": "graph",
            "content": "- (a) -[r]-> (b)",
            "metadata": {"subject": "a", "relation": "r", "obj": "b"}
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "turn",
            "actor_user_id": "alice",
            "scope": "user"
        })))
        .await;

    let (status, value) = harness.call("/v1/memory/stats", scope(json!({}))).await;
    assert_eq!(status, StatusCode::OK);
    let data = &value["data"];
    assert_eq!(data["entries"], 4);
    assert_eq!(
        data["by_tier"],
        json!({"graph": 1, "semantic": 2, "stm": 1})
    );
    assert_eq!(data["by_scope"], json!({"project": 3, "user": 1}));
    assert_eq!(
        data["by_memory_kind"],
        json!({"kg_relation": 1, "semantic_fact": 2, "stm_summary": 1})
    );
    assert_eq!(data["files"], 3);
    assert!(data["index"]["schema_version"].as_i64().unwrap() >= 1);

    // Stats are per workspace.
    let (status, value) = harness
        .call(
            "/v1/memory/stats",
            json!({"tenant_id": "tenant-a", "workspace_id": "other"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["entries"], 0);
}

#[tokio::test]
async fn stats_requires_scope_and_auth() {
    let harness = harness();
    let (status, value) = harness
        .post("/v1/memory/stats", None, scope(json!({})))
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(value["code"], 401);

    let (status, value) = harness
        .call("/v1/memory/stats", json!({"workspace_id": "ws-1"}))
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(value["code"], 400);
}

#[tokio::test]
async fn rebuild_reindexes_from_markdown() {
    let harness = harness();
    let kept = harness
        .write(scope(
            json!({"tier": "semantic", "content": "rebuild alpha"}),
        ))
        .await;
    let graph = harness
        .write(scope(json!({
            "tier": "graph",
            "content": "- (x) -[rel]-> (y)",
            "metadata": {"subject": "x", "relation": "rel", "obj": "y"}
        })))
        .await;
    let stm = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "rebuild beta",
            "actor_user_id": "alice"
        })))
        .await;

    // An entry written straight to disk (out of band) is not in the index yet.
    let root = harness._dir.path().join("tenant-a").join("ws-1");
    std::fs::create_dir_all(root.join("memory")).unwrap();
    let mut metadata = byrag_memory::byrag_types::Metadata::new();
    metadata.insert("id".into(), json!("external-entry"));
    metadata.insert("created_at".into(), json!("2026-01-01T00:00:00+00:00"));
    metadata.insert("tier".into(), json!("semantic"));
    metadata.insert("scope".into(), json!("project"));
    let external = root.join("memory").join("external.md");
    std::fs::write(
        &external,
        byrag_memory::byrag_types::format_entry(&metadata, "outofband 外部写入"),
    )
    .unwrap();
    assert!(harness
        .search(scope(json!({"query": "outofband"})))
        .await
        .is_empty());

    let (status, value) = harness
        .call("/v1/memory/index/rebuild", scope(json!({})))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["status"], "success");
    assert_eq!(value["data"]["rebuilt"], 4);
    assert_eq!(value["data"]["vector_upserted"], 0);
    assert_eq!(value["data"]["vector_failed"], false);

    let hits = harness
        .search(scope(json!({"query": "rebuild alpha"})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], kept["entry_id"]);
    let hits = harness.search(scope(json!({"query": "rel"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], graph["entry_id"]);
    let hits = harness.search(scope(json!({"query": "外部写入"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], "external-entry");
    // Private entries stay private after a rebuild. ("rebuild" is OR-matched, so
    // bob also sees the shared entry that carries the token.)
    let hits = harness
        .search(scope(
            json!({"query": "rebuild beta", "actor_user_id": "bob"}),
        ))
        .await;
    let ids: Vec<&str> = hits
        .iter()
        .map(|hit| hit["entry_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec![kept["entry_id"].as_str().unwrap()]);
    let hits = harness
        .search(scope(
            json!({"query": "rebuild beta", "actor_user_id": "alice"}),
        ))
        .await;
    let ids: Vec<&str> = hits
        .iter()
        .map(|hit| hit["entry_id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&stm["entry_id"].as_str().unwrap()), "{ids:?}");

    let (_, stats) = harness.call("/v1/memory/stats", scope(json!({}))).await;
    assert_eq!(stats["data"]["entries"], 4);
    assert_eq!(stats["data"]["files"], 4);

    // A file removed on disk leaves no stale row behind.
    std::fs::remove_file(&external).unwrap();
    let (status, value) = harness
        .call("/v1/memory/index/rebuild", scope(json!({})))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["rebuilt"], 3);
    assert!(harness
        .search(scope(json!({"query": "外部写入"})))
        .await
        .is_empty());

    // An empty workspace rebuilds to zero.
    let (status, value) = harness
        .call(
            "/v1/memory/index/rebuild",
            json!({"tenant_id": "tenant-a", "workspace_id": "empty"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(value["data"]["rebuilt"], 0);
}

#[tokio::test]
async fn status_reports_service_vector_and_data_root() {
    let harness = harness();
    // The harness `get` helper sends no service key, so this must be rejected.
    let (status, _) = harness.get("/v1/memory/status").await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let request = Request::builder()
        .method("GET")
        .uri("/v1/memory/status")
        .header("x-agent-memory-service-key", KEY)
        .body(Body::empty())
        .unwrap();
    let response = harness.router.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["status"], "success");
    let data = &value["data"];
    assert_eq!(data["service"], "byrag-mem");
    assert!(!data["version"].as_str().unwrap().is_empty());
    assert_eq!(data["vector_backend"], "noop");
    assert_eq!(data["vector"], false);
    assert_eq!(data["vector_enabled"], false);
    assert!(!data["data_root"].as_str().unwrap().is_empty());
    assert_eq!(data["workspaces"], 0);
    assert_eq!(data["api_key_configured"], true);
    assert_eq!(data["tenants_configured"], true);
    assert!(data.get("api_key").is_none(), "the key is never returned");

    // AMF status schema.
    assert_eq!(data["mode"], "byrag");
    assert_eq!(data["profile"], "byrag");
    assert_eq!(data["backend"], "byrag_memory");
    assert_eq!(data["store"], true);
    assert_eq!(data["retrieve"], true);
    assert_eq!(data["bulk_retrieve"], true);
    assert_eq!(data["fts"], true);
    assert_eq!(data["degraded"], false);
    assert_eq!(data["upstream"], Value::Null);
    assert_eq!(data["index_rebuild_required"], false);
    assert_eq!(
        data["decision_model"],
        "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
    );
    assert_eq!(data["file_root"], data["data_root"]);
    for key in ["rerank", "decision", "llm"] {
        assert!(data[key].is_boolean(), "{key}");
    }
    for key in ["embedding_model", "rerank_model", "llm_model"] {
        assert!(data[key].is_null() || data[key].is_string(), "{key}");
    }
    assert!(data.get("qdrant_api_key").is_none());
    assert!(data.get("embedding_api_key").is_none());
    assert!(data.get("llm_api_key").is_none());

    harness
        .write(scope(json!({"tier": "semantic", "content": "status"})))
        .await;
    let request = Request::builder()
        .method("GET")
        .uri("/v1/memory/status")
        .header("x-agent-memory-service-key", KEY)
        .body(Body::empty())
        .unwrap();
    let response = harness.router.clone().oneshot(request).await.unwrap();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["data"]["workspaces"], 1);

    let unconfigured = harness_with(None, "*");
    let request = Request::builder()
        .method("GET")
        .uri("/v1/memory/status")
        .body(Body::empty())
        .unwrap();
    let response = unconfigured.router.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn new_endpoints_require_the_service_key() {
    let harness = harness();
    let body = scope(json!({"path": "memory/x.md"}));
    for path in [
        "/v1/memory/delete",
        "/v1/memory/stats",
        "/v1/memory/index/rebuild",
    ] {
        let (status, value) = harness.post(path, None, body.clone()).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
        assert_eq!(value["status"], "error", "{path}");
        assert_eq!(value["code"], 401, "{path}");
    }
}

// ------------------------------------------------- AMF extended write fields

#[tokio::test]
async fn write_accepts_top_level_key_and_value() {
    let harness = harness();
    let data = harness
        .write(scope(json!({
            "tier": "preferences",
            "key": "语言 偏好",
            "value": "中文",
            "actor_user_id": "alice",
            "scope": "user"
        })))
        .await;
    assert_eq!(data["path"], "preferences/alice.md");

    let stored = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stored, json!({"语言 偏好": "中文"}));

    // metadata keeps precedence over the top-level fields.
    harness
        .write(scope(json!({
            "tier": "preferences",
            "key": "top",
            "value": "top-value",
            "metadata": {"key": "theme", "value": "dark"},
            "actor_user_id": "alice",
            "scope": "user"
        })))
        .await;
    let stored = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stored, json!({"语言 偏好": "中文", "theme": "dark"}));

    // Without a key anywhere it is still a 422.
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({"tier": "preferences", "value": "x", "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(value["code"], 422);
}

#[tokio::test]
async fn write_accepts_top_level_graph_triple() {
    let harness = harness();
    let data = harness
        .write(scope(json!({
            "tier": "graph",
            "subject": "甲",
            "relation": "喜欢",
            "obj": "茶"
        })))
        .await;
    assert!(data["path"]
        .as_str()
        .unwrap()
        .starts_with("graph/relations/"));

    let hits = harness.search(scope(json!({"query": "甲 喜欢"}))).await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["snippet"], "甲 -[喜欢]-> 茶");
    assert_eq!(hits[0]["metadata"]["subject"], "甲");
    assert_eq!(hits[0]["memory_kind"], "kg_relation");
}

#[tokio::test]
async fn write_accepts_top_level_state() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t1",
            "state": {"step": 3, "note": "半途"},
            "actor_user_id": "alice"
        })))
        .await;
    let state = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(state, json!({"step": 3, "note": "半途"}));

    // Content JSON is still honoured when `state` is absent.
    harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t2",
            "content": "{\"done\":true}",
            "actor_user_id": "alice"
        })))
        .await;
    let state = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t2", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(state, json!({"done": true}));
}

#[tokio::test]
async fn write_user_id_is_an_alternative_owner_when_actor_is_absent() {
    let harness = harness();
    // actor_user_id absent: `user_id` identifies the caller.
    let data = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "content": "written with user_id",
            "user_id": "alice"
        })))
        .await;
    assert_eq!(data["path"], "stm/alice/c1.md");
    let items = harness
        .read(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "user_id": "alice",
            "actor_user_id": "alice"
        })))
        .await;
    assert_eq!(items.as_array().unwrap().len(), 1);

    // Precedence: actor_user_id > user_id. The conflicting `user_id` is ignored,
    // so the entry lands in the actor's own namespace.
    let data = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c2",
            "content": "actor wins",
            "user_id": "bob",
            "actor_user_id": "alice"
        })))
        .await;
    assert_eq!(data["path"], "stm/alice/c2.md");
    assert!(harness
        .read(scope(
            json!({"tier": "stm", "conversation_id": "c2", "actor_user_id": "bob"})
        ))
        .await
        .as_array()
        .unwrap()
        .is_empty());

    // `metadata.user_id` is a requested owner, not an identity: it must equal
    // the caller unless the caller is privileged.
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({
                "tier": "stm",
                "conversation_id": "c3",
                "content": "x",
                "metadata": {"user_id": "bob"},
                "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);

    // Neither identity is still a 422 for a private tier.
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({"tier": "stm", "conversation_id": "c4", "content": "x"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(value["code"], 422);

    // A `user_id` naming another user than an explicit `actor_user_id` is still
    // 403; when no `actor_user_id` is given, `user_id` is the identity fallback,
    // stored under an encoded folder inside data_root.
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({
                "tier": "stm",
                "conversation_id": "c5",
                "content": "x",
                "actor_user_id": "alice",
                "metadata": {"user_id": "../etc"}
            })),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);

    let traversal = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c5",
            "content": "x",
            "user_id": "../etc"
        })))
        .await;
    assert_eq!(traversal["path"], "stm/%2E%2E%2Fetc/c5.md");
    assert!(harness
        ._dir
        .path()
        .join("tenant-a/ws-1/stm/%2E%2E%2Fetc/c5.md")
        .is_file());
    assert!(!harness._dir.path().join("etc").exists());

    let (status, _value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({
                "tier": "stm",
                "conversation_id": "c5",
                "content": "x",
                "actor_user_id": "a".repeat(201),
                "user_id": "a".repeat(201)
            })),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // A privileged actor names another owner through `metadata.user_id` (the
    // top-level `user_id` stays an identity fallback and loses to actor_user_id).
    let data = harness
        .write(scope(json!({
            "tier": "stm",
            "conversation_id": "c6",
            "content": "for bob",
            "user_id": "bob",
            "metadata": {"user_id": "bob"},
            "actor_user_id": "root",
            "actor_role": "admin"
        })))
        .await;
    assert_eq!(data["path"], "stm/bob/c6.md");
}

#[tokio::test]
async fn write_ttl_expires_working_memory() {
    let harness = harness();
    let data = harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t1",
            "state": {"step": 1},
            "ttl_s": 3600,
            "actor_user_id": "alice"
        })))
        .await;
    let expires = data["entry_id"].clone();
    assert!(!expires.as_str().unwrap().is_empty());

    let state = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(state, json!({"step": 1}));

    // The stored entry carries the absolute deadline.
    let hits = harness
        .search(scope(json!({"query": "step", "actor_user_id": "alice"})))
        .await;
    assert_eq!(hits.len(), 1);
    let expires_at = hits[0]["metadata"]["expires_at_s"].as_f64().unwrap();
    let created = chrono::DateTime::parse_from_rfc3339(hits[0]["created_at"].as_str().unwrap())
        .unwrap()
        .timestamp() as f64;
    assert!(
        (expires_at - (created + 3600.0)).abs() < 1.0,
        "{expires_at}"
    );

    // A non-positive or non-integer ttl is rejected.
    for ttl in [json!(0), json!(-1)] {
        let (status, value) = harness
            .call(
                "/v1/memory/write",
                scope(json!({
                    "tier": "wm", "task_id": "t2", "state": {}, "ttl_s": ttl,
                    "actor_user_id": "alice"
                })),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{ttl}");
        assert!(value["message"].as_str().unwrap().contains("ttl_s"));
    }
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({
                "tier": "wm", "task_id": "t2", "state": {}, "ttl_s": "soon",
                "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(value["code"], 422);
}

#[tokio::test]
async fn expired_working_memory_reads_as_null() {
    use std::time::{SystemTime, UNIX_EPOCH};

    let harness = harness();
    // `ttl_s` is added to `created_at`, so an entry created in the past with a
    // short ttl is already expired.
    let past = chrono::Utc::now() - chrono::Duration::seconds(120);
    let created_at = past.to_rfc3339_opts(chrono::SecondsFormat::Secs, false);
    let (status, value) = harness
        .call(
            "/v1/memory/write",
            scope(json!({
                "tier": "wm",
                "task_id": "t1",
                "state": {"step": 1},
                "ttl_s": 30,
                "actor_user_id": "alice",
                "metadata": {"created_at": created_at}
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert!(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
            > past.timestamp() + 30
    );

    let state = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(state, Value::Null);

    // Without a ttl the same read returns the state.
    harness
        .write(scope(json!({
            "tier": "wm",
            "task_id": "t2",
            "state": {"step": 1},
            "actor_user_id": "alice"
        })))
        .await;
    let state = harness
        .read(scope(
            json!({"tier": "wm", "task_id": "t2", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(state, json!({"step": 1}));
}

#[tokio::test]
async fn search_hits_carry_every_amf_index_hit_field() {
    let harness = harness();
    harness
        .write(scope(json!({
            "tier": "semantic",
            "content": "用户偏好使用中文回答",
            "metadata": {"source": "test"}
        })))
        .await;
    let hits = harness.search(scope(json!({"query": "中文回答"}))).await;
    assert_eq!(hits.len(), 1);
    let hit = &hits[0];
    assert!(hit["score"].as_f64().is_some());
    assert!(hit["snippet"].as_str().is_some());
    assert!(hit["path"].as_str().is_some());
    assert!(hit["line"].as_i64().is_some());
    assert!(hit["entry_id"].as_str().is_some());
    assert!(hit["tier"].as_str().is_some());
    assert!(hit["scope"].as_str().is_some());
    assert!(hit["memory_kind"].as_str().is_some());
    assert!(hit["created_at"].as_str().is_some());
    assert!(hit["metadata"].is_object());

    // The AMF IndexHit shape deserializes from the response as-is.
    let amf_hit: AmfIndexHit = serde_json::from_value(hit.clone()).unwrap();
    assert!(amf_hit.score > 0.0);
    assert!(amf_hit.snippet.contains("中文回答"));
    assert!(amf_hit.path.ends_with(".md"));
    assert_eq!(amf_hit.line, 1);
    assert!(amf_hit.entry_id.is_some());
    assert_eq!(amf_hit.tier.as_deref(), Some("semantic"));
    assert_eq!(amf_hit.scope.as_deref(), Some("project"));
    assert!(amf_hit.created_at.is_some());
    assert_eq!(amf_hit.metadata["source"], "test");
}

/// The subset of AMF's `IndexHit` the gateway reads (plus `memory_kind`).
#[derive(serde::Deserialize)]
struct AmfIndexHit {
    score: f64,
    snippet: String,
    path: String,
    line: i64,
    entry_id: Option<String>,
    tier: Option<String>,
    scope: Option<String>,
    created_at: Option<String>,
    metadata: serde_json::Map<String, Value>,
}

#[tokio::test]
async fn delete_alias_key_selector_removes_only_the_matching_entry() {
    let harness = harness();
    for (key, value) in [("语言 偏好", "中文"), ("theme", "dark")] {
        harness
            .write(scope(json!({
                "tier": "preferences",
                "key": key,
                "value": value,
                "actor_user_id": "alice",
                "scope": "user"
            })))
            .await;
    }

    // `key` selects one entry; the other one survives in the same file.
    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({
                "path": "preferences/alice.md",
                "key": "theme",
                "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["data"]["deleted"], 1);
    let stored = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stored, json!({"语言 偏好": "中文"}));

    // A key that is not in the file deletes nothing (the file is left alone).
    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({
                "path": "preferences/alice.md",
                "key": "missing",
                "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["data"]["deleted"], 0);
    let stored = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stored, json!({"语言 偏好": "中文"}));

    // Whitespace is normalized the same way as on write.
    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({
                "path": "preferences/alice.md",
                "key": "  语言   偏好 ",
                "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["data"]["deleted"], 1);
    let stored = harness
        .read(scope(
            json!({"tier": "preferences", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stored, json!({}));

    // Another actor's file is still off limits.
    harness
        .write(scope(json!({
            "tier": "preferences", "key": "k", "value": "v",
            "actor_user_id": "bob", "scope": "user"
        })))
        .await;
    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({"path": "preferences/bob.md", "key": "k", "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(value["code"], 403);

    // `key` without a path selects nothing.
    let (status, value) = harness
        .call(
            "/v1/memory/delete",
            scope(json!({"path": "", "key": "k", "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(value["code"], 400);
}

#[tokio::test]
async fn simple_mode_runs_fts_only_without_any_vector_configuration() {
    // BY_RAG "simple" mode: no Qdrant, no embedding endpoint, no model services.
    for name in [
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "EMBEDDING_BASE_URL",
        "EMBEDDING_API_KEY",
        "RERANK_BASE_URL",
        "LLM_BASE_URL",
        "DECISION_API_URL",
    ] {
        assert!(
            std::env::var(name).is_err(),
            "{name} must not be set for the simple-mode test"
        );
    }
    let harness = harness();

    harness
        .write(scope(
            json!({"tier": "semantic", "content": "用户偏好使用中文回答"}),
        ))
        .await;
    // The `stm` entry is owner-scoped: it must stay invisible to a search that
    // sends no actor, which also proves the FTS path enforces isolation.
    harness
        .write(scope(json!({
            "tier": "stm", "conversation_id": "c1", "content": "英文 turn about latency",
            "actor_user_id": "alice"
        })))
        .await;

    // Chinese and English recall work with no vector backend.
    let hits = harness.search(scope(json!({"query": "中文回答"}))).await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["snippet"].as_str().unwrap().contains("中文回答"));
    let hits = harness
        .search(scope(json!({"query": "latency", "actor_user_id": "alice"})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["tier"], "stm");
    let hits = harness
        .search(scope(json!({"query": "latency", "actor_user_id": "bob"})))
        .await;
    assert!(hits.is_empty());

    let request = Request::builder()
        .method("GET")
        .uri("/v1/memory/status")
        .header("x-agent-memory-service-key", KEY)
        .body(Body::empty())
        .unwrap();
    let response = harness.router.clone().oneshot(request).await.unwrap();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let status: Value = serde_json::from_slice(&bytes).unwrap();
    let data = &status["data"];
    assert_eq!(data["mode"], "byrag");
    assert_eq!(data["profile"], "byrag");
    assert_eq!(data["vector"], false);
    assert_eq!(data["vector_enabled"], false);
    assert_eq!(data["vector_backend"], "noop");
    assert_eq!(data["fts"], true);
    assert_eq!(data["store"], true);
    assert_eq!(data["retrieve"], true);
    assert_eq!(data["bulk_retrieve"], true);
    assert_eq!(data["degraded"], false);
    assert_eq!(data["rerank"], false);
    assert_eq!(data["decision"], false);
    assert_eq!(data["llm"], false);
    assert_eq!(data["embedding_model"], Value::Null);
    assert_eq!(data["rerank_model"], Value::Null);
    assert_eq!(data["llm_model"], Value::Null);

    let (status_code, body) = harness.get("/health").await;
    assert_eq!(status_code, StatusCode::OK);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "healthy");
    assert_eq!(health["checks"]["vector"], false);
    assert_eq!(health["checks"]["fts"], true);
    assert_eq!(health["checks"]["store"], true);
    assert_eq!(health["checks"]["retrieve"], true);
    assert_eq!(health["degraded"], false);
}

#[tokio::test]
async fn scope_accepts_open_labels_including_distill_conversation_and_orchestration() {
    let harness = harness();
    // Exact payload shape written by AMF amf-distill-worker for STM summaries:
    // scope = "conversation" (Python FileFirstWriteRequest.scope is plain `str`).
    let stm = harness
        .write(scope(json!({
            "tier": "stm",
            "scope": "conversation",
            "conversation_id": "conv_distill_1",
            "actor_user_id": "alice",
            "content": "STM distilled checkpoint: team chose microservices architecture"
        })))
        .await;
    assert_eq!(stm["path"], "stm/alice/conv_distill_1.md");

    let orch = harness
        .write(scope(json!({
            "tier": "semantic",
            "scope": "orchestration",
            "content": "orchestration_plan_tagged: parallel worker delegation rules"
        })))
        .await;
    assert!(orch["entry_id"].is_string());

    // Stored and searchable with exact scope tag round-trip
    let read = harness
        .post(
            "/v1/memory/read",
            Some(KEY),
            scope(json!({"tier": "stm", "conversation_id": "conv_distill_1", "actor_user_id": "alice", "scopes": ["conversation"]})),
        )
        .await;
    assert_eq!(read.0, StatusCode::OK, "{read:?}");

    let hits = harness
        .search(scope(json!({"query": "distilled checkpoint microservices", "scopes": ["conversation"], "actor_user_id": "alice"})))
        .await;
    assert_eq!(
        hits.len(),
        1,
        "scope=conversation filter must find the STM entry: {hits:?}"
    );
    assert_eq!(hits[0]["scope"], "conversation");
    assert_eq!(hits[0]["tier"], "stm");

    let orch_hits = harness
        .search(scope(
            json!({"query": "orchestration_plan_tagged", "scopes": ["orchestration"]}),
        ))
        .await;
    assert_eq!(orch_hits.len(), 1, "{orch_hits:?}");
    assert_eq!(orch_hits[0]["scope"], "orchestration");

    // Filtering by another scope must not leak the entry
    let wrong_scope = harness
        .search(scope(
            json!({"query": "orchestration_plan_tagged", "scopes": ["project"]}),
        ))
        .await;
    assert_eq!(wrong_scope.len(), 0);

    // Default omitted scope still becomes "project" and equals Scope::Project on wire
    let def = harness
        .write(scope(
            json!({"tier": "semantic", "content": "default_scope_probe"}),
        ))
        .await;
    assert!(def["entry_id"].is_string());
    let def_hits = harness
        .search(scope(
            json!({"query": "default_scope_probe", "scopes": ["project"]}),
        ))
        .await;
    assert_eq!(def_hits.len(), 1);
    assert_eq!(def_hits[0]["scope"], "project");
}
