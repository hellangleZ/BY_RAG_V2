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
    assert!(data["created_at"].as_str().unwrap().ends_with("Z"));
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
            json!({"tier": "wm", "content": "{}", "task_id": "t1"}),
            "Unsupported tier",
        ),
        (
            json!({"tier": "wm", "task_id": "t1", "state": {"a": 1}}),
            "Unsupported tier",
        ),
        (
            json!({"tier": "graph", "content": "x", "subject": "a", "relation": "r", "obj": "b"}),
            "Unsupported tier",
        ),
        (
            json!({"tier": "graph", "metadata": {"subject": "甲", "relation": "喜欢", "obj": "茶"}}),
            "Unsupported tier",
        ),
        (json!({"tier": "semantic"}), "text"),
        (
            json!({"tier": "stm", "content": "x", "actor_user_id": "alice"}),
            "conversation_id",
        ),
        (
            json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "alice"}),
            "summary",
        ),
        (
            json!({"tier": "preferences", "actor_user_id": "alice"}),
            "key",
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
        (
            json!({"tier": "semantic", "content": "x", "target": "wm"}),
            "Unsupported target",
        ),
        (
            json!({"tier": "stm", "conversation_id": "c1", "content": "x", "actor_user_id": "alice", "target": "graph"}),
            "Unsupported target",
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
async fn removed_wm_graph_tiers_and_targets_rejected_422_everywhere() {
    let harness = harness();

    // /write: wm/graph always 422 with Unsupported tier, even with task_id/target/metadata.
    for body in [
        json!({"tier": "wm", "task_id": "t1", "content": "state", "actor_user_id": "alice"}),
        json!({"tier": "graph", "content": "- (a)-[r]->(b)", "actor_user_id": "alice"}),
        json!({"tier": "preferences", "key": "k", "value": "v", "target": "wm", "actor_user_id": "alice"}),
        json!({"tier": "semantic", "content": "fact", "target": "graph"}),
    ] {
        let (status, value) = harness.call("/v1/memory/write", scope(body)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
        assert!(value["message"].as_str().unwrap().contains("Unsupported"));
    }

    // /read: wm/graph -> 422 Unsupported tier; target wm/graph -> 422.
    for body in [
        json!({"tier": "wm", "task_id": "t1", "actor_user_id": "alice"}),
        json!({"tier": "graph", "query": "a", "actor_user_id": "alice"}),
        json!({"tier": "stm", "conversation_id": "c", "target": "wm", "actor_user_id": "alice"}),
        json!({"tier": "preferences", "target": "graph", "actor_user_id": "alice"}),
    ] {
        let (status, value) = harness.call("/v1/memory/read", scope(body)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(
            value["message"].as_str().unwrap().contains("Unsupported"),
            "{value}"
        );
    }

    // /search: explicit tiers containing wm or graph -> 422; omitted tiers searches the 3 supported tiers.
    for tiers in [
        json!(["wm"]),
        json!(["graph"]),
        json!(["semantic", "wm"]),
        json!(["preferences", "graph"]),
    ] {
        let (status, value) = harness
            .call(
                "/v1/memory/search",
                scope(json!({"query": "x", "tiers": tiers})),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{tiers}");
        assert!(
            value["message"]
                .as_str()
                .unwrap()
                .starts_with("Unsupported tier:"),
            "{value}"
        );
    }
    let (status, _) = harness
        .call(
            "/v1/memory/search",
            scope(json!({"query": "x", "target": "wm"})),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Default (omitted tiers) only searches preferences/semantic/stm.
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "defaultsearchtoken fact"}),
        ))
        .await;
    harness.write(scope(json!({
        "tier": "stm", "conversation_id": "dc", "content": "defaultsearchtoken stm", "actor_user_id": "alice"
    }))).await;
    harness.write(scope(json!({
        "tier": "preferences", "key": "defaultsearchtoken", "value": "pref-val", "actor_user_id": "alice"
    }))).await;
    let hits = harness
        .search(scope(
            json!({"query": "defaultsearchtoken", "actor_user_id": "alice", "top_k": 20}),
        ))
        .await;
    let mut found: Vec<&str> = hits.iter().map(|h| h["tier"].as_str().unwrap()).collect();
    found.sort_unstable();
    assert_eq!(found, ["preferences", "semantic", "stm"]);

    // /retrieve: removed tier lanes report per-lane 422 without poisoning other lanes,
    // and params (exclude_recent_turns, as_of) inside queries[] are forwarded!
    let (status, value) = harness
        .call(
            "/v1/memory/retrieve",
            scope(json!({
                "actor_user_id": "alice",
                "queries": [
                    {"name": "w", "kind": "read", "tier": "wm", "task_id": "t1"},
                    {"name": "g", "kind": "search", "query": "x", "tiers": ["graph"]},
                    {"name": "ok", "kind": "search", "query": "defaultsearchtoken", "tiers": ["semantic"]}
                ]
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = value["data"]["results"].as_array().unwrap();
    assert_eq!(results[0]["ok"], false);
    assert_eq!(results[0]["error"]["code"], "422");
    assert!(results[0]["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Unsupported tier"));
    assert_eq!(results[1]["ok"], false);
    assert_eq!(results[1]["error"]["code"], "422");
    assert_eq!(results[2]["ok"], true);
    assert_eq!(results[2]["data"]["hits"].as_array().unwrap().len(), 1);

    // Verify no `wm/` directory was ever created on disk.
    assert!(!harness._dir.path().join("tenant-a/ws-1/wm").exists());
    assert!(!harness._dir.path().join("tenant-a/ws-1/graph").exists());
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
            "data",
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
    assert_eq!(hit["data"]["text"], "用户偏好使用中文回答，喜欢简洁格式");
    assert_eq!(hit["data"]["category"], "fact");
    assert_eq!(hit["data"]["entry_id"], hit["entry_id"]);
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
            "tier": "preferences",
            "actor_user_id": "alice",
            "data": {"key": "lang", "value": "keyword preference"}
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "preferences",
            "actor_user_id": "alice",
            "data": {"key": "theme", "value": "dark keyword"}
        })))
        .await;
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "shared keyword"}),
        ))
        .await;

    let bob_hits = harness
        .search(scope(json!({"query": "keyword", "actor_user_id": "bob"})))
        .await;
    assert_eq!(bob_hits.len(), 1);
    assert_eq!(bob_hits[0]["tier"], "semantic");

    let alice_hits = harness
        .search(scope(json!({"query": "keyword", "actor_user_id": "alice"})))
        .await;
    assert_eq!(alice_hits.len(), 4);

    let anon_hits = harness.search(scope(json!({"query": "keyword"}))).await;
    assert_eq!(anon_hits.len(), 1);
    assert_eq!(anon_hits[0]["tier"], "semantic");

    let admin_hits = harness
        .search(scope(json!({
            "query": "keyword",
            "actor_user_id": "root",
            "actor_role": "admin"
        })))
        .await;
    assert_eq!(admin_hits.len(), 4);

    // bob cannot read alice's stm / preferences
    let own_stm = harness
        .read(scope(
            json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "bob"}),
        ))
        .await;
    assert_eq!(own_stm.as_array().unwrap().len(), 0);
    assert_eq!(
        harness
            .read(scope(
                json!({"tier": "preferences", "actor_user_id": "bob"})
            ))
            .await,
        json!({})
    );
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

    let (status, _) = harness
        .call(
            "/v1/memory/read",
            scope(json!({"tier": "preferences", "user_id": "alice", "actor_user_id": "bob"})),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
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
            "tier": "stm",
            "conversation_id": "cf",
            "actor_user_id": "alice",
            "content": "alpha filter turn"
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
        .search(scope(
            json!({"query": "alpha filter", "tiers": ["stm"], "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["tier"], "stm");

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
            "path_prefixes": ["stm/"]
        })))
        .await;
    assert!(hits
        .iter()
        .all(|h| h["path"].as_str().unwrap().starts_with("stm/")));

    for tiers in [json!(["nope"]), json!(["wm"]), json!(["graph"])] {
        let (status, value) = harness
            .call(
                "/v1/memory/search",
                scope(json!({"query": "alpha", "tiers": tiers})),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(value["code"], 422);
    }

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
            "actor_user_id": "alice",
            "data": {"summary": "two", "covers_from_turn": 2, "covers_to_turn": 2, "key_points": ["k2"]}
        })))
        .await;

    let stm = harness
        .read(scope(
            json!({"tier": "stm", "conversation_id": "c1", "actor_user_id": "alice"}),
        ))
        .await;
    let items = stm.as_array().unwrap();
    assert_eq!(items.len(), 2);
    let expected_keys: std::collections::BTreeSet<String> = byrag_types::STM_DATA_KEYS
        .iter()
        .map(|s| s.to_string())
        .collect();
    for item in items {
        let actual: std::collections::BTreeSet<String> =
            item.as_object().unwrap().keys().cloned().collect();
        assert_eq!(
            actual, expected_keys,
            "stm /read item must have exact 14 keys"
        );
        assert_eq!(item["summary"], item["content"]);
    }
    assert_eq!(items[0]["summary"], "one");
    assert_eq!(items[0]["content"], "one");
    assert_eq!(items[1]["summary"], "two");
    assert_eq!(items[1]["covers_from_turn"], 2);
    assert_eq!(items[1]["covers_to_turn"], 2);
    assert_eq!(items[1]["key_points"], json!(["k2"]));
    assert!(items[1]["entry_id"].is_string());
    assert!(items[1]["created_at"].as_str().unwrap().ends_with('Z'));

    let stm_limited = harness
        .read(scope(json!({
            "tier": "stm",
            "conversation_id": "c1",
            "actor_user_id": "alice",
            "limit": 1
        })))
        .await;
    assert_eq!(stm_limited[0]["summary"], "two");

    for tier in ["semantic", "wm", "graph"] {
        let (status, value) = harness
            .call(
                "/v1/memory/read",
                scope(json!({"tier": tier, "conversation_id": "c1"})),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{tier}");
        if tier == "semantic" {
            assert_eq!(
                value["message"],
                "semantic memories are read through search"
            );
        } else {
            assert!(value["message"]
                .as_str()
                .unwrap()
                .contains("Unsupported tier"));
        }
    }
}

#[tokio::test]
async fn bitemporal_as_of_and_valid_at_queries_are_independent_and_forwarded() {
    let harness = harness();
    // Event happened yesterday 23:40, recorded today (recorded_at ~ now).
    let past_event = "2020-06-01T23:40:00Z";
    let yesterday_late = "2020-06-01T23:59:00Z";
    let yesterday_early = "2020-06-01T22:00:00Z";
    let future_only_from = "2099-01-01T00:00:00Z";

    let written = harness
        .write(scope(json!({
            "tier": "semantic",
            "actor_user_id": "alice",
            "data": {
                "text": "支付网关于 23:40 回滚 v4.2 后恢复",
                "category": "fact",
                "tags": ["payment"],
                "importance": 0.9,
                "source": "distill",
                "occurred_at": past_event
            }
        })))
        .await;
    let entry_id = written["entry_id"].as_str().unwrap().to_string();

    // Write future-effective rule (valid_from in 2099) and expired rule (valid_until in 2019).
    harness
        .write(scope(json!({
            "tier": "semantic",
            "data": {
                "text": "new rule effective monday",
                "valid_from": future_only_from,
                "occurred_at": "2098-12-31T10:00:00Z"
            }
        })))
        .await;

    // 1. Default search (no as_of / valid_at) returns both (valid_from is NOT filtered by default!).
    let hits = harness
        .search(scope(json!({"query": "回滚", "top_k": 10})))
        .await;
    assert_eq!(hits.len(), 1);
    let data = &hits[0]["data"];
    assert_eq!(
        data["occurred_at"], past_event,
        "occurred_at must be stored verbatim in UTC Z"
    );
    assert_ne!(
        data["occurred_at"], data["recorded_at"],
        "event time != record time"
    );
    assert_eq!(hits[0]["metadata"]["occurred_at"], past_event);
    assert_eq!(hits[0]["metadata"]["recorded_at"], data["recorded_at"]);

    // 2. as_of = yesterday 23:59 excludes it (recorded_at is today > as_of — we didn't know it then).
    let hits = harness
        .search(scope(json!({"query": "回滚", "as_of": yesterday_late})))
        .await;
    assert!(
        hits.is_empty(),
        "as_of before recorded_at must exclude fact"
    );

    // 3. valid_at = yesterday 23:59 INCLUDES it (event time <= valid_at) and is independent of as_of!
    let hits = harness
        .search(scope(json!({"query": "回滚", "valid_at": yesterday_late})))
        .await;
    assert_eq!(
        hits.len(),
        1,
        "valid_at after occurred_at must include fact regardless of recorded_at"
    );

    // 4. valid_at = yesterday 22:00 excludes it (occurred_at 23:40 > 22:00).
    let hits = harness
        .search(scope(json!({"query": "回滚", "valid_at": yesterday_early})))
        .await;
    assert!(hits.is_empty());

    // 5. Both together: valid_at yesterday 23:59 passes event check, as_of yesterday 23:59 fails record check.
    let hits = harness
        .search(scope(
            json!({"query": "回滚", "valid_at": yesterday_late, "as_of": yesterday_late}),
        ))
        .await;
    assert!(hits.is_empty());

    // 6. as_of now includes it.
    let now_z = byrag_types::now_z_iso();
    let hits = harness
        .search(scope(json!({"query": "回滚", "as_of": now_z})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], entry_id);

    // 7. valid_from / valid_until window on valid_at: future-effective rule excluded before 2099, included after.
    let future_rule = harness
        .search(scope(
            json!({"query": "monday effective", "valid_at": now_z}),
        ))
        .await;
    assert!(future_rule
        .iter()
        .all(|h| h["data"]["text"] != "new rule effective monday"));
    let future_rule_later = harness
        .search(scope(
            json!({"query": "effective monday", "valid_at": "2099-06-01T00:00:00Z"}),
        ))
        .await;
    assert!(future_rule_later
        .iter()
        .any(|h| h["data"]["text"] == "new rule effective monday"));

    // 8. Bad as_of / valid_at format -> 422.
    for field in ["as_of", "valid_at"] {
        let (status, _) = harness
            .call(
                "/v1/memory/search",
                scope(json!({"query": "回滚", field: "not-a-time"})),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    // 9. Params inside /retrieve queries[] are forwarded into executed search/read calls!
    for item in [1, 2, 3] {
        harness.write(scope(json!({
            "tier": "stm", "conversation_id": "retc", "actor_user_id": "alice",
            "data": {"summary": format!("turn summary {item}"), "covers_from_turn": item, "covers_to_turn": item}
        }))).await;
    }
    let (status, value) = harness
        .call(
            "/v1/memory/retrieve",
            scope(json!({
                "actor_user_id": "alice",
                "queries": [
                    {"name": "stm1", "kind": "read", "tier": "stm", "conversation_id": "retc", "exclude_recent_turns": 1},
                    {"name": "s1", "kind": "search", "query": "回滚", "as_of": yesterday_late},
                    {"name": "s2", "kind": "search", "query": "回滚", "valid_at": yesterday_late}
                ]
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let results = value["data"]["results"].as_array().unwrap();
    assert_eq!(results[0]["ok"], true);
    let stm_items = results[0]["data"].as_array().unwrap();
    assert_eq!(
        stm_items.len(),
        2,
        "exclude_recent_turns must reach read_stm through /retrieve"
    );
    assert_eq!(stm_items[1]["summary"], "turn summary 2");
    assert_eq!(results[1]["ok"], true);
    assert_eq!(
        results[1]["data"]["hits"].as_array().unwrap().len(),
        0,
        "as_of must reach search through /retrieve"
    );
    assert_eq!(results[2]["data"]["hits"].as_array().unwrap().len(), 1);
    let hit_data = &results[2]["data"]["hits"][0]["data"];
    assert_eq!(hit_data["entry_id"], entry_id);
    let keys: std::collections::BTreeSet<String> =
        hit_data.as_object().unwrap().keys().cloned().collect();
    assert_eq!(
        keys,
        byrag_types::SEMANTIC_DATA_KEYS
            .iter()
            .map(|s| s.to_string())
            .collect()
    );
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
            "tier": "stm",
            "conversation_id": "keepconv",
            "actor_user_id": "alice",
            "content": "keep me intact"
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
    let hits = harness
        .search(scope(
            json!({"query": "keep me intact", "actor_user_id": "alice"}),
        ))
        .await;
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
            scope(json!({"entry_id": keep["entry_id"].clone(), "actor_user_id": "alice"})),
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
            "tier": "preferences",
            "key": "statsk", "value": "v", "actor_user_id": "alice", "scope": "user"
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
        json!({"preferences": 1, "semantic": 2, "stm": 1})
    );
    assert_eq!(data["by_scope"], json!({"project": 2, "user": 2}));
    assert_eq!(
        data["by_memory_kind"],
        json!({"preference": 1, "semantic_fact": 2, "stm_summary": 1})
    );
    assert_eq!(data["files"], 3);
    assert!(data["index"]["schema_version"].as_i64().unwrap() >= 1);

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
async fn rebuild_reindexes_from_markdown_and_skips_legacy_wm_graph_files() {
    let harness = harness();
    let kept = harness
        .write(scope(
            json!({"tier": "semantic", "content": "rebuild alpha"}),
        ))
        .await;
    let pref = harness
        .write(scope(json!({
            "tier": "preferences",
            "key": "rebuildpref",
            "value": "darkmode",
            "actor_user_id": "alice"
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

    // Pre-existing legacy wm/ and graph/ Markdown files on an upgraded disk:
    // rebuild must NOT index them and search must NEVER return them.
    std::fs::create_dir_all(root.join("wm/alice")).unwrap();
    std::fs::create_dir_all(root.join("graph/relations")).unwrap();
    let mut legacy_wm_meta = metadata.clone();
    legacy_wm_meta.insert("id".into(), json!("legacy-wm-file-entry"));
    legacy_wm_meta.insert("tier".into(), json!("wm"));
    legacy_wm_meta.insert("user_id".into(), json!("alice"));
    std::fs::write(
        root.join("wm/alice/task.md"),
        byrag_memory::byrag_types::format_entry(&legacy_wm_meta, "outofband legacy wm secret"),
    )
    .unwrap();
    let mut legacy_graph_meta = metadata.clone();
    legacy_graph_meta.insert("id".into(), json!("legacy-graph-file-entry"));
    legacy_graph_meta.insert("tier".into(), json!("graph"));
    std::fs::write(
        root.join("graph/relations/old.md"),
        byrag_memory::byrag_types::format_entry(
            &legacy_graph_meta,
            "outofband legacy graph triple",
        ),
    )
    .unwrap();

    let (status, value) = harness
        .call("/v1/memory/index/rebuild", scope(json!({})))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(
        value["data"]["rebuilt"], 4,
        "legacy wm/graph files must not be rebuilt"
    );
    assert_eq!(value["data"]["vector_upserted"], 0);
    assert_eq!(value["data"]["vector_failed"], false);

    let hits = harness
        .search(scope(
            json!({"query": "outofband", "actor_user_id": "alice", "top_k": 20}),
        ))
        .await;
    let ids: Vec<&str> = hits
        .iter()
        .map(|h| h["entry_id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&"external-entry"), "{ids:?}");
    assert!(
        !ids.contains(&"legacy-wm-file-entry"),
        "legacy wm leaked: {ids:?}"
    );
    assert!(
        !ids.contains(&"legacy-graph-file-entry"),
        "legacy graph leaked: {ids:?}"
    );

    let hits = harness
        .search(scope(json!({"query": "rebuild alpha"})))
        .await;
    assert_eq!(hits[0]["entry_id"], kept["entry_id"]);
    let _ = &pref;
    assert!(!harness
        .search(scope(
            json!({"query": "darkmode", "actor_user_id": "alice"})
        ))
        .await
        .is_empty());
    assert!(!harness
        .search(scope(json!({"query": "外部写入"})))
        .await
        .is_empty());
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
async fn canonical_json_data_matches_legacy_inputs_and_locked_key_sets() {
    let harness = harness();

    // preferences via `data` object with native values
    for (k, v) in [
        ("pref_num", json!(15)),
        ("pref_str", json!("15")),
        ("pref_bool", json!(true)),
        ("pref_obj", json!({"a": 1})),
    ] {
        harness
            .write(scope(json!({
                "tier": "preferences", "actor_user_id": "alice", "data": {"key": k, "value": v}
            })))
            .await;
        let got = harness
            .read(scope(
                json!({"tier": "preferences", "key": k, "actor_user_id": "alice"}),
            ))
            .await;
        assert_eq!(got, v, "native JSON value round-trip failed for {k}");

        let hits = harness
            .search(scope(
                json!({"query": k, "tiers": ["preferences"], "actor_user_id": "alice"}),
            ))
            .await;
        let found = hits.iter().find(|h| h["data"]["key"] == k).unwrap();
        let keys: std::collections::BTreeSet<String> =
            found["data"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(
            keys,
            byrag_types::PREFERENCE_DATA_KEYS
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert_eq!(found["data"]["value"], v);
        assert_eq!(found["data"]["user_id"], "alice");
        assert!(found["data"]["valid_from"].is_null());
        assert!(found["data"]["expires_at"].is_null());
        assert_eq!(found["data"]["recorded_at"], found["data"]["updated_at"]);
        assert_eq!(found["data"]["created_at"], found["data"]["created_at"]);
    }

    // semantic via `data` vs legacy `content` (defaults identical for same text)
    harness
        .write(scope(json!({"tier": "semantic", "data": {"text": "identical fact zebra", "category": "fact", "tags": [], "importance": 0.7, "source": "api"}})))
        .await;
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "identical fact zebra"}),
        ))
        .await;
    let sem_hits = harness
        .search(scope(json!({"query": "zebra", "tiers": ["semantic"]})))
        .await;
    assert_eq!(sem_hits.len(), 2);
    for h in &sem_hits {
        assert_eq!(h["metadata"]["format_repaired"], false);
    }
    for hit in &sem_hits {
        let keys: std::collections::BTreeSet<String> =
            hit["data"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(
            keys,
            byrag_types::SEMANTIC_DATA_KEYS
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert_eq!(hit["data"]["text"], "identical fact zebra");
        assert_eq!(hit["data"]["category"], "fact");
        assert_eq!(hit["data"]["importance"], json!(0.7));
        assert_eq!(hit["data"]["source"], "api");
        assert_eq!(hit["data"]["supersedes"], json!([]));
        assert_eq!(hit["data"]["occurred_at"], Value::Null);
        assert!(hit["data"]["superseded_by"].is_null());
    }

    // stm via `data` vs legacy `metadata.stm_summary` -> identical canonical /read & search data
    harness.write(scope(json!({
        "tier": "stm", "conversation_id": "canon1", "actor_user_id": "alice",
        "data": {"summary": "canonical summary omega", "covers_from_turn": 1, "covers_to_turn": 5, "key_points": ["p1"]}
    }))).await;
    harness.write(scope(json!({
        "tier": "stm", "conversation_id": "canon2", "actor_user_id": "alice",
        "metadata": {"stm_summary": {"final_answer": "canonical summary omega"}, "covers_from_turn": 1, "covers_to_turn": 5, "key_points": ["p1"]}
    }))).await;

    for conv in ["canon1", "canon2"] {
        let items = harness
            .read(scope(json!({
                "tier": "stm", "conversation_id": conv, "actor_user_id": "alice"
            })))
            .await;
        assert_eq!(items[0]["summary"], "canonical summary omega");
        assert_eq!(items[0]["content"], "canonical summary omega");
        assert_eq!(items[0]["covers_from_turn"], 1);
        assert_eq!(items[0]["covers_to_turn"], 5);
        assert_eq!(items[0]["key_points"], json!(["p1"]));
    }

    let stm_hits = harness.search(scope(json!({
        "query": "canonical summary omega", "tiers": ["stm"], "actor_user_id": "alice", "top_k": 10
    }))).await;
    assert_eq!(stm_hits.len(), 2);
    for hit in &stm_hits {
        let keys: std::collections::BTreeSet<String> =
            hit["data"].as_object().unwrap().keys().cloned().collect();
        assert_eq!(
            keys,
            byrag_types::STM_DATA_KEYS
                .iter()
                .map(|s| s.to_string())
                .collect()
        );
        assert_eq!(hit["data"]["summary"], "canonical summary omega");
        assert_eq!(hit["data"]["content"], "canonical summary omega");
        assert_eq!(hit["snippet"], "canonical summary omega");
    }
}

#[tokio::test]
async fn supersedes_excludes_superseded_from_default_search_and_guards_private_targets() {
    let harness = harness();

    // 1. Semantic supersede chain A <- B.
    let a = harness
        .write(scope(json!({"tier": "semantic", "actor_user_id": "alice", "content": "supersedable gamma v1"})))
        .await;
    let b = harness
        .write(scope(json!({
            "tier": "semantic", "actor_user_id": "bob",
            "data": {"text": "supersedable gamma v2", "supersedes": [a["entry_id"].clone(), "nonexistent-id"]}
        })))
        .await;
    let hits = harness
        .search(scope(json!({"query": "supersedable gamma", "top_k": 10})))
        .await;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0]["entry_id"], b["entry_id"]);
    assert_eq!(
        hits[0]["data"]["supersedes"],
        json!([a["entry_id"].clone(), "nonexistent-id"])
    );

    // include_superseded: true exposes A with superseded_by in metadata (not in data).
    let all = harness
        .search(scope(
            json!({"query": "supersedable gamma", "top_k": 10, "include_superseded": true}),
        ))
        .await;
    assert_eq!(all.len(), 2);
    let old = all.iter().find(|h| h["entry_id"] == a["entry_id"]).unwrap();
    assert_eq!(old["metadata"]["superseded_by"], b["entry_id"]);
    assert!(old["data"].get("superseded_by").is_none());

    // /retrieve search lane also excludes superseded by default.
    let (status, value) = harness
        .call("/v1/memory/retrieve", scope(json!({
            "queries": [{"name": "s", "kind": "search", "query": "supersedable gamma", "top_k": 10}]
        })))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        value["data"]["results"][0]["data"]["hits"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // 2. Cross-user private supersede is rejected with 403 and never tampers victim's entry.
    let bob_pref = harness
        .write(scope(json!({
            "tier": "preferences", "actor_user_id": "bob",
            "data": {"key": "secret_pref", "value": "bob-only"}
        })))
        .await;
    let (status, _) = harness
        .call(
            "/v1/memory/write",
            scope(json!({
                "tier": "stm", "conversation_id": "evil", "actor_user_id": "alice",
                "data": {"summary": "attempt hijack"}, "supersedes": [bob_pref["entry_id"].clone()]
            })),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    let still_bobs = harness
        .read(scope(
            json!({"tier": "preferences", "key": "secret_pref", "actor_user_id": "bob"}),
        ))
        .await;
    assert_eq!(still_bobs, "bob-only");

    // 3. task_id on non-wm tier is accepted (serde compat) and never creates wm/ paths.
    let data = harness
        .write(scope(json!({
            "tier": "stm", "conversation_id": "withtask", "task_id": "legacy-task-42",
            "content": "stm with legacy task_id", "actor_user_id": "alice"
        })))
        .await;
    assert!(data["path"].as_str().unwrap().starts_with("stm/alice/"));
    assert!(!harness._dir.path().join("tenant-a/ws-1/wm").exists());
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
async fn ttl_expires_entries_on_all_tiers_and_filters_before_limit() {
    let harness = harness();
    let data = harness
        .write(scope(json!({
            "tier": "semantic",
            "content": "long lived ttl fact zeta",
            "ttl_s": 3600
        })))
        .await;
    assert!(data["entry_id"].is_string());

    let hits = harness
        .search(scope(json!({"query": "zeta", "tiers": ["semantic"]})))
        .await;
    assert_eq!(hits.len(), 1);
    assert!(hits[0]["metadata"]["expires_at_s"].as_f64().unwrap() > 0.0);
    assert!(hits[0]["metadata"]["expires_at"]
        .as_str()
        .unwrap()
        .ends_with('Z'));
    assert_eq!(
        hits[0]["data"]["expires_at"],
        hits[0]["metadata"]["expires_at"]
    );

    // Expired entries (explicit expires_at in the past) are excluded from /search,
    // /read and /retrieve, and over-fetching means 30 expired entries never starve a valid one.
    for i in 0..30 {
        harness.write(scope(json!({
            "tier": "stm", "conversation_id": "ttlconv", "actor_user_id": "alice",
            "content": format!("expired turn {i}"),
            "data": {"summary": format!("expired turn {i}"), "expires_at": "2020-01-01T00:00:00Z"}
        }))).await;
        harness
            .write(scope(json!({
                "tier": "semantic", "content": format!("expired zeta fact {i}"),
                "expires_at": "2020-01-01T00:00:00Z"
            })))
            .await;
    }
    harness
        .write(scope(json!({
            "tier": "stm", "conversation_id": "ttlconv", "actor_user_id": "alice",
            "content": "fresh valid turn"
        })))
        .await;
    harness
        .write(scope(json!({
            "tier": "semantic", "content": "fresh zeta fact"
        })))
        .await;

    // Explicit expires_at wins over ttl_s (past expires_at + long ttl_s is still expired).
    harness
        .write(scope(json!({
            "tier": "stm", "conversation_id": "ttlconv", "actor_user_id": "alice",
            "content": "explicit expiry wins turn",
            "ttl_s": 999999, "expires_at": "2020-01-01T00:00:00Z"
        })))
        .await;

    let stm_items = harness
        .read(scope(json!({
            "tier": "stm", "conversation_id": "ttlconv", "actor_user_id": "alice"
        })))
        .await;
    assert_eq!(
        stm_items.as_array().unwrap().len(),
        1,
        "expired STM filtered: {stm_items}"
    );
    assert_eq!(stm_items[0]["summary"], "fresh valid turn");

    let sem_hits = harness
        .search(scope(
            json!({"query": "zeta", "tiers": ["semantic"], "top_k": 10}),
        ))
        .await;
    assert_eq!(
        sem_hits.len(),
        2,
        "only non-expired semantic facts returned: {sem_hits:?}"
    );

    // Include_superseded does NOT bypass TTL expiry.
    let still_expired = harness
        .search(scope(
            json!({"query": "zeta", "tiers": ["semantic"], "include_superseded": true}),
        ))
        .await;
    assert_eq!(still_expired.len(), 2);

    // Invalid ttl_s still 422; default ttl_s is None (expires_at is null).
    for ttl in [json!(0), json!(-1), json!("soon")] {
        let (status, _) = harness
            .call(
                "/v1/memory/write",
                scope(json!({"tier": "semantic", "content": "x", "ttl_s": ttl})),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
    assert!(harness
        .read(scope(json!({
            "tier": "stm", "conversation_id": "withtask-missing", "actor_user_id": "alice"
        })))
        .await
        .as_array()
        .unwrap()
        .is_empty());
}

#[tokio::test]
async fn preferences_upsert_preserves_created_at_and_stamps_recorded_at() {
    let harness = harness();
    let first = harness
        .write(scope(json!({
            "tier": "preferences", "actor_user_id": "alice",
            "data": {"key": "output_language", "value": "en-US", "valid_from": "2026-01-01T00:00:00Z"}
        })))
        .await;
    let hits1 = harness
        .search(scope(
            json!({"query": "output_language", "actor_user_id": "alice", "tiers": ["preferences"]}),
        ))
        .await;
    assert_eq!(hits1.len(), 1);
    let d1 = &hits1[0]["data"];
    assert_eq!(d1["created_at"], d1["recorded_at"]);
    assert_eq!(d1["recorded_at"], d1["updated_at"]);
    assert_eq!(d1["valid_from"], "2026-01-01T00:00:00Z");
    assert_eq!(d1["type"], "string");

    let second = harness
        .write(scope(json!({
            "tier": "preferences", "actor_user_id": "alice",
            "data": {"key": "output_language", "value": "zh-CN", "valid_until": "2099-01-01T00:00:00Z"}
        })))
        .await;
    assert_eq!(second["superseded_entry_ids"], json!([first["entry_id"]]));

    let hits2 = harness
        .search(scope(
            json!({"query": "output_language", "actor_user_id": "alice", "tiers": ["preferences"]}),
        ))
        .await;
    assert_eq!(hits2.len(), 1, "only latest version recalled");
    let d2 = &hits2[0]["data"];
    assert_eq!(d2["value"], "zh-CN");
    assert_eq!(d2["type"], "string");
    assert_eq!(
        d2["created_at"], d1["created_at"],
        "created_at preserved across upserts"
    );
    assert_eq!(d2["valid_until"], "2099-01-01T00:00:00Z");
    assert_eq!(d2["valid_from"], Value::Null);

    // Lexical search indexing uses clean `{key}: {value}` text.
    assert_eq!(hits2[0]["snippet"], "output_language: zh-CN");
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
    assert!(hit["data"].is_object());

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

#[tokio::test]
async fn relationship_field_normalizes_validates_and_is_searchable() {
    let harness = harness();

    // Populated relationship with `obj` + `predicate` aliases + extra ignored key.
    let sem = harness
        .write(scope(json!({
            "tier": "semantic",
            "data": {
                "text": "billing service calls auth gateway for verification",
                "relationship": {
                    "subject": " billing-service ",
                    "predicate": "depends_on",
                    "obj": "auth-gateway",
                    "extra": "ignored"
                }
            }
        })))
        .await;
    assert!(sem["entry_id"].is_string());

    // STM with relationship object.
    harness
        .write(scope(json!({
            "tier": "stm", "conversation_id": "relconv", "actor_user_id": "alice",
            "data": {
                "summary": "cache tier uses redis",
                "relationship": {"subject": "cache", "relation": "uses", "object": "redis"}
            }
        })))
        .await;

    // Searching by the object entity name finds both items even though text does not name it verbatim.
    let sem_hits = harness
        .search(scope(
            json!({"query": "auth-gateway", "tiers": ["semantic"]}),
        ))
        .await;
    assert_eq!(
        sem_hits.len(),
        1,
        "relationship entity must be in FTS text: {sem_hits:?}"
    );
    let d = &sem_hits[0]["data"];
    assert_eq!(
        d["relationship"],
        json!({"subject": "billing-service", "relation": "depends_on", "object": "auth-gateway"})
    );
    assert_eq!(
        d["text"],
        "billing service calls auth gateway for verification"
    );
    assert_eq!(
        sem_hits[0]["snippet"],
        "billing service calls auth gateway for verification"
    );
    let keys: std::collections::BTreeSet<String> = d.as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys.len(), 15);
    assert_eq!(
        sem_hits[0]["metadata"]["relationship"]["object"],
        "auth-gateway"
    );

    let stm_items = harness
        .read(scope(json!({
            "tier": "stm", "conversation_id": "relconv", "actor_user_id": "alice"
        })))
        .await;
    assert_eq!(
        stm_items[0]["relationship"],
        json!({"subject": "cache", "relation": "uses", "object": "redis"})
    );
    assert_eq!(stm_items[0].as_object().unwrap().len(), 15);

    // Default when omitted -> relationship: null (present key).
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "plain fact no relationship"}),
        ))
        .await;
    let hits = harness
        .search(scope(json!({"query": "plain fact", "tiers": ["semantic"]})))
        .await;
    assert_eq!(hits[0]["data"]["relationship"], Value::Null);
    assert!(hits[0]["data"]
        .as_object()
        .unwrap()
        .contains_key("relationship"));

    // Malformed relationship inputs are SALVAGED (never lose the memory text!):
    // partial/missing subject/object -> null; triple string "A rel B" -> parsed object.
    for bad in [
        json!("not a triple string"),
        json!(123),
        json!(["a", "b"]),
        json!({"subject": "a", "relation": "r"}), // missing object -> null
        json!({"subject": "", "relation": "r", "object": "o"}),
        json!({"subject": "x".repeat(300), "relation": "r", "object": "o"}), // truncated subject, kept
    ] {
        let (status, value) = harness.call("/v1/memory/write", scope(json!({
            "tier": "semantic", "data": {"text": "valid text preserved", "relationship": bad}
        }))).await;
        assert_eq!(status, StatusCode::OK, "{bad} -> {value}");
        let (status, value) = harness
            .call(
                "/v1/memory/write",
                scope(json!({
                    "tier": "stm", "conversation_id": "badrel", "actor_user_id": "alice",
                    "data": {"summary": "valid summary preserved", "relationship": bad}
                })),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "stm {bad} -> {value}");
    }
    // Missing relation fills "related_to".
    harness.write(scope(json!({
        "tier": "semantic", "data": {"text": "billing calls auth", "relationship": {"subject": "a", "object": "b"}}
    }))).await;
    let hits = harness
        .search(scope(
            json!({"query": "billing calls auth", "tiers": ["semantic"], "top_k": 10}),
        ))
        .await;
    let found = hits
        .iter()
        .find(|h| h["data"]["text"] == "billing calls auth")
        .unwrap();
    assert_eq!(
        found["data"]["relationship"],
        json!({"subject": "a", "relation": "related_to", "object": "b"})
    );

    // Triple string parses into object.
    harness.write(scope(json!({
        "tier": "semantic", "data": {"text": "triple string test", "relationship": "billing-service depends_on auth-gateway"}
    }))).await;
    let hits = harness
        .search(scope(
            json!({"query": "triple string test", "tiers": ["semantic"], "top_k": 10}),
        ))
        .await;
    let found = hits
        .iter()
        .find(|h| h["data"]["text"] == "triple string test")
        .unwrap();
    assert_eq!(
        found["data"]["relationship"],
        json!({"subject": "billing-service", "relation": "depends_on", "object": "auth-gateway"})
    );
}

#[tokio::test]
async fn relationship_canonicalization_entity_relation_filters_and_auto_supersede() {
    let harness = harness();

    // 1. Canonical relation names (case/hyphen/space/Chinese normalization).
    let rel_sem = harness.write(scope(json!({
        "tier": "semantic",
        "data": {
            "text": "billing service depends on auth gateway",
            "relationship": {"subject": "Billing-Service", "relation": "Depends On", "object": "Auth-Gateway"}
        }
    }))).await;
    let s2 = harness.write(scope(json!({
        "tier": "semantic",
        "data": {
            "text": "payments service uses redis cache",
            "relationship": {"subject": "payments-service", "relation": "uses", "object": "Redis"}
        }
    }))).await;
    let hosted_cn = harness.write(scope(json!({
        "tier": "semantic",
        "data": {
            "text": "billing service 托管在 sg-cluster-01",
            "relationship": {"subject": "billing-service", "relation": "托管于", "object": "sg-cluster-01"}
        }
    }))).await;
    assert!(hosted_cn["entry_id"].is_string());

    let hits = harness
        .search(scope(
            json!({"query": "billing service", "tiers": ["semantic"], "top_k": 20}),
        ))
        .await;
    let rel_hit = hits
        .iter()
        .find(|h| h["entry_id"] == rel_sem["entry_id"])
        .unwrap();
    assert_eq!(rel_hit["data"]["relationship"]["relation"], "depends_on");
    let hosted_hit = hits
        .iter()
        .find(|h| h["entry_id"] == hosted_cn["entry_id"])
        .unwrap();
    assert_eq!(hosted_hit["data"]["relationship"]["relation"], "hosted_in");

    // 2. entity filter: matches subject or object case-insensitively, excludes non-relationship entries.
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "billing service unrelated note"}),
        ))
        .await;
    let by_entity = harness
        .search(scope(
            json!({"query": "", "entity": "billing-service", "top_k": 50}),
        ))
        .await;
    let ids: Vec<&str> = by_entity
        .iter()
        .map(|h| h["entry_id"].as_str().unwrap())
        .collect();
    assert!(
        ids.contains(&rel_sem["entry_id"].as_str().unwrap()),
        "subject entity match: {ids:?}"
    );
    assert!(ids.contains(&hosted_cn["entry_id"].as_str().unwrap()));
    assert!(
        !ids.contains(&s2["entry_id"].as_str().unwrap()),
        "entity filter must exclude non-matching facts"
    );
    assert_eq!(by_entity.len(), 2);

    // entity matches object too (case-insensitive).
    let by_obj_entity = harness
        .search(scope(
            json!({"query": "", "entity": "auth-gateway", "top_k": 50}),
        ))
        .await;
    assert_eq!(by_obj_entity.len(), 1);
    assert_eq!(by_obj_entity[0]["entry_id"], rel_sem["entry_id"]);

    // relation filter normalized ("Depends On" -> depends_on).
    let by_relation = harness
        .search(scope(
            json!({"query": "", "relation": "Depends On", "top_k": 50}),
        ))
        .await;
    assert_eq!(by_relation.len(), 1);
    assert_eq!(by_relation[0]["entry_id"], rel_sem["entry_id"]);

    // both entity + relation together.
    let combined = harness
        .search(scope(json!({
            "query": "", "entity": "payments-service", "relation": "uses", "top_k": 50
        })))
        .await;
    assert_eq!(combined.len(), 1);
    assert_eq!(combined[0]["entry_id"], s2["entry_id"]);

    // Pure entity search (empty `query` + `entity` filter, no free-text tokens) works.
    let pure_entity = harness
        .search(scope(
            json!({"query": "", "entity": "auth-gateway", "top_k": 20}),
        ))
        .await;
    assert_eq!(pure_entity.len(), 1);
    assert_eq!(pure_entity[0]["entry_id"], rel_sem["entry_id"]);

    // Invalid entity / relation -> 422.
    for q in [
        json!({"entity": "   "}),
        json!({"entity": "x".repeat(257)}),
        json!({"relation": ""}),
        json!({"relation": "x".repeat(65)}),
    ] {
        let mut body = json!({"query": "billing", "top_k": 10});
        for (k, v) in q.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (status, _) = harness.call("/v1/memory/search", scope(body)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    // /retrieve forwards entity and relation inside queries[] items.
    let (status, value) = harness.call("/v1/memory/retrieve", scope(json!({
        "queries": [
            {"name": "e", "kind": "search", "query": "billing", "entity": "Billing-Service", "top_k": 20},
            {"name": "r", "kind": "search", "query": "billing", "relation": "hosted-in", "top_k": 20}
        ]
    }))).await;
    assert_eq!(status, StatusCode::OK);
    let results = value["data"]["results"].as_array().unwrap();
    assert_eq!(results[0]["data"]["hits"].as_array().unwrap().len(), 2);
    assert_eq!(results[1]["data"]["hits"].as_array().unwrap().len(), 1);
    assert_eq!(
        results[1]["data"]["hits"][0]["entry_id"],
        hosted_cn["entry_id"]
    );

    // 3. auto_supersede on single-valued hosted_in: sg-cluster-01 -> sg-cluster-02.
    let moved = harness.write(scope(json!({
        "tier": "semantic", "auto_supersede": true,
        "data": {
            "text": "billing service moved to sg-cluster-02",
            "relationship": {"subject": "billing-service", "relation": "hosted in", "object": "sg-cluster-02"}
        }
    }))).await;
    assert_eq!(moved["superseded"], json!([hosted_cn["entry_id"]]));
    assert_eq!(moved["entry_id"].as_str().unwrap().len(), 32);

    let active = harness
        .search(scope(
            json!({"query": "", "entity": "billing-service", "relation": "hosted_in", "top_k": 20}),
        ))
        .await;
    assert_eq!(active.len(), 1);
    assert_eq!(active[0]["entry_id"], moved["entry_id"]);
    assert_eq!(active[0]["data"]["relationship"]["relation"], "hosted_in");

    let all_hist = harness.search(scope(json!({
        "query": "", "entity": "billing-service", "relation": "hosted_in", "include_superseded": true, "top_k": 20
    }))).await;
    assert_eq!(all_hist.len(), 2);
    let old_entry = all_hist
        .iter()
        .find(|h| h["entry_id"] == hosted_cn["entry_id"])
        .unwrap();
    assert_eq!(old_entry["metadata"]["superseded_by"], moved["entry_id"]);

    // 4. auto_supersede on MULTI-valued depends_on NEVER supersedes existing edges!
    let dep1 = harness.write(scope(json!({
        "tier": "semantic", "auto_supersede": true,
        "data": {
            "text": "payments service also depends on notifications",
            "relationship": {"subject": "payments-service", "relation": "depends_on", "object": "notifications"}
        }
    }))).await;
    assert!(dep1.get("superseded").is_none() || dep1["superseded"] == json!([]));

    let deps = harness.search(scope(json!({"query": "", "entity": "payments-service", "relation": "depends_on", "top_k": 20}))).await;
    assert_eq!(
        deps.len(),
        1,
        "only first depends_on for payments-service so far: {deps:?}"
    );
    let dep2 = harness.write(scope(json!({
        "tier": "semantic", "auto_supersede": true,
        "data": {
            "text": "payments service also depends on fraud-service",
            "relationship": {"subject": "payments-service", "relation": "depends_on", "object": "fraud-service"}
        }
    }))).await;
    assert!(dep2.get("superseded").is_none() || dep2["superseded"] == json!([]));

    let deps2 = harness.search(scope(json!({"query": "", "entity": "payments-service", "relation": "depends_on", "top_k": 20}))).await;
    assert_eq!(deps2.len(), 2, "depends_on edges must BOTH remain active");
}

#[tokio::test]
async fn tolerant_salvage_accepts_llm_malformed_fields_and_preserves_text() {
    let harness = harness();

    // data as plain string on semantic & stm.
    harness
        .write(scope(json!({"tier": "semantic", "data": "备份保留35天"})))
        .await;
    harness.write(scope(json!({
        "tier": "stm", "conversation_id": "salv1", "actor_user_id": "alice", "data": "灰度集群已切换完成"
    }))).await;
    assert_eq!(
        harness
            .search(scope(json!({"query": "备份保留35天"})))
            .await
            .len(),
        1
    );
    let stm_items = harness
        .read(scope(
            json!({"tier": "stm", "conversation_id": "salv1", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stm_items[0]["summary"], "灰度集群已切换完成");

    // data object with unknown shape ({"fact": "..."}) -> stringified compact JSON, text never lost.
    harness
        .write(scope(
            json!({"tier": "semantic", "data": {"fact": "备份保留35天"}}),
        ))
        .await;
    let hits = harness
        .search(scope(
            json!({"query": "35", "tiers": ["semantic"], "top_k": 10}),
        ))
        .await;
    assert!(hits
        .iter()
        .any(|h| h["data"]["text"].as_str().unwrap().contains("备份保留35天")));

    // Fully malformed LLM fields -> salvaged defaults, text preserved.
    harness
        .write(scope(json!({
            "tier": "semantic",
            "data": {
                "text": "支付网关超时时间调整为 120ms",
                "category": "RULE",
                "tags": "release, canary",
                "importance": "5",
                "occurred_at": "昨晚23:40",
                "valid_from": "下周一起",
                "valid_until": true,
                "relationship": "billing-service caused_by db-timeout"
            }
        })))
        .await;
    let hits = harness
        .search(scope(
            json!({"query": "支付网关超时时间调整", "tiers": ["semantic"]}),
        ))
        .await;
    assert_eq!(hits.len(), 1);
    let d = &hits[0]["data"];
    assert_eq!(d["text"], "支付网关超时时间调整为 120ms");
    assert_eq!(d["category"], "constraint"); // synonym mapped
    assert_eq!(d["tags"], json!(["release", "canary"]));
    assert_eq!(d["importance"], 1.0); // clamped
    assert_eq!(d["occurred_at"], Value::Null);
    assert_eq!(d["valid_from"], Value::Null);
    assert_eq!(d["valid_until"], Value::Null);
    assert_eq!(d["relationship"]["relation"], "caused_by");
    assert_eq!(hits[0]["metadata"]["format_repaired"], true);
    assert!(
        hits[0]["metadata"]["format_notes"]
            .as_array()
            .unwrap()
            .len()
            >= 3
    );

    // preferences via "k:v" string data and via object without value.
    harness
        .write(scope(
            json!({"tier": "preferences", "actor_user_id": "alice", "data": "theme:dark"}),
        ))
        .await;
    assert_eq!(
        harness
            .read(scope(
                json!({"tier": "preferences", "key": "theme", "actor_user_id": "alice"})
            ))
            .await,
        "dark"
    );
    harness
        .write(scope(
            json!({"tier": "preferences", "actor_user_id": "alice", "data": {"key": "empty_ok"}}),
        ))
        .await;
    assert_eq!(
        harness
            .read(scope(
                json!({"tier": "preferences", "key": "empty_ok", "actor_user_id": "alice"})
            ))
            .await,
        Value::Null
    );
}

#[tokio::test]
async fn metadata_only_canonical_fields_without_data_are_fully_normalized() {
    let harness = harness();
    // Simulate a proxy that stripped `data` — canonical fields mirrored in `metadata` + top-level fields.
    let pref_meta = json!({"key": "theme_mode", "value": "dark", "type": "string", "valid_from": "2027-01-01T00:00:00Z"});
    let (st, w1) = harness.call("/v1/memory/write", scope(json!({
        "tier": "preferences", "actor_user_id": "alice", "metadata": pref_meta, "key": "theme_mode", "value": "dark"
    }))).await;
    assert_eq!(st, StatusCode::OK, "{w1}");

    let (st, _) = harness.call("/v1/memory/write", scope(json!({
        "tier": "semantic", "actor_user_id": "alice",
        "content": "网关超时时间上限为 120ms",
        "metadata": {
            "text": "网关超时时间上限为 120ms", "category": "constraint", "tags": ["timeout"],
            "importance": 0.85, "source": "api", "occurred_at": "2027-01-01T10:00:00Z",
            "valid_from": "2027-01-02T00:00:00Z",
            "relationship": {"subject": "gateway", "relation": "depends_on", "object": "upstream-svc"}
        }
    }))).await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = harness.call("/v1/memory/write", scope(json!({
        "tier": "stm", "conversation_id": "meta-only-conv", "actor_user_id": "alice",
        "content": "今晚灰度发布 Helios-Release-V9",
        "metadata": {
            "summary": "今晚灰度发布 Helios-Release-V9",
            "covers_from_turn": 1, "covers_to_turn": 4, "round_id": "4",
            "key_points": ["Helios-Release-V9"], "occurred_at": "2027-01-02T09:00:00Z",
            "relationship": {"subject": "canary", "relation": "hosted_in", "object": "sg-cluster"}
        }
    }))).await;
    assert_eq!(st, StatusCode::OK);

    let phits = harness
        .search(scope(
            json!({"query": "theme_mode", "tiers": ["preferences"], "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(phits[0]["data"]["key"], "theme_mode");
    assert_eq!(phits[0]["data"]["value"], "dark");
    assert_eq!(phits[0]["data"]["valid_from"], "2027-01-01T00:00:00Z");
    assert!(phits[0]["data"]["entry_id"].is_string());

    let shits = harness
        .search(scope(
            json!({"query": "网关超时时间上限", "tiers": ["semantic"], "actor_user_id": "alice"}),
        ))
        .await;
    let sd = &shits[0]["data"];
    assert_eq!(sd["text"], "网关超时时间上限为 120ms");
    assert_eq!(sd["category"], "constraint");
    assert_eq!(sd["tags"], json!(["timeout"]));
    assert_eq!(sd["importance"], json!(0.85));
    assert_eq!(sd["occurred_at"], "2027-01-01T10:00:00Z");
    assert_eq!(sd["valid_from"], "2027-01-02T00:00:00Z");
    assert_eq!(
        sd["relationship"],
        json!({"subject": "gateway", "relation": "depends_on", "object": "upstream-svc"})
    );

    let stm_read = harness
        .read(scope(
            json!({"tier": "stm", "conversation_id": "meta-only-conv", "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(stm_read[0]["summary"], "今晚灰度发布 Helios-Release-V9");
    assert_eq!(stm_read[0]["covers_from_turn"], 1);
    assert_eq!(stm_read[0]["covers_to_turn"], 4);
    assert_eq!(stm_read[0]["key_points"], json!(["Helios-Release-V9"]));
    assert_eq!(stm_read[0]["relationship"]["object"], "sg-cluster");

    let shits_st = harness
        .search(scope(
            json!({"query": "Helios-Release-V9", "tiers": ["stm"], "actor_user_id": "alice"}),
        ))
        .await;
    assert_eq!(shits_st[0]["data"]["summary"], stm_read[0]["summary"]);
    assert_eq!(shits_st[0]["data"]["covers_to_turn"], 4);
}
