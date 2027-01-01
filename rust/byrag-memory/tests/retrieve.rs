//! `POST /v1/memory/retrieve`: batched reads and searches.
//!
//! Everything here runs in-process against the Axum router; no LLM, embedding or
//! other network service is configured, so a search that answers proves the path
//! is pure retrieval.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use byrag_memory::{http, MemoryConfig, MemoryService, TenantAllowList};
use byrag_types::{RecallQuery, VectorDoc, VectorHit, VectorRecall};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

const KEY: &str = "test-service-key";

struct Harness {
    router: axum::Router,
    _dir: tempfile::TempDir,
}

/// A vector backend that delays every search; used to drive one lane past the
/// overall deadline while the lexical lanes stay fast.
struct SlowVector {
    delay: Duration,
    calls: Arc<AtomicUsize>,
}

#[async_trait::async_trait]
impl VectorRecall for SlowVector {
    async fn search(&self, _query: &RecallQuery) -> Vec<VectorHit> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        Vec::new()
    }

    async fn upsert(&self, _doc: &VectorDoc) {}

    async fn delete(&self, _ids: &[String]) {}

    fn name(&self) -> &'static str {
        "slow"
    }

    fn is_enabled(&self) -> bool {
        true
    }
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

fn slow_harness(delay: Duration) -> (Harness, Arc<AtomicUsize>) {
    let dir = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let config = MemoryConfig::new(
        dir.path(),
        Some(KEY.to_string()),
        TenantAllowList::parse("*"),
    )
    .with_vector(Arc::new(SlowVector {
        delay,
        calls: Arc::clone(&calls),
    }));
    let service = Arc::new(MemoryService::new(config));
    (
        Harness {
            router: http::router(service),
            _dir: dir,
        },
        calls,
    )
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

    async fn write(&self, body: Value) -> Value {
        let (status, value) = self.call("/v1/memory/write", body).await;
        assert_eq!(status, StatusCode::OK, "write failed: {value}");
        value["data"].clone()
    }

    async fn retrieve(&self, body: Value) -> (StatusCode, Value) {
        self.call("/v1/memory/retrieve", body).await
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

fn result<'a>(results: &'a Value, name: &str) -> &'a Value {
    results
        .as_array()
        .expect("results array")
        .iter()
        .find(|result| result["name"] == name)
        .unwrap_or_else(|| panic!("no result named {name}: {results}"))
}

/// Preferences, two `stm` turns, a `wm` state, a semantic fact and a graph triple.
async fn seed(harness: &Harness) {
    harness
        .write(scope(json!({
            "tier": "preferences", "key": "语言 偏好", "value": "中文",
            "actor_user_id": "alice", "scope": "user"
        })))
        .await;
    for (index, answer) in ["one", "two"].iter().enumerate() {
        harness
            .write(scope(json!({
                "tier": "stm", "conversation_id": "c1", "content": format!("turn {index}"),
                "actor_user_id": "alice",
                "metadata": {"stm_summary": {"final_answer": answer}}
            })))
            .await;
    }
    harness
        .write(scope(json!({
            "tier": "wm", "task_id": "t1", "state": {"step": 2}, "actor_user_id": "alice"
        })))
        .await;
    harness
        .write(scope(
            json!({"tier": "semantic", "content": "用户偏好使用中文回答"}),
        ))
        .await;
    harness
        .write(scope(json!({
            "tier": "graph", "content": "- (甲) -[喜欢]-> (茶)",
            "metadata": {"subject": "甲", "relation": "喜欢", "obj": "茶"}
        })))
        .await;
}

fn mixed_queries() -> Value {
    json!([
        {"name": "preferences", "kind": "read", "tier": "preferences", "user_id": "alice", "limit": 50},
        {"name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1", "limit": 2},
        {"name": "wm", "kind": "read", "tier": "wm", "task_id": "t1", "user_id": "alice"},
        {"name": "semantic", "kind": "search", "query": "中文回答", "top_k": 5,
         "tiers": ["semantic"], "scopes": ["project"], "memory_kinds": [], "path_prefixes": [],
         "max_queries": 2},
        {"name": "graph", "kind": "search", "query": "甲 喜欢", "top_k": 5,
         "tiers": ["graph"], "max_queries": 2}
    ])
}

// ------------------------------------------------------------- happy path

#[tokio::test]
async fn mixed_reads_and_searches_return_one_result_per_query() {
    let harness = harness();
    seed(&harness).await;

    let (status, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "alice",
            "actor_role": "user",
            "queries": mixed_queries(),
            "timeout_ms": 1500
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["status"], "success");
    let data = &value["data"];
    assert_eq!(data["backend_calls"], 5);
    let results = &data["results"];
    assert_eq!(results.as_array().unwrap().len(), 5);

    // Request order is preserved.
    let names: Vec<&str> = results
        .as_array()
        .unwrap()
        .iter()
        .map(|result| result["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["preferences", "stm", "wm", "semantic", "graph"]);

    for result in results.as_array().unwrap() {
        assert_eq!(result["ok"], true, "{result}");
        assert!(result["error"].is_null(), "{result}");
        assert!(
            result["latency_ms"].as_f64().is_some_and(f64::is_finite),
            "{result}"
        );
        // Two decimals at most.
        let latency = result["latency_ms"].as_f64().unwrap();
        assert!(
            (latency * 100.0 - (latency * 100.0).round()).abs() < 1e-6,
            "{latency}"
        );
    }
    assert_eq!(result(results, "preferences")["kind"], "read");
    assert_eq!(result(results, "semantic")["kind"], "search");

    // Each `data` is exactly what the single endpoint returns.
    let (status, single) = harness
        .call(
            "/v1/memory/read",
            scope(json!({"tier": "preferences", "user_id": "alice", "actor_user_id": "alice"})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result(results, "preferences")["data"], single["data"]);

    let (status, single) = harness
        .call(
            "/v1/memory/read",
            scope(json!({
                "tier": "stm", "conversation_id": "c1", "limit": 2, "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result(results, "stm")["data"], single["data"]);
    assert_eq!(result(results, "stm")["data"].as_array().unwrap().len(), 2);

    let (status, single) = harness
        .call(
            "/v1/memory/read",
            scope(json!({
                "tier": "wm", "task_id": "t1", "user_id": "alice", "actor_user_id": "alice"
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result(results, "wm")["data"], single["data"]);
    assert_eq!(result(results, "wm")["data"], json!({"step": 2}));

    let (status, single) = harness
        .call(
            "/v1/memory/search",
            scope(json!({
                "query": "中文回答", "top_k": 5, "tiers": ["semantic"], "scopes": ["project"],
                "memory_kinds": [], "path_prefixes": []
            })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result(results, "semantic")["data"], single["data"]);
    assert_eq!(
        result(results, "semantic")["data"]["hits"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    let (status, single) = harness
        .call(
            "/v1/memory/search",
            scope(json!({"query": "甲 喜欢", "top_k": 5, "tiers": ["graph"]})),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(result(results, "graph")["data"], single["data"]);
    assert_eq!(
        result(results, "graph")["data"]["hits"][0]["snippet"],
        "甲 -[喜欢]-> 茶"
    );
}

#[tokio::test]
async fn retrieve_never_calls_an_llm_or_the_network() {
    for name in [
        "OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "JINA_API_KEY",
        "QDRANT_URL",
        "EMBEDDING_BASE_URL",
        "LLM_BASE_URL",
        "DECISION_API_URL",
        "RERANK_BASE_URL",
    ] {
        assert!(
            std::env::var(name).is_err(),
            "{name} must not be set for the pure-retrieval test"
        );
    }
    let harness = harness();
    seed(&harness).await;

    let (status, value) = harness
        .retrieve(scope(
            json!({"actor_user_id": "alice", "queries": mixed_queries()}),
        ))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    // With no vector backend the service is FTS-only, and every lane still answers.
    for result in value["data"]["results"].as_array().unwrap() {
        assert_eq!(result["ok"], true, "{result}");
    }

    let request = Request::builder()
        .method("GET")
        .uri("/v1/memory/status")
        .header("x-agent-memory-service-key", KEY)
        .body(Body::empty())
        .unwrap();
    let response = harness.router.clone().oneshot(request).await.unwrap();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let status_value: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(status_value["data"]["vector"], false);
    assert_eq!(status_value["data"]["fts"], true);
    assert_eq!(status_value["data"]["llm"], false);
}

// ---------------------------------------------------------- actor isolation

#[tokio::test]
async fn private_tiers_are_isolated_by_the_envelope_actor() {
    let harness = harness();
    seed(&harness).await;
    let private = json!([
        {"name": "preferences", "kind": "read", "tier": "preferences", "user_id": "alice"},
        {"name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1"},
        {"name": "wm", "kind": "read", "tier": "wm", "task_id": "t1", "user_id": "alice"}
    ]);

    // Bob is not alice. Naming alice's `user_id` is denied, and naming an actor
    // or a role inside the query cannot make it run as alice or as an admin.
    let (status, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "bob",
            "actor_role": "user",
            "queries": [
                {"name": "preferences", "kind": "read", "tier": "preferences", "user_id": "alice",
                 "actor_user_id": "alice", "actor_role": "admin"},
                {"name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1",
                 "user_id": "alice", "actor_user_id": "alice", "actor_role": "admin"},
                {"name": "wm", "kind": "read", "tier": "wm", "task_id": "t1", "user_id": "alice",
                 "actor_user_id": "alice", "actor_role": "admin"}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = &value["data"]["results"];
    assert_eq!(results.as_array().unwrap().len(), 3);
    for name in ["preferences", "stm", "wm"] {
        let result = result(results, name);
        assert_eq!(result["ok"], false, "{name}: {result}");
        assert_eq!(result["error"]["code"], "403", "{name}: {result}");
        assert_eq!(result["error"]["message"], "memory user scope denied");
        assert!(result["data"].is_null());
    }

    // Bob without a `user_id` reads his own (empty) namespace, never alice's.
    let (_, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "bob",
            "queries": [
                {"name": "preferences", "kind": "read", "tier": "preferences"},
                {"name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1"}
            ]
        })))
        .await;
    let results = &value["data"]["results"];
    assert_eq!(result(results, "preferences")["data"], json!({}));
    assert_eq!(result(results, "stm")["data"], json!([]));

    // Alice reads her own memory.
    let (_, value) = harness
        .retrieve(scope(
            json!({"actor_user_id": "alice", "queries": private.clone()}),
        ))
        .await;
    let results = &value["data"]["results"];
    assert_eq!(
        result(results, "preferences")["data"],
        json!({"语言 偏好": "中文"})
    );
    assert_eq!(result(results, "stm")["data"].as_array().unwrap().len(), 2);
    assert_eq!(result(results, "wm")["data"], json!({"step": 2}));

    // An admin may read another actor's memory by naming the owner.
    let (_, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "root",
            "actor_role": "admin",
            "queries": private
        })))
        .await;
    let results = &value["data"]["results"];
    for name in ["preferences", "stm", "wm"] {
        assert_eq!(result(results, name)["ok"], true, "{name}");
    }
    assert_eq!(
        result(results, "preferences")["data"],
        json!({"语言 偏好": "中文"})
    );

    // A search without a tier filter runs as the envelope actor too, so bob does
    // not see alice's private entries even if the query claims to be alice.
    let (_, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "bob",
            "queries": [
                {"name": "any", "kind": "search", "query": "turn", "actor_user_id": "alice",
                 "actor_role": "admin"}
            ]
        })))
        .await;
    let hits = result(&value["data"]["results"], "any")["data"]["hits"]
        .as_array()
        .unwrap()
        .clone();
    assert!(hits.is_empty(), "{hits:?}");
}

#[tokio::test]
async fn a_query_cannot_escape_its_scope() {
    let harness = harness();
    seed(&harness).await;

    let (_, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "alice",
            "queries": [
                {"name": "semantic", "kind": "search", "query": "中文回答", "tiers": ["semantic"],
                 "tenant_id": "tenant-b", "workspace_id": "ws-9"}
            ]
        })))
        .await;
    // The injected scope wins, so the query ran against tenant-a/ws-1 and found
    // the entry that lives there (and nothing from tenant-b/ws-9, which is empty).
    let hits = result(&value["data"]["results"], "semantic")["data"]["hits"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(hits.len(), 1, "{hits:?}");
    assert_eq!(hits[0]["tier"], "semantic");
    assert_eq!(hits[0]["metadata"]["tenant_id"], "tenant-a");
    assert_eq!(hits[0]["metadata"]["workspace_id"], "ws-1");
}

// -------------------------------------------------------------- fail-open

#[tokio::test]
async fn one_lane_timeout_does_not_affect_the_others() {
    // Every search lane waits on the slow vector backend; reads stay fast.
    let (harness, calls) = slow_harness(Duration::from_millis(2_000));
    seed(&harness).await;

    let (status, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "alice",
            "timeout_ms": 150,
            "queries": [
                {"name": "preferences", "kind": "read", "tier": "preferences", "user_id": "alice"},
                {"name": "semantic", "kind": "search", "query": "中文回答", "tiers": ["semantic"]},
                {"name": "wm", "kind": "read", "tier": "wm", "task_id": "t1", "user_id": "alice"},
                {"name": "graph", "kind": "search", "query": "甲 喜欢", "tiers": ["graph"]}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = &value["data"]["results"];
    assert_eq!(results.as_array().unwrap().len(), 4);
    assert_eq!(value["data"]["backend_calls"], 4);

    for name in ["semantic", "graph"] {
        let result = result(results, name);
        assert_eq!(result["ok"], false, "{name}: {result}");
        assert_eq!(result["error"]["code"], "timeout", "{name}: {result}");
        assert_eq!(result["error"]["message"], "timeout", "{name}: {result}");
        assert!(result["data"].is_null());
        assert!(result["latency_ms"].is_null());
    }
    for name in ["preferences", "wm"] {
        let result = result(results, name);
        assert_eq!(result["ok"], true, "{name}: {result}");
        assert!(result["latency_ms"].as_f64().is_some(), "{name}: {result}");
    }
    assert_eq!(
        result(results, "preferences")["data"],
        json!({"语言 偏好": "中文"})
    );
    assert_eq!(result(results, "wm")["data"], json!({"step": 2}));
    assert!(
        calls.load(Ordering::SeqCst) >= 2,
        "both search lanes queried the backend"
    );

    // With a deadline longer than the backend delay every lane finishes.
    let (status, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "alice",
            "timeout_ms": 3000,
            "queries": [
                {"name": "semantic", "kind": "search", "query": "中文回答", "tiers": ["semantic"]}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let semantic = result(&value["data"]["results"], "semantic");
    assert_eq!(semantic["ok"], true, "{semantic}");
    assert_eq!(semantic["data"]["hits"].as_array().unwrap().len(), 1);
}

#[tokio::test]
async fn a_lane_business_error_does_not_affect_the_others() {
    let harness = harness();
    seed(&harness).await;

    let (status, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "alice",
            "queries": [
                {"name": "semantic-read", "kind": "read", "tier": "semantic"},
                {"name": "graph-no-query", "kind": "read", "tier": "graph"},
                {"name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1"},
                {"name": "semantic", "kind": "search", "query": "中文回答", "tiers": ["semantic"]},
                {"name": "bad-tier", "kind": "search", "query": "x", "tiers": ["nope"]},
                {"name": "bad-type", "kind": "read", "tier": "wm", "task_id": "t1", "limit": "soon"}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = &value["data"]["results"];
    assert_eq!(results.as_array().unwrap().len(), 6);

    let semantic_read = result(results, "semantic-read");
    assert_eq!(semantic_read["ok"], false, "{semantic_read}");
    assert_eq!(semantic_read["error"]["code"], "422");
    assert!(semantic_read["error"]["message"]
        .as_str()
        .unwrap()
        .contains("read through search"));
    assert!(semantic_read["data"].is_null());

    let graph = result(results, "graph-no-query");
    assert_eq!(graph["ok"], false, "{graph}");
    assert_eq!(graph["error"]["code"], "422");
    assert!(graph["error"]["message"]
        .as_str()
        .unwrap()
        .contains("requires query"));

    // The original message and code, not a generic one.
    let (single_status, single) = harness
        .call("/v1/memory/read", scope(json!({"tier": "semantic"})))
        .await;
    assert_eq!(single_status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(semantic_read["error"]["message"], single["message"]);
    assert_eq!(semantic_read["error"]["code"], single["code"].to_string());

    let bad_tier = result(results, "bad-tier");
    assert_eq!(bad_tier["ok"], false, "{bad_tier}");
    assert_eq!(bad_tier["error"]["code"], "422");

    let bad_type = result(results, "bad-type");
    assert_eq!(bad_type["ok"], false, "{bad_type}");
    assert_eq!(bad_type["error"]["code"], "422");
    assert!(bad_type["error"]["message"]
        .as_str()
        .unwrap()
        .contains("Invalid request body"));

    for name in ["stm", "semantic"] {
        assert_eq!(result(results, name)["ok"], true, "{name}");
    }
    assert_eq!(result(results, "stm")["data"].as_array().unwrap().len(), 2);

    // A search lane without its required `query` fails alone, with the same
    // message the single endpoint would produce for an invalid body.
    let (status, value) = harness
        .retrieve(scope(json!({
            "queries": [
                {"name": "no-query", "kind": "search", "tiers": ["semantic"]},
                {"name": "ok", "kind": "search", "query": "中文回答", "tiers": ["semantic"]}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = &value["data"]["results"];
    let missing = result(results, "no-query");
    assert_eq!(missing["ok"], false, "{missing}");
    assert_eq!(missing["error"]["code"], "422");
    assert!(missing["error"]["message"]
        .as_str()
        .unwrap()
        .contains("missing field `query`"));
    assert_eq!(result(results, "ok")["ok"], true);
}

// ------------------------------------------------------------- envelope

#[tokio::test]
async fn duplicate_names_are_rejected() {
    let harness = harness();
    let (status, value) = harness
        .retrieve(scope(json!({
            "queries": [
                {"name": "a", "kind": "read", "tier": "preferences"},
                {"name": "b", "kind": "search", "query": "x"},
                {"name": "a", "kind": "search", "query": "y"}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
    assert_eq!(value["status"], "error");
    assert_eq!(value["code"], 422);
    assert!(value["message"]
        .as_str()
        .unwrap()
        .contains("duplicate query name"));
    assert!(value["data"].is_null(), "no partial results");
}

#[tokio::test]
async fn more_than_sixteen_queries_are_rejected() {
    let harness = harness();
    let queries: Vec<Value> = (0..17)
        .map(|index| json!({"name": format!("q{index}"), "kind": "search", "query": "x"}))
        .collect();
    let (status, value) = harness.retrieve(scope(json!({"queries": queries}))).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
    assert_eq!(value["code"], 422);
    assert!(value["message"].as_str().unwrap().contains("at most 16"));

    // Exactly 16 is accepted.
    let queries: Vec<Value> = (0..16)
        .map(|index| json!({"name": format!("q{index}"), "kind": "search", "query": "x"}))
        .collect();
    let (status, value) = harness.retrieve(scope(json!({"queries": queries}))).await;
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["data"]["results"].as_array().unwrap().len(), 16);
    assert_eq!(value["data"]["backend_calls"], 16);
}

#[tokio::test]
async fn an_empty_or_missing_query_list_is_rejected() {
    let harness = harness();
    let (status, value) = harness.retrieve(scope(json!({"queries": []}))).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
    assert!(value["message"]
        .as_str()
        .unwrap()
        .contains("at least one query"));

    let (status, value) = harness.retrieve(scope(json!({}))).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
    assert_eq!(value["code"], 422);

    let (status, value) = harness
        .retrieve(scope(json!({"queries": {"name": "a"}})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{value}");
    assert_eq!(value["code"], 422);
}

#[tokio::test]
async fn query_names_and_kinds_are_validated() {
    let harness = harness();
    for (name, label) in [
        ("", "empty"),
        ("has space", "space"),
        ("中文", "non-ascii"),
        ("a/b", "slash"),
        ("a.b", "dot"),
        (&"x".repeat(65), "too long"),
    ] {
        let (status, value) = harness
            .retrieve(scope(json!({
                "queries": [{"name": name, "kind": "search", "query": "x"}]
            })))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{label}: {value}");
        assert!(
            value["message"]
                .as_str()
                .unwrap()
                .contains("invalid query name"),
            "{label}: {value}"
        );
    }

    // The longest legal name and every legal character class.
    let legal = format!("{}-_", "A".repeat(62));
    assert_eq!(legal.len(), 64);
    let (status, value) = harness
        .retrieve(scope(json!({
            "queries": [{"name": legal, "kind": "search", "query": "x"}]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");

    for kind in [
        json!(""),
        json!("SEARCH"),
        json!("lookup"),
        json!(7),
        json!(null),
    ] {
        let (status, value) = harness
            .retrieve(scope(json!({
                "queries": [{"name": "a", "kind": kind, "query": "x"}]
            })))
            .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{kind:?}: {value}"
        );
        assert_eq!(value["code"], 422, "{kind:?}");
    }

    // A missing `kind` or `name` is an envelope error as well.
    for item in [
        json!({"name": "a", "query": "x"}),
        json!({"kind": "search", "query": "x"}),
    ] {
        let (status, value) = harness
            .retrieve(scope(json!({"queries": [item.clone()]})))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{item}: {value}");
        assert_eq!(value["code"], 422, "{item}");
    }
}

#[tokio::test]
async fn unknown_fields_are_ignored_and_bad_types_are_rejected() {
    let harness = harness();
    seed(&harness).await;

    // Unknown fields on the envelope and on a query are ignored, so AMF can add
    // fields (max_queries, anything else) without a coordinated release.
    let (status, value) = harness
        .retrieve(scope(json!({
            "actor_user_id": "alice",
            "trace_id": "abc",
            "queries": [
                {"name": "semantic", "kind": "search", "query": "中文回答", "tiers": ["semantic"],
                 "max_queries": 2, "future_flag": true},
                {"name": "preferences", "kind": "read", "tier": "preferences", "user_id": "alice",
                 "limit": 50, "max_queries": 2}
            ],
            "timeout_ms": 1500,
            "extra": {"nested": [1, 2]}
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = &value["data"]["results"];
    assert_eq!(result(results, "semantic")["ok"], true);
    assert_eq!(result(results, "preferences")["ok"], true);

    // A known field of the wrong type is a 422 for the envelope itself.
    for (field, bad) in [
        ("queries", json!("nope")),
        ("actor_user_id", json!(7)),
        ("timeout_ms", json!([1])),
    ] {
        let mut body = scope(json!({
            "queries": [{"name": "a", "kind": "search", "query": "x"}]
        }));
        body[field] = bad.clone();
        let (status, value) = harness.retrieve(body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{field}: {value}");
        assert_eq!(value["code"], 422, "{field}");
    }

    // A known query field of the wrong type fails only that query.
    let (status, value) = harness
        .retrieve(scope(json!({
            "queries": [
                {"name": "bad", "kind": "search", "query": 5},
                {"name": "good", "kind": "search", "query": "中文回答", "tiers": ["semantic"]}
            ]
        })))
        .await;
    assert_eq!(status, StatusCode::OK, "{value}");
    let results = &value["data"]["results"];
    assert_eq!(result(results, "bad")["ok"], false);
    assert_eq!(result(results, "bad")["error"]["code"], "422");
    assert_eq!(result(results, "good")["ok"], true);

    // A non-positive deadline is an envelope error.
    for timeout in [json!(0), json!(-1)] {
        let (status, value) = harness
            .retrieve(scope(json!({
                "queries": [{"name": "a", "kind": "search", "query": "x"}],
                "timeout_ms": timeout
            })))
            .await;
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "{timeout}: {value}"
        );
        assert!(value["message"].as_str().unwrap().contains("timeout_ms"));
    }
}

#[tokio::test]
async fn retrieve_uses_the_same_auth_and_tenant_rules() {
    let harness = harness_with(Some(KEY), "tenant-a,tenant-b");
    let body = scope(json!({"queries": [{"name": "a", "kind": "search", "query": "x"}]}));

    let (status, value) = harness
        .post("/v1/memory/retrieve", None, body.clone())
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(value["code"], 401);

    let (status, _value) = harness
        .post("/v1/memory/retrieve", Some("wrong-key"), body.clone())
        .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, value) = harness
        .call(
            "/v1/memory/retrieve",
            json!({
                "tenant_id": "tenant-c", "workspace_id": "ws-1",
                "queries": [{"name": "a", "kind": "search", "query": "x"}]
            }),
        )
        .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{value}");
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
            "/v1/memory/retrieve",
            json!({"workspace_id": "ws-1", "queries": [{"name": "a", "kind": "search", "query": "x"}]}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    assert_eq!(value["code"], 400);

    let (status, value) = harness
        .call(
            "/v1/memory/retrieve",
            json!({"tenant_id": "tenant-a", "queries": [{"name": "a", "kind": "search", "query": "x"}]}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{value}");
    assert_eq!(value["code"], 400);

    let unconfigured = harness_with(None, "*");
    let (status, value) = unconfigured
        .post("/v1/memory/retrieve", Some("anything"), body)
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(value["code"], 503);
}

#[tokio::test]
async fn lanes_really_run_concurrently() {
    // 12 lanes against a backend that sleeps 100 ms: sequential execution would
    // need 1.2 s, concurrent execution needs about 0.1 s.
    let (harness, _) = slow_harness(Duration::from_millis(100));
    seed(&harness).await;
    let queries: Vec<Value> = (0..12)
        .map(|index| {
            json!({"name": format!("s{index}"), "kind": "search", "query": "中文回答",
                   "tiers": ["semantic"]})
        })
        .collect();

    let started = std::time::Instant::now();
    let (status, value) = harness
        .retrieve(scope(json!({"timeout_ms": 5000, "queries": queries})))
        .await;
    let elapsed = started.elapsed();
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["data"]["results"].as_array().unwrap().len(), 12);
    assert!(
        elapsed < Duration::from_millis(600),
        "12 lanes of 100 ms took {elapsed:?}, which is not concurrent"
    );
}
