//! End-to-end test of the memory service with the Qdrant vector backend wired in.
//!
//! Embeddings and Qdrant are local mock servers on `127.0.0.1:0`; nothing here
//! reaches the network or needs a credential.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{Method, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::any;
use axum::{Json, Router};
use byrag_memory::{MemoryConfig, MemoryService, TenantAllowList};
use byrag_types::{DeleteByPathRequest, SearchRequest, StatsRequest, VectorRecall, WriteRequest};
use byrag_vector_adapter::QdrantVectorBackend;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

const KEY: &str = "test-service-key";
const TENANT: &str = "tenant-a";
const WORKSPACE: &str = "ws-1";
const COLLECTION: &str = "byrag_amf_memory";
const DIM: usize = 8;

#[derive(Default)]
struct MockState {
    requests: Mutex<Vec<(String, String, Value)>>,
    points: Mutex<Vec<Value>>,
    fail_qdrant: Mutex<bool>,
    /// When set, a delete request really removes the points its filter matches.
    /// Off by default: the "sloppy backend" tests rely on a delete that is
    /// ignored, so the service's own re-resolution is what keeps hits honest.
    honour_delete_filter: Mutex<bool>,
}

/// Whether a stored point (a Qdrant upsert body) satisfies a delete filter.
///
/// Supports the two shapes this suite sends: `must` of `match.value` /
/// `match.any` conditions (all must hold) and an optional `must_not`.
fn filter_matches(filter: &Value, point: &Value) -> bool {
    let payload = &point["payload"];
    let holds = |condition: &Value| -> bool {
        let Some(key) = condition["key"].as_str() else {
            return false;
        };
        let value = &payload[key];
        if let Some(expected) = condition["match"]["value"].as_str() {
            return value.as_str() == Some(expected);
        }
        condition["match"]["any"].as_array().is_some_and(|any| {
            any.iter()
                .any(|item| Some(item.as_str().unwrap_or_default()) == value.as_str())
        })
    };
    let must = filter["must"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let must_not = filter["must_not"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    must.iter().all(holds) && !must_not.iter().any(holds)
}

impl MockState {
    fn record(&self, method: &str, path: &str, body: Value) {
        self.requests
            .lock()
            .unwrap()
            .push((method.to_string(), path.to_string(), body));
    }

    fn requests_for(&self, method: &str, path: &str) -> Vec<Value> {
        self.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|(m, p, _)| m == method && p == path)
            .map(|(_, _, body)| body.clone())
            .collect()
    }

    fn set_fail(&self, fail: bool) {
        *self.fail_qdrant.lock().unwrap() = fail;
    }

    fn honour_deletes(&self, honour: bool) {
        *self.honour_delete_filter.lock().unwrap() = honour;
    }

    /// Entry ids of the stored points of one tenant/workspace, sorted.
    fn entry_ids(&self, tenant: &str, workspace: &str) -> Vec<String> {
        let mut ids: Vec<String> = self
            .points
            .lock()
            .unwrap()
            .iter()
            .filter(|point| {
                point["payload"]["amf_tenant_id"] == tenant
                    && point["payload"]["amf_workspace_id"] == workspace
            })
            .map(|point| point["payload"]["entry_id"].as_str().unwrap().to_string())
            .collect();
        ids.sort();
        ids
    }

    /// One stored point of the workspace, by entry id.
    fn point_of(&self, entry_id: &str) -> Option<Value> {
        self.points
            .lock()
            .unwrap()
            .iter()
            .find(|point| point["payload"]["entry_id"] == entry_id)
            .cloned()
    }

    fn add_ghost(&self) {
        self.points.lock().unwrap().push(json!({
            "id": "00000000-0000-5000-8000-0000000000ff",
            "score": 0.99,
            "payload": {
                "entry_id": "ghost",
                "amf_tenant_id": TENANT,
                "amf_workspace_id": WORKSPACE,
                "tier": "semantic",
                "scope": "project",
                "memory_kind": "semantic_fact",
                "owner_user_id": "",
                "path": "memory/ghost.md",
                "line": 1,
                "created_at": "2026-01-01T00:00:00+00:00",
                "text": "ghost",
                "content_hash": "00"
            }
        }));
    }
}

async fn dispatch(
    State(state): State<Arc<MockState>>,
    method: Method,
    uri: Uri,
    body: Bytes,
) -> impl IntoResponse {
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let path = uri.path().to_string();
    let method = method.as_str().to_ascii_uppercase();
    state.record(&method, &path, parsed.clone());

    if path == "/v1/embeddings" {
        let inputs = parsed["input"].as_array().cloned().unwrap_or_default();
        let data: Vec<Value> = inputs
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let seed = text
                    .as_str()
                    .unwrap_or_default()
                    .chars()
                    .fold(0_u32, |acc, c| acc.wrapping_mul(31).wrapping_add(c as u32));
                let vector: Vec<f64> = (0..DIM)
                    .map(|j| ((seed.wrapping_add(j as u32) % 251) as f64) / 251.0)
                    .collect();
                json!({"index": index, "embedding": vector})
            })
            .collect();
        return (StatusCode::OK, Json(json!({"data": data}))).into_response();
    }

    if *state.fail_qdrant.lock().unwrap() {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"status": {"error": "boom"}})),
        )
            .into_response();
    }

    let collection = format!("/collections/{COLLECTION}");
    match (method.as_str(), path.as_str()) {
        ("GET", p) if p == collection => (
            StatusCode::OK,
            Json(json!({"result": {"config": {"params": {"vectors": {"size": DIM, "distance": "Cosine"}}}}})),
        )
            .into_response(),
        ("PUT", p) if p == collection => {
            (StatusCode::OK, Json(json!({"result": true}))).into_response()
        }
        ("PUT", p) if p == format!("{collection}/points") => {
            let mut points = state.points.lock().unwrap();
            for point in parsed["points"].as_array().cloned().unwrap_or_default() {
                let entry_id = point["payload"]["entry_id"].clone();
                points.retain(|existing| existing["payload"]["entry_id"] != entry_id);
                points.push(point);
            }
            (StatusCode::OK, Json(json!({"result": {"status": "completed"}}))).into_response()
        }
        ("POST", p) if p == format!("{collection}/points/delete") => {
            // Ignores the filter unless a test asked for real deletes: the
            // service must re-check every hit against its own index, so a
            // sloppy backend cannot leak.
            if *state.honour_delete_filter.lock().unwrap() {
                state
                    .points
                    .lock()
                    .unwrap()
                    .retain(|point| !filter_matches(&parsed["filter"], point));
            }
            (StatusCode::OK, Json(json!({"result": {"status": "completed"}}))).into_response()
        }
        ("POST", p) if p == format!("{collection}/points/query") => {
            let stored = state.points.lock().unwrap().clone();
            let points: Vec<Value> = stored
                .into_iter()
                .enumerate()
                .map(|(index, point)| {
                    let score = 0.9 - 0.1 * index as f64;
                    json!({"id": point["id"], "score": score, "payload": point["payload"]})
                })
                .collect();
            (StatusCode::OK, Json(json!({"result": {"points": points}}))).into_response()
        }
        _ => (StatusCode::NOT_FOUND, Json(json!({"unexpected": path}))).into_response(),
    }
}

struct MockServer {
    base_url: String,
    state: Arc<MockState>,
    handle: JoinHandle<()>,
}

impl MockServer {
    async fn start() -> Self {
        let state = Arc::new(MockState::default());
        let app = Router::new()
            .fallback(any(dispatch))
            .with_state(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("address");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{address}"),
            state,
            handle,
        }
    }

    fn backend(&self) -> QdrantVectorBackend {
        let env = HashMap::from([
            (
                "EMBEDDING_BASE_URL".to_string(),
                format!("{}/v1", self.base_url),
            ),
            ("QDRANT_URL".to_string(), self.base_url.clone()),
            ("VECTOR_DIM".to_string(), DIM.to_string()),
        ]);
        QdrantVectorBackend::from_lookup(move |key| env.get(key).cloned()).expect("collection")
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

fn service(root: &std::path::Path, backend: Option<QdrantVectorBackend>) -> MemoryService {
    let config = MemoryConfig::new(root, Some(KEY.into()), TenantAllowList::parse("*"));
    let config = match backend {
        Some(backend) => config.with_vector(Arc::new(backend)),
        None => config,
    };
    MemoryService::new(config)
}

fn write(content: &str) -> WriteRequest {
    serde_json::from_value(json!({
        "tenant_id": TENANT, "workspace_id": WORKSPACE,
        "tier": "semantic", "content": content
    }))
    .expect("write request")
}

fn search(query: &str) -> SearchRequest {
    serde_json::from_value(json!({
        "tenant_id": TENANT, "workspace_id": WORKSPACE, "query": query, "top_k": 10
    }))
    .expect("search request")
}

fn delete_entry(entry_id: &str) -> DeleteByPathRequest {
    serde_json::from_value(json!({
        "tenant_id": TENANT, "workspace_id": WORKSPACE, "entry_id": entry_id
    }))
    .expect("delete request")
}

fn points_path() -> String {
    format!("/collections/{COLLECTION}/points")
}

fn query_path() -> String {
    format!("/collections/{COLLECTION}/points/query")
}

fn delete_path() -> String {
    format!("/collections/{COLLECTION}/points/delete")
}

#[tokio::test]
async fn write_upserts_a_scoped_point() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    let response = service.write(write("alpha 记忆")).await.unwrap();

    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 1);
    let payload = &upserts[0]["points"][0]["payload"];
    assert_eq!(payload["entry_id"], response.entry_id);
    assert_eq!(payload["amf_tenant_id"], TENANT);
    assert_eq!(payload["amf_workspace_id"], WORKSPACE);
    assert_eq!(payload["tier"], "semantic");
    assert_eq!(payload["scope"], "project");
    assert_eq!(payload["memory_kind"], "semantic_fact");
    assert_eq!(payload["path"], response.path);
    assert_eq!(payload["line"], response.line_start);
    assert_eq!(payload["text"], "alpha 记忆");
    let hash = payload["content_hash"].as_str().expect("content_hash");
    assert_eq!(hash.len(), 64);
    assert!(hash.chars().all(|c| c.is_ascii_hexdigit()));
    // Shared tiers have no owner.
    assert_eq!(payload["owner_user_id"], "");
}

#[tokio::test]
async fn private_writes_carry_the_owner() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    service
        .write(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE,
                "tier": "stm", "conversation_id": "c1",
                "content": "alice turn", "actor_user_id": "alice"
            }))
            .unwrap(),
        )
        .await
        .unwrap();

    let upserts = server.state.requests_for("PUT", &points_path());
    let payload = &upserts[0]["points"][0]["payload"];
    assert_eq!(payload["owner_user_id"], "alice");
    assert_eq!(payload["tier"], "stm");
    assert_eq!(payload["memory_kind"], "stm_summary");
}

#[tokio::test]
async fn search_queries_qdrant_with_tenant_and_workspace_and_fuses_once() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    // "beta" is written first, so the mock ranks it above "alpha" by vector score.
    let beta = service.write(write("beta")).await.unwrap();
    let alpha = service.write(write("alpha")).await.unwrap();

    let response = service.search(search("alpha")).await.unwrap();

    let queries = server.state.requests_for("POST", &query_path());
    assert_eq!(queries.len(), 1);
    let must = queries[0]["filter"]["must"].as_array().expect("must");
    assert_eq!(
        must[0],
        json!({"key": "amf_tenant_id", "match": {"value": TENANT}})
    );
    assert_eq!(
        must[1],
        json!({"key": "amf_workspace_id", "match": {"value": WORKSPACE}})
    );

    // Lexical finds only "alpha" (rank 0); the vector list has "beta" at rank 0
    // and "alpha" at rank 1. One RRF pass (k = 60) gives:
    let ids: Vec<&str> = response
        .hits
        .iter()
        .map(|hit| hit.entry_id.as_deref().unwrap())
        .collect();
    assert_eq!(ids, [alpha.entry_id.as_str(), beta.entry_id.as_str()]);
    let alpha_score = response.hits[0].score;
    let beta_score = response.hits[1].score;
    assert!(
        (alpha_score - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-12,
        "{alpha_score}"
    );
    assert!((beta_score - 1.0 / 61.0).abs() < 1e-12, "{beta_score}");

    // The service resolved the vector hits against its own index.
    assert_eq!(response.hits[0].path, alpha.path);
    assert_eq!(response.hits[0].line, alpha.line_start);
    assert!(response.hits[0].snippet.contains("alpha"));
}

#[tokio::test]
async fn unknown_vector_hits_are_dropped() {
    let server = MockServer::start().await;
    server.state.add_ghost();
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    let alpha = service.write(write("alpha")).await.unwrap();

    let response = service.search(search("alpha")).await.unwrap();

    let ids: Vec<&str> = response
        .hits
        .iter()
        .map(|hit| hit.entry_id.as_deref().unwrap())
        .collect();
    assert_eq!(
        ids,
        [alpha.entry_id.as_str()],
        "the ghost point is not in the index"
    );
}

#[tokio::test]
async fn other_actors_private_entries_are_not_leaked_by_the_vector_backend() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    service
        .write(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE,
                "tier": "stm", "conversation_id": "c1",
                "content": "alice secret", "actor_user_id": "alice"
            }))
            .unwrap(),
        )
        .await
        .unwrap();

    let response = service
        .search(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE,
                "query": "alice secret", "actor_user_id": "bob"
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert!(response.hits.is_empty());

    let response = service
        .search(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE,
                "query": "alice secret", "actor_user_id": "alice"
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.hits.len(), 1);
}

#[tokio::test]
async fn delete_removes_the_point_with_a_scoped_filter() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    let alpha = service.write(write("alpha")).await.unwrap();

    let removed = service
        .delete_by_path(delete_entry(&alpha.entry_id))
        .await
        .unwrap();
    assert_eq!(removed.deleted, 1);

    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(deletes.len(), 1);
    assert_eq!(
        deletes[0]["filter"],
        json!({"must": [
            {"key": "amf_tenant_id", "match": {"value": TENANT}},
            {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
            {"key": "entry_id", "match": {"any": [alpha.entry_id]}},
        ]})
    );
}

#[tokio::test]
async fn search_and_write_fail_open_when_qdrant_is_down() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    let alpha = service.write(write("alpha")).await.unwrap();

    server.state.set_fail(true);
    let written = service.write(write("beta")).await.expect("write survives");
    assert!(!written.entry_id.is_empty());

    let response = service
        .search(search("alpha"))
        .await
        .expect("search survives");
    let ids: Vec<&str> = response
        .hits
        .iter()
        .map(|hit| hit.entry_id.as_deref().unwrap())
        .collect();
    assert_eq!(
        ids,
        [alpha.entry_id.as_str()],
        "lexical recall still answers"
    );

    let removed = service
        .delete_by_path(delete_entry(&alpha.entry_id))
        .await
        .expect("delete survives");
    assert_eq!(removed.deleted, 1);
}

fn preference(value: &str, key: &str) -> WriteRequest {
    serde_json::from_value(json!({
        "tenant_id": TENANT, "workspace_id": WORKSPACE,
        "tier": "preferences", "actor_user_id": "alice",
        "key": key, "value": value
    }))
    .expect("preference write")
}

fn _stm(content: &str, metadata_id: Option<&str>) -> WriteRequest {
    let mut body = json!({
        "tenant_id": TENANT, "workspace_id": WORKSPACE,
        "tier": "stm", "conversation_id": "conv-1", "content": content, "actor_user_id": "alice"
    });
    if let Some(id) = metadata_id {
        body["metadata"] = json!({"id": id});
    }
    serde_json::from_value(body).expect("stm write")
}

fn delete_requests(server: &MockServer) -> Vec<Value> {
    server.state.requests_for("POST", &delete_path())
}

#[tokio::test]
async fn preference_overwrite_deletes_the_superseded_vector_point() {
    let server = MockServer::start().await;
    server.state.honour_deletes(true);
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    let first = service.write(preference("中文", "语言")).await.unwrap();
    let second = service.write(preference("English", "语言")).await.unwrap();
    assert_ne!(first.entry_id, second.entry_id);
    assert!(first.superseded_entry_ids.is_empty());
    assert_eq!(second.superseded_entry_ids, vec![first.entry_id.clone()]);

    assert_eq!(
        server.state.entry_ids(TENANT, WORKSPACE),
        vec![second.entry_id.clone()],
        "only the current version remains"
    );
    let deletes = delete_requests(&server);
    assert_eq!(deletes.len(), 1);
    assert_eq!(
        deletes[0]["filter"],
        json!({"must": [
            {"key": "amf_tenant_id", "match": {"value": TENANT}},
            {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
            {"key": "entry_id", "match": {"any": [first.entry_id]}},
        ]})
    );

    // A second key is an append into the same file: nothing is superseded.
    let other = service.write(preference("dark", "theme")).await.unwrap();
    assert!(other.superseded_entry_ids.is_empty());
    assert_eq!(
        server.state.entry_ids(TENANT, WORKSPACE),
        vec![other.entry_id, second.entry_id]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>()
    );
    assert_eq!(delete_requests(&server).len(), 1);
}

#[tokio::test]
async fn legacy_wm_graph_qdrant_points_never_surface_even_from_sloppy_backend() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    // Real semantic entry (its point gets replaced in Qdrant but mock query ignores filter).
    let fact = service
        .write(write("alpha real semantic fact"))
        .await
        .unwrap();

    // Simulate legacy pre-existing Qdrant points in the same collection that are
    // either absent from SQLite or have legacy wm/graph ids in Qdrant only.
    server.state.points.lock().unwrap().extend([
        json!({"id": "11111111-1111-5111-8111-111111111111", "payload": {
            "entry_id": "legacy-wm-qdrant-only", "amf_tenant_id": TENANT, "amf_workspace_id": WORKSPACE,
            "tier": "wm", "memory_kind": "working_state", "owner_user_id": "alice",
            "path": "wm/alice/t1.md", "line": 1, "text": "alpha legacy wm secret state"
        }}),
        json!({"id": "22222222-2222-5222-8222-222222222222", "payload": {
            "entry_id": "legacy-graph-qdrant-only", "amf_tenant_id": TENANT, "amf_workspace_id": WORKSPACE,
            "tier": "graph", "memory_kind": "kg_relation", "owner_user_id": "",
            "path": "graph/relations/x.md", "line": 1, "text": "alpha legacy graph triple"
        }}),
        // Malicious point pretending entry_id of a valid entry but payload tier wm:
        // service resolves metadata from SQLite (tier=semantic), never trusts payload.
        json!({"id": "33333333-3333-5333-8333-333333333333", "payload": {
            "entry_id": fact.entry_id, "amf_tenant_id": TENANT, "amf_workspace_id": WORKSPACE,
            "tier": "wm", "memory_kind": "working_state", "owner_user_id": "someone-else",
            "path": "wm/other/t.md", "line": 1, "text": "alpha spoofed tier"
        }}),
    ]);

    // Bob (unprivileged, non-owner): never sees legacy wm points; `is_visible` in byrag-vector
    // also drops tier="wm" payload even for admin.
    let bob_hits = service
        .search(serde_json::from_value(json!({
            "tenant_id": TENANT, "workspace_id": WORKSPACE, "query": "alpha", "actor_user_id": "bob", "top_k": 20
        })).unwrap())
        .await
        .unwrap()
        .hits;
    assert!(bob_hits
        .iter()
        .all(|h| h.tier == Some(byrag_types::Tier::Semantic)));
    assert_eq!(bob_hits.len(), 1);

    let admin_hits = service
        .search(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE, "query": "alpha",
                "actor_user_id": "root", "actor_role": "admin", "top_k": 20
            }))
            .unwrap(),
        )
        .await
        .unwrap()
        .hits;
    assert_eq!(
        admin_hits.len(),
        1,
        "legacy wm/graph points dropped for admin too: {admin_hits:?}"
    );
    assert_eq!(
        admin_hits[0].entry_id.as_deref(),
        Some(fact.entry_id.as_str())
    );
    assert_eq!(admin_hits[0].tier, Some(byrag_types::Tier::Semantic));
}

#[tokio::test]
async fn append_writes_do_not_delete_any_vector_point() {
    let server = MockServer::start().await;
    server.state.honour_deletes(true);
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    let first = service.write(write("alpha")).await.unwrap();
    let second = service.write(write("beta")).await.unwrap();
    assert!(first.superseded_entry_ids.is_empty());
    assert!(second.superseded_entry_ids.is_empty());

    assert!(delete_requests(&server).is_empty());
    let mut expected = vec![first.entry_id, second.entry_id];
    expected.sort();
    assert_eq!(server.state.entry_ids(TENANT, WORKSPACE), expected);
}

#[tokio::test]
async fn overwrite_ignores_caller_metadata_id_and_keeps_only_the_new_point() {
    let server = MockServer::start().await;
    server.state.honour_deletes(true);
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));

    let pref_with_id = |val: &str| -> WriteRequest {
        serde_json::from_value(json!({
            "tenant_id": TENANT, "workspace_id": WORKSPACE,
            "tier": "preferences", "actor_user_id": "alice",
            "key": "fixed-id", "value": val, "metadata": {"id": "fixed-id"}
        }))
        .unwrap()
    };
    let first = service.write(pref_with_id("step-1")).await.unwrap();
    let second = service.write(pref_with_id("step-2")).await.unwrap();
    assert_ne!(
        first.entry_id, "fixed-id",
        "caller metadata.id is not trusted"
    );
    assert_ne!(second.entry_id, "fixed-id");
    assert_ne!(first.entry_id, second.entry_id);
    assert_eq!(second.superseded_entry_ids, vec![first.entry_id.clone()]);

    assert_eq!(
        server.state.entry_ids(TENANT, WORKSPACE),
        vec![second.entry_id.clone()],
        "the superseded point was deleted and only the new entry remains"
    );
    assert_eq!(
        server.state.point_of(&second.entry_id).unwrap()["payload"]["text"],
        json!("fixed-id: step-2"),
        "the new point carries the new value"
    );
}

#[tokio::test]
async fn vector_delete_failure_on_overwrite_does_not_fail_the_write() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    service.write(preference("中文", "语言")).await.unwrap();

    server.state.set_fail(true);
    let second = service
        .write(preference("English", "语言"))
        .await
        .expect("the write survives a failed vector delete");
    assert!(!second.entry_id.is_empty());
    assert_eq!(second.superseded_entry_ids.len(), 1);

    let response = service
        .search(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE,
                "query": "English", "actor_user_id": "alice"
            }))
            .unwrap(),
        )
        .await
        .expect("lexical recall still answers");
    assert_eq!(response.hits.len(), 1);
    assert_eq!(
        response.hits[0].entry_id.as_deref(),
        Some(second.entry_id.as_str())
    );
}

#[tokio::test]
async fn rebuild_removes_orphan_vector_points() {
    let server = MockServer::start().await;
    server.state.honour_deletes(true);
    server.state.add_ghost();
    // A point of another tenant sharing the workspace name must survive.
    server.state.points.lock().unwrap().push(json!({
        "id": "00000000-0000-5000-8000-0000000000fe",
        "payload": {
            "entry_id": "other-tenant",
            "amf_tenant_id": "tenant-b",
            "amf_workspace_id": WORKSPACE
        }
    }));
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    let alpha = service.write(write("alpha")).await.unwrap();
    let beta = service.write(write("beta")).await.unwrap();

    let rebuilt = service
        .rebuild(
            serde_json::from_value(json!({"tenant_id": TENANT, "workspace_id": WORKSPACE}))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rebuilt.rebuilt, 2);
    assert_eq!(rebuilt.vector_upserted, 2);
    assert!(!rebuilt.vector_failed);

    let mut expected = vec![alpha.entry_id, beta.entry_id];
    expected.sort();
    assert_eq!(
        server.state.entry_ids(TENANT, WORKSPACE),
        expected,
        "the ghost is gone and both live entries are still there"
    );
    assert_eq!(
        server.state.entry_ids("tenant-b", WORKSPACE),
        vec!["other-tenant"],
        "another tenant is never touched"
    );

    // Nothing left to keep: the workspace is emptied, and only its own points go.
    for entry_id in &expected {
        service
            .delete_by_path(delete_entry(entry_id))
            .await
            .unwrap();
    }
    let rebuilt = service
        .rebuild(
            serde_json::from_value(json!({"tenant_id": TENANT, "workspace_id": WORKSPACE}))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rebuilt.rebuilt, 0);
    assert_eq!(rebuilt.vector_upserted, 0);
    assert!(server.state.entry_ids(TENANT, WORKSPACE).is_empty());
    assert_eq!(
        server.state.entry_ids("tenant-b", WORKSPACE),
        vec!["other-tenant"]
    );
    let last = delete_requests(&server).pop().unwrap();
    assert_eq!(
        last["filter"].get("must_not"),
        None,
        "no empty `any` is sent"
    );
}

#[tokio::test]
async fn query_vector_cache_stats_reach_status_and_metrics() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let mem = service(dir.path(), Some(server.backend()));
    mem.write(write("alpha")).await.unwrap();

    let cold = mem.status(byrag_types::StatusRequest::default());
    let cache = cold.query_vector_cache.expect("qdrant backend has a cache");
    assert_eq!((cache.capacity, cache.ttl_s, cache.entries), (256, 60.0, 0));

    mem.search(search("alpha")).await.unwrap();
    mem.search(search("alpha")).await.unwrap();
    let warm = mem
        .status(byrag_types::StatusRequest::default())
        .query_vector_cache
        .expect("cache");
    assert_eq!((warm.entries, warm.misses, warm.hits), (1, 1, 1));
    assert_eq!(warm.inflight, 0);
    let rendered = serde_json::to_string(&warm).unwrap();
    assert!(!rendered.contains("alpha"), "no query text is reported");

    let metrics = mem.metrics_text();
    assert!(metrics.contains("byrag_memory_query_vector_cache_hits_total 1"));
    assert!(metrics.contains("byrag_memory_query_vector_cache_misses_total 1"));
    assert!(metrics.contains("byrag_memory_query_vector_cache_coalesced_total 0"));
    assert!(metrics.contains("byrag_memory_query_vector_cache_inflight 0"));
    assert!(metrics.contains("byrag_memory_query_vector_cache_entries 1"));
    assert!(!metrics.contains("alpha"));

    // A backend without a cache reports none and adds no cache metrics.
    let other_dir = tempfile::tempdir().unwrap();
    let plain = service(other_dir.path(), None);
    assert_eq!(
        plain
            .status(byrag_types::StatusRequest::default())
            .query_vector_cache,
        None
    );
    assert!(!plain.metrics_text().contains("query_vector_cache"));
}

#[tokio::test]
async fn a_retrieve_batch_embeds_a_shared_query_once() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = Arc::new(service(dir.path(), Some(server.backend())));
    service.write(write("alpha 中文 回答")).await.unwrap();
    // Count embedding requests, not texts: one request per text here.
    let embeds = || {
        server
            .state
            .requests_for("POST", "/v1/embeddings")
            .iter()
            .map(|body| body["input"].as_array().map_or(0, Vec::len))
            .sum::<usize>()
    };
    // The seeded entry made one embedding request already.
    let seeded = embeds();
    assert_eq!(seeded, 1);

    let response = service
        .retrieve(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE, "actor_user_id": "alice",
                "queries": [
                    {"name": "semantic", "kind": "search", "query": "中文 回答", "tiers": ["semantic"]},
                    {"name": "semantic2", "kind": "search", "query": " 中文  回答 ", "tiers": ["semantic"]},
                    {"name": "stm_search", "kind": "search", "query": "中文 回答", "tiers": ["stm"]},
                    {"name": "other", "kind": "search", "query": "another question"},
                    {"name": "stm", "kind": "read", "tier": "stm", "conversation_id": "c1"}
                ]
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        response.results.iter().all(|result| result.ok),
        "{response:?}"
    );
    assert_eq!(
        embeds() - seeded,
        2,
        "three lanes share one embedding; the second query text adds one"
    );
    assert_eq!(
        server.state.requests_for("POST", &query_path()).len(),
        4,
        "every vector lane still queries Qdrant"
    );

    // The next batch with the same texts is served by the query-vector cache.
    let before = embeds();
    service
        .retrieve(
            serde_json::from_value(json!({
                "tenant_id": TENANT, "workspace_id": WORKSPACE, "actor_user_id": "alice",
                "queries": [
                    {"name": "semantic", "kind": "search", "query": "中文 回答", "tiers": ["semantic"]},
                    {"name": "stm_search", "kind": "search", "query": "中文 回答", "tiers": ["stm"]}
                ]
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(embeds(), before, "warm cache: no embedding request");
    assert_eq!(before - seeded, 2);
}

#[tokio::test]
async fn rebuild_reupserts_every_entry_and_reports_failure() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    service.write(write("alpha")).await.unwrap();
    service.write(write("beta")).await.unwrap();
    let before = server.state.requests_for("PUT", &points_path()).len();

    let rebuilt = service
        .rebuild(
            serde_json::from_value(json!({"tenant_id": TENANT, "workspace_id": WORKSPACE}))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(rebuilt.rebuilt, 2);
    assert_eq!(rebuilt.vector_upserted, 2);
    assert!(!rebuilt.vector_failed);
    let after = server.state.requests_for("PUT", &points_path());
    assert_eq!(after.len(), before + 1, "one batched upsert");
    let ids: Vec<&str> = after.last().unwrap()["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|point| point["payload"]["entry_id"].as_str().unwrap())
        .collect();
    assert_eq!(ids.len(), 2);

    server.state.set_fail(true);
    let rebuilt = service
        .rebuild(
            serde_json::from_value(json!({"tenant_id": TENANT, "workspace_id": WORKSPACE}))
                .unwrap(),
        )
        .await
        .expect("rebuild survives a vector failure");
    assert_eq!(rebuilt.rebuilt, 2);
    assert_eq!(rebuilt.vector_upserted, 0);
    assert!(rebuilt.vector_failed);
}

#[tokio::test]
async fn status_and_stats_report_the_vector_backend() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    let service = service(dir.path(), Some(server.backend()));
    service.write(write("alpha")).await.unwrap();

    let status = service.status(byrag_types::StatusRequest::default());
    assert_eq!(status.vector_backend, "qdrant");
    assert!(status.vector);
    assert!(status.vector_enabled);

    let stats = service
        .stats(
            serde_json::from_value::<StatsRequest>(
                json!({"tenant_id": TENANT, "workspace_id": WORKSPACE}),
            )
            .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stats.entries, 1);
    assert!(stats.index.vector_enabled);
}

#[tokio::test]
async fn a_disabled_backend_never_touches_qdrant() {
    let server = MockServer::start().await;
    let dir = tempfile::tempdir().unwrap();
    // No embedding endpoint: the backend is installed but disabled.
    let backend = QdrantVectorBackend::from_lookup(|key| {
        (key == "QDRANT_URL").then(|| server.base_url.clone())
    })
    .expect("collection");
    assert!(!backend.is_enabled());
    let service = service(dir.path(), Some(backend));

    let alpha = service.write(write("alpha")).await.unwrap();
    let response = service.search(search("alpha")).await.unwrap();
    assert_eq!(response.hits.len(), 1);
    assert_eq!(
        response.hits[0].entry_id.as_deref(),
        Some(alpha.entry_id.as_str())
    );
    service
        .delete_by_path(delete_entry(&alpha.entry_id))
        .await
        .unwrap();

    assert!(server.state.requests.lock().unwrap().is_empty());
}
