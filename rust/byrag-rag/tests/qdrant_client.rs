//! HTTP contract tests for `QdrantClient` against a strict mock of Qdrant.
//!
//! The mock enforces the real Qdrant `/points` routing:
//! * `PUT /collections/<name>/points?wait=true` upserts `{"points": [...]}`;
//! * `POST /collections/<name>/points` is batch update and answers an upsert body
//!   with 400 `missing field \`ids\`` — the exact failure seen against the A102 edge;
//! * `POST` is used for `points/search`, `points/scroll` and `points/delete`;
//! * `GET` / `PUT` are used for `collections/<name>`.
//!
//! Every test runs on `127.0.0.1:0` with a placeholder API key.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use byrag_rag::clients::qdrant::{DocumentPoint, QuestionPoint, QdrantClient};
use byrag_rag::config::{QdrantAuthMode, QdrantConfig, Secret};
use serde_json::{json, Value};
use tokio::net::TcpListener;

/// Number of points per upsert batch in the client (`UPSERT_BATCH`).
const EXPECTED_BATCH: usize = 64;

/// One HTTP request captured by the strict mock.
#[derive(Debug, Clone)]
struct RequestRecord {
    method: String,
    path: String,
    query: Option<String>,
    body: Value,
}

#[derive(Default)]
struct StateInner {
    /// Whether `GET /collections/<c>` answers 200 (as opposed to 404).
    collections_exist: bool,
    requests: Vec<RequestRecord>,
}

struct StrictMock {
    base_url: String,
    state: Arc<Mutex<StateInner>>,
}

impl StrictMock {
    async fn start(collections_exist: bool) -> Self {
        let state = Arc::new(Mutex::new(StateInner {
            collections_exist,
            requests: Vec::new(),
        }));
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("addr");
        let router = Router::new()
            .fallback(any(qdrant_router))
            .with_state(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            base_url: format!("http://{address}"),
            state,
        }
    }

    fn requests(&self) -> Vec<RequestRecord> {
        self.state.lock().expect("state").requests.clone()
    }

    fn matching(&self, method: &str, path_suffix: &str) -> Vec<RequestRecord> {
        self.requests()
            .into_iter()
            .filter(|record| record.method == method && record.path.ends_with(path_suffix))
            .collect()
    }
}

fn qdrant_ok() -> Value {
    json!({ "result": { "operation_id": 1, "status": "completed" }, "status": "ok", "time": 0.001 })
}

fn bad_request(message: &str) -> Json<Value> {
    Json(json!({ "status": { "error": message }, "time": 0.001 }))
}

async fn qdrant_router(
    State(state): State<Arc<Mutex<StateInner>>>,
    method: Method,
    uri: Uri,
    body: Bytes,
) -> Response {
    let path = uri.path().to_string();
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let record = RequestRecord {
        method: method.to_string(),
        path: path.clone(),
        query: uri.query().map(str::to_string),
        body: parsed.clone(),
    };

    let response: Response = {
        let mut guard = state.lock().expect("state");
        guard.requests.push(record);

        let rest = path.trim_start_matches('/');
        // Paths look like `qdrant/collections/<name>/points[/search|...]` or
        // `collections/<name>...`.
        let after_collections = rest.split_once("collections/").map(|(_, tail)| tail);
        let Some(tail) = after_collections else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let mut segments = tail.split('/');
        let _collection = segments.next().unwrap_or_default();
        let operation = segments.collect::<Vec<_>>().join("/");

        let result: Response = match (method.as_str(), operation.as_str()) {
            ("GET", "") => {
                if guard.collections_exist {
                    (StatusCode::OK, Json(json!({ "result": { "status": "green" } }))).into_response()
                } else {
                    (
                        StatusCode::NOT_FOUND,
                        bad_request("Not found: Collection doesn't exist!"),
                    )
                        .into_response()
                }
            }
            ("PUT", "") => {
                let vectors = &parsed["vectors"];
                if vectors["size"].is_null() || vectors["distance"] != "Cosine" {
                    (StatusCode::BAD_REQUEST, bad_request("invalid collection vectors config")).into_response()
                } else {
                    guard.collections_exist = true;
                    (StatusCode::OK, Json(qdrant_ok())).into_response()
                }
            }
            // Upsert is PUT /collections/<c>/points.
            ("PUT", "points") => {
                let Some(points) = parsed["points"].as_array() else {
                    return (StatusCode::BAD_REQUEST, bad_request("Format error in JSON body: missing field `points`"))
                        .into_response();
                };
                if points.is_empty() {
                    (StatusCode::BAD_REQUEST, bad_request("Bad request: empty points")).into_response()
                } else if points.iter().any(|point| {
                    point.get("id").is_none()
                        || point.get("vector").and_then(Value::as_array).is_none()
                        || point.get("payload").and_then(Value::as_object).is_none()
                }) {
                    (StatusCode::BAD_REQUEST, bad_request("point requires id, vector and payload")).into_response()
                } else {
                    (StatusCode::OK, Json(qdrant_ok())).into_response()
                }
            }
            // POST /collections/<c>/points is batch update, which expects `ids`.
            ("POST", "points") => {
                if parsed.get("ids").is_none() {
                    (
                        StatusCode::BAD_REQUEST,
                        bad_request("Format error in JSON body: missing field `ids` at line 1 column 66277"),
                    )
                        .into_response()
                } else {
                    (StatusCode::OK, Json(qdrant_ok())).into_response()
                }
            }
            ("POST", "points/search") => {
                if parsed.get("vector").is_none() {
                    (StatusCode::BAD_REQUEST, bad_request("missing field `vector`")).into_response()
                } else {
                    let tenant = parsed["filter"]["must"][0]["match"]["value"].clone();
                    (
                        StatusCode::OK,
                        Json(json!({
                            "result": [{
                                "id": "00000000-0000-0000-0000-000000000001",
                                "score": 0.95,
                                "payload": {
                                    "tenant_id": tenant,
                                    "doc_id": "doc_size_100_chunk_0",
                                    "source": "doc.md",
                                    "text": "chunk text",
                                    "question": "a question",
                                    "doc_ids": ["doc_size_100_chunk_0"]
                                }
                            }],
                            "status": "ok"
                        })),
                    )
                        .into_response()
                }
            }
            ("POST", "points/scroll") => {
                if parsed.get("filter").is_none() {
                    (StatusCode::BAD_REQUEST, bad_request("missing field `filter`")).into_response()
                } else {
                    (
                        StatusCode::OK,
                        Json(json!({
                            "result": {
                                "points": [{
                                    "id": "00000000-0000-0000-0000-000000000001",
                                    "payload": {
                                        "tenant_id": parsed["filter"]["must"][0]["match"]["value"],
                                        "doc_id": "doc_size_100_chunk_0",
                                        "source": "doc.md",
                                        "text": "chunk text"
                                    }
                                }],
                                "next_page_offset": null
                            },
                            "status": "ok"
                        })),
                    )
                        .into_response()
                }
            }
            ("POST", "points/delete") => {
                if parsed.get("filter").is_none() && parsed.get("points").is_none() {
                    (StatusCode::BAD_REQUEST, bad_request("missing field `filter` or `points`")).into_response()
                } else {
                    (StatusCode::OK, Json(qdrant_ok())).into_response()
                }
            }
            _ => StatusCode::NOT_FOUND.into_response(),
        };
        result
    };

    response
}

fn client(base_url: &str) -> QdrantClient {
    client_with_edge(base_url, false)
}

fn client_with_edge(base_url: &str, edge: bool) -> QdrantClient {
    let url = if edge {
        format!("{base_url}/qdrant")
    } else {
        base_url.to_string()
    };
    QdrantClient::new(QdrantConfig {
        url: Some(url),
        api_key: Secret::new("mock-qdrant-key"),
        timeout: std::time::Duration::from_secs(3),
        auth_mode: if edge {
            Some(QdrantAuthMode::Bearer)
        } else {
            Some(QdrantAuthMode::ApiKey)
        },
        documents_collection: "byrag_documents".to_string(),
        questions_collection: "byrag_questions".to_string(),
        vector_size: 4,
    })
    .expect("client")
}

fn document_points(count: usize) -> Vec<DocumentPoint> {
    (0..count)
        .map(|index| DocumentPoint {
            doc_id: format!("notes.md_size_1000_chunk_{index}"),
            text: format!("chunk number {index}"),
            source: "notes.md".to_string(),
            vector: vec![0.1, 0.2, 0.3, index as f32],
        })
        .collect()
}

#[tokio::test]
async fn upsert_documents_uses_put_with_wait_and_points_batches() {
    let mock = StrictMock::start(true).await;
    let client = client_with_edge(&mock.base_url, true);
    let points = document_points(2 * EXPECTED_BATCH + 2);

    let written = client.upsert_documents("tenant_a", &points).await.expect("upsert");
    assert_eq!(written, 2 * EXPECTED_BATCH + 2);

    // Every write to /points is a PUT with ?wait=true and a {"points": [...]} body,
    // split into batches of UPSERT_BATCH (64 + 64 + 2).
    let upserts = mock.matching("PUT", "/points");
    assert_eq!(upserts.len(), 3, "expected three batches");
    let batch_sizes: Vec<usize> = upserts
        .iter()
        .map(|request| {
            assert_eq!(request.path, "/qdrant/collections/byrag_documents/points");
            assert_eq!(request.query.as_deref(), Some("wait=true"), "wait=true must be set");
            assert_eq!(
                request.body.as_object().map(|object| object.len()),
                Some(1),
                "the body must be exactly {{\"points\": [...]}}: {}",
                request.body
            );
            assert!(request.body.get("ids").is_none());
            request.body["points"].as_array().expect("points").len()
        })
        .collect();
    assert_eq!(batch_sizes, vec![EXPECTED_BATCH, EXPECTED_BATCH, 2]);

    // The first batch carries the expected payload and vector.
    let first = &upserts[0].body["points"][0];
    assert_eq!(first["payload"]["tenant_id"], "tenant_a");
    assert_eq!(first["payload"]["doc_id"], "notes.md_size_1000_chunk_0");
    assert_eq!(first["payload"]["source"], "notes.md");
    assert_eq!(first["payload"]["text"], "chunk number 0");
    assert_eq!(first["vector"].as_array().map(Vec::len), Some(4));

    // No POST to /points ever happened (that is batch update, and it 400s).
    assert!(mock.matching("POST", "/points").is_empty(), "POST /points must never be used for upsert");

    // The pre-existing collection was checked with GET and not re-created.
    let collections_get = mock.matching("GET", "/collections/byrag_documents");
    assert_eq!(collections_get.len(), 1);
    assert!(mock.matching("PUT", "/collections/byrag_documents").is_empty());
}

#[tokio::test]
async fn upsert_questions_uses_put_and_batches() {
    let mock = StrictMock::start(true).await;
    let client = client(&mock.base_url);
    let questions: Vec<QuestionPoint> = (0..(EXPECTED_BATCH + 5))
        .map(|index| QuestionPoint {
            question: format!("question {index}?"),
            doc_ids: vec![format!("d{index}")],
            vector: vec![0.0, 0.5, 0.25, 0.125],
        })
        .collect();

    let written = client.upsert_questions("tenant_b", &questions).await.expect("upsert questions");
    assert_eq!(written, EXPECTED_BATCH + 5);

    let upserts = mock.matching("PUT", "/points");
    assert_eq!(upserts.len(), 2);
    for request in &upserts {
        assert_eq!(request.path, "/collections/byrag_questions/points");
        assert_eq!(request.query.as_deref(), Some("wait=true"));
        assert!(request.body.get("points").is_some());
        assert_eq!(request.body["points"][0]["payload"]["doc_ids"].as_array().map(Vec::len), Some(1));
    }
    assert_eq!(upserts[0].body["points"].as_array().unwrap().len(), EXPECTED_BATCH);
    assert_eq!(upserts[1].body["points"].as_array().unwrap().len(), 5);
    assert_eq!(upserts[0].body["points"][0]["payload"]["tenant_id"], "tenant_b");
    assert!(mock.matching("POST", "/points").is_empty());
}

#[tokio::test]
async fn a_post_to_points_is_rejected_by_the_strict_mock_proving_the_contract() {
    // Sanity check on the mock itself: sending the old (broken) request shape fails
    // with the exact A102 error, so a regression in the client cannot pass silently.
    let mock = StrictMock::start(true).await;
    let http = reqwest::Client::new();
    let response = http
        .post(format!("{}/qdrant/collections/byrag_documents/points?wait=true", mock.base_url))
        .bearer_auth("mock-qdrant-key")
        .json(&json!({ "points": document_points(1).iter().map(|p| json!({"id": "1", "vector": p.vector, "payload": {"tenant_id": "t"}})).collect::<Vec<_>>() }))
        .send()
        .await
        .expect("send");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: Value = response.json().await.expect("json");
    assert!(
        body["status"]["error"].as_str().unwrap().contains("missing field `ids`"),
        "{body}"
    );
}

#[tokio::test]
async fn upsert_creates_a_missing_collection_with_get_then_put() {
    let mock = StrictMock::start(false).await;
    let client = client(&mock.base_url);

    let written = client.upsert_documents("tenant_a", &document_points(1)).await.expect("upsert");
    assert_eq!(written, 1);

    let all = mock.requests();
    let sequence: Vec<(&str, &str)> = all
        .iter()
        .map(|record| (record.method.as_str(), record.path.as_str()))
        .collect();
    assert_eq!(
        sequence,
        [
            ("GET", "/collections/byrag_documents"),
            ("PUT", "/collections/byrag_documents"),
            ("PUT", "/collections/byrag_documents/points"),
        ]
    );
    assert_eq!(
        all[1].body,
        json!({ "vectors": { "size": 4, "distance": "Cosine" } })
    );
    assert_eq!(all[2].query.as_deref(), Some("wait=true"));
}

#[tokio::test]
async fn empty_upsert_sends_nothing() {
    let mock = StrictMock::start(true).await;
    let client = client(&mock.base_url);
    assert_eq!(client.upsert_documents("tenant_a", &[]).await.expect("empty"), 0);
    assert_eq!(client.upsert_questions("tenant_a", &[]).await.expect("empty"), 0);
    assert!(mock.requests().is_empty(), "no HTTP call for an empty batch");
}

#[tokio::test]
async fn other_qdrant_endpoints_use_the_expected_methods() {
    let mock = StrictMock::start(true).await;
    let client = client(&mock.base_url);
    let vector = vec![0.1f32, 0.2, 0.3, 0.4];

    // Search: POST points/search (documents and questions).
    let docs = client.search_documents("tenant_a", &vector, 5).await.expect("search docs");
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].doc_id, "doc_size_100_chunk_0");
    let questions = client.search_questions("tenant_a", &vector, 5).await.expect("search questions");
    assert_eq!(questions.len(), 1);
    assert_eq!(questions[0].doc_ids, ["doc_size_100_chunk_0"]);

    // Scroll: POST points/scroll.
    let fetched = client
        .fetch_documents("tenant_a", &["doc_size_100_chunk_0".to_string()])
        .await
        .expect("scroll");
    assert_eq!(fetched.len(), 1);

    // Delete: POST points/delete.
    client
        .delete_chunks("tenant_a", &["doc_size_100_chunk_0".to_string()])
        .await
        .expect("delete chunks");
    client
        .delete_questions_for_chunks("tenant_a", &["doc_size_100_chunk_0".to_string()])
        .await
        .expect("delete questions");

    // ensure_collection on an existing collection: GET only.
    let created = client.ensure_collection("byrag_documents").await.expect("ensure");
    assert!(!created);
    client.ensure_collections().await.expect("ensure both");

    // Check every recorded request's method matches its endpoint.
    let mut methods_by_endpoint: HashMap<String, Vec<String>> = HashMap::new();
    for record in mock.requests() {
        let endpoint = record
            .path
            .split_once("/collections/")
            .map(|(_, rest)| rest.split_once('/').map(|(_, tail)| tail).unwrap_or(""))
            .unwrap_or("")
            .to_string();
        methods_by_endpoint
            .entry(endpoint)
            .or_default()
            .push(record.method.clone());
    }
    assert_eq!(methods_by_endpoint.get("points/search").map(Vec::as_slice), Some(&["POST".to_string(), "POST".to_string()][..]));
    assert_eq!(methods_by_endpoint.get("points/scroll").map(Vec::as_slice), Some(&["POST".to_string()][..]));
    assert_eq!(methods_by_endpoint.get("points/delete").map(Vec::as_slice), Some(&["POST".to_string(), "POST".to_string()][..]));
    assert_eq!(methods_by_endpoint.get("points").map(Vec::as_slice), None, "no writes in this test");
    // 1 explicit ensure_collection + 2 from ensure_collections = 3 GETs, 0 PUTs.
    assert_eq!(
        methods_by_endpoint.get("").map(Vec::as_slice),
        Some(&["GET".to_string(), "GET".to_string(), "GET".to_string()][..])
    );
}
