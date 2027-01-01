//! Qdrant integration tests against a local mock server.

mod common;

use std::time::Duration;

use byrag_models::config::Secret;
use byrag_models::{filter_from, PointId, QdrantClient, QdrantConfig, QdrantPoint};
use common::{json, text, MockServer};
use serde_json::{json, Value};

fn qdrant_config(url: String) -> QdrantConfig {
    QdrantConfig {
        url: Some(url),
        api_key: Secret::new("test-qdrant-key"),
        collection: "byrag_amf_memory".into(),
        timeout: Duration::from_secs(3),
    }
}

fn empty_result() -> Value {
    json!({"result": {"operation_id": 1, "status": "completed"}, "status": true})
}

#[tokio::test]
async fn edge_url_sends_bearer_and_keeps_the_qdrant_prefix() {
    let server = MockServer::json(200, empty_result()).await;
    let url = format!("{}/qdrant", server.base_url);
    let client = QdrantClient::new(qdrant_config(url)).expect("client");
    assert!(client.is_edge());

    client
        .upsert_points(
            "byrag_amf_memory",
            vec![QdrantPoint::new(
                1_u64,
                vec![0.5, 0.25],
                json!({"tenant_id": "t1"}),
            )],
        )
        .await
        .expect("upsert");

    let request = server.only();
    assert_eq!(request.method, "PUT");
    assert_eq!(request.path, "/qdrant/collections/byrag_amf_memory/points");
    assert_eq!(request.query, "wait=true");
    assert_eq!(
        request.header("authorization"),
        Some("Bearer test-qdrant-key")
    );
    assert!(request.header("api-key").is_none());
    assert_eq!(
        request.body,
        json!({"points": [{"id": 1, "vector": [0.5, 0.25], "payload": {"tenant_id": "t1"}}]})
    );
}

#[tokio::test]
async fn direct_url_sends_api_key_header() {
    let server = MockServer::json(200, empty_result()).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");
    assert!(!client.is_edge());

    client
        .delete_points(
            "byrag_amf_memory",
            filter_from(&[("tenant_id", json!("t1"))], &[]).expect("filter"),
        )
        .await
        .expect("delete");

    let request = server.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/collections/byrag_amf_memory/points/delete");
    assert_eq!(request.query, "wait=true");
    assert_eq!(request.header("api-key"), Some("test-qdrant-key"));
    assert!(request.header("authorization").is_none());
    assert_eq!(
        request.body,
        json!({"filter": {"must": [{"key": "tenant_id", "match": {"value": "t1"}}]}})
    );
}

#[tokio::test]
async fn trailing_slash_in_url_is_normalised() {
    let server = MockServer::json(200, empty_result()).await;
    let url = format!("{}/qdrant/", server.base_url);
    let client = QdrantClient::new(qdrant_config(url)).expect("client");

    client
        .delete_points("byrag_amf_memory", json!({"must": []}))
        .await
        .expect("delete");

    assert_eq!(
        server.only().path,
        "/qdrant/collections/byrag_amf_memory/points/delete"
    );
}

#[tokio::test]
async fn ensure_collection_creates_only_when_missing() {
    let server = MockServer::start(|recorded, _| {
        if recorded.method == "GET" {
            text(404, "Not found")
        } else {
            json(200, json!({"result": true, "status": true}))
        }
    })
    .await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let created = client
        .ensure_collection("byrag_amf_memory", 1024)
        .await
        .expect("ensure");

    assert!(created);
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].method, "GET");
    assert_eq!(requests[0].path, "/collections/byrag_amf_memory");
    assert_eq!(requests[1].method, "PUT");
    assert_eq!(requests[1].path, "/collections/byrag_amf_memory");
    assert_eq!(
        requests[1].body,
        json!({"vectors": {"size": 1024, "distance": "Cosine"}})
    );
}

#[tokio::test]
async fn ensure_collection_is_a_no_op_when_it_exists() {
    let server = MockServer::json(
        200,
        json!({"result": {"status": "green", "points_count": 12}, "status": true}),
    )
    .await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let created = client
        .ensure_collection("byrag_amf_memory", 1024)
        .await
        .expect("ensure");

    assert!(!created);
    assert_eq!(
        server.only().method,
        "GET",
        "no PUT when the collection exists"
    );
}

#[tokio::test]
async fn ensure_collection_propagates_non_404_errors() {
    let server = MockServer::start(|_, _| text(500, "qdrant unavailable")).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let err = client
        .ensure_collection("byrag_amf_memory", 8)
        .await
        .expect_err("must fail");

    assert!(err.is_status(500));
    assert_eq!(server.only().method, "GET", "never PUT after a failed GET");
}

#[tokio::test]
async fn ensure_collection_rejects_zero_dimension() {
    let server = MockServer::json(200, empty_result()).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    assert!(client
        .ensure_collection("byrag_amf_memory", 0)
        .await
        .is_err());
    assert_eq!(server.count(), 0);
}

#[tokio::test]
async fn reserved_and_foreign_collection_names_are_refused_without_requests() {
    let server = MockServer::json(200, empty_result()).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    for reserved in byrag_models::qdrant::RESERVED_COLLECTIONS {
        let err = client
            .ensure_collection(reserved, 8)
            .await
            .expect_err("reserved");
        assert!(err.to_string().contains("reserved"), "{reserved}: {err}");

        let err = client
            .upsert_points(
                reserved,
                vec![QdrantPoint::new(1_u64, vec![0.1], json!({}))],
            )
            .await
            .expect_err("reserved");
        assert!(err.to_string().contains("reserved"));

        assert!(client
            .delete_points(reserved, json!({"must": []}))
            .await
            .is_err());
        assert!(client
            .query_points(reserved, &[0.1], 1, None, true)
            .await
            .is_err());
        assert!(client
            .scroll(reserved, 1, None, None, true, false)
            .await
            .is_err());
    }

    // Not the configured collection, even though the prefix is fine.
    let err = client
        .ensure_collection("byrag_other_memory", 8)
        .await
        .expect_err("foreign");
    assert!(err.to_string().contains("only writes to"));
    assert!(client
        .upsert_points(
            "byrag_other_memory",
            vec![QdrantPoint::new(1_u64, vec![0.1], json!({}))]
        )
        .await
        .is_err());

    // Wrong prefix, and a path-traversal attempt.
    assert!(client.ensure_collection("amf_memory", 8).await.is_err());
    assert!(client
        .ensure_collection("byrag_amf_memory/../../admin", 8)
        .await
        .is_err());

    // The convenience wrapper targets the configured collection.
    assert!(client.ensure_configured_collection(0).await.is_err());

    assert_eq!(server.count(), 0, "refusals happen before any request");
}

#[tokio::test]
async fn query_points_path_and_body() {
    let server = MockServer::json(
        200,
        json!({"result": [
            {"id": 7, "score": 0.93, "payload": {"text": "a"}},
            {"id": "6f1b2c3d-0000-0000-0000-000000000001", "score": 0.5, "payload": {"text": "b"}}
        ]}),
    )
    .await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");
    let filter =
        filter_from(&[("tenant_id", json!("t1"))], &[("deleted", json!(true))]).expect("filter");

    let hits = client
        .query_points(
            "byrag_amf_memory",
            &[0.5, 0.25, 0.75],
            5,
            Some(filter.clone()),
            true,
        )
        .await
        .expect("query");

    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].id, PointId::Number(7));
    assert!((hits[0].score - 0.93).abs() < 1e-6);
    assert_eq!(
        hits[0].payload.as_ref().expect("payload")["text"],
        json!("a")
    );
    assert!(matches!(hits[1].id, PointId::Uuid(_)));

    let request = server.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/collections/byrag_amf_memory/points/query");
    assert!(request.query.is_empty());
    assert_eq!(
        request.body,
        json!({
            "query": [0.5, 0.25, 0.75],
            "limit": 5,
            "with_payload": true,
            "with_vector": false,
            "filter": filter,
        })
    );
}

#[tokio::test]
async fn query_points_without_filter_or_payload() {
    let server = MockServer::json(200, json!({"result": []})).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let hits = client
        .query_points("byrag_amf_memory", &[0.1], 1, None, false)
        .await
        .expect("query");

    assert!(hits.is_empty());
    let body = server.only().body;
    assert!(body.get("filter").is_none());
    assert_eq!(body["with_payload"], json!(false));
}

#[tokio::test]
async fn query_points_rejects_empty_vector() {
    let server = MockServer::json(200, json!({"result": []})).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    assert!(client
        .query_points("byrag_amf_memory", &[], 1, None, true)
        .await
        .is_err());
    assert_eq!(server.count(), 0);
}

#[tokio::test]
async fn scroll_returns_points_and_next_offset() {
    let server = MockServer::json(
        200,
        json!({"result": {
            "points": [
                {"id": 1, "payload": {"k": "v"}, "vector": [0.1, 0.2]},
                {"id": 2, "payload": null, "vector": {"default": [0.3, 0.4]}}
            ],
            "next_page_offset": 2
        }}),
    )
    .await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let page = client
        .scroll(
            "byrag_amf_memory",
            2,
            Some(PointId::Number(0)),
            Some(json!({"must": []})),
            true,
            true,
        )
        .await
        .expect("scroll");

    assert_eq!(page.points.len(), 2);
    assert_eq!(
        page.points[0].vector.as_ref().expect("vector"),
        &vec![0.1_f32, 0.2]
    );
    assert_eq!(
        page.points[1].vector.as_ref().expect("named vector"),
        &vec![0.3_f32, 0.4]
    );
    assert!(page.points[1].payload.is_none());
    assert_eq!(page.next_offset, Some(PointId::Number(2)));

    let request = server.only();
    assert_eq!(request.path, "/collections/byrag_amf_memory/points/scroll");
    assert_eq!(
        request.body,
        json!({
            "limit": 2,
            "with_payload": true,
            "with_vector": true,
            "offset": 0,
            "filter": {"must": []},
        })
    );
}

#[tokio::test]
async fn scroll_without_offset_or_filter_ends_at_first_page() {
    let server = MockServer::json(
        200,
        json!({"result": {"points": [], "next_page_offset": null}}),
    )
    .await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let page = client
        .scroll("byrag_amf_memory", 10, None, None, false, false)
        .await
        .expect("scroll");

    assert!(page.points.is_empty());
    assert!(page.next_offset.is_none());
    let body = server.only().body;
    assert!(body.get("offset").is_none());
    assert!(body.get("filter").is_none());
}

#[tokio::test]
async fn collection_info_reads_metadata_and_missing_collections() {
    let server = MockServer::start(|_, index| {
        if index == 0 {
            json(
                200,
                json!({"result": {
                    "status": "green",
                    "points_count": 42,
                    "config": {"params": {"vectors": {"size": 1024, "distance": "Cosine"}}}
                }}),
            )
        } else {
            text(404, "Not found")
        }
    })
    .await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let info = client
        .collection_info("byrag_amf_memory")
        .await
        .expect("info");
    assert!(info.exists);
    assert_eq!(info.status.as_deref(), Some("green"));
    assert_eq!(info.points_count, Some(42));
    assert_eq!(info.vector_size, Some(1024));
    assert_eq!(info.distance.as_deref(), Some("Cosine"));

    let missing = client
        .collection_info("byrag_amf_memory")
        .await
        .expect("missing is not an error");
    assert!(!missing.exists);
    assert_eq!(server.requests()[0].method, "GET");
}

#[tokio::test]
async fn write_operations_report_server_errors() {
    let server = MockServer::start(|_, _| text(409, "conflict")).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    let err = client
        .upsert_points(
            "byrag_amf_memory",
            vec![QdrantPoint::new(1_u64, vec![0.1], json!({}))],
        )
        .await
        .expect_err("must fail");
    assert!(err.is_status(409));
    assert!(err.to_string().contains("conflict"));
}

#[tokio::test]
async fn delete_requires_an_object_filter() {
    let server = MockServer::json(200, empty_result()).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    assert!(client
        .delete_points("byrag_amf_memory", Value::Null)
        .await
        .is_err());
    assert_eq!(server.count(), 0);
}

#[tokio::test]
async fn empty_upsert_makes_no_request() {
    let server = MockServer::json(200, empty_result()).await;
    let client = QdrantClient::new(qdrant_config(server.base_url.clone())).expect("client");

    client
        .upsert_points("byrag_amf_memory", Vec::new())
        .await
        .expect("no-op");

    assert_eq!(server.count(), 0);
}
