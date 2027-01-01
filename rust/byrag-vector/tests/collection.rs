//! Collection guard, `ensure_collection` and Qdrant authentication.

mod common;

use byrag_vector::{MemoryVectorIndex, VectorError, RESERVED_COLLECTIONS};
use common::*;
use serde_json::json;

fn config_for(server: &MockServer, collection: &str) -> byrag_vector::VectorConfig {
    config(server, &[("QDRANT_COLLECTION", collection)])
}

#[tokio::test]
async fn constructor_rejects_reserved_collections() {
    let server = MockServer::start().await;
    for reserved in RESERVED_COLLECTIONS {
        let error = MemoryVectorIndex::new(config_for(&server, reserved))
            .err()
            .unwrap_or_else(|| panic!("`{reserved}` must be rejected"));
        assert!(
            matches!(error, VectorError::InvalidCollection { .. }),
            "`{reserved}`: {error}"
        );
    }
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn constructor_rejects_names_outside_the_byrag_namespace() {
    let server = MockServer::start().await;
    let names = [
        "documents",
        "byrag",
        "amf_memory",
        "BYRAG_amf_memory",
        "byrag_amf memory",
        "byrag_amf/../byrag_documents",
        "byrag_amf%2F",
        "byrag_文档",
        "",
    ];
    for name in names {
        let error = MemoryVectorIndex::new(config_for(&server, name))
            .err()
            .unwrap_or_else(|| panic!("`{name}` must be rejected"));
        assert!(
            matches!(error, VectorError::InvalidCollection { .. }),
            "`{name}`: {error}"
        );
    }
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn constructor_accepts_memory_collections() {
    let server = MockServer::start().await;
    for name in [
        "byrag_amf_memory",
        "byrag_amf_memory_test",
        "byrag_memory-v2",
    ] {
        let index = MemoryVectorIndex::new(config_for(&server, name)).expect("accepted");
        assert_eq!(index.collection(), name);
    }
    let default = MemoryVectorIndex::new(config(&server, &[])).expect("default collection");
    assert_eq!(default.collection(), COLLECTION);
}

#[tokio::test]
async fn ensure_collection_creates_only_after_404() {
    let server = MockServer::start().await;
    server
        .state
        .on("GET", &collection_path(""), |_| MockResponse::status(404));
    let index = index(&server, &[]);

    index.ensure_collection().await.expect("collection created");

    let requests = server.state.requests();
    assert_eq!(requests.len(), 2, "{requests:?}");
    assert_eq!(
        (requests[0].method.as_str(), requests[0].path.as_str()),
        ("GET", "/collections/byrag_amf_memory")
    );
    assert_eq!(
        (requests[1].method.as_str(), requests[1].path.as_str()),
        ("PUT", "/collections/byrag_amf_memory")
    );
    assert_eq!(
        requests[1].body,
        json!({"vectors": {"size": 1024, "distance": "Cosine"}})
    );
}

#[tokio::test]
async fn ensure_collection_never_writes_to_an_existing_collection() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index.ensure_collection().await.expect("collection exists");

    let requests = server.state.requests();
    assert_eq!(requests.len(), 1, "{requests:?}");
    assert_eq!(requests[0].method, "GET");
}

#[tokio::test]
async fn ensure_collection_uses_the_configured_dimension() {
    let server = MockServer::start().await;
    server
        .state
        .on("GET", &collection_path(""), |_| MockResponse::status(404));
    let index = index(&server, &[("VECTOR_DIM", "768")]);

    index.ensure_collection().await.expect("collection created");

    let requests = server.state.requests();
    assert_eq!(
        requests[1].body,
        json!({"vectors": {"size": 768, "distance": "Cosine"}})
    );
    assert_eq!(index.vector_dim(), 768);
}

#[tokio::test]
async fn ensure_collection_rejects_an_existing_collection_of_another_size() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(768);
    let index = index(&server, &[]);

    let error = index
        .ensure_collection()
        .await
        .expect_err("dimension mismatch must be reported");

    assert!(
        matches!(
            error,
            VectorError::Response {
                service: "qdrant",
                ..
            }
        ),
        "{error}"
    );
    assert!(error.to_string().contains("768"), "{error}");
    let requests = server.state.requests();
    assert_eq!(requests.len(), 1, "must not write: {requests:?}");
    assert_eq!(requests[0].method, "GET");
}

#[tokio::test]
async fn ensure_collection_reports_upstream_errors() {
    let server = MockServer::start().await;
    server
        .state
        .on("GET", &collection_path(""), |_| MockResponse::status(500));
    let index = index(&server, &[]);

    let error = index.ensure_collection().await.expect_err("500 must fail");

    assert!(
        matches!(
            error,
            VectorError::Status {
                service: "qdrant",
                status: 500,
                ..
            }
        ),
        "{error}"
    );
    assert_eq!(server.state.requests().len(), 1, "must not create on a 500");
}

#[tokio::test]
async fn direct_qdrant_uses_the_api_key_header() {
    let server = MockServer::start().await;
    let index = index(&server, &[("QDRANT_API_KEY", TEST_KEY)]);

    index.ensure_collection().await.expect("collection exists");

    let requests = server.state.requests();
    assert_eq!(requests[0].header("api-key"), Some(TEST_KEY));
    assert_eq!(requests[0].header("authorization"), None);
    assert_eq!(requests[0].path, "/collections/byrag_amf_memory");
}

#[tokio::test]
async fn proxy_path_uses_bearer_authorization() {
    let server = MockServer::start().await;
    let index = index(
        &server,
        &[
            ("QDRANT_URL", &server.qdrant_proxy_url()),
            ("QDRANT_API_KEY", TEST_KEY),
        ],
    );

    index.ensure_collection().await.expect("collection exists");

    let requests = server.state.requests();
    assert_eq!(requests[0].path, "/qdrant/collections/byrag_amf_memory");
    assert_eq!(
        requests[0].header("authorization"),
        Some("Bearer test-key-not-a-secret")
    );
    assert_eq!(requests[0].header("api-key"), None);
}

#[tokio::test]
async fn no_key_means_no_auth_header() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index.ensure_collection().await.expect("collection exists");

    let requests = server.state.requests();
    assert_eq!(requests[0].header("api-key"), None);
    assert_eq!(requests[0].header("authorization"), None);
}

#[tokio::test]
async fn every_qdrant_request_stays_inside_the_memory_collection() {
    let server = MockServer::start().await;
    server
        .state
        .on("GET", &collection_path(""), |_| MockResponse::status(404));
    let index = index(&server, &[("QDRANT_API_KEY", TEST_KEY)]);

    index.ensure_collection().await.expect("collection created");
    index
        .delete(TENANT, WORKSPACE, Some("entry-1"), None)
        .await
        .expect("delete");

    let requests = server.state.requests();
    assert_eq!(requests.len(), 3, "{requests:?}");
    for request in &requests {
        assert!(
            request.path.starts_with("/collections/byrag_amf_memory"),
            "unexpected path {}",
            request.path
        );
        assert!(!request.path.contains("byrag_documents"));
    }
}
