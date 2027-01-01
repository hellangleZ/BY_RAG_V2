//! Upsert (embedding, ids, payload) and delete.

mod common;

use byrag_vector::{content_hash, point_id, MemoryPoint, VectorError, MAX_PAYLOAD_TEXT_CHARS};
use common::*;
use serde_json::json;

#[tokio::test]
async fn upsert_embeds_the_full_text_and_stores_a_clipped_payload() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let text = "记忆".repeat(1_500);
    let point = MemoryPoint::new("entry-1", TENANT, WORKSPACE, text.clone())
        .with_owner(OWNER)
        .with_tier("private", "user")
        .with_location("memory/notes.md", 42)
        .with_kind("note")
        .with_created_at("2026-01-01T00:00:00Z");

    assert_eq!(index.upsert(vec![point]).await.expect("upsert"), 1);

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(embed.len(), 1);
    assert_eq!(
        embed[0].inputs(),
        vec![text.clone()],
        "the full text is embedded"
    );
    assert_eq!(
        embed[0].body["model"],
        "jinaai/jina-embeddings-v5-omni-small"
    );

    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 1);
    assert_eq!(upserts[0].query, "wait=true");
    let stored = &upserts[0].body["points"][0];
    assert_eq!(stored["id"], "9f8854c7-ac6c-5089-863a-8abf4d2842a4");
    assert_eq!(f32_vector(&stored["vector"]), vector_for(&text, DIM));

    let payload = &stored["payload"];
    // Key order is not part of the contract: it depends on whether some crate in
    // the build graph enables serde_json's `preserve_order` feature.
    let mut keys: Vec<&str> = payload
        .as_object()
        .expect("payload object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "amf_tenant_id",
            "amf_workspace_id",
            "content_hash",
            "created_at",
            "entry_id",
            "line",
            "memory_kind",
            "owner_user_id",
            "path",
            "scope",
            "text",
            "tier",
        ]
    );
    assert_eq!(payload["entry_id"], "entry-1");
    assert_eq!(payload["amf_tenant_id"], TENANT);
    assert_eq!(payload["amf_workspace_id"], WORKSPACE);
    assert_eq!(payload["owner_user_id"], OWNER);
    assert_eq!(payload["tier"], "private");
    assert_eq!(payload["scope"], "user");
    assert_eq!(payload["path"], "memory/notes.md");
    assert_eq!(payload["line"], 42);
    assert_eq!(payload["memory_kind"], "note");
    assert_eq!(payload["created_at"], "2026-01-01T00:00:00Z");
    assert_eq!(payload["content_hash"], content_hash(&text));
    let stored_text = payload["text"].as_str().expect("text");
    assert_eq!(stored_text.chars().count(), MAX_PAYLOAD_TEXT_CHARS);
    assert!(text.starts_with(stored_text));
}

#[tokio::test]
async fn point_ids_are_deterministic_uuid5_of_the_entry_id() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index
        .upsert(vec![point("entry-1", "a"), point("entry-2", "b")])
        .await
        .expect("first upsert");
    index
        .upsert(vec![point("entry-1", "a updated")])
        .await
        .expect("second upsert");

    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 2);
    let first: Vec<&str> = upserts[0].body["points"]
        .as_array()
        .expect("points")
        .iter()
        .map(|point| point["id"].as_str().expect("id"))
        .collect();
    let second = upserts[1].body["points"][0]["id"].as_str().expect("id");
    assert_eq!(
        first,
        vec![
            "9f8854c7-ac6c-5089-863a-8abf4d2842a4",
            "862f5cc4-1eb9-580c-a7ee-5d0c610d76be"
        ]
    );
    assert_eq!(
        second, first[0],
        "the same entry must map to the same point"
    );
    assert_ne!(first[0], first[1]);
    assert_eq!(first[0], point_id("entry-1"));
}

#[tokio::test]
async fn upsert_batches_embedding_requests_and_keeps_order() {
    let server = MockServer::start().await;
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(DIM, true));
    let index = index(&server, &[("EMBEDDING_BATCH_SIZE", "2")]);
    let texts = ["一", "二", "三", "四", "五"];
    let points: Vec<MemoryPoint> = texts
        .iter()
        .enumerate()
        .map(|(i, text)| point(&format!("entry-{i}"), text))
        .collect();

    assert_eq!(index.upsert(points).await.expect("upsert"), 5);

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    let mut batches: Vec<Vec<String>> = embed.iter().map(RecordedRequest::inputs).collect();
    batches.sort();
    assert_eq!(
        batches,
        vec![vec!["一", "二"], vec!["三", "四"], vec!["五"]]
    );

    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 1);
    let stored = upserts[0].body["points"].as_array().expect("points");
    let stored_vectors_request = stored_vectors(&upserts[0]);
    assert_eq!(stored.len(), 5);
    for (i, text) in texts.iter().enumerate() {
        assert_eq!(stored[i]["id"], point_id(&format!("entry-{i}")));
        assert_eq!(stored[i]["payload"]["text"], *text);
        assert_eq!(
            stored_vectors_request[i],
            vector_for(text, DIM),
            "vector of `{text}` must stay at index {i}"
        );
    }
}

#[tokio::test]
async fn upsert_chunks_large_writes() {
    let server = MockServer::start().await;
    server.state.register_qdrant_routes(8);
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(8, false));
    let index = index(&server, &[("VECTOR_DIM", "8")]);
    let points: Vec<MemoryPoint> = (0..300)
        .map(|i| point(&format!("entry-{i}"), &format!("text {i}")))
        .collect();

    assert_eq!(index.upsert(points).await.expect("upsert"), 300);

    assert_eq!(server.state.requests_for("POST", EMBEDDINGS_PATH).len(), 5);
    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(upserts.len(), 2);
    assert_eq!(
        upserts[0].body["points"].as_array().expect("points").len(),
        256
    );
    assert_eq!(
        upserts[1].body["points"].as_array().expect("points").len(),
        44
    );
}

#[tokio::test]
async fn upsert_creates_the_collection_when_it_is_missing() {
    let server = MockServer::start().await;
    server
        .state
        .on("GET", &collection_path(""), |_| MockResponse::status(404));
    let index = index(&server, &[]);

    index
        .upsert(vec![point("entry-1", "a")])
        .await
        .expect("upsert");

    let requests = server.state.requests();
    let summary: Vec<(&str, &str)> = requests
        .iter()
        .map(|request| (request.method.as_str(), request.path.as_str()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("POST", EMBEDDINGS_PATH),
            ("GET", "/collections/byrag_amf_memory"),
            ("PUT", "/collections/byrag_amf_memory"),
            ("PUT", "/collections/byrag_amf_memory/points"),
        ]
    );
    assert_eq!(
        requests[2].body,
        json!({"vectors": {"size": 1024, "distance": "Cosine"}})
    );
}

#[tokio::test]
async fn upsert_authenticates_the_embedding_request() {
    let server = MockServer::start().await;
    let index = index(&server, &[("EMBEDDING_API_KEY", TEST_KEY)]);

    index
        .upsert(vec![point("entry-1", "a")])
        .await
        .expect("upsert");

    let embed = server.state.requests_for("POST", EMBEDDINGS_PATH);
    assert_eq!(
        embed[0].header("authorization"),
        Some("Bearer test-key-not-a-secret")
    );
}

#[tokio::test]
async fn upsert_reports_embedding_failures_without_writing() {
    let server = MockServer::start().await;
    server
        .state
        .on("POST", EMBEDDINGS_PATH, |_| MockResponse::status(503));
    let index = index(&server, &[]);

    let error = index
        .upsert(vec![point("entry-1", "a")])
        .await
        .expect_err("embedding failure");

    assert!(
        matches!(
            error,
            VectorError::Status {
                service: "embedding",
                status: 503,
                ..
            }
        ),
        "{error}"
    );
    assert!(server.state.requests_for("PUT", &points_path()).is_empty());
}

#[tokio::test]
async fn upsert_reports_an_embedding_dimension_mismatch_without_writing() {
    let server = MockServer::start().await;
    server
        .state
        .on_responder("POST", EMBEDDINGS_PATH, embeddings(4, false));
    let index = index(&server, &[]);

    let error = index
        .upsert(vec![point("entry-1", "a")])
        .await
        .expect_err("dimension mismatch");

    assert!(
        matches!(
            error,
            VectorError::Response {
                service: "embedding",
                ..
            }
        ),
        "{error}"
    );
    assert!(
        error.to_string().contains("expected dimension 1024, got 4"),
        "{error}"
    );
    assert!(server.state.requests_for("PUT", &points_path()).is_empty());
}

#[tokio::test]
async fn upsert_errors_never_echo_the_api_key() {
    let server = MockServer::start().await;
    server.state.on("PUT", &points_path(), |_| {
        MockResponse::raw(400, format!("rejected key {TEST_KEY}"))
    });
    let index = index(&server, &[("QDRANT_API_KEY", TEST_KEY)]);

    let error = index
        .upsert(vec![point("entry-1", "a")])
        .await
        .expect_err("qdrant failure");
    let rendered = error.to_string();

    assert!(
        matches!(
            error,
            VectorError::Status {
                service: "qdrant",
                status: 400,
                ..
            }
        ),
        "{error}"
    );
    assert!(rendered.contains("[redacted]"), "{rendered}");
    assert!(!rendered.contains(TEST_KEY), "{rendered}");
}

#[tokio::test]
async fn upsert_with_vectors_validates_its_arguments_before_any_request() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let valid = point("entry-1", "a");
    let vector = vec![0.0_f32; DIM];

    let cases = vec![
        ("count", vec![valid.clone()], vec![]),
        ("dimension", vec![valid.clone()], vec![vec![0.0; 3]]),
        (
            "entry_id",
            vec![MemoryPoint {
                entry_id: " ".into(),
                ..valid.clone()
            }],
            vec![vector.clone()],
        ),
        (
            "tenant",
            vec![MemoryPoint {
                amf_tenant_id: String::new(),
                ..valid.clone()
            }],
            vec![vector.clone()],
        ),
        (
            "workspace",
            vec![MemoryPoint {
                amf_workspace_id: String::new(),
                ..valid
            }],
            vec![vector],
        ),
    ];
    for (label, points, vectors) in cases {
        let error = index
            .upsert_with_vectors(points, vectors)
            .await
            .expect_err(label);
        assert!(
            matches!(error, VectorError::InvalidArgument(_)),
            "{label}: {error}"
        );
    }
    assert!(server.state.requests().is_empty());
    assert_eq!(
        index
            .upsert_with_vectors(Vec::new(), Vec::new())
            .await
            .expect("empty"),
        0
    );
    assert_eq!(index.upsert(Vec::new()).await.expect("empty"), 0);
}

#[tokio::test]
async fn upsert_with_vectors_stores_the_given_vectors() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);
    let vector = vector_for("precomputed", DIM);

    let written = index
        .upsert_with_vectors(vec![point("entry-1", "a")], vec![vector.clone()])
        .await
        .expect("upsert");

    assert_eq!(written, 1);
    assert!(server
        .state
        .requests_for("POST", EMBEDDINGS_PATH)
        .is_empty());
    let upserts = server.state.requests_for("PUT", &points_path());
    assert_eq!(stored_vectors(&upserts[0])[0], vector);
}

#[tokio::test]
async fn delete_filter_includes_tenant_workspace_and_entry_id() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index
        .delete(TENANT, WORKSPACE, Some("entry-1"), None)
        .await
        .expect("delete");

    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(deletes.len(), 1);
    assert_eq!(deletes[0].query, "wait=true");
    assert_eq!(
        deletes[0].body,
        json!({"filter": {"must": [
            {"key": "amf_tenant_id", "match": {"value": TENANT}},
            {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
            {"key": "entry_id", "match": {"value": "entry-1"}},
        ]}})
    );
}

#[tokio::test]
async fn delete_by_path_uses_the_path_selector() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index
        .delete(TENANT, WORKSPACE, None, Some("memory/notes.md"))
        .await
        .expect("delete");

    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(
        deletes[0].body["filter"]["must"][2],
        json!({"key": "path", "match": {"value": "memory/notes.md"}})
    );
}

#[tokio::test]
async fn delete_prefers_entry_id_over_path() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index
        .delete(TENANT, WORKSPACE, Some("entry-1"), Some("memory/notes.md"))
        .await
        .expect("delete");

    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(
        deletes[0].body["filter"]["must"][2],
        json!({"key": "entry_id", "match": {"value": "entry-1"}})
    );
}

#[tokio::test]
async fn delete_without_selector_or_ids_is_rejected_without_a_request() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    for (tenant, workspace, entry_id, path) in [
        (TENANT, WORKSPACE, None, None),
        (TENANT, WORKSPACE, Some(""), Some("")),
        ("", WORKSPACE, Some("entry-1"), None),
        (TENANT, "  ", Some("entry-1"), None),
    ] {
        let error = index
            .delete(tenant, workspace, entry_id, path)
            .await
            .expect_err("unsafe delete must be rejected");
        assert!(matches!(error, VectorError::InvalidArgument(_)), "{error}");
    }
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn delete_reports_upstream_errors() {
    let server = MockServer::start().await;
    server
        .state
        .on("POST", &delete_path(), |_| MockResponse::status(500));
    let index = index(&server, &[]);

    let error = index
        .delete(TENANT, WORKSPACE, Some("entry-1"), None)
        .await
        .expect_err("500 must fail");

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
}

#[tokio::test]
async fn delete_many_sends_one_scoped_request_for_all_ids() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    index
        .delete_many(
            TENANT,
            WORKSPACE,
            &["entry-1".into(), "entry-2".into(), "  ".into()],
        )
        .await
        .expect("delete_many");

    let deletes = server.state.requests_for("POST", &delete_path());
    assert_eq!(deletes.len(), 1, "one request for the whole batch");
    assert_eq!(deletes[0].query, "wait=true");
    assert_eq!(
        deletes[0].body,
        json!({"filter": {"must": [
            {"key": "amf_tenant_id", "match": {"value": TENANT}},
            {"key": "amf_workspace_id", "match": {"value": WORKSPACE}},
            {"key": "entry_id", "match": {"any": ["entry-1", "entry-2"]}},
        ]}})
    );
}

#[tokio::test]
async fn delete_many_without_usable_ids_is_rejected_without_a_request() {
    let server = MockServer::start().await;
    let index = index(&server, &[]);

    for (tenant, workspace, ids) in [
        (TENANT, WORKSPACE, Vec::new()),
        (TENANT, WORKSPACE, vec!["".to_string(), " ".to_string()]),
        ("", WORKSPACE, vec!["entry-1".to_string()]),
        (TENANT, "  ", vec!["entry-1".to_string()]),
    ] {
        let error = index
            .delete_many(tenant, workspace, &ids)
            .await
            .expect_err("unsafe delete must be rejected");
        assert!(matches!(error, VectorError::InvalidArgument(_)), "{error}");
    }
    assert!(server.state.requests().is_empty());
}

#[tokio::test]
async fn delete_many_reports_upstream_errors() {
    let server = MockServer::start().await;
    server
        .state
        .on("POST", &delete_path(), |_| MockResponse::status(500));
    let index = index(&server, &[]);

    let error = index
        .delete_many(TENANT, WORKSPACE, &["entry-1".into()])
        .await
        .expect_err("500 must fail");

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
}

#[tokio::test]
async fn delete_many_is_a_no_op_while_qdrant_is_not_configured() {
    let server = MockServer::start().await;
    let index = index(&server, &[("QDRANT_URL", "")]);

    index
        .delete_many(TENANT, WORKSPACE, &["entry-1".into()])
        .await
        .expect("disabled index ignores deletes");

    assert!(server.state.requests().is_empty());
    // An unsafe call is still rejected while disabled.
    assert!(index.delete_many(TENANT, WORKSPACE, &[]).await.is_err());
}
