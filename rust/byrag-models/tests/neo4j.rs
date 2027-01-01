//! Neo4j integration tests against a local mock server.

mod common;

use std::time::Duration;

use byrag_models::config::Secret;
use byrag_models::{CypherStatement, Neo4jClient, Neo4jConfig};
use common::{json, text, MockServer};
use serde_json::json;

fn neo4j_config(server: &MockServer) -> Neo4jConfig {
    Neo4jConfig {
        http_url: Some(format!("{}/neo4j/db/neo4j/tx/commit", server.base_url)),
        http_auth: Secret::new("Basic dGVzdDpzZWNyZXQ="),
        uri: None,
        timeout: Duration::from_secs(5),
    }
}
#[tokio::test]
async fn tx_commit_body_shape_and_auth_header() {
    let server = MockServer::json(
        200,
        json!({
            "results": [{"columns": ["n"], "data": [{"row": [1]}]}],
            "errors": [],
            "commit": "http://tx/2"
        }),
    )
    .await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    let result = client
        .tx_commit(vec![
            CypherStatement::new("MATCH (e:Entity) RETURN count(e) AS n", json!({})),
            CypherStatement::new(
                "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN e.name AS name",
                json!({"tenant_id": "t1"}),
            ),
        ])
        .await
        .expect("commit");
    assert!(result.is_ok());
    assert_eq!(result.first_row_count(), 1);
    assert_eq!(result.commit.as_deref(), Some("http://tx/2"));
    let request = server.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/neo4j/db/neo4j/tx/commit");
    assert_eq!(
        request.header("authorization"),
        Some("Basic dGVzdDpzZWNyZXQ=")
    );
    assert_eq!(
        request.body,
        json!({"statements": [
            {"statement": "MATCH (e:Entity) RETURN count(e) AS n", "parameters": {}},
            {
                "statement": "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN e.name AS name",
                "parameters": {"tenant_id": "t1"}
            }
        ]})
    );
}
#[tokio::test]
async fn tx_commit_surfaces_statement_errors_without_failing() {
    let server = MockServer::json(
        200,
        json!({
            "results": [{
                "columns": [],
                "data": [],
                "error": {"code": "Neo.ClientError.Statement.SyntaxError", "message": "Invalid input"}
            }],
            "errors": [{"code": "Neo.ClientError.Request.Invalid", "message": "bad tx"}]
        }),
    )
    .await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    let result = client
        .tx_commit(vec![CypherStatement::plain("MATCH (")])
        .await
        .expect("transport is fine");
    assert!(!result.is_ok());
    assert_eq!(result.errors.len(), 2);
    assert_eq!(result.errors[0].code, "Neo.ClientError.Request.Invalid");
    assert!(result.results[0]
        .error
        .as_deref()
        .is_some_and(|e| e.contains("Invalid input")));
}
#[tokio::test]
async fn tx_commit_http_error_and_empty_statements() {
    let server = MockServer::start(|_, _| text(401, "unauthorized")).await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    let err = client
        .tx_commit(vec![CypherStatement::plain("RETURN 1")])
        .await
        .expect_err("must fail");
    assert!(err.is_status(401));
    let empty = client.tx_commit(Vec::new()).await.expect("no-op");
    assert!(empty.is_ok());
    assert!(empty.results.is_empty());
    assert_eq!(server.count(), 1);
}
#[tokio::test]
async fn query_entities_parses_rows() {
    let server = MockServer::json(
        200,
        json!({"results": [{
            "columns": ["name", "type", "description", "aliases"],
            "data": [
                {"row": ["Alice", "Person", "an engineer", ["Ally"]]},
                {"row": ["Bob", null, "", []]}
            ]
        }], "errors": []}),
    )
    .await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    let entities = client
        .query_entities("t1", "ali", 500)
        .await
        .expect("entities");
    assert_eq!(entities.len(), 2);
    assert_eq!(entities[0].name, "Alice");
    assert_eq!(entities[0].entity_type, "Person");
    assert_eq!(entities[0].aliases, vec!["Ally".to_string()]);
    assert_eq!(entities[1].entity_type, "Concept", "null type falls back");
    let body = server.only().body;
    let statement = &body["statements"][0];
    assert!(statement["statement"]
        .as_str()
        .is_some_and(|s| s.contains("e.tenant_id = $tenant_id")));
    assert!(statement["statement"]
        .as_str()
        .is_some_and(|s| s.contains("toLower($keyword)")));
    assert_eq!(statement["parameters"]["tenant_id"], json!("t1"));
    assert_eq!(statement["parameters"]["keyword"], json!("ali"));
    assert_eq!(
        statement["parameters"]["limit"],
        json!(200),
        "limit is clamped"
    );
}
#[tokio::test]
async fn query_related_merges_outgoing_and_incoming() {
    let server = MockServer::json(
        200,
        json!({"results": [
            {
                "columns": ["source", "relation", "target", "rel_desc", "confidence"],
                "data": [{"row": ["Alice", "MANAGES", "Bob", "direct", 0.9]}]
            },
            {
                "columns": ["source", "relation", "target", "rel_desc", "confidence"],
                "data": [{"row": ["Carol", "REPORTS_TO", "Alice", "", 0.85]}]
            }
        ], "errors": []}),
    )
    .await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    let relations = client
        .query_related("t1", "Alice")
        .await
        .expect("relations");
    assert_eq!(relations.len(), 2);
    assert_eq!(relations[0].source, "Alice");
    assert_eq!(relations[0].relation, "MANAGES");
    assert_eq!(relations[0].target, "Bob");
    assert_eq!(relations[0].description, "direct");
    assert!((relations[0].confidence - 0.9).abs() < 1e-9);
    assert_eq!(relations[1].source, "Carol");
    assert_eq!(relations[1].target, "Alice");
    let request = server.only();
    let statements = request.body["statements"].as_array().expect("statements");
    assert_eq!(statements.len(), 2, "both directions in one transaction");
    assert!(statements[0]["statement"]
        .as_str()
        .is_some_and(|s| s.contains("-[r:RELATES]->(other:Entity)")));
    assert!(statements[1]["statement"]
        .as_str()
        .is_some_and(|s| s.contains("(other:Entity)-[r:RELATES]->(e:Entity")));
    for statement in statements {
        assert_eq!(statement["parameters"]["name"], json!("Alice"));
        assert_eq!(statement["parameters"]["tenant_id"], json!("t1"));
    }
}
#[tokio::test]
async fn list_sources_and_clear_tenant_graph() {
    let server = MockServer::start(|_, index| {
        if index == 0 {
            json(
                200,
                json!({"results": [{
                    "columns": ["source", "entity_count"],
                    "data": [{"row": ["doc.md", 3]}, {"row": ["", 1]}]
                }], "errors": []}),
            )
        } else {
            json(
                200,
                json!({"results": [
                    {"columns": [], "data": []},
                    {"columns": ["deleted"], "data": [{"row": [17]}]}
                ], "errors": []}),
            )
        }
    })
    .await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    let sources = client.list_sources("t1").await.expect("sources");
    assert_eq!(sources, vec!["doc.md".to_string()]);
    let deleted = client.clear_tenant_graph("t1").await.expect("clear");
    assert_eq!(deleted, 17);
    let statements = server.requests()[1].body["statements"]
        .as_array()
        .expect("statements")
        .clone();
    assert_eq!(statements.len(), 2);
    assert!(statements[0]["statement"]
        .as_str()
        .is_some_and(|s| s.contains("DELETE r")));
    assert!(statements[1]["statement"]
        .as_str()
        .is_some_and(|s| s.contains("DETACH DELETE e")));
}
#[tokio::test]
async fn reachable_falls_back_to_http_when_no_bolt_uri() {
    let server = MockServer::start(|_, _| text(405, "method not allowed")).await;
    let client = Neo4jClient::new(neo4j_config(&server)).expect("client");
    assert!(
        client.reachable().await,
        "any non-5xx answer means the endpoint is up"
    );
    assert_eq!(server.only().method, "GET");
}
#[tokio::test]
async fn neo4j_auth_is_omitted_when_unset() {
    let server = MockServer::json(200, json!({"results": [], "errors": []})).await;
    let client = Neo4jClient::new(Neo4jConfig {
        http_url: Some(server.base_url.clone()),
        http_auth: Secret::default(),
        uri: None,
        timeout: Duration::from_secs(1),
    })
    .expect("client");
    client
        .tx_commit(vec![CypherStatement::plain("RETURN 1")])
        .await
        .expect("commit");
    assert!(server.only().header("authorization").is_none());
}

#[tokio::test]
async fn reachable_probes_bolt_uri_over_tcp() {
    let server = MockServer::json(200, json!({"results": [], "errors": []})).await;
    let (host, port) = server.host_port();
    let mut cfg = neo4j_config(&server);
    cfg.uri = Some(format!("bolt://{host}:{port}"));
    let client = Neo4jClient::new(cfg).expect("client");
    assert!(client.reachable().await);

    let closed = common::closed_port_url().await;
    let (host, port) = closed
        .strip_prefix("http://")
        .and_then(|rest| rest.rsplit_once(':'))
        .expect("host:port");
    let client = Neo4jClient::new(Neo4jConfig {
        http_url: None,
        http_auth: Secret::default(),
        uri: Some(format!("bolt://{host}:{port}")),
        timeout: Duration::from_millis(500),
    })
    .expect("client");
    assert!(!client.reachable().await);
    assert!(
        !Neo4jClient::new(Neo4jConfig {
            http_url: None,
            http_auth: Secret::default(),
            uri: None,
            timeout: Duration::from_millis(500),
        })
        .expect("client")
        .reachable()
        .await
    );
}
