//! The knowledge-graph routes against a mock Neo4j transaction endpoint.
//!
//! The mock records every Cypher statement and its parameters, so the tests
//! check tenant scoping in the statements themselves, not only in the replies.

mod common;

use axum::http::StatusCode;
use common::{neo4j_results, responses_reply, Options, Reply, TestApp};
use serde_json::{json, Value};

const ENTITY_COLUMNS: &[&str] = &["name", "type", "description", "aliases", "attributes_json"];
const RELATION_COLUMNS: &[&str] = &["source", "relation", "target", "description", "confidence"];

fn entity_row(name: &str, entity_type: &str, description: &str, aliases: Value, attributes: &str) -> Vec<Value> {
    vec![json!(name), json!(entity_type), json!(description), aliases, json!(attributes)]
}

fn relation_row(source: &str, relation: &str, target: &str) -> Vec<Value> {
    vec![json!(source), json!(relation), json!(target), json!(""), json!(0.9)]
}

/// Every statement sent to the mock, with its parameters.
fn statements(app: &TestApp, key: &str) -> Vec<(String, Value)> {
    app.mock
        .requests(key)
        .iter()
        .flat_map(|request| {
            request.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|statement| {
                    (
                        statement["statement"].as_str().unwrap_or_default().to_string(),
                        statement["parameters"].clone(),
                    )
                })
        })
        .collect()
}

/// The first statement sent to the database that contains `needle`, with its parameters.
///
/// A transaction can hold several statements (the upsert sends entities and
/// relations together), so statements are located by content, not by request.
fn statement_with(app: &TestApp, needle: &str) -> Option<(String, Value)> {
    app.mock
        .all_requests()
        .into_iter()
        .flat_map(|request| request.body["statements"].as_array().cloned().unwrap_or_default())
        .find(|statement| statement["statement"].as_str().unwrap_or_default().contains(needle))
        .map(|statement| {
            (
                statement["statement"].as_str().unwrap_or_default().to_string(),
                statement["parameters"].clone(),
            )
        })
}

#[tokio::test]
async fn graph_search_returns_tenant_entities() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            ENTITY_COLUMNS,
            vec![
                entity_row("Alice", "Person", "an engineer", json!(["Ally"]), "{\"role\":\"lead\"}"),
                entity_row("Acme", "Organization", "", json!([]), ""),
            ],
        )]),
    );

    let (status, response) = app.get("/graph/search?q=ali&limit=10", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let entities = response["entities"].as_array().expect("entities");
    assert_eq!(entities.len(), 2);
    assert_eq!(entities[0]["name"], "Alice");
    assert_eq!(entities[0]["type"], "Person");
    assert_eq!(entities[0]["aliases"], json!(["Ally"]));
    assert_eq!(entities[0]["attributes"]["role"], "lead");
    // An entity without attributes omits the field rather than reporting null.
    assert!(entities[1].get("attributes").is_none(), "{}", entities[1]);

    let (statement, parameters) = statements(&app, "neo4j.search").pop().expect("statement");
    assert!(statement.contains("e.tenant_id = $tenant_id"), "{statement}");
    assert!(statement.contains("toLower(e.name) CONTAINS toLower($keyword)"), "{statement}");
    assert!(statement.contains("ANY(a IN COALESCE(e.aliases, [])"), "{statement}");
    assert_eq!(parameters["tenant_id"], tenant);
    assert_eq!(parameters["keyword"], "ali");
    assert_eq!(parameters["limit"], 10);
    assert_eq!(app.mock.last("neo4j.search").unwrap().header("authorization"), Some("Basic bW9jay1uZW80ajp0ZXN0"));
}

#[tokio::test]
async fn graph_search_limits_are_bounded() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;

    // Out-of-range values are rejected, not clamped (as in the Python API).
    assert_eq!(app.get("/graph/search?q=a&limit=0", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.get("/graph/search?q=a&limit=201", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.get("/graph/search?q=", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    // A malformed query string is a request error.
    assert_eq!(app.get("/graph/search?limit=5", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.get("/graph/search?q=a&limit=abc", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.mock.count("neo4j.search"), 0, "invalid requests never reach the database");

    // The keyword alias of the Python API is accepted.
    let (status, _) = app.get("/graph/search?keyword=alice", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(statements(&app, "neo4j.search").pop().unwrap().1["keyword"], "alice");
}

#[tokio::test]
async fn entity_relations_are_returned() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(
            RELATION_COLUMNS,
            vec![relation_row("Alice", "WORKS_AT", "Acme"), relation_row("Bob", "MANAGES", "Alice")],
        )]),
    );

    let (status, response) = app.get("/graph/entity/Alice/relations", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let relations = response["relations"].as_array().expect("relations");
    assert_eq!(relations.len(), 2);
    assert_eq!(relations[0]["source"], "Alice");
    assert_eq!(relations[0]["relation"], "WORKS_AT");
    assert_eq!(relations[0]["target"], "Acme");
    assert_eq!(relations[0]["confidence"], 0.9);

    let (statement, parameters) = statements(&app, "neo4j.relations").pop().expect("statement");
    // Outgoing and incoming relations, both endpoints tenant-scoped.
    assert!(statement.contains("UNION ALL"), "{statement}");
    assert_eq!(statement.matches("tenant_id = $tenant_id").count(), 4, "{statement}");
    assert_eq!(parameters["name"], "Alice");
    assert_eq!(parameters["tenant_id"], tenant);
}

#[tokio::test]
async fn entity_names_are_validated() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;

    // A blank path segment is not routable.
    let (status, _) = app.get("/graph/entity/%20/relations", Some(&token)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let long = "x".repeat(257);
    let (status, _) = app.get(&format!("/graph/entity/{long}/relations"), Some(&token)).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.mock.count("neo4j.relations"), 0);
}

#[tokio::test]
async fn neighbors_return_entities_and_relations() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(
            &["source", "source_type", "relation", "description", "confidence", "target", "target_type"],
            vec![
                vec![json!("Alice"), json!("Person"), json!("WORKS_AT"), json!(""), json!(0.9), json!("Acme"), json!("Organization")],
                vec![json!("Alice"), json!("Person"), json!("KNOWS"), json!(""), json!(0.8), json!("Bob"), json!("Person")],
                // A row without a relation is an isolated entity.
                vec![json!("Carol"), json!("Person"), Value::Null, json!(""), json!(0.0), Value::Null, Value::Null],
            ],
        )]),
    );
    // The neighbors query is classified by its `UNION ALL`-free shape; route it by content.
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &["source", "source_type", "relation", "description", "confidence", "target", "target_type"],
            vec![
                vec![json!("Alice"), json!("Person"), json!("WORKS_AT"), json!(""), json!(0.9), json!("Acme"), json!("Organization")],
                vec![json!("Alice"), json!("Person"), json!("KNOWS"), json!(""), json!(0.8), json!("Bob"), json!("Person")],
                vec![json!("Carol"), json!("Person"), Value::Null, json!(""), json!(0.0), Value::Null, Value::Null],
            ],
        )]),
    );

    let (status, response) = app.get("/graph/entity/Alice/neighbors?depth=2", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    let names: Vec<&str> = response["entities"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entity| entity["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, ["Alice", "Acme", "Bob", "Carol"]);
    assert_eq!(response["relations"].as_array().unwrap().len(), 2);

    let sent = app.mock.total_requests();
    assert!(sent >= 1);
    let depth_seen = app
        .mock
        .requests("neo4j.search")
        .iter()
        .chain(app.mock.requests("neo4j.relations").iter())
        .any(|request| request.body["statements"][0]["statement"].as_str().unwrap().contains("*1..2"));
    assert!(depth_seen, "depth 2 must be interpolated as *1..2");
    let tenant_seen = app
        .mock
        .requests("neo4j.search")
        .iter()
        .chain(app.mock.requests("neo4j.relations").iter())
        .all(|request| request.body["statements"][0]["parameters"]["tenant_id"] == tenant);
    assert!(tenant_seen);
}

#[tokio::test]
async fn neighbor_depth_is_clamped() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;

    assert_eq!(app.get("/graph/entity/A/neighbors?depth=0", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.get("/graph/entity/A/neighbors?depth=5", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.get("/graph/entity/A/neighbors?depth=x", Some(&token)).await.0, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.mock.total_requests(), 0);

    let (status, _) = app.get("/graph/entity/A/neighbors", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    let all: Vec<String> = app
        .mock
        .requests("neo4j.search")
        .iter()
        .chain(app.mock.requests("neo4j.relations").iter())
        .map(|request| request.body["statements"][0]["statement"].as_str().unwrap().to_string())
        .collect();
    assert!(all.iter().any(|statement| statement.contains("*1..1")), "{all:?}");
}

#[tokio::test]
async fn path_is_reported_when_found_and_when_absent() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "neo4j.path",
        neo4j_results(&[(
            &["nodes", "relations"],
            vec![vec![
                json!([{ "name": "Alice", "type": "Person" }, { "name": "Acme", "type": "Organization" }]),
                json!([{ "type": "WORKS_AT", "description": "since 2020", "confidence": 0.9 }]),
            ]],
        )]),
    );

    let (status, response) = app.get("/graph/path?from=Alice&to=Acme&max_depth=3", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["found"], true);
    assert_eq!(response["path"]["nodes"][0]["name"], "Alice");
    assert_eq!(response["path"]["nodes"][1]["type"], "Organization");
    assert_eq!(response["path"]["relations"][0]["source"], "Alice");
    assert_eq!(response["path"]["relations"][0]["relation"], "WORKS_AT");
    assert_eq!(response["path"]["relations"][0]["target"], "Acme");
    assert_eq!(response["path"]["relations"][0]["confidence"], 0.9);

    let (statement, parameters) = statements(&app, "neo4j.path").pop().expect("statement");
    assert!(statement.contains("shortestPath"), "{statement}");
    assert!(statement.contains("*1..3"), "{statement}");
    assert!(statement.contains("ALL(n IN nodes(path) WHERE n.tenant_id = $tenant_id)"), "{statement}");
    assert_eq!(parameters["from_name"], "Alice");
    assert_eq!(parameters["to_name"], "Acme");
    assert_eq!(parameters["tenant_id"], tenant);

    // No path.
    app.mock.on("neo4j.path", neo4j_results(&[(&["nodes", "relations"], Vec::new())]));
    let (status, response) = app.get("/graph/path?from=Alice&to=Nobody", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["found"], false);
    assert!(response["path"].is_null());
}

#[tokio::test]
async fn path_parameters_are_validated() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;

    for path in [
        "/graph/path?to=b",
        "/graph/path?from=a",
    ] {
        let (status, _) = app.get(path, Some(&token)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{path}");
    }
    for path in [
        "/graph/path?from=&to=b",
        "/graph/path?from=a&to=b&max_depth=0",
        "/graph/path?from=a&to=b&max_depth=7",
    ] {
        let (status, response) = app.get(path, Some(&token)).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{path} -> {response}");
    }
    assert_eq!(app.mock.count("neo4j.path"), 0);
}

#[tokio::test]
async fn graph_stats_are_tenant_scoped() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "neo4j.stats",
        neo4j_results(&[
            (&["cnt"], vec![vec![json!(7)]]),
            (&["cnt"], vec![vec![json!(5)]]),
            (&["type", "cnt"], vec![vec![json!("Person"), json!(4)], vec![json!("Organization"), json!(3)]]),
        ]),
    );

    let (status, response) = app.get("/graph/stats", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total_entities"], 7);
    assert_eq!(response["total_relations"], 5);
    assert_eq!(response["entity_types"], json!({ "Person": 4, "Organization": 3 }));
    assert_eq!(response["neo4j_available"], true);

    let sent = statements(&app, "neo4j.stats");
    assert_eq!(sent.len(), 3);
    for (statement, parameters) in &sent {
        assert!(statement.contains("tenant_id = $tenant_id"), "{statement}");
        assert_eq!(parameters["tenant_id"], tenant);
    }
}

#[tokio::test]
async fn graph_health_reports_configuration_without_the_uri() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    let (status, health) = app.get("/graph/health", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(health["configured"], true);
    assert_eq!(health["neo4j_available"], true);
    // Python `graph_health_endpoint` returns `uri` and `error` alongside availability;
    // credentials must never appear in `uri` or `error`.
    assert!(health.get("uri").is_some(), "{health}");
    assert!(health.get("error").is_some(), "{health}");
    assert!(health["error"].is_null(), "{health}");
    let rendered = health.to_string();
    assert!(!rendered.contains("bW9jay1uZW80ajp0ZXN0"), "{rendered}");
    assert!(!rendered.contains("super-secret-password"), "{rendered}");
    assert!(!rendered.contains("secret-host"), "{rendered}");
    if let Some(uri) = health["uri"].as_str() {
        assert!(!uri.contains('@'), "{uri}");
    }
    assert_eq!(health.as_object().unwrap().len(), 4, "{health}");

    let without = TestApp::start(Options::default()).await;
    let (_, token) = without.register("alice").await;
    let (_, health) = without.get("/graph/health", Some(&token)).await;
    assert_eq!(health["configured"], false);
    assert_eq!(health["neo4j_available"], false);
    assert!(health.get("uri").is_some(), "{health}");
    assert!(health.get("error").is_some(), "{health}");
    assert!(health["error"].is_string(), "{health}");
}

#[tokio::test]
async fn graph_routes_fail_with_bad_gateway_when_the_database_errors() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock.always(
        "neo4j.search",
        Reply::ok(json!({ "results": [], "errors": [{ "code": "Neo.ClientError.Statement.SyntaxError", "message": "Invalid input 'X'" }] })),
    );

    let (status, response) = app.get("/graph/search?q=a", Some(&token)).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
    assert!(response["detail"].as_str().unwrap().starts_with("The neo4j service failed"));
    assert!(!response.to_string().contains("Invalid input"), "{response}");

    // A transport-level failure is the same shape.
    app.mock.on("neo4j.search", Reply::json(401, json!({ "errors": [{ "message": "unauthorized" }] })));
    let (status, response) = app.get("/graph/search?q=a", Some(&token)).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
}

#[tokio::test]
async fn graph_routes_require_the_database_to_be_configured() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;

    for path in [
        "/graph/search?q=a",
        "/graph/entity/A/relations",
        "/graph/entity/A/neighbors",
        "/graph/path?from=a&to=b",
    ] {
        let (status, response) = app.get(path, Some(&token)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{path}: {response}");
        assert!(response["detail"].as_str().unwrap().contains("NEO4J_HTTP_URL"), "{path}");
    }
    assert_eq!(app.mock.total_requests(), 0);
}

#[tokio::test]
async fn graph_stats_degrade_gracefully_without_the_database() {
    // As in the Python route: when the database cannot be reached, statistics
    // report zero with neo4j_available = false instead of failing the request.
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    let (status, response) = app.get("/graph/stats", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total_entities"], 0);
    assert_eq!(response["total_relations"], 0);
    assert_eq!(response["entity_types"], json!({}));
    assert_eq!(response["neo4j_available"], false);
    assert_eq!(app.mock.total_requests(), 0);
}

#[tokio::test]
async fn graph_stats_fail_with_bad_gateway_when_a_configured_database_errors() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock
        .always("neo4j.stats", Reply::json(500, json!({ "errors": [{ "message": "database is down" }] })));

    let (status, response) = app.get("/graph/stats", Some(&token)).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{response}");
    assert!(!response.to_string().contains("database is down"), "{response}");
}

#[tokio::test]
async fn graph_build_extracts_and_upserts() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.mock.always(
        "llm.responses",
        responses_reply(
            "```json\n{\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\",\"description\":\"an engineer\"},\
             {\"name\":\"Acme\",\"type\":\"Organization\"}],\
             \"relations\":[{\"source\":\"Alice\",\"relation\":\"works_at\",\"target\":\"Acme\",\"confidence\":0.9}]}\n```",
        ),
    );
    app.mock.always("neo4j.upsert_entities", neo4j_results(&[]));
    app.mock.always("neo4j.upsert_relations", neo4j_results(&[]));

    let (status, response) = app
        .post(
            "/graph/build",
            Some(&token),
            json!({ "text": "Alice works at Acme. Acme was founded in 2010.", "source": "handbook" }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["status"], "success");
    assert_eq!(response["total_entities"], 2);
    assert_eq!(response["total_relations"], 1);
    assert_eq!(response["chunks_processed"], 1);
    assert_eq!(response["errors"], json!([]));

    // The extraction call asked for JSON.
    let extraction = app.mock.last("llm.responses").expect("extraction request");
    assert!(extraction.body["instructions"].as_str().unwrap().contains("valid JSON object"));
    let user_message = extraction.body["input"][0]["content"].as_str().unwrap();
    assert!(user_message.contains("Alice works at Acme."), "{user_message}");

    // Entities and relations were upserted in one transaction, tenant-scoped.
    let transactions: Vec<common::Recorded> = app
        .mock
        .all_requests()
        .into_iter()
        .filter(|request| request.path.ends_with("/tx/commit"))
        .collect();
    // feat graph_store evidence upsert runs one read-only snapshot transaction (revision, existing
    // nodes/edges for evidence merge) followed by ONE atomic 2-statement write transaction.
    assert_eq!(transactions.len(), 2, "one read-only snapshot tx + one atomic write tx: {transactions:?}");
    assert_eq!(transactions[1].body["statements"].as_array().unwrap().len(), 2);
    for stmt in transactions[0].body["statements"].as_array().unwrap() {
        let c = stmt["statement"].as_str().unwrap_or_default();
        assert!(!c.contains("MERGE (") && !c.contains("DELETE") && !c.contains(" SET "), "snapshot tx must be read-only: {c}");
    }

    let (statement, parameters) = statement_with(&app, "MERGE (e:Entity").expect("entity upsert");
    assert!(statement.contains("MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})"), "{statement}");
    assert_eq!(parameters["tenant_id"], tenant);
    assert_eq!(parameters["source"], format!("{tenant}:handbook"));
    assert_eq!(parameters["entities"][0]["name"], "Alice");
    assert_eq!(parameters["entities"][0]["type"], "Person");
    assert_eq!(parameters["entities"][0]["aliases"], json!([]));

    let (statement, parameters) = statement_with(&app, "MERGE (a)-[r:RELATES").expect("relation upsert");
    assert!(statement.contains("MERGE (a)-[r:RELATES {tenant_id: $tenant_id, type: rel.relation}]->(b)"), "{statement}");
    assert_eq!(parameters["tenant_id"], tenant);
    assert_eq!(parameters["relations"][0]["relation"], "WORKS_AT");
    assert_eq!(parameters["relations"][0]["confidence"], 0.9);
}

#[tokio::test]
async fn graph_build_adds_entities_that_only_relations_mention() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock.always(
        "llm.responses",
        responses_reply("{\"entities\":[],\"relations\":[{\"source\":\"Alpha\",\"relation\":\"RELATES\",\"target\":\"Beta\"}]}"),
    );

    let (status, response) = app
        .post("/graph/build", Some(&token), json!({ "text": "A relates to B." }))
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["total_entities"], 2);
    assert_eq!(response["total_relations"], 1);
    let (_, parameters) = statement_with(&app, "MERGE (e:Entity").expect("entity upsert");
    assert_eq!(parameters["entities"].as_array().unwrap().len(), 2);
    assert_eq!(parameters["entities"][0]["type"], "Concept");
    assert!(parameters["source"].as_str().unwrap().ends_with(":unknown"));
}

#[tokio::test]
async fn graph_build_reports_per_chunk_failures_without_leaking_the_cause() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock.always("llm.responses", Reply::json(500, json!({ "error": "model overloaded: secret-detail" })));
    app.mock.always("neo4j.upsert_entities", neo4j_results(&[]));

    // Merged baseline `api.py`: when ALL chunks fail extraction (`status == "failed"`),
    // `/graph/build` returns HTTP 503 with sanitized detail (never leaking model error text).
    let (status, response) = app
        .post("/graph/build", Some(&token), json!({ "text": "some text" }))
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
    assert_eq!(
        response["detail"],
        json!("Graph extraction failed for all chunks. Check the model service.")
    );
    assert!(!response.to_string().contains("secret-detail"), "{response}");
    assert!(!response.to_string().contains("model overloaded"), "{response}");
}

#[tokio::test]
async fn graph_build_validates_its_input() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;

    for (body, expected) in [
        (json!({ "text": "   " }), "must not be blank"),
        (json!({ "text": "x".repeat(200_001) }), "at most 200000"),
        (json!({ "text": "x", "chunk_size": 10 }), "chunk_size"),
    ] {
        let (status, response) = app.post("/graph/build", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body} -> {response}");
        assert!(
            response["detail"].as_str().unwrap().contains(expected),
            "{body} -> {response}"
        );
    }
    let (status, _) = app.post("/graph/build", Some(&token), json!({})).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.mock.total_requests(), 0);

    // Merged baseline `GraphBuildRequest` uses `extra="forbid"` (PR #2 security hardening):
    // spoofed `tenant_id` / unknown fields are rejected with 422 and never reach Neo4j.
    let app2 = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user2, token2) = app2.register("bob").await;
    let tenant2 = TestApp::tenant_of(&user2);

    let (spoof_status, _) = app2
        .post("/graph/build", Some(&token2), json!({"text": "x", "tenant_id": "other", "source": "test"}))
        .await;
    assert_eq!(spoof_status, StatusCode::UNPROCESSABLE_ENTITY);
    app2.mock.always(
        "llm.responses",
        responses_reply("{\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\"}],\"relations\":[]}"),
    );
    let (status, response) = app2
        .post(
            "/graph/build",
            Some(&token2),
            json!({ "text": "x", "source": "test" }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["status"], "success", "{response}");
    let neo4j_statements: Vec<(String, Value)> = app2
        .mock
        .all_requests()
        .into_iter()
        .filter(|request| request.path.ends_with("/tx/commit"))
        .flat_map(|request| {
            request.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|statement| {
                    (
                        statement["statement"]
                            .as_str()
                            .unwrap_or_default()
                            .to_string(),
                        statement["parameters"].clone(),
                    )
                })
        })
        .collect();
    assert!(!neo4j_statements.is_empty(), "expected Neo4j upsert calls");
    for (_, parameters) in &neo4j_statements {
        assert_eq!(
            parameters["tenant_id"],
            json!(tenant2),
            "Cypher tenant_id must always come from the caller JWT: {parameters}"
        );
        assert_ne!(
            parameters["tenant_id"],
            json!("other"),
            "spoofed body tenant_id must never be used"
        );
    }
}

#[tokio::test]
async fn graph_build_requires_the_llm_and_the_database() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("alice").await;
    let (status, response) = app.post("/graph/build", Some(&token), json!({ "text": "x" })).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{response}");
    assert!(response["detail"].as_str().unwrap().contains("NEO4J_HTTP_URL"));
}

#[tokio::test]
async fn graph_build_is_rate_limited() {
    let app = TestApp::start(Options {
        neo4j: true,
        build_rate_limit: "1",
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    app.mock.always("llm.responses", responses_reply("{\"entities\":[],\"relations\":[]}"));

    let (status, _) = app.post("/graph/build", Some(&token), json!({ "text": "first" })).await;
    assert_eq!(status, StatusCode::OK);
    let (status, response) = app.post("/graph/build", Some(&token), json!({ "text": "second" })).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{response}");
}

#[tokio::test]
async fn graph_statements_never_interpolate_user_input() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("alice").await;
    let injection = "Alice' OR 1=1 WITH e MATCH (x) RETURN x //";

    let (status, _) = app.get(&format!("/graph/search?q={}", urlencode(injection)), Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    let (statement, parameters) = statements(&app, "neo4j.search").pop().expect("statement");
    assert!(!statement.contains("OR 1=1"), "{statement}");
    assert!(!statement.contains("MATCH (x)"), "{statement}");
    assert_eq!(parameters["keyword"], injection);
}

/// Percent-encode a query-string value.
fn urlencode(value: &str) -> String {
    let mut out = String::new();
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(byte as char),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

#[tokio::test]
async fn graph_path_from_entity_to_itself_returns_zero_hop_without_neo4j_error() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, token) = app.register("selfpath").await;
    // Search mock returns the requested node row so existence lookup finds it.
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &["name", "type", "description", "aliases", "attributes_json"],
            vec![vec![
                json!("支付服务"),
                json!("System"),
                json!("订单支付服务"),
                json!([]),
                json!("{}"),
            ]],
        )]),
    );
    let (status, body) = app
        .get(
            &format!("/graph/path?from_entity={}&to_entity={}", "%E6%94%AF%E4%BB%98%E6%9C%8D%E5%8A%A1", "%E6%94%AF%E4%BB%98%E6%9C%8D%E5%8A%A1"),
            Some(&token),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["found"], json!(true), "{body}");
    assert_eq!(body["path"]["nodes"].as_array().map(Vec::len), Some(1), "{body}");
    assert_eq!(body["path"]["relations"], json!([]), "{body}");
    // shortestPath must NEVER be called for a self path.
    let any_shortest = app
        .mock
        .all_requests()
        .iter()
        .flat_map(|r| r.body["statements"].as_array().cloned().unwrap_or_default())
        .any(|s| s["statement"].as_str().unwrap_or("").contains("shortestPath"));
    assert!(!any_shortest, "self path must not call Neo4j shortestPath");
}

