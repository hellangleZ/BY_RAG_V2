//! Decision router integration tests against a local mock server.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use byrag_models::{DecisionClient, DecisionConfig};
use common::{json, json_delayed, MockServer};
use serde_json::{json, Value};

fn config(server: &MockServer, budget_secs: f64, max_retries: u32) -> DecisionConfig {
    DecisionConfig {
        url: Some(format!("{}/decide", server.base_url)),
        api_key: byrag_models::config::Secret::new("test-decision-key"),
        timeout: Duration::from_secs_f64(budget_secs),
        max_retries,
    }
}

fn answers(choice: &str) -> Value {
    json!({
        "answers": {
            "need_graph": {"choice": choice, "confidence": 0.91, "probabilities": {"yes": 0.91, "no": 0.09}},
            "need_bm25": {"choice": choice, "confidence": 0.8},
            "need_rerank": {"choice": choice, "confidence": 0.7}
        },
        "ms": 75,
        "usage": {"prompt_tokens": 120}
    })
}

#[tokio::test]
async fn retries_429_then_succeeds() {
    let server = MockServer::start(|_, index| {
        if index == 0 {
            json(429, json!({"detail": "rate limited"}))
        } else {
            json(200, answers("yes"))
        }
    })
    .await;

    let client = DecisionClient::new(config(&server, 4.5, 2)).expect("client");
    let result = client
        .decide(
            "User query: who reports to Alice?",
            byrag_models::decision::routing_questions(),
        )
        .await
        .expect("decision result");

    assert_eq!(result.attempts, 2, "one retry after the first 429");
    assert_eq!(server.count(), 2);
    assert!(result.chose("need_graph", "yes"));
    assert_eq!(result.ms, Some(75.0));
    assert_eq!(result.usage, Some(json!({"prompt_tokens": 120})));
    let probabilities = result
        .answer("need_graph")
        .and_then(|a| a.probabilities.as_ref())
        .expect("probabilities");
    assert_eq!(probabilities["yes"], json!(0.91));
    assert_eq!(
        server.requests()[0].header("authorization"),
        Some("Bearer test-decision-key")
    );
}

#[tokio::test]
async fn all_429_returns_none_within_budget() {
    let server = MockServer::start(|_, _| json(429, json!({"detail": "rate limited"}))).await;
    let budget = Duration::from_millis(1500);
    let client = DecisionClient::new(config(&server, 1.5, 2)).expect("client");

    let started = Instant::now();
    let result = client
        .decide("state", byrag_models::decision::routing_questions())
        .await;
    let elapsed = started.elapsed();

    assert!(result.is_none());
    assert_eq!(server.count(), 3, "initial attempt plus two retries");
    assert!(
        elapsed < budget + Duration::from_millis(500),
        "elapsed {elapsed:?} exceeded budget {budget:?} plus slack"
    );
}

#[tokio::test]
async fn status_503_is_retried_and_413_fails_fast() {
    let server = MockServer::start(|_, index| {
        if index == 0 {
            json(503, json!({"detail": "overloaded"}))
        } else {
            json(413, json!({"detail": "state too large"}))
        }
    })
    .await;
    let client = DecisionClient::new(config(&server, 4.5, 2)).expect("client");

    let started = Instant::now();
    let result = client
        .decide("state", byrag_models::decision::routing_questions())
        .await;

    assert!(result.is_none());
    assert_eq!(server.count(), 2, "503 retried once, then 413 stops");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "413 must not back off again"
    );
}

#[tokio::test]
async fn status_422_returns_none_immediately() {
    let server = MockServer::start(|_, _| json(422, json!({"detail": "bad questions"}))).await;
    let client = DecisionClient::new(config(&server, 4.5, 2)).expect("client");

    let started = Instant::now();
    let result = client
        .decide("state", byrag_models::decision::routing_questions())
        .await;

    assert!(result.is_none());
    assert_eq!(server.count(), 1, "no retry on 422");
    assert!(started.elapsed() < Duration::from_millis(500));
}

#[tokio::test]
async fn slow_first_attempt_is_cut_off_to_leave_room_for_a_retry() {
    // The first call never answers in time; the second one does.
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let server = MockServer::start(move |_, index| {
        seen.fetch_add(1, Ordering::SeqCst);
        if index == 0 {
            json_delayed(200, answers("yes"), Duration::from_millis(2000))
        } else {
            json(200, answers("yes"))
        }
    })
    .await;
    let client = DecisionClient::new(config(&server, 1.5, 2)).expect("client");

    let started = Instant::now();
    let result = client
        .decide("state", byrag_models::decision::routing_questions())
        .await;
    let elapsed = started.elapsed();

    assert!(result.is_some(), "second attempt should succeed");
    assert_eq!(server.count(), 2);
    assert!(
        elapsed < Duration::from_millis(1500 + 500),
        "elapsed {elapsed:?} exceeded the 1.5s budget plus slack"
    );
}

#[tokio::test]
async fn body_without_answers_returns_none() {
    let server = MockServer::json(200, json!({"ms": 5})).await;
    let client = DecisionClient::new(config(&server, 2.0, 2)).expect("client");
    assert!(client
        .decide("state", byrag_models::decision::routing_questions())
        .await
        .is_none());
}

#[tokio::test]
async fn unconfigured_client_returns_none_without_request() {
    let client = DecisionClient::new(DecisionConfig {
        url: None,
        api_key: Default::default(),
        timeout: Duration::from_millis(500),
        max_retries: 2,
    })
    .expect("client");
    assert!(!client.is_configured());
    assert!(client
        .decide("state", byrag_models::decision::routing_questions())
        .await
        .is_none());
    assert!(client
        .route_query("who is Alice?", true, true, true)
        .await
        .is_none());
}

#[tokio::test]
async fn transport_failure_returns_none_within_budget() {
    let url = common::closed_port_url().await;
    let client = DecisionClient::new(DecisionConfig {
        url: Some(url),
        api_key: Default::default(),
        timeout: Duration::from_millis(800),
        max_retries: 2,
    })
    .expect("client");

    let started = Instant::now();
    let result = client
        .decide("state", byrag_models::decision::routing_questions())
        .await;

    assert!(result.is_none());
    assert!(started.elapsed() < Duration::from_millis(1300));
}

#[tokio::test]
async fn route_query_payload_shape_and_availability_gating() {
    let server = MockServer::json(200, answers("yes")).await;
    let client = DecisionClient::new(config(&server, 4.5, 2)).expect("client");

    let decision = client
        .route_query("How is Alice related to Bob?", true, false, true)
        .await
        .expect("route decision");

    let request = server.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/decide");
    assert_eq!(
        request.body["state"],
        "User query: How is Alice related to Bob?"
    );
    let questions = request.body["questions"]
        .as_object()
        .expect("questions object");
    assert_eq!(questions.len(), 3);
    for name in ["need_graph", "need_bm25", "need_rerank"] {
        let question = &questions[name];
        assert_eq!(question["type"], "choice");
        assert!(question["instructions"].is_string());
        assert!(question["criteria"]["yes"].is_string());
        assert!(question["criteria"]["no"].is_string());
    }

    // The router wants all three, but the graph channel is unavailable.
    assert!(!decision.use_graph);
    assert!(decision.use_bm25);
    assert!(decision.use_rerank);
    assert_eq!(decision.decision_ms, Some(75.0));
    assert_eq!(decision.raw["need_graph"].choice, "yes");
    assert_eq!(decision.raw["need_graph"].confidence, 0.91);
}

#[tokio::test]
async fn route_query_truncates_long_questions() {
    let server = MockServer::json(200, answers("no")).await;
    let client = DecisionClient::new(config(&server, 4.5, 2)).expect("client");
    let long = "é".repeat(4000);

    let decision = client
        .route_query(&long, true, true, true)
        .await
        .expect("decision");

    assert!(!decision.use_graph && !decision.use_bm25 && !decision.use_rerank);
    let state = server.only().body["state"]
        .as_str()
        .expect("state")
        .to_string();
    assert_eq!(state.chars().count(), "User query: ".len() + 1500);
    assert!(state.ends_with("é"));
}

#[tokio::test]
async fn groundedness_and_duplicate_helpers() {
    let server = MockServer::start(|recorded, _| {
        let questions = &recorded.body["questions"];
        if questions.get("groundedness").is_some() {
            json(
                200,
                json!({"answers": {"groundedness": {"choice": "grounded", "confidence": 0.98765}}}),
            )
        } else {
            json(
                200,
                json!({"answers": {"same_entity": {"choice": "yes", "confidence": 0.5}}, "ms": 12}),
            )
        }
    })
    .await;
    let client = DecisionClient::new(config(&server, 4.5, 2)).expect("client");

    let verdict = client
        .check_groundedness("q", "evidence", "answer")
        .await
        .expect("verdict");
    assert_eq!(verdict.verdict, "grounded");
    assert_eq!(verdict.confidence, 0.9877);
    assert!(server.last().body["state"]
        .as_str()
        .is_some_and(|s| s.contains("Retrieved Evidence")));

    let entity = byrag_models::EntitySummary {
        name: "International Business Machines".into(),
        entity_type: "Organization".into(),
        aliases: vec!["IBM".into()],
        description: "a company".into(),
    };
    let short = byrag_models::EntitySummary {
        name: "IBM".into(),
        ..entity.clone()
    };
    let duplicate = client
        .decide_entity_duplicate(&short, &entity)
        .await
        .expect("duplicate decision");
    assert!(duplicate.are_duplicates);
    assert_eq!(duplicate.confidence, 0.5);
    assert_eq!(duplicate.suggested_name, "International Business Machines");
    assert!(duplicate.reasoning.contains("12ms"));
    assert!(server.last().body["state"]
        .as_str()
        .is_some_and(|s| s.contains("Entity A: name=IBM")));
}
