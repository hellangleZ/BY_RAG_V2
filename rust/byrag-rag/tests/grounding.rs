//! Integration tests for groundedness verification (`grounding.py` / `decision_client.check_groundedness`).

mod common;

use axum::http::StatusCode;
use byrag_rag::fusion::FusedDoc;
use byrag_rag::grounding::{max_calls_from_env, verify_with, DecideFn, GroundingReport};
use std::sync::{Arc, Mutex};
use byrag_rag::stream::parse_sse;
use common::{
    decision_reply, doc_payload, embeddings_reply, neo4j_results, qdrant_points, responses_reply,
    Options, TestApp,
};
use serde_json::{json, Value};

fn doc(id: &str, text: &str, source: &str) -> FusedDoc {
    FusedDoc {
        id: id.to_string(),
        text: text.to_string(),
        source: if source.is_empty() { None } else { Some(source.to_string()) },
        distance: None,
        question_distance: None,
        bm25_score: None,
        rrf_score: 0.016,
        rerank_score: None,
        matched_via: vec!["document_vector".to_string()],
    }
}

/// Run `verify_with` with a synchronous reply function, collecting the `state` payloads sent.
async fn run_offline_verify(
    question: &str,
    context: &str,
    answer: &str,
    docs: &[FusedDoc],
    graph: Option<&str>,
    budget: usize,
    reply: impl Fn(&str) -> Value + Send + Sync + 'static,
) -> (GroundingReport, Vec<String>) {
    let states: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let states_c = states.clone();
    let decide: Arc<DecideFn<'_>> = Arc::new(move |state: &str, _q: Value| {
        let s = state.to_string();
        let resp = reply(&s);
        states_c.lock().unwrap().push(s);
        Box::pin(async move { Some(resp) })
    });
    let report = verify_with(question, context, answer, Some(docs), graph, budget, decide).await;
    let out = states.lock().unwrap().clone();
    (report, out)
}

#[tokio::test]
async fn claim_level_groundedness_checks_only_cited_sources() {
    let cfg = byrag_rag::config::DecisionConfig {
        url: None,
        api_key: Default::default(),
        timeout: std::time::Duration::from_secs(2),
        max_retries: 0,
    };
    assert!(
        byrag_rag::decision_client::check_groundedness(&cfg, "q", "ctx", "ans", None, None)
            .await
            .is_none(),
        "unconfigured decision client returns None"
    );

    let docs = vec![doc("a", "wrong", "a.txt"), doc("b", "needle", "b.txt")];
    let (report, states) = run_offline_verify(
        "q",
        "",
        "Fact [2]。[G] graph。Ref [9]。",
        &docs,
        Some("needle graph"),
        12,
        |state| {
            let choice = if state.contains("needle") {
                "grounded"
            } else {
                "insufficient"
            };
            json!({"answers": {"groundedness": {"choice": choice, "confidence": 0.88}}, "ms": 1})
        },
    )
    .await;

    assert_eq!(states.len(), 2, "claim [9] is missing_evidence and never calls decision");
    assert!(!states[0].contains("wrong"), "cited [2] claim only sees doc 2");
    assert!(states[1].contains("graph"));
    assert_eq!(report.verdict, "partial");
    assert!(!report.fully_checked);
    assert_eq!(report.checked_claims, 2);
    assert_eq!(report.total_claims, 3);
    assert_eq!(report.checks[2].reason.as_deref(), Some("missing_evidence"));
}

#[tokio::test]
async fn all_grounded_and_ungrounded_verdicts_aggregate_like_python() {
    let docs = vec![doc("a", "Paris is in France.", "geo.txt")];
    let (g, _) = run_offline_verify("q", "", "Paris is in France. [1]", &docs, None, 12, |_| {
        json!({"answers": {"groundedness": {"choice": "grounded", "confidence": 0.9}}, "ms": 1})
    })
    .await;
    assert_eq!(g.verdict, "grounded");
    assert_eq!(g.confidence, 0.9);
    assert_eq!(g.calls, 1);
    assert!(g.fully_checked);

    let (g2, _) = run_offline_verify("q", "", "First. [1] Second. [1]", &docs, None, 12, |state| {
        if state.contains("Second") {
            json!({"answers": {"groundedness": {"choice": "ungrounded", "confidence": 0.8}}, "ms": 1})
        } else {
            json!({"answers": {"groundedness": {"choice": "grounded", "confidence": 0.9}}, "ms": 1})
        }
    })
    .await;
    assert_eq!(g2.verdict, "ungrounded");
    assert_eq!(g2.confidence, 0.8, "minimum confidence across checked claims");
    assert!(g2.fully_checked);
}

#[test]
fn grounding_questions_and_budget_defaults() {
    let q = byrag_rag::grounding::grounding_questions();
    assert_eq!(q["groundedness"]["type"], "choice");
    for key in ["grounded", "partial", "ungrounded", "insufficient"] {
        assert!(q["groundedness"]["criteria"][key].is_string(), "missing criterion {key}");
    }
    // Default 12 (or whatever GROUNDING_MAX_CALLS is set to in the environment, clamped 1..=64).
    let max = max_calls_from_env();
    assert!((1..=64).contains(&max));
}

#[tokio::test]
async fn http_grounding_flags_control_verification_and_sse_done_carries_verdict() {
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("d1", "The library is on Elm Street.")]);
    app.mock.always("embeddings", embeddings_reply(4));
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.95, doc_payload(&tenant, "d1", "The library is on Elm Street."))]),
    );
    app.mock.always("llm.responses", responses_reply("The library is on Elm Street [1]."));
    app.mock.always(
        "decide",
        decision_reply(json!({ "groundedness": { "choice": "grounded", "confidence": 0.97 } })),
    );

    // 1. check_groundedness=false (default) -> groundedness is null, no decision calls.
    let (status, r) = app.post("/api/query", Some(&token), json!({ "question": "where?" })).await;
    assert_eq!(status, StatusCode::OK);
    assert!(r["groundedness"].is_null());
    assert_eq!(app.mock.count("decide"), 0);

    // 2. check_groundedness=true -> full report with per-claim evidence.
    let (status, r) = app
        .post("/api/query", Some(&token), json!({ "question": "where?", "check_groundedness": true }))
        .await;
    assert_eq!(status, StatusCode::OK);
    let g: Value = r["groundedness"].clone();
    assert_eq!(g["verdict"], "grounded");
    assert_eq!(g["checked_claims"], 1);
    assert_eq!(g["total_claims"], 1);
    assert_eq!(g["fully_checked"], true);
    assert_eq!(g["checks"][0]["evidence"][0]["ref"], "1");
    assert_eq!(g["checks"][0]["evidence"][0]["id"], "d1");
    assert_eq!(app.mock.count("decide"), 1);

    // 3. SSE -> verifying -> done with groundedness.
    app.mock.always(
        "llm.responses",
        common::Reply::text(
            200,
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"The library is on Elm Street [1].\"}\n\n\
             data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\ndata: [DONE]\n\n",
            "text/event-stream",
        ),
    );
    let (status, bytes) = app
        .send(
            "POST",
            "/api/query/stream",
            Some(&token),
            Some(json!({ "question": "where?", "check_groundedness": true })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let sse_text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(sse_text.contains("event: verifying\n"), "{sse_text}");
    assert!(sse_text.contains("event: done\n"), "{sse_text}");
    let events = parse_sse(&sse_text);
    let last = &events.last().unwrap();
    assert_eq!(last.0, "done");
    assert_eq!(last.1["groundedness"]["verdict"], "grounded");
    assert_eq!(last.1["groundedness"]["checks"][0]["verdict"], "grounded");
}

#[tokio::test]
async fn grounding_with_graph_summary_uses_g_label() {
    let app = TestApp::start(Options {
        decision: true,
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("d1", "Alice lives in Paris.")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.95, doc_payload(&tenant, "d1", "Alice lives in Paris."))]),
    );
    app.mock.always("neo4j.search", neo4j_results(&[(
        &["name", "type", "description", "aliases", "attributes_json"],
        vec![vec![json!("Alice"), json!("Person"), json!("resident"), json!([]), json!("")]],
    )]));
    app.mock.always(
        "llm.responses",
        responses_reply("Alice lives in Paris [G]。"),
    );
    app.mock.always(
        "decide",
        decision_reply(json!({ "groundedness": { "choice": "grounded", "confidence": 0.92 } })),
    );

    let (status, r) = app
        .post(
            "/api/query",
            Some(&token),
            json!({ "question": "Where does Alice live?", "use_graph": true, "check_groundedness": true }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{r}");
    assert_eq!(r["groundedness"]["verdict"], "grounded", "{r}");
    let last_decide = app.mock.last("decide").expect("decision called");
    let state = last_decide.body["state"].as_str().unwrap();
    assert!(state.contains("[G]"), "graph summary labelled [G] in evidence window: {state}");
    assert_eq!(
        r["groundedness"]["checks"][0]["evidence"][0]["ref"],
        "G"
    );
    assert_eq!(
        r["groundedness"]["checks"][0]["evidence"][0]["source"],
        "graph"
    );
    assert!(r["groundedness"]["checks"][0]["evidence"][0]["id"].is_null());

    // Re-type check helper on report deserialization compatibility.
    let rep: GroundingReport = serde_json::from_value(r["groundedness"].clone()).unwrap();
    assert!(rep.fully_checked);
}

