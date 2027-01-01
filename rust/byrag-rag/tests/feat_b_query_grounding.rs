//! Feat-branch (`feat/fastapi-interface` `cf5edef`) parity tests for `/api/retrieve`,
//! `/api/query`, `/api/query/stream` and `grounding.py` with PR #2 security rules preserved.
//!
//! Behavioral specs: `tests/test_grounding.py`, `tests/test_query_routing.py`,
//! `tests/test_qdrant_pipeline.py`, `tests/test_api.py`, and Portal `static/app.js`.

mod common;

use axum::http::StatusCode;
use byrag_rag::fusion::FusedDoc;
use byrag_rag::grounding::{verify_with, DecideFn};
use byrag_rag::stream::parse_sse;
use common::{
    decision_reply, doc_payload, neo4j_results, qdrant_points, responses_reply, routing_reply,
    Options, Reply, TestApp,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

fn fused_doc(id: &str, text: &str, source: &str) -> FusedDoc {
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

/// Judge function ported from `tests/test_grounding.py` `judge` fixture.
fn python_fixture_judge(states: Arc<Mutex<Vec<String>>>) -> Arc<DecideFn<'static>> {
    Arc::new(move |state: &str, _questions: Value| {
        let states = states.clone();
        let state_owned = state.to_string();
        Box::pin(async move {
            let evidence_part = state_owned.split("Generated Answer:").next().unwrap_or("");
            let choice = if state_owned.contains("wrong") {
                "ungrounded"
            } else if !evidence_part.contains("needle") {
                "insufficient"
            } else {
                "grounded"
            };
            states.lock().unwrap().push(state_owned);
            Some(json!({
                "answers": { "groundedness": { "choice": choice, "confidence": 0.91 } },
                "ms": 2
            }))
        })
    })
}

fn seed_single_doc(app: &TestApp, tenant: &str, id: &str, text: &str) {
    app.seed_chunks(tenant, &[(id, text)]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(tenant, id, text))]),
    );
}

// --- /api/retrieve contract --------------------------------------------------

#[tokio::test]
async fn retrieve_requires_auth_and_rejects_forbidden_fields_before_any_upstream_call() {
    let app = TestApp::start_all().await;
    let (_user, token) = app.register("alice").await;

    let (status, _) = app.post("/api/retrieve", None, json!({ "question": "hi" })).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    for bad in [
        json!({}),
        json!({ "question": "" }),
        json!({ "question": "   \n\t " }),
        json!({ "question": "q", "vectorizer_params": { "api_base": "http://169.254.169.254/latest/meta-data" } }),
        json!({ "question": "q", "vectorizer_params": null }),
        json!({ "question": "q", "api_key": "sk-evil" }),
        json!({ "question": "q", "tenant_id": "other-tenant" }),
        json!({ "question": "q", "model": "x" }),
        json!({ "question": "q", "check_groundedness": true }),
        json!({ "question": "q", "mode": "fast" }),
        json!({ "question": "q", "top_k": 100 }),
        json!({ "question": "q", "top_k": 0 }),
        json!({ "question": "q", "top_k": -1 }),
        json!({ "question": "q", "top_k": 1.5 }),
        json!({ "question": "q", "top_k": "5" }),
        json!({ "question": "q", "auto_route": null }),
    ] {
        let (status, response) = app.post("/api/retrieve", Some(&token), bad.clone()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad} -> {response}");
        assert!(response.get("detail").is_some(), "{response}");
    }
    assert_eq!(
        app.mock.total_requests(),
        0,
        "no embedding/vector/rerank/decision/LLM upstream calls on rejected or unauthenticated requests"
    );
}

#[tokio::test]
async fn retrieve_returns_exact_python_fields_and_never_generates_or_verifies() {
    let app = TestApp::start(Options {
        decision: true,
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    let question = "林先生和小雨的父亲是什么关系？";
    app.seed_chunks(&tenant, &[("passage_doc", "passage"), ("seed_extra", "extra seed text")]);
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[(0.9, doc_payload(&tenant, "passage_doc", "passage"))]),
    );
    app.mock.always("neo4j.search", neo4j_results(&[(&["name"], vec![vec![json!("林先生")]])]));
    app.mock.always(
        "neo4j.relations",
        neo4j_results(&[(
            &["source", "relation", "target", "description", "confidence"],
            vec![vec![json!("林先生"), json!("RELATES_TO"), json!("Valley"), json!(""), json!(0.9)]],
        )]),
    );
    // Decision configured and RetrieveRequest.auto_route defaults to true -> remote route_query called.
    app.mock.always("decide", routing_reply("no", "no", "no"));

    let (status, data) = app.post("/api/retrieve", Some(&token), json!({ "question": question })).await;
    assert_eq!(status, StatusCode::OK, "{data}");

    // Exact top-level keys from `api.py` `RetrieveResponse`.
    assert!(data.get("answer").is_none(), "retrieve must not return answer: {data}");
    assert!(data.get("groundedness").is_none(), "retrieve must not return groundedness: {data}");
    assert!(data.get("cache_hit").is_none(), "retrieve must not return cache_hit: {data}");
    for key in [
        "source_documents",
        "related_questions",
        "graph_context",
        "graph_enhanced",
        "routing_decision",
        "timings_ms",
        "latency_ms",
    ] {
        assert!(data.get(key).is_some(), "missing RetrieveResponse key {key}: {data}");
    }

    // `RetrieveRequest.auto_route` defaults to `true`; decision is configured but remote route_query returns
    // need_graph=no. Python: graph_reason = intent ("kinship") when model does not set use_graph.
    assert_eq!(data["routing_decision"]["route_source"], "model", "{data}");
    assert_eq!(data["routing_decision"]["graph_reason"], "kinship");
    assert_eq!(data["routing_decision"]["use_graph"], true);
    assert_eq!(data["routing_decision"]["use_bm25"], true);
    assert_eq!(data["routing_decision"]["graph_status"], "hit");
    assert_eq!(data["graph_enhanced"], true);
    assert_eq!(data["graph_context"]["relations"][0]["target"], "Valley");

    assert_eq!(data["source_documents"][0]["text"], "passage");
    assert_eq!(data["source_documents"][0]["id"], "passage_doc");
    assert_eq!(data["source_documents"][0]["final_rank"], 1);
    assert_eq!(data["source_documents"][0]["retrieval_rank"], 1);
    assert!(data["source_documents"][0]["rrf_score"].is_number());
    for doc in data["source_documents"].as_array().unwrap() {
        for key in [
            "id", "text", "source", "distance", "question_distance", "bm25_score",
            "rrf_score", "rerank_score", "matched_via", "channel_ranks",
            "retrieval_rank", "final_rank",
        ] {
            assert!(doc.get(key).is_some(), "DocumentSource missing {key}: {doc}");
        }
    }
    assert!(data["timings_ms"]["graph"].is_number());
    assert!(data["timings_ms"]["retrieval"].is_number());
    assert!(data["latency_ms"].as_f64().unwrap() >= 0.0);

    // Never invoked generation or groundedness verification.
    assert_eq!(app.mock.count("llm.responses"), 0);
    assert_eq!(app.mock.count("llm.chat"), 0);
    assert_eq!(app.mock.count("decide"), 1, "only the route decision ran; check_groundedness was never called");
}

#[tokio::test]
async fn retrieve_matches_query_meta_sources_and_graph_routing() {
    let app = TestApp::start(Options {
        rerank: true,
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    seed_single_doc(&app, &tenant, "doc1", "Public park near the library.");
    app.mock.always("rerank", Reply::ok(json!({ "results": [{ "index": 0, "relevance_score": 0.88 }] })));

    let body = json!({
        "question": "Where is the park?",
        "use_bm25": true,
        "use_graph": true,
        "use_rerank": true,
        "auto_route": false,
        "top_k": 1
    });

    let (status, retrieve_data) = app.post("/api/retrieve", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{retrieve_data}");
    assert_eq!(retrieve_data["source_documents"][0]["text"], "Public park near the library.");
    assert_eq!(retrieve_data["source_documents"][0]["source"], "seed.md");
    assert_eq!(retrieve_data["source_documents"][0]["rerank_score"], 0.88);
    assert_eq!(retrieve_data["source_documents"][0]["final_rank"], 1);
    assert_eq!(retrieve_data["source_documents"][0]["retrieval_rank"], 1);
    assert_eq!(retrieve_data["routing_decision"]["use_bm25"], true);
    assert_eq!(retrieve_data["routing_decision"]["use_rerank"], true);
    assert_eq!(retrieve_data["routing_decision"]["rerank_status"], "applied");
    assert_eq!(retrieve_data["routing_decision"]["graph_reason"], "manual");
    assert_eq!(retrieve_data["routing_decision"]["graph_status"], "no_match");

    // Another tenant with no built corpus gets 400 "Missing required files" (Python `_raise_query_error`).
    let (_other_user, other_token) = app.register("other").await;
    let (status, err) = app.post("/api/retrieve", Some(&other_token), body.clone()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
    assert!(err["detail"].as_str().unwrap().contains("Missing required files"));

    // Non-stream query uses the same evidence metadata.
    let (status, query_data) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{query_data}");
    assert_eq!(query_data["source_documents"], retrieve_data["source_documents"]);
    assert_eq!(query_data["routing_decision"], retrieve_data["routing_decision"]);
    assert_eq!(query_data["graph_context"], retrieve_data["graph_context"]);
    assert_eq!(query_data["graph_enhanced"], retrieve_data["graph_enhanced"]);

    // SSE `meta` matches `retrieve_evidence` evidence keys (test_qdrant_pipeline.py:422-423).
    let (status, bytes) = app.send("POST", "/api/query/stream", Some(&token), Some(body)).await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(std::str::from_utf8(&bytes).unwrap());
    let meta = &events[0].1;
    for key in ["source_documents", "related_questions", "graph_context", "graph_enhanced", "routing_decision"] {
        assert_eq!(meta[key], retrieve_data[key], "meta mismatch on {key}");
    }
}

#[tokio::test]
async fn retrieve_enforces_per_tenant_rate_limit_and_honors_disable() {
    let app = TestApp::start(Options {
        query_rate_limit: "60",
        ..Options::default()
    })
    .await;
    let (alice, alice_token) = app.register("alice").await;
    let (_bob, bob_token) = app.register("bob").await;
    let alice_tenant = TestApp::tenant_of(&alice);
    seed_single_doc(&app, &alice_tenant, "c0", "rate limit content");
    let alice_body = json!({ "question": "rate limit", "auto_route": false });

    for _ in 0..60 {
        let (status, body) = app.post("/api/retrieve", Some(&alice_token), alice_body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }
    let (status, body) = app.post("/api/retrieve", Some(&alice_token), alice_body.clone()).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");

    // Bob has an independent bucket (60/min per tenant, not shared per IP).
    app.seed_chunks(&TestApp::tenant_of(&app.get("/api/me", Some(&bob_token)).await.1), &[("b0", "bob seed")]);
    let (status, _) = app.post("/api/retrieve", Some(&bob_token), alice_body).await;
    assert_eq!(status, StatusCode::OK);

    // `DISABLE_RATE_LIMIT` is honored via rate_limiter.set_disabled(true).
    app.state.rate_limiter.set_disabled(true);
    for _ in 0..5 {
        let (status, _) = app
            .post("/api/retrieve", Some(&alice_token), json!({ "question": "rate limit", "auto_route": false }))
            .await;
        assert_eq!(status, StatusCode::OK);
    }
}

// --- Auto / Fast / Deep presets (Portal `app.js` `applyQueryMode`) ------------

#[tokio::test]
async fn auto_fast_deep_preset_flag_combinations_behave_as_portal_expects() {
    let app = TestApp::start_all().await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    let texts: Vec<String> = (0..10).map(|i| format!("fact number {i} about parks and libraries")).collect();
    let pairs: Vec<(&str, &str)> = (0..10).map(|i| (Box::leak(format!("c{i}").into_boxed_str()) as &str, texts[i].as_str())).collect();
    app.seed_chunks(&tenant, &pairs);
    let points: Vec<(f64, Value)> = (0..10)
        .map(|i| (0.99 - i as f64 * 0.05, doc_payload(&tenant, &format!("c{i}"), &texts[i])))
        .collect();
    app.mock.always("qdrant.documents.search", qdrant_points(&points));
    app.mock.always("decide", routing_reply("no", "no", "no"));
    app.mock.always("rerank", Reply::ok(json!({ "results": [{ "index": 0, "relevance_score": 0.95 }] })));

    // Fast preset: skips rerank & graph & groundedness & auto_route, top_k=3 (`app.js:512-520`).
    let fast = json!({
        "question": "parks", "use_bm25": false, "use_graph": false, "use_rerank": false,
        "auto_route": false, "check_groundedness": false, "top_k": 3
    });
    let (status, resp) = app.post("/api/query", Some(&token), fast).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(resp["source_documents"].as_array().unwrap().len(), 3);
    assert!(resp["source_documents"].as_array().unwrap().iter().all(|d| d["rerank_score"].is_null()));
    assert_eq!(resp["routing_decision"]["route_source"], "manual");
    assert_eq!(resp["routing_decision"]["graph_status"], "skipped");
    assert_eq!(resp["routing_decision"]["rerank_status"], "skipped");
    assert!(resp["groundedness"].is_null());
    assert_eq!(app.mock.count("rerank"), 0);
    assert_eq!(app.mock.count("decide"), 0);

    // Deep preset: BM25 + Graph + Rerank + Grounding, top_k=8 (`app.js:521-529`).
    app.mock.always("rerank", Reply::dynamic(|req: &common::Recorded| {
        let n = req.body["top_n"].as_u64().unwrap_or(1) as usize;
        let results: Vec<Value> = (0..n).map(|i| json!({ "index": i, "relevance_score": 0.9 - i as f64 * 0.01 })).collect();
        Reply::ok(json!({ "results": results }))
    }));
    app.mock.always(
        "decide",
        decision_reply(json!({ "groundedness": { "choice": "grounded", "confidence": 0.95 } })),
    );
    let deep = json!({
        "question": "parks", "use_bm25": true, "use_graph": true, "use_rerank": true,
        "auto_route": false, "check_groundedness": true, "top_k": 8
    });
    let (status, resp) = app.post("/api/query", Some(&token), deep).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(resp["routing_decision"]["use_bm25"], true);
    assert_eq!(resp["routing_decision"]["use_rerank"], true);
    assert_eq!(resp["routing_decision"]["rerank_status"], "applied");
    assert!(resp["source_documents"][0]["rerank_score"].is_number());
    assert!(resp["source_documents"][0]["channel_ranks"]["bm25"].is_number() || resp["source_documents"][0]["matched_via"].as_array().unwrap().iter().any(|v| v == "bm25"));
    assert_eq!(resp["groundedness"]["verdict"], "grounded");

    // Auto preset: `use_rerank: null`, `auto_route: true`, `check_groundedness: true` (`app.js:503-511`).
    app.mock.always("decide", routing_reply("no", "no", "yes"));
    app.mock.always(
        "decide",
        Reply::dynamic(|req: &common::Recorded| {
            if req.body["questions"].get("need_graph").is_some() {
                return routing_reply("no", "no", "yes");
            }
            decision_reply(json!({ "groundedness": { "choice": "grounded", "confidence": 0.9 } }))
        }),
    );
    let auto = json!({
        "question": "parks", "use_bm25": false, "use_graph": false, "use_rerank": null,
        "auto_route": true, "check_groundedness": true, "top_k": 5
    });
    let (status, resp) = app.post("/api/query", Some(&token), auto).await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    assert_eq!(resp["routing_decision"]["route_source"], "model");
    assert_eq!(resp["routing_decision"]["rerank_status"], "applied");
    assert_eq!(resp["groundedness"]["verdict"], "grounded");
    assert!(resp["timings_ms"]["route"].is_number());
    assert!(resp["timings_ms"]["generation"].is_number());
    assert!(resp["timings_ms"]["verify"].is_number());
}

// --- Grounding parity (`tests/test_grounding.py` & `grounding.py`) ------------

#[tokio::test]
async fn grounding_long_passage_tail_and_multi_window_answer_are_checked() {
    let states = Arc::new(Mutex::new(Vec::new()));
    let long_text = format!("{}needle", "x".repeat(5800));
    let docs = vec![fused_doc("a", &long_text, "a.txt")];
    let answer = format!("{}。wrong.", "a".repeat(2000));

    let report = verify_with("q", &long_text, &answer, Some(&docs), None, 12, python_fixture_judge(states.clone())).await;
    assert_eq!(report.verdict, "ungrounded");
    assert!(report.fully_checked);
    assert_eq!(report.total_claims, 3);
    assert_eq!(report.checked_claims, 3);
    assert_eq!(report.confidence, 0.91);
    let judge_states = states.lock().unwrap();
    assert!(judge_states[1].contains("needle"), "tail of long passage was checked");
    assert!(judge_states.last().unwrap().contains("wrong"));
    assert_eq!(report.checks[0].evidence[0].start, 5000, "second window starts at offset 5000");
}

#[tokio::test]
async fn grounding_refs_graph_and_out_of_range_citations() {
    let states = Arc::new(Mutex::new(Vec::new()));
    let docs = vec![fused_doc("a", "wrong", ""), fused_doc("b", "needle", "b.txt")];
    let report = verify_with(
        "q",
        "",
        "正文。[2]实体 [G]。资料 [9]。",
        Some(&docs),
        Some("needle graph"),
        12,
        python_fixture_judge(states.clone()),
    )
    .await;
    assert_eq!(states.lock().unwrap().len(), 2);
    assert!(!states.lock().unwrap()[0].contains("wrong"), "claim [2] must only be checked against doc 2");
    assert!(states.lock().unwrap()[1].contains("graph"), "claim [G] checked against graph summary");
    assert_eq!(report.verdict, "partial");
    assert!(!report.fully_checked);
    assert_eq!(
        serde_json::to_value(&report.checks[0].evidence).unwrap(),
        json!([{ "ref": "2", "id": "b", "source": "b.txt", "start": 0, "end": 6 }])
    );
    assert_eq!(report.checks[2].reason.as_deref(), Some("missing_evidence"));

    // Uncited "内容" with empty context and no documents -> verdict insufficient, 0 calls (Python behavior).
    let report_empty = verify_with("q", "", "内容", None, None, 12, python_fixture_judge(Arc::new(Mutex::new(Vec::new())))).await;
    assert_eq!(report_empty.verdict, "insufficient");
}

#[tokio::test]
async fn grounding_budget_service_error_and_citation_spacing_match_python() {
    let docs = vec![fused_doc("a", "needle", "a.txt")];
    let report = verify_with("q", "needle", "一。二。三。", Some(&docs), None, 1, python_fixture_judge(Arc::new(Mutex::new(Vec::new())))).await;
    assert_eq!(report.checked_claims, 1);
    assert_eq!(report.total_claims, 3);
    assert!(!report.fully_checked);
    assert_eq!(report.verdict, "partial");
    assert_eq!(report.checks[2].reason.as_deref(), Some("budget"));

    for bad_reply in [
        json!(null),
        json!(42),
        json!({"answers": {"groundedness": {"choice": [], "confidence": 1}}}),
        json!({"answers": {"groundedness": {"choice": "grounded", "confidence": 2.5}}}),
        json!({"answers": {"groundedness": {"choice": "grounded", "confidence": true}}}),
    ] {
        let reply = bad_reply.clone();
        let decide: Arc<DecideFn<'_>> = Arc::new(move |_, _| {
            let r = reply.clone();
            Box::pin(async move { Some(r) })
        });
        let failed = verify_with("q", "needle", "一。", Some(&docs), None, 12, decide).await;
        assert_eq!(failed.verdict, "insufficient", "{bad_reply}");
        assert_eq!(failed.checked_claims, 0);
        assert_eq!(failed.checks[0].reason.as_deref(), Some("service_error"));
    }

    // `[ G ]` with spaces cites the graph only (`test_citation_spacing_keeps_verification_scoped_to_graph`).
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_c = seen.clone();
    let decide: Arc<DecideFn<'_>> = Arc::new(move |state: &str, _| {
        seen_c.lock().unwrap().push(state.to_string());
        Box::pin(async move { Some(json!({"answers": {"groundedness": {"choice": "grounded", "confidence": 0.9}}, "ms": 1})) })
    });
    let r = verify_with("question", "wrong", "Fact. [ G ]", None, Some("needle"), 12, decide).await;
    assert_eq!(r.verdict, "grounded");
    assert_eq!(seen.lock().unwrap().len(), 1);
    assert!(!seen.lock().unwrap()[0].contains("wrong"));
    assert_eq!(r.checks[0].citations, vec!["G"]);
}

#[tokio::test]
async fn grounding_start_end_offsets_are_unicode_codepoints_and_sync_matches_sse() {
    let app = TestApp::start(Options {
        decision: true,
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    app.seed_chunks(&tenant, &[("c1", "alpha fact"), ("c2", "beta fact")]);
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &["name", "type", "description", "aliases", "attributes_json"],
            vec![vec![json!("Launch"), json!("Concept"), json!("launch graph node"), json!([]), json!("")]],
        )]),
    );
    app.mock.always(
        "qdrant.documents.search",
        qdrant_points(&[
            (0.95, doc_payload(&tenant, "c1", "alpha fact")),
            (0.90, doc_payload(&tenant, "c2", "beta fact")),
        ]),
    );

    let answer = "🚀 Launch [1] ok。Graph cites [G] well。Bad ref [9] now。";
    app.mock.always("llm.responses", responses_reply(answer));
    app.mock.always(
        "decide",
        Reply::dynamic(|req: &common::Recorded| {
            let state = req.body["state"].as_str().unwrap_or("");
            let choice = if state.contains("Graph cites") { "ungrounded" } else { "grounded" };
            decision_reply(json!({ "groundedness": { "choice": choice, "confidence": 0.91 } }))
        }),
    );

    let body = json!({
        "question": "Launch", "top_k": 2, "use_graph": true, "check_groundedness": true
    });
    let (status, sync_resp) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{sync_resp}");
    let g = &sync_resp["groundedness"];
    assert_eq!(g["verdict"], "ungrounded", "{g}");
    assert_eq!(g["total_claims"], 3);
    assert_eq!(g["checked_claims"], 2, "out-of-range [9] claim is unknown, not checked: {g}");
    assert_eq!(g["fully_checked"], false);

    let checks = g["checks"].as_array().unwrap();
    let chars: Vec<char> = answer.chars().collect();
    assert_eq!(checks[0]["citations"], json!(["1"]));
    assert_eq!(
        chars[checks[0]["start"].as_u64().unwrap() as usize..checks[0]["end"].as_u64().unwrap() as usize]
            .iter()
            .collect::<String>(),
        "🚀 Launch [1] ok。"
    );
    assert_eq!(checks[0]["evidence"][0]["ref"], "1");
    assert_eq!(checks[1]["citations"], json!(["G"]));
    assert_eq!(checks[1]["verdict"], "ungrounded");
    assert_eq!(checks[2]["reason"], "missing_evidence");
    assert_eq!(checks[2]["verdict"], "unknown");

    // Stream with check_groundedness=true emits meta -> delta... -> verifying -> done with identical groundedness.
    app.mock.always(
        "llm.responses",
        Reply::text(200, "event: response.output_text.delta\ndata: {\"type\": \"response.output_text.delta\", \"delta\": \"🚀 Launch\"}\n\nevent: response.output_text.delta\ndata: {\"type\": \"response.output_text.delta\", \"delta\": \" [1] ok。Graph cites [G] well。Bad ref [9] now。\"}\n\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\ndata: [DONE]\n\n", "text/event-stream"),
    );
    let (status, bytes) = app.send("POST", "/api/query/stream", Some(&token), Some(body)).await;
    assert_eq!(status, StatusCode::OK);
    let events = parse_sse(std::str::from_utf8(&bytes).unwrap());
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first().copied(), Some("meta"));
    assert_eq!(names.last().copied(), Some("done"));
    let pos_v = names.iter().position(|n| *n == "verifying").expect("verifying event emitted");
    assert_eq!(names[pos_v + 1], "done");
    assert!(events[pos_v].1["timings_ms"].is_object());
    assert_eq!(events.last().unwrap().1["groundedness"], *g, "sync and stream groundedness must match (test_grounding.py:76)");
    assert_eq!(events.last().unwrap().1["answer"], answer);
    assert!(events.last().unwrap().1["timings_ms"]["first_text"].is_number());
}

#[tokio::test]
async fn grounding_unavailable_service_reports_service_error_over_http() {
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    seed_single_doc(&app, &TestApp::tenant_of(&user), "c0", "some evidence");
    app.mock.always("llm.responses", responses_reply("Statement."));
    app.mock.always("decide", Reply::json(500, json!({ "error": "decision backend secret-host crash" })));

    let (status, resp) = app
        .post("/api/query", Some(&token), json!({ "question": "q", "check_groundedness": true }))
        .await;
    assert_eq!(status, StatusCode::OK, "{resp}");
    let g = &resp["groundedness"];
    assert_eq!(g["verdict"], "insufficient", "{g}");
    assert_eq!(g["checked_claims"], 0);
    assert!(g["checks"].as_array().unwrap().iter().any(|c| c["reason"] == "service_error"));
    assert!(!resp.to_string().contains("secret-host"), "upstream error body never leaked");
}

// --- Caching rules ------------------------------------------------------------

#[tokio::test]
async fn cache_key_includes_all_flags_and_cache_hits_have_empty_timings() {
    let app = TestApp::start(Options {
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    seed_single_doc(&app, &TestApp::tenant_of(&user), "c0", "evidence for caching");

    let base = json!({
        "question": "cached question", "use_bm25": false, "use_graph": false,
        "use_rerank": false, "auto_route": false, "check_groundedness": false, "top_k": 3
    });
    let (_, first) = app.post("/api/query", Some(&token), base.clone()).await;
    assert_eq!(first["cache_hit"], false);
    let (_, second) = app.post("/api/query", Some(&token), base.clone()).await;
    assert_eq!(second["cache_hit"], true, "{second}");
    assert_eq!(second["timings_ms"], json!({}), "Python cache hit sets timings_ms to {{}}");

    let variants = [
        json!({ "top_k": 4 }),
        json!({ "use_bm25": true }),
        json!({ "use_rerank": true }),
        json!({ "auto_route": true }),
        json!({ "check_groundedness": true }),
    ];
    for patch in variants {
        let mut body = base.clone();
        for (k, v) in patch.as_object().unwrap() {
            body[k] = v.clone();
        }
        let (_, resp) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(resp["cache_hit"], false, "variant {patch} must not share cache key");
        let (_, repeat) = app.post("/api/query", Some(&token), body).await;
        let expected_cached = patch.get("auto_route").is_none();
        assert_eq!(
            repeat["cache_hit"].as_bool().unwrap(),
            expected_cached,
            "variant {patch} caching expectation mismatch: {repeat}"
        );
    }
}

#[tokio::test]
async fn degraded_answers_are_never_cached() {
    // 1. Reranker fallback -> rerank_status == "fallback" -> not cached.
    let app = TestApp::start(Options {
        rerank: true,
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    seed_single_doc(&app, &TestApp::tenant_of(&user), "c0", "alpha beta");
    app.mock.always("rerank", Reply::json(500, json!({ "error": "rerank broken" })));

    let body = json!({ "question": "q", "use_rerank": true });
    for _ in 0..2 {
        let (status, resp) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resp["routing_decision"]["rerank_status"], "fallback", "{resp}");
        assert_eq!(resp["cache_hit"], false, "rerank-fallback answer must never be cached: {resp}");
    }
    assert_eq!(app.mock.count("rerank"), 2);

    // 2. Partial grounding (`fully_checked == false`) -> not cached.
    let app2 = TestApp::start(Options {
        decision: true,
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user2, token2) = app2.register("bob").await;
    seed_single_doc(&app2, &TestApp::tenant_of(&user2), "c0", "evidence");
    app2.mock.always("llm.responses", responses_reply("Claim with missing citation [9]."));
    app2.mock.always("decide", decision_reply(json!({ "groundedness": { "choice": "grounded", "confidence": 0.9 } })));
    let g_body = json!({ "question": "q", "check_groundedness": true });
    for _ in 0..2 {
        let (_, resp) = app2.post("/api/query", Some(&token2), g_body.clone()).await;
        assert_eq!(resp["groundedness"]["fully_checked"], false);
        assert_eq!(resp["cache_hit"], false, "partially grounded answer must not be cached: {resp}");
    }

    // 3. Route fallback (`route_source == "fallback"`) with auto_route -> not cached.
    let app3 = TestApp::start(Options {
        decision: true,
        neo4j: true,
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user3, token3) = app3.register("carol").await;
    seed_single_doc(&app3, &TestApp::tenant_of(&user3), "c0", "evidence for route fallback");
    app3.mock.always("decide", Reply::json(503, json!({ "error": "router down" })));
    let r_body = json!({ "question": "q", "auto_route": true });
    for _ in 0..2 {
        let (_, resp) = app3.post("/api/query", Some(&token3), r_body.clone()).await;
        assert_eq!(resp["routing_decision"]["route_source"], "fallback", "{resp}");
        assert_eq!(resp["cache_hit"], false, "route-fallback answer must not be cached: {resp}");
    }
}

// --- SSE details & sanitization ----------------------------------------------

#[tokio::test]
async fn sse_headers_and_frame_shapes_match_portal_app_js() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    seed_single_doc(&app, &TestApp::tenant_of(&user), "c0", "evidence text");
    app.mock.always(
        "llm.responses",
        Reply::text(
            200,
            concat!(
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Answer [1].\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
                "data: [DONE]\n\n"
            ),
            "text/event-stream",
        ),
    );

    let (status, bytes) = app
        .send(
            "POST",
            "/api/query/stream",
            Some(&token),
            Some(json!({ "question": "q", "check_groundedness": true })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    // Use raw HTTP request to inspect headers (send returns body only; use router directly).
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/api/query/stream")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {token}"))
        .body(axum::body::Body::from(json!({ "question": "q" }).to_string()))
        .unwrap();
    let resp = tower::ServiceExt::oneshot(app.router.clone(), req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers()["content-type"], "text/event-stream");
    assert_eq!(resp.headers()["cache-control"], "no-cache");
    assert_eq!(resp.headers()["x-accel-buffering"], "no");

    let events = parse_sse(std::str::from_utf8(&bytes).unwrap());
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    // Decision not configured: `check_groundedness` -> `verifying` then `done` with `groundedness: null`
    // (Python emits `verifying` whenever `check_groundedness_flag` is true before running `check_groundedness`).
    assert_eq!(names, ["meta", "delta", "verifying", "done"], "{events:?}");
    assert!(events[0].1["source_documents"].is_array());
    assert!(events[0].1["related_questions"].is_array());
    assert!(events[0].1.get("graph_context").is_some());
    assert!(events[0].1.get("graph_enhanced").is_some());
    assert!(events[0].1.get("routing_decision").is_some());
    assert!(events.last().unwrap().1["latency_ms"].is_number());
    assert!(events.last().unwrap().1["timings_ms"].is_object());
}

#[tokio::test]
async fn sse_pre_stream_errors_are_json_not_event_stream() {
    let app = TestApp::start(Options::default()).await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);

    // 1. Missing corpus -> 400 JSON {detail} before stream starts.
    let (status, body) = app.post("/api/query/stream", Some(&token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("Missing required files"));

    // 2. Unknown/vectorizer_params/validation errors -> 422 JSON.
    for bad in [
        json!({ "question": "q", "vectorizer_params": { "api_base": "http://evil" } }),
        json!({ "question": "q", "tenant_id": "x" }),
        json!({ "question": " " }),
        json!({ "question": "q", "top_k": 0 }),
        json!({ "question": "q", "top_k": 21 }),
    ] {
        let (status, body) = app.post("/api/query/stream", Some(&token), bad).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert!(body["detail"].is_string());
    }
    assert_eq!(app.mock.count("llm.responses"), 0);

    // 3. Rate limit -> 429 JSON before stream starts (fresh tenant with quota=2).
    let rl_app = TestApp::start(Options {
        query_rate_limit: "2",
        ..Options::default()
    })
    .await;
    let (rl_user, rl_token) = rl_app.register("bob").await;
    seed_single_doc(&rl_app, &TestApp::tenant_of(&rl_user), "c0", "seed corpus");
    for _ in 0..2 {
        let (status, _) = rl_app.send("POST", "/api/query/stream", Some(&rl_token), Some(json!({ "question": "q" }))).await;
        assert_eq!(status, StatusCode::OK);
    }
    let (status, body) = rl_app.post("/api/query/stream", Some(&rl_token), json!({ "question": "q" })).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    assert!(body["detail"].as_str().unwrap().contains("Rate limit exceeded"));
    let _ = tenant;
}

#[tokio::test]
async fn sse_interrupted_or_truncated_stream_emits_error_code_and_no_done_or_grounding() {
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    seed_single_doc(&app, &TestApp::tenant_of(&user), "c0", "evidence");

    // Stream yields partial text then stream fails -> error(interrupted), never verifying/done, never checks partial text.
    let partial_sse = concat!(
        "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n",
        "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"upstream max_tokens cut\"}}\n\n",
    );
    app.mock.always("llm.responses", Reply::text(200, partial_sse, "text/event-stream"));

    let (status, bytes) = app
        .send(
            "POST",
            "/api/query/stream",
            Some(&token),
            Some(json!({ "question": "q", "check_groundedness": true })),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    let body = String::from_utf8(bytes.to_vec()).unwrap();
    let events = parse_sse(&body);
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["meta", "delta", "error"], "{body}");
    assert_eq!(events[1].1["content"], "partial");
    assert_eq!(events[2].1["code"], "output_limit");
    assert!(events[2].1["detail"].is_string());
    assert_eq!(app.mock.count("decide"), 0, "partial answer must never be verified (test_query_routing.py:173)");
}

#[tokio::test]
async fn upstream_llm_error_is_500_sanitized_and_degraded_vector_results_are_not_cached() {
    let app = TestApp::start(Options {
        cache_ttl_secs: "300",
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    seed_single_doc(&app, &tenant, "c0", "the lexical answer is here");
    app.mock.always("llm.responses", Reply::json(500, json!({ "error": "secret-key sk-live-123" })));

    let (status, resp) = app.post("/api/query", Some(&token), json!({ "question": "the lexical answer" })).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    let detail = resp["detail"].as_str().unwrap();
    assert!(detail.starts_with("The llm service failed (Reference: "), "{detail}");
    assert!(!resp.to_string().contains("sk-live-123"));

    // Vector channel degraded (500 from Qdrant) while LLM works -> answer returned but not cached.
    app.mock.always("llm.responses", responses_reply("answer from degraded retrieval"));
    app.mock.always("qdrant.documents.search", Reply::json(500, json!({ "error": "qdrant secret-host down" })));
    let body = json!({ "question": "the lexical answer", "use_bm25": true, "use_rerank": false });
    let mut first_llm_count = 0;
    for _ in 0..2 {
        let before = app.mock.count("llm.responses");
        let (status, resp) = app.post("/api/query", Some(&token), body.clone()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(resp["cache_hit"], false, "channel-error degraded answer must not be cached: {resp}");
        assert!(resp["channel_errors"].as_array().unwrap().contains(&json!("document_vector channel unavailable")));
        assert!(!resp.to_string().contains("qdrant secret-host"));
        assert_eq!(app.mock.count("llm.responses"), before + 1);
        first_llm_count += 1;
    }
    assert_eq!(first_llm_count, 2);
}

/// Recursively compare JSON values treating all numbers numerically (Python int 3 == float 3.0).
fn json_numbers_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            (x.as_f64().unwrap_or(0.0) - y.as_f64().unwrap_or(0.0)).abs() < 1e-6
        }
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| json_numbers_eq(x, y))
        }
        (Value::Object(xs), Value::Object(ys)) => {
            xs.len() == ys.len()
                && xs.iter().all(|(k, v)| ys.get(k).is_some_and(|w| json_numbers_eq(v, w)))
        }
        _ => a == b,
    }
}

#[tokio::test]
async fn grounding_verify_matches_merged_python_15_golden_scenarios() {
    // Generated by running `grounding.verify` from `/tmp/ref-merged-wt` (commit bfc43c8).
    let raw = r####"[{"name": "simple_cited_grounded", "question": "What?", "context": "ctx", "answer": "It is alpha. [1]", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": null, "budget": 12, "mode": "all_grounded", "expected": {"verdict": "grounded", "confidence": 0.95, "decision_ms": 4, "calls": 1, "checked_claims": 1, "total_claims": 1, "fully_checked": true, "checks": [{"start": 0, "end": 16, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}]}}, {"name": "keyword_mix", "question": "What?", "context": "", "answer": "Alpha says needle [1]。BAD claim [2]。Partial thought。Insufficient words。", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": "needle graph", "budget": 12, "mode": "keyword", "expected": {"verdict": "ungrounded", "confidence": 0.8333, "decision_ms": 6.0, "calls": 4, "checked_claims": 4, "total_claims": 4, "fully_checked": true, "checks": [{"start": 0, "end": 22, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.8333}, {"start": 22, "end": 36, "citations": ["2"], "verdict": "ungrounded", "evidence": [{"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.8333}, {"start": 36, "end": 52, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}, {"ref": "G", "id": null, "source": "graph", "start": 0, "end": 12}], "confidence": 0.8333}, {"start": 52, "end": 71, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}, {"ref": "G", "id": null, "source": "graph", "start": 0, "end": 12}], "confidence": 0.8333}]}}, {"name": "graph_only_citations", "question": "What?", "context": "ctx wrong", "answer": "Fact [G]。Spaced [ g ]。[3]", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": "needle graph", "budget": 12, "mode": "all_grounded", "expected": {"verdict": "partial", "confidence": 0.95, "decision_ms": 4, "calls": 1, "checked_claims": 1, "total_claims": 2, "fully_checked": false, "checks": [{"start": 0, "end": 9, "citations": ["G"], "verdict": "grounded", "evidence": [{"ref": "G", "id": null, "source": "graph", "start": 0, "end": 12}], "confidence": 0.95}, {"start": 9, "end": 25, "citations": ["G", "3"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "missing_evidence"}]}}, {"name": "budget_cutoff", "question": "Q", "context": "", "answer": "A [1]. B [1]. C [1]. D [1].", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": null, "budget": 2, "mode": "all_grounded", "expected": {"verdict": "partial", "confidence": 0.95, "decision_ms": 8, "calls": 2, "checked_claims": 2, "total_claims": 4, "fully_checked": false, "checks": [{"start": 0, "end": 6, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 6, "end": 13, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 13, "end": 20, "citations": ["1"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "budget"}, {"start": 20, "end": 27, "citations": ["1"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "budget"}]}}, {"name": "fail_after_one", "question": "Q", "context": "", "answer": "First [1]. Second [1]. Third [1].", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": null, "budget": 12, "mode": "fail_after_1", "expected": {"verdict": "partial", "confidence": 0.5, "decision_ms": 2, "calls": 2, "checked_claims": 1, "total_claims": 3, "fully_checked": false, "checks": [{"start": 0, "end": 10, "citations": ["1"], "verdict": "partial", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.5}, {"start": 10, "end": 22, "citations": ["1"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "service_error"}, {"start": 22, "end": 33, "citations": ["1"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "service_error"}]}}, {"name": "uncited_all_sources", "question": "Q", "context": "", "answer": "No citations here.", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": "graph needle", "budget": 12, "mode": "keyword", "expected": {"verdict": "grounded", "confidence": 0.8333, "decision_ms": 1.5, "calls": 1, "checked_claims": 1, "total_claims": 1, "fully_checked": true, "checks": [{"start": 0, "end": 18, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}, {"ref": "G", "id": null, "source": "graph", "start": 0, "end": 12}], "confidence": 0.8333}]}}, {"name": "uncited_only_graph", "question": "Q", "context": "", "answer": "Only graph claim.", "docs": null, "graph": "needle graph", "budget": 12, "mode": "keyword", "expected": {"verdict": "grounded", "confidence": 0.8333, "decision_ms": 1.5, "calls": 1, "checked_claims": 1, "total_claims": 1, "fully_checked": true, "checks": [{"start": 0, "end": 17, "citations": [], "verdict": "grounded", "evidence": [{"ref": "G", "id": null, "source": "graph", "start": 0, "end": 12}], "confidence": 0.8333}]}}, {"name": "fallback_context", "question": "Q", "context": "needle in context", "answer": "Plain answer.", "docs": null, "graph": null, "budget": 12, "mode": "keyword", "expected": {"verdict": "grounded", "confidence": 0.8333, "decision_ms": 1.5, "calls": 1, "checked_claims": 1, "total_claims": 1, "fully_checked": true, "checks": [{"start": 0, "end": 13, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": null, "source": null, "start": 0, "end": 17}], "confidence": 0.8333}]}}, {"name": "long_passage_3_windows", "question": "Q", "context": "", "answer": "Short claim [1].", "docs": [{"text": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxneedleyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyyy", "doc_id": "long", "source": "L.txt"}], "graph": null, "budget": 12, "mode": "keyword", "expected": {"verdict": "grounded", "confidence": 0.8333, "decision_ms": 1.5, "calls": 1, "checked_claims": 1, "total_claims": 1, "fully_checked": true, "checks": [{"start": 0, "end": 16, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "long", "source": "L.txt", "start": 0, "end": 5000}], "confidence": 0.8333}]}}, {"name": "long_claim_subwindows", "question": "Q", "context": "", "answer": "part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part part [1]。", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": null, "budget": 12, "mode": "all_grounded", "expected": {"verdict": "grounded", "confidence": 0.95, "decision_ms": 16, "calls": 4, "checked_claims": 4, "total_claims": 4, "fully_checked": true, "checks": [{"start": 0, "end": 1500, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 1500, "end": 3000, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 3000, "end": 4500, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 4500, "end": 4504, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}]}}, {"name": "emoji_offsets", "question": "🚀 什么问题？", "context": "", "answer": "🚀🚀 开始 [1]。结尾 😀 [G]！", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": "needle", "budget": 12, "mode": "all_grounded", "expected": {"verdict": "grounded", "confidence": 0.95, "decision_ms": 8, "calls": 2, "checked_claims": 2, "total_claims": 2, "fully_checked": true, "checks": [{"start": 0, "end": 10, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 10, "end": 19, "citations": ["G"], "verdict": "grounded", "evidence": [{"ref": "G", "id": null, "source": "graph", "start": 0, "end": 6}], "confidence": 0.95}]}}, {"name": "punctuation_mix", "question": "Q", "context": "", "answer": "One? Two! Three．Four. Five. Six\nSeven\n\nEight", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": null, "budget": 12, "mode": "all_grounded", "expected": {"verdict": "grounded", "confidence": 0.95, "decision_ms": 28, "calls": 7, "checked_claims": 7, "total_claims": 7, "fully_checked": true, "checks": [{"start": 0, "end": 4, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}, {"start": 4, "end": 9, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}, {"start": 9, "end": 21, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}, {"start": 21, "end": 27, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}, {"start": 27, "end": 32, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}, {"start": 32, "end": 39, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}, {"start": 39, "end": 44, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.95}]}}, {"name": "crlf_and_tabs", "question": "Q", "context": "", "answer": "A\t[ 1 ]\r\nB [G]\t 。 \n\nC [01]", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": "g", "budget": 12, "mode": "all_grounded", "expected": {"verdict": "partial", "confidence": 0.95, "decision_ms": 8, "calls": 2, "checked_claims": 2, "total_claims": 3, "fully_checked": false, "checks": [{"start": 0, "end": 9, "citations": ["1"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}], "confidence": 0.95}, {"start": 9, "end": 17, "citations": ["G"], "verdict": "grounded", "evidence": [{"ref": "G", "id": null, "source": "graph", "start": 0, "end": 1}], "confidence": 0.95}, {"start": 20, "end": 26, "citations": ["01"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "missing_evidence"}]}}, {"name": "duplicate_and_zero_refs", "question": "Q", "context": "", "answer": "[0] [1] [1] [01] mixed [2][3]。", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": null, "budget": 12, "mode": "all_grounded", "expected": {"verdict": "insufficient", "confidence": 0.0, "decision_ms": 0, "calls": 0, "checked_claims": 0, "total_claims": 1, "fully_checked": false, "checks": [{"start": 0, "end": 30, "citations": ["0", "1", "01", "2", "3"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "missing_evidence"}]}}, {"name": "partial_first_mode", "question": "Q", "context": "", "answer": "C1 [1]。[2] C2 [3]。C3 uncited。", "docs": [{"text": "alpha needle fact", "doc_id": "d1", "source": "a.txt"}, {"text": "beta info only", "id": "d2", "source": "b.txt"}, {"text": "", "doc_id": "empty", "source": "c.txt"}], "graph": "graph", "budget": 12, "mode": "partial_first", "expected": {"verdict": "partial", "confidence": 0.7, "decision_ms": 0, "calls": 2, "checked_claims": 2, "total_claims": 3, "fully_checked": false, "checks": [{"start": 0, "end": 10, "citations": ["1", "2"], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}], "confidence": 0.7}, {"start": 10, "end": 18, "citations": ["3"], "verdict": "unknown", "evidence": [], "confidence": null, "reason": "missing_evidence"}, {"start": 18, "end": 29, "citations": [], "verdict": "grounded", "evidence": [{"ref": "1", "id": "d1", "source": "a.txt", "start": 0, "end": 17}, {"ref": "2", "id": "d2", "source": "b.txt", "start": 0, "end": 14}, {"ref": "G", "id": null, "source": "graph", "start": 0, "end": 5}], "confidence": 0.7}]}}]"####;
    let cases: Value = serde_json::from_str(raw).unwrap();
    for case in cases.as_array().unwrap() {
        let docs_value = case["docs"].clone();
        // Python `sources` dict also stores `doc.get("doc_id") or doc.get("id")` and `source.get("source")`;
        // when doc_id was empty/missing we must use the doc's doc_id/id choice.
        let docs_exact: Option<Vec<FusedDoc>> = if docs_value.is_null() {
            None
        } else {
            Some(
                docs_value
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|d| {
                        let doc_id_or_id = d["doc_id"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .or_else(|| d["id"].as_str().filter(|s| !s.is_empty()));
                        FusedDoc {
                            id: doc_id_or_id.map(str::to_string).unwrap_or_default(),
                            text: d["text"].as_str().unwrap_or("").to_string(),
                            source: d["source"].as_str().map(str::to_string),
                            distance: None,
                            question_distance: None,
                            bm25_score: None,
                            rrf_score: 0.01,
                            rerank_score: None,
                            matched_via: Vec::new(),
                        }
                    })
                    .collect(),
            )
        };
        let mode = case["mode"].as_str().unwrap().to_string();
        let calls_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls_c = calls_count.clone();
        let decide: Arc<DecideFn<'_>> = Arc::new(move |state: &str, _q: Value| {
            let mode = mode.clone();
            let n = calls_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            let state_owned = state.to_string();
            Box::pin(async move {
                match mode.as_str() {
                    "all_grounded" => Some(json!({"answers": {"groundedness": {"choice": "grounded", "confidence": 0.95}}, "ms": 4})),
                    "keyword" => {
                        let ev = state_owned.split("Generated Answer:\n").next().unwrap_or("");
                        let ans = state_owned.split("Generated Answer:\n").nth(1).unwrap_or("");
                        let ch = if ans.contains("BAD") {
                            "ungrounded"
                        } else if ans.contains("PARTIAL") {
                            "partial"
                        } else if ans.contains("INSUF") {
                            "insufficient"
                        } else if ev.contains("needle") {
                            "grounded"
                        } else {
                            "insufficient"
                        };
                        Some(json!({"answers": {"groundedness": {"choice": ch, "confidence": 0.83333}}, "ms": 1.5}))
                    }
                    "fail_after_1" => {
                        if n > 1 {
                            None
                        } else {
                            Some(json!({"answers": {"groundedness": {"choice": "partial", "confidence": 0.5}}, "ms": 2}))
                        }
                    }
                    "partial_first" => {
                        let ev = state_owned.split("Generated Answer:\n").next().unwrap_or("");
                        let ch = if ev.contains("needle") {
                            "grounded"
                        } else if state_owned.chars().count() % 2 == 0 {
                            "partial"
                        } else {
                            "insufficient"
                        };
                        Some(json!({"answers": {"groundedness": {"choice": ch, "confidence": 0.7}}, "ms": 0}))
                    }
                    other => panic!("unknown mode {other}"),
                }
            })
        });

        let report = verify_with(
            case["question"].as_str().unwrap(),
            case["context"].as_str().unwrap(),
            case["answer"].as_str().unwrap(),
            docs_exact.as_deref(),
            case["graph"].as_str(),
            case["budget"].as_u64().unwrap() as usize,
            decide,
        )
        .await;
        let got = serde_json::to_value(&report).unwrap();
        assert!(
            json_numbers_eq(&got, &case["expected"]),
            "scenario {} mismatch\nGOT: {}\nEXP: {}",
            case["name"].as_str().unwrap(),
            serde_json::to_string_pretty(&got).unwrap(),
            serde_json::to_string_pretty(&case["expected"]).unwrap()
        );
    }
}

#[tokio::test]
async fn rerank_global_top_k_batches_and_whole_query_fallback() {
    // Mirror of Python tests/test_query_routing.py:138 test_rerank_global_top_k_and_whole_query_fallback
    // (RERANK_BATCH_SIZE=3, 8 candidates, top_k=4 -> batch sizes [3,3,2], global order 7,6,5,4).
    let app = TestApp::start(Options {
        rerank: true,
        ..Options::default()
    })
    .await;
    let (user, token) = app.register("alice").await;
    let tenant = TestApp::tenant_of(&user);
    let ids: Vec<String> = (0..8).map(|i| format!("d{i}")).collect();
    let texts: Vec<String> = (0..8).map(|i| i.to_string()).collect();
    let pairs: Vec<(&str, &str)> = ids.iter().zip(texts.iter()).map(|(a, b)| (a.as_str(), b.as_str())).collect();
    app.seed_chunks(&tenant, &pairs);
    let points: Vec<(f64, Value)> = (0..8)
        .map(|i| (1.0 - i as f64 * 0.05, doc_payload(&tenant, &format!("d{i}"), &i.to_string())))
        .collect();
    app.mock.always("qdrant.documents.search", qdrant_points(&points));

    // Set RERANK_BATCH_SIZE via process env scoped to this test? Config reads from `state.config`,
    // while our `rerank_batch_size()` reads env at call time. Use a local mutex guard on env.
    let _guard = ENV_MUTEX.lock().await;
    std::env::set_var("RERANK_BATCH_SIZE", "3");

    app.mock.always("rerank", Reply::dynamic(|req: &common::Recorded| {
        let docs = req.body["documents"].as_array().unwrap();
        // Reversed: highest text value first, as in the Python test (`int(text)/10`).
        let mut items: Vec<Value> = docs
            .iter()
            .enumerate()
            .rev()
            .map(|(i, text)| {
                let v = text.as_str().unwrap().parse::<f64>().unwrap() / 10.0;
                json!({ "index": i, "relevance_score": v })
            })
            .collect();
        items.truncate(req.body["top_n"].as_u64().unwrap_or(1) as usize);
        Reply::ok(json!({ "results": items }))
    }));

    let body = json!({ "question": "q", "use_rerank": true, "top_k": 4 });
    let (status, r) = app.post("/api/query", Some(&token), body.clone()).await;
    assert_eq!(status, StatusCode::OK, "{r}");
    assert_eq!(doc_ids(&r), vec!["d7", "d6", "d5", "d4"]);
    assert_eq!(r["routing_decision"]["rerank_status"], "applied");

    let batch_sizes: Vec<u64> = app
        .mock
        .requests("rerank")
        .iter()
        .map(|req| req.body["documents"].as_array().unwrap().len() as u64)
        .collect();
    assert_eq!(batch_sizes, vec![3, 3, 2]);

    // Now fail a batch that contains document "3": entire rerank falls back to RRF docs[:4] with rerank_status="fallback".
    app.mock.always("rerank", Reply::dynamic(|req: &common::Recorded| {
        let docs: Vec<&str> = req.body["documents"].as_array().unwrap().iter().filter_map(|v| v.as_str()).collect();
        if docs.contains(&"3") {
            return Reply::json(500, json!({ "error": "unavailable" }));
        }
        Reply::ok(json!({ "results": docs.iter().enumerate().map(|(i, _)| json!({"index": i, "relevance_score": 0.5})).collect::<Vec<_>>() }))
    }));
    let (status, r2) = app.post("/api/query", Some(&token), body).await;
    assert_eq!(status, StatusCode::OK, "{r2}");
    assert_eq!(doc_ids(&r2), vec!["d0", "d1", "d2", "d3"]);
    assert!(r2["source_documents"].as_array().unwrap().iter().all(|d| d["rerank_score"].is_null()));
    assert_eq!(r2["routing_decision"]["rerank_status"], "fallback");

    std::env::remove_var("RERANK_BATCH_SIZE");
}

static ENV_MUTEX: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

use common::doc_ids;

