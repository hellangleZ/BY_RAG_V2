//! PR #2 parity tests: strict `#RRGGBB` ontology colors, safeColor in static/app.js,
//! per-tenant rate limits on expensive `/graph/*` routes, and graph chunk fan-out caps.

#![allow(dead_code)]

mod common;

use axum::http::StatusCode;
use byrag_rag::graph::ontology_prompt::{count_graph_chunks, GRAPH_CHUNK_OVERLAP};
use common::{neo4j_results, responses_reply, Options, Reply, TestApp};
use serde_json::{json, Value};

fn ontology_payload(color: Value) -> Value {
    json!({
        "name": "custom",
        "version": "1.0",
        "entity_types": [{"name": "Person", "label": "人物", "color": color}],
        "relation_types": [{"name": "KNOWS", "label": "认识"}],
    })
}

async fn start_graph_app() -> TestApp {
    TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await
}

fn mock_graph_build_llm(app: &TestApp) {
    app.mock.always(
        "llm.responses",
        responses_reply("{\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\"}],\"relations\":[]}"),
    );
}

// --- Finding 10: strict #RRGGBB colors + safeColor in served static/app.js ---------

#[tokio::test]
async fn ontology_rejects_non_hex_color() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = app.register("color_xss_user").await;

    for bad in [
        json!("\"><img src=x onerror=alert(document.domain)>"),
        json!("red"),
        json!("#fff"),
        json!("#38bdg8"),
        json!("38bdf8"),
        json!("#38bdf8ff"),
        json!("url(javascript:alert(1))"),
    ] {
        let (status, body) = app
            .send(
                "PUT",
                "/graph/ontology",
                Some(&token),
                Some(ontology_payload(bad.clone())),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad} -> {body:?}");
        let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        assert!(
            parsed["detail"]
                .as_str()
                .unwrap_or_default()
                .to_lowercase()
                .contains("color"),
            "{bad} -> {parsed}"
        );
    }

    // Nothing was persisted: the tenant still has the default ontology.
    let (status, ont) = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ont["name"], "general");
}

#[tokio::test]
async fn ontology_accepts_hex_color_and_serves_it_and_color_map() {
    let app = TestApp::start(Options::default()).await;
    let (tenant, token) = app.register("color_ok_user").await;
    let tenant = TestApp::tenant_of(&tenant);

    let (status, raw_saved) = app
        .send(
            "PUT",
            "/graph/ontology",
            Some(&token),
            Some(ontology_payload(json!("#A1b2C3"))),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{raw_saved:?}");
    let saved: Value = serde_json::from_slice(&raw_saved).unwrap();
    assert_eq!(saved["entity_types"][0]["color"], "#A1b2C3");

    let (_, fetched) = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(fetched["entity_types"][0]["color"], "#A1b2C3");

    let (status, data) = app.get("/graph/data", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        data["color_map"],
        json!({"Person": "#A1b2C3", "人物": "#A1b2C3"})
    );

    // Missing/null/empty/whitespace color defaults to #38bdf8.
    for default_color in [None, Some(json!(null)), Some(json!("")), Some(json!("   "))] {
        let mut entity = json!({"name": "Person"});
        if let Some(value) = &default_color {
            entity["color"] = value.clone();
        }
        let mut payload = ontology_payload(Value::Null);
        payload["entity_types"] = json!([entity]);
        let (status, raw_body) = app
            .send("PUT", "/graph/ontology", Some(&token), Some(payload))
            .await;
        assert_eq!(status, StatusCode::OK, "{raw_body:?}");
        let body: Value = serde_json::from_slice(&raw_body).unwrap();
        assert_eq!(body["entity_types"][0]["color"], "#38bdf8", "input {default_color:?}");
    }

    // A tampered file on disk with a non-hex color also falls back to `general` on GET.
    let path = app
        .state
        .config
        .tenant_data_root
        .join(&tenant)
        .join("ontology.json");
    std::fs::write(
        &path,
        ontology_payload(json!("expression(alert(1))")).to_string(),
    )
    .unwrap();
    let (status, loaded) = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(loaded["name"], "general");
}

#[tokio::test]
async fn graph_canvas_and_app_sanitize_colors() {
    let app = TestApp::start(Options::default()).await;

    let (status, bytes) = app.send("GET", "/static/app.js", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let source = String::from_utf8_lossy(&bytes);
    assert!(
        source.contains("function safeColor(") && source.contains("/^#[0-9a-fA-F]{6}$/"),
        "app.js must define strict #RRGGBB safeColor validation"
    );
    assert!(source.contains("colorMap[e.name] = safeColor(e.color);"), "app.js must wrap ontology colors in safeColor");
    assert!(source.contains("safeColor(colorMap[e.type])"), "app.js must wrap colorMap color in safeColor");
    for fragment in source.split("style=\"background:").skip(1) {
        let expr = fragment.split("</span>").next().unwrap_or(fragment);
        assert!(
            expr.starts_with("${safeColor("),
            "inline background style must use safeColor: {expr}"
        );
    }
    assert!(
        !source.contains("const color = colorMap[e.type] || \"#38bdf8\";"),
        "unsafe direct colorMap interpolation must not exist"
    );

    let (status, bytes) = app.send("GET", "/static/graph_canvas.js", None, None).await;
    assert_eq!(status, StatusCode::OK);
    let canvas = String::from_utf8_lossy(&bytes);
    assert!(
        canvas.contains("function safeColor(") && canvas.contains("/^#[0-9a-fA-F]{6}$/"),
        "graph_canvas.js must define strict #RRGGBB safeColor validation"
    );
    assert!(
        canvas.contains("color: safeColor(this.colorMap[raw.type])"),
        "graph_canvas.js must sanitize node colors from colorMap"
    );
}

// --- Finding 8: chunk fan-out cap and text bounds before LLM/Neo4j -----------------

#[tokio::test]
async fn graph_build_rejects_oversized_text() {
    let app = start_graph_app().await;
    let (_, token) = app.register("oversize_user").await;
    mock_graph_build_llm(&app);

    let (status, body) = app
        .post(
            "/graph/build",
            Some(&token),
            json!({"text": "a".repeat(200_001), "source": "s", "chunk_size": 4000}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert_eq!(app.mock.count("llm.responses"), 0);
}

#[tokio::test]
async fn graph_build_rejects_chunk_fanout() {
    let app = start_graph_app().await;
    let (_, token) = app.register("fanout_user").await;
    mock_graph_build_llm(&app);

    let (status, body) = app
        .post(
            "/graph/build",
            Some(&token),
            json!({"text": "word ".repeat(20_000), "source": "s", "chunk_size": 100}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
    assert!(
        body["detail"].as_str().unwrap_or_default().contains("exceeding the limit"),
        "{body}"
    );
    assert_eq!(
        app.mock.count("llm.responses"),
        0,
        "fan-out rejection must happen before any LLM call"
    );
    assert_eq!(
        app.mock.count("neo4j.upsert_entities"),
        0,
        "fan-out rejection must happen before any Neo4j write"
    );

    // Same on /graph/build-file.
    let boundary = "FANOUTBOUND";
    let text = "word ".repeat(20_000);
    let mut multipart_body = Vec::new();
    multipart_body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"chunk_size\"\r\n\r\n100\r\n").as_bytes());
    multipart_body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.txt\"\r\nContent-Type: text/plain\r\n\r\n").as_bytes());
    multipart_body.extend_from_slice(text.as_bytes());
    multipart_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let (status, raw) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((multipart_body, &format!("multipart/form-data; boundary={boundary}"))),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{}", String::from_utf8_lossy(&raw));
    let detail: Value = serde_json::from_slice(&raw).unwrap_or(Value::Null);
    assert!(
        detail["detail"].as_str().unwrap_or_default().contains("exceeding the limit"),
        "{detail}"
    );
    assert_eq!(app.mock.count("llm.responses"), 0);
}

#[tokio::test]
async fn graph_build_accepts_text_at_the_limit() {
    let app = start_graph_app().await;
    let (_, token) = app.register("atlimit_user").await;
    mock_graph_build_llm(&app);

    let (status, body) = app
        .post(
            "/graph/build",
            Some(&token),
            json!({"text": "a".repeat(200_000), "source": "s", "chunk_size": 4000}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "success");
    assert!(body["chunks_processed"].as_u64().unwrap_or(0) >= 1);
}

#[tokio::test]
async fn graph_chunk_count_uses_overlap_200_and_respects_max_graph_chunks() {
    assert_eq!(GRAPH_CHUNK_OVERLAP, 200);
    assert_eq!(count_graph_chunks(&"word ".repeat(20_000), 100), 1999);

    // MAX_GRAPH_CHUNKS (smaller than GRAPH_BUILD_MAX_CHUNKS) also caps fan-out.
    let mut pairs = std::collections::HashMap::new();
    pairs.insert("MAX_GRAPH_CHUNKS", "3");
    let config = byrag_rag::Config::from_lookup(|key| pairs.get(key).map(|v| (*v).to_string()));
    assert_eq!(config.graph.max_graph_chunks, 3);

    let app = start_graph_app().await;
    app.state.rate_limiter.set_disabled(true);
    mock_graph_build_llm(&app);
    let (_, token) = app.register("max_graph_chunks_env_user").await;

    // Build with default config: text yielding >3 but <=500 chunks (e.g. ~500 chars at chunk_size 100 with overlap 200 -> ~10 chunks) succeeds by default,
    // and is rejected when max_graph_chunks=3.
    let mid_text = "word ".repeat(200); // 1000 chars at chunk_size=100 overlap=50 -> 19 chunks
    assert_eq!(count_graph_chunks(&mid_text, 100), 19);
    let (status, body) = app
        .post("/graph/build", Some(&token), json!({"text": mid_text, "chunk_size": 100}))
        .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let dir = tempfile::tempdir().unwrap();
    let mut pairs: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    pairs.insert("BYRAG_AUTH_SECRET_KEY".into(), "mock-signing-secret".into());
    pairs.insert("AUTH_DB_PATH".into(), dir.path().join("a.db").to_string_lossy().into_owned());
    pairs.insert("TENANT_DATA_ROOT".into(), dir.path().join("td").to_string_lossy().into_owned());
    pairs.insert("BYRAG_BCRYPT_COST".into(), "4".into());
    pairs.insert("LLM_BASE_URL".into(), app.mock.url("/v1"));
    pairs.insert("LLM_MODEL".into(), "mock-model".into());
    pairs.insert("NEO4J_HTTP_URL".into(), app.mock.url("/neo4j/tx/commit"));
    pairs.insert("MAX_GRAPH_CHUNKS".into(), "3".into());
    let state = byrag_rag::AppState::new(byrag_rag::Config::from_lookup(|k| pairs.get(k).cloned())).unwrap();
    assert_eq!(state.config.graph.max_graph_chunks, 3);
    let router = byrag_rag::http::router(state.clone());
    let user = state.auth.register("mgc_user", "Passw0rd", Some("MGC")).unwrap();
    let tok = state.auth.issue_token(&user.username, &user.tenant_id).unwrap();

    let before = app.mock.count("llm.responses");
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/graph/build")
        .header("Authorization", format!("Bearer {tok}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(json!({"text": "word ".repeat(200), "chunk_size": 100}).to_string()))
        .unwrap();
    let resp = tower::ServiceExt::oneshot(router, req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.mock.count("llm.responses"), before);
}

// --- Finding 8: per-tenant rate limits on expensive graph routes ------------------

#[tokio::test]
async fn graph_build_rate_limited_per_tenant_not_per_ip() {
    let app = start_graph_app().await;
    app.state.rate_limiter.set_disabled(false);
    // Two distinct tenants sharing the same client/IP (in-process router).
    let user_a = app
        .state
        .auth
        .register("rl_tenant_a", "Passw0rd!", Some("tenant_rl_a"))
        .unwrap();
    let token_a = app
        .state
        .auth
        .issue_token(&user_a.username, &user_a.tenant_id)
        .unwrap();
    let user_b = app
        .state
        .auth
        .register("rl_tenant_b", "Passw0rd!", Some("tenant_rl_b"))
        .unwrap();
    let token_b = app
        .state
        .auth
        .issue_token(&user_b.username, &user_b.tenant_id)
        .unwrap();
    mock_graph_build_llm(&app);

    let body = json!({"text": "hello world", "source": "s", "chunk_size": 4000});
    let mut statuses_a = Vec::new();
    for _ in 0..12 {
        let (status, _) = app
            .post("/graph/build", Some(&token_a), body.clone())
            .await;
        statuses_a.push(status.as_u16());
    }
    assert_eq!(
        statuses_a,
        vec![200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 429, 429],
        "tenant A must get [200]*10 then [429, 429]"
    );
    // Tenant B behind the same IP/client is unaffected.
    let (status_b, body_b) = app.post("/graph/build", Some(&token_b), body).await;
    assert_eq!(status_b, StatusCode::OK, "{body_b}");

    // 422 validation errors never consume rate-limit quota.
    let app2 = start_graph_app().await;
    app2.state.rate_limiter.set_disabled(false);
    let (_, token_c) = app2.register("rl_tenant_c").await;
    for _ in 0..25 {
        let (status, _) = app2
            .post(
                "/graph/build",
                Some(&token_c),
                json!({"text": "a".repeat(200_001), "source": "s", "chunk_size": 4000}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
    mock_graph_build_llm(&app2);
    let valid = json!({"text": "hello world", "source": "s", "chunk_size": 4000});
    for i in 0..10 {
        let (status, b) = app2.post("/graph/build", Some(&token_c), valid.clone()).await;
        assert_eq!(status, StatusCode::OK, "call {i}: {b}");
    }
    let (status, _) = app2.post("/graph/build", Some(&token_c), valid).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);

    // Explicit disable switch turns per-tenant limits off.
    app2.state.rate_limiter.set_disabled(true);
    for _ in 0..15 {
        let (status, _) = app2
            .post("/graph/build", Some(&token_c), json!({"text": "hi"}))
            .await;
        assert_eq!(status, StatusCode::OK);
    }
}

#[tokio::test]
async fn expensive_graph_routes_match_pr2_limits_per_tenant() {
    let app = start_graph_app().await;
    app.state.rate_limiter.set_disabled(false);
    app.mock.always(
        "llm.responses",
        responses_reply("{\"name\":\"ok\",\"entity_types\":[{\"name\":\"P\"}],\"relation_types\":[{\"name\":\"R\"}],\"entities\":[],\"relations\":[]}"),
    );
    app.mock.always("neo4j.search", neo4j_results(&[]));
    app.mock.always(
        "neo4j.stats",
        neo4j_results(&[(&["deleted_entities"], vec![vec![json!(1)]])]),
    );
    app.mock.always(
        "neo4j.search",
        Reply::dynamic(|request| {
            let stmts = request.body["statements"].as_array().cloned().unwrap_or_default();
            let results: Vec<Value> = stmts
                .iter()
                .map(|stmt| {
                    let cypher = stmt["statement"].as_str().unwrap_or_default();
                    if cypher.contains("AS s_name") {
                        json!({"columns": ["s_name", "m_name"], "data": [{"row": ["Alice", "Alicia"]}]})
                    } else if cypher.contains("count(*) AS cnt") {
                        json!({"columns": ["cnt"], "data": [{"row": [2]}]})
                    } else if cypher.contains("target_name") {
                        json!({"columns": ["c"], "data": [{"row": [0]}]})
                    } else {
                        json!({"columns": [], "data": []})
                    }
                })
                .collect();
            Reply::ok(json!({"results": results, "errors": []}))
        }),
    );

    let (_, token_a) = app.register("exp_rl_a").await;
    let (_, token_b) = app.register("exp_rl_b").await;

    // PUT /graph/ontology -> 30/min
    let put_body = json!({"entity_types": [{"name": "P"}], "relation_types": [{"name": "R"}]});
    for i in 0..30 {
        let (s, _) = app
            .send("PUT", "/graph/ontology", Some(&token_a), Some(put_body.clone()))
            .await;
        assert_eq!(s, StatusCode::OK, "PUT ontology #{i}");
    }
    assert_eq!(
        app.send("PUT", "/graph/ontology", Some(&token_a), Some(put_body.clone()))
            .await
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    // Invalid ontology still 422 even when rate-limited (422 validation first).
    assert_eq!(
        app.send(
            "PUT",
            "/graph/ontology",
            Some(&token_a),
            Some(json!({"entity_types": [{"name": "P", "color": "bad"}], "relation_types": [{"name": "R"}]})),
        )
        .await
        .0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        app.send("PUT", "/graph/ontology", Some(&token_b), Some(put_body))
            .await
            .0,
        StatusCode::OK,
        "tenant B unaffected on PUT ontology"
    );

    // POST /graph/ontology/suggest -> 10/min
    let sug = json!({"sample_text": "阿司匹林用于治疗头痛，布洛芬也是常见止痛药。"});
    let mut codes = Vec::new();
    for _ in 0..11 {
        codes.push(app.post("/graph/ontology/suggest", Some(&token_a), sug.clone()).await.0.as_u16());
    }
    assert_eq!(&codes[..], &[200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 429]);
    assert_eq!(
        app.post("/graph/ontology/suggest", Some(&token_b), sug)
            .await
            .0,
        StatusCode::OK
    );

    // GET /graph/dedup/candidates -> 10/min
    let mut codes = Vec::new();
    for _ in 0..11 {
        codes.push(app.get("/graph/dedup/candidates", Some(&token_a)).await.0.as_u16());
    }
    assert_eq!(&codes[..], &[200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 429]);
    assert_eq!(
        app.get("/graph/dedup/candidates", Some(&token_b)).await.0,
        StatusCode::OK
    );

    // POST /graph/dedup/confirm -> 20/min
    let confirm = json!({"entity1": {"name": "A"}, "entity2": {"name": "B"}});
    let mut codes = Vec::new();
    for _ in 0..21 {
        codes.push(app.post("/graph/dedup/confirm", Some(&token_a), confirm.clone()).await.0.as_u16());
    }
    assert_eq!(codes.iter().filter(|&&c| c == 200).count(), 20, "{codes:?}");
    assert_eq!(codes.last(), Some(&429));
    assert_eq!(
        app.post("/graph/dedup/confirm", Some(&token_b), confirm)
            .await
            .0,
        StatusCode::OK
    );

    // POST /graph/dedup/merge -> 20/min
    let merge = json!({"surviving_name": "Alice", "merged_name": "Alicia"});
    let mut codes = Vec::new();
    for _ in 0..21 {
        codes.push(app.post("/graph/dedup/merge", Some(&token_a), merge.clone()).await.0.as_u16());
    }
    assert_eq!(codes.iter().filter(|&&c| c == 200).count(), 20, "{codes:?}");
    assert_eq!(codes.last(), Some(&429));
    assert_eq!(
        app.post("/graph/dedup/merge", Some(&token_b), merge).await.0,
        StatusCode::OK
    );

    // POST /graph/migrate-legacy -> 5/min
    let mig = json!({});
    let mut codes = Vec::new();
    for _ in 0..6 {
        codes.push(app.post("/graph/migrate-legacy", Some(&token_a), mig.clone()).await.0.as_u16());
    }
    assert_eq!(&codes[..], &[200, 200, 200, 200, 200, 429]);
    assert_eq!(
        app.post("/graph/migrate-legacy", Some(&token_b), mig).await.0,
        StatusCode::OK
    );

    // DELETE /graph/documents/{source} -> 30/min (shares scope with DELETE /graph/documents).
    let mut codes = Vec::new();
    for i in 0..30 {
        codes.push(
            app.send(
                "DELETE",
                &format!("/graph/documents/src{i}.txt"),
                Some(&token_a),
                None,
            )
            .await
            .0
            .as_u16(),
        );
    }
    assert!(codes.iter().all(|&c| c == 200), "{codes:?}");
    assert_eq!(
        app.send("DELETE", "/graph/documents/src31.txt", Some(&token_a), None)
            .await
            .0,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        app.send("DELETE", "/graph/documents/src.txt", Some(&token_b), None)
            .await
            .0,
        StatusCode::OK
    );

    // DELETE /graph -> 10/min
    let mut codes = Vec::new();
    for _ in 0..11 {
        codes.push(
            app.send("DELETE", "/graph", Some(&token_a), None)
                .await
                .0
                .as_u16(),
        );
    }
    assert_eq!(&codes[..], &[200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 429]);
    assert_eq!(
        app.send("DELETE", "/graph", Some(&token_b), None).await.0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn graph_build_file_is_rate_limited_per_tenant() {
    let app = start_graph_app().await;
    app.state.rate_limiter.set_disabled(false);
    mock_graph_build_llm(&app);
    let (_, token_a) = app.register("bf_rl_a").await;
    let (_, token_b) = app.register("bf_rl_b").await;

    let multipart = |name: &str| {
        let boundary = "BFRATEBOUND";
        let mut body = Vec::new();
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: text/plain\r\n\r\nhello world\r\n--{boundary}--\r\n").as_bytes());
        (body, format!("multipart/form-data; boundary={boundary}"))
    };

    let mut codes = Vec::new();
    for i in 0..12 {
        let (b, ct) = multipart(&format!("f{i}.txt"));
        let (s, _) = app
            .send_raw("POST", "/graph/build-file", Some(&token_a), Some((b, &ct)))
            .await;
        codes.push(s.as_u16());
    }
    assert_eq!(
        codes,
        vec![200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 429, 429],
        "{codes:?}"
    );
    let (b, ct) = multipart("b.txt");
    assert_eq!(
        app.send_raw("POST", "/graph/build-file", Some(&token_b), Some((b, &ct)))
            .await
            .0,
        StatusCode::OK
    );
}

#[tokio::test]
async fn jobs_graph_build_rate_limited_per_tenant_10_per_min_like_pr2() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (_, tok_a) = app.register("rate_a").await;
    let (_, tok_b) = app.register("rate_b").await;
    let body = json!({"text": "简短的实体抽取测试文本。", "source": "s", "chunk_size": 4000});

    // First 10 requests pass rate limit (202; LLM failure inside background job does not change submit status).
    for i in 0..10 {
        let (st, resp) = app.post("/api/jobs/graph-build", Some(&tok_a), body.clone()).await;
        assert_eq!(st, StatusCode::ACCEPTED, "request {i} expected 202: {resp}");
    }
    for i in 10..12 {
        let (st, resp) = app.post("/api/jobs/graph-build", Some(&tok_a), body.clone()).await;
        assert_eq!(st, StatusCode::TOO_MANY_REQUESTS, "request {i} expected 429: {resp}");
    }
    // Different tenant is not affected.
    let (st_b, resp_b) = app.post("/api/jobs/graph-build", Some(&tok_b), body).await;
    assert_eq!(st_b, StatusCode::ACCEPTED, "different tenant must not be throttled: {resp_b}");
}
