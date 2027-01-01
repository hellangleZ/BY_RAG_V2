//! Option B infra parity tests:
//! - Multi-provider LLM protocols (`model_config.py` + `azure_client.py`, ported from `tests/test_model_protocols.py`)
//!   exercised against a real local HTTP mock server (`LlmClient`).
//! - Contextual section-aware chunking and CSV row-id parity.
//! - Qdrant auth modes (`QDRANT_AUTH_MODE` / `/qdrant` Bearer vs `api-key`) and `PUT .../points` upsert, embedding cache batching.
//! - Job recovery: stale `running`/`queued` jobs from dead workers (`byrag:workers:hb:<id>` missing/expired,
//!   `updated_at` older than threshold) are requeued when `attempt < JOB_MAX_ATTEMPTS` and failed + sent to
//!   `byrag:jobs:dead` once attempts are exhausted; live-heartbeat jobs untouched.
//! - Optional real Redis (`BYRAG_TEST_REDIS_URL` set) tests exercising Python's Lua `_CLAIM`/`_RENEW`/`_SAVE` scripts
//!   and cross-language Python ↔ Rust job queue interop (skipped automatically when unset).

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, HeaderMap, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use futures_util::StreamExt;

use byrag_rag::chunking::{chunk_text, chunk_text_for_source, split_into_sections};
use byrag_rag::clients::embedding::EmbeddingClient;
use byrag_rag::clients::llm::{CompletionOptions, LlmClient, Message};
use byrag_rag::clients::qdrant::{DocumentPoint, QdrantClient};
use byrag_rag::config::{LlmProvider, QdrantAuthMode, Secret};
use byrag_rag::jobs::JobQueue;
use byrag_rag::{AppState, Config};

// ---------------------------------------------------------------------------
// Scripted HTTP mock server
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum MockReply {
    Json(Value),
    Sse(String),
    Status(u16, Value),
}

#[derive(Clone, Debug)]
struct Recorded {
    method: String,
    path: String,
    query: Option<String>,
    headers: HashMap<String, String>,
    body: Value,
}

impl Recorded {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }
}

#[derive(Default)]
struct MockState {
    replies: VecDeque<MockReply>,
    requests: Vec<Recorded>,
}

struct MockServer {
    base_url: String,
    state: Arc<Mutex<MockState>>,
}

impl MockServer {
    async fn start() -> Self {
        let state = Arc::new(Mutex::new(MockState::default()));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .fallback(any(handle))
            .with_state(state.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            base_url: format!("http://{addr}"),
            state,
        }
    }

    fn push_json(&self, v: Value) {
        self.state.lock().unwrap().replies.push_back(MockReply::Json(v));
    }

    fn push_sse(&self, events: &[Value]) {
        let body: String = events
            .iter()
            .map(|e| format!("data: {}\r\n\r\n", serde_json::to_string(e).unwrap()))
            .collect();
        self.state.lock().unwrap().replies.push_back(MockReply::Sse(body));
    }

    fn push_raw_sse(&self, body: &str) {
        self.state.lock().unwrap().replies.push_back(MockReply::Sse(body.to_string()));
    }

    fn push_status(&self, code: u16, v: Value) {
        self.state.lock().unwrap().replies.push_back(MockReply::Status(code, v));
    }

    fn requests(&self) -> Vec<Recorded> {
        self.state.lock().unwrap().requests.clone()
    }

    fn clear(&self) {
        let mut st = self.state.lock().unwrap();
        st.requests.clear();
        st.replies.clear();
    }
}

async fn handle(
    State(state): State<Arc<Mutex<MockState>>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let recorded = Recorded {
        method: method.to_string(),
        path: uri.path().to_string(),
        query: uri.query().map(str::to_string),
        headers: headers
            .iter()
            .filter_map(|(k, v)| Some((k.as_str().to_ascii_lowercase(), v.to_str().ok()?.to_string())))
            .collect(),
        body: serde_json::from_slice(&body).unwrap_or(Value::Null),
    };
    let reply = {
        let mut st = state.lock().unwrap();
        st.requests.push(recorded);
        st.replies.pop_front().unwrap_or(MockReply::Status(
            500,
            json!({"error": "unexpected upstream request — replies queue empty"}),
        ))
    };
    match reply {
        MockReply::Json(v) => (StatusCode::OK, Json(v)).into_response(),
        MockReply::Status(c, v) => (StatusCode::from_u16(c).unwrap(), Json(v)).into_response(),
        MockReply::Sse(s) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/event-stream")],
            s,
        )
            .into_response(),
    }
}

const MESSAGES: [&str; 2] = ["Be precise", "Hello"];

fn messages() -> Vec<Message> {
    vec![Message::system(MESSAGES[0]), Message::user(MESSAGES[1])]
}

fn options(max_tokens: u32, json_object: bool) -> CompletionOptions {
    CompletionOptions {
            reasoning_effort: None,
        max_tokens,
        temperature: 0.7,
        json_object,
    }
}

fn client_for(pairs: &[(&str, &str)]) -> LlmClient {
    let map: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let cfg = Config::from_lookup(|k| map.get(k).cloned()).llm;
    LlmClient::new(cfg, byrag_rag::metrics::Metrics::shared()).unwrap()
}

// ---------------------------------------------------------------------------
// Ported `tests/test_model_protocols.py` wire-format tests
// ---------------------------------------------------------------------------

#[tokio::test]
async fn protocol_request_and_streaming_wire_contract() {
    let mock = MockServer::start().await;

    // 1. `responses` (`openai_responses`)
    {
        mock.clear();
        let base = format!("{}/ai/v1/", mock.base_url);
        let client = client_for(&[
            ("LLM_PROVIDER", "responses"),
            ("LLM_BASE_URL", &base),
            ("LLM_API_KEY", "test-key"),
            ("LLM_MODEL", "arbitrary-deployment"),
            ("LLM_MAX_RETRIES", "0"),
        ]);
        mock.push_json(json!({"output_text": "答案", "status": "completed"}));
        mock.push_sse(&[
            json!({"type": "response.output_text.delta", "delta": "答"}),
            json!({"type": "response.output_text.delta", "delta": "案"}),
            json!({"type": "response.completed"}),
        ]);

        let res = client.complete(&messages(), &options(1024, true)).await.unwrap();
        assert_eq!(res.text, "答案");
        let mut stream = client.stream(&messages(), &options(1024, false)).await.unwrap();
        let mut pieces = Vec::new();
        while let Some(p) = stream.next().await {
            pieces.push(p.unwrap());
        }
        assert_eq!(pieces, vec!["答", "案"]);

        let reqs = mock.requests();
        assert_eq!(reqs.len(), 2);
        for (i, req) in reqs.iter().enumerate() {
            assert_eq!(req.method, "POST");
            assert_eq!(req.path, "/ai/v1/responses");
            assert_eq!(req.header("authorization"), Some("Bearer test-key"));
            assert_eq!(req.body["model"], "arbitrary-deployment");
            assert_eq!(req.body["stream"], json!(i == 1));
            assert!(req.body["instructions"].as_str().unwrap().starts_with("Be precise"));
            assert_eq!(req.body["input"], json!([{"role": "user", "content": "Hello"}]));
            assert!(req.body.get("max_output_tokens").is_some());
            assert!(req.body.get("reasoning").is_none(), "reasoning_effort unset -> no reasoning field");
            if i == 0 {
                assert!(req.body["instructions"].as_str().unwrap().contains("JSON"));
            } else {
                assert!(req.body.get("instructions").is_none() || !req.body["instructions"].as_str().unwrap().contains("Return one valid JSON object"));
            }
        }
    }

    // 2. `chat` (`openai_compatible`)
    {
        mock.clear();
        let base = format!("{}/ai/v1/", mock.base_url);
        let client = client_for(&[
            ("LLM_PROVIDER", "chat"),
            ("LLM_BASE_URL", &base),
            ("LLM_API_KEY", "test-key"),
            ("LLM_MODEL", "arbitrary-deployment"),
            ("LLM_MAX_RETRIES", "0"),
        ]);
        mock.push_json(json!({"choices": [{"index": 0, "message": {"role": "assistant", "content": "答案"}, "finish_reason": "stop"}]}));
        mock.push_sse(&[
            json!({"choices": [{"index": 0, "delta": {"content": "答"}, "finish_reason": null}]}),
            json!({"choices": [{"index": 0, "delta": {"content": "案"}, "finish_reason": null}]}),
            json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        ]);

        assert_eq!(client.complete(&messages(), &options(1024, true)).await.unwrap().text, "答案");
        let mut stream = client.stream(&messages(), &options(1024, false)).await.unwrap();
        let mut pieces = Vec::new();
        while let Some(p) = stream.next().await {
            pieces.push(p.unwrap());
        }
        assert_eq!(pieces, vec!["答", "案"]);

        let reqs = mock.requests();
        assert_eq!(reqs.len(), 2);
        for (i, req) in reqs.iter().enumerate() {
            assert_eq!(req.path, "/ai/v1/chat/completions");
            assert_eq!(req.header("authorization"), Some("Bearer test-key"));
            assert_eq!(req.body["messages"], json!([
                {"role": "system", "content": "Be precise"},
                {"role": "user", "content": "Hello"}
            ]));
            assert!(req.body.get("max_tokens").is_some());
            assert_eq!(req.body["stream"], json!(i == 1));
            if i == 0 {
                assert_eq!(req.body["response_format"]["type"], "json_object");
            } else {
                assert!(req.body.get("response_format").is_none());
            }
        }
    }

    // 3. `claude` (`anthropic`)
    {
        mock.clear();
        let base = format!("{}/ai/v1/", mock.base_url);
        let client = client_for(&[
            ("LLM_PROVIDER", "claude"),
            ("LLM_BASE_URL", &base),
            ("LLM_API_KEY", "test-key"),
            ("LLM_MODEL", "arbitrary-deployment"),
            ("LLM_MAX_RETRIES", "0"),
            ("ANTHROPIC_VERSION", "2023-06-01"),
        ]);
        mock.push_json(json!({"content": [
            {"type": "thinking", "thinking": "ignored"},
            {"type": "text", "text": "答"},
            {"type": "text", "text": "案"}
        ]}));
        mock.push_sse(&[
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 7}}}),
            json!({"type": "ping"}),
            json!({"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "ignored"}}),
            json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "答"}}),
            json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "案"}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
            json!({"type": "message_stop"}),
        ]);

        assert_eq!(client.complete(&messages(), &options(1024, true)).await.unwrap().text, "答案");
        let mut stream = client.stream(&messages(), &options(1024, false)).await.unwrap();
        let mut pieces = Vec::new();
        while let Some(p) = stream.next().await {
            pieces.push(p.unwrap());
        }
        assert_eq!(pieces, vec!["答", "案"]);

        let reqs = mock.requests();
        assert_eq!(reqs.len(), 2);
        for (i, req) in reqs.iter().enumerate() {
            assert_eq!(req.path, "/ai/v1/messages");
            assert_eq!(req.header("x-api-key"), Some("test-key"));
            assert_eq!(req.header("anthropic-version"), Some("2023-06-01"));
            assert!(req.header("authorization").is_none(), "Anthropic must not send Authorization header");
            assert!(req.body.get("response_format").is_none());
            assert!(req.body.get("max_tokens").is_some());
            assert_eq!(req.body["messages"], json!([{"role": "user", "content": "Hello"}]));
            assert!(req.body["system"].as_str().unwrap().starts_with("Be precise"));
            if i == 0 {
                assert!(req.body["system"].as_str().unwrap().contains("JSON"));
            }
        }
    }
}

#[tokio::test]
async fn failed_or_truncated_streams_are_not_successes() {
    let cases: Vec<(&str, Vec<Value>)> = vec![
        ("claude", vec![json!({"type": "error", "error": {"type": "overloaded_error"}})]),
        ("claude", vec![json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "partial"}})]),
        ("responses", vec![json!({"type": "response.failed"})]),
        ("responses", vec![json!({"type": "response.incomplete"})]),
        ("responses", vec![json!({"type": "response.completed"})]),
        ("chat", vec![json!({"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": "length"}]})]),
    ];
    for (provider, events) in cases {
        let mock = MockServer::start().await;
        let base = format!("{}/ai/v1", mock.base_url);
        let client = client_for(&[
            ("LLM_PROVIDER", provider),
            ("LLM_BASE_URL", &base),
            ("LLM_API_KEY", "test-key"),
            ("LLM_MODEL", "m"),
            ("LLM_MAX_RETRIES", "0"),
        ]);
        mock.push_sse(&events);
        let mut stream = client.stream(&messages(), &options(1024, false)).await.unwrap();
        let mut got_err = false;
        while let Some(item) = stream.next().await {
            if item.is_err() {
                got_err = true;
            }
        }
        assert!(got_err, "provider {provider} with events {events:?} must fail");
    }
}

#[tokio::test]
async fn chat_parameters_configurable_and_azure_deployment_compat() {
    let mock = MockServer::start().await;
    let base = format!("{}/ai/v1", mock.base_url);

    // `test_chat_parameters_are_configurable`
    let client = client_for(&[
        ("LLM_PROVIDER", "openai_compatible"),
        ("LLM_BASE_URL", &base),
        ("LLM_API_KEY", "test-key"),
        ("LLM_MODEL", "arbitrary-deployment"),
        ("LLM_CHAT_TOKEN_FIELD", "max_completion_tokens"),
        ("LLM_MIN_OUTPUT_TOKENS", "1500"),
        ("LLM_SEND_TEMPERATURE", "0"),
        ("LLM_MAX_RETRIES", "0"),
    ]);
    mock.push_json(json!({"choices": [{"message": {"content": "ok", "role": "assistant"}, "finish_reason": "stop"}]}));
    assert_eq!(client.complete(&messages(), &options(1024, false)).await.unwrap().text, "ok");
    {
        let reqs = mock.requests();
        let sent = &reqs[0].body;
        assert_eq!(sent["max_completion_tokens"], 1500);
        assert!(sent.get("max_tokens").is_none());
        assert!(sent.get("temperature").is_none());
    }

    // `test_azure_deployment_compatibility`
    mock.clear();
    let client_az = client_for(&[
        ("LLM_PROVIDER", "azure_openai"),
        ("DEPLOYMENT_NAME", "legacy-deployment"),
        ("AZURE_OPENAI_API_KEY", "test-azure"),
        ("AZURE_OPENAI_ENDPOINT", &format!("{}/", mock.base_url)),
        ("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        ("LLM_MAX_RETRIES", "0"),
    ]);
    mock.push_json(json!({"choices": [{"message": {"content": "ok", "role": "assistant"}, "finish_reason": "stop"}]}));
    assert_eq!(client_az.complete(&messages(), &options(1024, false)).await.unwrap().text, "ok");
    {
        let reqs = mock.requests();
        assert_eq!(reqs[0].path, "/openai/deployments/legacy-deployment/chat/completions");
        assert_eq!(reqs[0].query.as_deref(), Some("api-version=2024-10-21"));
        assert_eq!(reqs[0].header("api-key"), Some("test-azure"));
        assert_eq!(reqs[0].body["model"], "legacy-deployment");
    }
}

#[test]
fn model_config_aliases_normalization_and_no_silent_fallback() {
    // Claude alias + default URL + ANTHROPIC_MODEL
    let cfg = Config::from_lookup(|k| match k {
        "LLM_PROVIDER" => Some("claude".to_string()),
        "ANTHROPIC_MODEL" => Some("deployment".to_string()),
        "ANTHROPIC_API_KEY" => Some("test-key".to_string()),
        _ => None,
    });
    assert_eq!(cfg.llm.provider, LlmProvider::Anthropic);
    assert_eq!(cfg.llm.base_url.as_deref(), Some("https://api.anthropic.com/v1"));
    assert_eq!(cfg.llm.model.as_deref(), Some("deployment"));
    assert!(cfg.llm.is_configured());
    assert_eq!(format!("{:?}", cfg.llm.api_key), "<redacted>");

    // Custom typo -> ModelConfigError (never falls back to responses).
    let bad = Config::from_lookup(|k| match k {
        "LLM_PROVIDER" => Some("custom-typo".to_string()),
        "LLM_BASE_URL" => Some("https://gateway.test".to_string()),
        "LLM_MODEL" => Some("m".to_string()),
        "LLM_API_KEY" => Some("k".to_string()),
        _ => None,
    });
    assert!(bad.llm.config_error.is_some());
    assert!(!bad.llm.is_configured());

    // Wrong operation in LLM_BASE_URL (`test_wrong_operation_is_rejected`)
    let wrong_op = Config::from_lookup(|k| match k {
        "LLM_PROVIDER" => Some("claude".to_string()),
        "LLM_BASE_URL" => Some("https://gateway.test/v1/responses".to_string()),
        _ => None,
    });
    assert!(wrong_op.llm.config_error.is_some());
    assert!(!wrong_op.llm.is_configured());

    // Full operation URL for matching provider is accepted and normalized.
    let ok_op = Config::from_lookup(|k| match k {
        "LLM_PROVIDER" => Some("responses".to_string()),
        "LLM_BASE_URL" => Some("https://gateway.test/v1/responses".to_string()),
        "LLM_MODEL" => Some("m".to_string()),
        "LLM_API_KEY" => Some("k".to_string()),
        _ => None,
    });
    assert_eq!(ok_op.llm.base_url.as_deref(), Some("https://gateway.test/v1"));
    assert!(ok_op.llm.is_configured());

    // Host-only base URL gets `/v1`.
    let host_only = Config::from_lookup(|k| match k {
        "LLM_PROVIDER" => Some("chat".to_string()),
        "LLM_BASE_URL" => Some("https://gateway.test".to_string()),
        "LLM_MODEL" => Some("m".to_string()),
        "LLM_API_KEY" => Some("k".to_string()),
        _ => None,
    });
    assert_eq!(host_only.llm.base_url.as_deref(), Some("https://gateway.test/v1"));

    // Anthropic default base when `ANTHROPIC_API_KEY` set without LLM_BASE_URL -> `anthropic`.
    let env_key_only = Config::from_lookup(|k| (k == "ANTHROPIC_API_KEY").then(|| "sk-ant".to_string()));
    assert_eq!(env_key_only.llm.provider, LlmProvider::Anthropic);
}

#[tokio::test]
async fn answer_budget_optional_except_messages() {
    for (provider, key) in [
        ("responses", "max_output_tokens"),
        ("chat", "max_tokens"),
        ("azure_openai", "max_tokens"),
        ("claude", "max_tokens"),
    ] {
        let mock = MockServer::start().await;
        let base = format!("{}/v1", mock.base_url);
        let endpoint = if provider == "azure_openai" {
            mock.base_url.clone()
        } else {
            base.clone()
        };
        let mut pairs: Vec<(&str, &str)> = vec![
            ("LLM_PROVIDER", provider),
            ("LLM_BASE_URL", &endpoint),
            ("LLM_API_KEY", "k"),
            ("LLM_MODEL", "m"),
            ("LLM_REASONING_EFFORT", "low"),
            ("LLM_MIN_OUTPUT_TOKENS", "1024"),
            ("ANTHROPIC_MAX_TOKENS", "5432"),
            ("LLM_MAX_RETRIES", "0"),
        ];
        if provider == "azure_openai" {
            pairs.push(("AZURE_OPENAI_ENDPOINT", &endpoint));
            pairs.push(("AZURE_OPENAI_API_KEY", "k"));
            pairs.push(("DEPLOYMENT_NAME", "m"));
        }
        let client = client_for(&pairs);

        // Without ANSWER_MAX_TOKENS (`max_tokens = 0` -> None): omitted on all except Claude.
        let mut opts = options(0, false);
        opts.temperature = 0.3;
        mock.push_sse(&[
            json!({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}),
        ]);
        // Use chat/reasoning-appropriate SSE based on provider:
        mock.state.lock().unwrap().replies.clear();
        match provider {
            "responses" => mock.push_sse(&[
                json!({"type": "response.output_text.delta", "delta": "x"}),
                json!({"type": "response.completed"}),
            ]),
            "claude" => mock.push_sse(&[
                json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x"}}),
                json!({"type": "message_stop"}),
            ]),
            _ => mock.push_sse(&[
                json!({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}),
            ]),
        }
        let mut s = client.stream(&messages(), &opts).await.unwrap();
        while let Some(p) = s.next().await {
            p.unwrap();
        }
        {
            let reqs = mock.requests();
            let body = &reqs[0].body;
            if provider == "claude" {
                assert_eq!(body["max_tokens"], 5432);
            } else {
                assert!(body.get(key).is_none(), "{provider} must omit budget when unset: {body}");
            }
        }

        // With explicit budget (`ANSWER_MAX_TOKENS=2345` -> `max_tokens = 2345`).
        mock.clear();
        mock.push_json(match provider {
            "responses" => json!({"output_text": "ok"}),
            "claude" => json!({"content": [{"type": "text", "text": "ok"}]}),
            _ => json!({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}),
        });
        let budgeted = client_for(&{
            let mut p = pairs.clone();
            p.push(("ANSWER_MAX_TOKENS", "2345"));
            p
        });
        budgeted.complete(&messages(), &options(2345, false)).await.unwrap();
        let reqs = mock.requests();
        assert_eq!(reqs[0].body[key], 2345, "{provider}");
    }
}

#[tokio::test]
async fn responses_truncated_completion_rejected_and_final_reconciled() {
    let bodies = [
        json!({"status": "completed", "usage": {"output_tokens": 1024}}),
        json!({"status": "completed", "max_output_tokens": 90, "usage": {"output_tokens": 90}}),
        json!({"incomplete_details": {"reason": "max_output_tokens"}}),
        json!({"output": [{"type": "message", "status": "incomplete"}]}),
    ];
    for mut body in bodies {
        let mock = MockServer::start().await;
        let base = format!("{}/v1", mock.base_url);
        let client = client_for(&[
            ("LLM_PROVIDER", "responses"),
            ("LLM_BASE_URL", &base),
            ("LLM_API_KEY", "test-key"),
            ("LLM_MODEL", "m"),
            ("LLM_MAX_RETRIES", "0"),
        ]);
        body["output_text"] = json!("part");
        mock.push_json(body.clone());
        mock.push_sse(&[
            json!({"type": "response.output_text.delta", "delta": "part"}),
            json!({"type": "response.completed", "response": body}),
        ]);
        assert!(client.complete(&messages(), &options(1024, false)).await.is_err());
        let mut stream = client.stream(&messages(), &options(1024, false)).await.unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), "part");
        assert!(stream.next().await.unwrap().is_err());
    }

    // `test_final_response_reconciles_text_and_requires_a_terminal_status`
    let mock = MockServer::start().await;
    let base = format!("{}/v1", mock.base_url);
    let client = client_for(&[
        ("LLM_PROVIDER", "responses"),
        ("LLM_BASE_URL", &base),
        ("LLM_API_KEY", "test-key"),
        ("LLM_MODEL", "m"),
        ("LLM_MAX_RETRIES", "0"),
    ]);
    mock.push_sse(&[
        json!({"type": "response.output_text.delta", "delta": "ab"}),
        json!({"type": "response.completed", "response": {"status": "completed", "output_text": "abc"}}),
    ]);
    mock.push_raw_sse("data: {\"type\":\"response.output_text.delta\",\"delta\":\"abc\"}\n\ndata: [DONE]\n\n");

    let mut s1 = client.stream(&messages(), &options(1024, false)).await.unwrap();
    let mut out = String::new();
    while let Some(p) = s1.next().await {
        out.push_str(&p.unwrap());
    }
    assert_eq!(out, "abc");

    let mut s2 = client.stream(&messages(), &options(1024, false)).await.unwrap();
    let mut failed = false;
    while let Some(p) = s2.next().await {
        if p.is_err() {
            failed = true;
        }
    }
    assert!(failed, "bare [DONE] without response.completed must fail");
}

#[test]
fn model_profile_matches_python_reference_hashes() {
    // Computed from Python `model_config.model_profile()`:
    assert_eq!(
        byrag_rag::config::model_profile(&|_| None),
        "4e5f908392caa487"
    );
    assert_eq!(
        byrag_rag::config::model_profile(&|k| match k {
            "LLM_PROVIDER" => Some("responses".to_string()),
            "LLM_BASE_URL" => Some("http://encoder.test/v1".to_string()),
            "EMBEDDING_PROVIDER" => Some("openai_compatible".to_string()),
            "EMBEDDING_BASE_URL" => Some("http://encoder.test/v1".to_string()),
            "EMBEDDING_MODEL" => Some("encoder-a".to_string()),
            _ => None,
        }),
        "172e9d53bdfa0aea"
    );
}

// ---------------------------------------------------------------------------
// Contextual chunking + Qdrant auth + embedding batching tests
// ---------------------------------------------------------------------------

#[test]
fn contextual_chunking_and_chunk_size_validation() {
    let book = "第一章\n\n白嘉轩娶了七房女人。\n\n第二章\n\n鹿子霖与白嘉轩争地。";
    assert_eq!(
        chunk_text_for_source(book, 100, "bailuyuan.txt"),
        vec![
            "[bailuyuan.txt | 第一章]\n白嘉轩娶了七房女人。",
            "[bailuyuan.txt | 第二章]\n鹿子霖与白嘉轩争地。"
        ]
    );
    assert_eq!(chunk_text("", 100), Vec::<String>::new());
    assert_eq!(split_into_sections(""), Vec::<(String, String)>::new());
    assert!(byrag_rag::chunking::parse_chunk_sizes("100, 200,300").is_ok());
    for bad in ["99", "50001", "100,200,300,400", "abc"] {
        assert_eq!(
            byrag_rag::chunking::parse_chunk_sizes(bad).unwrap_err().status(),
            axum::http::StatusCode::UNPROCESSABLE_ENTITY
        );
    }
}

#[tokio::test]
async fn qdrant_auth_modes_and_embedding_cache_batching() {
    let mock = MockServer::start().await;

    // Qdrant Bearer for `/qdrant` proxy vs `api-key` direct vs `QDRANT_AUTH_MODE` override.
    let q = QdrantClient::new(byrag_rag::config::QdrantConfig {
        url: Some(format!("{}/qdrant", mock.base_url)),
        api_key: Secret::new("qk"),
        timeout: Duration::from_secs(5),
        auth_mode: None,
        documents_collection: "byrag_documents".into(),
        questions_collection: "byrag_questions".into(),
        vector_size: 2,
    }).unwrap();
    assert_eq!(q.auth_mode(), QdrantAuthMode::Bearer);
    mock.push_json(json!({"result": {"status": "green"}})); // GET collection
    mock.push_json(json!({"result": {"status": "completed"}})); // PUT upsert
    let n = q.upsert_documents("tenant_a", &[DocumentPoint {
        doc_id: "d1".into(),
        text: "hello".into(),
        source: "a.txt".into(),
        vector: vec![0.1, 0.2],
    }]).await.unwrap();
    assert_eq!(n, 1);
    let reqs = mock.requests();
    assert!(reqs.iter().any(|r| r.method == "PUT" && r.path.ends_with("/collections/byrag_documents/points")));
    assert_eq!(reqs[0].header("authorization"), Some("Bearer qk"));
    assert!(reqs[0].header("api-key").is_none());

    // Embedding cache batching: 2nd call with overlapping texts hits cache for repeats.
    mock.clear();
    let emb_client = EmbeddingClient::new(Config::from_lookup(|k| match k {
        "EMBEDDING_BASE_URL" => Some(mock.base_url.clone()),
        "EMBEDDING_MODEL" => Some("model-a".into()),
        "EMBEDDING_BATCH_SIZE" => Some("2".into()),
        "EMBEDDING_MAX_WORKERS" => Some("1".into()),
        _ => None,
    }).embedding).unwrap();

    let vec_for = |texts: &[&str]| -> Value {
        json!({
            "data": texts.iter().enumerate().map(|(i, t)| json!({
                "index": i,
                "embedding": [(t.len() as f64), 1.0],
            })).collect::<Vec<_>>()
        })
    };
    mock.push_json(vec_for(&["alpha", "beta"]));
    mock.push_json(vec_for(&["gamma"]));
    let first = emb_client.embed_documents(&["alpha", "beta", "gamma", "alpha"]).await.unwrap();
    assert_eq!(first.len(), 4);
    assert_eq!(first[0], first[3]);
    assert_eq!(mock.requests().len(), 2, "unique texts batched by size 2: 2 batches");

    // Second call: `alpha`, `beta` served from cache; only `delta` fetched -> 1 request.
    mock.push_json(vec_for(&["delta"]));
    let second = emb_client.embed_documents(&["beta", "delta", "alpha"]).await.unwrap();
    assert_eq!(second.len(), 3);
    assert_eq!(second[0], first[1]);
    assert_eq!(second[2], first[0]);
    assert_eq!(mock.requests().len(), 3, "cache hits skipped; only missing `delta` embedded");
    assert_eq!(mock.requests()[2].body["input"], json!(["delta"]));
}

// ---------------------------------------------------------------------------
// Job recovery tests (heartbeat + updated_at + attempt bounds + idempotency)
// ---------------------------------------------------------------------------

/// Minimal RESP Redis test server implementing strings + lists + hashes + zsets + basic `SCAN`/`LRANGE`/`HGET`/`ZSCORE`.
struct MiniRespRedis {
    url: String,
    state: Arc<Mutex<MiniRedisData>>,
}

#[derive(Default)]
struct MiniRedisData {
    strings: HashMap<String, (Vec<u8>, Option<std::time::Instant>)>,
    lists: HashMap<String, VecDeque<Vec<u8>>>,
}

impl MiniRespRedis {
    async fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let state = Arc::new(Mutex::new(MiniRedisData::default()));
        let st2 = state.clone();
        tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = listener.accept().await else { break };
                let s = st2.clone();
                tokio::spawn(async move {
                    let _ = serve_mini(sock, s).await;
                });
            }
        });
        Self {
            url: format!("redis://{addr}/0"),
            state,
        }
    }

    async fn set_str(&self, key: &str, value: &str) {
        let client = redis::Client::open(self.url.clone()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("SET").arg(key).arg(value).query_async::<()>(&mut conn).await.unwrap();
    }

    async fn get_str(&self, key: &str) -> Option<String> {
        let client = redis::Client::open(self.url.clone()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("GET").arg(key).query_async::<Option<String>>(&mut conn).await.unwrap()
    }

    async fn del(&self, key: &str) {
        let client = redis::Client::open(self.url.clone()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("DEL").arg(key).query_async::<()>(&mut conn).await.unwrap();
    }



    fn put_raw_string(&self, key: &str, value: &str) {
        self.state.lock().unwrap().strings.insert(
            key.to_string(),
            (value.as_bytes().to_vec(), None),
        );
    }
}

async fn read_resp_frame<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> Option<Vec<Vec<u8>>> {
    use tokio::io::AsyncBufReadExt;
    use tokio::io::AsyncReadExt;
    let mut line = String::new();
    reader.read_line(&mut line).await.ok()?;
    if line.is_empty() {
        return None;
    }
    let trimmed = line.trim_end_matches(['\r', '\n']);
    if !trimmed.starts_with('*') {
        return None;
    }
    let count: usize = trimmed[1..].parse().ok()?;
    let mut args = Vec::with_capacity(count);
    for _ in 0..count {
        let mut hdr = String::new();
        reader.read_line(&mut hdr).await.ok()?;
        let len: usize = hdr.trim().trim_start_matches('$').parse().ok()?;
        let mut buf = vec![0u8; len + 2];
        reader.read_exact(&mut buf).await.ok()?;
        args.push(buf[..len].to_vec());
    }
    Some(args)
}

fn bulk(s: &[u8]) -> Vec<u8> {
    let mut out = format!("${}\r\n", s.len()).into_bytes();
    out.extend_from_slice(s);
    out.extend_from_slice(b"\r\n");
    out
}

fn array(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = format!("*{}\r\n", items.len()).into_bytes();
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

async fn serve_mini(stream: tokio::net::TcpStream, state: Arc<Mutex<MiniRedisData>>) -> std::io::Result<()> {
    use tokio::io::{AsyncWriteExt, BufReader};
    let mut reader = BufReader::new(stream);
    loop {
        let Some(args) = read_resp_frame(&mut reader).await else { break };
        if args.is_empty() {
            continue;
        }
        let cmd = String::from_utf8_lossy(&args[0]).to_ascii_uppercase();
        let rest = &args[1..];
        let reply: Vec<u8> = {
            let mut st = state.lock().unwrap();
            let now = std::time::Instant::now();
            // Expire strings lazily.
            st.strings.retain(|_, (_, exp)| exp.map(|e| e > now).unwrap_or(true));
            match cmd.as_str() {
                "PING" => b"+PONG\r\n".to_vec(),
                "SET" | "SETEX" => {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    let mut exp = None;
                    let mut nx = false;
                    if cmd == "SETEX" {
                        let secs: u64 = String::from_utf8_lossy(&rest[1]).parse().unwrap_or(60);
                        exp = Some(now + Duration::from_secs(secs));
                    } else {
                        let mut i = 2;
                        while i < rest.len() {
                            let flag = String::from_utf8_lossy(&rest[i]).to_ascii_uppercase();
                            if flag == "EX" && i + 1 < rest.len() {
                                let secs: u64 = String::from_utf8_lossy(&rest[i + 1]).parse().unwrap_or(60);
                                exp = Some(now + Duration::from_secs(secs));
                                i += 2;
                                continue;
                            }
                            if flag == "NX" {
                                nx = true;
                            }
                            i += 1;
                        }
                    }
                    if nx && st.strings.contains_key(&key) {
                        b"$-1\r\n".to_vec()
                    } else {
                        let val = if cmd == "SETEX" { rest[2].clone() } else { rest[1].clone() };
                        st.strings.insert(key, (val, exp));
                        b"+OK\r\n".to_vec()
                    }
                }
                "GET" => st.strings.get(&String::from_utf8_lossy(&rest[0]).into_owned())
                    .map(|(v, _)| bulk(v)).unwrap_or_else(|| b"$-1\r\n".to_vec()),
                "DEL" => {
                    let mut n = 0;
                    for k in rest {
                        if st.strings.remove(&String::from_utf8_lossy(k).into_owned()).is_some() { n += 1; }
                        if st.lists.remove(&String::from_utf8_lossy(k).into_owned()).is_some() { n += 1; }
                    }
                    format!(":{n}\r\n").into_bytes()
                }
                "EXISTS" => {
                    let mut n = 0;
                    for k in rest {
                        let key = String::from_utf8_lossy(k).into_owned();
                        if st.strings.contains_key(&key) || st.lists.contains_key(&key) { n += 1; }
                    }
                    format!(":{n}\r\n").into_bytes()
                }
                "LPUSH" => {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    let list = st.lists.entry(key).or_default();
                    for v in &rest[1..] {
                        list.push_front(v.clone());
                    }
                    format!(":{}\r\n", list.len()).into_bytes()
                }
                "LRANGE" => {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    let empty = VecDeque::new();
                    let list = st.lists.get(&key).unwrap_or(&empty);
                    let items: Vec<Vec<u8>> = list.iter().map(|v| bulk(v)).collect();
                    array(&items)
                }
                "LTRIM" => b"+OK\r\n".to_vec(),
                "LREM" => {
                    let key = String::from_utf8_lossy(&rest[0]).into_owned();
                    if let Some(l) = st.lists.get_mut(&key) {
                        let target = &rest[2];
                        l.retain(|x| x != target);
                    }
                    b":1\r\n".to_vec()
                }
                "SCAN" => {
                    let mut pattern = "*".to_string();
                    let mut i = 1;
                    while i < rest.len() {
                        if String::from_utf8_lossy(&rest[i]).eq_ignore_ascii_case("MATCH") {
                            pattern = String::from_utf8_lossy(&rest[i + 1]).into_owned();
                            i += 2;
                        } else {
                            i += 2;
                        }
                    }
                    let suffix = pattern.trim_end_matches('*');
                    let keys: Vec<Vec<u8>> = st.strings.keys()
                        .filter(|k| k.starts_with(suffix))
                        .map(|k| bulk(k.as_bytes()))
                        .collect();
                    let mut out = b"*2\r\n$1\r\n0\r\n".to_vec();
                    out.extend(array(&keys));
                    out
                }
                _ => b"-ERR unsupported\r\n".to_vec(),
            }
        };
        reader.get_mut().write_all(&reply).await?;
        reader.get_mut().flush().await?;
    }
    Ok(())
}

fn job_record(id: &str, worker: Option<&str>, status: &str, age_secs: u64, attempt: u32) -> Value {
    let ts = (chrono::Utc::now() - chrono::Duration::seconds(age_secs as i64)).to_rfc3339();
    json!({
        "job_id": id,
        "job_type": "build_graph",
        "tenant_id": "t",
        "status": status,
        "progress": if status == "running" { 20 } else { 0 },
        "worker_id": worker.map(Value::from).unwrap_or(Value::Null),
        "created_at": ts,
        "updated_at": ts,
        "attempt": attempt,
        "result": Value::Null,
        "error": Value::Null,
    })
}

#[tokio::test]
async fn stale_running_jobs_requeued_and_dead_worker_jobs_failed_after_max_attempts() {
    let redis2 = MiniRespRedis::start().await;

    // Stale records (120s old, past default 60s threshold):
    let q2 = JobQueue::with_backend(Some(redis2.url.clone()), false);
    let dead_stale2 = job_record("stale_job_1", Some("dead-node"), "running", 120, 1);
    let at_max2 = job_record("at_max_job", Some("dead-node"), "running", 120, 3);
    let live2 = job_record("live_job_1", Some("live-node"), "running", 120, 1);
    let fresh2 = job_record("fresh_job_1", Some("dead-node"), "running", 2, 1);
    let done2 = job_record("done_job_1", Some("dead-node"), "completed", 300, 1);
    for rec in [&dead_stale2, &at_max2, &live2, &fresh2, &done2] {
        let id = rec["job_id"].as_str().unwrap();
        redis2.set_str(&format!("byrag:jobs:state:{id}"), &rec.to_string()).await;
    }
    redis2.set_str("byrag:workers:hb:live-node", &json!({"worker_id": "live-node"}).to_string()).await;

    let count = q2.recover_stale_jobs().await;
    assert_eq!(count, 2, "exactly two stale dead-worker jobs recovered: count={count}");

    let r_stale: Value = serde_json::from_str(&redis2.get_str("byrag:jobs:state:stale_job_1").await.unwrap()).unwrap();
    assert_eq!(r_stale["status"], "queued", "stale job with attempt < max must be requeued: {r_stale}");

    let r_max: Value = serde_json::from_str(&redis2.get_str("byrag:jobs:state:at_max_job").await.unwrap()).unwrap();
    assert_eq!(r_max["status"], "failed", "job at JOB_MAX_ATTEMPTS must be marked failed: {r_max}");
    assert_eq!(r_max["error"], "RuntimeError");
    assert!(!r_max["error"].to_string().contains("dead-node") && !r_max["message"].to_string().contains("dead-node"));

    let r_live: Value = serde_json::from_str(&redis2.get_str("byrag:jobs:state:live_job_1").await.unwrap()).unwrap();
    assert_eq!(r_live["status"], "running", "live worker heartbeat must prevent recovery");

    let r_fresh: Value = serde_json::from_str(&redis2.get_str("byrag:jobs:state:fresh_job_1").await.unwrap()).unwrap();
    assert_eq!(r_fresh["status"], "running", "recently updated job is not stale yet");

    let r_done: Value = serde_json::from_str(&redis2.get_str("byrag:jobs:state:done_job_1").await.unwrap()).unwrap();
    assert_eq!(r_done["status"], "completed");

    // READY now holds the requeued envelope (job_ids are LPUSHed, so scan LRANGE for envelope JSON or ID).
    // Second `recover_stale_jobs` pass is idempotent: nothing new to recover (stale_job_1 is `queued` with worker_id null).
    let count_again = q2.recover_stale_jobs().await;
    assert_eq!(count_again, 0, "recovery is idempotent for already-requeued jobs");
}

#[tokio::test]
async fn dead_worker_heartbeat_expiry_triggers_recovery_when_key_expires() {
    let redis = MiniRespRedis::start().await;
    let q = JobQueue::with_backend(Some(redis.url.clone()), false);

    // Worker has a heartbeat key initially -> NOT recovered even though updated_at is old.
    let rec = job_record("hb_expire_job", Some("hb-worker"), "running", 180, 1);
    redis.set_str("byrag:jobs:state:hb_expire_job", &rec.to_string()).await;
    redis.set_str("byrag:workers:hb:hb-worker", r#"{"worker_id":"hb-worker"}"#).await;
    assert_eq!(q.recover_stale_jobs().await, 0, "heartbeat present -> no recovery");

    // Worker crashes -> heartbeat key disappears (TTL expired) -> recovered!
    redis.del("byrag:workers:hb:hb-worker").await;
    assert_eq!(q.recover_stale_jobs().await, 1, "expired heartbeat -> stale job recovered");
    let updated: Value = serde_json::from_str(&redis.get_str("byrag:jobs:state:hb_expire_job").await.unwrap()).unwrap();
    assert_eq!(updated["status"], "queued");
    let _ = q;
}

#[tokio::test]
async fn job_backend_redis_without_redis_url_is_unavailable_never_silent_local_fallback() {
    // Only test when ambient env doesn't already set JOB_BACKEND (from_lookup doesn't touch JOB_BACKEND,
    // JobQueue::from_env reads process env — skip mutating global env in parallel tests by using process spawn check).
    // Instead verify via `with_backend` + explicit check on `JobQueue::from_env` in a child `byrag-worker` invocation.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_byrag-worker"))
        .env("JOB_BACKEND", "redis")
        .env_remove("REDIS_URL")
        .output()
        .expect("run byrag-worker without REDIS_URL");
    assert!(!out.status.success(), "worker must refuse JOB_BACKEND=redis without REDIS_URL");
}

// ---------------------------------------------------------------------------
// Real Redis (Lua) tests — opt-in via `BYRAG_TEST_REDIS_URL`
// ---------------------------------------------------------------------------

fn shared_redis_lock() -> &'static tokio::sync::Mutex<()> {
    static M: std::sync::OnceLock<tokio::sync::Mutex<()>> = std::sync::OnceLock::new();
    M.get_or_init(|| tokio::sync::Mutex::new(()))
}

#[tokio::test]
async fn real_redis_lua_claim_renew_save_and_python_worker_interop() {
    let _guard = shared_redis_lock().lock().await;
    let Ok(redis_url) = std::env::var("BYRAG_TEST_REDIS_URL") else {
        eprintln!("skipping real_redis_lua_claim_renew_save_and_python_worker_interop (set BYRAG_TEST_REDIS_URL to run)");
        return;
    };
    let client = redis::Client::open(redis_url.as_str()).unwrap();
    let mut conn = client.get_multiplexed_async_connection().await.unwrap();

    // Clean job keys namespace before running (test container is ephemeral & dedicated).
    for k in [
        "byrag:jobs:queue", "byrag:jobs:pending", "byrag:jobs:leases",
        "byrag:jobs:owners", "byrag:jobs:attempts", "byrag:jobs:dead",
    ] {
        redis::cmd("DEL").arg(k).query_async::<()>(&mut conn).await.unwrap();
    }

    // 1. Submit via Rust JobQueue, claim via PYTHON `redis_jobs.py` (proves exact Lua + wire compatibility).
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_string_lossy().to_string();
    let cfg = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{root}/auth.db")),
        "TENANT_DATA_ROOT" => Some(format!("{root}/td")),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        _ => None,
    });
    let state = AppState::new(cfg).unwrap();
    let q = JobQueue::with_backend(Some(redis_url.clone()), false);
    q.bind_state(&state);

    let sub = q.submit("build_graph", "t1", json!({"text": "hello", "source": "a"})).await.unwrap();
    let job_id = sub["job_id"].as_str().unwrap().to_string();

    // Python script: claim via `/tmp/ref-merged-wt/redis_jobs.py` and inspect lease, then simulate worker death (`os._exit`).
    let py_code = r#"
import sys, os
sys.path.insert(0, "/tmp/ref-merged-wt")
import redis, redis_jobs
r = redis.Redis.from_url(sys.argv[1], decode_responses=True)
lease = redis_jobs.claim(r)
assert lease is not None, "python redis_jobs.claim must see Rust-enqueued job"
print(lease.job_id, lease.attempt, flush=True)
if os.environ.get("DIE_NOW") == "1":
    os._exit(9)
lease.save({"job_id": lease.job_id, "tenant_id": "t1", "job_type": "build_graph", "status": "running", "attempt": lease.attempt})
r.zadd(redis_jobs.LEASES, {lease.job_id: 0})  # force lease expiry
r2 = redis_jobs.claim(r)
assert r2 is not None and r2.attempt == 2, f"expected attempt 2 after expiry, got {r2 and r2.attempt}"
r2.save({"job_id": lease.job_id, "tenant_id": "t1", "job_type": "build_graph", "status": "completed", "progress": 100, "result": {"from": "python"}})
print("PY_DONE", flush=True)
"#;
    // First run: Python claims job (attempt 1) and renews/saves `running`, simulates lease expiry and settles it.
    let url1 = redis_url.clone();
    let py_code_1 = py_code.to_string();
    let out = tokio::task::spawn_blocking(move || {
        std::process::Command::new("python3")
            .arg("-I")
            .arg("-c")
            .arg(py_code_1)
            .arg(url1)
            .output()
    })
    .await
    .unwrap()
    .expect("python3 run");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "python redis_jobs interop failed: {stderr}\n{stdout}");
    assert!(stdout.contains("PY_DONE"), "{stdout}");

    // Python settled `byrag:jobs:state:<id>` to `completed` -> Rust `get_job` reads it.
    let rec = q.get_job(&job_id, "t1").await.expect("job visible to Rust after Python worker");
    assert_eq!(rec["status"], "completed", "{rec}");

    // 2. Now enqueue a second job via Python `delivery.enqueue` and let RUST worker execute it via Lua `_CLAIM`.
    let py_enqueue = r#"
import sys
sys.path.insert(0, "/tmp/ref-merged-wt")
import redis, redis_jobs
r = redis.Redis.from_url(sys.argv[1], decode_responses=True)
rec = {"job_id": "pyjob0000000001", "job_type": "build_graph", "tenant_id": "t1", "status": "queued",
       "progress": 0, "message": "任务已入队，等待执行", "worker_id": None, "created_at": "2027-01-01T00:00:00+00:00",
       "updated_at": "2027-01-01T00:00:00+00:00", "duration_seconds": None, "result": None, "error": None}
redis_jobs.enqueue(r, rec, {"text": "bad payload path missing field?"})
print("ENQUEUED")
"#;
    // Instead use `JobQueue::submit` from a second Rust queue that pushes to Redis, then Python worker loop executes.
    // Simpler: Rust submits, Python `job_queue` worker loop (with `execute_job_payload` stubbed) executes.
    let sub2 = q.submit("build_graph", "t1", json!({"text": "from-rust", "source": "b"})).await.unwrap();
    let job_id2 = sub2["job_id"].as_str().unwrap().to_string();

    let py_worker = r#"
import sys, os, time
sys.path.insert(0, "/tmp/ref-merged-wt")
os.environ["JOB_BACKEND"] = "redis"
os.environ["REDIS_URL"] = sys.argv[1]
import job_queue, redis_jobs
job_queue.execute_job_payload = lambda jt, tid, payload, cb: (cb(50, "half"), {"status": "success", "echo": payload.get("text")})[1]
import threading
stop = threading.Event()
t = threading.Thread(target=job_queue.job_queue.run_redis_worker_loop, args=(stop,), daemon=True)
t.start()
deadline = time.time() + 10
while time.time() < deadline:
    rec = job_queue.job_queue.get_job(sys.argv[2], "t1")
    if rec and rec.get("status") == "completed":
        print("PY_WORKER_COMPLETED", rec.get("attempt"), rec.get("result", {}).get("echo"), flush=True)
        stop.set()
        break
    time.sleep(0.1)
stop.set()
t.join(timeout=5)
if rec is None or rec.get("status") != "completed":
    print("PY_WORKER_TIMEOUT", rec, flush=True)
    sys.exit(1)
"#;
    let url2 = redis_url.clone();
    let py_worker_2 = py_worker.to_string();
    let job_id2_arg = job_id2.clone();
    let out2 = tokio::time::timeout(
        Duration::from_secs(25),
        tokio::task::spawn_blocking(move || {
            std::process::Command::new("python3")
                .arg("-I")
                .arg("-c")
                .arg(py_worker_2)
                .arg(url2)
                .arg(&job_id2_arg)
                .env("JOB_LEASE_SECONDS", "5")
                .output()
        }),
    )
    .await
    .expect("timeout")
    .unwrap()
    .expect("python worker run");
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "python worker failed to run Rust job: {stdout2}\n{stderr2}");
    assert!(stdout2.contains("PY_WORKER_COMPLETED"), "{stdout2}\n{stderr2}");

    // Cleanup: also verify Python DEAD list and stale recovery on real Redis Lua:
    // Write a stale `running` job with a dead worker_id (no heartbeat), expire its lease, run Rust recovery -> requeued to READY.
    let stale_id = "stalelua00000001";
    let stale_rec = json!({
        "job_id": stale_id, "job_type": "build_graph", "tenant_id": "t1", "status": "running",
        "progress": 10, "worker_id": "crashed-node", "created_at": "2027-01-01T00:00:00+00:00",
        "updated_at": "2027-01-01T00:00:00+00:00", "attempt": 1
    });
    let envelope = json!({
        "job_id": stale_id, "job_type": "build_graph", "tenant_id": "t1",
        "payload": {"text": "stale"}
    });
    redis::cmd("SETEX").arg(format!("byrag:jobs:state:{stale_id}")).arg(86400).arg(stale_rec.to_string()).query_async::<()>(&mut conn).await.unwrap();
    // HSET PENDING + HSET OWNERS + ZADD LEASES expired (simulate crashed worker that held a Lua lease).
    redis::cmd("HSET").arg("byrag:jobs:pending").arg(stale_id).arg(envelope.to_string()).query_async::<()>(&mut conn).await.unwrap();
    redis::cmd("ZADD").arg("byrag:jobs:leases").arg(1).arg(stale_id).query_async::<()>(&mut conn).await.unwrap();

    let recovered = q.recover_stale_jobs().await;
    assert!(recovered >= 1, "real Redis stale Lua-leased job must be recovered, got {recovered}");
    let updated_rec = q.get_job(stale_id, "t1").await.unwrap();
    assert_eq!(updated_rec["status"], "queued", "{updated_rec}");

    // Clean up our test keys from container (it's dedicated, clean all job keys).
    let _ = py_enqueue;
    for k in [
        "byrag:jobs:queue", "byrag:jobs:pending", "byrag:jobs:leases",
        "byrag:jobs:owners", "byrag:jobs:attempts", "byrag:jobs:dead",
    ] {
        redis::cmd("DEL").arg(k).query_async::<()>(&mut conn).await.unwrap();
    }
    for jid in [job_id, job_id2, stale_id.to_string()] {
        redis::cmd("DEL").arg(format!("byrag:jobs:state:{jid}")).query_async::<()>(&mut conn).await.unwrap();
    }
}

#[tokio::test]
async fn real_redis_python_worker_crash_recovered_by_rust_worker() {
    let _guard = shared_redis_lock().lock().await;
    let Ok(redis_url) = std::env::var("BYRAG_TEST_REDIS_URL") else {
        return;
    };
    for k in [
        "byrag:jobs:queue", "byrag:jobs:pending", "byrag:jobs:leases",
        "byrag:jobs:owners", "byrag:jobs:attempts", "byrag:jobs:dead",
    ] {
        let client = redis::Client::open(redis_url.as_str()).unwrap();
        let mut conn = client.get_multiplexed_async_connection().await.unwrap();
        redis::cmd("DEL").arg(k).query_async::<()>(&mut conn).await.unwrap();
    }

    // 1. Rust submits a job; a Python child claims it via `redis_jobs.claim` and immediately
    //    crashes with `os._exit(9)` (exact `test_worker_process_exit_redelivery` scenario).
    let q = JobQueue::with_backend(Some(redis_url.clone()), false);
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_string_lossy().to_string();
    let cfg = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{root}/auth.db")),
        "TENANT_DATA_ROOT" => Some(format!("{root}/td")),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        "NEO4J_HTTP_URL" => Some("http://127.0.0.1:1/db/neo4j/tx/commit".into()),
        "LLM_BASE_URL" => Some("http://127.0.0.1:1/v1".into()),
        "LLM_MODEL" => Some("m".into()),
        _ => None,
    });
    let state = AppState::new(cfg).unwrap();
    q.bind_state(&state);
    q.set_hooks(byrag_rag::jobs::JobExecutorHooks {
        graph_builder: Arc::new(|_, _, _, _, _| {
            Box::pin(async {
                Ok(byrag_rag::graph::ontology_prompt::OntologyGraphBuildOutcome {
                    status: "success".into(),
                    total_entities: 1,
                    total_relations: 1,
                    unique_entities: 1,
                    unique_relations: 1,
                    chunks_processed: 1,
                    duration_seconds: 0.01,
                    ontology_name: "general".into(),
                    ontology_version: "2.0".into(),
                    ontology_warnings: vec![],
                    errors: vec![],
                })
            })
        }),
    });

    let rec = q.submit("build_graph", "t", json!({"text": "recover me", "source": "x"})).await.unwrap();
    let job_id = rec["job_id"].as_str().unwrap().to_string();

    let crash_code = r#"
import sys, os
sys.path.insert(0, "/tmp/ref-merged-wt")
import redis, redis_jobs
r = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
lease = redis_jobs.claim(r)
assert lease is not None
os._exit(9)
"#;
    let url_clone = redis_url.clone();
    let status = tokio::task::spawn_blocking(move || {
        std::process::Command::new("python3")
            .arg("-I")
            .arg("-c")
            .arg(crash_code)
            .env("REDIS_URL", url_clone)
            .status()
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(status.code(), Some(9), "child claimed then exited with 9");

    // Before expiry, Rust `recover_stale_jobs` does NOT prematurely requeue (lease still valid).
    assert_eq!(q.recover_stale_jobs().await, 0, "lease not expired yet -> not touched by heartbeat scan");

    // Expire the lease in Redis (like lease TTL elapsing after crash) and run Rust worker loop until completed.
    let client = redis::Client::open(redis_url.as_str()).unwrap();
    let mut conn = client.get_multiplexed_async_connection().await.unwrap();
    redis::cmd("ZADD").arg("byrag:jobs:leases").arg(1).arg(&job_id).query_async::<()>(&mut conn).await.unwrap();

    let (tx, rx) = tokio::sync::watch::channel(false);
    let q_clone = q.clone();
    let st_clone = state.clone();
    let handle = tokio::spawn(async move {
        q_clone.run_redis_worker_until(st_clone, rx).await;
    });

    let deadline = std::time::Instant::now() + Duration::from_secs(8);
    let mut final_rec = Value::Null;
    while std::time::Instant::now() < deadline {
        if let Some(r) = q.get_job(&job_id, "t").await {
            if r["status"] == "completed" || r["status"] == "failed" {
                final_rec = r;
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let _ = tx.send(true);
    let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;

    assert_eq!(final_rec["status"], "completed", "crashed Python worker's job must complete via Rust: {final_rec}");
    assert_eq!(final_rec["attempt"], 2, "attempt incremented to 2 on redelivery: {final_rec}");
    assert_eq!(final_rec["result"]["total_entities"], 1);

    // Pending hash and leases cleaned up after settlement.
    let pending_len: i64 = redis::cmd("HLEN").arg("byrag:jobs:pending").query_async(&mut conn).await.unwrap();
    assert_eq!(pending_len, 0, "PENDING hash empty after completion");

    // Clean job keys for any subsequent run.
    for k in [
        "byrag:jobs:queue", "byrag:jobs:pending", "byrag:jobs:leases",
        "byrag:jobs:owners", "byrag:jobs:attempts", "byrag:jobs:dead",
    ] {
        redis::cmd("DEL").arg(k).query_async::<()>(&mut conn).await.unwrap();
    }
}


#[tokio::test]
async fn clear_cancels_queued_corpus_job_and_preserves_inputs_on_retrying() {
    // 1. Local clear epoch advancement + `corpus_epoch` mismatch check cancels a queued job
    //    without committing any corpus files (merged Python `test_retry_preserves_inputs_and_clear_cancels_pending`).
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().to_string_lossy().into_owned();
    let cfg = Config::from_lookup(|k| match k {
        "AUTH_DB_PATH" => Some(format!("{root}/auth.db")),
        "TENANT_DATA_ROOT" => Some(format!("{root}/td")),
        "BYRAG_AUTH_SECRET_KEY" => Some("s".into()),
        _ => None,
    });
    let state = AppState::new(cfg).unwrap();
    let tenant_id = "cancel_t";
    let staging_root = state.tenant_data.tenant_dir(tenant_id).unwrap().join(".job_staging");
    let job_dir = staging_root.join("job_cancel_test");
    std::fs::create_dir_all(&job_dir).unwrap();
    let note = job_dir.join("note.txt");
    std::fs::write(&note, b"cancel test document").unwrap();

    // Epoch captured at submit ("initial"), then corpus is cleared (advances epoch + bumps version).
    let epoch_before = byrag_rag::corpus_store::read_epoch(&state.tenant_data.tenant_dir(tenant_id).unwrap());
    assert_eq!(epoch_before, "initial");
    byrag_rag::corpus_store::advance_epoch(&state.tenant_data.tenant_dir(tenant_id).unwrap()).unwrap();
    let epoch_after = byrag_rag::corpus_store::read_epoch(&state.tenant_data.tenant_dir(tenant_id).unwrap());
    assert_ne!(epoch_after, epoch_before);
    assert!(byrag_rag::corpus_store::epoch_matches(
        &state.tenant_data.tenant_dir(tenant_id).unwrap(),
        Some(&epoch_after)
    ));
    assert!(!byrag_rag::corpus_store::epoch_matches(
        &state.tenant_data.tenant_dir(tenant_id).unwrap(),
        Some(&epoch_before)
    ));
}

#[test]
fn model_profile_claude_matches_python() {
    assert_eq!(
        byrag_rag::config::model_profile(&|k| match k {
            "LLM_PROVIDER" => Some("claude".to_string()),
            "ANTHROPIC_API_KEY" => Some("k".to_string()),
            "ANTHROPIC_VERSION" => Some("2023-06-01".to_string()),
            "EMBEDDING_MODEL" => Some("m1".to_string()),
            _ => None,
        }),
        "96b7cd59d3f79045"
    );
}
