//! LLM integration tests against a local mock server.

mod common;

use std::time::Duration;

use byrag_models::config::{LlmProvider, Secret};
use byrag_models::{is_reasoning_model, LlmClient, LlmConfig, LlmMessage};
use common::{json, sse, text, MockServer};
use futures_util::StreamExt;
use serde_json::{json, Value};

fn config(server: &MockServer, provider: LlmProvider, model: &str) -> LlmConfig {
    LlmConfig {
        provider,
        base_url: Some(format!("{}/v1", server.base_url)),
        api_key: Secret::new("test-llm-key"),
        model: Some(model.into()),
        timeout: Duration::from_secs(5),
        reasoning_effort: "low".into(),
        max_retries: 0,
        temperature: 0.7,
    }
}

fn messages() -> Vec<LlmMessage> {
    vec![
        LlmMessage::system("You are terse."),
        LlmMessage::system("Answer in English."),
        LlmMessage::user("hello"),
        LlmMessage::assistant("hi"),
        LlmMessage::user("who is Alice?"),
    ]
}

fn message_response(text: &str) -> Value {
    json!({
        "status": "completed",
        "output": [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": text}
            ]}
        ],
        "usage": {"output_tokens": 40, "output_tokens_details": {"reasoning_tokens": 30}}
    })
}

#[tokio::test]
async fn reasoning_model_responses_payload() {
    let server = MockServer::json(200, message_response("Alice is an engineer.")).await;
    let client = LlmClient::new(config(
        &server,
        LlmProvider::OpenAiResponses,
        "Muse-Glimmer-1.5",
    ))
    .expect("client");

    let text = client.complete(&messages(), 100).await.expect("completion");

    assert_eq!(text, "Alice is an engineer.");
    let request = server.only();
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/responses");
    assert_eq!(request.header("authorization"), Some("Bearer test-llm-key"));

    let body = &request.body;
    assert_eq!(body["model"], "Muse-Glimmer-1.5");
    assert!(
        body.get("temperature").is_none(),
        "reasoning models get no temperature"
    );
    assert_eq!(body["reasoning"], json!({"effort": "low"}));
    assert!(
        body["max_output_tokens"].as_u64().expect("tokens") >= 1024,
        "reasoning floor"
    );
    assert_eq!(body["stream"], json!(false));
    assert_eq!(
        body["instructions"], "You are terse.\n\nAnswer in English.",
        "system messages are joined into instructions"
    );
    let input = body["input"].as_array().expect("input array");
    assert_eq!(input.len(), 3, "only non-system messages go into input");
    assert_eq!(input[0], json!({"role": "user", "content": "hello"}));
    assert_eq!(input[1], json!({"role": "assistant", "content": "hi"}));
    assert_eq!(
        input[2],
        json!({"role": "user", "content": "who is Alice?"})
    );
}

#[tokio::test]
async fn non_reasoning_model_responses_payload_has_temperature() {
    let server = MockServer::json(200, json!({"output_text": "  done  "})).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "qwen3-32b")).expect("client");

    let text = client.complete(&messages(), 800).await.expect("completion");

    assert_eq!(text, "done");
    let body = server.only().body;
    assert_eq!(body["temperature"], json!(0.7));
    assert_eq!(body["max_output_tokens"], 800);
    assert!(body.get("reasoning").is_none());
}

#[tokio::test]
async fn output_text_wins_over_output_items() {
    let mut response = message_response("from items");
    response["output_text"] = json!("from shortcut");
    let server = MockServer::json(200, response).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "gpt-5")).expect("client");

    assert_eq!(
        client.complete(&messages(), 0).await.expect("text"),
        "from shortcut"
    );
}

#[tokio::test]
async fn reasoning_only_output_gives_a_clear_error() {
    let server = MockServer::json(
        200,
        json!({
            "status": "incomplete",
            "output": [{"type": "reasoning", "summary": []}],
            "usage": {"output_tokens": 1024, "output_tokens_details": {"reasoning_tokens": 1024}}
        }),
    )
    .await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "gpt-5")).expect("client");

    let err = client
        .complete(&messages(), 200)
        .await
        .expect_err("must fail");
    let message = err.to_string();
    assert!(message.contains("no message text"), "{message}");
    assert!(message.contains("max_output_tokens"), "{message}");
    assert!(message.contains("LLM_REASONING_EFFORT"), "{message}");
    assert!(message.contains("incomplete"), "{message}");
}

#[tokio::test]
async fn chat_completions_payload_for_openai_compatible() {
    let server = MockServer::json(
        200,
        json!({"choices": [{"message": {"role": "assistant", "content": " hi there "}}]}),
    )
    .await;
    let client = LlmClient::new(config(&server, LlmProvider::OpenAiCompatible, "qwen3-32b"))
        .expect("client");

    let text = client.complete(&messages(), 300).await.expect("completion");

    assert_eq!(text, "hi there");
    let request = server.only();
    assert_eq!(request.path, "/v1/chat/completions");
    let body = &request.body;
    assert_eq!(body["model"], "qwen3-32b");
    assert_eq!(body["max_tokens"], 300);
    assert_eq!(body["temperature"], json!(0.7));
    assert!(body.get("max_completion_tokens").is_none());
    assert_eq!(body["stream"], json!(false));
    assert_eq!(body["n"], 1);
    let msgs = body["messages"].as_array().expect("messages");
    assert_eq!(msgs.len(), 5);
    assert_eq!(
        msgs[0],
        json!({"role": "system", "content": "You are terse."})
    );
    assert_eq!(msgs[4], json!({"role": "user", "content": "who is Alice?"}));
}

#[tokio::test]
async fn chat_completions_payload_for_reasoning_model() {
    let server = MockServer::json(200, json!({"choices": [{"message": {"content": "ok"}}]})).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiCompatible, "o3-mini")).expect("client");

    client.complete(&messages(), 50).await.expect("completion");

    let body = server.only().body;
    assert_eq!(body["max_completion_tokens"], 1024);
    assert!(body.get("max_tokens").is_none());
    assert!(body.get("temperature").is_none());
}

#[tokio::test]
async fn chat_completion_without_choices_is_an_error() {
    let server = MockServer::json(200, json!({"choices": []})).await;
    let client = LlmClient::new(config(&server, LlmProvider::OpenAiCompatible, "qwen3-32b"))
        .expect("client");

    let err = client
        .complete(&messages(), 100)
        .await
        .expect_err("must fail");
    assert!(err.to_string().contains("no choices[0].message.content"));
}

#[tokio::test]
async fn http_error_is_reported_and_not_retried_when_retries_are_zero() {
    let server = MockServer::start(|_, _| text(400, "bad request")).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "gpt-5")).expect("client");

    let err = client
        .complete(&messages(), 100)
        .await
        .expect_err("must fail");
    assert!(err.is_status(400));
    assert_eq!(server.count(), 1);
}

#[tokio::test]
async fn transient_500_is_retried() {
    let server = MockServer::start(|_, index| {
        if index == 0 {
            text(503, "warming up")
        } else {
            json(200, message_response("recovered"))
        }
    })
    .await;
    let mut cfg = config(&server, LlmProvider::OpenAiResponses, "gpt-5");
    cfg.max_retries = 2;
    let client = LlmClient::new(cfg).expect("client");

    let text = client.complete(&messages(), 100).await.expect("completion");

    assert_eq!(text, "recovered");
    assert_eq!(server.count(), 2);
}

#[tokio::test]
async fn unconfigured_client_names_the_missing_variable() {
    let client = LlmClient::new(LlmConfig {
        provider: LlmProvider::OpenAiResponses,
        base_url: None,
        api_key: Secret::default(),
        model: None,
        timeout: Duration::from_secs(1),
        reasoning_effort: "low".into(),
        max_retries: 0,
        temperature: 0.7,
    })
    .expect("client");

    assert!(!client.is_configured());
    let err = client
        .complete(&messages(), 10)
        .await
        .expect_err("must fail");
    assert!(err.to_string().contains("LLM_BASE_URL"));
}

#[tokio::test]
async fn reasoning_detection_matches_python_rule() {
    assert!(is_reasoning_model("Muse-Glimmer-1.5"));
    assert!(is_reasoning_model("gpt-5-mini"));
    assert!(!is_reasoning_model("gpt-4o"));
}

#[tokio::test]
async fn responses_stream_yields_deltas() {
    let body = [
        "event: response.created",
        r#"data: {"type": "response.created"}"#,
        "",
        "event: response.output_text.delta",
        r#"data: {"type": "response.output_text.delta", "delta": "Al"}"#,
        "",
        r#"data: {"delta": "ice"}"#,
        "",
        r#"data: {"type": "response.reasoning_summary_text.delta", "delta": "ignored"}"#,
        "",
        r#"data: {"type": "response.completed", "response": {"usage": {"total_tokens": 9}}}"#,
        "",
    ]
    .join("\n");
    let server = MockServer::start(move |_, _| sse(body.clone())).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "gpt-5")).expect("client");

    let chunks: Vec<String> = client
        .stream(&messages(), 100)
        .map(|item| item.expect("delta"))
        .collect()
        .await;

    assert_eq!(chunks, vec!["Al".to_string(), "ice".to_string()]);
    let request = server.only();
    assert_eq!(request.path, "/v1/responses");
    assert_eq!(request.body["stream"], json!(true));
}

#[tokio::test]
async fn chat_stream_yields_deltas_and_stops_on_done() {
    let body = [
        r#"data: {"choices": [{"delta": {"role": "assistant"}}]}"#,
        "",
        r#"data: {"choices": [{"delta": {"content": "he"}}]}"#,
        "",
        r#"data: {"choices": [{"delta": {"content": "llo"}}]}"#,
        "",
        "data: [DONE]",
        "",
        r#"data: {"choices": [{"delta": {"content": "never"}}]}"#,
        "",
    ]
    .join("\n");
    let server = MockServer::start(move |_, _| sse(body.clone())).await;
    let client = LlmClient::new(config(&server, LlmProvider::OpenAiCompatible, "qwen3-32b"))
        .expect("client");

    let chunks: Vec<String> = client
        .stream(&messages(), 100)
        .map(|item| item.expect("delta"))
        .collect()
        .await;

    assert_eq!(chunks, vec!["he".to_string(), "llo".to_string()]);
    assert_eq!(server.only().body["stream"], json!(true));
}

#[tokio::test]
async fn stream_reports_server_error_once() {
    let body = [
        r#"data: {"type": "response.output_text.delta", "delta": "a"}"#,
        "",
        r#"data: {"type": "error", "error": {"message": "upstream exploded"}}"#,
        "",
    ]
    .join("\n");
    let server = MockServer::start(move |_, _| sse(body.clone())).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "gpt-5")).expect("client");

    let items: Vec<Result<String, _>> = client.stream(&messages(), 100).collect().await;

    assert_eq!(items.len(), 2);
    assert!(items[0].as_ref().is_ok_and(|s| s == "a"));
    let err = items[1].as_ref().expect_err("must fail");
    assert!(err.to_string().contains("upstream exploded"));
}

#[tokio::test]
async fn stream_reports_http_error() {
    let server = MockServer::start(|_, _| text(401, "unauthorized")).await;
    let client =
        LlmClient::new(config(&server, LlmProvider::OpenAiResponses, "gpt-5")).expect("client");

    let items: Vec<Result<String, _>> = client.stream(&messages(), 100).collect().await;

    assert_eq!(items.len(), 1);
    let err = items[0].as_ref().expect_err("must fail");
    assert!(err.is_status(401));
}
