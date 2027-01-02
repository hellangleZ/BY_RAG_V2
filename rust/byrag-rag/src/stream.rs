//! SSE streaming Q&A (`POST /api/query/stream`, port of feat `stream_query_documents` + `api.py`).
//!
//! Event sequence (matches `core_logic.py:571-643` and Portal `app.js:440-479`):
//! - `meta` — `{source_documents, related_questions, graph_context, graph_enhanced, routing_decision, timings_ms}`
//! - `delta` — `{content: "..."}` for each LLM token chunk
//! - `verifying` — `{timings_ms: {...}}` before grounding when `check_groundedness` is true
//! - `done` — `{answer, timings_ms, latency_ms, groundedness?}`
//! - `error` — `{detail, code?}` on failure (terminal; no `done` after an error).
//!
//! Validation (422), auth (401) and missing-corpus (400) errors are ordinary JSON
//! `{detail}` responses returned before the SSE stream starts.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Body;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::clients::llm::CompletionOptions;
use crate::error::{ApiError, ApiResult};
use crate::metrics::Counter;
use crate::pipeline::{
    answer_messages, answer_context, check_groundedness, check_query_rate_limit, ensure_retrieval_requirements,
    prepare, QueryRequest, NO_RESULTS_ANSWER,
};
use crate::state::AppState;

/// Frames buffered between the producer task and the client.
const CHANNEL_CAPACITY: usize = 16;

/// Headers that keep proxies from buffering an SSE response (matches Python `StreamingResponse`).
fn sse_headers() -> [(header::HeaderName, &'static str); 3] {
    [
        (header::CONTENT_TYPE, "text/event-stream"),
        (header::CACHE_CONTROL, "no-cache"),
        (header::HeaderName::from_static("x-accel-buffering"), "no"),
    ]
}

/// Render one SSE frame: `event: <name>\ndata: <json>\n\n` (single-line JSON).
pub fn sse_frame(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

/// Parse an SSE stream body into `(event, data)` pairs (used by tests and clients).
pub fn parse_sse(body: &str) -> Vec<(String, Value)> {
    let mut events = Vec::new();
    for frame in body.split("\n\n") {
        let mut event = String::new();
        let mut data = String::new();
        for line in frame.lines() {
            if let Some(rest) = line.strip_prefix("event:") {
                event = rest.trim().to_string();
            } else if let Some(rest) = line.strip_prefix("data:") {
                data.push_str(rest.trim());
            }
        }
        if event.is_empty() && data.is_empty() {
            continue;
        }
        let parsed = serde_json::from_str(&data).unwrap_or(Value::Null);
        events.push((event, parsed));
    }
    events
}

fn error_frame_with_reference(stage: &str) -> String {
    let reference = uuid::Uuid::new_v4().simple().to_string();
    sse_frame(
        "error",
        &json!({ "detail": format!("{stage} failed (Reference: {reference})") }),
    )
}

fn stream_generation_error_frame(error: &ApiError) -> String {
    let limited = is_output_limit_error(error);
    sse_frame(
        "error",
        &json!({
            "code": if limited { "output_limit" } else { "interrupted" },
            "detail": if limited {
                "达到模型输出上限，请缩小问题范围或调高服务端输出上限。"
            } else {
                "回答生成中断，请重新提问。"
            },
        }),
    )
}

fn is_output_limit_error(error: &ApiError) -> bool {
    let text = error.to_string().to_ascii_lowercase();
    text.contains("output limit")
        || text.contains("max_output_tokens")
        || text.contains("max_tokens")
        || text.contains("incomplete_details")
        || text.contains("length")
}

fn elapsed_ms(started: Instant) -> f64 {
    (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0
}

/// Send one frame; `false` means the client is gone and production should stop.
async fn send(tx: &mpsc::Sender<Vec<u8>>, frame: String) -> bool {
    tx.send(frame.into_bytes()).await.is_ok()
}

/// Produce the SSE frames for one query.
async fn produce(
    state: Arc<AppState>,
    tenant_id: String,
    question: String,
    request: QueryRequest,
    _top_k: u32,
    started: Instant,
    tx: mpsc::Sender<Vec<u8>>,
) {
    let retrieve_request = request.to_retrieve_request();
    let prepared = match prepare(&state, &tenant_id, &question, &retrieve_request).await {
        Ok(prepared) => prepared,
        Err(error) => {
            tracing::error!(error = %error, "streaming retrieval failed");
            state.metrics.request_errors_total.inc();
            send(&tx, error_frame_with_reference("Retrieval")).await;
            return;
        }
    };
    state
        .metrics
        .retrieval_results_total
        .add(prepared.documents.len() as u64);

    let mut timings = prepared.timings_ms.clone();
    if !send(&tx, sse_frame("meta", &prepared.retrieval_metadata())).await {
        return;
    }

    if prepared.has_no_evidence() {
        state.metrics.queries_total.add(1);
        if !send(&tx, sse_frame("delta", &json!({ "content": NO_RESULTS_ANSWER }))).await {
            return;
        }
        let done = json!({
            "answer": NO_RESULTS_ANSWER,
            "latency_ms": elapsed_ms(started),
        });
        send(&tx, sse_frame("done", &done)).await;
        return;
    }

    let context = answer_context(&prepared);
    let reasoning_effort = request.effective_reasoning_effort_for(state.llm.provider() == crate::config::LlmProvider::OpenAiResponses, state.llm.model_name(), state.llm.server_reasoning_effort());
    let options = CompletionOptions {
            reasoning_effort: reasoning_effort.clone(),
        max_tokens: state.config.llm.answer_max_tokens,
        temperature: 0.3,
        json_object: false,
    };
    let messages = answer_messages(&question, &context, prepared.graph_summary.as_deref());
    let generation_start = Instant::now();
    let mut deltas = match state.llm.stream(&messages, &options).await {
        Ok(deltas) => deltas,
        Err(error) => {
            tracing::warn!(error = %error, "streaming answer generation failed to start");
            state.metrics.request_errors_total.inc();
            send(&tx, stream_generation_error_frame(&error)).await;
            return;
        }
    };

    let mut full_answer = String::new();
    while let Some(item) = deltas.next().await {
        match item {
            Ok(delta) => {
                if full_answer.is_empty() {
                    timings.insert("first_text".to_string(), elapsed_ms(started));
                }
                full_answer.push_str(&delta);
                if !send(&tx, sse_frame("delta", &json!({ "content": delta }))).await {
                    return;
                }
            }
            Err(error) => {
                tracing::warn!(error = %error, received_text = !full_answer.is_empty(), "streaming answer generation interrupted");
                state.metrics.request_errors_total.inc();
                send(&tx, stream_generation_error_frame(&error)).await;
                return;
            }
        }
    }

    timings.insert("generation".to_string(), elapsed_ms(generation_start));
    let mut done = json!({
        "answer": full_answer,
        "timings_ms": timings,
        "latency_ms": elapsed_ms(started),
    });

    if request.check_groundedness_flag() {
        if !send(&tx, sse_frame("verifying", &json!({ "timings_ms": timings }))).await {
            return;
        }
        let verify_start = Instant::now();
        let groundedness = check_groundedness(&state, &question, &prepared, &full_answer).await;
        timings.insert("verify".to_string(), elapsed_ms(verify_start));
        done["timings_ms"] = json!(timings);
        done["latency_ms"] = json!(elapsed_ms(started));
        done["groundedness"] = match groundedness {
            Some(report) => serde_json::to_value(report).unwrap_or(Value::Null),
            None => Value::Null,
        };
    }

    state.metrics.queries_total.add(1);
    done["latency_ms"] = json!(elapsed_ms(started));
    send(&tx, sse_frame("done", &done)).await;
}

/// `POST /api/query/stream` — validates and checks corpus/rate limit BEFORE starting SSE.
pub fn stream_query(state: Arc<AppState>, tenant_id: String, request: QueryRequest) -> ApiResult<Response> {
    let started = Instant::now();
    let (question, top_k) = request.validate()?;
    check_query_rate_limit(&state, &tenant_id)?;
    ensure_retrieval_requirements(&state, &tenant_id, request.use_bm25.unwrap_or(false))?;

    let (tx, rx) = mpsc::channel::<Vec<u8>>(CHANNEL_CAPACITY);
    let view=crate::corpus::governed::view();
    tokio::spawn(crate::corpus::governed::VIEW.scope(view,
        produce(state, tenant_id, question, request, top_k, started, tx)));

    let stream = futures_util::stream::unfold(rx, |mut rx| async move {
        rx.recv()
            .await
            .map(|bytes| (Ok::<Vec<u8>, Infallible>(bytes), rx))
    });
    Ok((StatusCode::OK, sse_headers(), Body::from_stream(stream)).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_are_well_formed() {
        let frame = sse_frame("delta", &json!({ "content": "你\n好" }));
        assert_eq!(frame, "event: delta\ndata: {\"content\":\"你\\n好\"}\n\n");
        let parsed = parse_sse(&frame);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "delta");
        assert_eq!(parsed[0].1["content"], "你\n好");
    }

    #[test]
    fn parser_keeps_event_order_and_ignores_noise() {
        let body = concat!(
            "event: meta\ndata: {\"source_documents\":[]}\n\n",
            ": keep-alive\n\n",
            "event: delta\ndata: {\"content\":\"a\"}\n\n",
            "event: done\ndata: {\"answer\":\"a\"}\n\n",
        );
        let events = parse_sse(body);
        let names: Vec<&str> = events.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["meta", "delta", "done"]);
        assert_eq!(events[2].1["answer"], "a");
    }

    #[test]
    fn error_frames_carry_a_reference_not_a_cause() {
        let frame = error_frame_with_reference("Retrieval");
        let events = parse_sse(&frame);
        assert_eq!(events[0].0, "error");
        let detail = events[0].1["detail"].as_str().unwrap();
        assert!(detail.starts_with("Retrieval failed (Reference: "));
    }

    #[test]
    fn interrupted_error_frame_has_python_code_and_detail() {
        let err = ApiError::upstream("llm", "connection reset by peer http://secret-host");
        let frame = stream_generation_error_frame(&err);
        assert!(!frame.contains("secret-host"));
        let events = parse_sse(&frame);
        assert_eq!(events[0].1["code"], "interrupted");
    }

    #[tokio::test]
    async fn send_reports_a_disconnected_client() {
        let (tx, rx) = mpsc::channel(1);
        assert!(send(&tx, "first".to_string()).await);
        drop(rx);
        assert!(!send(&tx, "second".to_string()).await);
    }
}
