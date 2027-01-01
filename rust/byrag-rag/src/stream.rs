//! SSE streaming Q&A (`POST /api/query/stream`).
//!
//! Emits `meta` (sources, routing, graph context), then one `delta` per text
//! chunk from the LLM, then `done` (full answer, optional groundedness,
//! latency). Validation and rate-limit failures are ordinary JSON errors, sent
//! before the stream starts. Once the stream has started the status is fixed at
//! 200 and later failures arrive as an `error` event.
//!
//! The frames are produced by a spawned task and handed to the response through
//! a bounded channel, so a slow client throttles generation instead of
//! buffering the whole answer in memory.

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
use crate::error::ApiResult;
use crate::metrics::Counter;
use crate::pipeline::{
    answer_messages, build_context, check_groundedness, prepare, QueryRequest, NO_RESULTS_ANSWER,
};
use crate::rate_limit::LimitClass;
use crate::retrieval;
use crate::state::AppState;

/// Frames buffered between the producer task and the client.
const CHANNEL_CAPACITY: usize = 16;

/// Headers that keep proxies from buffering an SSE response.
fn sse_headers() -> [(header::HeaderName, &'static str); 3] {
    [
        (header::CONTENT_TYPE, "text/event-stream"),
        (header::CACHE_CONTROL, "no-cache"),
        (header::HeaderName::from_static("x-accel-buffering"), "no"),
    ]
}

/// Render one SSE frame: `event: <name>\ndata: <json>\n\n`.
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

/// An `error` frame that names the stage and a reference, never the cause.
fn error_frame(stage: &str) -> String {
    let reference = uuid::Uuid::new_v4().simple().to_string();
    sse_frame(
        "error",
        &json!({ "detail": format!("{stage} failed (Reference: {reference})") }),
    )
}

fn elapsed_ms(started: Instant) -> f64 {
    (started.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0
}

/// Send one frame; `false` means the client is gone and production should stop.
async fn send(tx: &mpsc::Sender<Vec<u8>>, frame: String) -> bool {
    tx.send(frame.into_bytes()).await.is_ok()
}

/// Produce the SSE frames for one query. Returns when the answer is complete or
/// the client has disconnected.
async fn produce(
    state: Arc<AppState>,
    tenant_id: String,
    question: String,
    request: QueryRequest,
    top_k: u32,
    started: Instant,
    tx: mpsc::Sender<Vec<u8>>,
) {
    let prepared = match prepare(&state, &tenant_id, &question, &request, top_k).await {
        Ok(prepared) => prepared,
        Err(error) => {
            tracing::error!(error = %error, "streaming retrieval failed");
            send(&tx, error_frame("Retrieval")).await;
            return;
        }
    };
    state
        .metrics
        .retrieval_results_total
        .add(prepared.retrieval.documents.len() as u64);

    let use_graph = prepared.route.use_graph;
    let meta = json!({
        "source_documents": prepared.retrieval.documents,
        "related_questions": retrieval::related_questions_value(&prepared.retrieval.related_questions),
        "graph_context": if use_graph { prepared.graph_context.as_ref() } else { None },
        "graph_enhanced": if use_graph { Some(prepared.graph_enhanced) } else { None },
        "routing_decision": prepared.routing_decision,
        "channels_used": prepared.retrieval.channels_used,
        "channel_errors": prepared.retrieval.channel_errors,
    });
    if !send(&tx, sse_frame("meta", &meta)).await {
        return;
    }

    if prepared.retrieval.is_empty() && !prepared.graph_enhanced {
        state.metrics.queries_total.add(1);
        if !send(&tx, sse_frame("delta", &json!({ "content": NO_RESULTS_ANSWER }))).await {
            return;
        }
        let done = json!({ "answer": NO_RESULTS_ANSWER, "latency_ms": elapsed_ms(started) });
        send(&tx, sse_frame("done", &done)).await;
        return;
    }

    let context = build_context(&prepared.retrieval.documents);
    let summary = prepared
        .graph_context
        .as_ref()
        .and_then(|graph| graph.summary.as_deref());
    let options = CompletionOptions {
        max_tokens: state.config.llm.answer_max_tokens,
        temperature: 0.3,
        json_object: false,
    };
    let messages = answer_messages(&question, &context, summary);
    let mut deltas = match state.llm.stream(&messages, &options).await {
        Ok(deltas) => deltas,
        Err(error) => {
            tracing::error!(error = %error, "streaming answer generation failed");
            send(&tx, error_frame("Answer generation")).await;
            return;
        }
    };

    let mut answer = String::new();
    while let Some(item) = deltas.next().await {
        match item {
            Ok(delta) => {
                answer.push_str(&delta);
                if !send(&tx, sse_frame("delta", &json!({ "content": delta }))).await {
                    return;
                }
            }
            Err(error) => {
                tracing::error!(error = %error, "streaming answer generation failed");
                send(&tx, error_frame("Answer generation")).await;
                return;
            }
        }
    }

    state.metrics.queries_total.add(1);
    let groundedness = if request.check_groundedness {
        check_groundedness(&state, &question, &prepared, &answer).await
    } else {
        None
    };
    let mut done = json!({
        "answer": answer,
        "latency_ms": elapsed_ms(started),
    });
    if let Some(groundedness) = groundedness {
        done["groundedness"] = serde_json::to_value(&groundedness).unwrap_or(Value::Null);
    }
    send(&tx, sse_frame("done", &done)).await;
}

/// `POST /api/query/stream`.
///
/// The shared state is an `Arc` owned by the caller; this function takes it by
/// value so the producer task can outlive the request handler.
pub fn stream_query(state: Arc<AppState>, tenant_id: String, request: QueryRequest) -> ApiResult<Response> {
    let started = Instant::now();
    let (question, top_k) = request.validate()?;
    state.rate_limiter.check(LimitClass::Query, tenant_id.as_str())?;
    crate::pipeline::ensure_corpus_ready(&state, &tenant_id)?;

    let (tx, rx) = mpsc::channel::<Vec<u8>>(CHANNEL_CAPACITY);
    tokio::spawn(async move {
        produce(state, tenant_id, question, request, top_k, started, tx).await;
    });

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
        let frame = error_frame("Retrieval");
        let events = parse_sse(&frame);
        assert_eq!(events[0].0, "error");
        let detail = events[0].1["detail"].as_str().unwrap();
        assert!(detail.starts_with("Retrieval failed (Reference: "));
    }

    #[tokio::test]
    async fn send_reports_a_disconnected_client() {
        let (tx, rx) = mpsc::channel(1);
        assert!(send(&tx, "first".to_string()).await);
        drop(rx);
        assert!(!send(&tx, "second".to_string()).await);
    }
}
