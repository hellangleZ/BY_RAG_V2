//! The `/api/query` pipeline: route → retrieve (+ graph) → rerank → answer → verify.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::clients::decision::{Groundedness, RoutingDecision};
use crate::clients::llm::{CompletionOptions, Message};
use crate::error::{ApiError, ApiResult};
use crate::fusion::FusedDoc;
use crate::graph::GraphContext;
use crate::metrics::Counter;
use crate::rate_limit::LimitClass;
use crate::retrieval::{self, Retrieval};
use crate::state::AppState;
use crate::util::{char_len, DEFAULT_TOP_K, MAX_QUESTION_CHARS, MAX_TOP_K};

/// Message returned when retrieval found nothing.
pub const NO_RESULTS_ANSWER: &str = "No relevant documents found for your query.";

/// `POST /api/query` body.
///
/// Unknown fields are rejected (`deny_unknown_fields`): the embedding endpoint
/// and other retrieval parameters are server-side configuration only.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryRequest {
    /// The question, 1–4000 characters, not blank.
    pub question: String,
    /// Optional vectorizer overrides (Python `vectorizer_params`; `query_prefix` is used for query embedding).
    #[serde(default)]
    pub vectorizer_params: Option<serde_json::Value>,
    /// Enable the lexical (BM25) channel.
    #[serde(default)]
    pub use_bm25: bool,
    /// Enable knowledge-graph context.
    #[serde(default)]
    pub use_graph: bool,
    /// Enable the cross-encoder reranker. `None` means "decide by routing / availability".
    #[serde(default)]
    pub use_rerank: Option<bool>,
    /// Ask the decision model which channels to use.
    #[serde(default)]
    pub auto_route: bool,
    /// Ask the decision model whether the answer is grounded.
    #[serde(default)]
    pub check_groundedness: bool,
    /// Number of chunks passed to the LLM, 1–20 (default 5).
    #[serde(default)]
    pub top_k: Option<u32>,
}

impl QueryRequest {
    /// Validate the request and return the trimmed question with the effective `top_k`.
    pub fn validate(&self) -> ApiResult<(String, u32)> {
        let question = self.question.trim();
        if question.is_empty() {
            return Err(ApiError::unprocessable("Question must not be blank."));
        }
        if char_len(question) > MAX_QUESTION_CHARS {
            return Err(ApiError::unprocessable(format!(
                "question must be at most {MAX_QUESTION_CHARS} characters."
            )));
        }
        let top_k = self.top_k.unwrap_or(DEFAULT_TOP_K);
        if !(1..=MAX_TOP_K).contains(&top_k) {
            return Err(ApiError::unprocessable(format!(
                "top_k must be between 1 and {MAX_TOP_K}."
            )));
        }
        Ok((question.to_string(), top_k))
    }
}

/// `POST /api/query` response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    /// The generated answer.
    pub answer: String,
    /// The chunks the answer was generated from.
    pub source_documents: Vec<FusedDoc>,
    /// Nearest stored questions, when the question channel ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub related_questions: Option<Value>,
    /// Graph context, when the graph channel ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_context: Option<GraphContext>,
    /// Whether graph context was actually included in the answer prompt.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graph_enhanced: Option<bool>,
    /// The routing verdict, when auto-routing was requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub routing_decision: Option<RoutingDecision>,
    /// The groundedness verdict, when requested and available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub groundedness: Option<Groundedness>,
    /// Whether the answer came from the cache.
    #[serde(default)]
    pub cache_hit: bool,
    /// End-to-end latency in milliseconds.
    #[serde(default)]
    pub latency_ms: f64,
    /// Channels that produced hits.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channels_used: Vec<String>,
    /// Retrieval channels that failed (fail-open), with the reason.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub channel_errors: Vec<String>,
}

/// The effective channel flags after routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    /// Use lexical search.
    pub use_bm25: bool,
    /// Use graph context.
    pub use_graph: bool,
    /// Use the reranker.
    pub use_rerank: bool,
}

/// First-stage candidate pool: `max(top_k * 3, 12)` capped at 100 when reranking, else `top_k`.
pub fn candidate_k(top_k: u32, rerank: bool) -> usize {
    if rerank {
        (top_k as usize * 3).clamp(12, 100)
    } else {
        top_k as usize
    }
}

/// Build the answer prompt (port of `answer_generator._build_answer_messages`).
pub fn answer_messages(question: &str, context: &str, graph_summary: Option<&str>) -> Vec<Message> {
    let mut sections = vec![format!("用户问题：{question}")];
    if let Some(summary) = graph_summary.filter(|summary| !summary.trim().is_empty()) {
        sections.push(format!("知识图谱上下文：\n{summary}"));
    }
    if !context.is_empty() {
        sections.push(format!("相关文档片段：\n{context}"));
    }
    let user_prompt = format!("{}\n\n请基于以上资料给出准确、清晰、结构化的回答：", sections.join("\n\n"));
    vec![
        Message::system(
            "你是一个严谨的知识库问答助手。请严格基于提供的相关文档片段和知识图谱上下文回答用户问题：\n\
             1. 优先整合多段证据给出完整、准确的回答；\n\
             2. 不要编造资料中未提及的事实，如资料不足请明确说明；\n\
             3. 使用与用户问题相同的语言回复，条理清晰、重点突出。",
        ),
        Message::user(user_prompt),
    ]
}

/// Join the chunk texts into the answer context.
pub fn build_context(documents: &[FusedDoc]) -> String {
    documents
        .iter()
        .map(|doc| doc.text.as_str())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// The result of the stages that precede answer generation.
#[derive(Debug)]
pub struct Prepared {
    /// Effective channel flags.
    pub route: Route,
    /// The routing verdict, when one was obtained.
    pub routing_decision: Option<RoutingDecision>,
    /// First-stage retrieval (after reranking when enabled).
    pub retrieval: Retrieval,
    /// Graph context, when the graph channel ran.
    pub graph_context: Option<GraphContext>,
    /// Whether graph context was found.
    pub graph_enhanced: bool,
}

/// Run routing, retrieval (+ graph in parallel) and reranking.
pub async fn prepare(state: &AppState, tenant_id: &str, question: &str, request: &QueryRequest, top_k: u32) -> ApiResult<Prepared> {
    let bm25_available = state
        .corpus
        .get(tenant_id, false)?
        .map(|corpus| corpus.chunk_count().unwrap_or(0) > 0)
        .unwrap_or(false);
    let graph_available = if request.auto_route {
        state.neo4j.is_reachable().await
    } else {
        false
    };
    let rerank_available = state.rerank.is_configured();

    let mut route = Route {
        use_bm25: request.use_bm25,
        use_graph: request.use_graph,
        use_rerank: request.use_rerank.unwrap_or(rerank_available),
    };
    let mut routing_decision = None;
    if request.auto_route && state.decision.is_configured() {
        let decision = state
            .decision
            .route_query(question, bm25_available, graph_available, rerank_available)
            .await;
        match decision {
            Some(decision) => {
                state.metrics.decision_calls_total.add(1);
                // An explicit client choice wins over the router for reranking.
                route.use_bm25 |= decision.use_bm25;
                route.use_graph |= decision.use_graph;
                if request.use_rerank.is_none() {
                    route.use_rerank = decision.use_rerank;
                }
                routing_decision = Some(decision);
            }
            None => {
                state.metrics.decision_failures_total.add(1);
                tracing::info!("no routing decision available; using the requested defaults");
            }
        }
    }
    if route.use_graph && !state.neo4j.is_configured() {
        route.use_graph = false;
    }
    if route.use_rerank && !rerank_available {
        route.use_rerank = false;
    }

    let pool = candidate_k(top_k, route.use_rerank);
    let query_prefix = query_prefix_of(request);
    let (retrieval, graph_context) = tokio::join!(
        retrieval::retrieve_with_prefix(state, tenant_id, question, pool, route.use_bm25, query_prefix.as_deref()),
        async {
            if route.use_graph {
                let service = crate::graph::GraphService::new(&state.neo4j, &state.config.graph);
                service.context_for_question(tenant_id, question).await
            } else {
                GraphContext::default()
            }
        }
    );
    let mut retrieval = retrieval?;
    let graph_context = if graph_context.is_empty() { None } else { Some(graph_context) };
    if graph_context.is_some() {
        state.metrics.graph_context_total.add(1);
    }

    if route.use_rerank && !retrieval.documents.is_empty() {
        state.metrics.rerank_calls_total.add(1);
        let reranked = state
            .rerank
            .rerank(question, retrieval.documents.clone(), top_k as usize)
            .await;
        let fell_back = reranked.iter().all(|doc| doc.rerank_score.is_none());
        if fell_back {
            state.metrics.rerank_failures_total.add(1);
        }
        retrieval.documents = reranked;
    } else {
        retrieval.documents.truncate(top_k as usize);
    }

    Ok(Prepared {
        route,
        routing_decision,
        retrieval,
        graph_enhanced: graph_context.as_ref().is_some_and(|context| context.summary.is_some()),
        graph_context,
    })
}

/// Generate the answer for a prepared retrieval.
pub async fn generate_answer(state: &AppState, question: &str, prepared: &Prepared) -> ApiResult<String> {
    if prepared.retrieval.is_empty() && !prepared.graph_enhanced {
        return Ok(NO_RESULTS_ANSWER.to_string());
    }
    let context = build_context(&prepared.retrieval.documents);
    let summary = prepared
        .graph_context
        .as_ref()
        .and_then(|context| context.summary.as_deref());
    let options = CompletionOptions {
        max_tokens: state.config.llm.answer_max_tokens,
        temperature: 0.3,
        json_object: false,
    };
    let completion = state.llm.complete(&answer_messages(question, &context, summary), &options).await?;
    Ok(completion.text)
}

/// The evidence shown to the groundedness check.
pub fn groundedness_evidence(prepared: &Prepared) -> String {
    let context = build_context(&prepared.retrieval.documents);
    match prepared
        .graph_context
        .as_ref()
        .and_then(|graph| graph.summary.as_deref())
    {
        Some(summary) if !context.is_empty() => format!("{summary}\n\n{context}"),
        Some(summary) => summary.to_string(),
        None => context,
    }
}

/// Check whether the answer is grounded in the evidence (fail-open: `None` when unavailable).
pub async fn check_groundedness(state: &AppState, question: &str, prepared: &Prepared, answer: &str) -> Option<Groundedness> {
    let evidence = groundedness_evidence(prepared);
    let verdict = state.decision.check_groundedness(question, &evidence, answer).await;
    if verdict.is_some() {
        state.metrics.decision_calls_total.add(1);
    } else if state.decision.is_configured() {
        state.metrics.decision_failures_total.add(1);
    }
    verdict
}

/// Flags that take part in the cache key.
pub fn cache_flags(request: &QueryRequest, top_k: u32) -> String {
    let vp = request.vectorizer_params.as_ref().map(|v| v.to_string()).unwrap_or_default();
    format!(
        "bm25={};graph={};rerank={:?};route={};ground={};k={};vp={}",
        request.use_bm25,
        request.use_graph,
        request.use_rerank,
        request.auto_route,
        request.check_groundedness,
        top_k,
        vp
    )
}

/// Extract optional `query_prefix` from `vectorizer_params` if present and a string.
pub fn query_prefix_of(request: &QueryRequest) -> Option<String> {
    request
        .vectorizer_params
        .as_ref()
        .and_then(|v| v.get("query_prefix"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .filter(|s| !s.is_empty())
}

/// Assemble the response body (without `cache_hit` / `latency_ms`).
pub fn response_body(answer: String, prepared: &Prepared, groundedness: Option<Groundedness>) -> Value {
    let related_questions = retrieval::related_questions_value(&prepared.retrieval.related_questions);
    let mut body = serde_json::json!({
        "answer": answer,
        "source_documents": prepared.retrieval.documents,
        "cache_hit": false,
        "channels_used": prepared.retrieval.channels_used,
        "channel_errors": prepared.retrieval.channel_errors,
    });
    let object = body.as_object_mut().expect("json object");
    if let Some(related_questions) = related_questions {
        object.insert("related_questions".to_string(), related_questions);
    }
    if prepared.route.use_graph {
        object.insert(
            "graph_context".to_string(),
            serde_json::to_value(prepared.graph_context.as_ref()).unwrap_or(Value::Null),
        );
        object.insert("graph_enhanced".to_string(), Value::Bool(prepared.graph_enhanced));
    }
    if let Some(decision) = &prepared.routing_decision {
        object.insert(
            "routing_decision".to_string(),
            serde_json::to_value(decision).unwrap_or(Value::Null),
        );
    }
    if let Some(groundedness) = groundedness {
        object.insert(
            "groundedness".to_string(),
            serde_json::to_value(&groundedness).unwrap_or(Value::Null),
        );
    }
    body
}

/// Ensure the tenant has a built local corpus (mirrors Python `Missing required files` -> HTTP 400).
pub fn ensure_corpus_ready(state: &AppState, tenant_id: &str) -> ApiResult<()> {
    let corpus_path = state.corpus.corpus_path(tenant_id)?;
    if !corpus_path.exists() {
        return Err(ApiError::bad_request(
            "Missing required files: corpus index. Please rebuild the database.",
        ));
    }
    Ok(())
}

/// `POST /api/query`.
pub async fn run_query(state: &AppState, tenant_id: &str, request: &QueryRequest) -> ApiResult<QueryResponse> {
    let started = Instant::now();
    let (question, top_k) = request.validate()?;
    state.rate_limiter.check(LimitClass::Query, tenant_id)?;
    ensure_corpus_ready(state, tenant_id)?;

    let corpus_ver = state.corpus_versions.get_async(tenant_id).await;
    let flags = format!("v{corpus_ver};{}", cache_flags(request, top_k));
    let cache_key = crate::cache::AnswerCache::key(tenant_id, &question, &flags);
    if let Some(key) = cache_key.as_deref() {
        if let Some(cached) = state.cache.get(key).await {
        state.metrics.cache_hits_total.add(1);
        state.metrics.queries_total.add(1);
        let mut body = cached;
        if let Some(object) = body.as_object_mut() {
            object.insert("cache_hit".to_string(), Value::Bool(true));
            object.insert(
                "latency_ms".to_string(),
                serde_json::json!(round_ms(started.elapsed().as_secs_f64() * 1000.0)),
            );
        }
        return serde_json::from_value(body)
            .map_err(|err| ApiError::internal("deserialize cached answer", err));
        }
    }

    let prepared = prepare(state, tenant_id, &question, request, top_k).await?;
    state
        .metrics
        .retrieval_results_total
        .add(prepared.retrieval.documents.len() as u64);
    let answer = generate_answer(state, &question, &prepared).await?;
    let groundedness = if request.check_groundedness {
        check_groundedness(state, &question, &prepared, &answer).await
    } else {
        None
    };

    let mut body = response_body(answer, &prepared, groundedness);
    if let (Some(key), Some(object)) = (cache_key, body.as_object_mut()) {
        object.insert(
            "latency_ms".to_string(),
            serde_json::json!(round_ms(started.elapsed().as_secs_f64() * 1000.0)),
        );
        state.cache.insert(key, body.clone()).await;
    }
    state.metrics.queries_total.add(1);

    let mut response: QueryResponse = serde_json::from_value(body)
        .map_err(|err| ApiError::internal("serialize query response", err))?;
    response.latency_ms = round_ms(started.elapsed().as_secs_f64() * 1000.0);
    Ok(response)
}

fn round_ms(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(question: &str) -> QueryRequest {
        QueryRequest {
            question: question.to_string(),
            vectorizer_params: None,
            use_bm25: false,
            use_graph: false,
            use_rerank: None,
            auto_route: false,
            check_groundedness: false,
            top_k: None,
        }
    }

    #[test]
    fn question_is_trimmed_and_validated() {
        assert_eq!(request("  hello  ").validate().unwrap(), ("hello".to_string(), 5));
        assert!(request("   ").validate().is_err());
        let long = "x".repeat(MAX_QUESTION_CHARS + 1);
        assert!(request(&long).validate().is_err());
        let exact = "x".repeat(MAX_QUESTION_CHARS);
        assert!(request(&exact).validate().is_ok());
    }

    #[test]
    fn top_k_bounds_are_enforced() {
        let mut req = request("q");
        req.top_k = Some(0);
        assert!(req.validate().is_err());
        req.top_k = Some(21);
        assert!(req.validate().is_err());
        req.top_k = Some(20);
        assert_eq!(req.validate().unwrap().1, 20);
        req.top_k = Some(1);
        assert_eq!(req.validate().unwrap().1, 1);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let with_vp = r#"{"question":"q","vectorizer_params":{"query_prefix":"Query: "}}"#;
        let parsed_vp: QueryRequest = serde_json::from_str(with_vp).unwrap();
        assert!(parsed_vp.vectorizer_params.is_some(), "Python accepts vectorizer_params");
        let body = r#"{"question":"q","unexpected_param":1}"#;
        let error = serde_json::from_str::<QueryRequest>(body).unwrap_err();
        assert!(error.to_string().contains("unexpected_param"), "{error}");

        let ok = r#"{"question":"q","use_bm25":true,"top_k":3}"#;
        let parsed: QueryRequest = serde_json::from_str(ok).unwrap();
        assert!(parsed.use_bm25);
        assert_eq!(parsed.top_k, Some(3));
    }

    #[test]
    fn candidate_pool_widens_only_for_reranking() {
        assert_eq!(candidate_k(5, false), 5);
        assert_eq!(candidate_k(5, true), 15);
        assert_eq!(candidate_k(1, true), 12);
        assert_eq!(candidate_k(20, true), 60);
        assert_eq!(candidate_k(40, true), 100);
    }

    #[test]
    fn answer_prompt_contains_question_context_and_graph() {
        let messages = answer_messages("问题", "片段", Some("图谱"));
        assert_eq!(messages.len(), 2);
        assert!(messages[1].content.contains("用户问题：问题"));
        assert!(messages[1].content.contains("知识图谱上下文：\n图谱"));
        assert!(messages[1].content.contains("相关文档片段：\n片段"));
        let without_graph = answer_messages("q", "c", None);
        assert!(!without_graph[1].content.contains("知识图谱上下文"));
        assert!(without_graph[0].content.contains("不要编造"));
    }

    #[test]
    fn context_joins_non_empty_texts() {
        let docs = vec![
            FusedDoc {
                id: "a".into(),
                text: "one".into(),
                source: None,
                distance: None,
                question_distance: None,
                bm25_score: None,
                rrf_score: 0.1,
                rerank_score: None,
                matched_via: vec!["bm25".into()],
            },
            FusedDoc {
                id: "b".into(),
                text: String::new(),
                source: None,
                distance: None,
                question_distance: None,
                bm25_score: None,
                rrf_score: 0.1,
                rerank_score: None,
                matched_via: vec!["bm25".into()],
            },
            FusedDoc {
                id: "c".into(),
                text: "two".into(),
                source: None,
                distance: None,
                question_distance: None,
                bm25_score: None,
                rrf_score: 0.1,
                rerank_score: None,
                matched_via: vec!["bm25".into()],
            },
        ];
        assert_eq!(build_context(&docs), "one\n\ntwo");
    }

    #[test]
    fn cache_flags_distinguish_requests() {
        let base = cache_flags(&request("q"), 5);
        let mut other = request("q");
        other.use_graph = true;
        assert_ne!(base, cache_flags(&other, 5));
        other.use_graph = false;
        other.top_k = Some(7);
        assert_ne!(base, cache_flags(&other, 7));
        other.top_k = None;
        other.check_groundedness = true;
        assert_ne!(base, cache_flags(&other, 5));
    }

    #[test]
    fn response_body_omits_absent_optional_sections() {
        let prepared = Prepared {
            route: Route {
                use_bm25: false,
                use_graph: false,
                use_rerank: false,
            },
            routing_decision: None,
            retrieval: Retrieval::default(),
            graph_context: None,
            graph_enhanced: false,
        };
        let body = response_body("answer".to_string(), &prepared, None);
        assert_eq!(body["answer"], "answer");
        assert_eq!(body["cache_hit"], false);
        assert!(body.get("graph_context").is_none());
        assert!(body.get("routing_decision").is_none());
        assert!(body.get("groundedness").is_none());
        assert!(body.get("related_questions").is_none());
    }
}
