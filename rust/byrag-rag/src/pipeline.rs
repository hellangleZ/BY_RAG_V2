//! `/api/retrieve` and `/api/query` pipelines (port of feat `core_logic.py` and `api.py`):
//! route → parallel (embedding + route) & (retrieval + graph) → rerank → answer → optional grounding.

use std::collections::BTreeMap;
use std::time::Instant;

use serde_json::{json, Value};

use crate::clients::llm::CompletionOptions;
use crate::config::DecisionConfig;
use crate::decision_client::{self, ChannelSelection};
use crate::error::{ApiError, ApiResult};
use crate::fusion::FusedDoc;
use crate::graph::{Entity, GraphContext, GraphService, Relation};
use crate::grounding::GroundingReport;
use crate::metrics::Counter;
use crate::rate_limit::LimitClass;
use crate::retrieval::{self, DocumentSource, Retrieval};
use crate::state::AppState;

pub use crate::query_models::{
    answer_messages, build_context, build_context_sources, cache_flags, RetrieveRequest, QueryRequest,
    QueryResponse, RetrieveResponse, GraphContextPayload,
};

/// Message returned when retrieval found nothing (`core_logic.py`).
pub const NO_RESULTS_ANSWER: &str = "No relevant documents found for your query.";
/// Default answer shown when the pipeline produced none.
pub const DEFAULT_NO_ANSWER: &str = "No answer found.";

/// First-stage candidate pool cap (PR #2 merged `retriever.MAX_CANDIDATE_K`).
pub const MAX_CANDIDATE_K: usize = 100;

/// Candidate pool widens for reranking: `max(top_k * 3, 12)` capped at `MAX_CANDIDATE_K` (PR #2 merged).
pub fn candidate_k(top_k: u32, rerank: bool) -> usize {
    if rerank {
        (top_k as usize * 3).clamp(12, MAX_CANDIDATE_K)
    } else {
        top_k as usize
    }
}

/// The result of routing + retrieval (+ graph) + reranking (`_prepare_retrieval_and_graph`).
#[derive(Debug, Clone)]
pub struct Prepared {
    /// Routing verdict with post-observation statuses (`route_source`, `graph_status`, `graph_reason`, `rerank_status`).
    pub routing: ChannelSelection,
    /// First-stage retrieval result (RRF order, pre-rerank candidate pool).
    pub retrieval: Retrieval,
    /// Final documents after reranking and `top_k` truncation.
    pub documents: Vec<DocumentSource>,
    /// Graph context (`Some` only when entities or relations exist; `summary` optional).
    pub graph_context: Option<GraphContext>,
    /// Graph summary text (`None` when empty/unavailable).
    pub graph_summary: Option<String>,
    /// Effective graph flag (the routing decision `use_graph`, Python `effective_graph`).
    pub effective_graph: bool,
    /// Per-stage timings in ms so far.
    pub timings_ms: BTreeMap<String, f64>,
}

impl Prepared {
    /// Whether retrieval + graph found nothing (`core_logic.py:507`).
    pub fn has_no_evidence(&self) -> bool {
        self.documents.is_empty() && self.retrieval.related_questions.is_empty() && self.graph_summary.is_none()
    }

    /// Public `retrieval_metadata(prep)` dictionary used by `/api/retrieve`, `/api/query` and SSE `meta`.
    pub fn retrieval_metadata(&self) -> Value {
        let related = retrieval::related_questions_value(&self.retrieval.related_questions);
        let graph_context = self
            .graph_context
            .as_ref()
            .map(|g| serde_json::to_value(GraphContextPayload::from(g.clone())).unwrap_or(Value::Null))
            .unwrap_or(Value::Null);
        // Python: `result.get("graph_enhanced", bool(graph and graph.get("summary")))`.
        let graph_enhanced = self.graph_summary.is_some();
        json!({
            "source_documents": self.documents,
            "related_questions": related,
            "graph_context": graph_context,
            "graph_enhanced": graph_enhanced,
            "routing_decision": self.routing,
            "timings_ms": self.timings_ms,
            "channels_used": self.retrieval.channels_used,
            "channel_errors": self.retrieval.channel_errors,
        })
    }
}

/// Run parallel routing + query embedding (1s route deadline), then parallel retrieval + graph, then rerank.
pub async fn prepare(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    request: &RetrieveRequest,
) -> ApiResult<Prepared> {
    for _ in 0..2 {
        let before = publication_epoch(state, tenant_id)?;
        let view=crate::corpus::governed::view();
        let select=||->ApiResult<crate::corpus::governed::Selection>{
            match state.corpus.get(tenant_id,false)? {
                Some(db)=>db.selection(&view),
                None=>Ok(Default::default()),
            }
        };
        let selection=select()?;
        let mut result = prepare_once(state, tenant_id, question, request, &selection).await?;
        if select()? != selection {continue;}
        for hit in &mut result.documents {
            if let Some(key)=hit.id.as_deref().and_then(|s|s.strip_prefix("controlled:")){
                let (rev,index)=key.split_once(':').ok_or_else(||ApiError::conflict("Invalid passage"))?;
                let a=selection.get(rev).ok_or_else(||ApiError::conflict("Publication changed"))?;
                hit.document_id=a.doc.clone();
                hit.document_version=Some(a.version);
                hit.document_revision=Some(a.revision.clone());
                hit.chunk_index=index.parse().ok();
                hit.publication=Some(json!({"release_id":a.release,"scope":a.scope,"starts_ms":a.starts,"ends_ms":a.ends}));
            }
        }
        if before.is_some() {
            let Some(corpus) = state.corpus.get(tenant_id, false)? else { continue };
            if !corpus.stamp(&mut result.documents)? { continue; }
        }
        if before == publication_epoch(state, tenant_id)? {
            return Ok(result);
        }
    }
    Err(ApiError::conflict("Corpus changed during retrieval. Retry the question."))
}

fn publication_epoch(state: &AppState, tenant: &str) -> ApiResult<Option<String>> {
    match state.corpus.get(tenant, false)? {
        Some(corpus) => corpus.epoch(),
        None => Ok(None),
    }
}

async fn prepare_once(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    request: &RetrieveRequest,
    selected: &crate::corpus::governed::Selection,
) -> ApiResult<Prepared> {
    let top_k = request.validated_top_k()? as usize;
    let use_bm25_flag = request.use_bm25.unwrap_or(false);
    let use_graph_flag = request.use_graph.unwrap_or(false);
    let auto_route = request.auto_route;

    let has_corpus = state
        .corpus
        .get(tenant_id, false)?
        .map(|corpus| corpus.chunk_count().unwrap_or(0) > 0)
        .unwrap_or(false);

    let bm25_available = has_corpus || !selected.is_empty();
    let rerank_available = state.rerank.is_configured();
    let decision_cfg = decision_client::config_for(state);
    let decision_configured = decision_cfg.url.as_deref().is_some_and(|u| !u.trim().is_empty());

    let mut timings_ms: BTreeMap<String, f64> = BTreeMap::new();

    // --- route (+ embedding) -------------------------------------------------
    let embed_future = async {
        if state.qdrant.is_configured() {
            let started = Instant::now();
            let res = retrieval::embed_query_text(state, question).await;
            timings_ms.insert("embedding".to_string(), elapsed_ms(started));
            res
        } else {
            Ok(None)
        }
    };

    let mut select_input = decision_client::SelectChannelsInput {
        auto: auto_route,
        bm25: use_bm25_flag,
        graph: use_graph_flag,
        rerank: request.use_rerank,
        bm25_available,
        rerank_available,
        skip_remote: false,
        question,
    };

    let (vector, route): (ApiResult<Option<Vec<f32>>>, ChannelSelection) =
        if auto_route && decision_configured {
            let remote_route = async {
                let inner_started = Instant::now();
                let sel = decision_client::select_channels_with(&decision_cfg, &select_input).await;
                (sel, elapsed_ms(inner_started))
            };
            let (embed_res, route_res) = tokio::join!(
                embed_future,
                tokio::time::timeout(std::time::Duration::from_secs(1), remote_route)
            );
            let route = match route_res {
                Ok((sel, inner_ms)) => {
                    timings_ms.insert("route".to_string(), inner_ms);
                    sel
                }
                Err(_) => {
                    // Deadline elapsed: choose locally without waiting for the remote decision.
                    select_input.skip_remote = true;
                    let fallback = decision_client::select_channels_with(
                        &DecisionConfig {
                            url: None,
                            ..decision_cfg.clone()
                        },
                        &select_input,
                    )
                    .await;
                    let mut fallback = fallback;
                    fallback.route_source = "fallback".to_string();
                    timings_ms.insert("route".to_string(), 1000.0);
                    fallback
                }
            };
            (embed_res, route)
        } else {
            let route = decision_client::select_channels_with(&decision_cfg, &select_input).await;
            (embed_future.await, route)
        };

    let pool = candidate_k(top_k as u32, route.use_rerank);

    // --- parallel retrieval + graph -------------------------------------------
    let graph_enabled = route.use_graph;
    let graph_future = async {
        if graph_enabled {
            let started = Instant::now();
            let outcome = fetch_graph_context(state, tenant_id, question).await;
            (outcome, Some(elapsed_ms(started)))
        } else {
            (GraphLookup::Skipped, None)
        }
    };
    let query_vector=vector.as_ref().ok().and_then(|v|v.clone());
    let retrieval_started = Instant::now();
    let (retrieval_res, (graph_outcome, graph_elapsed)) = tokio::join!(
        retrieval::retrieve_prepared(state, tenant_id, question, pool, route.use_bm25, vector),
        graph_future,
    );
    timings_ms.insert("retrieval".to_string(), elapsed_ms(retrieval_started));
    if let Some(graph_ms) = graph_elapsed {
        timings_ms.insert("graph".to_string(), graph_ms);
    }
    let mut candidates = retrieval_res?;
    if !selected.is_empty() {
        let db=state.corpus.get(tenant_id,false)?.ok_or_else(||ApiError::conflict("Corpus changed"))?;
        let visible=selected.clone();
        let text=question.to_owned();
        let lexical=route.use_bm25;
        let channels=crate::util::blocking(move||db.search_selected(&visible,&text,query_vector.as_deref(),lexical,pool)).await?;
        for channel in channels {
            if let Some(existing)=candidates.channels.iter_mut().find(|c|c.name==channel.name) {
                existing.hits.extend(channel.hits);
                existing.hits.sort_by(|l,r|match existing.name {
                    "bm25"=>r.bm25_score.partial_cmp(&l.bm25_score),
                    "question_vector"=>l.question_distance.partial_cmp(&r.question_distance),
                    _=>l.distance.partial_cmp(&r.distance),
                }.unwrap_or(std::cmp::Ordering::Equal));
            }
        }
    }

    let (graph_lookup_failed, graph_context_inner, graph_summary) = match graph_outcome {
        GraphLookup::Skipped => (false, None, None),
        GraphLookup::Unavailable => (true, None, None),
        GraphLookup::Found(ctx) => {
            let summary = ctx.summary.clone().filter(|s| !s.trim().is_empty());
            (false, Some(ctx), summary)
        }
    };

    if let Some(ctx) = graph_context_inner.as_ref() {
        let started = Instant::now();
        candidates
            .expand_graph(state, tenant_id, question, ctx)
            .await;
        timings_ms.insert("graph_documents".to_string(), elapsed_ms(started));
    }
    let retrieval = candidates.finish();

    // --- rerank ---------------------------------------------------------------
    let mut routing = route;
    let documents: Vec<DocumentSource> = if routing.use_rerank && !retrieval.documents.is_empty() {
        state.metrics.rerank_calls_total.add(1);
        let rerank_started = Instant::now();
        let reranked = retrieval::rerank_documents(state, question, retrieval.documents.clone(), top_k).await;
        timings_ms.insert("rerank".to_string(), elapsed_ms(rerank_started));
        let applied = !reranked.is_empty() && reranked.iter().all(|doc| doc.rerank_score.is_some());
        routing.use_rerank = applied;
        routing.rerank_status = if applied { "applied" } else { "fallback" }.to_string();
        if !applied {
            state.metrics.rerank_failures_total.add(1);
        }
        retrieval::apply_final_order(&retrieval, reranked)
    } else {
        if routing.use_rerank {
            routing.use_rerank = false;
        }
        let truncated: Vec<FusedDoc> = retrieval.documents.iter().take(top_k).cloned().collect();
        retrieval::apply_final_order(&retrieval, truncated)
    };

    routing.graph_status = if !routing.use_graph {
        "skipped"
    } else if graph_lookup_failed {
        "unavailable"
    } else if graph_summary.is_some() {
        "hit"
    } else {
        "no_match"
    }
    .to_string();

    Ok(Prepared {
        effective_graph: routing.use_graph,
        routing,
        retrieval,
        documents,
        graph_context: graph_context_inner,
        graph_summary,
        timings_ms,
    })
}

/// Outcome of the optional graph lookup (mirrors `core_logic._get_graph_context` returning `{}` on failure).
enum GraphLookup {
    /// Graph channel was not requested.
    Skipped,
    /// Graph was requested but Neo4j is unreachable or the query failed (`{}` in Python).
    Unavailable,
    /// Graph lookup succeeded (may have zero entities/relations and `summary: None`).
    Found(GraphContext),
}

async fn fetch_graph_context(state: &AppState, tenant_id: &str, question: &str) -> GraphLookup {
    if !state.neo4j.is_reachable().await {
        return GraphLookup::Unavailable;
    }
    let service = GraphService::new(&state.neo4j, &state.config.graph);
    let keywords = crate::graph::extract_keywords(question);
    if keywords.is_empty() {
        return GraphLookup::Found(GraphContext::default());
    }
    let mut entities: Vec<Entity> = Vec::new();
    for keyword in keywords.iter().take(6) {
        match service.search(tenant_id, keyword, 5).await {
            Ok(rows) => entities.extend(rows),
            Err(error) => {
                tracing::warn!(error = %error, "graph entity search failed");
                return GraphLookup::Unavailable;
            }
        }
    }
    let entities = crate::graph::dedupe_entities(entities);
    if entities.is_empty() {
        return GraphLookup::Found(GraphContext::default());
    }
    let mut relations: Vec<Relation> = Vec::new();
    for entity in entities.iter().take(state.config.graph.max_seeds.max(1)) {
        match service.relations(tenant_id, &entity.name).await {
            Ok(rows) => relations.extend(rows.into_iter().take(10)),
            Err(error) => {
                tracing::warn!(error = %error, "graph relation lookup failed");
                return GraphLookup::Unavailable;
            }
        }
    }
    let mut relations = crate::graph::dedupe_relations(relations);
    relations.truncate(15);
    let entities: Vec<Entity> = entities.into_iter().take(10).collect();
    let summary = crate::graph::summarize(&entities, &relations, &state.config.graph);
    GraphLookup::Found(GraphContext { entities, relations, summary })
}

/// Build the evidence context string used for generation & grounding.
pub fn answer_context(prepared: &Prepared) -> String {
    build_context_sources(&prepared.documents)
}

/// Generate a complete answer for a prepared retrieval (calls the LLM unless there is no evidence).
pub async fn generate_answer(state: &AppState, question: &str, prepared: &Prepared) -> ApiResult<String> {
    generate_answer_with_effort(state, question, prepared, None).await
}

pub(crate) async fn generate_answer_with_effort(
    state: &AppState,
    question: &str,
    prepared: &Prepared,
    reasoning_effort: Option<String>,
) -> ApiResult<String> {
    if prepared.has_no_evidence() {
        return Ok(NO_RESULTS_ANSWER.to_string());
    }
    let context = answer_context(prepared);
    let options = CompletionOptions {
        reasoning_effort,
        max_tokens: state.config.llm.answer_max_tokens,
        temperature: 0.3,
        json_object: false,
    };
    let completion = state
        .llm
        .complete(&answer_messages(question, &context, prepared.graph_summary.as_deref()), &options)
        .await?;
    Ok(completion.text)
}

/// Run claim-level groundedness verification (`grounding.py` via `decision_client.check_groundedness`).
pub async fn check_groundedness(
    state: &AppState,
    question: &str,
    prepared: &Prepared,
    answer: &str,
) -> Option<GroundingReport> {
    let cfg = decision_client::config_for(state);
    if cfg.url.as_deref().unwrap_or("").trim().is_empty() || answer.is_empty() {
        return None;
    }
    let context = answer_context(prepared);
    decision_client::check_groundedness(
        &cfg,
        question,
        &context,
        answer,
        Some(&documents_as_fused(&prepared.documents)),
        prepared.graph_summary.as_deref(),
    )
    .await
}

fn documents_as_fused(docs: &[DocumentSource]) -> Vec<FusedDoc> {
    docs.iter().cloned().map(FusedDoc::from).collect()
}

/// Extra compatibility flags passed alongside the main `cache_flags` (pre-computed or explicit values).
pub fn cache_flags_from_params(
    use_bm25: bool,
    use_graph: bool,
    use_rerank: Option<bool>,
    auto_route: bool,
    check_groundedness: bool,
    top_k: u32,
) -> String {
    format!("bm25={use_bm25};graph={use_graph};rerank={use_rerank:?};route={auto_route};ground={check_groundedness};k={top_k}")
}

/// Additional cache tag component: embed model, LLM model/provider, reranker & decision URLs (no secrets).
fn model_cache_tag(state: &AppState) -> String {
    let cfg = decision_client::config_for(state);
    format!(
        "emb={}|llm={:?}:{:?}:{:?}|rerank={}|dec={}",
        state.config.embedding.model,
        state.config.llm.provider,
        state.config.llm.model,
        state.config.llm.base_url,
        state.rerank.is_configured(),
        cfg.url.unwrap_or_default(),
    )
}

/// Best-effort tenant graph revision query (mirrors `core_logic._graph_revision`).
async fn graph_revision(state: &AppState, tenant_id: &str) -> Option<String> {
    if !state.neo4j.is_reachable().await {
        return None;
    }
    let rows = state
        .neo4j
        .query_for_tenant(
            tenant_id,
            "MATCH (g:ByragGraph {tenant_id: $tenant_id}) RETURN g.version AS version",
            json!({}),
        )
        .await
        .ok()?;
    if let Some(first) = rows.first() {
        if let Some(v) = first.get("version") {
            if !v.is_null() {
                return Some(v.to_string());
            }
        }
    }
    Some("initial".to_string())
}

/// Whether answer caching is enabled (`DISABLE_QUERY_CACHE=1` disables it; TTL 0 disables L1/L2).
fn query_cache_enabled(state: &AppState) -> bool {
    if std::env::var("DISABLE_QUERY_CACHE").ok().as_deref() == Some("1") {
        return false;
    }
    state.cache.is_enabled()
}

fn no_results_query_body(prepared: &Prepared) -> Value {
    json!({
        "source_documents": [],
        "related_questions": [],
        "graph_context": prepared.graph_context.as_ref().map(|g| serde_json::to_value(GraphContextPayload::from(g.clone())).unwrap_or(Value::Null)).unwrap_or(Value::Null),
        "graph_enhanced": false,
        "routing_decision": prepared.routing,
        "timings_ms": {},
        "answer": NO_RESULTS_ANSWER,
        "groundedness": Value::Null,
        "cache_hit": false,
        "error": Value::Null,
        "channels_used": prepared.retrieval.channels_used,
        "channel_errors": prepared.retrieval.channel_errors,
    })
}

/// `POST /api/retrieve` — fetch evidence only, never calls the LLM or Decision groundedness check or answer cache.
pub async fn run_retrieve(state: &AppState, tenant_id: &str, request: &RetrieveRequest) -> ApiResult<RetrieveResponse> {
    let started = Instant::now();
    let (question, _) = request.validate()?;
    check_query_rate_limit(state, tenant_id)?;
    ensure_retrieval_requirements(state, tenant_id, request.use_bm25.unwrap_or(false))?;

    let prepared = prepare(state, tenant_id, &question, request).await?;
    state
        .metrics
        .retrieval_results_total
        .add(prepared.documents.len() as u64);

    let mut errors = prepared.retrieval.channel_errors;
    if prepared.routing.graph_status == "unavailable" {
        errors.push("graph unavailable".to_string());
    }
    if prepared.routing.rerank_status == "fallback" {
        errors.push("rerank unavailable".to_string());
    }
    let has_evidence = !prepared.documents.is_empty();
    Ok(RetrieveResponse {
        evidence_status: match (errors.is_empty(), has_evidence) {
            (true, true) => "complete",
            (true, false) => "empty",
            (false, true) => "partial",
            (false, false) => "unavailable",
        }
        .to_string(),
        channels_used: prepared.retrieval.channels_used,
        channel_errors: errors,
        source_documents: prepared.documents,
        related_questions: prepared.retrieval.related_questions.clone(),
        graph_context: prepared
            .graph_context
            .as_ref()
            .map(|g| GraphContextPayload::from(g.clone())),
        graph_enhanced: prepared.graph_summary.is_some(),
        routing_decision: Some(prepared.routing.clone()),
        timings_ms: prepared.timings_ms.clone(),
        latency_ms: round_ms(started.elapsed().as_secs_f64() * 1000.0),
    })
}

/// `POST /api/query` — full Q&A with L1/L2 caching and optional grounding.
pub async fn run_query(state: &AppState, tenant_id: &str, request: &QueryRequest) -> ApiResult<QueryResponse> {
    let started = Instant::now();
    let (question, top_k) = request.validate()?;
    check_query_rate_limit(state, tenant_id)?;
    ensure_retrieval_requirements(state, tenant_id, request.use_bm25.unwrap_or(false))?;

    run_query_inner(state, tenant_id, &question, request, top_k, started).await
}

/// Inner query runner used once validation, rate-limit and missing-corpus pre-stream checks have passed.
pub async fn run_query_inner(
    state: &AppState,
    tenant_id: &str,
    question: &str,
    request: &QueryRequest,
    top_k: u32,
    started: Instant,
) -> ApiResult<QueryResponse> {
    let use_graph = request.use_graph.unwrap_or(false);
    let auto_route = request.auto_route_flag();
    let check_ground = request.check_groundedness_flag();

    // Publication windows and source ACLs can change without a content rebuild.
    let mut use_cache = query_cache_enabled(state) && !state.corpus.get(tenant_id,false)?
        .map(|db|db.controlled()).transpose()?.unwrap_or(false);
    let mut graph_version: Option<String> = None;
    if use_cache && (use_graph || auto_route) {
        graph_version = graph_revision(state, tenant_id).await;
        if graph_version.is_none() {
            // Python `core_logic.py:466-467`: cannot verify graph revision -> skip cache.
            use_cache = false;
        }
    }

    let corpus_ver = state.corpus_versions.get_async(tenant_id).await;
    let mut flags = format!("v{corpus_ver};{}", cache_flags(request, top_k));
    if let Some(epoch) = publication_epoch(state, tenant_id)? {
        flags.push_str(&format!(";publication={epoch}"));
    }
    flags.push_str(&format!(";model={}", model_cache_tag(state)));
    if let Some(gv) = &graph_version {
        flags.push_str(&format!(";gv={gv}"));
    }

    let cache_key = if use_cache {
        crate::cache::AnswerCache::key(tenant_id, question, &flags)
    } else {
        None
    };

    if let Some(key) = cache_key.as_deref() {
        if let Some(mut cached) = state.cache.get(key).await {
            state.metrics.cache_hits_total.add(1);
            state.metrics.queries_total.add(1);
            if let Some(object) = cached.as_object_mut() {
                object.insert("cache_hit".to_string(), Value::Bool(true));
                object.insert("timings_ms".to_string(), json!({}));
                object.insert(
                    "latency_ms".to_string(),
                    json!(round_ms(started.elapsed().as_secs_f64() * 1000.0)),
                );
            }
            return serde_json::from_value(cached)
                .map_err(|err| ApiError::internal("deserialize cached answer", err));
        }
    }

    let retrieve_request = RetrieveRequest {
        question: question.to_string(),
        use_bm25: request.use_bm25,
        use_graph: request.use_graph,
        use_rerank: request.use_rerank,
        auto_route,
        top_k: Some(top_k),
    };
    let mut prepared = prepare(state, tenant_id, question, &retrieve_request).await?;
    state
        .metrics
        .retrieval_results_total
        .add(prepared.documents.len() as u64);

    if prepared.has_no_evidence() {
        state.metrics.queries_total.add(1);
        let mut body = no_results_query_body(&prepared);
        body["latency_ms"] = json!(round_ms(started.elapsed().as_secs_f64() * 1000.0));
        let mut response: QueryResponse = serde_json::from_value(body)
            .map_err(|err| ApiError::internal("serialize no-results response", err))?;
        response.latency_ms = round_ms(started.elapsed().as_secs_f64() * 1000.0);
        return Ok(response);
    }

    let generation_start = Instant::now();
    let effort = request.effective_reasoning_effort_for(state.llm.provider() == crate::config::LlmProvider::OpenAiResponses, state.llm.model_name(), state.llm.server_reasoning_effort());
    let answer = generate_answer_with_effort(state, question, &prepared, effort).await?;
    prepared.timings_ms.insert("generation".to_string(), elapsed_ms(generation_start));

    let groundedness = if check_ground {
        let verify_start = Instant::now();
        let result = check_groundedness(state, question, &prepared, &answer).await;
        prepared.timings_ms.insert("verify".to_string(), elapsed_ms(verify_start));
        result
    } else {
        None
    };

    let related = retrieval::related_questions_value(&prepared.retrieval.related_questions);
    let graph_context_val = if prepared.effective_graph {
        prepared
            .graph_context
            .as_ref()
            .map(|g| serde_json::to_value(GraphContextPayload::from(g.clone())).unwrap_or(Value::Null))
            .unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    let graph_enhanced = prepared.graph_summary.is_some();

    let body = json!({
        "source_documents": prepared.documents,
        "related_questions": related,
        "graph_context": graph_context_val,
        "graph_enhanced": graph_enhanced,
        "routing_decision": prepared.routing,
        "timings_ms": prepared.timings_ms,
        "answer": answer,
        "groundedness": groundedness,
        "cache_hit": false,
        "error": Value::Null,
        "channels_used": prepared.retrieval.channels_used,
        "channel_errors": prepared.retrieval.channel_errors,
    });

    // Cache only clean answers:
    // - route_source != "fallback" (decision model did not time out / fail during auto-route),
    // - graph_status != "unavailable" (graph was wanted and reachable),
    // - rerank_status != "fallback" (reranker did not fall back to RRF),
    // - grounding was either skipped or `fully_checked == true` (never cache partial verification).
    let degraded = prepared.routing.route_source == "fallback"
        || prepared.routing.graph_status == "unavailable"
        || prepared.routing.rerank_status == "fallback";
    let grounded_fully_checked = groundedness.as_ref().is_none_or(|g| g.fully_checked);
    let cacheable = !degraded && grounded_fully_checked && prepared.retrieval.channel_errors.is_empty();

    if let Some(key) = cache_key.filter(|_| cacheable) {
        state.cache.insert(key, body.clone()).await;
    }
    state.metrics.queries_total.add(1);

    let mut response: QueryResponse = serde_json::from_value(json!({
        "source_documents": body["source_documents"],
        "related_questions": body["related_questions"],
        "graph_context": body["graph_context"],
        "graph_enhanced": body["graph_enhanced"],
        "routing_decision": body["routing_decision"],
        "timings_ms": body["timings_ms"],
        "answer": body["answer"],
        "groundedness": body["groundedness"],
        "cache_hit": false,
        "error": body["error"],
        "channels_used": body["channels_used"],
        "channel_errors": body["channel_errors"],
        "latency_ms": 0.0,
    }))
    .map_err(|err| ApiError::internal("serialize query response", err))?;
    response.latency_ms = round_ms(started.elapsed().as_secs_f64() * 1000.0);
    Ok(response)
}

/// Per-tenant query rate limit (`60/minute` by default, honours `DISABLE_RATE_LIMIT`).
pub fn check_query_rate_limit(state: &AppState, tenant_id: &str) -> ApiResult<()> {
    if state.config.compat.disable_rate_limit || state.rate_limiter.is_disabled() {
        return Ok(());
    }
    state.rate_limiter.check(LimitClass::Query, tenant_id)
}

/// Ensure the tenant has a built corpus (Python `Missing required files` -> HTTP 400 before any upstream call).
pub fn ensure_corpus_ready(state: &AppState, tenant_id: &str) -> ApiResult<()> {
    ensure_retrieval_requirements(state, tenant_id, false)
}

/// Ensure the tenant's corpus exists -> HTTP 400 otherwise.
///
/// Mirrors `_prepare_retrieval_and_graph` (`core_logic.py`) + `_raise_query_error` (`api.py`).
/// Note on BM25: Rust maintains the SQLite FTS5 index (`documents_fts`) via triggers on
/// every chunk insert (`corpus.rs`), so lexical BM25 search is structurally available
/// whenever a local corpus exists (`_bm25` check in Python only applies when `bm25_model`
/// was never built into the pickle snapshot).
pub fn ensure_retrieval_requirements(state: &AppState, tenant_id: &str, _use_bm25: bool) -> ApiResult<()> {
    let corpus_path = state.corpus.corpus_path(tenant_id)?;
    if !corpus_path.exists() {
        return Err(ApiError::bad_request(
            "Missing required files: corpus metadata. Please build the database first.",
        ));
    }
    Ok(())
}

fn elapsed_ms(started: Instant) -> f64 {
    round_ms(started.elapsed().as_secs_f64() * 1000.0)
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
            use_bm25: None,
            use_graph: None,
            use_rerank: None,
            auto_route: None,
            check_groundedness: None,
            top_k: None,
            reasoning_effort: None,
        }
    }

    #[test]
    fn query_request_defaults_match_python() {
        let req: QueryRequest = serde_json::from_str(r#"{"question":"  hello  "}"#).unwrap();
        assert_eq!(req.validate().unwrap(), ("hello".to_string(), 5));
        assert!(!req.auto_route_flag());
        assert!(!req.check_groundedness_flag());
        assert!(!req.to_retrieve_request().auto_route);

        let rreq: RetrieveRequest = serde_json::from_str(r#"{"question":"hello"}"#).unwrap();
        assert!(rreq.auto_route, "RetrieveRequest.auto_route defaults to True in Python");

        // QueryRequest allows auto_route: null (Optional[bool]), RetrieveRequest rejects it.
        assert!(serde_json::from_str::<QueryRequest>(r#"{"question":"q","auto_route":null}"#).is_ok());
        assert!(serde_json::from_str::<RetrieveRequest>(r#"{"question":"q","auto_route":null}"#).is_err());
        assert!(serde_json::from_str::<QueryRequest>(r#"{"question":"q","check_groundedness":null}"#).is_ok());
        assert!(serde_json::from_str::<QueryRequest>(r#"{"question":"q","use_bm25":null}"#).is_ok());
    }

    #[test]
    fn question_length_checked_before_strip() {
        let ok = format!("{}a", " ".repeat(3999));
        assert_eq!(request(&ok).validate().unwrap().0, "a");
        let err = format!("{}a", " ".repeat(4000));
        assert!(request(&err).validate().is_err());
        assert!(request("   \n\t ").validate().is_err());
    }

    #[test]
    fn unknown_fields_and_vectorizer_params_are_rejected() {
        for raw in [
            r#"{"question":"q","vectorizer_params":{"query_prefix":"x"}}"#,
            r#"{"question":"q","mode":"fast"}"#,
            r#"{"question":"q","tenant_id":"other"}"#,
            r#"{"question":"q","check_groundedness":true}"#,
        ] {
            assert!(serde_json::from_str::<RetrieveRequest>(raw).is_err(), "{raw}");
        }
        assert!(serde_json::from_str::<QueryRequest>(r#"{"question":"q","vectorizer_params":null}"#).is_err());
    }

    #[test]
    fn candidate_pool_bounds() {
        assert_eq!(candidate_k(5, false), 5);
        assert_eq!(candidate_k(5, true), 15);
        assert_eq!(candidate_k(1, true), 12);
        assert_eq!(candidate_k(20, true), 60);
    }

    #[test]
    fn answer_context_labels_numbered_documents_like_python() {
        let docs = |texts: &[&str]| -> Vec<FusedDoc> {
            texts
                .iter()
                .map(|t| FusedDoc {
                    id: "id".into(),
                    text: (*t).to_string(),
                    source: None,
                    distance: None,
                    question_distance: None,
                    bm25_score: None,
                    rrf_score: 0.1,
                    rerank_score: None,
                    matched_via: vec![],
                })
                .collect()
        };
        assert_eq!(build_context(&docs(&["solo"])), "solo");
        assert_eq!(build_context(&docs(&["one", "two"])), "[1] one\n\n[2] two");
        assert_eq!(build_context(&docs(&["one", "", "two"])), "[1] one\n\n[3] two");
    }

    #[test]
    fn answer_prompt_matches_feat_answer_generator() {
        let msgs = answer_messages("问题", "片段", Some("图谱"));
        assert_eq!(msgs.len(), 2);
        assert!(msgs[1].content.contains("用户问题：问题"));
        assert!(msgs[1].content.contains("知识图谱上下文：\n[G] 图谱"));
        assert!(msgs[1].content.contains("相关文档片段：\n[1] 片段"));
        assert!(msgs[0].content.contains("[1] 或 [1][2]"));
        assert!(msgs[0].content.contains("[G]"));
        assert!(msgs[0].content.contains("禁止编造"));
    }

    #[test]
    fn cache_flags_include_mode_and_all_flags() {
        let base = cache_flags(&request("q"), 5);
        let mut other = request("q");
        other.use_graph = Some(true);
        assert_ne!(base, cache_flags(&other, 5));
        other.use_graph = None;
        other.auto_route = Some(true);
        assert_ne!(base, cache_flags(&other, 5));
        other.auto_route = None;
        other.check_groundedness = Some(true);
        assert_ne!(base, cache_flags(&other, 5));
        other.check_groundedness = None;
        other.use_rerank = Some(false);
        assert_ne!(base, cache_flags(&other, 5));
        assert_ne!(base, cache_flags(&request("q"), 6));
    }

}
