//! `POST /v1/memory/retrieve`: several reads and searches in one round trip.
//!
//! Every query is executed by the existing service methods
//! ([`MemoryService::read`] / [`MemoryService::search`]); this module only
//! parses the batch envelope, injects scope and actor, runs the queries
//! concurrently and reports each outcome independently. No LLM, embedding or
//! grounding call is made anywhere on this path.
//!
//! ## Scope and actor
//!
//! Tenant, workspace and actor are taken from the envelope. A query can never
//! name another tenant or workspace, and it can never raise its own privilege:
//!
//! * a query whose tier may return owner-scoped entries (`preferences`, `stm`,
//!   or a search without a tier filter) always runs as the envelope's
//!   `actor_user_id` / `actor_role`; `user_id` inside the query only names
//!   *whose* memory to read and still goes through the actor check;
//! * a query restricted to shared tiers may carry its own actor, since the
//!   result cannot contain another actor's private entries.
//!
//! ## Failure model
//!
//! * The envelope itself is validated first; a bad envelope is a `422`.
//! * A query that fails (for example a semantic read, or a removed `wm`/`graph`
//!   tier) is reported as `ok: false` with the original message and code and
//!   does not affect the other queries.
//! * When the overall deadline passes, unfinished queries are reported as
//!   `ok: false` with code `timeout`; finished ones keep their result.
//!
//! ## Query embeddings
//!
//! Search lanes that share a query text embed it once. Before the lanes run,
//! the distinct query texts of the batch (trimmed, whitespace collapsed) are
//! handed to [`VectorRecall::prime_query_vectors`]; the resulting vectors are
//! passed to every search lane, so a batch with two `semantic` search lanes over
//! the same text makes one embedding call instead of two.
//! The memo lives for this request only. Priming is best effort: a backend
//! that cannot pre-embed, a query that cannot be embedded, or a priming step
//! that outlives the deadline simply lets each lane take the normal path, which
//! fails open.
//!
//! Priming runs before the lanes start, so it adds the embedding latency to the
//! batch instead of overlapping it; with the backend's query-vector cache warm
//! it costs one cache lookup. Prinming is given 60% of the batch budget (min 500 ms, max 1200 ms, or
//! `EMBEDDING_PRIMING_TIMEOUT_MS`) so remote batch embedding finishes once instead of
//! timing out early and forcing every lane to re-embed (see `priming_timeout`).

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use byrag_types::{
    normalize_query_text, ApiError, ApiResult, QueryVectors, ReadRequest, RetrieveError,
    RetrieveKind, RetrieveQuery, RetrieveRequest, RetrieveResponse, RetrieveResult, SearchRequest,
    Tier, VectorRecall,
};
use serde_json::Value;
use tokio::task::JoinSet;

use crate::search;
use crate::service::MemoryService;

/// Bounds of the per-request priming step.
///
/// Priming embeds every distinct query ONCE and lets all search lanes reuse
/// the vectors over local Qdrant/FTS calls (which cost ~20-50 ms and do
/// NOT hit the embedding service). Giving priming only `deadline / 4` (e.g. 225 ms
/// for a 900 ms budget) times out on real network embedding (~200-350 ms) and then
/// makes EVERY lane re-embed independently, burning multiple embedding calls and
/// blowing the whole batch deadline. Giving priming a generous share of the batch
/// budget (default 60%, min 500 ms, configurable via
/// `EMBEDDING_PRIMING_TIMEOUT_MS`) lets priming finish once so all lanes finish
/// well inside the deadline.
const PRIMING_TIMEOUT_MIN: Duration = Duration::from_millis(1_500);
const PRIMING_TIMEOUT_MAX: Duration = Duration::from_millis(3_600);

/// How long priming may take: `EMBEDDING_PRIMING_TIMEOUT_MS` when set, otherwise
/// 60% of the batch deadline clamped to [500 ms, 1200 ms] (and never exceeding
/// the remaining batch budget).
fn priming_timeout(deadline: Duration) -> Duration {
    if let Some(ms) = std::env::var("EMBEDDING_PRIMING_TIMEOUT_MS")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
    {
        return Duration::from_millis(ms.max(50)).min(deadline.max(Duration::from_millis(50)));
    }
    let share = deadline.saturating_mul(3) / 5;
    share
        .max(PRIMING_TIMEOUT_MIN)
        .min(PRIMING_TIMEOUT_MAX)
        .min(deadline)
}

/// The distinct query texts of the batch, in first-seen order.
///
/// Only well-formed search lanes with a non-blank query contribute; a lane
/// that would be rejected with `422` is skipped here and reports its own error
/// when it runs.
fn lane_queries(prepared: &[Prepared]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut queries: Vec<String> = Vec::new();
    for query in prepared {
        let text = match query.kind {
            RetrieveKind::Search => query
                .params
                .get("query")
                .and_then(Value::as_str)
                .map(str::to_string),
            RetrieveKind::Read => None,
        };
        let Some(normalized) = text.map(|text| normalize_query_text(&text)) else {
            continue;
        };
        if !normalized.is_empty() && seen.insert(normalized.clone()) {
            queries.push(normalized);
        }
    }
    queries
}

/// Embed the distinct query texts of the batch once, bounded by `timeout`.
///
/// Returns `None` when there is nothing to prime, when the backend cannot
/// pre-embed, or when priming does not finish in time; every lane then takes
/// the plain path.
async fn prime_queries(
    vector: &Arc<dyn VectorRecall>,
    queries: &[String],
    timeout: Duration,
) -> Option<QueryVectors> {
    if queries.is_empty() {
        return None;
    }
    match tokio::time::timeout(timeout, vector.prime_query_vectors(queries)).await {
        Ok(primed) => primed,
        Err(_elapsed) => {
            tracing::warn!(
                queries = queries.len(),
                "priming query embeddings timed out; lanes embed on their own"
            );
            None
        }
    }
}

/// Tiers whose entries are visible only to their owner.
fn is_private_tier(tier: &str) -> bool {
    tier.trim()
        .parse::<Tier>()
        .map(Tier::is_private)
        .unwrap_or(false)
}

/// A query item prepared for execution.
struct Prepared {
    name: String,
    kind: RetrieveKind,
    actor_user_id: Option<String>,
    actor_role: Option<String>,
    params: serde_json::Map<String, Value>,
}

/// `true` when a query can return owner-scoped entries, so it must run as the
/// envelope's actor (never letting a query's own `actor_user_id` / `actor_role`
/// override on private lanes).
fn touches_private_data(kind: RetrieveKind, params: &serde_json::Map<String, Value>) -> bool {
    // `Read` is fail-closed private unless the tier is explicitly known to be
    // shared (`semantic` reads 422 anyway); `wm`/`graph` reads also fail closed.
    if kind == RetrieveKind::Read {
        return params
            .get("tier")
            .and_then(Value::as_str)
            .map(|tier| {
                let trimmed = tier.trim();
                byrag_types::is_removed_tier(trimmed)
                    || is_private_tier(trimmed)
                    || trimmed != "semantic"
            })
            .unwrap_or(true);
    }
    let strings = |key: &str| -> Option<Vec<String>> {
        params.get(key).and_then(Value::as_array).map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
    };
    let raw_tiers = strings("tiers");
    // Unknown or removed tier in `tiers` fails closed as private for actor
    // injection; the lane itself reports its 422 error.
    if let Some(list) = &raw_tiers {
        if list
            .iter()
            .any(|t| t.trim().is_empty() || t.trim().parse::<Tier>().is_err())
        {
            return true;
        }
    }
    let tiers = search::parse_tiers(raw_tiers.as_deref()).ok().flatten();
    match tiers {
        Some(tiers) => tiers.iter().any(|tier| tier.is_private()),
        // A search without a tier filter can match private tiers (`preferences`, `stm`).
        None => true,
    }
}

/// Apply the scope and actor rules to one query item.
///
/// The query's own fields are kept as they are (so `ReadRequest` / `SearchRequest`
/// parse them with their existing rules); only `tenant_id`, `workspace_id`,
/// `actor_user_id` and `actor_role` are overwritten.
fn prepare(request: &RetrieveRequest, query: &RetrieveQuery) -> Prepared {
    let mut params = query.params.clone();
    params.remove("tenant_id");
    params.remove("workspace_id");

    let private = touches_private_data(query.kind, &params);
    let own_actor = |key: &str| {
        params
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    };
    let (actor_user_id, actor_role) = if private {
        (request.actor_user_id.clone(), request.actor_role.clone())
    } else {
        (
            own_actor("actor_user_id").or_else(|| request.actor_user_id.clone()),
            own_actor("actor_role").or_else(|| request.actor_role.clone()),
        )
    };
    params.remove("actor_user_id");
    params.remove("actor_role");

    Prepared {
        name: query.name.clone(),
        kind: query.kind,
        actor_user_id,
        actor_role,
        params,
    }
}

/// Parse one query's fields with the existing request type and run it.
///
/// The query's own fields are parsed by `ReadRequest` / `SearchRequest`, so a
/// field of the wrong type or a missing required field is this query's `422`
/// and never fails the batch.
async fn execute(
    service: &MemoryService,
    tenant_id: &str,
    workspace_id: &str,
    query: &Prepared,
    primed: Option<Arc<QueryVectors>>,
) -> ApiResult<Value> {
    let mut body = query.params.clone();
    body.insert(
        "tenant_id".to_string(),
        Value::String(tenant_id.to_string()),
    );
    body.insert(
        "workspace_id".to_string(),
        Value::String(workspace_id.to_string()),
    );
    if let Some(actor) = &query.actor_user_id {
        body.insert("actor_user_id".to_string(), Value::String(actor.clone()));
    }
    if let Some(role) = &query.actor_role {
        body.insert("actor_role".to_string(), Value::String(role.clone()));
    }
    let body = Value::Object(body);

    match query.kind {
        RetrieveKind::Read => {
            let request: ReadRequest = serde_json::from_value(body).map_err(|error| {
                ApiError::unprocessable(format!("Invalid request body: {error}"))
            })?;
            let data = service.read_primed(request, primed.as_deref()).await?;
            serde_json::to_value(data).map_err(|_| ApiError::internal("Internal server error"))
        }
        RetrieveKind::Search => {
            let request: SearchRequest = serde_json::from_value(body).map_err(|error| {
                ApiError::unprocessable(format!("Invalid request body: {error}"))
            })?;
            let data = service.search_primed(request, primed.as_deref()).await?;
            serde_json::to_value(data).map_err(|_| ApiError::internal("Internal server error"))
        }
    }
}

fn ok_result(name: &str, kind: RetrieveKind, data: Value, elapsed: Duration) -> RetrieveResult {
    RetrieveResult {
        name: name.to_string(),
        kind,
        ok: true,
        data: Some(data),
        error: None,
        // Two decimals are plenty for a millisecond reading.
        latency_ms: Some((elapsed.as_secs_f64() * 1_000.0 * 100.0).round() / 100.0),
    }
}

fn failed_result(name: &str, kind: RetrieveKind, error: ApiError) -> RetrieveResult {
    RetrieveResult {
        name: name.to_string(),
        kind,
        ok: false,
        data: None,
        error: Some(RetrieveError {
            message: error.message,
            code: error.code.to_string(),
        }),
        latency_ms: None,
    }
}

fn timeout_result(name: &str, kind: RetrieveKind) -> RetrieveResult {
    RetrieveResult {
        name: name.to_string(),
        kind,
        ok: false,
        data: None,
        error: Some(RetrieveError {
            message: "timeout".to_string(),
            code: "timeout".to_string(),
        }),
        latency_ms: None,
    }
}

/// Run one batch. The envelope is validated before anything is executed.
///
/// Queries run concurrently in this process; each is one call to
/// [`MemoryService::read`] or [`MemoryService::search`]. When the overall
/// deadline passes, the unfinished queries are aborted and reported as
/// `timeout`, and the finished ones keep their result.
pub async fn retrieve(
    service: &Arc<MemoryService>,
    request: RetrieveRequest,
) -> ApiResult<RetrieveResponse> {
    request.validate()?;
    let tenant_id = request.tenant_id.trim().to_string();
    let workspace_id = request.workspace_id.trim().to_string();
    // One authorization for the whole batch; every query repeats it.
    if !service.config().allowed_tenants.allows(&tenant_id) {
        return Err(ApiError::forbidden(
            "tenant is not allowed to use this service",
        ));
    }

    let deadline = tokio::time::Instant::now() + request.timeout();
    let prepared: Vec<Prepared> = request
        .queries
        .iter()
        .map(|query| prepare(&request, query))
        .collect();
    let backend_calls = prepared.len();

    // One embedding per distinct query text for the whole batch.
    let primed = prime_queries(
        &service.config().vector,
        &lane_queries(&prepared),
        priming_timeout(request.timeout()),
    )
    .await
    .map(Arc::new);

    let mut tasks = JoinSet::new();
    for (index, query) in prepared.into_iter().enumerate() {
        let service = Arc::clone(service);
        let tenant = tenant_id.clone();
        let workspace = workspace_id.clone();
        let primed = primed.clone();
        tasks.spawn(async move {
            let started = Instant::now();
            let outcome = execute(&service, &tenant, &workspace, &query, primed).await;
            (index, query, started.elapsed(), outcome)
        });
    }

    let mut slots: Vec<Option<RetrieveResult>> = vec![None; backend_calls];
    loop {
        match tokio::time::timeout_at(deadline, tasks.join_next()).await {
            Ok(Some(Ok((index, query, elapsed, Ok(data))))) => {
                slots[index] = Some(ok_result(&query.name, query.kind, data, elapsed));
            }
            Ok(Some(Ok((index, query, _elapsed, Err(error))))) => {
                slots[index] = Some(failed_result(&query.name, query.kind, error));
            }
            Ok(Some(Err(join_error))) => {
                tasks.abort_all();
                tracing::error!(error = %join_error, "retrieve query task panicked");
                return Err(ApiError::internal("Internal server error"));
            }
            // Every task has finished.
            Ok(None) => break,
            // The deadline passed: stop the unfinished queries.
            Err(_elapsed) => {
                tasks.abort_all();
                break;
            }
        }
    }

    let results: Vec<RetrieveResult> = slots
        .into_iter()
        .enumerate()
        .map(|(index, slot)| {
            slot.unwrap_or_else(|| {
                timeout_result(&request.queries[index].name, request.queries[index].kind)
            })
        })
        .collect();
    Ok(RetrieveResponse {
        results,
        backend_calls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn query(value: Value) -> RetrieveQuery {
        serde_json::from_value(value).expect("query")
    }

    fn envelope(
        actor: Option<&str>,
        role: Option<&str>,
        queries: Vec<RetrieveQuery>,
    ) -> RetrieveRequest {
        RetrieveRequest {
            tenant_id: "t".into(),
            workspace_id: "w".into(),
            actor_user_id: actor.map(str::to_string),
            actor_role: role.map(str::to_string),
            queries,
            timeout_ms: None,
        }
    }

    #[test]
    fn private_reads_always_use_the_envelope_actor() {
        for tier in ["preferences", "stm"] {
            let request = envelope(
                Some("alice"),
                Some("user"),
                vec![query(json!({
                    "name": "p", "kind": "read", "tier": tier,
                    "user_id": "bob", "actor_user_id": "bob", "actor_role": "admin"
                }))],
            );
            let prepared = prepare(&request, &request.queries[0]);
            assert_eq!(prepared.actor_user_id.as_deref(), Some("alice"), "{tier}");
            assert_eq!(prepared.actor_role.as_deref(), Some("user"), "{tier}");
            // `user_id` is kept: it names whose memory to read, and the actor
            // check still applies to it.
            assert_eq!(
                prepared.params.get("user_id").and_then(Value::as_str),
                Some("bob"),
                "{tier}"
            );
            assert!(!prepared.params.contains_key("actor_user_id"));
            assert!(!prepared.params.contains_key("actor_role"));
        }
    }

    #[test]
    fn a_search_without_a_tier_filter_uses_the_envelope_actor() {
        let request = envelope(
            Some("alice"),
            Some("user"),
            vec![query(json!({
                "name": "s", "kind": "search", "query": "q",
                "actor_user_id": "bob", "actor_role": "admin"
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        assert_eq!(prepared.actor_user_id.as_deref(), Some("alice"));
        assert_eq!(prepared.actor_role.as_deref(), Some("user"));
    }

    #[test]
    fn a_search_restricted_to_shared_tiers_may_carry_its_own_actor() {
        let tiers = json!(["semantic"]);
        let request = envelope(
            Some("alice"),
            Some("user"),
            vec![query(json!({
                "name": "s", "kind": "search", "query": "q", "tiers": tiers,
                "actor_user_id": "bob", "actor_role": "admin"
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        assert_eq!(prepared.actor_user_id.as_deref(), Some("bob"), "{tiers}");
        assert_eq!(prepared.actor_role.as_deref(), Some("admin"), "{tiers}");
    }

    #[test]
    fn a_search_with_a_private_tier_filter_uses_the_envelope_actor() {
        let request = envelope(
            Some("alice"),
            Some("user"),
            vec![query(json!({
                "name": "s", "kind": "search", "query": "q",
                "tiers": ["semantic", "stm"], "actor_user_id": "bob", "actor_role": "admin"
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        assert_eq!(prepared.actor_user_id.as_deref(), Some("alice"));
        assert_eq!(prepared.actor_role.as_deref(), Some("user"));
    }

    #[test]
    fn a_search_with_an_unknown_tier_uses_the_envelope_actor() {
        let request = envelope(
            Some("alice"),
            Some("user"),
            vec![query(json!({
                "name": "s", "kind": "search", "query": "q", "tiers": ["nope"],
                "actor_user_id": "bob", "actor_role": "admin"
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        assert_eq!(prepared.actor_user_id.as_deref(), Some("alice"));
        assert_eq!(prepared.actor_role.as_deref(), Some("user"));
    }

    #[test]
    fn removed_wm_graph_tiers_and_reads_fail_closed_to_envelope_actor() {
        for tier in ["wm", "graph", "nope", "preferences", "stm"] {
            let request = envelope(
                Some("alice"),
                Some("user"),
                vec![query(json!({"name": "g", "kind": "read", "tier": tier,
                           "actor_user_id": "bob", "actor_role": "admin"}))],
            );
            let prepared = prepare(&request, &request.queries[0]);
            assert_eq!(prepared.actor_user_id.as_deref(), Some("alice"));
            assert_eq!(prepared.actor_role.as_deref(), Some("user"));
        }
    }

    #[test]
    fn retrieve_preserves_new_lane_params_verbatim() {
        let request = envelope(
            Some("alice"),
            None,
            vec![query(json!({
                "name": "stm1", "kind": "read", "tier": "stm", "conversation_id": "c1",
                "exclude_recent_turns": 2, "as_of": "2027-01-02T00:00:00Z",
                "valid_at": "2027-01-01T00:00:00Z", "include_superseded": true
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        for key in [
            "exclude_recent_turns",
            "as_of",
            "valid_at",
            "include_superseded",
        ] {
            assert!(prepared.params.contains_key(key), "missing {key}");
        }
    }

    #[test]
    fn a_query_can_never_name_another_scope() {
        let request = envelope(
            Some("alice"),
            None,
            vec![query(json!({
                "name": "s", "kind": "search", "query": "q",
                "tenant_id": "other-tenant", "workspace_id": "../escape"
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        assert!(!prepared.params.contains_key("tenant_id"));
        assert!(!prepared.params.contains_key("workspace_id"));
    }

    #[test]
    fn unknown_query_fields_are_kept_for_the_request_parser_to_ignore() {
        let request = envelope(
            None,
            None,
            vec![query(json!({
                "name": "s", "kind": "search", "query": "q", "max_queries": 2,
                "top_k": "7"
            }))],
        );
        let prepared = prepare(&request, &request.queries[0]);
        assert_eq!(prepared.params.get("max_queries"), Some(&json!(2)));
        // `execute` adds the scope; here it is added by hand.
        let mut params = prepared.params.clone();
        params.insert("tenant_id".into(), json!("t"));
        params.insert("workspace_id".into(), json!("w"));
        let parsed: SearchRequest =
            serde_json::from_value(Value::Object(params)).expect("search request");
        assert_eq!(parsed.top_k, Some(7));
    }

    fn prepared(kind: RetrieveKind, params: Value) -> Prepared {
        Prepared {
            name: "n".into(),
            kind,
            actor_user_id: None,
            actor_role: None,
            params: params.as_object().expect("object").clone(),
        }
    }

    #[test]
    fn lane_queries_are_distinct_and_normalized() {
        let lanes = [
            prepared(RetrieveKind::Search, json!({"query": "  中文   回答 "})),
            prepared(RetrieveKind::Search, json!({"query": "中文 回答"})),
            prepared(
                RetrieveKind::Read,
                json!({"tier": "stm", "query": "中文 回答"}),
            ),
            prepared(RetrieveKind::Search, json!({"query": "发布"})),
            prepared(RetrieveKind::Search, json!({"query": "   "})),
            // A read of another tier never reaches the vector backend.
            prepared(
                RetrieveKind::Read,
                json!({"tier": "stm", "query": "中文 回答"}),
            ),
            prepared(RetrieveKind::Read, json!({"tier": "stm"})),
            prepared(RetrieveKind::Search, json!({"query": 7})),
        ];
        assert_eq!(lane_queries(&lanes), vec!["中文 回答", "发布"]);
        assert!(lane_queries(&[]).is_empty());
    }

    #[test]
    fn the_priming_timeout_gives_enough_budget_for_remote_batch_embedding() {
        // 60% of 4500 ms (default retrieve timeout) = 2700 ms.
        assert_eq!(
            priming_timeout(Duration::from_millis(4500)),
            Duration::from_millis(2700)
        );
        // 60% of 450 ms is below PRIMING_TIMEOUT_MIN (1500 ms), clamped to 1500 ms and then capped by deadline.
        assert_eq!(
            priming_timeout(Duration::from_millis(2000)),
            Duration::from_millis(1500)
        );
        // Never exceed the total batch deadline, and never below 50 ms even for tiny deadlines.
        assert_eq!(
            priming_timeout(Duration::from_millis(100)),
            Duration::from_millis(100)
        );
        assert_eq!(
            priming_timeout(Duration::from_millis(10_000)),
            PRIMING_TIMEOUT_MAX
        );
    }

    #[tokio::test]
    async fn priming_is_skipped_without_queries_or_backend_support() {
        let noop: Arc<dyn VectorRecall> = Arc::new(byrag_types::NoopVector);
        let timeout = Duration::from_millis(100);
        assert!(prime_queries(&noop, &[], timeout).await.is_none());
        assert!(
            prime_queries(&noop, &["q".to_string()], timeout)
                .await
                .is_none(),
            "a backend that cannot pre-embed leaves the lanes on the plain path"
        );

        struct Slow;
        #[async_trait::async_trait]
        impl VectorRecall for Slow {
            async fn search(
                &self,
                _query: &byrag_types::RecallQuery,
            ) -> Vec<byrag_types::VectorHit> {
                Vec::new()
            }
            async fn upsert(&self, _doc: &byrag_types::VectorDoc) {}
            async fn delete(&self, _ids: &[String]) {}
            async fn prime_query_vectors(&self, _queries: &[String]) -> Option<QueryVectors> {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Some(QueryVectors::new())
            }
        }
        let slow: Arc<dyn VectorRecall> = Arc::new(Slow);
        assert!(
            prime_queries(&slow, &["q".to_string()], Duration::from_millis(10))
                .await
                .is_none()
        );
    }

    #[test]
    fn result_helpers_round_latency_to_two_decimals() {
        let result = ok_result(
            "a",
            RetrieveKind::Search,
            json!({}),
            Duration::from_micros(584),
        );
        assert_eq!(result.latency_ms, Some(0.58));
        let timeout = timeout_result("b", RetrieveKind::Read);
        assert!(!timeout.ok);
        assert_eq!(timeout.error.as_ref().unwrap().code, "timeout");
        assert_eq!(timeout.error.as_ref().unwrap().message, "timeout");
        assert!(timeout.data.is_none());
        assert!(timeout.latency_ms.is_none());
        let failed = failed_result("c", RetrieveKind::Read, ApiError::unprocessable("x"));
        assert_eq!(failed.error.as_ref().unwrap().code, "422");
        assert_eq!(failed.error.as_ref().unwrap().message, "x");
    }
}
