//! Search: pure lexical retrieval (SQLite FTS5) with optional vector recall.
//!
//! Nothing in this module calls an LLM, an embedding service or a groundedness
//! checker. The only optional network hop is the registered
//! [`VectorRecall`](byrag_types::VectorRecall) backend, which is disabled by
//! default ([`NoopVector`](byrag_types::NoopVector)).
//!
//! Ordering guarantees:
//!
//! 1. tenant + workspace are fixed by the index file itself (one index per workspace);
//! 2. tiers / scopes / memory kinds / path prefixes / actor visibility are applied
//!    inside SQL, **before** `LIMIT`;
//! 3. when a vector backend is enabled, lexical and vector ranks are fused with
//!    RRF (`k = 60`) and only then truncated to `top_k`.

use std::collections::HashMap;
use std::sync::Arc;

use byrag_types::{
    rrf_fuse, ApiError, ApiResult, MemoryKind, Ranked, RecallFilters, RecallQuery, Scope,
    SearchHit, SearchRequest, SearchResponse, Tier, VectorRecall,
};
use serde_json::Value;

use crate::actor::Actor;
use crate::index::{IndexRow, ScoredRow, SearchFilters, Viewer};
use crate::tokenizer;
use crate::workspace::{blocking_index, WorkspaceState};

/// Default `top_k`.
pub const DEFAULT_TOP_K: i64 = 5;
/// Maximum `top_k` after clamping.
pub const MAX_TOP_K: i64 = 100;

/// A validated search request.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchParams {
    /// Trimmed query text.
    pub query: String,
    /// Clamped `top_k` (`1..=100`).
    pub top_k: usize,
    /// Server-side filters plus visibility.
    pub filters: SearchFilters,
}

/// Validate a search request into [`SearchParams`].
pub fn parse_search(request: &SearchRequest, actor: &Actor) -> ApiResult<SearchParams> {
    let top_k = request.top_k.unwrap_or(DEFAULT_TOP_K).clamp(1, MAX_TOP_K) as usize;

    Ok(SearchParams {
        query: request.query.trim().to_string(),
        top_k,
        filters: SearchFilters {
            tiers: parse_tiers(request.tiers.as_deref())?,
            scopes: normalize_scopes(request.scopes.as_deref())?,
            memory_kinds: parse_enum_list(request.memory_kinds.as_deref(), "memory_kinds")?,
            path_prefixes: normalize_path_prefixes(request.path_prefixes.as_deref())?,
            viewer: Some(actor.viewer()),
        },
    })
}

/// Parse a list of tier names (`None` means "any tier").
///
/// Shared with the bulk retrieve endpoint, which uses it to decide whether a
/// query can return owner-scoped entries.
pub fn parse_tiers(raw: Option<&[String]>) -> ApiResult<Option<Vec<Tier>>> {
    parse_enum_list(raw, "tiers")
}

/// Parse a filter list of wire enums; empty / whitespace-only entries are dropped.
fn parse_enum_list<T: std::str::FromStr>(
    raw: Option<&[String]>,
    field: &str,
) -> ApiResult<Option<Vec<T>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let mut parsed = Vec::with_capacity(raw.len());
    for value in raw {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed.parse::<T>() {
            Ok(item) => parsed.push(item),
            Err(_) => {
                return Err(ApiError::unprocessable(format!(
                    "Unsupported value in {field}: {trimmed}"
                )))
            }
        }
    }
    Ok((!parsed.is_empty()).then_some(parsed))
}

/// Normalize path prefixes to `dir/` form and reject anything that could escape
/// the workspace.
pub fn normalize_path_prefixes(raw: Option<&[String]>) -> ApiResult<Option<Vec<String>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let mut prefixes = Vec::with_capacity(raw.len());
    for value in raw {
        let normalized = value.trim().replace('\\', "/");
        let normalized = normalized.trim_start_matches('/');
        if normalized.is_empty() {
            continue;
        }
        if normalized.split('/').any(|part| part == "..") {
            return Err(ApiError::unprocessable(
                "path_prefixes must stay inside the workspace",
            ));
        }
        if normalized.ends_with('/') {
            prefixes.push(normalized.to_string());
        } else {
            prefixes.push(format!("{normalized}/"));
        }
    }
    Ok((!prefixes.is_empty()).then_some(prefixes))
}

/// Run a search. `used_vector` reports whether a vector backend took part.
pub async fn run_search(
    state: Arc<WorkspaceState>,
    tenant_id: &str,
    workspace_id: &str,
    params: &SearchParams,
    actor: &Actor,
    vector: &Arc<dyn VectorRecall>,
    snippet_chars: usize,
) -> ApiResult<(SearchResponse, bool)> {
    run_search_primed(
        state,
        tenant_id,
        workspace_id,
        params,
        actor,
        vector,
        None,
        snippet_chars,
    )
    .await
}

/// [`run_search`] for a lane whose query embedding the caller already primed.
///
/// `primed` is the result of [`VectorRecall::prime_query_vectors`] for the
/// batch this search belongs to; `None` runs the plain path.
#[allow(clippy::too_many_arguments)]
pub async fn run_search_primed(
    state: Arc<WorkspaceState>,
    tenant_id: &str,
    workspace_id: &str,
    params: &SearchParams,
    actor: &Actor,
    vector: &Arc<dyn VectorRecall>,
    primed: Option<&byrag_types::QueryVectors>,
    snippet_chars: usize,
) -> ApiResult<(SearchResponse, bool)> {
    if params.query.is_empty() {
        return Ok((SearchResponse { hits: Vec::new() }, false));
    }

    let lexical = lexical_hits(state.clone(), params).await?;
    let vector_enabled = vector.is_enabled();
    if !vector_enabled {
        let hits = lexical
            .into_iter()
            .take(params.top_k)
            .map(|scored| to_hit(scored.row, scored.score, &params.query, snippet_chars))
            .collect();
        return Ok((SearchResponse { hits }, false));
    }

    let vector_rows = vector_hits(
        state,
        tenant_id,
        workspace_id,
        params,
        actor,
        vector,
        primed,
    )
    .await?;

    let lexical_ranked: Vec<Ranked<IndexRow>> = lexical
        .into_iter()
        .enumerate()
        .map(|(rank, scored)| Ranked {
            key: scored.row.entry_id.clone(),
            value: scored.row,
            rank,
        })
        .collect();
    let fused = rrf_fuse(&[lexical_ranked, vector_rows], params.top_k);
    let hits = fused
        .into_iter()
        .map(|(row, score)| to_hit(row, score, &params.query, snippet_chars))
        .collect();
    Ok((SearchResponse { hits }, true))
}

/// Lexical retrieval: primary expression (words + CJK bigrams), then a recall
/// fallback that also matches CJK unigrams.
async fn lexical_hits(
    state: Arc<WorkspaceState>,
    params: &SearchParams,
) -> ApiResult<Vec<ScoredRow>> {
    let expressions = tokenizer::build_match_queries(&params.query);
    if expressions.is_empty() {
        return Ok(Vec::new());
    }
    let permit = state.index.reader_permit().await;
    let filters = params.filters.clone();
    let limit = params.top_k;
    blocking_index(
        Some(permit),
        move || -> Result<Vec<ScoredRow>, crate::index::IndexError> {
            for expression in &expressions {
                let rows = state.index.search(expression, &filters, limit)?;
                if !rows.is_empty() {
                    return Ok(rows);
                }
            }
            Ok(Vec::new())
        },
    )
    .await
}

/// Ask the vector backend, then re-resolve every id against the workspace index
/// and re-apply every filter. Unknown or invisible entries are dropped.
async fn vector_hits(
    state: Arc<WorkspaceState>,
    tenant_id: &str,
    workspace_id: &str,
    params: &SearchParams,
    actor: &Actor,
    vector: &Arc<dyn VectorRecall>,
    primed: Option<&byrag_types::QueryVectors>,
) -> ApiResult<Vec<Ranked<IndexRow>>> {
    let query = RecallQuery {
        tenant_id: tenant_id.to_string(),
        workspace_id: workspace_id.to_string(),
        query: params.query.clone(),
        top_k: params.top_k,
        filters: RecallFilters {
            tiers: params.filters.tiers.clone(),
            scopes: params.filters.scopes.clone(),
            memory_kinds: params.filters.memory_kinds.clone(),
            path_prefixes: params.filters.path_prefixes.clone(),
        },
        viewer_user_id: actor.user_id.clone(),
        viewer_privileged: actor.is_privileged(),
    };
    let recalled = vector.search_primed(&query, primed).await;
    if recalled.is_empty() {
        return Ok(Vec::new());
    }

    let ids: Vec<String> = recalled.iter().map(|hit| hit.entry_id.clone()).collect();
    let permit = state.index.reader_permit().await;
    let rows = blocking_index(Some(permit), move || state.index.entries_by_ids(&ids)).await?;
    let mut by_id: HashMap<String, IndexRow> = rows
        .into_iter()
        .map(|row| (row.entry_id.clone(), row))
        .collect();

    let mut ranked = Vec::new();
    for hit in recalled {
        let Some(row) = by_id.remove(&hit.entry_id) else {
            continue;
        };
        if !row_passes(&row, &params.filters) {
            continue;
        }
        ranked.push(Ranked {
            key: row.entry_id.clone(),
            value: row,
            rank: ranked.len(),
        });
    }
    Ok(ranked)
}

/// Re-check a row against the filters in Rust (the vector backend is advisory).
fn row_passes(row: &IndexRow, filters: &SearchFilters) -> bool {
    fn allowed<T: PartialEq>(list: &Option<Vec<T>>, value: &T) -> bool {
        list.as_ref()
            .map(|allowed| allowed.contains(value))
            .unwrap_or(true)
    }
    if !allowed(&filters.tiers, &row.tier)
        || !allowed(&filters.scopes, &row.scope)
        || !allowed(&filters.memory_kinds, &row.memory_kind)
    {
        return false;
    }
    if let Some(prefixes) = &filters.path_prefixes {
        if !prefixes.iter().any(|prefix| row.path.starts_with(prefix)) {
            return false;
        }
    }
    match &filters.viewer {
        None | Some(Viewer::Privileged) => true,
        Some(Viewer::User(user)) => {
            if !row.tier.is_private() {
                return true;
            }
            match (user.as_deref(), row.owner_user_id.as_deref()) {
                (Some(viewer), Some(owner)) => viewer == owner,
                _ => false,
            }
        }
    }
}

/// Build the wire hit for one row.
pub fn to_hit(row: IndexRow, score: f64, query: &str, snippet_chars: usize) -> SearchHit {
    let snippet = build_snippet(&row, query, snippet_chars);
    SearchHit {
        score,
        snippet,
        path: row.path,
        line: row.line,
        entry_id: Some(row.entry_id),
        tier: Some(row.tier),
        scope: Some(row.scope),
        memory_kind: Some(row.memory_kind),
        created_at: Some(row.created_at),
        metadata: row.metadata,
    }
}

/// Graph entries are rendered from their triple; everything else is an excerpt of
/// the body around the first query match.
fn build_snippet(row: &IndexRow, query: &str, snippet_chars: usize) -> String {
    let text_of = |key: &str| {
        row.metadata
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
    };
    if let (Some(subject), Some(relation), Some(obj)) =
        (text_of("subject"), text_of("relation"), text_of("obj"))
    {
        return format!("{subject} -[{relation}]-> {obj}");
    }
    tokenizer::excerpt(&row.content, query, snippet_chars)
}

/// Parse a scope filter list (empty entries dropped, unknown values rejected).
pub fn normalize_scopes(raw: Option<&[String]>) -> ApiResult<Option<Vec<Scope>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let mut parsed = Vec::with_capacity(raw.len());
    for value in raw {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed.parse::<Scope>() {
            Ok(item) => {
                if !parsed.contains(&item) {
                    parsed.push(item);
                }
            }
            Err(_) => {
                return Err(ApiError::unprocessable(format!(
                    "Unsupported value in scopes: {trimmed}"
                )))
            }
        }
    }
    Ok((!parsed.is_empty()).then_some(parsed))
}

/// Convenience: the fixed filter set used by `read` on the `graph` tier.
pub fn graph_filters(scopes: Option<Vec<Scope>>, actor: &Actor) -> SearchFilters {
    SearchFilters {
        tiers: Some(vec![Tier::Graph]),
        scopes,
        memory_kinds: Some(vec![MemoryKind::KgRelation]),
        path_prefixes: Some(vec!["graph/relations/".to_string()]),
        viewer: Some(actor.viewer()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{MemoryConfig, TenantAllowList};
    use crate::index::WorkspaceIndex;
    use crate::persist::{persist_entry, prepare_write};
    use crate::workspace::WorkspaceRegistry;
    use crate::write::{WriteMode, WritePlan};
    use byrag_types::Metadata;

    fn actor(user: &str) -> Actor {
        Actor::new(Some(user), None)
    }

    fn state(root: &std::path::Path) -> Arc<WorkspaceState> {
        let config = MemoryConfig::new(root, Some("k".into()), TenantAllowList::parse("*"));
        WorkspaceRegistry::new()
            .get_or_open(&config, "t1", "w1")
            .unwrap()
    }

    fn write(state: &WorkspaceState, tier: Tier, path: &str, owner: Option<&str>, content: &str) {
        let mut metadata = Metadata::new();
        if let Some(owner) = owner {
            metadata.insert("user_id".into(), Value::String(owner.into()));
        }
        if tier == Tier::Graph {
            metadata.insert("subject".into(), Value::String("甲".into()));
            metadata.insert("relation".into(), Value::String("喜欢".into()));
            metadata.insert("obj".into(), Value::String("茶".into()));
        }
        let plan = WritePlan {
            tier,
            scope: Scope::Project,
            path: path.to_string(),
            content: content.to_string(),
            metadata,
            mode: WriteMode::Append,
            owner: owner.map(str::to_string),
            pref_key: None,
            logical_key: None,
            ttl_s: None,
        };
        persist_entry(state, &prepare_write(plan), "t1", "w1").unwrap();
    }

    fn request(query: &str, top_k: Option<i64>) -> SearchRequest {
        SearchRequest {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            query: query.into(),
            top_k,
            tiers: None,
            scopes: None,
            memory_kinds: None,
            path_prefixes: None,
            actor_user_id: None,
            actor_role: None,
        }
    }

    fn noop() -> Arc<dyn VectorRecall> {
        Arc::new(byrag_types::NoopVector)
    }

    #[test]
    fn top_k_defaults_and_clamps() {
        assert_eq!(
            parse_search(&request("q", None), &actor("a"))
                .unwrap()
                .top_k,
            5
        );
        assert_eq!(
            parse_search(&request("q", Some(0)), &actor("a"))
                .unwrap()
                .top_k,
            1
        );
        assert_eq!(
            parse_search(&request("q", Some(-3)), &actor("a"))
                .unwrap()
                .top_k,
            1
        );
        assert_eq!(
            parse_search(&request("q", Some(1000)), &actor("a"))
                .unwrap()
                .top_k,
            100
        );
        assert_eq!(
            parse_search(&request("q", Some(7)), &actor("a"))
                .unwrap()
                .top_k,
            7
        );
    }

    #[test]
    fn invalid_filter_values_are_422() {
        let mut req = request("q", None);
        req.tiers = Some(vec!["nope".into()]);
        assert_eq!(parse_search(&req, &actor("a")).unwrap_err().code, 422);
        req.tiers = None;
        req.scopes = Some(vec!["global".into()]);
        assert!(parse_search(&req, &actor("a")).is_ok());
        req.scopes = Some(vec!["bad\nscope".into()]);
        assert_eq!(parse_search(&req, &actor("a")).unwrap_err().code, 422);
        req.scopes = None;
        req.memory_kinds = Some(vec!["x".into()]);
        assert_eq!(parse_search(&req, &actor("a")).unwrap_err().code, 422);
        req.memory_kinds = None;
        req.path_prefixes = Some(vec!["../etc".into()]);
        assert_eq!(parse_search(&req, &actor("a")).unwrap_err().code, 422);
    }

    #[test]
    fn prefixes_are_normalized_to_directories() {
        let prefixes = normalize_path_prefixes(Some(&[
            "graph/relations".to_string(),
            "/stm/".to_string(),
            "  ".to_string(),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(prefixes, vec!["graph/relations/", "stm/"]);
        assert!(normalize_path_prefixes(Some(&[])).unwrap().is_none());
        assert!(normalize_path_prefixes(None).unwrap().is_none());
    }

    #[tokio::test]
    async fn chinese_recall_and_snippet() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(
            &state,
            Tier::Semantic,
            "memory/2026-01-01.md",
            None,
            &format!("{}用户偏好使用中文回答，喜欢简洁格式", "铺垫".repeat(120)),
        );

        let params = parse_search(&request("中文回答 偏好", None), &actor("alice")).unwrap();
        let (response, used_vector) = run_search(
            state.clone(),
            "t1",
            "w1",
            &params,
            &actor("alice"),
            &noop(),
            200,
        )
        .await
        .unwrap();

        assert!(!used_vector);
        assert_eq!(response.hits.len(), 1);
        let hit = &response.hits[0];
        assert!(hit.snippet.contains("中文回答"));
        assert!(hit.snippet.chars().count() <= 202);
        assert_eq!(hit.tier, Some(Tier::Semantic));
        assert_eq!(hit.memory_kind, Some(MemoryKind::SemanticFact));
        assert!(hit.score > 0.0);
    }

    #[tokio::test]
    async fn other_actors_private_hits_do_not_consume_top_k() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(
            &state,
            Tier::Stm,
            "stm/alice/c1.md",
            Some("alice"),
            "shared keyword one",
        );
        write(
            &state,
            Tier::Stm,
            "stm/alice/c2.md",
            Some("alice"),
            "shared keyword two",
        );
        write(
            &state,
            Tier::Semantic,
            "memory/2026-01-01.md",
            None,
            "shared keyword three",
        );

        let params = parse_search(&request("shared keyword", Some(1)), &actor("bob")).unwrap();
        let (response, _) = run_search(state, "t1", "w1", &params, &actor("bob"), &noop(), 200)
            .await
            .unwrap();
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].tier, Some(Tier::Semantic));
    }

    #[tokio::test]
    async fn empty_query_returns_no_hits() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(&state, Tier::Semantic, "memory/x.md", None, "content");
        let params = parse_search(&request("   ", None), &actor("alice")).unwrap();
        let (response, _) = run_search(state, "t1", "w1", &params, &actor("alice"), &noop(), 200)
            .await
            .unwrap();
        assert!(response.hits.is_empty());
    }

    #[tokio::test]
    async fn graph_snippet_is_rendered_from_the_triple() {
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(
            &state,
            Tier::Graph,
            "graph/relations/x.md",
            None,
            "- (甲) -[喜欢]-> (茶)",
        );
        let params = parse_search(&request("甲 喜欢", None), &actor("alice")).unwrap();
        let (response, _) = run_search(state, "t1", "w1", &params, &actor("alice"), &noop(), 200)
            .await
            .unwrap();
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].snippet, "甲 -[喜欢]-> 茶");
        assert_eq!(response.hits[0].memory_kind, Some(MemoryKind::KgRelation));
    }

    #[tokio::test]
    async fn vector_hits_are_resolved_filtered_and_fused() {
        struct Fixed;
        #[async_trait::async_trait]
        impl VectorRecall for Fixed {
            async fn search(&self, _query: &RecallQuery) -> Vec<byrag_types::VectorHit> {
                // "ghost" is unknown to the index; "private" belongs to alice;
                // "semantic" is shared.
                vec![
                    byrag_types::VectorHit {
                        entry_id: "ghost".into(),
                        score: 0.99,
                    },
                    byrag_types::VectorHit {
                        entry_id: "private".into(),
                        score: 0.90,
                    },
                    byrag_types::VectorHit {
                        entry_id: "semantic".into(),
                        score: 0.80,
                    },
                ]
            }
            async fn upsert(&self, _doc: &byrag_types::VectorDoc) {}
            async fn delete(&self, _ids: &[String]) {}
            fn name(&self) -> &'static str {
                "fixed"
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        state
            .index
            .insert_rows(&[
                IndexRow {
                    entry_id: "private".into(),
                    path: "stm/alice/c1.md".into(),
                    line: 1,
                    tier: Tier::Stm,
                    scope: Scope::User,
                    memory_kind: MemoryKind::StmSummary,
                    owner_user_id: Some("alice".into()),
                    created_at: "2026-01-01T00:00:00+00:00".into(),
                    content: "alpha private".into(),
                    metadata: Metadata::new(),
                    pref_key: None,
                    logical_key: None,
                },
                IndexRow {
                    entry_id: "semantic".into(),
                    path: "memory/x.md".into(),
                    line: 1,
                    tier: Tier::Semantic,
                    scope: Scope::Project,
                    memory_kind: MemoryKind::SemanticFact,
                    owner_user_id: None,
                    created_at: "2026-01-01T00:00:00+00:00".into(),
                    content: "alpha shared".into(),
                    metadata: Metadata::new(),
                    pref_key: None,
                    logical_key: None,
                },
            ])
            .unwrap();

        let params = parse_search(&request("alpha", None), &actor("bob")).unwrap();
        let vector: Arc<dyn VectorRecall> = Arc::new(Fixed);
        let (response, used_vector) =
            run_search(state, "t1", "w1", &params, &actor("bob"), &vector, 200)
                .await
                .unwrap();

        assert!(used_vector);
        assert_eq!(response.hits.len(), 1);
        assert_eq!(response.hits[0].entry_id.as_deref(), Some("semantic"));
        assert!(response.hits[0].score > 0.0);
    }

    #[tokio::test]
    async fn vector_and_lexical_ranks_are_rrf_fused() {
        struct Fixed;
        #[async_trait::async_trait]
        impl VectorRecall for Fixed {
            async fn search(&self, _query: &RecallQuery) -> Vec<byrag_types::VectorHit> {
                vec![byrag_types::VectorHit {
                    entry_id: "b".into(),
                    score: 0.9,
                }]
            }
            async fn upsert(&self, _doc: &byrag_types::VectorDoc) {}
            async fn delete(&self, _ids: &[String]) {}
        }

        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        state
            .index
            .insert_rows(&[
                IndexRow {
                    entry_id: "a".into(),
                    path: "memory/x.md".into(),
                    line: 1,
                    tier: Tier::Semantic,
                    scope: Scope::Project,
                    memory_kind: MemoryKind::SemanticFact,
                    owner_user_id: None,
                    created_at: "2026-01-01T00:00:00+00:00".into(),
                    content: "alpha alpha alpha".into(),
                    metadata: Metadata::new(),
                    pref_key: None,
                    logical_key: None,
                },
                IndexRow {
                    entry_id: "b".into(),
                    path: "memory/x.md".into(),
                    line: 4,
                    tier: Tier::Semantic,
                    scope: Scope::Project,
                    memory_kind: MemoryKind::SemanticFact,
                    owner_user_id: None,
                    created_at: "2026-01-01T00:00:00+00:00".into(),
                    content: "alpha beta".into(),
                    metadata: Metadata::new(),
                    pref_key: None,
                    logical_key: None,
                },
            ])
            .unwrap();

        let params = parse_search(&request("alpha", None), &actor("alice")).unwrap();
        let vector: Arc<dyn VectorRecall> = Arc::new(Fixed);
        let (response, _) = run_search(state, "t1", "w1", &params, &actor("alice"), &vector, 200)
            .await
            .unwrap();

        assert_eq!(response.hits.len(), 2);
        // "b" is the only entry the vector backend recalls, so it is rank 0 there;
        // its lexical rank decides the fused score.
        let b_score = response
            .hits
            .iter()
            .find(|hit| hit.entry_id.as_deref() == Some("b"))
            .map(|hit| hit.score)
            .unwrap();
        let a_score = response
            .hits
            .iter()
            .find(|hit| hit.entry_id.as_deref() == Some("a"))
            .map(|hit| hit.score)
            .unwrap();
        assert!((b_score - (1.0 / 61.0 + 1.0 / 62.0)).abs() < 1e-12);
        assert!((a_score - 1.0 / 61.0).abs() < 1e-12);
        assert!(b_score > a_score);
    }

    #[test]
    fn row_passes_applies_every_filter() {
        let mut metadata = Metadata::new();
        metadata.insert("user_id".into(), Value::String("alice".into()));
        let row = IndexRow {
            entry_id: "a".into(),
            path: "stm/alice/c1.md".into(),
            line: 1,
            tier: Tier::Stm,
            scope: Scope::User,
            memory_kind: MemoryKind::StmSummary,
            owner_user_id: Some("alice".into()),
            created_at: "2026-01-01T00:00:00+00:00".into(),
            content: "x".into(),
            metadata,
            pref_key: None,
            logical_key: None,
        };
        let owner = SearchFilters {
            viewer: Some(Viewer::User(Some("alice".into()))),
            ..SearchFilters::default()
        };
        let other = SearchFilters {
            viewer: Some(Viewer::User(Some("bob".into()))),
            ..SearchFilters::default()
        };
        let wrong_tier = SearchFilters {
            tiers: Some(vec![Tier::Semantic]),
            ..owner.clone()
        };
        let wrong_prefix = SearchFilters {
            path_prefixes: Some(vec!["wm/".into()]),
            ..owner.clone()
        };
        assert!(row_passes(&row, &owner));
        assert!(!row_passes(&row, &other));
        assert!(!row_passes(&row, &wrong_tier));
        assert!(!row_passes(&row, &wrong_prefix));
        assert!(row_passes(&row, &SearchFilters::default()));
    }

    #[test]
    fn index_search_is_reachable_without_any_llm_configuration() {
        // The lexical path only needs SQLite; nothing here reads LLM/embedding env.
        let dir = tempfile::tempdir().unwrap();
        let index = WorkspaceIndex::open(dir.path().join("index.sqlite"), 1).unwrap();
        let rows = index
            .search(
                &tokenizer::build_match_queries("x")[0],
                &SearchFilters::default(),
                5,
            )
            .unwrap();
        assert!(rows.is_empty());
    }
}
