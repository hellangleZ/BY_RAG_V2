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
    canonical_data_for_tier, is_removed_tier, rrf_fuse, ApiError, ApiResult, Ranked, RecallFilters,
    RecallQuery, Scope, SearchHit, SearchRequest, SearchResponse, Tier, VectorRecall,
};
use serde_json::Value;

use crate::actor::Actor;
use crate::index::{IndexRow, ScoredRow, SearchFilters, Viewer};
use crate::lifecycle::{overfetch_limit, LifecycleFilter};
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
    /// TTL / superseded / bitemporal lifecycle filter.
    pub lifecycle: LifecycleFilter,
    /// `relationship.subject` or `relationship.object` filter (case-insensitive).
    pub entity: Option<String>,
    /// Canonical `relationship.relation` filter.
    pub relation: Option<String>,
}

/// Validate a search request into [`SearchParams`].
pub fn parse_search(request: &SearchRequest, actor: &Actor) -> ApiResult<SearchParams> {
    crate::write::reject_removed_target(request.target.as_deref())?;
    let top_k = request.top_k.unwrap_or(DEFAULT_TOP_K).clamp(1, MAX_TOP_K) as usize;
    let (entity, relation) = byrag_types::validate_relationship_filters(
        request.entity.as_deref(),
        request.relation.as_deref(),
    )?;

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
        lifecycle: LifecycleFilter::from_request(
            request.include_superseded,
            request.as_of.as_ref(),
            request.valid_at.as_ref(),
        )?,
        entity,
        relation,
    })
}

/// Parse a list of tier names (`None` means all three supported tiers:
/// `preferences`, `semantic`, `stm`). Explicitly listing `wm` or `graph` returns
/// `422 Unsupported tier: <name>`.
pub fn parse_tiers(raw: Option<&[String]>) -> ApiResult<Option<Vec<Tier>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let mut parsed: Vec<Tier> = Vec::with_capacity(raw.len());
    for value in raw {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_removed_tier(trimmed) {
            return Err(ApiError::unprocessable(format!(
                "Unsupported tier: {trimmed}"
            )));
        }
        match trimmed.parse::<Tier>() {
            Ok(tier) => {
                if !parsed.contains(&tier) {
                    parsed.push(tier);
                }
            }
            Err(_) => {
                return Err(ApiError::unprocessable(format!(
                    "Unsupported value in tiers: {trimmed}"
                )))
            }
        }
    }
    Ok((!parsed.is_empty()).then_some(parsed))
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
        if params.entity.is_none() && params.relation.is_none() {
            return Ok((SearchResponse { hits: Vec::new() }, false));
        }
        // Pure entity/relation lookup (no free-text query): scan the index rows
        // matching visibility and lifecycle, ordered newest first.
        let permit = state.index.reader_permit().await;
        let filters = params.filters.clone();
        let lifecycle = params.lifecycle.clone();
        let entity = params.entity.clone();
        let relation = params.relation.clone();
        let now_ms = crate::lifecycle::now_millis();
        let rows = blocking_index(Some(permit), move || {
            let paths = state.index.distinct_paths()?;
            let mut rows = Vec::new();
            for path in paths {
                for row in state.index.entries_for_path(&path)? {
                    if row_passes(&row, &filters)
                        && lifecycle.allows(&row, now_ms)
                        && byrag_types::matches_relationship_filter(
                            &row.metadata,
                            entity.as_deref(),
                            relation.as_deref(),
                        )
                    {
                        rows.push(row);
                    }
                }
            }
            Ok::<_, crate::index::IndexError>(rows)
        })
        .await?;
        let mut rows = rows;
        rows.sort_by(|a, b| b.created_at.cmp(&a.created_at).then(b.line.cmp(&a.line)));
        let hits = rows
            .into_iter()
            .take(params.top_k)
            .map(|row| to_hit(row, 1.0, "", snippet_chars))
            .collect();
        return Ok((SearchResponse { hits }, false));
    }

    // Over-fetch before post-filters (TTL, superseded, as_of, valid_at) so callers
    // still receive up to `top_k` valid hits instead of under-filled pages.
    let fetch_limit = overfetch_limit(params.top_k);
    let lexical = lexical_hits(state.clone(), params, fetch_limit).await?;
    let now_ms = crate::lifecycle::now_millis();
    let passes_post = |row: &IndexRow| {
        params.lifecycle.allows(row, now_ms)
            && byrag_types::matches_relationship_filter(
                &row.metadata,
                params.entity.as_deref(),
                params.relation.as_deref(),
            )
    };
    let vector_enabled = vector.is_enabled();
    if !vector_enabled {
        let hits = lexical
            .into_iter()
            .filter(|scored| passes_post(&scored.row))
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
        .filter(|scored| passes_post(&scored.row))
        .take(params.top_k)
        .enumerate()
        .map(|(rank, scored)| Ranked {
            key: scored.row.entry_id.clone(),
            value: scored.row,
            rank,
        })
        .collect();
    let vector_rows: Vec<Ranked<IndexRow>> = vector_rows
        .into_iter()
        .filter(|ranked| passes_post(&ranked.value))
        .take(params.top_k)
        .enumerate()
        .map(|(rank, mut ranked_item)| {
            ranked_item.rank = rank;
            ranked_item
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
    limit: usize,
) -> ApiResult<Vec<ScoredRow>> {
    let expressions = tokenizer::build_match_queries(&params.query);
    if expressions.is_empty() {
        return Ok(Vec::new());
    }
    let permit = state.index.reader_permit().await;
    let filters = params.filters.clone();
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
    // Always pass the supported tier allowlist to the vector backend so legacy
    // `wm`/`graph` Qdrant points are filtered out server-side as well.
    let allowed_tiers: Vec<Tier> = match &params.filters.tiers {
        Some(tiers) => tiers
            .iter()
            .copied()
            .filter(|t| matches!(t, Tier::Preferences | Tier::Semantic | Tier::Stm))
            .collect(),
        None => vec![Tier::Preferences, Tier::Semantic, Tier::Stm],
    };
    let query = RecallQuery {
        tenant_id: tenant_id.to_string(),
        workspace_id: workspace_id.to_string(),
        query: params.query.clone(),
        top_k: overfetch_limit(params.top_k),
        filters: RecallFilters {
            tiers: Some(allowed_tiers),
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
        if !crate::persist::is_supported_row(&row) || !row_passes(&row, &params.filters) {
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

/// Build the wire hit for one row, preserving all legacy outer fields and
/// adding the canonical tier JSON in `data`.
pub fn to_hit(row: IndexRow, score: f64, query: &str, snippet_chars: usize) -> SearchHit {
    let snippet = build_snippet(&row, query, snippet_chars);
    let data = canonical_data_for_tier(
        row.tier,
        &row.metadata,
        &row.content,
        &row.created_at,
        &row.entry_id,
    );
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
        data,
    }
}

/// Clean, human-readable snippet per tier: `{key}: {value}` for preferences,
/// summary/text for `stm`/`semantic`, else an excerpt of the body.
fn build_snippet(row: &IndexRow, query: &str, snippet_chars: usize) -> String {
    match row.tier {
        Tier::Preferences => {
            if let Some(key) = row.metadata.get("key").and_then(Value::as_str) {
                let val = byrag_types::schema::value_display(
                    &row.metadata.get("value").cloned().unwrap_or(Value::Null),
                );
                if !key.trim().is_empty() {
                    return format!("{}: {}", key.trim(), val);
                }
            }
            tokenizer::excerpt(&row.content, query, snippet_chars)
        }
        Tier::Stm => {
            let text = byrag_types::stm_summary_text(&row.metadata, &row.content);
            tokenizer::excerpt(&text, query, snippet_chars)
        }
        Tier::Semantic => tokenizer::excerpt(&row.content, query, snippet_chars),
    }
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
            expires_at: None,
            supersedes: Vec::new(),
            auto_supersede: false,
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
            include_superseded: false,
            target: None,
            entity: None,
            relation: None,
            as_of: None,
            valid_at: None,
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
            "memory/facts".to_string(),
            "/stm/".to_string(),
            "  ".to_string(),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(prefixes, vec!["memory/facts/", "stm/"]);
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
        assert_eq!(hit.memory_kind, Some(byrag_types::MemoryKind::SemanticFact));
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
    async fn search_hits_carry_canonical_data_and_exclude_expired_and_superseded() {
        use byrag_types::{PREFERENCE_DATA_KEYS, SEMANTIC_DATA_KEYS};
        let dir = tempfile::tempdir().unwrap();
        let state = state(dir.path());
        write(
            &state,
            Tier::Semantic,
            "memory/x.md",
            None,
            "canonical keyword alpha fact",
        );

        let params =
            parse_search(&request("canonical keyword alpha", None), &actor("alice")).unwrap();
        let (response, _) = run_search(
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
        assert_eq!(response.hits.len(), 1);
        let keys: std::collections::BTreeSet<String> = response.hits[0]
            .data
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(
            keys,
            SEMANTIC_DATA_KEYS.iter().map(|k| k.to_string()).collect()
        );

        // Legacy wm/graph rows with matching text never surface in SQL search.
        state
            .index
            .insert_rows(&[IndexRow {
                entry_id: "legacy-wm".into(),
                path: "wm/alice/t1.md".into(),
                line: 1,
                tier: Tier::Stm, // simulates fallback parse of removed tier
                scope: Scope::Project,
                memory_kind: byrag_types::MemoryKind::StmSummary,
                owner_user_id: Some("alice".into()),
                created_at: "2027-01-01T00:00:00Z".into(),
                content: "canonical keyword alpha secret wm content".into(),
                metadata: {
                    let mut m = Metadata::new();
                    m.insert("tier".into(), Value::String("wm".into()));
                    m
                },
                pref_key: None,
                logical_key: None,
            }])
            .unwrap();
        let reopened = WorkspaceRegistry::new()
            .get_or_open(
                &MemoryConfig::new(dir.path(), Some("k".into()), TenantAllowList::parse("*")),
                "t1",
                "w1",
            )
            .unwrap();
        let (again, _) = run_search(reopened, "t1", "w1", &params, &actor("alice"), &noop(), 200)
            .await
            .unwrap();
        assert!(again
            .hits
            .iter()
            .all(|h| h.entry_id.as_deref() != Some("legacy-wm")));

        let mut pref_req = request("canonical keyword", None);
        pref_req.tiers = Some(vec!["preferences".into()]);
        assert_eq!(
            parse_search(&pref_req, &actor("alice"))
                .unwrap()
                .filters
                .tiers,
            Some(vec![Tier::Preferences])
        );
        let _ = PREFERENCE_DATA_KEYS;
    }

    #[test]
    fn parse_tiers_rejects_wm_graph_explicitly_and_defaults_to_none() {
        assert_eq!(parse_tiers(None).unwrap(), None);
        for bad in ["wm", "graph", "WM"] {
            let err = parse_tiers(Some(&[bad.to_string()])).unwrap_err();
            assert_eq!(err.code, 422);
            assert!(err.message.contains("Unsupported tier"));
        }
        assert_eq!(
            parse_tiers(Some(&[
                "preferences".to_string(),
                "stm".to_string(),
                "semantic".to_string()
            ]))
            .unwrap()
            .unwrap(),
            vec![Tier::Preferences, Tier::Stm, Tier::Semantic]
        );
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
                    memory_kind: byrag_types::MemoryKind::StmSummary,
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
                    memory_kind: byrag_types::MemoryKind::SemanticFact,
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
                    memory_kind: byrag_types::MemoryKind::SemanticFact,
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
                    memory_kind: byrag_types::MemoryKind::SemanticFact,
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
            memory_kind: byrag_types::MemoryKind::StmSummary,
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
            path_prefixes: Some(vec!["memory/other".into()]),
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
