//! The memory service: public façade over storage, index, search and reads.
//!
//! Every method takes already-parsed request types and returns
//! [`byrag_types::ApiResult`]. The HTTP layer ([`crate::http`]) is a thin adapter
//! on top; other crates can embed the service directly.

use std::sync::Arc;
use std::time::Instant;

use byrag_types::{
    ApiError, ApiResult, DeleteByPathRequest, DeleteRequest, DeleteResponse, GetRequest,
    GetResponse, IndexStats, ReadData, ReadRequest, RebuildRequest, RebuildResponse, SearchRequest,
    SearchResponse, StatsRequest, StatsResponse, StatusRequest, StatusResponse, VectorDoc,
    WriteRequest, WriteResponse,
};

use crate::actor::Actor;

#[derive(serde::Deserialize)]
pub(crate) struct ListRequest {
    tenant_id: String,
    workspace_id: String,
    actor_user_id: Option<String>,
    actor_role: Option<String>,
    query: Option<String>,
    entry_id: Option<String>,
    tier: Option<byrag_types::Tier>,
    lifecycle: Option<String>,
    offset: Option<usize>,
    limit: Option<usize>,
}
use crate::config::MemoryConfig;
use crate::files;
use crate::metrics::Metrics;
use crate::persist::write_entry;
use crate::read::read_memory_primed;
use crate::search::{parse_search, run_search_primed};
use crate::workspace::{blocking_index, WorkspaceRegistry, WorkspaceState};
use crate::write::plan_write;

/// One memory service instance (one data root, one key, one tenant allow-list).
#[derive(Debug)]
pub struct MemoryService {
    config: MemoryConfig,
    workspaces: WorkspaceRegistry,
    metrics: Arc<Metrics>,
}

impl MemoryService {
    /// Create a service from `config`.
    pub fn new(config: MemoryConfig) -> Self {
        Self {
            config,
            workspaces: WorkspaceRegistry::new(),
            metrics: Arc::new(Metrics::new()),
        }
    }

    /// Shared counters, exposed through `GET /metrics`.
    pub fn metrics(&self) -> Arc<Metrics> {
        self.metrics.clone()
    }

    /// `GET /metrics` body: the service counters plus, when the vector backend
    /// has a query-vector cache, its counters (numbers only).
    pub fn metrics_text(&self) -> String {
        let mut text = self.metrics.render_prometheus();
        if let Some(cache) = self.config.vector.query_vector_cache_stats() {
            for (name, kind, value) in [
                ("hits_total", "counter", cache.hits as f64),
                ("misses_total", "counter", cache.misses as f64),
                ("coalesced_total", "counter", cache.coalesced as f64),
                ("inflight", "gauge", cache.inflight as f64),
                ("entries", "gauge", cache.entries as f64),
                ("capacity", "gauge", cache.capacity as f64),
                ("ttl_seconds", "gauge", cache.ttl_s),
            ] {
                let name = format!("byrag_memory_query_vector_cache_{name}");
                text.push_str(&format!("# TYPE {name} {kind}\n"));
                text.push_str(&format!("{name} {value}\n"));
            }
        }
        text
    }

    /// The configuration this service was built with.
    pub fn config(&self) -> &MemoryConfig {
        &self.config
    }

    /// Registry of open workspaces.
    pub fn workspaces(&self) -> &WorkspaceRegistry {
        &self.workspaces
    }

    /// Validate scope, authorize the tenant, and open the workspace.
    fn scoped(&self, tenant_id: &str, workspace_id: &str) -> ApiResult<Arc<WorkspaceState>> {
        let tenant = require_scope_part(tenant_id, "tenant_id")?;
        let workspace = require_scope_part(workspace_id, "workspace_id")?;
        if !self.config.allowed_tenants.allows(&tenant) {
            return Err(ApiError::forbidden(
                "tenant is not allowed to use this service",
            ));
        }
        self.workspaces
            .get_or_open(&self.config, &tenant, &workspace)
    }

    /// `POST /v1/memory/write`
    pub async fn write(&self, request: WriteRequest) -> ApiResult<WriteResponse> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let actor = Self::write_actor(&request);
        let plan = plan_write(&request, &actor)?;
        // The persisted body, not the raw request: for `preferences` fallback
        // it is the rendered entry, and it is the same text an index rebuild
        // would re-embed.
        let indexed = IndexedEntry {
            tier: plan.tier,
            scope: plan.scope.clone(),
            memory_kind: plan.memory_kind(),
            owner: plan.owner.clone(),
            content: plan.content.clone(),
            metadata: plan.metadata.clone(),
        };
        let response = write_entry(
            state,
            plan,
            request.tenant_id.trim().to_string(),
            request.workspace_id.trim().to_string(),
            &actor,
        )
        .await?;
        if self.config.vector.is_enabled() {
            self.index_vector(&request, &response, &indexed).await;
            // A replaced entry no longer exists in the index; its vector point
            // must not outlive it. The new point is written first, and the new
            // id is never deleted (every write assigns a fresh `entry_id`).
            let superseded: Vec<String> = response
                .superseded_entry_ids
                .iter()
                .filter(|id| *id != &response.entry_id)
                .cloned()
                .collect();
            if !superseded.is_empty() {
                self.config
                    .vector
                    .delete_scoped(
                        request.tenant_id.trim(),
                        request.workspace_id.trim(),
                        &superseded,
                    )
                    .await;
            }
        }
        self.metrics.inc_writes();
        Ok(response)
    }

    /// Caller identity of a write: `actor_user_id`, else the AMF `user_id`.
    fn write_actor(request: &WriteRequest) -> Actor {
        Actor::new(
            byrag_types::write_owner_fallback(request),
            request.actor_role.as_deref(),
        )
    }

    /// List authorized versions (including scheduled and superseded rows). No vector or LLM calls.
    pub(crate) async fn list(&self, request: ListRequest) -> ApiResult<serde_json::Value> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let actor = Actor::new(
            request.actor_user_id.as_deref(),
            request.actor_role.as_deref(),
        );
        let query = request.query.unwrap_or_default().trim().to_lowercase();
        let current = crate::lifecycle::LifecycleFilter {
            valid_at_ms: Some(crate::lifecycle::now_millis()),
            ..Default::default()
        };
        let filter = crate::lifecycle::LifecycleFilter {
            include_superseded: true,
            ..Default::default()
        };
        blocking_index(None, move || -> ApiResult<_> {
            let mut hits = Vec::new();
            for path in ["memory/", "preferences/", "stm/"] {
                for row in state.index.entries_with_path_prefix(path)? {
                    if !actor.can_read(row.tier, row.owner_user_id.as_deref())
                        || !filter.check_row(&row)
                        || request.tier.is_some_and(|tier| tier != row.tier)
                        || match request.lifecycle.as_deref() {
                            Some("current") => !current.check_row(&row),
                            Some("archive") => current.check_row(&row),
                            _ => false,
                        }
                        || request.entry_id.as_ref().is_some_and(|id| {
                            id != &row.entry_id
                                && !(row.tier == byrag_types::Tier::Preferences
                                    && row
                                        .metadata
                                        .get("_versions")
                                        .and_then(serde_json::Value::as_array)
                                        .is_some_and(|history| {
                                            history.iter().any(|old| old["id"] == *id)
                                        }))
                        })
                        || (!query.is_empty()
                            && !row.content.to_lowercase().contains(&query)
                            && !row.entry_id.to_lowercase().contains(&query))
                    {
                        continue;
                    }
                    hits.push(crate::search::to_hit(row, 0.0, "", 4000));
                }
            }
            hits.sort_by(|a, b| (&b.created_at, &b.entry_id).cmp(&(&a.created_at, &a.entry_id)));
            let total = hits.len();
            let offset = request.offset.unwrap_or(0);
            let limit = request.limit.unwrap_or(50).clamp(1, 200);
            let items: Vec<_> = hits.into_iter().skip(offset).take(limit).collect();
            Ok(serde_json::json!({"total":total, "items":items, "offset":offset}))
        })
        .await
    }

    /// `POST /v1/memory/search` — pure retrieval, never an LLM call.
    pub async fn search(&self, request: SearchRequest) -> ApiResult<SearchResponse> {
        self.search_primed(request, None).await
    }

    /// [`search`](Self::search) with a query embedding primed for the batch
    /// this search belongs to (see [`retrieve`](Self::retrieve)).
    pub async fn search_primed(
        &self,
        request: SearchRequest,
        primed: Option<&byrag_types::QueryVectors>,
    ) -> ApiResult<SearchResponse> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let actor = Actor::new(
            request.actor_user_id.as_deref(),
            request.actor_role.as_deref(),
        );
        let params = parse_search(&request, &actor)?;
        let started = Instant::now();
        let (mut response, used_vector) = run_search_primed(
            state,
            &request.tenant_id,
            &request.workspace_id,
            &params,
            &actor,
            &self.config.vector,
            primed,
            self.config.snippet_chars,
        )
        .await?;
        for hit in &mut response.hits {
            hit.metadata.remove("_versions");
        }
        self.metrics
            .observe_search(started.elapsed(), response.hits.len(), used_vector);
        Ok(response)
    }

    /// `POST /v1/memory/read`
    pub async fn read(&self, request: ReadRequest) -> ApiResult<ReadData> {
        self.read_primed(request, None).await
    }

    /// [`read`](Self::read) with a query embedding primed for the batch this
    /// read belongs to (see [`retrieve`](Self::retrieve)).
    pub async fn read_primed(
        &self,
        request: ReadRequest,
        primed: Option<&byrag_types::QueryVectors>,
    ) -> ApiResult<ReadData> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let actor = Actor::new(
            request.actor_user_id.as_deref(),
            request.actor_role.as_deref(),
        );
        let _ = primed;
        let data = read_memory_primed(state, &request, &actor, None).await?;
        self.metrics.inc_reads();
        Ok(data)
    }

    /// `POST /v1/memory/retrieve`: several reads and searches in one round trip.
    ///
    /// See [`crate::retrieve`] for the scope, actor and failure rules. Never an
    /// LLM call.
    pub async fn retrieve(
        self: &Arc<Self>,
        request: byrag_types::RetrieveRequest,
    ) -> ApiResult<byrag_types::RetrieveResponse> {
        crate::retrieve::retrieve(self, request).await
    }

    /// `POST /v1/memory/get`
    pub async fn get(&self, request: GetRequest) -> ApiResult<GetResponse> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let actor = Actor::new(
            request.actor_user_id.as_deref(),
            request.actor_role.as_deref(),
        );
        let response = files::get_memory(state, &request, &actor).await?;
        self.metrics.inc_gets();
        Ok(response)
    }

    /// `POST /v1/memory/delete_by_path`
    pub async fn delete_by_path(&self, request: DeleteByPathRequest) -> ApiResult<DeleteResponse> {
        self.delete_with_key(request, None).await
    }

    async fn delete_with_key(
        &self,
        request: DeleteByPathRequest,
        key: Option<&str>,
    ) -> ApiResult<DeleteResponse> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let actor = Actor::new(
            request.actor_user_id.as_deref(),
            request.actor_role.as_deref(),
        );
        let removed = files::delete_entries(state, &request, &actor, key).await?;
        self.metrics.inc_deletes(removed.count);
        if !removed.entry_ids.is_empty() && self.config.vector.is_enabled() {
            self.config
                .vector
                .delete_scoped(
                    request.tenant_id.trim(),
                    request.workspace_id.trim(),
                    &removed.entry_ids,
                )
                .await;
        }
        Ok(DeleteResponse {
            deleted: removed.count,
        })
    }

    /// `POST /v1/memory/delete` (AMF `DeleteRequest`).
    ///
    /// Same envelope as [`delete_by_path`](Self::delete_by_path). A blank
    /// `path` with an `entry_id` deletes that entry; a blank `path` without any
    /// selector is a `400`. When `key` is given, only the entries of `path`
    /// carrying that preference key are removed (never the whole file).
    pub async fn delete(&self, request: DeleteRequest) -> ApiResult<DeleteResponse> {
        let key = request.key.clone();
        self.delete_with_key(request.into_delete_by_path(), key.as_deref())
            .await
    }

    /// `POST /v1/memory/stats`
    ///
    /// Every count comes from the workspace's SQLite index; no Markdown file is
    /// read. The workspace is opened (and its index created) when it does not
    /// exist yet, so an empty workspace answers with zeros.
    pub async fn stats(&self, request: StatsRequest) -> ApiResult<StatsResponse> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let permit = state.index.reader_permit().await;
        let response = blocking_index(
            Some(permit),
            move || -> Result<_, crate::index::IndexError> {
                let index = &state.index;
                Ok(StatsResponse {
                    entries: index.count_entries()?,
                    by_tier: index.counts_by_tier()?,
                    by_scope: index.counts_by_scope()?,
                    by_memory_kind: index.counts_by_memory_kind()?,
                    files: index.count_paths()?,
                    index: IndexStats {
                        ok: index.fts_available(),
                        schema_version: index.schema_version()?,
                        vector_enabled: false,
                    },
                })
            },
        )
        .await?;
        Ok(StatsResponse {
            index: IndexStats {
                vector_enabled: self.config.vector.is_enabled(),
                ..response.index
            },
            ..response
        })
    }

    /// `POST /v1/memory/index/rebuild`
    ///
    /// Re-indexes every Markdown file of the workspace and, when a vector
    /// backend is enabled, re-upserts every entry into it (best effort: a
    /// vector failure is reported in `vector_failed` and never fails the
    /// rebuild).
    pub async fn rebuild(&self, request: RebuildRequest) -> ApiResult<RebuildResponse> {
        let state = self.scoped(&request.tenant_id, &request.workspace_id)?;
        let guard = WorkspaceRegistry::lock_for_write(&state).await;
        let rebuild_state = state.clone();
        let rebuilt = blocking_index(None, move || {
            let _guard = guard;
            crate::persist::rebuild(&rebuild_state)
        })
        .await?;

        let mut vector_upserted = 0;
        let mut vector_failed = false;
        if self.config.vector.is_enabled() {
            let tenant = request.tenant_id.trim().to_string();
            let workspace = request.workspace_id.trim().to_string();
            let permit = state.index.reader_permit().await;
            let index_state = state.clone();
            let (scope_tenant, scope_workspace) = (tenant.clone(), workspace.clone());
            let docs = blocking_index(Some(permit), move || {
                Ok::<_, crate::index::IndexError>(all_vector_docs(
                    &index_state,
                    &scope_tenant,
                    &scope_workspace,
                ))
            })
            .await?;
            for chunk in docs.chunks(REBUILD_VECTOR_BATCH) {
                match self.config.vector.try_upsert_many(chunk).await {
                    Ok(written) => vector_upserted += written as u64,
                    Err(error) => {
                        // Best effort: the lexical rebuild already succeeded.
                        vector_failed = true;
                        tracing::warn!(error = %error, "vector re-upsert failed during rebuild");
                    }
                }
            }
            // Every live entry is in the backend now: drop the points of this
            // workspace whose entry is gone (orphans of replaced entries).
            let keep_ids: Vec<String> = docs.iter().map(|doc| doc.entry_id.clone()).collect();
            match self
                .config
                .vector
                .prune_workspace(&tenant, &workspace, &keep_ids)
                .await
            {
                Ok(_) => {}
                Err(error) => {
                    vector_failed = true;
                    tracing::warn!(error = %error, "vector orphan cleanup failed during rebuild");
                }
            }
        }
        Ok(RebuildResponse {
            rebuilt,
            vector_upserted,
            vector_failed,
        })
    }

    /// `GET /v1/memory/status`
    pub fn status(&self, _request: StatusRequest) -> StatusResponse {
        let capabilities = Capabilities::from_env();
        let vector_enabled = self.config.vector.is_enabled();
        let data_root = self.config.data_root.display().to_string();
        StatusResponse {
            mode: "byrag".to_string(),
            profile: "byrag".to_string(),
            backend: "byrag_memory".to_string(),
            store: true,
            retrieve: true,
            bulk_retrieve: true,
            fts: true,
            vector: vector_enabled,
            rerank: capabilities.rerank,
            decision: capabilities.decision,
            llm: capabilities.llm,
            degraded: false,
            upstream: None,
            vector_enabled,
            embedding_model: capabilities.embedding_model,
            rerank_model: capabilities.rerank_model,
            decision_model: DECISION_MODEL.to_string(),
            llm_model: capabilities.llm_model,
            file_root: data_root.clone(),
            index_rebuild_required: false,
            service: "byrag-mem".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            vector_backend: self.config.vector.name().to_string(),
            data_root,
            workspaces: self.workspaces.len(),
            api_key_configured: self.config.api_key.is_some(),
            tenants_configured: self.config.allowed_tenants.is_configured(),
            query_vector_cache: self.config.vector.query_vector_cache_stats(),
        }
    }

    /// Best-effort vector upsert; a backend failure never fails the write.
    async fn index_vector(
        &self,
        request: &WriteRequest,
        response: &WriteResponse,
        indexed: &IndexedEntry,
    ) {
        let doc = byrag_types::VectorDoc {
            tenant_id: request.tenant_id.trim().to_string(),
            workspace_id: request.workspace_id.trim().to_string(),
            entry_id: response.entry_id.clone(),
            content: byrag_types::enriched_text(&indexed.metadata, &indexed.content),
            path: response.path.clone(),
            line: response.line_start,
            tier: indexed.tier,
            scope: indexed.scope.clone(),
            memory_kind: indexed.memory_kind,
            owner_user_id: indexed.owner.clone(),
            created_at: response.created_at.clone(),
            metadata: indexed.metadata.clone(),
        };
        self.config.vector.upsert(&doc).await;
    }
}

/// The parts of a validated write plan the vector backend needs.
struct IndexedEntry {
    tier: byrag_types::Tier,
    scope: byrag_types::Scope,
    memory_kind: byrag_types::MemoryKind,
    owner: Option<String>,
    content: String,
    metadata: byrag_types::Metadata,
}

/// Entries re-upserted into the vector backend per call during a rebuild.
const REBUILD_VECTOR_BATCH: usize = 64;

/// Decision router model reported in `/v1/memory/status`.
pub const DECISION_MODEL: &str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16";

/// Which optional model endpoints are configured (names and models only, never keys).
///
/// The memory service never calls an LLM or the decision router on any request
/// path. With a configured vector backend it may call the embedding service and,
/// when `RERANK_BASE_URL` is set and the `VECTOR_RERANK_POLICY` allows it, the
/// reranker as part of vector recall. These flags report the environment so that
/// AMF can tell what the deployment has configured.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// `RERANK_BASE_URL` is set (describes the environment for AMF status
    /// reporting; the reranker is used during vector recall when the
    /// `VECTOR_RERANK_POLICY` allows it).
    pub rerank: bool,
    /// `DECISION_API_URL` is set.
    pub decision: bool,
    /// `LLM_BASE_URL` is set.
    pub llm: bool,
    /// `EMBEDDING_MODEL`, when set.
    pub embedding_model: Option<String>,
    /// `RERANK_MODEL`, when set.
    pub rerank_model: Option<String>,
    /// `LLM_MODEL`, when set.
    pub llm_model: Option<String>,
}

impl Capabilities {
    /// Read the capabilities from the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Read the capabilities through an arbitrary lookup (used by tests).
    pub fn from_lookup<F>(lookup: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let text = |key: &str| {
            lookup(key)
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        Self {
            rerank: text("RERANK_BASE_URL").is_some(),
            decision: text("DECISION_API_URL").is_some(),
            llm: text("LLM_BASE_URL").is_some(),
            embedding_model: text("EMBEDDING_MODEL"),
            rerank_model: text("RERANK_MODEL"),
            llm_model: text("LLM_MODEL"),
        }
    }
}

/// Every indexed entry of a workspace as a vector document.
fn all_vector_docs(state: &WorkspaceState, tenant_id: &str, workspace_id: &str) -> Vec<VectorDoc> {
    let mut docs = Vec::new();
    let Ok(paths) = state.index.distinct_paths() else {
        return docs;
    };
    for path in paths {
        let Ok(rows) = state.index.entries_for_path(&path) else {
            continue;
        };
        docs.extend(rows.into_iter().map(|row| VectorDoc {
            tenant_id: tenant_id.to_string(),
            workspace_id: workspace_id.to_string(),
            entry_id: row.entry_id,
            content: byrag_types::enriched_text(&row.metadata, &row.content),
            path: row.path,
            line: row.line,
            tier: row.tier,
            scope: row.scope,
            memory_kind: row.memory_kind,
            owner_user_id: row.owner_user_id,
            created_at: row.created_at,
            metadata: row.metadata,
        }));
    }
    docs
}

fn require_scope_part(value: &str, field: &str) -> ApiResult<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("Missing {field}")));
    }
    crate::path_id::encode_dir_component(trimmed, field)?;
    Ok(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TenantAllowList;
    use serde_json::json;

    fn service(root: &std::path::Path, tenants: &str) -> MemoryService {
        MemoryService::new(MemoryConfig::new(
            root,
            Some("k".into()),
            TenantAllowList::parse(tenants),
        ))
    }

    fn write_request(tenant: &str, workspace: &str) -> WriteRequest {
        serde_json::from_value(json!({
            "tenant_id": tenant,
            "workspace_id": workspace,
            "tier": "semantic",
            "content": "hello"
        }))
        .unwrap()
    }

    #[tokio::test]
    async fn scope_is_required_validated_and_authorized() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(dir.path(), "tenant-a");

        assert_eq!(
            service
                .write(write_request("", "w1"))
                .await
                .unwrap_err()
                .code,
            400
        );
        assert_eq!(
            service
                .write(write_request("tenant-a", "  "))
                .await
                .unwrap_err()
                .code,
            400
        );
        assert_eq!(
            service
                .write(write_request("tenant-b", "w1"))
                .await
                .unwrap_err()
                .code,
            403
        );
        // Traversal-shaped ids are stored under encoded directories INSIDE data_root.
        service
            .write(write_request("tenant-a", "../w1"))
            .await
            .unwrap();
        assert!(service
            .config
            .data_root
            .join("tenant-a")
            .join("%2E%2E%2Fw1")
            .is_dir());
        assert!(!service.config.data_root.join("w1").exists());
        assert!(service.write(write_request("tenant-a", "w1")).await.is_ok());
        assert_eq!(service.workspaces().len(), 2);
    }

    #[test]
    fn capabilities_are_derived_from_the_environment_without_secrets() {
        let empty = Capabilities::from_lookup(|_| None);
        assert_eq!(empty, Capabilities::default());
        assert!(!empty.rerank && !empty.decision && !empty.llm);
        assert_eq!(empty.embedding_model, None);
        assert_eq!(empty.llm_model, None);

        let configured = Capabilities::from_lookup(|key| {
            match key {
                "RERANK_BASE_URL" => Some(" http://host/v1 ".to_string()),
                "DECISION_API_URL" => Some("http://host/decide".to_string()),
                "LLM_BASE_URL" => Some("http://host/v1".to_string()),
                "EMBEDDING_MODEL" => Some(" embed-model ".to_string()),
                "RERANK_MODEL" => Some("rerank-model".to_string()),
                "LLM_MODEL" => Some("  ".to_string()),
                // Keys must never be read or reported.
                "RERANK_API_KEY" | "LLM_API_KEY" | "DECISION_API_KEY" | "EMBEDDING_API_KEY" => {
                    Some("super-secret-value".to_string())
                }
                _ => None,
            }
        });
        assert!(configured.rerank);
        assert!(configured.decision);
        assert!(configured.llm);
        assert_eq!(configured.embedding_model.as_deref(), Some("embed-model"));
        assert_eq!(configured.rerank_model.as_deref(), Some("rerank-model"));
        assert_eq!(configured.llm_model, None, "a blank value is unset");
        let rendered = format!("{configured:?}");
        assert!(!rendered.contains("super-secret-value"));
        assert_eq!(
            DECISION_MODEL,
            "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"
        );
    }

    #[tokio::test]
    async fn metrics_track_writes_and_searches() {
        let dir = tempfile::tempdir().unwrap();
        let service = service(dir.path(), "*");
        service.write(write_request("t", "w")).await.unwrap();
        let search: SearchRequest = serde_json::from_value(json!({
            "tenant_id": "t", "workspace_id": "w", "query": "hello"
        }))
        .unwrap();
        let response = service.search(search).await.unwrap();
        assert_eq!(response.hits.len(), 1);
        let text = service.metrics().render_prometheus();
        assert!(text.contains("byrag_memory_writes_total 1"));
        assert!(text.contains("byrag_memory_searches_total 1"));
        assert!(text.contains("byrag_memory_search_hits_total 1"));
    }
}
