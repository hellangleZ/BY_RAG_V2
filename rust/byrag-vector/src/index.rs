//! The vector recall index: embedding, Qdrant storage, search and reranking.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use futures_util::stream::{self, StreamExt};
use serde_json::{json, Value};
use tokio::sync::Semaphore;

use crate::config::VectorConfig;
use crate::error::VectorError;
use crate::filter::{
    cleaned, delete_filter, delete_many_filter, has_empty_list, is_visible, matches_path_prefix,
    prune_filter, search_filter,
};
use crate::ids::point_id;
use crate::qdrant::{self, ScoredPoint};
use crate::query_cache::{
    normalize_query_text, query_vector_cache_key, QueryVectorCache, QueryVectorCacheStats,
};
use crate::types::{
    MemoryPoint, VectorHit, VectorQuery, MAX_TOP_K, PREFIX_OVERFETCH_FACTOR, PREFIX_OVERFETCH_PAD,
};
use crate::{embedding, rerank};

/// Vector recall index over one Qdrant collection.
///
/// Cheap to clone: clones share one pooled HTTP client and one configuration.
/// Every operation is a no-op (or returns an empty result) while
/// [`enabled`](Self::enabled) is `false`.
#[derive(Clone, Debug)]
pub struct MemoryVectorIndex {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    config: VectorConfig,
    http: reqwest::Client,
    query_cache: QueryVectorCache,
    semaphore: Arc<Semaphore>,
    batcher: Arc<crate::batcher::QueryBatcher>,
}

impl MemoryVectorIndex {
    /// Build the index from the process environment.
    ///
    /// Fails only when `QDRANT_COLLECTION` is not a memory collection; missing
    /// or invalid values of every other variable fall back to defaults.
    pub fn from_env() -> Result<Self, VectorError> {
        Self::new(VectorConfig::from_env())
    }

    /// Build the index from an explicit configuration.
    pub fn new(config: VectorConfig) -> Result<Self, VectorError> {
        config.validate()?;
        let query_cache = QueryVectorCache::new(config.query_cache);
        let http = crate::http::build_client();
        let semaphore = Arc::new(Semaphore::new(config.embedding.max_concurrency.max(1)));
        // Share ONE semaphore between the coalescer and bulk write embeddings so total
        // concurrent /embeddings HTTP requests to upstream never exceed `max_concurrency`.
        let expected_dim = config.qdrant.vector_dim;
        let embed_cfg = config.embedding.clone();
        let embed_http = http.clone();
        let batch_fn: crate::batcher::BatchFn = Arc::new(move |texts: Vec<String>| {
            let cfg = embed_cfg.clone();
            let http = embed_http.clone();
            Box::pin(async move {
                embedding::embed_query_batch_raw(
                    &http,
                    &cfg,
                    cfg.query_timeout,
                    expected_dim,
                    &texts,
                )
                .await
            })
        });
        let batcher = crate::batcher::QueryBatcher::new(
            config.embedding.coalesce_window,
            config.embedding.coalesce_max_batch,
            Arc::clone(&semaphore),
            batch_fn,
        );

        Ok(Self {
            inner: Arc::new(Inner {
                config,
                http,
                query_cache,
                semaphore,
                batcher,
            }),
        })
    }

    /// Override the maximum number of concurrent upstream `/embeddings`
    /// requests for this index instance (`1..=64`, default 4).
    pub fn with_max_concurrency(self, max_concurrency: usize) -> Result<Self, VectorError> {
        let mut cfg = self.inner.config.clone();
        cfg.embedding.max_concurrency = max_concurrency.clamp(1, 64);
        Self::new(cfg)
    }

    /// Configured maximum upstream `/embeddings` concurrency (default 4).
    pub fn max_concurrency(&self) -> usize {
        self.inner.config.embedding.max_concurrency
    }

    /// Whether both Qdrant and the embedding endpoint are configured.
    ///
    /// While `false`, [`upsert`](Self::upsert) writes nothing, [`search`](Self::search)
    /// returns an empty vector and [`rerank`](Self::rerank) returns its input.
    pub fn enabled(&self) -> bool {
        self.inner.config.qdrant.is_configured() && self.inner.config.embedding.is_configured()
    }

    /// Whether Qdrant is configured (needed by `delete` and `ensure_collection`).
    pub fn qdrant_configured(&self) -> bool {
        self.inner.config.qdrant.is_configured()
    }

    /// Whether the reranker endpoint is configured.
    pub fn rerank_enabled(&self) -> bool {
        self.inner.config.rerank.is_configured()
    }

    /// The collection this index reads and writes.
    pub fn collection(&self) -> &str {
        &self.inner.config.qdrant.collection
    }

    /// The embedding dimension this index expects.
    pub fn vector_dim(&self) -> usize {
        self.inner.config.qdrant.vector_dim
    }

    /// The configuration in use. API keys are redacted in its `Debug` output.
    pub fn config(&self) -> &VectorConfig {
        &self.inner.config
    }

    /// Create the collection when it does not exist yet.
    ///
    /// Never modifies an existing collection and never touches another one.
    pub async fn ensure_collection(&self) -> Result<(), VectorError> {
        if !self.qdrant_configured() {
            return Ok(());
        }
        qdrant::ensure_collection(&self.inner.http, &self.inner.config.qdrant).await
    }

    /// Embed `text` as a query and return the vector.
    ///
    /// [`EmbeddingConfig::query_prefix`](crate::EmbeddingConfig::query_prefix) is
    /// prepended unless the text already starts with it. The text is normalized
    /// first (trimmed, whitespace collapsed), so two queries that differ only in
    /// whitespace share one embedding.
    ///
    /// The result comes from the query-vector cache when a fresh vector is
    /// cached; otherwise the embedding is computed once for every concurrent
    /// caller of the same key (see [`query_vector_cache_stats`](Self::query_vector_cache_stats)).
    /// A failed embedding is never cached. The request is bounded by
    /// [`EmbeddingConfig::query_timeout`](crate::EmbeddingConfig::query_timeout).
    pub async fn embed_query(&self, text: &str) -> Result<Vec<f32>, VectorError> {
        let config = &self.inner.config.embedding;
        let normalized = normalize_query_text(text);
        let prefix = config.query_prefix.as_str();
        let query = if prefix.is_empty() || normalized.starts_with(prefix) {
            normalized.clone()
        } else {
            format!("{prefix}{normalized}")
        };
        // The key covers the text that is actually embedded (prefix applied
        // once), so "q" and "Query: q" share one entry.
        let key = query_vector_cache_key(&config.model, prefix, &query);
        self.inner
            .query_cache
            .get_or_embed(&key, || self.embed_query_uncached(&query))
            .await
    }

    /// One embedding request for a query, bypassing the cache.
    async fn embed_query_uncached(&self, query: &str) -> Result<Vec<f32>, VectorError> {
        let timeout = self.inner.config.embedding.query_timeout;
        let fut = self.inner.batcher.embed_one(query.to_string());
        match tokio::time::timeout(timeout, fut).await {
            Ok(result) => result,
            Err(_) => Err(VectorError::Response {
                service: "embedding",
                reason: format!("embedding query timed out after {}s", timeout.as_secs_f64()),
            }),
        }
    }

    /// Embed the distinct query texts of one request, once each, in parallel.
    ///
    /// Texts that are blank after normalization are skipped. Results are in
    /// input order: `Ok` holds the vector, `Err` the reason that text could not
    /// be embedded (the caller fails open). At most
    /// configured `max_concurrency` embeddings run at once.
    pub async fn embed_queries(
        &self,
        queries: &[String],
    ) -> Vec<(String, Result<Vec<f32>, VectorError>)> {
        let mut seen: HashSet<String> = HashSet::new();
        let distinct: Vec<&String> = queries
            .iter()
            .filter(|query| {
                let normalized = normalize_query_text(query);
                !normalized.is_empty() && seen.insert(normalized)
            })
            .collect();
        // Build the futures up front with an owned text each: a closure returning
        // an async block that borrows its argument is not general enough over
        // the borrow's lifetime.
        let futures: Vec<_> = distinct
            .into_iter()
            .map(|query| {
                let query = query.clone();
                async move {
                    let vector = self.embed_query(&query).await;
                    (query, vector)
                }
            })
            .collect();
        stream::iter(futures)
            .buffer_unordered(self.inner.config.embedding.max_concurrency.max(1))
            .collect()
            .await
    }

    /// Counters of the query-vector cache (no keys, no text).
    pub fn query_vector_cache_stats(&self) -> QueryVectorCacheStats {
        self.inner.query_cache.stats()
    }

    /// Embed `texts` in batches, preserving input order.
    ///
    /// This is the *write* path (entries are never cached): it is bounded by
    /// [`EmbeddingConfig::write_timeout`](crate::EmbeddingConfig::write_timeout).
    /// Fails when the endpoint is not configured, returns a vector of a
    /// dimension other than [`vector_dim`](Self::vector_dim), or returns a
    /// non-finite component.
    pub async fn embed_texts<S: AsRef<str>>(
        &self,
        texts: &[S],
    ) -> Result<Vec<Vec<f32>>, VectorError> {
        self.embed_texts_with_timeout(texts, self.inner.config.embedding.write_timeout)
            .await
    }

    async fn embed_texts_with_timeout<S: AsRef<str>>(
        &self,
        texts: &[S],
        timeout: Duration,
    ) -> Result<Vec<Vec<f32>>, VectorError> {
        let owned: Vec<String> = texts.iter().map(|text| text.as_ref().to_string()).collect();
        embedding::embed_texts(
            &self.inner.http,
            &self.inner.config.embedding,
            timeout,
            self.vector_dim(),
            &owned,
            &self.inner.semaphore,
        )
        .await
    }

    /// Embed and store `points`; returns the number of points written, or `0`
    /// while the index is disabled.
    ///
    /// The full entry text is embedded, while the stored payload text is clipped
    /// to [`MAX_PAYLOAD_TEXT_CHARS`](crate::MAX_PAYLOAD_TEXT_CHARS). Point ids
    /// are derived from `entry_id`, so re-upserting an entry overwrites it.
    pub async fn upsert(&self, points: Vec<MemoryPoint>) -> Result<usize, VectorError> {
        if points.is_empty() || !self.enabled() {
            return Ok(0);
        }
        let texts: Vec<String> = points.iter().map(|point| point.text.clone()).collect();
        let vectors = self.embed_texts(&texts).await?;
        self.upsert_with_vectors(points, vectors).await
    }

    /// Store `points` with vectors the caller already computed.
    ///
    /// `vectors[i]` belongs to `points[i]`. The collection is created when
    /// missing. Does nothing while Qdrant is not configured.
    pub async fn upsert_with_vectors(
        &self,
        points: Vec<MemoryPoint>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<usize, VectorError> {
        if points.is_empty() {
            return Ok(0);
        }
        if !self.qdrant_configured() {
            return Ok(0);
        }
        if points.len() != vectors.len() {
            return Err(VectorError::InvalidArgument(format!(
                "got {} points but {} vectors",
                points.len(),
                vectors.len()
            )));
        }
        let dim = self.vector_dim();
        let mut payloads = Vec::with_capacity(points.len());
        for (point, vector) in points.iter().zip(&vectors) {
            if point.entry_id.trim().is_empty() {
                return Err(VectorError::InvalidArgument(
                    "entry_id is required for every point".into(),
                ));
            }
            if point.amf_tenant_id.trim().is_empty() || point.amf_workspace_id.trim().is_empty() {
                return Err(VectorError::InvalidArgument(format!(
                    "amf_tenant_id and amf_workspace_id are required (entry `{}`)",
                    point.entry_id
                )));
            }
            if vector.len() != dim {
                return Err(VectorError::InvalidArgument(format!(
                    "entry `{}` has vector dimension {}, expected {dim}",
                    point.entry_id,
                    vector.len()
                )));
            }
            payloads.push((
                point_id(&point.entry_id),
                vector.clone(),
                serde_json::to_value(point.normalized()).map_err(|error| {
                    VectorError::InvalidArgument(format!("payload is not serializable: {error}"))
                })?,
            ));
        }

        self.ensure_collection().await?;
        let points: Vec<Value> = payloads
            .into_iter()
            .map(|(id, vector, payload)| json!({"id": id, "vector": vector, "payload": payload}))
            .collect();
        qdrant::upsert_points(&self.inner.http, &self.inner.config.qdrant, &points).await?;
        Ok(points.len())
    }

    /// Delete entries of one workspace, selected by `entry_id` or by `path`.
    ///
    /// `entry_id` wins when both are given. At least one must be present: a
    /// call that would delete the whole workspace is rejected, also when the
    /// index is disabled. Does nothing while Qdrant is not configured.
    pub async fn delete(
        &self,
        tenant_id: &str,
        workspace_id: &str,
        entry_id: Option<&str>,
        path: Option<&str>,
    ) -> Result<(), VectorError> {
        let filter = delete_filter(tenant_id, workspace_id, entry_id, path)?;
        if !self.qdrant_configured() {
            return Ok(());
        }
        qdrant::delete_points(&self.inner.http, &self.inner.config.qdrant, &filter).await
    }

    /// Delete several entries of one workspace in a single Qdrant request.
    ///
    /// The filter is `tenant AND workspace AND entry_id IN ids`; blank ids are
    /// dropped and a list without any usable id is rejected, so a call can never
    /// delete a whole workspace. Ids that are unknown to Qdrant are ignored.
    /// Does nothing while Qdrant is not configured.
    pub async fn delete_many(
        &self,
        tenant_id: &str,
        workspace_id: &str,
        entry_ids: &[String],
    ) -> Result<(), VectorError> {
        let filter = delete_many_filter(tenant_id, workspace_id, entry_ids)?;
        if !self.qdrant_configured() {
            return Ok(());
        }
        qdrant::delete_points(&self.inner.http, &self.inner.config.qdrant, &filter).await
    }

    /// Recall the entries most similar to `query`.
    ///
    /// Tenant, workspace and actor visibility are enforced by the Qdrant filter
    /// and re-checked locally before a hit is returned. `path_prefixes` are
    /// applied locally after over-fetching. Fails open: any error or timeout
    /// yields an empty vector and a `tracing::warn`.
    pub async fn search(&self, query: VectorQuery) -> Vec<VectorHit> {
        match self.search_inner(query, None).await {
            Ok(hits) => hits,
            Err(error) => {
                tracing::warn!(error = %error, "vector search failed; returning no hits");
                Vec::new()
            }
        }
    }

    /// [`search`](Self::search) with a query vector the caller already computed.
    ///
    /// Used by a backend that primed the query embeddings of one request, so a
    /// query shared by several lanes is embedded once. Fails open like `search`;
    /// a vector of the wrong dimension yields no hits.
    pub async fn search_with_vector(&self, query: VectorQuery, vector: &[f32]) -> Vec<VectorHit> {
        match self.search_inner(query, Some(vector)).await {
            Ok(hits) => hits,
            Err(error) => {
                tracing::warn!(error = %error, "vector search failed; returning no hits");
                Vec::new()
            }
        }
    }

    async fn search_inner(
        &self,
        query: VectorQuery,
        primed: Option<&[f32]>,
    ) -> Result<Vec<VectorHit>, VectorError> {
        if let Some(vector) = primed {
            if vector.len() != self.vector_dim() {
                return Err(VectorError::InvalidArgument(format!(
                    "primed query vector has dimension {}, expected {}",
                    vector.len(),
                    self.vector_dim()
                )));
            }
        }
        if !self.enabled() {
            return Ok(Vec::new());
        }
        if query.tenant_id.trim().is_empty() || query.workspace_id.trim().is_empty() {
            return Err(VectorError::InvalidArgument(
                "tenant_id and workspace_id are required".into(),
            ));
        }
        if query.query_text.trim().is_empty() {
            return Err(VectorError::InvalidArgument(
                "query_text is required".into(),
            ));
        }
        if has_empty_list(&query) {
            // A filter that admits nothing: skip the request instead of
            // letting an empty `any` array reach Qdrant.
            return Ok(Vec::new());
        }

        let top_k = query.clamped_top_k();
        let prefixes = cleaned(&query.path_prefixes);
        let limit = if prefixes.is_empty() {
            top_k
        } else {
            (top_k * PREFIX_OVERFETCH_FACTOR + PREFIX_OVERFETCH_PAD).min(MAX_TOP_K)
        };

        let owned;
        let vector = match primed {
            Some(vector) => vector,
            None => {
                owned = self.embed_query(&query.query_text).await?;
                owned.as_slice()
            }
        };
        let filter = search_filter(&query);
        let qdrant_config = &self.inner.config.qdrant;
        let scored =
            qdrant::query_points(&self.inner.http, qdrant_config, vector, limit, &filter).await?;

        let mut hits = Vec::with_capacity(scored.len().min(top_k));
        for point in scored {
            let (hit, tenant, workspace) = to_hit(point);
            if !is_visible(&hit, &query, tenant.as_deref(), workspace.as_deref()) {
                tracing::warn!(
                    entry_id = %hit.entry_id,
                    "dropping a hit that fails the local tenant/visibility check"
                );
                continue;
            }
            if !prefixes.is_empty() && !matches_path_prefix(&hit.path, &prefixes) {
                continue;
            }
            hits.push(hit);
            if hits.len() == top_k {
                break;
            }
        }
        Ok(hits)
    }

    /// Delete every point of one tenant/workspace whose entry id is not in
    /// `keep_entry_ids` (orphan cleanup after an index rebuild).
    ///
    /// The request is scoped to tenant AND workspace; an empty `keep_entry_ids`
    /// selects every point of that workspace. Does nothing while Qdrant is not
    /// configured. Qdrant does not report how many points a filtered delete
    /// removed, so `Ok(0)` means "the request succeeded", not "nothing was
    /// removed".
    pub async fn prune_workspace(
        &self,
        tenant_id: &str,
        workspace_id: &str,
        keep_entry_ids: &[String],
    ) -> Result<usize, VectorError> {
        let filter = prune_filter(tenant_id, workspace_id, keep_entry_ids)?;
        if !self.qdrant_configured() {
            return Ok(0);
        }
        qdrant::delete_by_filter(&self.inner.http, &self.inner.config.qdrant, &filter).await?;
        Ok(0)
    }

    /// Re-order `hits` with the cross-encoder reranker.
    ///
    /// At most [`MAX_RERANK_DOCS`](crate::MAX_RERANK_DOCS) hits are scored;
    /// `top_n` caps the result (`None` keeps every hit). Fails open: when the
    /// reranker is not configured, unreachable, slow or answers with garbage,
    /// the input order is returned (truncated to `top_n`). Hits are never sent
    /// for fewer than two candidates.
    pub async fn rerank(
        &self,
        query: &str,
        hits: Vec<VectorHit>,
        top_n: Option<usize>,
    ) -> Vec<VectorHit> {
        let limit = top_n.unwrap_or(hits.len());
        let fallback = |mut hits: Vec<VectorHit>| {
            hits.truncate(limit);
            hits
        };
        if hits.len() < 2 || limit == 0 || !self.rerank_enabled() || query.trim().is_empty() {
            return fallback(hits);
        }
        let result = rerank::rerank_hits(
            &self.inner.http,
            &self.inner.config.rerank,
            query,
            &hits,
            limit,
        )
        .await;
        match result {
            Ok(reranked) => reranked,
            Err(error) => {
                tracing::warn!(error = %error, "rerank failed; keeping the input order");
                fallback(hits)
            }
        }
    }
}

/// Convert a Qdrant result into a hit, also returning the `amf_*` ids stored on
/// the point for the local tenant check.
fn to_hit(point: ScoredPoint) -> (VectorHit, Option<String>, Option<String>) {
    let payload = point.payload;
    let text = |key: &str| payload_str(&payload, key).unwrap_or_default().to_string();
    let hit = VectorHit {
        entry_id: text("entry_id"),
        path: text("path"),
        line: payload
            .get("line")
            .and_then(Value::as_i64)
            .unwrap_or_default(),
        score: point.score,
        tier: text("tier"),
        scope: text("scope"),
        memory_kind: text("memory_kind"),
        owner_user_id: text("owner_user_id"),
        created_at: text("created_at"),
        text: text("text"),
        content_hash: text("content_hash"),
    };
    let tenant = payload_str(&payload, "amf_tenant_id").map(str::to_string);
    let workspace = payload_str(&payload, "amf_workspace_id").map(str::to_string);
    (hit, tenant, workspace)
}

fn payload_str<'a>(payload: &'a Value, key: &str) -> Option<&'a str> {
    payload.get(key).and_then(Value::as_str)
}
