//! Ontology-guided knowledge graph construction (shared by `/graph/build`, URL ingest and jobs).
//!
//! Port of `graph_builder.py` (`origin/feat/fastapi-interface` `cf5edef`):
//! - ontology-guided LLM extraction per chunk (bounded concurrency, `json_object` mode,
//!   `GRAPH_MAX_TOKENS` default 12000 (sized for reasoning models so thinking tokens do not exhaust the budget), `temperature=0.2`, up to 1 contextual retry on failure);
//! - noise / generic-alias filtering via `Ontology::validate_and_normalize_canonical_rels`;
//! - evidence-preserving upsert via `graph_store::write_chunk` (`ByragGraph` revision + undo
//!   invalidation committed atomically with each chunk);
//! - optional guarded post-build entity resolution (`dedup::BuildResolutionSettings`);
//! - `build_ontology_graph_with_progress` per-chunk completion callback preserved.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::stream::{self, StreamExt};
use serde_json::Value;
#[cfg(test)]
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::clients::llm::{CompletionOptions, Message};
use crate::error::{ApiError, ApiResult};
use crate::graph::graph_store;
use crate::ontology::{load_tenant_ontology, parse_json_object, NormalizedEntity, NormalizedRelation, Ontology};
use crate::state::AppState;
use crate::util::validate_tenant_id;

/// Longest text accepted by graph text builds, in characters.
pub const MAX_ONTOLOGY_BUILD_TEXT_CHARS: usize = 200_000;
/// Hard cap on chunk count for a single build.
pub const MAX_ONTOLOGY_BUILD_CHUNKS: usize = 2_500;
/// Overlap characters used by Python `GraphBuilder` and `enforce_graph_chunk_limit`.
pub const GRAPH_CHUNK_OVERLAP: usize = 200;
/// Per-chunk warnings cap (Python `extraction.warnings[:10]`).
pub const PER_CHUNK_WARNING_LIMIT: usize = 10;
/// Total warnings cap per build (Python `result.ontology_warnings[:50]`).
pub const TOTAL_WARNING_LIMIT: usize = 50;
/// Per-chunk extraction retries (`max_retries: int = 1` in `extract_from_chunk`).
pub const EXTRACTION_MAX_RETRIES: usize = 1;

const SENTENCE_SEPARATORS: [&str; 8] =
    ["\n\n", "。", "！", "？", "\n", ". ", "! ", "? "];

/// Mirror of Python `_SECTION_BOUNDARY_RE` (`\n(?=\s*(?:...))`), matching without lookahead.
fn section_boundary_re() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(r"(?i)^[\s\x{1C}-\x{1F}]*(?:#{1,6}[\s\x{1C}-\x{1F}]+|第[一二三四五六七八九十百千0-9]+[章节条款回]|Chapter[\s\x{1C}-\x{1F}]+\d+|Section[\s\x{1C}-\x{1F}]+\d+)")
            .expect("valid section heading regex")
    })
}

fn is_py_whitespace(ch: char) -> bool {
    ch.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&ch)
}

fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_whitespace)
}

fn char_byte_indices(text: &str) -> Vec<usize> {
    text.char_indices().map(|(index, _)| index).collect()
}

/// Split `text` like `data_loader.chunk_text` with an explicit `overlap` (mirrors Python).
///
/// Preserves the exact chunk count and boundaries used by `enforce_graph_chunk_limit`
/// and existing fan-out tests.
pub fn chunk_text_with_overlap(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    if chunk_size == 0 || py_strip(text).is_empty() {
        return Vec::new();
    }
    if text.chars().count() <= chunk_size {
        return vec![py_strip(text).to_string()];
    }
    let overlap = overlap.min(chunk_size / 2);
    let char_indices = char_byte_indices(text);
    let char_to_byte =
        |chars: usize| -> usize { char_indices.get(chars).copied().unwrap_or(text.len()) };
    let char_len = char_indices.len();
    let re = section_boundary_re();

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < char_len {
        let mut end = (start + chunk_size).min(char_len);
        if end < char_len {
            let window_start = char_to_byte(start);
            let window_end = char_to_byte(end);
            let window = &text[window_start..window_end];
            let half = chunk_size / 2;
            let mut snapped = false;

            for (index, _) in window.match_indices('\n').rev() {
                let pos_chars =
                    char_indices.partition_point(|offset| *offset < window_start + index);
                if pos_chars <= start + half {
                    continue;
                }
                if re.is_match(&window[index + 1..]) {
                    end = pos_chars;
                    snapped = true;
                    break;
                }
            }

            if !snapped {
                for separator in SENTENCE_SEPARATORS {
                    if let Some(position) = window.rfind(separator) {
                        let position_chars = char_indices
                            .partition_point(|offset| *offset < window_start + position);
                        if position_chars > start + half {
                            end = position_chars + separator.chars().count();
                            break;
                        }
                    }
                }
            }
        }

        let chunk = py_strip(&text[char_to_byte(start)..char_to_byte(end)]);
        if !chunk.is_empty() {
            chunks.push(chunk.to_string());
        }
        if end >= char_len {
            break;
        }
        let next = end.saturating_sub(overlap);
        start = if next > start { next } else { end };
    }
    chunks
}

/// Contextual header for a chunk (section heading + source label, mirroring `data_loader.py`).
fn contextualize_chunk(chunk: &str, source: &str, full_text: &str) -> String {
    let trimmed = chunk.trim_start();
    let first_line = trimmed.split('\n').next().unwrap_or("").trim();
    let short_section: Option<&str> = if first_line.is_empty() || first_line.chars().count() > 60 {
        None
    } else if first_line.starts_with('#')
        || first_line.starts_with("第")
        || first_line.starts_with("Chapter")
        || first_line.starts_with("Section")
    {
        Some(first_line)
    } else {
        let _ = full_text;
        None
    };
    let label = source.rsplit(':').next().unwrap_or(source);
    match short_section {
        Some(sec) => format!("[{label} | {sec}]\n{chunk}"),
        None if !label.is_empty() => format!("[{label}]\n{chunk}"),
        None => chunk.to_string(),
    }
}

/// Effective graph fan-out chunk cap: `min(GRAPH_BUILD_MAX_CHUNKS, MAX_GRAPH_CHUNKS)` clamped to `1..=2500`.
pub fn effective_graph_chunk_limit(state: &AppState) -> usize {
    state
        .config
        .graph
        .build_max_chunks
        .min(state.config.graph.max_graph_chunks)
        .clamp(1, MAX_ONTOLOGY_BUILD_CHUNKS)
}

/// Exact count of chunks Python `GraphBuilder` yields (`overlap=200`).
pub fn count_graph_chunks(text: &str, chunk_size: usize) -> usize {
    chunk_text_with_overlap(text, chunk_size, GRAPH_CHUNK_OVERLAP).len()
}

/// Enforce `enforce_graph_chunk_limit` before any LLM or Neo4j work (returns 422 on overrun).
pub fn enforce_graph_chunk_limit(
    state: &AppState,
    text: &str,
    chunk_size: usize,
) -> ApiResult<usize> {
    let effective_limit = effective_graph_chunk_limit(state);
    let count = count_graph_chunks(text, chunk_size);
    if count > effective_limit {
        return Err(ApiError::unprocessable(format!(
            "Graph build would create {count} chunks, exceeding the limit of {effective_limit}. Use a larger chunk_size or shorter text."
        )));
    }
    Ok(count)
}

/// Result of an ontology-guided graph build (wire keys match Python `GraphBuildResponse`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct OntologyGraphBuildOutcome {
    /// `success` when `errors` is empty, otherwise `partial_success`.
    pub status: String,
    /// Entities extracted across all chunks (summed after normalization).
    pub total_entities: usize,
    /// Relations extracted across all chunks (summed after normalization).
    pub total_relations: usize,
    /// Distinct canonical entity names across all chunks.
    pub unique_entities: usize,
    /// Distinct `(source, relation, target)` triples across all chunks.
    pub unique_relations: usize,
    /// Number of text chunks processed (including chunks that failed extraction).
    pub chunks_processed: usize,
    /// Wall-clock build duration in seconds, rounded to 3 decimals.
    pub duration_seconds: f64,
    /// Active ontology name.
    pub ontology_name: String,
    /// Active ontology version.
    pub ontology_version: String,
    /// Ontology normalization / constraint warnings (capped at 50).
    pub ontology_warnings: Vec<String>,
    /// Per-chunk extraction error messages (never containing secrets).
    pub errors: Vec<String>,
}

/// Upsert normalized entities and relations via `graph_store.write_chunk` in one transaction.
///
/// Kept as a public helper for callers/tests (`migrate.rs` uses it for legacy import).
/// Uses chunk index 0 when chunk-specific indexing is not tracked by the caller.
pub async fn write_normalized_to_neo4j(
    state: &AppState,
    tenant_id: &str,
    source: &str,
    ontology: &Ontology,
    entities: &[NormalizedEntity],
    relations: &[crate::ontology::NormalizedRelation],
) -> ApiResult<(usize, usize)> {
    validate_tenant_id(tenant_id)?;
    if entities.is_empty() && relations.is_empty() {
        return Ok((0, 0));
    }
    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        ));
    }
    let ont_tag = format!("{}:{}", ontology.name, ontology.version);
    graph_store::write_chunk(
        state,
        tenant_id,
        source,
        0,
        entities,
        relations,
        &ont_tag,
        "",
    )
    .await
    .map_err(crate::error::ApiError::from)
}

static SCHEMA_READY: std::sync::OnceLock<std::sync::Mutex<HashSet<String>>> =
    std::sync::OnceLock::new();

/// Ensure `ByragGraph` uniqueness constraint and entity indexes once per process.
pub async fn ensure_graph_schema(client: &crate::graph::neo4j::Neo4jClient) {
    let cache = SCHEMA_READY.get_or_init(|| std::sync::Mutex::new(HashSet::new()));
    let key = format!("{client:p}");
    {
        if let Ok(guard) = cache.lock() {
            if guard.contains(&key) {
                return;
            }
        }
    }
    let stmts = graph_store::graph_schema_statements();
    if client.run(&stmts).await.is_ok() {
        if let Ok(mut guard) = cache.lock() {
            guard.insert(key);
        }
    }
}

/// Parse an LLM chunk response into a JSON object (fences and surrounding prose tolerated).
fn parse_chunk_json(raw: &str) -> Result<Value, ()> {
    if let Ok(value) = parse_json_object(raw) {
        if value.is_object() {
            return Ok(value);
        }
    }
    if let Some(slice) = crate::graph::extract::extract_json_object(raw) {
        if let Ok(value) = serde_json::from_str::<Value>(slice) {
            if value.is_object() {
                return Ok(value);
            }
        }
    }
    Err(())
}

/// Append stub entities (default type, e.g. `Concept`) for relation endpoints not in `entities`.
///
/// Mirrors `graph_store.write_chunk` `implicit=True` facts for relation-only endpoints
/// while skipping noise / 1-char / generic alias names.
pub fn add_missing_endpoint_entities(
    entities: &mut Vec<NormalizedEntity>,
    relations: &[crate::ontology::NormalizedRelation],
    default_entity_type: &str,
) {
    let mut known: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    for relation in relations {
        for name in [&relation.source, &relation.target] {
            if crate::ontology::is_noise_entity_name(name) || name.chars().count() == 1 {
                continue;
            }
            if known.insert(name.clone()) {
                entities.push(NormalizedEntity {
                    name: name.clone(),
                    entity_type: default_entity_type.to_string(),
                    description: String::new(),
                    aliases: Vec::new(),
                    attributes: serde_json::Map::new(),
                });
            }
        }
    }
}

struct ChunkOutcome {
    entities: Vec<NormalizedEntity>,
    relations: Vec<NormalizedRelation>,
    warnings: Vec<String>,
    error: Option<String>,
}

async fn extract_chunk_once(
    state: &AppState,
    ontology: &Ontology,
    prompt: &str,
    chunk_index: usize,
    options: &CompletionOptions,
    timeout_dur: Duration,
) -> std::result::Result<(Vec<NormalizedEntity>, Vec<NormalizedRelation>, Vec<String>), String> {
    let completion = tokio::time::timeout(
        timeout_dur,
        state.llm.complete(&[Message::user(prompt)], options),
    )
    .await
    .map_err(|_| format!("Chunk {chunk_index}: extraction failed (Timeout)."))?
    .map_err(|err| {
        tracing::warn!(chunk = chunk_index, error = %err, "graph extraction llm.complete failed");
        format!("Chunk {chunk_index}: extraction failed (LlmError).")
    })?;

    let value = parse_chunk_json(&completion.text)
        .map_err(|_| format!("Chunk {chunk_index}: extraction failed (JsonDecodeError)."))?;
    let raw_entities: Vec<Value> = value
        .get("entities")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let raw_relations: Vec<Value> = value
        .get("relations")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let (entities, relations, warnings) =
        ontology.validate_and_normalize_canonical_rels(&raw_entities, &raw_relations);
    Ok((entities, relations, warnings))
}

fn graph_max_tokens() -> u32 {
    std::env::var("GRAPH_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|n| *n >= 256 && *n <= 32_768)
        .unwrap_or(12_000)
}

fn sha256_hex(text: &str) -> String {
    let digest = Sha256::digest(text.as_bytes());
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Run ontology-guided extraction + normalization + evidence upsert for `text` under `tenant_id`.
pub async fn build_ontology_graph(
    state: &AppState,
    tenant_id: &str,
    text: &str,
    source: &str,
    chunk_size: usize,
) -> ApiResult<OntologyGraphBuildOutcome> {
    build_ontology_graph_with_progress(state, tenant_id, text, source, chunk_size, None).await
}

/// Per-chunk completion callback `(done_chunks, total_chunks)` for live progress reporting.
pub type GraphChunkProgress = Arc<
    dyn Fn(usize, usize) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync,
>;

/// Like [`build_ontology_graph`], invoking `on_progress` after each chunk finishes (including Neo4j write).
pub async fn build_ontology_graph_with_progress(
    state: &AppState,
    tenant_id: &str,
    text: &str,
    source: &str,
    chunk_size: usize,
    on_progress: Option<GraphChunkProgress>,
) -> ApiResult<OntologyGraphBuildOutcome> {
    validate_tenant_id(tenant_id)?;
    let start = Instant::now();
    if text.trim().is_empty() {
        return Err(ApiError::unprocessable("text must not be blank"));
    }
    if crate::util::char_len(text) > MAX_ONTOLOGY_BUILD_TEXT_CHARS {
        return Err(ApiError::unprocessable(format!(
            "text must be at most {MAX_ONTOLOGY_BUILD_TEXT_CHARS} characters"
        )));
    }
    let chunk_size = if chunk_size == 0 {
        state.config.graph.build_chunk_size.clamp(100, 50_000)
    } else {
        chunk_size
    };
    enforce_graph_chunk_limit(state, text, chunk_size)?;
    if !state.neo4j.is_configured() {
        return Err(ApiError::unavailable(
            "Graph is not configured (set NEO4J_HTTP_URL)",
        ));
    }
    if !state.llm.is_configured() {
        return Err(ApiError::unavailable(
            "LLM is not configured (set LLM_BASE_URL and LLM_MODEL)",
        ));
    }

    let ontology = load_tenant_ontology(state, tenant_id);
    let chunks = chunk_text_with_overlap(text, chunk_size, GRAPH_CHUNK_OVERLAP);
    if chunks.is_empty() {
        return Ok(OntologyGraphBuildOutcome {
            status: "success".to_string(),
            total_entities: 0,
            total_relations: 0,
            unique_entities: 0,
            unique_relations: 0,
            chunks_processed: 0,
            duration_seconds: round3(start.elapsed().as_secs_f64()),
            ontology_name: ontology.name,
            ontology_version: ontology.version,
            ontology_warnings: Vec::new(),
            errors: Vec::new(),
        });
    }

    let options = CompletionOptions {
        max_tokens: graph_max_tokens(),
        temperature: 0.2,
        json_object: true,
    };
    let concurrency = state.config.graph.build_concurrency.max(1);
    let chunk_timeout = state.llm.timeout().max(Duration::from_secs(1));

    let ontology_base = Arc::new(ontology);
    let source_version = Arc::new(sha256_hex(text));
    let total_chunks = chunks.len();
    let done_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let source_arc = Arc::new(source.to_string());
    let text_arc = Arc::new(text.to_string());

    let on_progress_arc = on_progress.map(Arc::new);
    let ontology = Arc::clone(&ontology_base);
    let chunk_stream = stream::iter(chunks.into_iter().enumerate().map(move |(index, chunk)| {
        let ontology = Arc::clone(&ontology);
        let options = options.clone();
        let on_progress = on_progress_arc.clone();
        let done_counter = Arc::clone(&done_counter);
        let ontology_outer = Arc::clone(&ontology);
        let ontology = ontology_outer;
        let source_version = Arc::clone(&source_version);
        let source_arc = Arc::clone(&source_arc);
        let text_arc = Arc::clone(&text_arc);
        let contextual = contextualize_chunk(&chunk, &source_arc, &text_arc);
        let prompt = ontology.build_extraction_prompt(&contextual);
        async move {
            let mut last_error: Option<String> = None;
            for attempt in 0..=EXTRACTION_MAX_RETRIES {
                match extract_chunk_once(state, &ontology, &prompt, index, &options, chunk_timeout).await {
                    Ok((mut entities, relations, warnings)) => {
                        add_missing_endpoint_entities(
                            &mut entities,
                            &relations,
                            &ontology.default_entity_type(),
                        );
                        // Persist inside the worker as chunks complete so per-chunk progress reflects durable writes.
                        if !entities.is_empty() || !relations.is_empty() {
                            let ont_tag = format!("{}:{}", ontology.name, ontology.version);
                            match graph_store::write_chunk(
                                state,
                                tenant_id,
                                &source_arc,
                                index,
                                &entities,
                                &relations,
                                &ont_tag,
                                &source_version,
                            )
                            .await
                            {
                                Ok(_) => {}
                                Err(err) => {
                                    tracing::warn!(chunk = index, error = %err, "graph chunk write failed");
                                    last_error = Some(format!("chunk {index}: graph write failed"));
                                    if attempt < EXTRACTION_MAX_RETRIES {
                                        tokio::time::sleep(Duration::from_millis(200)).await;
                                        continue;
                                    }
                                }
                            }
                        }
                        let outcome = ChunkOutcome {
                            entities,
                            relations,
                            warnings,
                            error: None,
                        };
                        if let Some(cb) = &on_progress {
                            let done = done_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                            cb(done, total_chunks).await;
                        }
                        return (index, outcome);
                    }
                    Err(msg) => {
                        last_error = Some(msg);
                        if attempt < EXTRACTION_MAX_RETRIES {
                            tokio::time::sleep(Duration::from_millis(300)).await;
                        }
                    }
                }
            }
            let err_text = last_error.unwrap_or_else(|| format!("Chunk {index}: extraction failed (Error)."));
            tracing::warn!(chunk = index, error = %err_text, "graph extraction failed after retries");
            let outcome = ChunkOutcome {
                entities: Vec::new(),
                relations: Vec::new(),
                warnings: Vec::new(),
                error: Some(err_text),
            };
            if let Some(cb) = &on_progress {
                let done = done_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                cb(done, total_chunks).await;
            }
            (index, outcome)
        }
    }))
    .buffer_unordered(concurrency);

    let mut ordered: Vec<(usize, ChunkOutcome)> = Vec::with_capacity(total_chunks);
    let mut stream = std::pin::pin!(chunk_stream);
    while let Some((index, chunk)) = futures_util::StreamExt::next(&mut stream).await {
        ordered.push((index, chunk));
    }
    ordered.sort_by_key(|(idx, _)| *idx);

    let mut total_entities = 0usize;
    let mut total_relations = 0usize;
    let mut unique_entities: HashSet<String> = HashSet::new();
    let mut unique_relations: HashSet<(String, String, String)> = HashSet::new();
    let mut ontology_warnings: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let mut chunks_processed = 0usize;

    for (_, chunk) in ordered {
        if let Some(error) = &chunk.error {
            errors.push(error.clone());
        }
        ontology_warnings.extend(chunk.warnings.iter().take(PER_CHUNK_WARNING_LIMIT).cloned());
        total_entities += chunk.entities.len();
        total_relations += chunk.relations.len();
        for entity in &chunk.entities {
            unique_entities.insert(entity.name.clone());
        }
        for relation in &chunk.relations {
            unique_relations.insert((
                relation.source.clone(),
                relation.relation.clone(),
                relation.target.clone(),
            ));
        }
        chunks_processed += 1;
    }
    ontology_warnings.truncate(TOTAL_WARNING_LIMIT);

    let status = if errors.is_empty() {
        "success"
    } else if errors.len() >= chunks_processed {
        "failed"
    } else {
        "partial_success"
    };

    // Opt-in guarded post-build entity resolution (off by default, matching `cf5edef` review policy).
    let settings = crate::graph::dedup::BuildResolutionSettings::from_env();
    if settings.enabled {
        let _ = crate::graph::dedup::run_post_build_resolution(state, tenant_id, settings).await;
    }

    Ok(OntologyGraphBuildOutcome {
        status: status.to_string(),
        total_entities,
        total_relations,
        unique_entities: unique_entities.len(),
        unique_relations: unique_relations.len(),
        chunks_processed,
        duration_seconds: round3(start.elapsed().as_secs_f64()),
        ontology_name: ontology_base.name.clone(),
        ontology_version: ontology_base.version.clone(),
        ontology_warnings,
        errors,
    })
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stubs_fill_missing_endpoints_in_order() {
        let relations = vec![crate::ontology::NormalizedRelation {
            source: "Alice".to_string(),
            target: "Bob".to_string(),
            relation: "KNOWS".to_string(),
            description: String::new(),
            confidence: 0.85,
        }];
        let mut entities = Vec::new();
        add_missing_endpoint_entities(&mut entities, &relations, "Concept");
        assert_eq!(entities.len(), 2);
        assert_eq!(entities[0].name, "Alice");
        assert_eq!(entities[0].entity_type, "Concept");
        assert_eq!(entities[1].name, "Bob");
    }

    #[test]
    fn chunk_json_tolerates_fences_and_prose() {
        let value =
            parse_chunk_json("结果如下：\n```json\n{\"entities\":[],\"relations\":[]}\n```\n")
                .unwrap();
        assert!(value.get("entities").is_some());
        assert!(parse_chunk_json("no json here").is_err());
    }

    #[test]
    fn serialize_shape_matches_python_graph_build_response() {
        let outcome = OntologyGraphBuildOutcome {
            status: "success".to_string(),
            total_entities: 2,
            total_relations: 1,
            unique_entities: 2,
            unique_relations: 1,
            chunks_processed: 1,
            duration_seconds: 0.01,
            ontology_name: "general".to_string(),
            ontology_version: "2.0".to_string(),
            ontology_warnings: Vec::new(),
            errors: Vec::new(),
        };
        let value = serde_json::to_value(&outcome).unwrap();
        assert_eq!(value["ontology_warnings"], json!([]));
        assert_eq!(value["errors"], json!([]));
        assert_eq!(value["ontology_name"], "general");
        assert_eq!(value["ontology_version"], "2.0");
        assert_eq!(value.as_object().unwrap().len(), 11);
    }

    #[test]
    fn graph_chunk_count_uses_overlap_200_and_clamps_overlap_to_half() {
        assert_eq!(
            count_graph_chunks(&"word ".repeat(20_000), 100),
            1999,
            "100k chars at size 100 overlap 50 yields 1999 chunks (Python reference)"
        );
        assert_eq!(
            count_graph_chunks(&"a".repeat(200_000), 4000),
            53,
            "200k chars at size 4000 overlap 200 yields 53 chunks"
        );
        let text = "x".repeat(500);
        assert_eq!(
            chunk_text_with_overlap(&text, 100, 200).len(),
            chunk_text_with_overlap(&text, 100, 50).len()
        );
        assert!(chunk_text_with_overlap("   \n\t ", 100, 200).is_empty());
    }
}
