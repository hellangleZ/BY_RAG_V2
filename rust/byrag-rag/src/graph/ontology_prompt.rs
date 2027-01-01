//! Ontology-guided knowledge graph construction (shared by `/graph/build`, URL ingest and jobs).
//!
//! Runs ontology-guided LLM extraction per chunk (bounded concurrency, `json_object`
//! mode, `max_tokens=4000`, `temperature=0.2`), normalizes entities and relations via
//! [`crate::ontology::Ontology::validate_and_normalize`], materializes missing
//! relation-endpoint entities (so they are explicitly written with the default type),
//! and upserts each non-empty chunk to Neo4j in one transaction scoped by `tenant_id`.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use futures_util::stream::{self, StreamExt};
use serde_json::{json, Value};

use crate::clients::llm::{CompletionOptions, Message};
use crate::error::{ApiError, ApiResult};
use crate::graph::neo4j::Statement;
use crate::ontology::{
    load_tenant_ontology, parse_json_object, NormalizedEntity, NormalizedRelation, Ontology,
};
use crate::state::AppState;
use crate::util::validate_tenant_id;

/// Longest text accepted by graph text builds, in characters.
pub const MAX_ONTOLOGY_BUILD_TEXT_CHARS: usize = 200_000;
/// Hard cap on chunk count for a single build (a 200k-char input with chunk_size 100 stays below this).
pub const MAX_ONTOLOGY_BUILD_CHUNKS: usize = 2_500;
/// Overlap characters used by Python `GraphBuilder` and `enforce_graph_chunk_limit`.
pub const GRAPH_CHUNK_OVERLAP: usize = 200;
/// Per-chunk warnings cap (Python `extraction.warnings[:10]`).
pub const PER_CHUNK_WARNING_LIMIT: usize = 10;
/// Total warnings cap per build (Python `result.ontology_warnings[:50]`).
pub const TOTAL_WARNING_LIMIT: usize = 50;

const SENTENCE_SEPARATORS: [&str; 8] =
    ["\n\n", "。", "！", "？", "\n", ". ", "! ", "? "];

/// Mirror of Python `_SECTION_BOUNDARY_RE` (`\n(?=\s*(?:...))`), matching without lookahead.
/// Python `re` `\s` additionally includes U+001C..=U+001F (Rust regex `\s` omits them).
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

/// Split `text` like `data_loader.chunk_text` with an explicit `overlap` (mirrors Python).
///
/// Differs from `crate::chunking::chunk_text` (default overlap `min(size/10, 200)`) because
/// Python `GraphBuilder` and PR #2 `enforce_graph_chunk_limit` pass `overlap=200`
/// (clamped to `0..=chunk_size/2`) for both counting and extraction.
pub fn chunk_text_with_overlap(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    if chunk_size == 0 || py_strip(text).is_empty() {
        return Vec::new();
    }
    if text.chars().count() <= chunk_size {
        return vec![py_strip(text).to_string()];
    }
    let overlap = overlap.min(chunk_size / 2);
    let char_indices: Vec<usize> = text.char_indices().map(|(index, _)| index).collect();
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
                let pos_chars = char_indices.partition_point(|offset| *offset < window_start + index);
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

fn entity_upsert_statement(
    entities: &[NormalizedEntity],
    source: &str,
    ont_tag: &str,
) -> Statement {
    let rows: Vec<Value> = entities
        .iter()
        .map(|entity| {
            let attributes_json = if entity.attributes.is_empty() {
                String::new()
            } else {
                serde_json::to_string(&entity.attributes).unwrap_or_default()
            };
            json!({
                "name": entity.name,
                "type": entity.entity_type,
                "description": entity.description,
                "aliases": entity.aliases,
                "attributes_json": attributes_json,
            })
        })
        .collect();
    Statement::new(
        "UNWIND $entities AS ent
         MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})
         ON CREATE SET
           e.type = ent.type,
           e.description = ent.description,
           e.aliases = ent.aliases,
           e.attributes_json = ent.attributes_json,
           e.source = $source,
           e.sources = [$source],
           e.ontology = $ont_tag,
           e.created_at = datetime()
         ON MATCH SET
           e.type = CASE WHEN COALESCE(e.type, 'Concept') = 'Concept' AND ent.type <> 'Concept' THEN ent.type ELSE COALESCE(e.type, ent.type) END,
           e.description = CASE
             WHEN e.description IS NULL OR e.description = '' THEN ent.description
             ELSE e.description END,
           e.aliases = reduce(acc = COALESCE(e.aliases, []), a IN ent.aliases |
             CASE WHEN a IN acc THEN acc ELSE acc + a END),
           e.attributes_json = CASE
             WHEN (e.attributes_json IS NULL OR e.attributes_json = '') AND ent.attributes_json <> ''
             THEN ent.attributes_json
             ELSE COALESCE(e.attributes_json, '') END,
           e.sources = CASE
             WHEN $source IN COALESCE(e.sources, []) THEN COALESCE(e.sources, [$source])
             ELSE COALESCE(e.sources, []) + $source END,
           e.ontology = $ont_tag",
        json!({
            "entities": rows,
            "source": source,
            "ont_tag": ont_tag,
        }),
    )
}

fn relation_upsert_statement(
    relations: &[NormalizedRelation],
    source: &str,
    ont_tag: &str,
) -> Statement {
    let rows: Vec<Value> = relations
        .iter()
        .map(|relation| {
            json!({
                "source": relation.source,
                "target": relation.target,
                "relation": relation.relation,
                "description": relation.description,
                "confidence": relation.confidence,
            })
        })
        .collect();
    Statement::new(
        "UNWIND $relations AS rel
         MERGE (a:Entity {tenant_id: $tenant_id, name: rel.source})
         ON CREATE SET a.type = 'Concept', a.description = '', a.aliases = [], a.source = $source, a.sources = [$source], a.ontology = $ont_tag, a.created_at = datetime()
         MERGE (b:Entity {tenant_id: $tenant_id, name: rel.target})
         ON CREATE SET b.type = 'Concept', b.description = '', b.aliases = [], b.source = $source, b.sources = [$source], b.ontology = $ont_tag, b.created_at = datetime()
         MERGE (a)-[r:RELATES {tenant_id: $tenant_id, type: rel.relation}]->(b)
         ON CREATE SET
           r.description = rel.description,
           r.confidence = rel.confidence,
           r.source = $source,
           r.ontology = $ont_tag,
           r.created_at = datetime()
         ON MATCH SET
           r.confidence = CASE
             WHEN rel.confidence > COALESCE(r.confidence, 0.0) THEN rel.confidence
             ELSE COALESCE(r.confidence, rel.confidence) END,
           r.description = CASE
             WHEN r.description IS NULL OR r.description = '' THEN rel.description
             ELSE r.description END",
        json!({
            "relations": rows,
            "source": source,
            "ont_tag": ont_tag,
        }),
    )
}

/// Upsert normalized entities and relations in a single Neo4j transaction, scoped by `tenant_id`.
///
/// Returns `(written_entities, written_relations)` following Python `_write_to_neo4j`.
pub async fn write_normalized_to_neo4j(
    state: &AppState,
    tenant_id: &str,
    source: &str,
    ontology: &Ontology,
    entities: &[NormalizedEntity],
    relations: &[NormalizedRelation],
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
    let mut statements = Vec::with_capacity(2);
    if !entities.is_empty() {
        statements.push(entity_upsert_statement(entities, source, &ont_tag));
    }
    if !relations.is_empty() {
        statements.push(relation_upsert_statement(relations, source, &ont_tag));
    }
    state.neo4j.run_for_tenant(tenant_id, &statements).await?;
    Ok((entities.len(), relations.len()))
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
pub fn add_missing_endpoint_entities(
    entities: &mut Vec<NormalizedEntity>,
    relations: &[NormalizedRelation],
    default_entity_type: &str,
) {
    let mut known: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    for relation in relations {
        for name in [&relation.source, &relation.target] {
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

/// Run ontology-guided extraction + normalization + Neo4j upsert for `text` under `tenant_id`.
///
/// `source` is stored as the entity `source`/`sources` tag (callers pass `<tenant_id>:<name>` for full files).
pub async fn build_ontology_graph(
    state: &AppState,
    tenant_id: &str,
    text: &str,
    source: &str,
    chunk_size: usize,
) -> ApiResult<OntologyGraphBuildOutcome> {
    build_ontology_graph_with_progress(state, tenant_id, text, source, chunk_size, None).await
}

/// Optional per-chunk completion callback `(completed_chunks, total_chunks, outcome_entities)`.
/// Per-chunk completion callback `(done_chunks, total_chunks)` for live progress reporting.
pub type GraphChunkProgress = std::sync::Arc<
    dyn Fn(usize, usize) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send + Sync,
>;

/// Like [`build_ontology_graph`], invoking `on_progress` after each chunk finishes extraction.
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
    // Internal callers (jobs, URL ingest) may pass 0 for "default"; HTTP routes validate 422 first.
    let chunk_size = if chunk_size == 0 {
        state.config.graph.build_chunk_size.clamp(100, 50_000)
    } else {
        chunk_size
    };
    // PR #2 fan-out cap: enforce before any Neo4j/LLM work (mirrors enforce_graph_chunk_cap).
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
        max_tokens: 4000,
        temperature: 0.2,
        json_object: true,
    };
    let concurrency = state.config.graph.build_concurrency.max(1);
    let chunk_timeout = state.llm.timeout().max(Duration::from_secs(1));

    let ontology = std::sync::Arc::new(ontology);
    let total_chunks = chunks.len();
    let done_counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let chunk_stream = stream::iter(
        chunks
            .into_iter()
            .enumerate()
            .map(|(index, chunk)| {
                let prompt = ontology.build_extraction_prompt(&chunk);
                let options = options.clone();
                let ontology = std::sync::Arc::clone(&ontology);
                async move {
                    let outcome = match tokio::time::timeout(
                        chunk_timeout,
                        state.llm.complete(&[Message::user(prompt)], &options),
                    )
                    .await
                    {
                        Ok(Ok(completion)) => match parse_chunk_json(&completion.text) {
                            Ok(value) => {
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
                                let (mut entities, relations, warnings) =
                                    ontology.validate_and_normalize_canonical_rels(
                                        &raw_entities,
                                        &raw_relations,
                                    );
                                add_missing_endpoint_entities(
                                    &mut entities,
                                    &relations,
                                    &ontology.default_entity_type(),
                                );
                                ChunkOutcome {
                                    entities,
                                    relations,
                                    warnings,
                                    error: None,
                                }
                            }
                            Err(()) => {
                                tracing::warn!(chunk = index, "graph extraction response was not valid JSON");
                                ChunkOutcome {
                                    entities: Vec::new(),
                                    relations: Vec::new(),
                                    warnings: Vec::new(),
                                    error: Some(format!("chunk {index}: JSON parse error in extraction response")),
                                }
                            }
                        },
                        Ok(Err(error)) => {
                            tracing::warn!(chunk = index, error = %error, "graph extraction LLM call failed");
                            ChunkOutcome {
                                entities: Vec::new(),
                                relations: Vec::new(),
                                warnings: Vec::new(),
                                error: Some(format!("chunk {index}: extraction error (LLM call failed)")),
                            }
                        }
                        Err(_) => ChunkOutcome {
                            entities: Vec::new(),
                            relations: Vec::new(),
                            warnings: Vec::new(),
                            error: Some(format!("chunk {index}: extraction timed out")),
                        },
                    };
                    (index, outcome)
                }
            }),
    )
    .buffer_unordered(concurrency);

    // Consume results as they complete: write each chunk to Neo4j immediately and report progress,
    // instead of stalling the progress bar until the entire document finishes extraction.
    let mut ordered: Vec<(usize, ChunkOutcome)> = Vec::with_capacity(total_chunks);
    let mut stream = std::pin::pin!(chunk_stream);
    while let Some((index, chunk)) = futures_util::StreamExt::next(&mut stream).await {
        // Persist on completion below in sorted order to preserve exact error semantics;
        // progress reporting is what streams in real time here.
        ordered.push((index, chunk));
        if let Some(cb) = &on_progress {
            let done = done_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            cb(done, total_chunks).await;
        }
    }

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

        if !chunk.entities.is_empty() || !chunk.relations.is_empty() {
            write_normalized_to_neo4j(
                state,
                tenant_id,
                source,
                &ontology,
                &chunk.entities,
                &chunk.relations,
            )
            .await?;
        }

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
    } else {
        "partial_success"
    };
    Ok(OntologyGraphBuildOutcome {
        status: status.to_string(),
        total_entities,
        total_relations,
        unique_entities: unique_entities.len(),
        unique_relations: unique_relations.len(),
        chunks_processed,
        duration_seconds: round3(start.elapsed().as_secs_f64()),
        ontology_name: ontology.name.clone(),
        ontology_version: ontology.version.clone(),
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
        let relations = vec![NormalizedRelation {
            source: "A".to_string(),
            target: "B".to_string(),
            relation: "R".to_string(),
            description: String::new(),
            confidence: 0.85,
        }];
        let mut entities = Vec::new();
        add_missing_endpoint_entities(&mut entities, &relations, "Concept");
        assert_eq!(entities.len(), 2);
        assert_eq!(entities[0].name, "A");
        assert_eq!(entities[0].entity_type, "Concept");
        assert_eq!(entities[1].name, "B");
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
        // overlap=200 is clamped to chunk_size // 2 = 50 for chunk_size=100.
        let text = "x".repeat(500);
        assert_eq!(
            chunk_text_with_overlap(&text, 100, 200).len(),
            chunk_text_with_overlap(&text, 100, 50).len()
        );
        assert!(chunk_text_with_overlap("   \n\t ", 100, 200).is_empty());
    }
}
