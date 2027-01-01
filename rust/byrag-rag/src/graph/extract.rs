//! Knowledge-graph extraction from text (`/graph/build`).
//!
//! Text is split into chunks of `GRAPH_BUILD_CHUNK_SIZE` characters; each chunk
//! is sent to the LLM with a strict JSON extraction prompt; the answer is parsed
//! leniently (markdown fences, preamble and trailing text are tolerated) and
//! validated; the unique result is upserted into Neo4j scoped by `tenant_id`.
//! Chunks are processed with bounded concurrency.

use std::collections::HashSet;

use futures_util::stream::{self, StreamExt};
use serde_json::Value;

use crate::chunking::chunk_text;
use crate::clients::llm::{CompletionOptions, LlmClient, Message};
use crate::error::{ApiError, ApiResult};
use crate::graph::{dedupe_entities, dedupe_relations, Entity, Relation, DEFAULT_ENTITY_TYPE, MAX_NAME_CHARS};
use crate::util::truncate_chars;

/// Longest text accepted by `/graph/build`, in characters.
pub const MAX_BUILD_TEXT_CHARS: usize = 200_000;
/// Per-chunk extraction timeout.
pub const EXTRACTION_TIMEOUT_SECS: u64 = 1200;

const SYSTEM_PROMPT: &str = "你是一个知识图谱抽取助手。请从给定文本中抽取实体和关系，只输出一个 JSON 对象，不要输出 Markdown 代码块或任何解释。\
JSON 结构严格为：{\"entities\":[{\"name\":\"实体名\",\"type\":\"实体类型\",\"description\":\"一句话描述\"}],\
\"relations\":[{\"source\":\"起点实体名\",\"relation\":\"关系类型\",\"target\":\"终点实体名\",\"description\":\"关系说明\",\"confidence\":0.9}]}。\
要求：实体名必须是文本中出现的具体名称；实体类型用简短名词（如 Person、Organization、Product、Location、Concept、Event）；\
关系类型用大写英文下划线（如 WORKS_AT、PART_OF、LOCATED_IN、FOUNDED_BY、USES）；\
没有明确关系时 relations 返回空数组；最多抽取 30 个实体和 30 条关系。";

/// The extracted graph of one text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extraction {
    /// Unique entities.
    pub entities: Vec<Entity>,
    /// Unique relations.
    pub relations: Vec<Relation>,
}

/// Outcome of a graph build.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct GraphBuildResult {
    /// `success`, `partial_success` or `failed`.
    pub status: String,
    /// Entities upserted (unique).
    pub total_entities: usize,
    /// Relations upserted (unique).
    pub total_relations: usize,
    /// Number of text chunks processed.
    pub chunks_processed: usize,
    /// Per-chunk error messages, if any.
    pub errors: Vec<String>,
}

/// Strip Markdown code fences and return the outermost JSON object in `text`.
pub fn extract_json_object(text: &str) -> Option<&str> {
    let trimmed = text.trim();
    let without_fence = if trimmed.starts_with("```") {
        let after = trimmed.split_once('\n').map(|(_, rest)| rest).unwrap_or("");
        match after.rfind("```") {
            Some(end) => after[..end].trim(),
            None => after.trim(),
        }
    } else {
        trimmed
    };
    let start = without_fence.find('{')?;
    let end = without_fence.rfind('}')?;
    if end > start {
        Some(&without_fence[start..=end])
    } else {
        None
    }
}

fn clean_name(value: &Value) -> Option<String> {
    let name = value.as_str()?.trim();
    if name.is_empty() || name.chars().count() > MAX_NAME_CHARS {
        return None;
    }
    Some(name.to_string())
}

fn clean_string(value: Option<&Value>) -> String {
    value.and_then(Value::as_str).unwrap_or_default().trim().to_string()
}

/// Parse an extraction answer. Malformed or partially valid JSON is tolerated:
/// invalid entities and relations are skipped, the valid ones are kept.
pub fn parse_extraction(text: &str) -> ApiResult<Extraction> {
    let json_text = extract_json_object(text)
        .ok_or_else(|| ApiError::upstream("llm", "extraction answer contains no JSON object"))?;
    let value: Value = serde_json::from_str(json_text)
        .map_err(|err| ApiError::upstream("llm", format!("extraction answer is not valid JSON: {err}")))?;

    let mut entities = Vec::new();
    for item in value.get("entities").and_then(Value::as_array).into_iter().flatten() {
        let Some(name) = item.get("name").and_then(clean_name) else {
            continue;
        };
        let entity_type = clean_string(item.get("type"));
        entities.push(Entity {
            name,
            entity_type: if entity_type.is_empty() {
                DEFAULT_ENTITY_TYPE.to_string()
            } else {
                entity_type
            },
            description: clean_string(item.get("description")),
            aliases: Vec::new(),
            attributes: Value::Null,
        });
    }

    let mut relations = Vec::new();
    for item in value.get("relations").and_then(Value::as_array).into_iter().flatten() {
        let Some(source) = item.get("source").and_then(clean_name) else {
            continue;
        };
        let Some(target) = item.get("target").and_then(clean_name) else {
            continue;
        };
        let relation = clean_string(item.get("relation").or_else(|| item.get("type")));
        if relation.is_empty() || source == target {
            continue;
        }
        let confidence = item
            .get("confidence")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .unwrap_or(0.8)
            .clamp(0.0, 1.0);
        relations.push(Relation {
            source,
            relation: relation.to_ascii_uppercase(),
            target,
            description: clean_string(item.get("description")),
            confidence,
        });
    }

    // Relations may reference entities the entity list omitted; add them as Concepts.
    let mut known: HashSet<String> = entities.iter().map(|entity| entity.name.clone()).collect();
    for relation in &relations {
        for name in [&relation.source, &relation.target] {
            if known.insert(name.clone()) {
                entities.push(Entity {
                    name: name.clone(),
                    entity_type: DEFAULT_ENTITY_TYPE.to_string(),
                    description: String::new(),
                    aliases: Vec::new(),
                    attributes: Value::Null,
                });
            }
        }
    }

    Ok(Extraction {
        entities: dedupe_entities(entities),
        relations: dedupe_relations(relations),
    })
}

/// Merge several chunk extractions into one unique graph.
pub fn merge_extractions(parts: Vec<Extraction>) -> Extraction {
    let mut entities = Vec::new();
    let mut relations = Vec::new();
    for part in parts {
        entities.extend(part.entities);
        relations.extend(part.relations);
    }
    Extraction {
        entities: dedupe_entities(entities),
        relations: dedupe_relations(relations),
    }
}

/// The extraction messages for one chunk.
pub fn extraction_messages(chunk: &str) -> Vec<Message> {
    vec![
        Message::system(SYSTEM_PROMPT),
        Message::user(format!("请从以下文本中抽取实体和关系：\n\n{}", truncate_chars(chunk, 8000))),
    ]
}

/// Extract a graph from `text` with the LLM (one call per chunk, bounded concurrency).
pub async fn extract_graph(
    llm: &LlmClient,
    text: &str,
    chunk_size: usize,
    max_chunks: usize,
    concurrency: usize,
) -> ApiResult<(Extraction, usize, Vec<String>)> {
    let chunks = chunk_text(text, chunk_size.max(1));
    if chunks.is_empty() {
        return Err(ApiError::unprocessable("text must not be blank"));
    }
    if chunks.len() > max_chunks {
        return Err(ApiError::unprocessable(format!(
            "text would be split into {} chunks, exceeding the limit of {max_chunks}",
            chunks.len()
        )));
    }
    if !llm.is_configured() {
        return Err(ApiError::unavailable("LLM is not configured (set LLM_BASE_URL and LLM_MODEL)"));
    }

    let options = CompletionOptions {
            reasoning_effort: None,
        max_tokens: 0,
        temperature: 0.1,
        json_object: true,
    };
    let chunk_count = chunks.len();
    let results = stream::iter(chunks.into_iter().enumerate().map(|(index, chunk)| {
        let options = options.clone();
        async move {
            let answer = tokio::time::timeout(
                std::time::Duration::from_secs(EXTRACTION_TIMEOUT_SECS),
                llm.complete(&extraction_messages(&chunk), &options),
            )
            .await;
            match answer {
                Ok(Ok(completion)) => match parse_extraction(&completion.text) {
                    Ok(extraction) => (extraction, None),
                    Err(error) => {
                        tracing::warn!(chunk = index, error = %error, "extraction answer could not be parsed");
                        (
                            Extraction::default(),
                            Some(format!("chunk {index}: the extraction answer contained no valid JSON object")),
                        )
                    }
                },
                Ok(Err(error)) => {
                    // The cause is logged; the client only learns which chunk failed.
                    tracing::warn!(chunk = index, error = %error, "extraction call failed");
                    (Extraction::default(), Some(format!("chunk {index}: the extraction call failed")))
                }
                Err(_) => (
                    Extraction::default(),
                    Some(format!("chunk {index}: extraction timed out after {EXTRACTION_TIMEOUT_SECS}s")),
                ),
            }
        }
    }))
    .buffer_unordered(concurrency.max(1))
    .collect::<Vec<_>>()
    .await;

    let mut errors = Vec::new();
    let mut parts = Vec::new();
    for (extraction, error) in results {
        if let Some(error) = error {
            errors.push(error);
        }
        parts.push(extraction);
    }
    errors.sort();
    Ok((merge_extractions(parts), chunk_count, errors))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_json_is_parsed() {
        let extraction = parse_extraction(
            r#"{"entities":[{"name":"Alice","type":"Person","description":"engineer"},
                {"name":"Acme","type":"Organization"}],
                "relations":[{"source":"Alice","relation":"works_at","target":"Acme","confidence":0.7}]}"#,
        )
        .unwrap();
        assert_eq!(extraction.entities.len(), 2);
        assert_eq!(extraction.relations[0].relation, "WORKS_AT");
        assert_eq!(extraction.relations[0].confidence, 0.7);
    }

    #[test]
    fn fenced_json_with_preamble_is_parsed() {
        let text = "好的，结果如下：\n```json\n{\"entities\":[{\"name\":\"A\"}],\"relations\":[]}\n```\n希望有帮助";
        let extraction = parse_extraction(text).unwrap();
        assert_eq!(extraction.entities[0].name, "A");
        assert_eq!(extraction.entities[0].entity_type, DEFAULT_ENTITY_TYPE);
    }

    #[test]
    fn answers_without_json_are_errors() {
        assert!(parse_extraction("I cannot do that").is_err());
        assert!(parse_extraction("{ not json }").is_err());
    }

    #[test]
    fn invalid_items_are_skipped() {
        let extraction = parse_extraction(
            r#"{"entities":[{"name":""},{"type":"Person"},{"name":"A"}],
                "relations":[{"source":"A","target":"B"},{"source":"A","relation":"R","target":"A"},
                             {"source":"A","relation":"","target":"B"}]}"#,
        )
        .unwrap();
        assert_eq!(extraction.entities.len(), 1);
        assert!(extraction.relations.is_empty(), "self-loops and blank relations are dropped");
    }

    #[test]
    fn relations_create_missing_endpoint_entities() {
        let extraction =
            parse_extraction(r#"{"entities":[],"relations":[{"source":"A","relation":"R","target":"B"}]}"#).unwrap();
        assert_eq!(extraction.entities.len(), 2);
        assert_eq!(extraction.relations.len(), 1);
    }

    #[test]
    fn confidence_defaults_and_is_clamped() {
        let extraction = parse_extraction(
            r#"{"relations":[{"source":"A","relation":"R","target":"B","confidence":7},
                             {"source":"C","relation":"R","target":"D"}]}"#,
        )
        .unwrap();
        assert_eq!(extraction.relations[0].confidence, 1.0);
        assert_eq!(extraction.relations[1].confidence, 0.8);
    }

    #[test]
    fn merging_deduplicates_across_chunks() {
        let first = parse_extraction(r#"{"entities":[{"name":"A"}],"relations":[{"source":"A","relation":"R","target":"B"}]}"#).unwrap();
        let second = parse_extraction(r#"{"entities":[{"name":"A"},{"name":"C"}],"relations":[{"source":"A","relation":"R","target":"B"}]}"#).unwrap();
        let merged = merge_extractions(vec![first, second]);
        assert_eq!(merged.entities.len(), 3);
        assert_eq!(merged.relations.len(), 1);
    }

    #[test]
    fn json_object_extraction_finds_the_outer_braces() {
        assert_eq!(extract_json_object("x {\"a\":1} y"), Some("{\"a\":1}"));
        assert_eq!(extract_json_object("```\n{\"a\":1}\n```"), Some("{\"a\":1}"));
        assert_eq!(extract_json_object("no braces"), None);
        assert_eq!(extract_json_object("} {"), None);
    }

    #[test]
    fn extraction_prompt_requests_json_only() {
        let messages = extraction_messages("some text");
        assert_eq!(messages.len(), 2);
        assert!(messages[0].content.contains("JSON"));
        assert!(messages[1].content.contains("some text"));
    }
}
