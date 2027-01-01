//! Batch LLM arbitration and read-only auto-resolution proposals (`graph_builder.py` `cf5edef`).
//!
//! Commit `8f35ee5` replaced implicit automatic merges with a read-only preview:
//! candidates with direct edges or high degree on both sides (`>= 15`) go to `review`;
//! remaining pairs are arbitrated in slices of 20 with strict per-item verdict validation
//! and NEVER retried or auto-merged inside preview.

use std::collections::{HashMap, HashSet};

use serde_json::{json, Value};

use crate::clients::llm::{CompletionOptions, Message};
use crate::graph::dedup::{
    dedup_scan_statement, decide_entity_duplicate, desc_trimmed, entity_name, inconclusive_verdict,
    parse_dedup_verdict, rel_count_of, round_digits, scan_duplicate_rows, type_str,
    ARBITRATION_BATCH_SIZE, HUB_REL_COUNT_THRESHOLD,
};
use crate::state::AppState;
use crate::util::char_len;

fn suggested_keep_default(entity1: &Value, entity2: &Value) -> String {
    let n1 = entity_name(entity1);
    let n2 = entity_name(entity2);
    if (rel_count_of(entity1), char_len(&n1)) >= (rel_count_of(entity2), char_len(&n2)) {
        n1
    } else {
        n2
    }
}

fn value_to_string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|item| match item {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .collect()
}

fn parse_batch_array(raw: &str) -> Option<Vec<Value>> {
    let mut text = raw.trim().to_string();
    if text.starts_with("```") {
        text = text
            .trim_start_matches("```json")
            .trim_start_matches("```JSON")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim()
            .to_string();
    }
    if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&text) {
        return Some(arr);
    }
    let start = text.find('[')?;
    let end = text.rfind(']')?;
    if end <= start {
        return None;
    }
    serde_json::from_str::<Value>(&text[start..=end])
        .ok()
        .and_then(|v| v.as_array().cloned())
}

/// Build the batch arbitration prompt verbatim from `cf5edef` `confirm_duplicates_batch_with_llm`.
pub fn batch_confirm_prompt(chunk: &[Value]) -> String {
    let items: Vec<Value> = chunk
        .iter()
        .enumerate()
        .map(|(i, pair)| {
            let e1 = pair.get("entity1").cloned().unwrap_or(Value::Null);
            let e2 = pair.get("entity2").cloned().unwrap_or(Value::Null);
            let ty = {
                let t1 = type_str(&e1, "");
                if t1.is_empty() {
                    let t2 = type_str(&e2, "");
                    if t2.is_empty() {
                        "Entity".to_string()
                    } else {
                        t2
                    }
                } else {
                    t1
                }
            };
            json!({
                "id": i + 1,
                "type": ty,
                "a": {
                    "name": entity_name(&e1),
                    "rel_count": rel_count_of(&e1),
                    "desc": desc_trimmed(&e1, 180, ""),
                },
                "b": {
                    "name": entity_name(&e2),
                    "rel_count": rel_count_of(&e2),
                    "desc": desc_trimmed(&e2, 180, ""),
                }
            })
        })
        .collect();

    format!(
        "你是知识图谱实体消歧专家。下面给出若干组同类型候选实体对。请严格根据实体的【名称】和【描述】判断它们是否指代【完全同一个真实个体/地点/事件/组织】。\n\
规则：\n\
1. 只有明确指代同一人/同一地点/同一事物（学名与乳名、绰号与本名、OCR错别字、简称与全称）时，are_duplicates=true。\n\
2. 以下必须判为 false：不同人物（父子、婆媳、兄弟、夫妻、师徒、上下级）、相近但不同地名（村庄 vs 附近小镇、行政县 vs 河川）、母组织与下属分支（政党 vs 游击队、团 vs 营）、描述矛盾或证据不足的泛称。\n\
3. 若为 true，suggested_name 选最正式、无错别字且 rel_count 更高的规范名。\n\
严格输出 JSON 数组，每个元素格式：{{\"id\": 1, \"are_duplicates\": true/false, \"confidence\": 0.0~1.0, \"suggested_name\": \"...\", \"reasoning\": \"简短中文理由\"}}\n\n\
候选列表：\n{}",
        serde_json::to_string(&items).unwrap_or_default()
    )
}

/// Batch-disambiguate candidate entity pairs (`confirm_duplicates_batch_with_llm`).
///
/// One LLM call per slice of `batch_size` (max 20). Missing, duplicated or malformed
/// verdicts become `_inconclusive` in-place and NEVER fan out into extra model retries.
pub async fn confirm_duplicates_batch(
    state: &AppState,
    pairs: &[Value],
    batch_size: usize,
) -> Vec<Value> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let batch_size = batch_size.clamp(1, 50);
    if !state.llm.is_configured() {
        let mut out = Vec::with_capacity(pairs.len());
        for pair in pairs {
            let e1 = pair.get("entity1").cloned().unwrap_or(Value::Null);
            let e2 = pair.get("entity2").cloned().unwrap_or(Value::Null);
            if let Some(fast) = decide_entity_duplicate(state, &e1, &e2).await {
                out.push(fast);
            } else {
                out.push(inconclusive_verdict(&suggested_keep_default(&e1, &e2)));
            }
        }
        return out;
    }

    let mut verdicts = Vec::with_capacity(pairs.len());
    for chunk in pairs.chunks(batch_size) {
        let prompt = batch_confirm_prompt(chunk);
        let options = CompletionOptions {
            reasoning_effort: None,
            max_tokens: 0,
            temperature: 0.05,
            json_object: false,
        };
        let messages = [
            Message::system("只输出合法 JSON 数组，不要输出 markdown 代码块或额外解释。"),
            Message::user(prompt),
        ];

        let mut parsed_map: HashMap<usize, Value> = HashMap::new();
        let parsed = state
            .llm
            .complete(&messages, &options)
            .await
            .ok()
            .and_then(|c| parse_batch_array(&c.text));
        if let Some(arr) = parsed {
            for item in &arr {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let Some(id_num) = obj.get("id").and_then(Value::as_i64) else {
                    continue;
                };
                if id_num < 1 || id_num as usize > chunk.len() {
                    continue;
                }
                let idx_key = id_num as usize;
                if let std::collections::hash_map::Entry::Occupied(mut entry) = parsed_map.entry(idx_key) {
                    entry.insert(inconclusive_verdict(""));
                    continue;
                }
                let verdict =
                    parse_dedup_verdict(item, "").unwrap_or_else(|_| inconclusive_verdict(""));
                parsed_map.insert(idx_key, verdict);
            }
        }
        for i in 1..=chunk.len() {
            verdicts.push(parsed_map.remove(&i).unwrap_or_else(|| inconclusive_verdict("")));
        }
    }
    verdicts
}

/// Read-only proposal generation (`GraphQuerier.auto_resolve_duplicates` on `cf5edef`).
///
/// Never mutates the graph. Applies the hub degree guard (`>= 15` relations on both),
/// direct-edge guard (`connected == true`), and same-type guard. LLM arbitration runs
/// in slices of 20 and stops as soon as `max_merges` proposals have been collected.
pub async fn propose_auto_resolution(
    state: &AppState,
    tenant_id: &str,
    min_similarity: f64,
    min_confidence: f64,
    max_merges: usize,
) -> crate::error::ApiResult<Value> {
    let max_results = (max_merges * 2).max(100);
    let rows = state
        .neo4j
        .query_for_tenant(tenant_id, &dedup_scan_statement().cypher, json!({}))
        .await?;
    let candidates = crate::util::blocking(move || {
        Ok(scan_duplicate_rows(&rows, min_similarity, max_results))
    })
    .await?;

    let mut proposals: Vec<Value> = Vec::new();
    let mut review: Vec<Value> = Vec::new();
    let mut queue: Vec<Value> = Vec::new();
    for pair in &candidates {
        let left = pair.get("entity1").cloned().unwrap_or(Value::Null);
        let right = pair.get("entity2").cloned().unwrap_or(Value::Null);
        let ln = entity_name(&left);
        let rn = entity_name(&right);
        if ln == rn || type_str(&left, "Concept") != type_str(&right, "Concept") {
            continue;
        }
        let connected = pair.get("connected").and_then(Value::as_bool).unwrap_or(false);
        let min_rel = rel_count_of(&left).min(rel_count_of(&right));
        if connected || min_rel >= HUB_REL_COUNT_THRESHOLD {
            let reason = if connected {
                "两实体之间已有直接关系"
            } else {
                "双方各有至少 15 条关系"
            };
            review.push(json!({
                "entity1": ln,
                "entity2": rn,
                "reason": reason,
            }));
            continue;
        }
        queue.push(pair.clone());
    }

    let mut offset = 0usize;
    while offset < queue.len() {
        if proposals.len() >= max_merges {
            break;
        }
        let end = (offset + ARBITRATION_BATCH_SIZE).min(queue.len());
        let batch = &queue[offset..end];
        offset = end;
        let verdicts =
            confirm_duplicates_batch(state, batch, ARBITRATION_BATCH_SIZE).await;
        for (pair, verdict) in batch.iter().zip(verdicts) {
            if proposals.len() >= max_merges {
                break;
            }
            let mut left = pair.get("entity1").cloned().unwrap_or(Value::Null);
            let mut right = pair.get("entity2").cloned().unwrap_or(Value::Null);
            if verdict.get("skip").and_then(Value::as_bool).unwrap_or(false) {
                review.push(json!({
                    "entity1": entity_name(&left),
                    "entity2": entity_name(&right),
                    "reason": "未获得有效的模型判定，请核对原文",
                }));
                continue;
            }
            let confidence = verdict
                .get("confidence")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let are_duplicates = verdict
                .get("are_duplicates")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let action = if are_duplicates && confidence >= min_confidence {
                let lk = (rel_count_of(&left), char_len(&entity_name(&left)));
                let rk = (rel_count_of(&right), char_len(&entity_name(&right)));
                if lk < rk {
                    std::mem::swap(&mut left, &mut right);
                }
                "merge"
            } else if pair.get("match_type").and_then(Value::as_str) == Some("alias")
                && !are_duplicates
                && confidence >= 0.85
            {
                let ln = entity_name(&left);
                let rn = entity_name(&right);
                let l_in_r = value_to_string_list(right.get("aliases")).contains(&ln);
                let r_in_l = value_to_string_list(left.get("aliases")).contains(&rn);
                if l_in_r || r_in_l {
                    "dismiss"
                } else {
                    continue;
                }
            } else {
                continue;
            };

            let reasoning = verdict
                .get("reasoning")
                .and_then(Value::as_str)
                .unwrap_or_default();
            proposals.push(json!({
                "id": proposals.len(),
                "action": action,
                "keep": entity_name(&left),
                "drop": entity_name(&right),
                "entity1": left,
                "entity2": right,
                "similarity": pair.get("similarity_score").cloned().unwrap_or(json!(0.0)),
                "confidence": round_digits(confidence, 3),
                "reason": reasoning,
            }));
        }
    }

    Ok(json!({
        "preview": true,
        "scanned_candidates": candidates.len(),
        "proposals": proposals,
        "review": review,
        "merged_count": 0,
        "cleaned_aliases_count": 0,
        "merges": [],
        "cleaned_aliases": [],
        "skipped_count": candidates.len(),
    }))
}

/// Optional build-time entity resolution settings (env-driven).
///
/// `cf5edef` deliberately disabled implicit automatic merges (`preview` only). Build-time
/// post-extraction resolution is therefore opt-in via `BYRAG_BUILD_AUTO_RESOLVE=1`
/// (aliases `AUTO_ENTITY_RESOLUTION=1` / `GRAPH_AUTO_ENTITY_RESOLUTION=1`) and always
/// uses guarded `automatic=true` merges (hub, direct-edge and same-type checks).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildResolutionSettings {
    /// Whether to run post-build entity resolution after writing chunks.
    pub enabled: bool,
    /// Minimum name similarity for candidate pairs.
    pub min_similarity: f64,
    /// Minimum model confidence for automatic merge.
    pub min_confidence: f64,
    /// Maximum automatic merges per build.
    pub max_merges: usize,
}

impl BuildResolutionSettings {
    /// Read settings from environment (`BYRAG_BUILD_AUTO_RESOLVE` opt-in; default disabled).
    pub fn from_env() -> Self {
        fn flag_on(names: &[&str]) -> bool {
            names.iter().any(|name| {
                std::env::var(name)
                    .ok()
                    .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
                    .unwrap_or(false)
            })
        }
        let enabled = flag_on(&[
            "BYRAG_BUILD_AUTO_RESOLVE",
            "AUTO_ENTITY_RESOLUTION",
            "GRAPH_AUTO_ENTITY_RESOLUTION",
        ]);
        Self {
            enabled,
            min_similarity: 0.80,
            min_confidence: 0.85,
            max_merges: 20,
        }
    }
}

/// Run guarded post-build automatic resolution on Neo4j when `settings.enabled` is set.
/// Returns the number of merges applied. Never fails an otherwise successful build.
pub async fn run_post_build_resolution(
    state: &AppState,
    tenant_id: &str,
    settings: BuildResolutionSettings,
) -> usize {
    if !settings.enabled || !state.neo4j.is_configured() {
        return 0;
    }
    let preview = match propose_auto_resolution(
        state,
        tenant_id,
        settings.min_similarity,
        settings.min_confidence,
        settings.max_merges,
    )
    .await
    {
        Ok(v) => v,
        Err(err) => {
            tracing::warn!(error = %err, "post-build entity resolution scan failed; skipping");
            return 0;
        }
    };
    let mut applied = 0usize;
    if let Some(proposals) = preview.get("proposals").and_then(Value::as_array) {
        let mut seen_dropped: HashSet<String> = HashSet::new();
        let mut actions: Vec<crate::graph::merge::ReviewedAction> = Vec::new();
        for p in proposals {
            if p.get("action").and_then(Value::as_str) != Some("merge") {
                continue;
            }
            let keep = p.get("keep").and_then(Value::as_str).unwrap_or_default().to_string();
            let drop = p.get("drop").and_then(Value::as_str).unwrap_or_default().to_string();
            if seen_dropped.contains(&keep) || !seen_dropped.insert(drop.clone()) {
                continue;
            }
            actions.push(crate::graph::merge::ReviewedAction {
                action: "merge".to_string(),
                keep,
                drop,
            });
        }
        if actions.is_empty() {
            return 0;
        }
        actions.truncate(crate::graph::merge::MAX_REVIEWED_ACTIONS);
        let rev = match crate::graph::graph_store::revision(&state.neo4j, tenant_id).await {
            Ok(r) => r,
            Err(_) => return 0,
        };
        // Apply each merge individually through guarded `automatic=true` merge (skips conflicts).
        for a in actions {
            let outcome = crate::graph::merge::merge(
                state,
                tenant_id,
                &a.keep,
                &a.drop,
                crate::graph::merge::MergeOptions {
                    combine_description: true,
                    new_name: None,
                    preview: false,
                    automatic: true,
                    actor_id: None,
                },
            )
            .await;
            if outcome.is_ok()
            {
                applied += 1;
            }
        }
        let _ = rev;
    }
    applied
}

