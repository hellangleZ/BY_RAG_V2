//! Entity deduplication: bilingual similarity, false-alias suppression, LLM/Decision arbitration.
//!
//! Port of `graph_builder.compute_entity_similarity`, `GraphQuerier.scan_duplicate_entities`,
//! `confirm_duplicate_with_llm`, `confirm_duplicates_batch_with_llm`, `auto_resolve_duplicates`
//! and `decision_client.decide_entity_duplicate` on `origin/feat/fastapi-interface` (`cf5edef`).

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::{json, Value};

use crate::clients::llm::{CompletionOptions, Message};
use crate::graph::neo4j::Statement;
use crate::ontology::{is_generic_concept_term, is_generic_role_alias, parse_json_object};
use crate::state::AppState;
use crate::util::char_len;

pub use crate::graph::dedup_arbitration::{
    batch_confirm_prompt, confirm_duplicates_batch, propose_auto_resolution,
    run_post_build_resolution, BuildResolutionSettings,
};

/// Maximum bucket size in the inverted character index (skips very common characters).
pub const MAX_BUCKET_SIZE: usize = 250;
/// Default minimum similarity for candidate scans (`/graph/dedup/candidates`).
pub const DEFAULT_MIN_SIMILARITY: f64 = 0.78;
/// Default cap on returned candidates.
pub const DEFAULT_MAX_RESULTS: usize = 50;
/// Maximum characters of a normalized name considered by the quadratic LCS/DP.
pub const MAX_SIMILARITY_KEY_CHARS: usize = 512;
/// Maximum number of aliases considered per entity during similarity scoring.
pub const MAX_SIMILARITY_ALIASES: usize = 50;
/// Batch size for batch LLM arbitration (`confirm_duplicates_batch_with_llm`).
pub const ARBITRATION_BATCH_SIZE: usize = 20;
/// Minimum Decision-model confidence required to confirm a duplicate (`decision_client.py`).
pub const DECISION_DUPLICATE_MARGIN: f64 = 0.55;
/// Degree threshold at which two entities are both considered hubs for review guard.
pub const HUB_REL_COUNT_THRESHOLD: i64 = 15;

fn normalize_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"[\s·•\-_.,，。!！?？()（）\[\]【】"'《》]+"#).expect("valid normalize regex")
    })
}

fn casefold(s: &str) -> String {
    s.chars()
        .flat_map(|c| match c {
            'ß' | 'ẞ' => "ss".chars().collect::<Vec<_>>(),
            other => other.to_lowercase().collect::<Vec<_>>(),
        })
        .collect()
}

/// Strip punctuation/whitespace and casefold, matching Python `_normalize_entity_key`.
pub fn normalize_entity_key(name: &str) -> String {
    let stripped = normalize_name_re().replace_all(name.trim(), "");
    casefold(&stripped)
}

pub(crate) fn round_digits(value: f64, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (value * factor).round() / factor
}

fn longest_common_substring_len(a: &str, b: &str) -> usize {
    let mut a_chars: Vec<char> = a.chars().collect();
    let mut b_chars: Vec<char> = b.chars().collect();
    if a_chars.is_empty() || b_chars.is_empty() {
        return 0;
    }
    if b_chars.len() > a_chars.len() {
        std::mem::swap(&mut a_chars, &mut b_chars);
    }
    let mut prev = vec![0usize; b_chars.len() + 1];
    let mut curr = vec![0usize; b_chars.len() + 1];
    let mut best = 0usize;
    for &a_ch in &a_chars {
        curr[0] = 0;
        for (j, &b_ch) in b_chars.iter().enumerate() {
            if a_ch == b_ch {
                curr[j + 1] = prev[j] + 1;
                if curr[j + 1] > best {
                    best = curr[j + 1];
                }
            } else {
                curr[j + 1] = 0;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    best
}

fn capped_key(key: &str) -> String {
    crate::util::truncate_chars(key, MAX_SIMILARITY_KEY_CHARS).to_string()
}

/// Clean alias keys for one entity: exclude generic role / kinship aliases and generic nouns.
fn clean_alias_keys(aliases: &[String]) -> HashSet<String> {
    aliases
        .iter()
        .take(MAX_SIMILARITY_ALIASES)
        .filter(|a| {
            let raw = a.trim();
            !raw.is_empty()
                && !is_generic_role_alias(raw)
                && !is_generic_concept_term(raw)
        })
        .map(|a| capped_key(&normalize_entity_key(a)))
        .filter(|k| !k.is_empty())
        .collect()
}

/// Conservative bilingual entity name similarity (Python `cf5edef`).
///
/// Alias match ONLY when one entity's canonical name appears in the other entity's
/// non-generic aliases — never alias-to-alias overlap (prevents transitive false
/// positives like unrelated people sharing "老汉"/"阿公"/"先生").
pub fn compute_entity_similarity(
    name1: &str,
    name2: &str,
    aliases1: &[String],
    aliases2: &[String],
) -> (f64, String) {
    let n1 = name1.trim();
    let n2 = name2.trim();
    if n1.is_empty() || n2.is_empty() {
        return (0.0, "none".to_string());
    }
    let k1 = capped_key(&normalize_entity_key(n1));
    let k2 = capped_key(&normalize_entity_key(n2));
    if !k1.is_empty() && k1 == k2 {
        return (1.0, "exact".to_string());
    }

    let clean1 = clean_alias_keys(aliases1);
    let clean2 = clean_alias_keys(aliases2);
    let k1_non_generic = !is_generic_role_alias(n1) && !is_generic_concept_term(n1) && !k1.is_empty();
    let k2_non_generic = !is_generic_role_alias(n2) && !is_generic_concept_term(n2) && !k2.is_empty();
    if (k1_non_generic && clean2.contains(&k1)) || (k2_non_generic && clean1.contains(&k2)) {
        return (0.98, "alias".to_string());
    }

    let c1: HashSet<char> = k1.chars().collect();
    let c2: HashSet<char> = k2.chars().collect();
    let union_len = c1.union(&c2).count();
    let jaccard = if union_len > 0 {
        c1.intersection(&c2).count() as f64 / union_len as f64
    } else {
        0.0
    };

    let lcs = longest_common_substring_len(&k1, &k2);
    let min_len = k1.chars().count().min(k2.chars().count());
    let max_len = k1.chars().count().max(k2.chars().count());
    let lcs_ratio = if min_len > 0 {
        lcs as f64 / min_len as f64
    } else {
        0.0
    };
    let length_ratio = if max_len > 0 {
        min_len as f64 / max_len as f64
    } else {
        0.0
    };

    if min_len >= 2 && (k1.contains(&k2) || k2.contains(&k1)) && length_ratio >= 0.65 {
        let score = (0.78 + 0.2 * length_ratio).min(0.94);
        return (round_digits(score, 4), "substring".to_string());
    }

    let combined = (jaccard * 0.4 + lcs_ratio * 0.6) * (0.4 + 0.6 * length_ratio);
    (round_digits(combined, 4), "fuzzy".to_string())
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

fn row_i64(row: &Value, key: &str) -> i64 {
    row.get(key)
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
        .unwrap_or(0)
}

fn clean_str(row: &Value, key: &str, default: &str) -> String {
    row.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| default.to_string())
}

fn candidate_entity_projection(row: &Value) -> Value {
    let name = clean_str(row, "name", "");
    let entity_type = row
        .get("type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("Concept");
    let description = clean_str(row, "description", "");
    let aliases = value_to_string_list(row.get("aliases"));
    let rel_count = row.get("rel_count").cloned().unwrap_or(json!(0));
    json!({
        "name": name,
        "type": entity_type,
        "description": description,
        "aliases": aliases,
        "rel_count": rel_count,
    })
}

/// Pure inverted-index candidate scan matching Python `scan_duplicate_entities` (`cf5edef`).
///
/// `rows` may include `neighbors` (list of adjacent entity names) and `type`. Pairs with
/// differing entity types are skipped; `connected` reflects whether `entity2` is a neighbor.
pub fn scan_duplicate_rows(rows: &[Value], min_similarity: f64, max_results: usize) -> Vec<Value> {
    if rows.len() < 2 {
        return Vec::new();
    }

    let neighbor_sets: Vec<HashSet<String>> = rows
        .iter()
        .map(|r| {
            value_to_string_list(r.get("neighbors"))
                .into_iter()
                .collect()
        })
        .collect();

    let mut exact_buckets: HashMap<String, Vec<usize>> = HashMap::new();
    let mut char_buckets: HashMap<char, Vec<usize>> = HashMap::new();
    for (idx, ent) in rows.iter().enumerate() {
        let name = clean_str(ent, "name", "");
        let mut keys = vec![normalize_entity_key(&name)];
        for alias in value_to_string_list(ent.get("aliases")) {
            if !alias.trim().is_empty()
                && !is_generic_role_alias(&alias)
                && !is_generic_concept_term(&alias)
            {
                keys.push(normalize_entity_key(&alias));
            }
        }
        let mut seen_keys: HashSet<String> = HashSet::new();
        let mut seen_chars: HashSet<char> = HashSet::new();
        for k in keys {
            if k.is_empty() || !seen_keys.insert(k.clone()) {
                continue;
            }
            exact_buckets.entry(k.clone()).or_default().push(idx);
            for ch in k.chars() {
                if seen_chars.insert(ch) {
                    char_buckets.entry(ch).or_default().push(idx);
                }
            }
        }
    }

    let mut pairs_set: HashSet<(usize, usize)> = HashSet::new();
    for (idx, ent) in rows.iter().enumerate() {
        let nk = normalize_entity_key(&clean_str(ent, "name", ""));
        if let Some(bucket) = exact_buckets.get(&nk) {
            for &other in bucket {
                if idx != other {
                    pairs_set.insert(if idx < other { (idx, other) } else { (other, idx) });
                }
            }
        }
    }
    for indices in char_buckets.values() {
        if indices.len() > MAX_BUCKET_SIZE {
            continue;
        }
        for a in 0..indices.len() {
            for b in (a + 1)..indices.len() {
                let i = indices[a];
                let j = indices[b];
                pairs_set.insert(if i < j { (i, j) } else { (j, i) });
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = pairs_set.into_iter().collect();
    pairs.sort_unstable();

    let mut results: Vec<(f64, i64, usize, Value)> = Vec::new();
    for (i, j) in pairs {
        let row_a = &rows[i];
        let row_b = &rows[j];
        let ta = row_a.get("type").and_then(Value::as_str).unwrap_or("");
        let tb = row_b.get("type").and_then(Value::as_str).unwrap_or("");
        if !ta.is_empty() && !tb.is_empty() && ta != tb {
            continue;
        }
        let (score, match_type) = compute_entity_similarity(
            &clean_str(row_a, "name", ""),
            &clean_str(row_b, "name", ""),
            &value_to_string_list(row_a.get("aliases")),
            &value_to_string_list(row_b.get("aliases")),
        );
        if score < min_similarity {
            continue;
        }
        let (e1_idx, e2_idx) = if row_i64(row_b, "rel_count") > row_i64(row_a, "rel_count") {
            (j, i)
        } else {
            (i, j)
        };
        let e1_row = &rows[e1_idx];
        let e2_row = &rows[e2_idx];
        let e1_name = clean_str(e1_row, "name", "");
        let e2_name = clean_str(e2_row, "name", "");
        let connected = neighbor_sets
            .get(e1_idx)
            .is_some_and(|set| set.contains(&e2_name))
            || neighbor_sets
                .get(e2_idx)
                .is_some_and(|set| set.contains(&e1_name));
        let _ = e1_name;
        let rel1 = row_i64(e1_row, "rel_count");
        let item = json!({
            "entity1": candidate_entity_projection(e1_row),
            "entity2": candidate_entity_projection(e2_row),
            "similarity_score": score,
            "match_type": match_type,
            "connected": connected,
        });
        results.push((score, rel1, results.len(), item));
    }

    results.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    results
        .into_iter()
        .take(max_results)
        .map(|(_, _, _, item)| item)
        .collect()
}

/// Cypher: fetch entities with relation counts and neighbor names for duplicate scanning.
pub fn dedup_scan_statement() -> Statement {
    Statement::new(
        "MATCH (e:Entity)
         WHERE e.tenant_id = $tenant_id
         OPTIONAL MATCH (e)-[r:RELATES]-(other:Entity)
         WHERE other.tenant_id = $tenant_id
         RETURN e.name AS name,
                COALESCE(e.type, 'Concept') AS type,
                COALESCE(e.description, '') AS description,
                COALESCE(e.aliases, []) AS aliases,
                count(r) AS rel_count,
                collect(DISTINCT other.name) AS neighbors
         ORDER BY rel_count DESC, e.name ASC
         LIMIT 5000",
        json!({}),
    )
}

pub(crate) fn rel_count_of(entity: &Value) -> i64 {
    entity
        .get("rel_count")
        .and_then(Value::as_i64)
        .or_else(|| entity.get("rel_count").and_then(Value::as_f64).map(|f| f as i64))
        .unwrap_or(0)
}

pub(crate) fn desc_trimmed(entity: &Value, max_chars: usize, default: &str) -> String {
    let raw = entity
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim();
    if raw.is_empty() {
        default.to_string()
    } else {
        crate::util::truncate_chars(raw, max_chars).to_string()
    }
}

pub(crate) fn type_str(entity: &Value, default: &str) -> String {
    entity
        .get("type")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
        .to_string()
}

pub(crate) fn entity_name(entity: &Value) -> String {
    entity
        .get("name")
        .map(|v| match v {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        })
        .unwrap_or_default()
}

pub(crate) fn suggested_keep_default(entity1: &Value, entity2: &Value) -> String {
    let n1 = entity_name(entity1);
    let n2 = entity_name(entity2);
    let k1 = (rel_count_of(entity1), char_len(&n1));
    let k2 = (rel_count_of(entity2), char_len(&n2));
    if k1 >= k2 {
        n1
    } else {
        n2
    }
}

/// Python `_dedup_verdict`: only accept explicit boolean and finite confidence in `0..=1`.
pub fn parse_dedup_verdict(item: &Value, suggested_name: &str) -> Result<Value, String> {
    let Some(obj) = item.as_object() else {
        return Err(String::new());
    };
    let are_duplicates = match obj.get("are_duplicates") {
        Some(Value::Bool(b)) => *b,
        _ => return Err(String::new()),
    };
    let confidence = match obj.get("confidence") {
        Some(Value::Number(n)) => n.as_f64().ok_or_else(String::new)?,
        _ => return Err(String::new()),
    };
    if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
        return Err(String::new());
    }
    let reasoning = obj
        .get("reasoning")
        .or_else(|| obj.get("reason"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let sugg = obj
        .get("suggested_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(suggested_name)
        .to_string();
    Ok(json!({
        "are_duplicates": are_duplicates,
        "confidence": confidence,
        "reasoning": reasoning,
        "suggested_name": sugg,
    }))
}

/// Python `_inconclusive`: abstain rather than guess when the model gives no valid verdict.
pub fn inconclusive_verdict(suggested_name: &str) -> Value {
    json!({
        "skip": true,
        "are_duplicates": false,
        "confidence": 0.0,
        "reasoning": "未获得有效的模型判定，请人工复核。",
        "suggested_name": suggested_name,
    })
}

fn decision_questions() -> Value {
    json!({
        "same_entity": {
            "type": "choice",
            "instructions": "Do Entity A and Entity B refer to the exact same real-world person, organization, place, or concept?",
            "criteria": {
                "yes": "Yes, same real-world entity (e.g., alias, nickname, abbreviation, or spelling variant).",
                "no": "No, distinct entities (e.g., different people, parent vs child, or merely related terms)."
            }
        }
    })
}

/// Ask the Nemotron Decision API for a duplicate verdict (`decision_client.decide_entity_duplicate`).
///
/// Omits raw aliases so polluted aliases never bias the decision; requires a clear
/// margin (`confidence >= 0.55` for `choice == "yes"`).
pub async fn decide_entity_duplicate(
    state: &AppState,
    entity1: &Value,
    entity2: &Value,
) -> Option<Value> {
    let url = state
        .config
        .decision
        .url
        .as_deref()
        .map(str::trim)
        .filter(|u| !u.is_empty())?;
    let n1 = entity_name(entity1);
    let n2 = entity_name(entity2);
    let state_text = format!(
        "Entity A: name={}, type={}, desc={}\nEntity B: name={}, type={}, desc={}",
        if n1.is_empty() { "None" } else { &n1 },
        type_str(entity1, "None"),
        entity1
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("None"),
        if n2.is_empty() { "None" } else { &n2 },
        type_str(entity2, "None"),
        entity2
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("None"),
    );
    let http = reqwest::Client::builder()
        .timeout(state.config.decision.timeout)
        .no_proxy()
        .build()
        .ok()?;
    let mut payload = json!({ "state": state_text, "questions": decision_questions() });
    if let Ok(model) = std::env::var("DECISION_MODEL") {
        let model_trim = model.trim();
        if !model_trim.is_empty() {
            payload["model"] = json!(model_trim);
        }
    }
    let mut request = http
        .post(url)
        .header("Content-Type", "application/json")
        .timeout(state.config.decision.timeout)
        .json(&payload);
    if !state.config.decision.api_key.is_empty() {
        request = request.bearer_auth(state.config.decision.api_key.expose());
    }
    let response = request.send().await.ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body: Value = response.json().await.ok()?;
    let answers = body.get("answers")?.as_object()?;
    let d = answers.get("same_entity")?.as_object()?;
    let choice = d.get("choice").and_then(Value::as_str)?;
    if choice != "yes" && choice != "no" {
        return None;
    }
    let confidence = d.get("confidence")?.as_f64()?;
    if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
        return None;
    }
    let conf_rounded = round_digits(confidence, 4);
    let ms_value = body.get("ms").cloned().unwrap_or(json!(0));
    let ms_text = match &ms_value {
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        _ => "0".to_string(),
    };
    let suggested = suggested_default_decision(&n1, &n2);
    Some(json!({
        "are_duplicates": choice == "yes" && conf_rounded >= DECISION_DUPLICATE_MARGIN,
        "confidence": conf_rounded,
        "reasoning": format!("决策模型判定 ({ms_text}ms)"),
        "suggested_name": suggested,
    }))
}

fn suggested_default_decision(n1: &str, n2: &str) -> String {
    if char_len(n1) >= char_len(n2) {
        n1.to_string()
    } else {
        n2.to_string()
    }
}

/// Build the LLM confirmation prompt verbatim from `cf5edef` `confirm_duplicate_with_llm`.
/// Raw aliases are intentionally omitted so polluted aliases never cause circular confirmation.
pub fn confirm_prompt(entity1: &Value, entity2: &Value) -> String {
    let n1 = entity_name(entity1);
    let n2 = entity_name(entity2);
    let c1 = rel_count_of(entity1);
    let c2 = rel_count_of(entity2);
    let suggested_default = suggested_keep_default(entity1, entity2);
    format!(
        "你是知识图谱实体消歧专家。请严格根据【名称】和【描述】判断以下两个实体是否指代完全同一个真实个体/地点/事件/组织。\n\n\
实体 A：\n- 名称：{n1}\n- 类型：{t1}\n- 描述：{d1}\n- 关联边数：{c1}\n\n\
实体 B：\n- 名称：{n2}\n- 类型：{t2}\n- 描述：{d2}\n- 关联边数：{c2}\n\n\
判定规则：\n\
1. 只有明确指代同一人/同一地点/同一事物（学名与乳名、绰号与本名、OCR错别字、同一实体的简称与全称）时，are_duplicates=true。\n\
2. 以下情况必须判为 false：不同人物（父子、婆媳、兄弟、夫妻、师徒、上下级）、相近但不同地名（村庄 vs 附近小镇、行政县 vs 河川）、母组织与下属分支（政党 vs 游击队、团 vs 营）、或描述矛盾/证据不足的泛称。\n\
3. 若为 true，suggested_name 优先保留更正式、无错别字且边数更高的名称。\n\n\
请仅返回合法 JSON：\n\
{{\n  \"are_duplicates\": true/false,\n  \"confidence\": 0.0-1.0,\n  \"reasoning\": \"简明中文判断依据\",\n  \"suggested_name\": \"{suggested_default}\"\n}}",
        t1 = type_str(entity1, "未知"),
        d1 = desc_trimmed(entity1, 240, "无"),
        t2 = type_str(entity2, "未知"),
        d2 = desc_trimmed(entity2, 240, "无"),
    )
}

/// Confirm whether two entities are duplicates (`cf5edef` `confirm_duplicate_with_llm`).
///
/// LLM first (strict verdict validation), then Decision API, otherwise abstains (`skip: true`).
pub async fn confirm_duplicate(state: &AppState, entity1: &Value, entity2: &Value) -> Value {
    let suggested = suggested_keep_default(entity1, entity2);
    if state.llm.is_configured() {
        let prompt = confirm_prompt(entity1, entity2);
        let options = CompletionOptions {
            reasoning_effort: None,
            max_tokens: 0,
            temperature: 0.05,
            json_object: true,
        };
        if let Ok(completion) = state.llm.complete(&[Message::user(prompt)], &options).await {
            if let Ok(data) = parse_json_object(&completion.text) {
                if let Ok(verdict) = parse_dedup_verdict(&data, &suggested) {
                    return verdict;
                }
            }
        }
    }

    if let Some(fast) = decide_entity_duplicate(state, entity1, entity2).await {
        return fast;
    }
    inconclusive_verdict(&suggested)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_role_aliases_never_match() {
        let (score, kind) = compute_entity_similarity(
            "白嘉轩",
            "朱先生",
            &["阿公".to_string(), "老汉".to_string(), "嘉轩".to_string()],
            &["阿公".to_string(), "姐夫".to_string(), "先生".to_string()],
        );
        assert_ne!(kind, "alias");
        assert!(score < 0.5, "score was {score}");

        let (s2, k2) = compute_entity_similarity(
            "赵三",
            "李四",
            &["他爸".to_string()],
            &["他爸".to_string()],
        );
        assert_ne!(k2, "alias");
        assert!(s2 < 0.5);
    }

    #[test]
    fn transitive_alias_overlap_does_not_match() {
        let (score, kind) = compute_entity_similarity(
            "田小娥",
            "白灵",
            &["小娥".to_string(), "灵儿".to_string()],
            &["白灵儿".to_string(), "灵儿".to_string()],
        );
        assert_ne!(kind, "alias", "alias-to-alias overlap must not score 0.98: {score}");
    }

    #[test]
    fn direct_canonical_in_alias_matches() {
        let (score, kind) =
            compute_entity_similarity("田小娥", "小娥", &["小娥".to_string()], &[]);
        assert_eq!(kind, "alias");
        assert_eq!(score, 0.98);
    }

    #[test]
    fn frequent_characters_preserve_exact_matches() {
        let mut rows = vec![
            json!({"name": "上海", "type": "Place", "aliases": [], "rel_count": 1}),
            json!({"name": "上 海", "type": "Place", "aliases": [], "rel_count": 1}),
        ];
        for n in 0..260 {
            rows.push(json!({"name": format!("上海沪{n}"), "type": "Place", "aliases": [], "rel_count": 1}));
        }
        let pairs = scan_duplicate_rows(&rows, 0.99, 50);
        assert!(pairs.iter().any(|p| p["match_type"] == "exact"));
    }

    #[test]
    fn strict_verdict_validation_rejects_bad_confidence_or_non_bool() {
        assert!(parse_dedup_verdict(&json!({"are_duplicates": "false", "confidence": 1}), "x").is_err());
        assert!(parse_dedup_verdict(&json!({"are_duplicates": true}), "x").is_err());
        assert!(parse_dedup_verdict(&json!({"are_duplicates": true, "confidence": 2}), "x").is_err());
        assert!(parse_dedup_verdict(&json!({"are_duplicates": true, "confidence": -0.1}), "x").is_err());
        assert!(parse_dedup_verdict(&json!({"are_duplicates": true, "confidence": 0.92}), "x").is_ok());
    }
}
