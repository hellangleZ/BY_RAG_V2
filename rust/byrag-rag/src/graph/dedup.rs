//! Entity deduplication: bilingual similarity, inverted-index scan, LLM/Decision confirmation.
//!
//! Port of `graph_builder.compute_entity_similarity`, `GraphQuerier.scan_duplicate_entities`,
//! `GraphQuerier.confirm_duplicate_with_llm`, and `decision_client.decide_entity_duplicate`.
//! Atomic merge lives in [`crate::graph::merge`] and is re-exported here.

pub use crate::graph::merge::merge_entities;

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::{json, Value};

use crate::clients::llm::{CompletionOptions, Message};
use crate::graph::neo4j::Statement;
use crate::ontology::parse_json_object;
use crate::state::AppState;
use crate::util::char_len;

/// Maximum bucket size in the inverted character index (skips very common characters).
pub const MAX_BUCKET_SIZE: usize = 250;
/// Default minimum similarity for candidate scans.
pub const DEFAULT_MIN_SIMILARITY: f64 = 0.78;
/// Default cap on returned candidates.
pub const DEFAULT_MAX_RESULTS: usize = 50;
/// Conservative fallback threshold when no LLM is available.
pub const SIMILARITY_CONFIRM_THRESHOLD: f64 = 0.92;
/// Maximum characters of a normalized name considered by the quadratic LCS/DP.
pub const MAX_SIMILARITY_KEY_CHARS: usize = 512;
/// Maximum number of aliases considered per entity during similarity scoring.
pub const MAX_SIMILARITY_ALIASES: usize = 50;

const DEDUP_LLM_FALLBACK_REASONING: &str = "Azure OpenAI 未配置，基于保守相似度阈值给出判定。";

fn normalize_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"[\s·•\-_.,，。!！?？()（）\[\]【】"'《》]+"#).expect("valid normalize regex")
    })
}

/// Strip punctuation/whitespace and lowercase, matching Python `_normalize_entity_key`.
pub fn normalize_entity_key(name: &str) -> String {
    let stripped = normalize_name_re().replace_all(name.trim(), "");
    stripped.to_lowercase()
}

fn round_digits(value: f64, digits: i32) -> f64 {
    let factor = 10_f64.powi(digits);
    (value * factor).round() / factor
}

/// Longest common contiguous substring length over Unicode code points.
///
/// Row-rolling DP with O(min(N, M)) auxiliary space (the shorter string indexes columns).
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

fn capped_alias_set(keys: &[String]) -> HashSet<String> {
    keys.iter()
        .take(MAX_SIMILARITY_ALIASES)
        .map(|alias| capped_key(&normalize_entity_key(alias)))
        .filter(|key| !key.is_empty())
        .collect()
}

/// Conservative bilingual entity name similarity.
///
/// Returns `(score, match_type)` with `match_type` in `exact`, `alias`, `substring`, `fuzzy`, `none`.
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
    let k1 = normalize_entity_key(n1);
    let k2 = normalize_entity_key(n2);
    if !k1.is_empty() && k1 == k2 {
        return (1.0, "exact".to_string());
    }

    let mut set1 = capped_alias_set(aliases1);
    let mut set2 = capped_alias_set(aliases2);
    if !k1.is_empty() {
        set1.insert(capped_key(&k1));
    }
    if !k2.is_empty() {
        set2.insert(capped_key(&k2));
    }
    if set1.iter().any(|key| set2.contains(key)) {
        return (0.98, "alias".to_string());
    }

    // Defensive cap: internal direct callers (e.g. DB entity scans) must never trigger
    // unbounded O(N*M) DP work on arbitrarily long names or aliases.
    let k1 = capped_key(&k1);
    let k2 = capped_key(&k2);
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

/// Pure inverted-index candidate scan over entity rows (`name`, `type`, `description`, `aliases`, `rel_count`).
pub fn scan_duplicate_rows(rows: &[Value], min_similarity: f64, max_results: usize) -> Vec<Value> {
    if rows.len() < 2 {
        return Vec::new();
    }
    let mut char_buckets: HashMap<char, Vec<usize>> = HashMap::new();
    for (idx, ent) in rows.iter().enumerate() {
        let mut keys = vec![normalize_entity_key(&clean_str(ent, "name", ""))];
        for alias in value_to_string_list(ent.get("aliases")) {
            keys.push(normalize_entity_key(&alias));
        }
        let mut seen_chars: HashSet<char> = HashSet::new();
        for key in &keys {
            for ch in key.chars() {
                if seen_chars.insert(ch) {
                    char_buckets.entry(ch).or_default().push(idx);
                }
            }
        }
    }

    let mut pairs_set: HashSet<(usize, usize)> = HashSet::new();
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
        let (score, match_type) = compute_entity_similarity(
            &clean_str(row_a, "name", ""),
            &clean_str(row_b, "name", ""),
            &value_to_string_list(row_a.get("aliases")),
            &value_to_string_list(row_b.get("aliases")),
        );
        if score < min_similarity {
            continue;
        }
        let (e1_row, e2_row) = if row_i64(row_b, "rel_count") > row_i64(row_a, "rel_count") {
            (row_b, row_a)
        } else {
            (row_a, row_b)
        };
        let rel1 = row_i64(e1_row, "rel_count");
        let item = json!({
            "entity1": candidate_entity_projection(e1_row),
            "entity2": candidate_entity_projection(e2_row),
            "similarity_score": score,
            "match_type": match_type,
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

/// Cypher: fetch entities with relation counts for duplicate scanning (tenant scoped on both `e` and `other`).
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
                count(r) AS rel_count
         ORDER BY rel_count DESC, e.name ASC
         LIMIT 5000",
        json!({}),
    )
}

fn field_str_or_python_none(obj: &serde_json::Map<String, Value>, key: &str) -> String {
    match obj.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "None".to_string(),
        Some(other) => other.to_string(),
    }
}

fn field_str_or_default(obj: &serde_json::Map<String, Value>, key: &str, default: &str) -> String {
    match obj.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) => "None".to_string(),
        Some(other) => other.to_string(),
        None => default.to_string(),
    }
}

fn py_list_str(items: &[String]) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    let inner: Vec<String> = items.iter().map(|item| format!("'{item}'")).collect();
    format!("[{}]", inner.join(", "))
}

fn entity_field_str(entity: &Value, key: &str) -> String {
    entity
        .get(key)
        .map(|v| match v {
            Value::String(s) => s.clone(),
            Value::Null => String::new(),
            other => other.to_string(),
        })
        .unwrap_or_default()
}

fn aliases_of(entity: &Value) -> Vec<String> {
    value_to_string_list(entity.get("aliases"))
}

fn suggested_default_name(entity1: &Value, entity2: &Value) -> String {
    let n1 = entity_field_str(entity1, "name");
    let n2 = entity_field_str(entity2, "name");
    if char_len(&n1) >= char_len(&n2) {
        n1
    } else {
        n2
    }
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

/// Ask the Nemotron Decision API for a fast duplicate verdict; `None` on unconfigured or any failure.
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
    let empty_map = serde_json::Map::new();
    let e1 = entity1.as_object().unwrap_or(&empty_map);
    let e2 = entity2.as_object().unwrap_or(&empty_map);
    let state_text = format!(
        "Entity A: name={}, type={}, aliases={}, desc={}\nEntity B: name={}, type={}, aliases={}, desc={}",
        field_str_or_python_none(e1, "name"),
        field_str_or_python_none(e1, "type"),
        py_list_str(&aliases_of(entity1)),
        field_str_or_python_none(e1, "description"),
        field_str_or_python_none(e2, "name"),
        field_str_or_python_none(e2, "type"),
        py_list_str(&aliases_of(entity2)),
        field_str_or_python_none(e2, "description"),
    );
    let http = reqwest::Client::builder()
        .timeout(state.config.decision.timeout)
        .no_proxy()
        .build()
        .ok()?;
    let mut request = http
        .post(url)
        .header("Content-Type", "application/json")
        .timeout(state.config.decision.timeout)
        .json(&json!({ "state": state_text, "questions": decision_questions() }));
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
    let confidence = d.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
    let ms_value = body.get("ms").cloned().unwrap_or(json!(0));
    let ms_text = match &ms_value {
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        _ => "0".to_string(),
    };
    Some(json!({
        "are_duplicates": d.get("choice").and_then(Value::as_str) == Some("yes"),
        "confidence": round_digits(confidence, 4),
        "reasoning": format!("NVIDIA Nemotron-3.5-Decision-8B 快速判定 ({ms_text}ms)"),
        "suggested_name": suggested_default_name(entity1, entity2),
    }))
}

/// Build the LLM confirmation prompt verbatim from `graph_builder.confirm_duplicate_with_llm`.
pub fn confirm_prompt(entity1: &Value, entity2: &Value, score: f64) -> String {
    let render_block = |label: &str, entity: &Value| -> String {
        let empty = serde_json::Map::new();
        let obj = entity.as_object().unwrap_or(&empty);
        let aliases = value_to_string_list(entity.get("aliases"));
        let alias_text = {
            let joined = aliases.join(", ");
            if joined.is_empty() {
                "无".to_string()
            } else {
                joined
            }
        };
        let desc = match obj.get("description") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => "无".to_string(),
        };
        let rel_count = obj
            .get("rel_count")
            .map(|v| match v {
                Value::Number(n) => n.to_string(),
                Value::String(s) => s.clone(),
                other => other.to_string(),
            })
            .unwrap_or_else(|| "0".to_string());
        format!(
            "实体 {label}：\n- 名称：{}\n- 类型：{}\n- 别名：{}\n- 描述：{}\n- 关联边数：{}\n",
            field_str_or_python_none(obj, "name"),
            field_str_or_default(obj, "type", "未知"),
            alias_text,
            desc,
            rel_count
        )
    };

    let header = "你是知识图谱实体对齐专家。请判断以下两个实体是否指向现实/文本中的同一对象。\n\n";
    let footer = format!(
        "\n字面相似度：{score:.2}\n\n请仅返回合法 JSON：\n{{\n  \"are_duplicates\": true/false,\n  \"confidence\": 0.0-1.0,\n  \"reasoning\": \"简明判断依据\",\n  \"suggested_name\": \"若合并，最规范的保留名称\"\n}}"
    );
    format!(
        "{header}{}{}{}",
        render_block("A", entity1),
        render_block("B", entity2),
        footer
    )
}

/// Confirm whether two entities are duplicates via Decision API -> LLM -> similarity fallback.
pub async fn confirm_duplicate(state: &AppState, entity1: &Value, entity2: &Value) -> Value {
    if let Some(verdict) = decide_entity_duplicate(state, entity1, entity2).await {
        return verdict;
    }

    let name1 = entity_field_str(entity1, "name");
    let name2 = entity_field_str(entity2, "name");
    let alias1 = aliases_of(entity1);
    let alias2 = aliases_of(entity2);
    let (score, _) = tokio::task::spawn_blocking(move || {
        compute_entity_similarity(&name1, &name2, &alias1, &alias2)
    })
    .await
    .unwrap_or((0.0, "none".to_string()));
    let suggested = suggested_default_name(entity1, entity2);
    if !state.llm.is_configured() {
        return json!({
            "are_duplicates": score >= SIMILARITY_CONFIRM_THRESHOLD,
            "confidence": score,
            "reasoning": DEDUP_LLM_FALLBACK_REASONING,
            "suggested_name": suggested,
        });
    }

    let prompt = confirm_prompt(entity1, entity2, score);
    let options = CompletionOptions {
        max_tokens: 300,
        temperature: 0.1,
        json_object: true,
    };
    let attempt = state.llm.complete(&[Message::user(prompt)], &options).await;
    if let Ok(completion) = attempt {
        if let Ok(data) = parse_json_object(&completion.text) {
            let are_duplicates = data
                .get("are_duplicates")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let confidence = data
                .get("confidence")
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite())
                .unwrap_or(score);
            let reasoning = data
                .get("reasoning")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let suggested_name = data
                .get("suggested_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or(suggested);
            return json!({
                "are_duplicates": are_duplicates,
                "confidence": confidence,
                "reasoning": reasoning,
                "suggested_name": suggested_name,
            });
        }
    }

    json!({
        "are_duplicates": score >= SIMILARITY_CONFIRM_THRESHOLD,
        "confidence": round_digits(score * 0.85, 3),
        "reasoning": format!("LLM 调用失败，回退至相似度判断 ({score:.2})"),
        "suggested_name": suggested,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_matches_python_reference_cases() {
        let (score_alias, kind_alias) =
            compute_entity_similarity("田小娥", "小娥", &["小娥".to_string()], &[]);
        assert_eq!(kind_alias, "alias");
        assert!(score_alias >= 0.95);

        let (score_fp, _) = compute_entity_similarity("国民", "国民革命", &[], &[]);
        assert!(score_fp < 0.78, "score was {score_fp}");

        let (score_exact, kind_exact) =
            compute_entity_similarity("OpenAI Inc.", "openai inc", &[], &[]);
        assert_eq!(kind_exact, "exact");
        assert_eq!(score_exact, 1.0);

        assert_eq!(compute_entity_similarity("  ", "A", &[], &[]).1, "none");
        let (sub_score, sub_kind) = compute_entity_similarity("清华大学", "清华大学计算", &[], &[]);
        assert_eq!(sub_kind, "substring");
        assert!(sub_score > 0.78 && sub_score <= 0.94);

        let (fuzzy_score, fuzzy_kind) = compute_entity_similarity("白嘉轩", "鹿子霖", &[], &[]);
        assert_eq!(fuzzy_kind, "fuzzy");
        assert!(fuzzy_score < 0.5);
    }

    #[test]
    fn scan_fixture_returns_single_alias_candidate_with_higher_rel_count_first() {
        let rows = vec![
            json!({"name": "田小娥", "type": "Character", "description": "女性角色", "aliases": ["小娥"], "rel_count": 12}),
            json!({"name": "小娥", "type": "Character", "description": "", "aliases": [], "rel_count": 2}),
            json!({"name": "白嘉轩", "type": "Character", "description": "族长", "aliases": [], "rel_count": 20}),
        ];
        let candidates = scan_duplicate_rows(&rows, 0.78, 50);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0]["entity1"]["name"], "田小娥");
        assert_eq!(candidates[0]["entity2"]["name"], "小娥");
        assert_eq!(candidates[0]["match_type"], "alias");
        assert_eq!(candidates[0]["similarity_score"], 0.98);
    }

    #[test]
    fn similarity_caps_long_inputs_to_512_chars() {
        let start = std::time::Instant::now();
        let (score, kind) = compute_entity_similarity(
            &"a".repeat(50_000),
            &"b".repeat(50_000),
            &["alias-one".to_string()],
            &["alias-two".to_string()],
        );
        assert!(start.elapsed().as_millis() < 2_000);
        assert_eq!(kind, "fuzzy");
        assert_eq!(score, 0.0);

        // Normalized keys longer than 512 chars that agree in their first 512
        // characters share their capped key in the alias set.
        let prefix = "x".repeat(600);
        let (score_cap, kind_cap) = compute_entity_similarity(
            &format!("{prefix}A"),
            &format!("{prefix}B"),
            &[],
            &[],
        );
        assert_eq!(kind_cap, "alias");
        assert_eq!(score_cap, 0.98);
    }

    #[test]
    fn normalize_key_strips_punctuation_and_case() {
        assert_eq!(normalize_entity_key(" OpenAI, Inc. "), "openaiinc");
        assert_eq!(normalize_entity_key("田·小娥"), "田小娥");
        assert_eq!(normalize_entity_key("【白鹿】（原）"), "白鹿原");
    }

    #[test]
    fn confirm_prompt_renders_expected_lines() {
        let prompt = confirm_prompt(
            &json!({"name": "田小娥", "type": "Character", "aliases": ["小娥"], "description": "女性", "rel_count": 5}),
            &json!({"name": "小娥"}),
            0.98,
        );
        assert!(prompt.contains("实体 A：\n- 名称：田小娥\n- 类型：Character\n- 别名：小娥\n- 描述：女性\n- 关联边数：5"));
        assert!(prompt.contains(
            "实体 B：\n- 名称：小娥\n- 类型：未知\n- 别名：无\n- 描述：无\n- 关联边数：0"
        ));
        assert!(prompt.contains("字面相似度：0.98"));
        assert!(prompt.contains("\"are_duplicates\": true/false"));
    }
}
