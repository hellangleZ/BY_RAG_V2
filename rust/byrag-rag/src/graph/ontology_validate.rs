//! Entity & relation validation and normalization against an [`Ontology`].
//!
//! Port of `ontology.py` `Ontology.validate_and_normalize` on `origin/feat/fastapi-interface`
//! (`cf5edef`):
//! - drops noise names (pronouns, generic role/time/place words) and 1-char names;
//! - filters generic kinship/honorific aliases (`_GENERIC_ROLE_ALIASES`), 1-char aliases,
//!   and aliases colliding with another canonical name returned in the same chunk;
//! - resolves relation endpoints against canonical names first, then unambiguous alias
//!   mappings only (ambiguous aliases emit a warning and drop the relation);
//! - enforces strict-mode unvalidated endpoints and Domain/Range constraints.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::ontology::{is_generic_role_alias, is_noise_entity_name, NormalizedEntity, NormalizedRelation, Ontology};
use crate::util::char_len;

fn py_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(num)) => num.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn py_str_or_empty(value: Option<&Value>) -> String {
    match value {
        Some(v) if py_truthy(Some(v)) => py_str(v),
        _ => String::new(),
    }
}

fn casefold(s: &str) -> String {
    s.trim().to_lowercase()
}

fn is_disallowed_entity_or_endpoint(name: &str) -> bool {
    char_len(name) == 1 || is_noise_entity_name(name)
}

/// Reject git commit hashes or opaque hex hashes passed as year/date attributes
/// (e.g. `year="a1b2c3d4e5..."`) — owner requirement: never `year=<git commit hash>`.
pub fn is_plausible_attribute_value(key: &str, value: &str) -> bool {
    let k = key.trim().to_ascii_lowercase();
    let v = value.trim();
    let is_hex_hash = v.len() >= 7
        && v.len() <= 64
        && v.chars().all(|c| c.is_ascii_hexdigit())
        && v.chars().any(|c| c.is_ascii_alphabetic());
    if matches!(k.as_str(), "year" | "年份" | "date" | "日期" | "birth_year" | "发布年份") {
        // A year must be a 3-4 digit number (optionally prefixed like "约2020" is rejected for non-numeric tail).
        let digits: String = v.chars().filter(|c| c.is_ascii_digit()).collect();
        let all_year_digits = v.chars().all(|c| c.is_ascii_digit() || c == '年' || c == '-' || c == '/');
        if !all_year_digits || !(3..=4).contains(&digits.len()) {
            return false;
        }
    }
    if is_hex_hash {
        return false;
    }
    true
}

/// Validate and normalize entities and relations against `ontology`.
pub fn validate_and_normalize(
    ontology: &Ontology,
    raw_entities: &[Value],
    raw_relations: &[Value],
    uppercase_unmodeled_rel: bool,
) -> (Vec<NormalizedEntity>, Vec<NormalizedRelation>, Vec<String>) {
    let mut warnings: Vec<String> = Vec::new();
    let mut norm_entities: Vec<NormalizedEntity> = Vec::new();
    let mut entity_index: HashMap<String, usize> = HashMap::new();
    let mut alias_to_canonical: HashMap<String, Vec<String>> = HashMap::new();

    for raw in raw_entities {
        let Some(object) = raw.as_object() else {
            continue;
        };
        let name = py_str_or_empty(object.get("name")).trim().to_string();
        if name.is_empty() || is_disallowed_entity_or_endpoint(&name) {
            continue;
        }
        let raw_type = py_str_or_empty(object.get("type"));
        let (canon_type, matched) = ontology.normalize_entity_type(&raw_type);
        if !matched {
            warnings.push(format!("Entity '{name}' uses unmodeled type '{canon_type}'"));
            if ontology.strict_mode {
                continue;
            }
        }

        let desc = py_str_or_empty(object.get("description")).trim().to_string();
        let mut aliases: Vec<String> = Vec::new();
        if let Some(list) = object.get("aliases").and_then(Value::as_array) {
            for item in list {
                let a_str = py_str(item).trim().to_string();
                if !a_str.is_empty()
                    && char_len(&a_str) >= 2
                    && a_str != name
                    && !is_generic_role_alias(&a_str)
                    && !is_generic_concept_term_alias(&a_str)
                    && !aliases.contains(&a_str)
                {
                    aliases.push(a_str);
                }
            }
        }
        let mut attrs: Map<String, Value> = Map::new();
        if let Some(raw_attrs) = object.get("attributes").and_then(Value::as_object) {
            for (k, v) in raw_attrs {
                let k_s = k.trim();
                if k_s.is_empty() || v.is_null() {
                    continue;
                }
                let rendered = py_str(v).trim().to_string();
                if rendered.is_empty() || !is_plausible_attribute_value(k_s, &rendered) {
                    continue;
                }
                attrs.insert(k_s.to_string(), Value::String(rendered));
            }
        }

        if let Some(&idx) = entity_index.get(&name) {
            let existing = &mut norm_entities[idx];
            if existing.description.is_empty() && !desc.is_empty() {
                existing.description = desc;
            }
            for a in &aliases {
                if !existing.aliases.contains(a) {
                    existing.aliases.push(a.clone());
                }
            }
            for (k, v) in attrs {
                existing.attributes.insert(k, v);
            }
        } else {
            entity_index.insert(name.clone(), norm_entities.len());
            norm_entities.push(NormalizedEntity {
                name: name.clone(),
                entity_type: canon_type,
                description: desc,
                aliases: aliases.clone(),
                attributes: attrs,
            });
        }

        for a in &aliases {
            let entry = alias_to_canonical.entry(casefold(a)).or_default();
            if !entry.contains(&name) {
                entry.push(name.clone());
            }
        }
    }

    // If the extractor returned two distinct entities in this chunk, a
    // competing canonical name cannot safely double as an alias.
    let canonical_names: HashSet<String> = norm_entities
        .iter()
        .map(|e| casefold(&e.name))
        .collect();
    for entity in &mut norm_entities {
        entity.aliases.retain(|a| !canonical_names.contains(&casefold(a)));
    }

    let resolve_endpoint = |raw: &str, warnings: &mut Vec<String>| -> Option<String> {
        if entity_index.contains_key(raw) {
            return Some(raw.to_string());
        }
        let names = alias_to_canonical.get(&casefold(raw)).cloned().unwrap_or_default();
        match names.len() {
            1 => Some(names[0].clone()),
            0 => Some(raw.to_string()),
            _ => {
                warnings.push(format!("Ambiguous alias '{raw}' in relation"));
                None
            }
        }
    };

    let mut norm_relations: Vec<NormalizedRelation> = Vec::new();
    let mut seen_rel_keys: HashSet<(String, String, String)> = HashSet::new();

    for raw in raw_relations {
        let Some(object) = raw.as_object() else {
            continue;
        };
        let src_raw = py_str_or_empty(object.get("source")).trim().to_string();
        let tgt_raw = py_str_or_empty(object.get("target")).trim().to_string();
        if src_raw.is_empty() || tgt_raw.is_empty() || src_raw == tgt_raw {
            continue;
        }

        let src_opt = resolve_endpoint(&src_raw, &mut warnings);
        let tgt_opt = resolve_endpoint(&tgt_raw, &mut warnings);
        let (Some(src), Some(tgt)) = (src_opt, tgt_opt) else {
            continue;
        };
        if ontology.strict_mode
            && (!entity_index.contains_key(&src) || !entity_index.contains_key(&tgt))
        {
            warnings.push(format!(
                "Dropped relation with an unvalidated endpoint: {src} -> {tgt}"
            ));
            continue;
        }
        if src == tgt || is_disallowed_entity_or_endpoint(&src) || is_disallowed_entity_or_endpoint(&tgt) {
            continue;
        }

        let raw_rel = py_str_or_empty(object.get("relation"));
        let (mut canon_rel, rel_def) = ontology.normalize_relation_type(&raw_rel);
        if rel_def.is_none() && uppercase_unmodeled_rel && canon_rel.is_ascii() {
            canon_rel = canon_rel.to_ascii_uppercase();
        }
        let Some(rdef) = rel_def else {
            warnings.push(format!(
                "Relation '{src} -[{canon_rel}]-> {tgt}' uses unmodeled relation type"
            ));
            if ontology.strict_mode {
                continue;
            }
            push_relation(
                raw,
                src,
                tgt,
                canon_rel,
                &mut norm_relations,
                &mut seen_rel_keys,
            );
            continue;
        };

        let src_type = entity_index
            .get(&src)
            .map(|&idx| norm_entities[idx].entity_type.as_str());
        let tgt_type = entity_index
            .get(&tgt)
            .map(|&idx| norm_entities[idx].entity_type.as_str());
        let domain_bad = !rdef.source_types.is_empty()
            && src_type.is_some_and(|t| !rdef.source_types.iter().any(|expected| expected == t));
        let range_bad = !rdef.target_types.is_empty()
            && tgt_type.is_some_and(|t| !rdef.target_types.iter().any(|expected| expected == t));
        if domain_bad || range_bad {
            let src_type_label = src_type.unwrap_or("None");
            let tgt_type_label = tgt_type.unwrap_or("None");
            warnings.push(format!(
                "Constraint mismatch for '{src}({src_type_label}) -[{canon_rel}]-> {tgt}({tgt_type_label})' (expected {} -> {})",
                py_list_repr(&rdef.source_types),
                py_list_repr(&rdef.target_types)
            ));
            if ontology.strict_mode {
                continue;
            }
        }

        push_relation(
            raw,
            src,
            tgt,
            canon_rel,
            &mut norm_relations,
            &mut seen_rel_keys,
        );
    }

    (norm_entities, norm_relations, warnings)
}

/// Enterprise generic nouns ("系统", "服务", "模型") must not serve as cross-entity aliases either.
fn is_generic_concept_term_alias(a: &str) -> bool {
    crate::ontology::is_generic_concept_term(a)
}

fn push_relation(
    raw: &Value,
    src: String,
    tgt: String,
    canon_rel: String,
    norm_relations: &mut Vec<NormalizedRelation>,
    seen_rel_keys: &mut HashSet<(String, String, String)>,
) {
    let Some(object) = raw.as_object() else {
        return;
    };
    let key = (src.clone(), canon_rel.clone(), tgt.clone());
    if !seen_rel_keys.insert(key) {
        return;
    }
    let conf_raw = object
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite());
    let conf = conf_raw.unwrap_or(0.85).clamp(0.0, 1.0);
    let rounded = (conf * 1000.0).round() / 1000.0;
    norm_relations.push(NormalizedRelation {
        source: src,
        target: tgt,
        relation: canon_rel,
        description: py_str_or_empty(object.get("description"))
            .trim()
            .to_string(),
        confidence: rounded,
    });
}

fn py_list_repr(items: &[String]) -> String {
    if items.is_empty() {
        return "*".to_string();
    }
    let rendered: Vec<String> = items.iter().map(|item| format!("'{item}'")).collect();
    format!("[{}]", rendered.join(", "))
}
