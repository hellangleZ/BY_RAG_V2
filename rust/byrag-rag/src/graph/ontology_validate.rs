//! Entity & relation validation and normalization against an [`Ontology`].
//!
//! Exact port of `ontology.py` `Ontology.validate_and_normalize` with stable
//! insertion-order output (`Vec` + `HashMap` index maps, no `HashMap` iteration order).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::ontology::{NormalizedEntity, NormalizedRelation, Ontology};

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
    let mut alias_to_canonical: HashMap<String, String> = HashMap::new();

    for raw in raw_entities {
        let Some(object) = raw.as_object() else {
            continue;
        };
        let name = py_str_or_empty(object.get("name")).trim().to_string();
        if name.is_empty() {
            continue;
        }
        let raw_type = py_str_or_empty(object.get("type"));
        let (canon_type, matched) = ontology.normalize_entity_type(&raw_type);
        if !matched {
            warnings.push(format!(
                "Entity '{name}' uses unmodeled type '{canon_type}'"
            ));
            if ontology.strict_mode {
                continue;
            }
        }

        let desc = py_str_or_empty(object.get("description"))
            .trim()
            .to_string();
        let mut aliases: Vec<String> = Vec::new();
        if let Some(list) = object.get("aliases").and_then(Value::as_array) {
            for item in list {
                let a_str = py_str(item).trim().to_string();
                if !a_str.is_empty() && a_str != name && !aliases.contains(&a_str) {
                    aliases.push(a_str);
                }
            }
        }
        let mut attrs: Map<String, Value> = Map::new();
        if let Some(raw_attrs) = object.get("attributes").and_then(Value::as_object) {
            for (k, v) in raw_attrs {
                let k_s = k.trim();
                if !k_s.is_empty() && !v.is_null() {
                    let rendered = py_str(v).trim().to_string();
                    if !rendered.is_empty() {
                        attrs.insert(k_s.to_string(), Value::String(rendered));
                    }
                }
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
            alias_to_canonical
                .entry(a.to_lowercase())
                .or_insert_with(|| name.clone());
        }
    }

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
        let src = alias_to_canonical
            .get(&src_raw.to_lowercase())
            .cloned()
            .unwrap_or(src_raw);
        let tgt = alias_to_canonical
            .get(&tgt_raw.to_lowercase())
            .cloned()
            .unwrap_or(tgt_raw);
        if src == tgt {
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
