//! Unit-style tests for ontology presets, validation, prompts and persistence
//! (moved out of `src/ontology.rs` so the module stays focused).

use byrag_rag::ontology::{
    get_preset_ontology, list_ontology_presets, load_tenant_ontology_from, parse_json_object,
    save_tenant_ontology_to, Ontology,
};
use serde_json::json;
use std::fs;
use tempfile::TempDir;

fn general_preset() -> Ontology {
    get_preset_ontology("general").unwrap()
}

#[test]
fn presets_match_python_counts_and_versions() {
    let expected = [
        ("general", 7, 10),
        ("enterprise", 7, 7),
        ("literature", 7, 9),
        ("legal_finance", 6, 6),
    ];
    let summaries = list_ontology_presets();
    assert_eq!(summaries.len(), 4);
    for (index, (name, ent_count, rel_count)) in expected.iter().enumerate() {
        assert_eq!(summaries[index]["name"], *name);
        assert_eq!(summaries[index]["version"], "2.0");
        assert_eq!(summaries[index]["entity_type_count"], *ent_count);
        assert_eq!(summaries[index]["relation_type_count"], *rel_count);
        let ont = get_preset_ontology(name).unwrap();
        assert_eq!(&ont.name, name);
        assert_eq!(ont.version, "2.0");
        assert!(!ont.strict_mode);
        assert_eq!(ont.entity_types.len(), *ent_count);
        assert_eq!(ont.relation_types.len(), *rel_count);
        for et in &ont.entity_types {
            assert!(et.color.starts_with('#'));
        }
    }
    assert!(get_preset_ontology("General").is_ok());
    assert_eq!(get_preset_ontology("").unwrap().name, "general");
    let err = get_preset_ontology("nonexistent").unwrap_err();
    assert!(err.contains("Unknown ontology preset 'nonexistent'"));
}

#[test]
fn general_preset_field_details_match_python() {
    let ont = general_preset();
    assert_eq!(
        ont.description,
        "通用知识图谱本体，适用于文档、百科、新闻与综合知识库。"
    );
    assert_eq!(ont.entity_types[0].label, "人物");
    assert_eq!(
        ont.entity_types[0].properties,
        vec!["role", "title", "affiliation"]
    );
    assert_eq!(ont.entity_types[6].properties, Vec::<String>::new());
    let belongs = &ont.relation_types[0];
    assert_eq!(belongs.name, "BELONGS_TO");
    assert_eq!(belongs.source_types, vec!["Person", "Organization", "Work"]);
    assert_eq!(belongs.target_types, vec!["Organization", "Concept"]);
    assert_eq!(belongs.inverse.as_deref(), Some("CONTAINS"));
    assert!(!belongs.symmetric);
    let knows = &ont.relation_types[5];
    assert!(knows.symmetric);
    assert_eq!(knows.inverse.as_deref(), Some("KNOWS"));
    assert_eq!(ont.relation_types[9].name, "RELATED_TO");
    assert!(ont.relation_types[9].source_types.is_empty());
    assert_eq!(ont.to_value()["relation_types"][0]["inverse"], "CONTAINS");
    assert!(ont.to_value()["relation_types"][1]["inverse"].is_null());
}

#[test]
fn from_value_validates_and_applies_defaults() {
    let value = json!({
        "entity_types": [{"name": " Drug ", "aliases": [" 药品 ", ""], "color": "  "} , {"name": "Disease"}],
        "relation_types": [{"name": "TREATS", "aliases": ["主治"], "source_types": ["Drug"], "target_types": ["Disease"]}]
    });
    let ont = Ontology::from_value(&value).unwrap();
    assert_eq!(ont.name, "custom");
    assert_eq!(ont.version, "1.0");
    assert_eq!(ont.description, "");
    assert!(!ont.strict_mode);
    assert_eq!(ont.entity_types[0].name, "Drug");
    assert_eq!(ont.entity_types[0].label, "Drug");
    assert_eq!(ont.entity_types[0].aliases, vec!["药品"]);
    assert_eq!(ont.entity_types[0].color, "#38bdf8");
    assert!(!ont.relation_types[0].symmetric);
    assert_eq!(ont.relation_types[0].inverse, None);

    for bad in [
        json!({"entity_types": [], "relation_types": []}),
        json!({"entity_types": [{"name": "A"}]}),
        json!({"entity_types": [{"name": ""}], "relation_types": [{"name": "R"}]}),
        json!({"entity_types": [{"name": "A"}], "relation_types": [{"name": " "}]}),
    ] {
        assert!(Ontology::from_value(&bad).is_err(), "{bad} must fail");
    }
    let rendered = ont.to_value();
    let keys: Vec<&String> = rendered.as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        vec![
            "name",
            "version",
            "description",
            "strict_mode",
            "entity_types",
            "relation_types"
        ]
    );
}

#[test]
fn normalization_maps_labels_aliases_and_colors() {
    let ont = get_preset_ontology("literature").unwrap();
    assert_eq!(
        ont.normalize_entity_type("人物"),
        ("Character".to_string(), true)
    );
    assert_eq!(
        ont.normalize_entity_type("角色"),
        ("Character".to_string(), true)
    );
    assert_eq!(
        ont.normalize_entity_type(""),
        ("Character".to_string(), false)
    );
    assert_eq!(
        ont.normalize_entity_type("Unknown"),
        ("Unknown".to_string(), false)
    );
    assert_eq!(
        ont.normalize_relation_type("情人"),
        ("SPOUSE_OR_LOVER".to_string(), ont.relation_types.get(1))
    );
    assert_eq!(
        ont.normalize_relation_type("  "),
        ("RELATED_TO".to_string(), None)
    );
    assert_eq!(ont.normalize_relation_type("custom_rel").0, "custom_rel");
    let colors = ont.get_entity_color_map();
    assert_eq!(colors["Character"], "#38bdf8");
    assert_eq!(colors["人物"], "#38bdf8");
    assert_eq!(colors["Place"], "#34d399");
    assert_eq!(colors["地点"], "#34d399");
}

#[test]
fn extraction_prompt_matches_python_structure() {
    let ont = get_preset_ontology("literature").unwrap();
    let prompt = ont.build_extraction_prompt("田小娥和黑娃");
    assert!(prompt.starts_with(
        "你是一个遵循严格知识图谱本体（Ontology: literature v2.0）的信息抽取专家。\n"
    ));
    assert!(prompt.contains("## 实体类型定义 (Entity Types)\n- Character (人物): 小说角色或历史人物；建议属性: nickname, identity, fate"));
    assert!(prompt.contains(
        "- FAMILY_OF (亲属): 父子、兄弟、母女等血缘/宗族亲属关系 [约束: Character -> Character]"
    ));
    assert!(prompt.contains("- RELATED_TO (相关): 其他叙事关联\n"));
    assert!(prompt.contains(
        "## 待抽取文本\n田小娥和黑娃\n\n## 输出要求（仅返回合法 JSON）\n{\n  \"entities\": ["
    ));
    assert!(prompt.contains("\"attributes\": {\"属性名\": \"属性值\"}"));
    assert!(prompt.contains("严禁**将代词") || prompt.contains("严禁将代词"));
    assert!(prompt.ends_with("5. 单个文本块聚焦最核心的 12~20 个重要实体和 15~30 条高价值关系，宁缺毋滥。"));
}

#[test]
fn literature_normalization_aliases_and_constraints() {
    let mut ont = get_preset_ontology("literature").unwrap();
    let raw_entities = vec![
        json!({"name": "田小娥", "type": "人物", "aliases": ["小娥"], "attributes": {"fate": "悲剧"}}),
        json!({"name": "黑娃", "type": "角色", "aliases": ["鹿兆谦"]}),
        json!({"name": "白鹿村", "type": "地点"}),
    ];
    let raw_relations = vec![
        json!({"source": "小娥", "target": "黑娃", "relation": "情人", "confidence": 0.95}),
        json!({"source": "白鹿村", "target": "黑娃", "relation": "SPOUSE_OR_LOVER", "confidence": 0.5}),
    ];
    let (ents, rels, warnings) = ont.validate_and_normalize(&raw_entities, &raw_relations);
    assert_eq!(ents.len(), 3);
    assert_eq!(ents[0].entity_type, "Character");
    assert_eq!(ents[2].entity_type, "Place");
    assert_eq!(rels[0].source, "田小娥");
    assert_eq!(rels[0].relation, "SPOUSE_OR_LOVER");
    assert_eq!(rels[0].confidence, 0.95);
    assert!(warnings.iter().any(|w| w.contains("Constraint mismatch")));

    ont.strict_mode = true;
    let (_, strict_rels, _) = ont.validate_and_normalize(&raw_entities, &raw_relations);
    assert_eq!(strict_rels.len(), 1);
    assert_eq!(strict_rels[0].source, "田小娥");
}

#[test]
fn normalization_dedupes_merges_and_clamps() {
    let mut ont = get_preset_ontology("general").unwrap();
    ont.strict_mode = true;
    let raw_entities = vec![
        json!({"name": "Alice", "type": "人物", "aliases": ["Ally", "Alice"], "description": "", "attributes": {"role": "lead"}}),
        json!({"name": "Alice", "type": "Person", "description": "Engineer", "aliases": ["Al", "老汉"], "attributes": {"team": "R&D", "empty": " "}}),
        json!({"name": "Acme", "type": "Organization"}),
        json!({"name": "Mystery", "type": "AlienType"}),
    ];
    let raw_relations = vec![
        json!({"source": "Ally", "target": "Acme", "relation": "就职于", "confidence": 5.0}),
        json!({"source": "Alice", "target": "Acme", "relation": "BELONGS_TO", "confidence": 0.5}),
        json!({"source": "Alice", "target": "Alice", "relation": "KNOWS"}),
        json!({"source": "Alice", "target": "Acme", "relation": "FOOBAR_REL", "confidence": -2}),
    ];
    let (ents, rels, warnings) = ont.validate_and_normalize(&raw_entities, &raw_relations);
    assert_eq!(ents.len(), 2, "1-char/Mystery dropped in strict mode, Alice + Acme kept");
    assert_eq!(ents[0].description, "Engineer");
    assert_eq!(ents[0].aliases, vec!["Ally", "Al"], "generic role aliases and 1-char aliases filtered");
    assert!(warnings.iter().any(|w| w.contains("unvalidated endpoint") || w.contains("FOOBAR_REL")));
    assert_eq!(ents[0].attributes["role"], "lead");
    assert_eq!(ents[0].attributes["team"], "R&D");
    assert!(ents[0].attributes.get("empty").is_none());
    assert!(rels
        .iter()
        .any(|r| r.relation == "BELONGS_TO" && r.confidence == 1.0));
    assert_eq!(rels.len(), 1, "strict mode drops unmodeled FOOBAR_REL");
    assert!(warnings
        .iter()
        .any(|w| w.contains("unmodeled type 'AlienType'")));
    assert!(warnings
        .iter()
        .any(|w| w.contains("unmodeled relation type")));

    let (ents_strict, _, _) = ont.validate_and_normalize(&raw_entities, &[]);
    assert_eq!(
        ents_strict.len(),
        2,
        "strict mode drops unmodeled entity types"
    );
    assert!(!ents_strict.is_empty());
    assert!(warnings.len() >= 2, "{warnings:?}");
    assert!(ont.strict_mode);
    let mut non_strict = ont.clone();
    non_strict.strict_mode = false;
    let (relaxed_ents, relaxed_rels, non_strict_warnings) =
        non_strict.validate_and_normalize(&raw_entities, &raw_relations);
    assert_eq!(relaxed_ents.len(), 3);
    assert!(relaxed_rels
        .iter()
        .any(|r| r.relation == "FOOBAR_REL" && r.confidence == 0.0));
    assert!(non_strict_warnings
        .iter()
        .any(|w| w.contains("unmodeled relation type")));
    let with_custom_rel =
        vec![json!({"source": "Alice", "target": "Acme", "relation": "weird_custom"})];
    let (_, _, custom_warnings) =
        non_strict.validate_and_normalize(&raw_entities, &with_custom_rel);
    assert!(custom_warnings
        .iter()
        .any(|w| w.contains("unmodeled relation type")));
}

#[test]
fn canonical_build_mode_uppercases_unmodeled_ascii() {
    let ont = general_preset();
    let (_, rels, _) = ont.validate_and_normalize_canonical_rels(
        &[],
        &[json!({"source": "Alice", "target": "Acme", "relation": "works_at"})],
    );
    assert_eq!(rels[0].relation, "WORKS_AT");
    let (_, pure, _) = ont.validate_and_normalize(
        &[],
        &[json!({"source": "Alice", "target": "Acme", "relation": "works_at"})],
    );
    assert_eq!(
        pure[0].relation, "works_at",
        "pure normalize keeps Python behavior"
    );
}

#[test]
fn persistence_is_atomic_isolated_and_traversal_safe() {
    let dir = TempDir::new().unwrap();
    let root = dir.path();
    assert_eq!(load_tenant_ontology_from(root, "tenant_a").name, "general");
    let lit = get_preset_ontology("literature").unwrap();
    save_tenant_ontology_to(root, "tenant_a", &lit).unwrap();
    assert_eq!(
        load_tenant_ontology_from(root, "tenant_a").name,
        "literature"
    );
    assert_eq!(load_tenant_ontology_from(root, "tenant_b").name, "general");
    let written = fs::read_to_string(root.join("tenant_a").join("ontology.json")).unwrap();
    assert!(written.contains("田小娥") || written.contains("人物"));
    let tmp_leftovers: Vec<_> = fs::read_dir(root.join("tenant_a"))
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_name().to_string_lossy().starts_with(".tmp_"))
        .collect();
    assert!(tmp_leftovers.is_empty(), "no temp files left behind");

    fs::write(root.join("tenant_a").join("ontology.json"), "{ corrupt").unwrap();
    assert_eq!(load_tenant_ontology_from(root, "tenant_a").name, "general");

    assert!(save_tenant_ontology_to(root, "../evil", &lit).is_err());
    assert!(save_tenant_ontology_to(root, "a/b", &lit).is_err());
    assert_eq!(load_tenant_ontology_from(root, "../evil").name, "general");
    assert!(!root.parent().unwrap().join("evil").exists());
}

#[test]
fn suggest_prompt_truncates_snippet_to_6000_chars() {
    let long = "汉".repeat(7000);
    let prompt = Ontology::suggest_prompt(&long, "医学");
    assert!(prompt.contains("领域提示：医学\n\n样本文本：\n"));
    assert_eq!(prompt.matches('汉').count(), 6000);
    let no_hint = Ontology::suggest_prompt("short sample", "");
    assert!(no_hint.contains("Schema）。\n\n样本文本：\nshort sample"));
}

#[test]
fn parse_json_object_strips_fences() {
    let value = parse_json_object("```json\n{\"name\": \"x\"}\n```").unwrap();
    assert_eq!(value["name"], "x");
    assert!(parse_json_object("not json").is_err());
}
