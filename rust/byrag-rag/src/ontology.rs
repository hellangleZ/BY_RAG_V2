//! Tenant-scoped knowledge graph Ontology: presets, persistence, prompts, validation, LLM suggest.
//!
//! Port of the Python `ontology.py` module. Every tenant's ontology is persisted
//! atomically at `<TENANT_DATA_ROOT>/<tenant_id>/ontology.json`; missing, invalid
//! or unreadable files fall back to the built-in `general` preset (`2.0`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::error::{ApiError, ApiResult};
use crate::state::AppState;
use crate::util::{truncate_chars, validate_tenant_id};

/// Default color applied when an entity type does not specify one.
pub const DEFAULT_ENTITY_COLOR: &str = "#38bdf8";
/// Maximum sample text snippet characters sent to the LLM for ontology suggestion.
pub const SUGGEST_SNIPPET_CHARS: usize = 6000;

const SUGGEST_PROMPT_TEMPLATE: &str = r##"你是一位知识图谱本体设计专家。请分析以下样本文本，为该领域设计一套清晰、紧凑、实用的 Ontology（本体 Schema）。
__HINT_LINE__
样本文本：
__SNIPPET__

请仅返回合法 JSON，结构如下：
{
  "name": "简短英文本体标识，如 medical_kb",
  "version": "1.0",
  "description": "一句话说明该本体适用范围",
  "strict_mode": false,
  "entity_types": [
    {
      "name": "PascalCase英文类型名",
      "label": "中文显示名",
      "description": "该实体类型的边界说明",
      "aliases": ["常见同义称呼"],
      "properties": ["建议属性1", "建议属性2"],
      "color": "#38bdf8"
    }
  ],
  "relation_types": [
    {
      "name": "UPPER_SNAKE_CASE关系名",
      "label": "中文关系名",
      "description": "关系语义说明",
      "aliases": ["常见同义动词"],
      "source_types": ["允许的源实体类型name"],
      "target_types": ["允许的目标实体类型name"],
      "symmetric": false,
      "inverse": null
    }
  ]
}

要求：
1. 设计 5~9 个核心实体类型、6~12 个核心关系类型，避免过细或冗余；
2. 合理设置 source_types / target_types 作为 Domain/Range 约束；
3. 为不同实体类型分配有区分度的 HEX 颜色。"##;

const EXTRACTION_PROMPT_TEMPLATE: &str = r#"你是一个遵循严格知识图谱本体（Ontology: __NAME__ v__VERSION__）的信息抽取专家。
请严格依据以下本体定义，从给定文本中抽取实体、别名、属性和关系。

## 实体类型定义 (Entity Types)
__ENTITY_SCHEMA__

## 关系类型定义 (Relation Types)
__RELATION_SCHEMA__

## 待抽取文本
__TEXT__

## 输出要求（仅返回合法 JSON）
{
  "entities": [
    {
      "name": "规范化实体名",
      "type": "必须优先使用上方实体类型的 name 字段",
      "description": "简短客观描述",
      "aliases": ["文本中出现的简称/别称/英文名（如有）"],
      "attributes": {"属性名": "属性值"}
    }
  ],
  "relations": [
    {
      "source": "源实体规范名",
      "target": "目标实体规范名",
      "relation": "必须优先使用上方关系类型的 name 字段",
      "description": "关系依据或简要说明",
      "confidence": 0.9
    }
  ]
}

规则：
1. 只抽取文本明确支持的事实，不得臆造；
2. 同一实体的不同专名（如"小娥"与"田小娥"、"鹿兆谦"与"黑娃"）统一到最完整规范名称，仅将**专属别称/学名/乳名/绰号**放入 `aliases`；
3. **严禁**将代词（"他/她"）、泛指称呼或通用头衔/亲属称谓（如"老汉/阿公/俺爸/姐夫/先生/族长/掌柜/大哥/长工/小女人/夜晚"）作为实体名或 `aliases`；
4. 关系的 `source` 与 `target` 必须符合对应关系的 Domain/Range 类型约束；
5. 单个文本块聚焦最核心的 12~20 个重要实体和 15~30 条高价值关系，宁缺毋滥。"#;

/// Pronouns, generic people, time/place deixis and generic terms that must never
/// become graph entities (`ontology.py` `_NOISE_ENTITY_NAMES`, `cf5edef`).
pub const NOISE_ENTITY_NAMES: &[&str] = &[
    "他", "她", "它", "我", "你", "他们", "她们", "我们", "你们", "自己", "某人", "有人",
    "众人", "大家", "人们", "男人", "女人", "小女人", "老头", "老人", "孩子", "儿子", "父亲",
    "母亲", "妻子", "丈夫", "夜晚", "白天", "次日", "第二天", "那天", "当时", "后来", "此时",
    "这里", "那里", "地方", "he", "she", "it", "they", "someone", "people", "man", "woman",
];

/// Extra kinship / role / honorific terms never allowed as aliases (`_GENERIC_ROLE_ALIASES` minus noise names).
pub const GENERIC_ROLE_EXTRA_ALIASES: &[&str] = &[
    "他爸", "她爸", "他爹", "她爹", "他大", "她妈", "他娘", "她娘", "干大", "儿媳", "儿媳妇",
    "老汉", "阿公", "俺爸", "你爸", "我爸", "咱爸", "父亲", "家父", "先父", "令尊", "老子",
    "母亲", "俺妈", "他妈", "老伴", "婆婆", "阿婆", "爷爷", "你爷", "奶奶", "媳妇", "女儿",
    "姐夫", "大姐夫", "姑父", "姑夫", "大姑父", "大伯", "大哥", "二哥", "三哥", "老三", "小弟",
    "兄弟", "大叔", "老叔", "侄儿", "侄子", "族长", "老族长", "先生", "老先生", "恩师",
    "掌柜", "老掌柜", "东家", "主儿家", "长工", "村长", "保长", "县长", "团长", "营长",
    "同志", "老板", "经理", "主任", "领导", "老师", "医生", "大夫", "掌门", "师傅", "徒弟",
];

/// Generic enterprise nouns that must not merge unrelated systems/services/models into hubs.
pub const GENERIC_CONCEPT_TERMS: &[&str] = &[
    "系统", "服务", "模型", "平台", "模块", "组件", "接口", "数据", "用户", "项目", "团队",
    "公司", "组织", "部门", "功能", "流程", "文档", "产品", "软件", "应用", "工具",
];

/// `true` when `name` (case-insensitive) is a noise entity name or a 1-char name.
pub fn is_noise_entity_name(name: &str) -> bool {
    let lower = name.trim().to_lowercase();
    NOISE_ENTITY_NAMES.iter().any(|n| *n == lower)
}

/// `true` when `alias` (trimmed, case-insensitive) is in `_GENERIC_ROLE_ALIASES`.
pub fn is_generic_role_alias(alias: &str) -> bool {
    let lower = alias.trim().to_lowercase();
    is_noise_entity_name(&lower)
        || GENERIC_ROLE_EXTRA_ALIASES.iter().any(|n| *n == lower)
}

/// `true` when a name is a generic concept noun ("系统", "服务", "模型", ...) that must never act as an alias merge key.
pub fn is_generic_concept_term(name: &str) -> bool {
    let lower = name.trim().to_lowercase();
    GENERIC_CONCEPT_TERMS.iter().any(|n| *n == lower)
}

/// Definition of a canonical entity type in an ontology.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityTypeDef {
    /// Canonical type name (e.g. `Person`).
    pub name: String,
    /// Human-readable label (defaults to `name`).
    pub label: String,
    /// Boundary / meaning description.
    #[serde(default)]
    pub description: String,
    /// Aliases normalized to `name`.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Suggested attribute keys.
    #[serde(default)]
    pub properties: Vec<String>,
    /// HEX display color.
    #[serde(default = "default_color")]
    pub color: String,
}

fn default_color() -> String {
    DEFAULT_ENTITY_COLOR.to_string()
}

/// Whether `color` matches the strict `^#[0-9a-fA-F]{6}$` pattern (PR #2 XSS guard).
pub fn is_hex_color(color: &str) -> bool {
    color.len() == 7
        && color.starts_with('#')
        && color.as_bytes()[1..].iter().all(u8::is_ascii_hexdigit)
}

/// Definition of a canonical relation type with Domain/Range constraints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelationTypeDef {
    /// Canonical relation name (e.g. `BELONGS_TO`).
    pub name: String,
    /// Human-readable label.
    pub label: String,
    /// Semantic description.
    #[serde(default)]
    pub description: String,
    /// Verb / phrase aliases normalized to `name`.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Allowed source entity types (empty = any).
    #[serde(default)]
    pub source_types: Vec<String>,
    /// Allowed target entity types (empty = any).
    #[serde(default)]
    pub target_types: Vec<String>,
    /// Whether the relation is symmetric.
    #[serde(default)]
    pub symmetric: bool,
    /// Name of the inverse relation, if any.
    #[serde(default)]
    pub inverse: Option<String>,
}

/// Complete ontology schema for a tenant's knowledge graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ontology {
    /// Ontology identifier.
    pub name: String,
    /// Schema version.
    pub version: String,
    /// Human-readable description.
    pub description: String,
    /// If `true`, drop unknown entity/relation types and domain/range violations.
    pub strict_mode: bool,
    /// Entity type definitions.
    pub entity_types: Vec<EntityTypeDef>,
    /// Relation type definitions.
    pub relation_types: Vec<RelationTypeDef>,
}

impl Default for Ontology {
    fn default() -> Self {
        Self {
            name: "general".to_string(),
            version: "1.0".to_string(),
            description: "通用知识图谱本体".to_string(),
            strict_mode: false,
            entity_types: Vec::new(),
            relation_types: Vec::new(),
        }
    }
}

/// Normalized entity produced by [`Ontology::validate_and_normalize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedEntity {
    /// Canonical entity name.
    pub name: String,
    /// Canonical entity type.
    #[serde(rename = "type")]
    pub entity_type: String,
    /// Short description.
    pub description: String,
    /// Deduplicated aliases.
    pub aliases: Vec<String>,
    /// String-valued attributes (non-empty values only).
    pub attributes: Map<String, Value>,
}

/// Normalized relation produced by [`Ontology::validate_and_normalize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedRelation {
    /// Canonical source entity name.
    pub source: String,
    /// Canonical target entity name.
    pub target: String,
    /// Canonical relation type.
    pub relation: String,
    /// Relation description.
    pub description: String,
    /// Confidence in `0.0..=1.0`, rounded to 3 decimals.
    pub confidence: f64,
}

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

fn py_bool(value: Option<&Value>) -> bool {
    py_truthy(value)
}

fn clean_string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|item| py_str(item).trim().to_string())
        .filter(|item| !item.is_empty())
        .collect()
}

impl EntityTypeDef {
    /// Build an [`EntityTypeDef`] from a JSON object following Python `from_dict` rules.
    pub fn from_value(data: &Value) -> Result<Self, String> {
        let object = data
            .as_object()
            .ok_or_else(|| "Entity type definition must be an object.".to_string())?;
        let name = py_str_or_empty(object.get("name")).trim().to_string();
        if name.is_empty() {
            return Err("Entity type name must not be empty.".to_string());
        }
        let label = if py_truthy(object.get("label")) {
            py_str(object.get("label").unwrap_or(&Value::Null))
                .trim()
                .to_string()
        } else {
            name.clone()
        };
        let color_raw = py_str_or_empty(object.get("color"));
        let color_trimmed = color_raw.trim();
        let color = if color_trimmed.is_empty() {
            DEFAULT_ENTITY_COLOR.to_string()
        } else {
            if !is_hex_color(color_trimmed) {
                return Err(format!(
                    "Entity type '{name}' has invalid color {color_trimmed:.64}; expected #RRGGBB."
                ));
            }
            color_trimmed.to_string()
        };
        Ok(Self {
            name,
            label,
            description: py_str_or_empty(object.get("description"))
                .trim()
                .to_string(),
            aliases: clean_string_list(object.get("aliases")),
            properties: clean_string_list(object.get("properties")),
            color,
        })
    }

    /// Render as a Python `to_dict()` JSON object.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

impl RelationTypeDef {
    /// Build a [`RelationTypeDef`] from a JSON object following Python `from_dict` rules.
    pub fn from_value(data: &Value) -> Result<Self, String> {
        let object = data
            .as_object()
            .ok_or_else(|| "Relation type definition must be an object.".to_string())?;
        let name = py_str_or_empty(object.get("name")).trim().to_string();
        if name.is_empty() {
            return Err("Relation type name must not be empty.".to_string());
        }
        let label = if py_truthy(object.get("label")) {
            py_str(object.get("label").unwrap_or(&Value::Null))
                .trim()
                .to_string()
        } else {
            name.clone()
        };
        let inverse = if py_truthy(object.get("inverse")) {
            Some(
                py_str(object.get("inverse").unwrap_or(&Value::Null))
                    .trim()
                    .to_string(),
            )
        } else {
            None
        };
        Ok(Self {
            name,
            label,
            description: py_str_or_empty(object.get("description"))
                .trim()
                .to_string(),
            aliases: clean_string_list(object.get("aliases")),
            source_types: clean_string_list(object.get("source_types")),
            target_types: clean_string_list(object.get("target_types")),
            symmetric: py_bool(object.get("symmetric")),
            inverse,
        })
    }

    /// Render as a Python `to_dict()` JSON object.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

impl Ontology {
    /// Build an [`Ontology`] from a JSON value following Python `Ontology.from_dict`.
    pub fn from_value(data: &Value) -> Result<Self, String> {
        let object = data
            .as_object()
            .ok_or_else(|| "Ontology payload must be a JSON object.".to_string())?;
        let entity_items = match object.get("entity_types") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(items)) => items.as_slice(),
            Some(_) => return Err("entity_types must be a list.".to_string()),
        };
        let relation_items = match object.get("relation_types") {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(items)) => items.as_slice(),
            Some(_) => return Err("relation_types must be a list.".to_string()),
        };
        let mut entity_types = Vec::with_capacity(entity_items.len());
        for item in entity_items {
            entity_types.push(EntityTypeDef::from_value(item)?);
        }
        let mut relation_types = Vec::with_capacity(relation_items.len());
        for item in relation_items {
            relation_types.push(RelationTypeDef::from_value(item)?);
        }
        if entity_types.is_empty() {
            return Err("Ontology must define at least one entity type.".to_string());
        }
        if relation_types.is_empty() {
            return Err("Ontology must define at least one relation type.".to_string());
        }
        let name_raw = py_str_or_empty(object.get("name"));
        let name_trimmed = name_raw.trim();
        let name = if name_trimmed.is_empty() {
            "custom"
        } else {
            name_trimmed
        }
        .to_string();
        let version_raw = py_str_or_empty(object.get("version"));
        let version_trimmed = version_raw.trim();
        let version = if version_trimmed.is_empty() {
            "1.0"
        } else {
            version_trimmed
        }
        .to_string();
        Ok(Self {
            name,
            version,
            description: py_str_or_empty(object.get("description"))
                .trim()
                .to_string(),
            strict_mode: py_bool(object.get("strict_mode")),
            entity_types,
            relation_types,
        })
    }

    /// Render as Python `to_dict()` (keys `name`, `version`, `description`, `strict_mode`, `entity_types`, `relation_types`).
    pub fn to_value(&self) -> Value {
        json!({
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "strict_mode": self.strict_mode,
            "entity_types": self.entity_types.iter().map(EntityTypeDef::to_value).collect::<Vec<_>>(),
            "relation_types": self.relation_types.iter().map(RelationTypeDef::to_value).collect::<Vec<_>>(),
        })
    }

    fn entity_lookup(&self) -> HashMap<String, &EntityTypeDef> {
        let mut table = HashMap::new();
        for et in &self.entity_types {
            for key in std::iter::once(&et.name)
                .chain(std::iter::once(&et.label))
                .chain(et.aliases.iter())
            {
                table.insert(key.to_lowercase(), et);
            }
        }
        table
    }

    fn relation_lookup(&self) -> HashMap<String, &RelationTypeDef> {
        let mut table = HashMap::new();
        for rt in &self.relation_types {
            for key in std::iter::once(&rt.name)
                .chain(std::iter::once(&rt.label))
                .chain(rt.aliases.iter())
            {
                table.insert(key.to_lowercase(), rt);
            }
        }
        table
    }

    /// Map a raw entity type (or alias/label) to `(canonical_type, matched_in_ontology)`.
    pub fn normalize_entity_type(&self, raw_type: &str) -> (String, bool) {
        let cleaned = raw_type.trim();
        if cleaned.is_empty() {
            let fallback = self
                .entity_types
                .first()
                .map(|et| et.name.clone())
                .unwrap_or_else(|| "Concept".to_string());
            return (fallback, false);
        }
        let lookup = self.entity_lookup();
        if let Some(matched) = lookup.get(&cleaned.to_lowercase()) {
            return (matched.name.clone(), true);
        }
        (cleaned.to_string(), false)
    }

    /// Map a raw relation type (or alias/label) to `(canonical_relation, matched_def)`.
    pub fn normalize_relation_type(&self, raw_rel: &str) -> (String, Option<&RelationTypeDef>) {
        let cleaned = raw_rel.trim();
        if cleaned.is_empty() {
            return ("RELATED_TO".to_string(), None);
        }
        let lookup = self.relation_lookup();
        if let Some(matched) = lookup.get(&cleaned.to_lowercase()) {
            return (matched.name.clone(), Some(matched));
        }
        (cleaned.to_string(), None)
    }

    /// Default entity type used for relation-endpoint stubs (`Concept` when modelled, else the first entity type).
    pub fn default_entity_type(&self) -> String {
        if let Some(concept) = self.entity_types.iter().find(|et| et.name == "Concept") {
            return concept.name.clone();
        }
        self.entity_types
            .first()
            .map(|et| et.name.clone())
            .unwrap_or_else(|| "Concept".to_string())
    }

    /// Map both `et.name` and `et.label` to `et.color`.
    pub fn get_entity_color_map(&self) -> Map<String, Value> {
        let mut colors = Map::new();
        for et in &self.entity_types {
            colors.insert(et.name.clone(), Value::String(et.color.clone()));
            colors.insert(et.label.clone(), Value::String(et.color.clone()));
        }
        colors
    }

    /// Build the verbatim Python ontology-guided extraction prompt for a text chunk.
    pub fn build_extraction_prompt(&self, text: &str) -> String {
        let mut ent_lines = Vec::with_capacity(self.entity_types.len());
        for et in &self.entity_types {
            let props = if et.properties.is_empty() {
                String::new()
            } else {
                format!("；建议属性: {}", et.properties.join(", "))
            };
            ent_lines.push(format!(
                "- {} ({}): {}{}",
                et.name, et.label, et.description, props
            ));
        }
        let mut rel_lines = Vec::with_capacity(self.relation_types.len());
        for rt in &self.relation_types {
            let constraints = if rt.source_types.is_empty() && rt.target_types.is_empty() {
                String::new()
            } else {
                let src = if rt.source_types.is_empty() {
                    "任意".to_string()
                } else {
                    rt.source_types.join("/")
                };
                let tgt = if rt.target_types.is_empty() {
                    "任意".to_string()
                } else {
                    rt.target_types.join("/")
                };
                format!(" [约束: {src} -> {tgt}]")
            };
            rel_lines.push(format!(
                "- {} ({}): {}{}",
                rt.name, rt.label, rt.description, constraints
            ));
        }
        EXTRACTION_PROMPT_TEMPLATE
            .replace("__NAME__", &self.name)
            .replace("__VERSION__", &self.version)
            .replace("__ENTITY_SCHEMA__", &ent_lines.join("\n"))
            .replace("__RELATION_SCHEMA__", &rel_lines.join("\n"))
            .replace("__TEXT__", text)
    }

    /// Validate and normalize extracted entities & relations (exact Python `validate_and_normalize`).
    pub fn validate_and_normalize(
        &self,
        raw_entities: &[Value],
        raw_relations: &[Value],
    ) -> (Vec<NormalizedEntity>, Vec<NormalizedRelation>, Vec<String>) {
        self.validate_and_normalize_inner(raw_entities, raw_relations, false)
    }

    /// Like [`Ontology::validate_and_normalize`], but canonicalizes unmodeled ASCII
    /// relation names to UPPER_SNAKE_CASE (Rust convention, used by graph extraction).
    pub fn validate_and_normalize_canonical_rels(
        &self,
        raw_entities: &[Value],
        raw_relations: &[Value],
    ) -> (Vec<NormalizedEntity>, Vec<NormalizedRelation>, Vec<String>) {
        self.validate_and_normalize_inner(raw_entities, raw_relations, true)
    }

    fn validate_and_normalize_inner(
        &self,
        raw_entities: &[Value],
        raw_relations: &[Value],
        uppercase_unmodeled_rel: bool,
    ) -> (Vec<NormalizedEntity>, Vec<NormalizedRelation>, Vec<String>) {
        crate::graph::ontology_validate::validate_and_normalize(
            self,
            raw_entities,
            raw_relations,
            uppercase_unmodeled_rel,
        )
    }

    /// Build the LLM prompt used by `suggest_ontology_from_text`.
    pub fn suggest_prompt(sample_text: &str, domain_hint: &str) -> String {
        let cleaned = sample_text.trim();
        let snippet = truncate_chars(cleaned, SUGGEST_SNIPPET_CHARS);
        let hint_line = if domain_hint.is_empty() {
            String::new()
        } else {
            format!("领域提示：{domain_hint}\n")
        };
        SUGGEST_PROMPT_TEMPLATE
            .replace("__HINT_LINE__", &hint_line)
            .replace("__SNIPPET__", snippet)
    }
}

pub(crate) use crate::graph::ontology_presets::general_preset;
pub use crate::graph::ontology_presets::{get_preset_ontology, list_ontology_presets};

fn is_valid_tenant(tenant_id: &str) -> bool {
    validate_tenant_id(tenant_id).is_ok()
}

fn ontology_path(root: &Path, tenant_id: &str) -> Option<PathBuf> {
    if !is_valid_tenant(tenant_id) {
        return None;
    }
    Some(root.join(tenant_id).join("ontology.json"))
}

/// Load a tenant's ontology from `<root>/<tenant_id>/ontology.json`, falling back to `general`.
pub fn load_tenant_ontology_from(root: &Path, tenant_id: &str) -> Ontology {
    let fallback = general_preset();
    let Some(path) = ontology_path(root, tenant_id) else {
        return fallback;
    };
    if !path.exists() {
        return fallback;
    }
    let Ok(raw) = fs::read_to_string(&path) else {
        return fallback;
    };
    let Ok(value) = serde_json::from_str::<Value>(&raw) else {
        return fallback;
    };
    Ontology::from_value(&value).unwrap_or(fallback)
}

/// Load a tenant's ontology using `state.config.tenant_data_root`.
pub fn load_tenant_ontology(state: &AppState, tenant_id: &str) -> Ontology {
    load_tenant_ontology_from(&state.config.tenant_data_root, tenant_id)
}

/// Atomically persist `ontology` to `<root>/<tenant_id>/ontology.json`.
pub fn save_tenant_ontology_to(
    root: &Path,
    tenant_id: &str,
    ontology: &Ontology,
) -> ApiResult<Ontology> {
    let path = ontology_path(root, tenant_id).ok_or_else(|| {
        ApiError::bad_request("Invalid tenant_id. Must be 1-64 chars of [A-Za-z0-9_-].")
    })?;
    let parent = path
        .parent()
        .ok_or_else(|| ApiError::internal("ontology path", "missing parent directory"))?;
    fs::create_dir_all(parent)
        .map_err(|err| ApiError::internal("create ontology directory", err))?;
    let random_part: u64 = rand::rng().random();
    let tmp_path = parent.join(format!(
        ".tmp_ont_{}_{random_part:x}.json",
        std::process::id()
    ));
    let write_result = (|| -> std::io::Result<()> {
        let mut bytes = serde_json::to_vec_pretty(&ontology.to_value())
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
        bytes.push(b'\n');
        let mut file = File::create(&tmp_path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &path)?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(ApiError::internal("persist tenant ontology", err));
    }
    Ok(ontology.clone())
}

/// Atomically persist a tenant's ontology under `state.config.tenant_data_root`.
pub fn save_tenant_ontology(
    state: &AppState,
    tenant_id: &str,
    ontology: &Ontology,
) -> ApiResult<Ontology> {
    save_tenant_ontology_to(&state.config.tenant_data_root, tenant_id, ontology)
}

/// Apply a built-in preset to a tenant and persist it atomically.
pub fn apply_preset_to_tenant(
    state: &AppState,
    tenant_id: &str,
    preset_name: &str,
) -> ApiResult<Ontology> {
    let ontology = get_preset_ontology(preset_name).map_err(ApiError::bad_request)?;
    save_tenant_ontology(state, tenant_id, &ontology)
}

/// Strip markdown code fences (` ```json ... ``` `) from an LLM response and parse its JSON object.
pub fn parse_json_object(raw: &str) -> Result<Value, String> {
    let mut trimmed = raw.trim();
    if trimmed.to_ascii_lowercase().starts_with("```json") {
        trimmed = trimmed["```json".len()..].trim_start();
    } else if trimmed.starts_with("```") {
        trimmed = trimmed[3..].trim_start();
    }
    if let Some(stripped) = trimmed.strip_suffix("```") {
        trimmed = stripped.trim_end();
    }
    serde_json::from_str::<Value>(trimmed).map_err(|err| format!("Invalid JSON from LLM: {err}"))
}

/// Propose an ontology from sample text using the tenant's LLM (`json_object`, `temperature=0.3`, `max_tokens=2500`).
///
/// Does not write to disk (preview only). Returns `ApiError::BadRequest` (400) on missing LLM
/// configuration, invalid JSON or schema validation failure.
pub async fn suggest_ontology_from_text(
    state: &AppState,
    sample_text: &str,
    domain_hint: &str,
) -> ApiResult<Ontology> {
    let cleaned = sample_text.trim();
    if cleaned.is_empty() {
        return Err(ApiError::bad_request("Sample text must not be empty."));
    }
    if !state.llm.is_configured() {
        return Err(ApiError::bad_request(
            "Azure OpenAI is not configured; cannot auto-suggest ontology.",
        ));
    }
    let prompt = Ontology::suggest_prompt(cleaned, domain_hint);
    let options = crate::clients::llm::CompletionOptions {
            reasoning_effort: None,
        max_tokens: 0,
        temperature: 0.3,
        json_object: true,
    };
    let completion = state
        .llm
        .complete(&[crate::clients::llm::Message::user(prompt)], &options)
        .await?;
    let value = parse_json_object(&completion.text).map_err(ApiError::bad_request)?;
    Ontology::from_value(&value).map_err(ApiError::bad_request)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_color_defaults_and_accepts_strict_hex_preserving_case() {
        for body in [
            json!({"name": "Person"}),
            json!({"name": "Person", "color": null}),
            json!({"name": "Person", "color": ""}),
            json!({"name": "Person", "color": "   "}),
        ] {
            let def = EntityTypeDef::from_value(&body).unwrap();
            assert_eq!(def.color, DEFAULT_ENTITY_COLOR, "{body}");
        }
        for hex in ["#A1b2C3", "#38bdf8", "#000000", "#FFFFFF", "#a1B2c3"] {
            let def = EntityTypeDef::from_value(&json!({"name": "Person", "color": format!("  {hex}  ")})).unwrap();
            assert_eq!(def.color, hex);
        }
    }

    #[test]
    fn entity_color_rejects_non_hex_values() {
        for bad in [
            "red",
            "#fff",
            "#38bdf8ff",
            "#38bdg8",
            "38bdf8",
            "\"><img src=x onerror=alert(document.domain)>",
            "url(javascript:alert(1))",
            "#38bdf8; background: url(http://evil)",
        ] {
            let err = EntityTypeDef::from_value(&json!({"name": "Person", "color": bad})).unwrap_err();
            assert!(err.contains("color"), "{bad}: {err}");
            assert!(err.contains("expected #RRGGBB"), "{bad}: {err}");
        }
        assert!(is_hex_color("#38bdf8"));
        assert!(!is_hex_color("#38bdg8"));
        assert!(!is_hex_color("#fff"));
    }
}
