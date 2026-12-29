"""Tenant-scoped Knowledge Graph Ontology management, validation, and presets.

Provides a clean, production-grade schema layer for BY_RAG_V2's Knowledge Graph:
- Entity types with descriptions, aliases (for automatic normalization), color, and expected attributes.
- Relation types with descriptions, aliases, Domain/Range (source_types/target_types) constraints,
  symmetry, and inverse relation metadata.
- Built-in domain presets: ``general``, ``enterprise``, ``literature``, ``legal_finance``.
- Per-tenant JSON persistence under ``tenant_data/<tenant_id>/ontology.json`` with atomic writes.
- Ontology-guided prompt generation, post-extraction normalization & Domain/Range validation,
  and LLM-powered ontology suggestion from sample text.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

from core_logic import get_tenant_paths

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_NOISE_ENTITY_NAMES = {
    "他", "她", "它", "我", "你", "他们", "她们", "我们", "你们", "自己", "某人", "有人",
    "众人", "大家", "人们", "男人", "女人", "小女人", "老头", "老人", "孩子", "儿子", "父亲",
    "母亲", "妻子", "丈夫", "夜晚", "白天", "次日", "第二天", "那天", "当时", "后来", "此时",
    "这里", "那里", "地方", "he", "she", "it", "they", "someone", "people", "man", "woman",
}

# Generic kinship / role / honorific terms that must NEVER be stored as entity aliases
# (otherwise unrelated people sharing "老汉" / "阿公" / "俺爸" falsely collide in dedup).
_GENERIC_ROLE_ALIASES = _NOISE_ENTITY_NAMES | {
    "他爸", "她爸", "他爹", "她爹", "他大", "她妈", "他娘", "她娘", "干大", "儿媳", "儿媳妇",
    "老汉", "阿公", "俺爸", "你爸", "我爸", "咱爸", "父亲", "家父", "先父", "令尊", "老子",
    "母亲", "俺妈", "他妈", "老伴", "婆婆", "阿婆", "爷爷", "你爷", "奶奶", "媳妇", "女儿",
    "姐夫", "大姐夫", "姑父", "姑夫", "大姑父", "大伯", "大哥", "二哥", "三哥", "老三", "小弟",
    "兄弟", "大叔", "老叔", "侄儿", "侄子", "族长", "老族长", "先生", "老先生", "恩师",
    "掌柜", "老掌柜", "东家", "主儿家", "长工", "村长", "保长", "县长", "团长", "营长",
    "同志", "老板", "经理", "主任", "领导", "老师", "医生", "大夫", "掌门", "师傅", "徒弟",
}


@dataclass
class EntityTypeDef:
    """Definition of a canonical entity type in an ontology."""
    name: str
    label: str
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    properties: List[str] = field(default_factory=list)
    color: str = "#38bdf8"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EntityTypeDef":
        name = str(data.get("name") or "").strip()
        if not name:
            raise ValueError("Entity type name must not be empty.")
        label = str(data.get("label") or name).strip()
        return cls(
            name=name,
            label=label,
            description=str(data.get("description") or "").strip(),
            aliases=[str(a).strip() for a in (data.get("aliases") or []) if str(a).strip()],
            properties=[str(p).strip() for p in (data.get("properties") or []) if str(p).strip()],
            color=str(data.get("color") or "#38bdf8").strip() or "#38bdf8",
        )


@dataclass
class RelationTypeDef:
    """Definition of a canonical relation type with optional Domain/Range constraints."""
    name: str
    label: str
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    source_types: List[str] = field(default_factory=list)  # Domain (empty = any)
    target_types: List[str] = field(default_factory=list)  # Range (empty = any)
    symmetric: bool = False
    inverse: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RelationTypeDef":
        name = str(data.get("name") or "").strip()
        if not name:
            raise ValueError("Relation type name must not be empty.")
        label = str(data.get("label") or name).strip()
        inv = data.get("inverse")
        return cls(
            name=name,
            label=label,
            description=str(data.get("description") or "").strip(),
            aliases=[str(a).strip() for a in (data.get("aliases") or []) if str(a).strip()],
            source_types=[str(s).strip() for s in (data.get("source_types") or []) if str(s).strip()],
            target_types=[str(t).strip() for t in (data.get("target_types") or []) if str(t).strip()],
            symmetric=bool(data.get("symmetric", False)),
            inverse=str(inv).strip() if inv else None,
        )


@dataclass
class Ontology:
    """Complete ontology schema for a tenant's knowledge graph."""
    name: str = "general"
    version: str = "1.0"
    description: str = "通用知识图谱本体"
    strict_mode: bool = False  # If True, drop unknown entity/relation types & domain/range violations
    entity_types: List[EntityTypeDef] = field(default_factory=list)
    relation_types: List[RelationTypeDef] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "strict_mode": self.strict_mode,
            "entity_types": [e.to_dict() for e in self.entity_types],
            "relation_types": [r.to_dict() for r in self.relation_types],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Ontology":
        entity_types = [EntityTypeDef.from_dict(e) for e in (data.get("entity_types") or [])]
        relation_types = [RelationTypeDef.from_dict(r) for r in (data.get("relation_types") or [])]
        if not entity_types:
            raise ValueError("Ontology must define at least one entity type.")
        if not relation_types:
            raise ValueError("Ontology must define at least one relation type.")
        return cls(
            name=str(data.get("name") or "custom").strip() or "custom",
            version=str(data.get("version") or "1.0").strip() or "1.0",
            description=str(data.get("description") or "").strip(),
            strict_mode=bool(data.get("strict_mode", False)),
            entity_types=entity_types,
            relation_types=relation_types,
        )

    def _entity_lookup(self) -> Dict[str, EntityTypeDef]:
        table: Dict[str, EntityTypeDef] = {}
        for et in self.entity_types:
            for key in [et.name, et.label, *et.aliases]:
                table[key.casefold()] = et
        return table

    def _relation_lookup(self) -> Dict[str, RelationTypeDef]:
        table: Dict[str, RelationTypeDef] = {}
        for rt in self.relation_types:
            for key in [rt.name, rt.label, *rt.aliases]:
                table[key.casefold()] = rt
        return table

    def normalize_entity_type(self, raw_type: str) -> Tuple[str, bool]:
        """Map raw entity type (or alias/label) to canonical type name.

        Returns ``(canonical_type, matched_in_ontology)``.
        """
        cleaned = (raw_type or "").strip()
        if not cleaned:
            return self.entity_types[0].name if self.entity_types else "Concept", False
        lookup = self._entity_lookup()
        matched = lookup.get(cleaned.casefold())
        if matched is not None:
            return matched.name, True
        return cleaned, False

    def normalize_relation_type(self, raw_rel: str) -> Tuple[str, Optional[RelationTypeDef]]:
        """Map raw relation type (or alias/label) to canonical relation name."""
        cleaned = (raw_rel or "").strip()
        if not cleaned:
            return "RELATED_TO", None
        lookup = self._relation_lookup()
        matched = lookup.get(cleaned.casefold())
        if matched is not None:
            return matched.name, matched
        return cleaned, None

    def get_entity_color_map(self) -> Dict[str, str]:
        colors: Dict[str, str] = {}
        for et in self.entity_types:
            colors[et.name] = et.color
            colors[et.label] = et.color
        return colors

    def build_extraction_prompt(self, text: str) -> str:
        """Build an ontology-guided extraction prompt for a text chunk."""
        ent_lines = []
        for et in self.entity_types:
            props = f"；建议属性: {', '.join(et.properties)}" if et.properties else ""
            ent_lines.append(f"- {et.name} ({et.label}): {et.description}{props}")

        rel_lines = []
        for rt in self.relation_types:
            constraints = ""
            if rt.source_types or rt.target_types:
                src = "/".join(rt.source_types) if rt.source_types else "任意"
                tgt = "/".join(rt.target_types) if rt.target_types else "任意"
                constraints = f" [约束: {src} -> {tgt}]"
            rel_lines.append(f"- {rt.name} ({rt.label}): {rt.description}{constraints}")

        entity_schema_str = "\n".join(ent_lines)
        relation_schema_str = "\n".join(rel_lines)

        return f"""你是一个遵循严格知识图谱本体（Ontology: {self.name} v{self.version}）的信息抽取专家。
请严格依据以下本体定义，从给定文本中抽取实体、别名、属性和关系。

## 实体类型定义 (Entity Types)
{entity_schema_str}

## 关系类型定义 (Relation Types)
{relation_schema_str}

## 待抽取文本
{text}

## 输出要求（仅返回合法 JSON）
{{
  "entities": [
    {{
      "name": "规范化实体名",
      "type": "必须优先使用上方实体类型的 name 字段",
      "description": "简短客观描述",
      "aliases": ["文本中出现的简称/别称/英文名（如有）"],
      "attributes": {{"属性名": "属性值"}}
    }}
  ],
  "relations": [
    {{
      "source": "源实体规范名",
      "target": "目标实体规范名",
      "relation": "必须优先使用上方关系类型的 name 字段",
      "description": "关系依据或简要说明",
      "confidence": 0.9
    }}
  ]
}}

规则：
1. 只抽取文本明确支持的事实，不得臆造；
2. 同一实体的不同专名（如"小娥"与"田小娥"、"鹿兆谦"与"黑娃"）统一到最完整规范名称，仅将**专属别称/学名/乳名/绰号**放入 `aliases`；
3. **严禁**将代词（"他/她"）、泛指称呼或通用头衔/亲属称谓（如"老汉/阿公/俺爸/姐夫/先生/族长/掌柜/大哥/长工/小女人/夜晚"）作为实体名或 `aliases`；
4. 关系的 `source` 与 `target` 必须符合对应关系的 Domain/Range 类型约束；
5. 单个文本块聚焦最核心的 12~20 个重要实体和 15~30 条高价值关系，宁缺毋滥。"""

    def validate_and_normalize(
        self,
        raw_entities: List[dict],
        raw_relations: List[dict],
    ) -> Tuple[List[dict], List[dict], List[str]]:
        """Normalize extracted entities & relations against this ontology.

        Returns ``(normalized_entities, normalized_relations, warnings)``.
        """
        warnings: List[str] = []
        norm_entities: Dict[str, dict] = {}
        alias_to_canonical: Dict[str, set] = {}

        for raw in raw_entities or []:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name or name.casefold() in _NOISE_ENTITY_NAMES or len(name) == 1:
                continue

            canon_type, matched = self.normalize_entity_type(str(raw.get("type") or ""))
            if not matched:
                warnings.append(f"Entity '{name}' uses unmodeled type '{canon_type}'")
                if self.strict_mode:
                    continue

            desc = str(raw.get("description") or "").strip()
            raw_aliases = raw.get("aliases") or []
            aliases = []
            if isinstance(raw_aliases, list):
                for a in raw_aliases:
                    a_str = str(a).strip()
                    if (
                        a_str
                        and len(a_str) >= 2
                        and a_str != name
                        and a_str.casefold() not in _GENERIC_ROLE_ALIASES
                        and a_str not in aliases
                    ):
                        aliases.append(a_str)

            raw_attrs = raw.get("attributes") or {}
            attrs = {}
            if isinstance(raw_attrs, dict):
                for k, v in raw_attrs.items():
                    k_s = str(k).strip()
                    if k_s and v is not None and str(v).strip():
                        attrs[k_s] = str(v).strip()

            if name in norm_entities:
                existing = norm_entities[name]
                if not existing["description"] and desc:
                    existing["description"] = desc
                for a in aliases:
                    if a not in existing["aliases"]:
                        existing["aliases"].append(a)
                existing["attributes"].update(attrs)
            else:
                norm_entities[name] = {
                    "name": name,
                    "type": canon_type,
                    "description": desc,
                    "aliases": aliases,
                    "attributes": attrs,
                }

            for a in aliases:
                alias_to_canonical.setdefault(a.casefold(), set()).add(name)

        # If the extractor returned two distinct entities in this chunk, a
        # competing canonical name cannot safely double as an alias.
        canonical = {n.casefold() for n in norm_entities}
        for entity in norm_entities.values():
            entity["aliases"] = [a for a in entity["aliases"] if a.casefold() not in canonical]

        def resolve_endpoint(raw):
            if raw in norm_entities:
                return raw
            names = alias_to_canonical.get(raw.casefold(), set())
            if len(names) == 1:
                return next(iter(names))
            if len(names) > 1:
                warnings.append(f"Ambiguous alias '{raw}' in relation")
                return None
            return raw

        norm_relations: List[dict] = []
        seen_rel_keys = set()

        for raw in raw_relations or []:
            if not isinstance(raw, dict):
                continue
            src = str(raw.get("source") or "").strip()
            tgt = str(raw.get("target") or "").strip()
            if not src or not tgt or src == tgt:
                continue

            # Resolve aliases in relation endpoints to canonical entity names
            src, tgt = resolve_endpoint(src), resolve_endpoint(tgt)
            if not src or not tgt:
                continue
            if self.strict_mode and (src not in norm_entities or tgt not in norm_entities):
                warnings.append(f"Dropped relation with an unvalidated endpoint: {src} -> {tgt}")
                continue
            if (
                src == tgt
                or src.casefold() in _NOISE_ENTITY_NAMES
                or tgt.casefold() in _NOISE_ENTITY_NAMES
                or len(src) == 1
                or len(tgt) == 1
            ):
                continue

            canon_rel, rel_def = self.normalize_relation_type(str(raw.get("relation") or ""))
            if rel_def is None:
                warnings.append(f"Relation '{src} -[{canon_rel}]-> {tgt}' uses unmodeled relation type")
                if self.strict_mode:
                    continue
            else:
                # Domain / Range constraint check when endpoint types are known
                src_type = norm_entities.get(src, {}).get("type")
                tgt_type = norm_entities.get(tgt, {}).get("type")
                domain_bad = bool(rel_def.source_types and src_type and src_type not in rel_def.source_types)
                range_bad = bool(rel_def.target_types and tgt_type and tgt_type not in rel_def.target_types)
                if domain_bad or range_bad:
                    warnings.append(
                        f"Constraint mismatch for '{src}({src_type}) -[{canon_rel}]-> {tgt}({tgt_type})' "
                        f"(expected {rel_def.source_types or '*'} -> {rel_def.target_types or '*'})"
                    )
                    if self.strict_mode:
                        continue

            try:
                conf = float(raw.get("confidence", 0.85))
                conf = max(0.0, min(1.0, conf))
            except (TypeError, ValueError):
                conf = 0.85

            rel_key = (src, canon_rel, tgt)
            if rel_key in seen_rel_keys:
                continue
            seen_rel_keys.add(rel_key)

            norm_relations.append({
                "source": src,
                "target": tgt,
                "relation": canon_rel,
                "description": str(raw.get("description") or "").strip(),
                "confidence": round(conf, 3),
            })

        return list(norm_entities.values()), norm_relations, warnings


# --- Built-in Domain Ontology Presets -------------------------------------

ONTOLOGY_PRESETS: Dict[str, Ontology] = {
    "general": Ontology(
        name="general",
        version="2.0",
        description="通用知识图谱本体，适用于文档、百科、新闻与综合知识库。",
        strict_mode=False,
        entity_types=[
            EntityTypeDef("Person", "人物", "自然人、历史人物或角色", ["人物", "人", "角色"], ["role", "title", "affiliation"], "#38bdf8"),
            EntityTypeDef("Organization", "组织", "公司、机构、政府、团队、学校或社团", ["组织", "机构", "公司", "团队"], ["industry", "location"], "#818cf8"),
            EntityTypeDef("Location", "地点", "国家、城市、地区、建筑或地理场所", ["地点", "地名", "场所", "地区"], ["country", "region"], "#34d399"),
            EntityTypeDef("Event", "事件", "发生的事件、会议、战役、事故或项目里程碑", ["事件", "活动"], ["date", "outcome"], "#fbbf24"),
            EntityTypeDef("Concept", "概念", "理论、方法、术语、技术或抽象主题", ["概念", "主题", "技术", "术语"], ["domain"], "#f472b6"),
            EntityTypeDef("Work", "作品", "书籍、论文、软件、产品或艺术作品", ["作品", "产品", "文档", "物品"], ["creator", "year"], "#fb923c"),
            EntityTypeDef("Time", "时间", "年份、朝代、日期或关键时期", ["时间", "年代", "日期"], [], "#a78bfa"),
        ],
        relation_types=[
            RelationTypeDef("BELONGS_TO", "属于", "成员隶属或从属关系", ["属于", "隶属于", "就职于", "任职于", "成员"], ["Person", "Organization", "Work"], ["Organization", "Concept"], False, "CONTAINS"),
            RelationTypeDef("LOCATED_IN", "位于", "空间位置或地理归属", ["位于", "处于", "坐落于", "在"], ["Person", "Organization", "Location", "Event"], ["Location"], False, None),
            RelationTypeDef("CREATED", "创建", "创立、编写、研发或发起", ["创建", "创立", "开发", "编写", "发明"], ["Person", "Organization"], ["Organization", "Work", "Concept", "Event"], False, None),
            RelationTypeDef("PARTICIPATED_IN", "参与", "人物或组织参与了某个事件", ["参与", "参加", "出席", "主导"], ["Person", "Organization"], ["Event"], False, None),
            RelationTypeDef("OWNS", "拥有", "所有权、掌控权或持有关系", ["拥有", "持有", "掌管"], ["Person", "Organization"], ["Work", "Organization", "Location"], False, None),
            RelationTypeDef("KNOWS", "认识", "人与人之间的社交、合作或亲属联系", ["认识", "朋友", "亲属", "合作", "相关人物"], ["Person"], ["Person"], True, "KNOWS"),
            RelationTypeDef("OCCURRED_AT", "发生于", "事件发生的时间或地点", ["发生于", "发生在"], ["Event"], ["Location", "Time"], False, None),
            RelationTypeDef("CAUSES", "导致", "因果或触发关系", ["导致", "引发", "造成", "促成"], ["Event", "Concept", "Person", "Organization"], ["Event", "Concept"], False, None),
            RelationTypeDef("CONTAINS", "包含", "整体与部分或层级包含关系", ["包含", "包括", "由...组成"], [], [], False, "BELONGS_TO"),
            RelationTypeDef("RELATED_TO", "相关", "其他明确的语义关联", ["相关", "关联", "涉及"], [], [], True, "RELATED_TO"),
        ],
    ),
    "enterprise": Ontology(
        name="enterprise",
        version="2.0",
        description="企业与软件架构本体，适用于研发文档、微服务拓扑、运维故障与流程知识库。",
        strict_mode=False,
        entity_types=[
            EntityTypeDef("System", "系统/服务", "应用系统、微服务、平台或中间件", ["系统", "服务", "微服务", "平台", "应用"], ["owner", "tier", "language"], "#38bdf8"),
            EntityTypeDef("Component", "模块/组件", "代码模块、SDK、API 接口或算法组件", ["模块", "组件", "接口", "API"], ["protocol", "version"], "#818cf8"),
            EntityTypeDef("DataStore", "数据存储", "数据库、缓存、对象存储或消息队列", ["数据库", "存储", "缓存", "队列"], ["engine"], "#34d399"),
            EntityTypeDef("Team", "团队/部门", "研发团队、业务部门或外部供应商", ["团队", "部门", "组织"], ["lead"], "#a78bfa"),
            EntityTypeDef("Person", "人员", "工程师、负责人、架构师或利益相关者", ["人员", "人物", "负责人"], ["role"], "#60a5fa"),
            EntityTypeDef("Incident", "故障/风险", "线上故障、缺陷、安全漏洞或性能瓶颈", ["故障", "缺陷", "漏洞", "风险", "问题"], ["severity", "status"], "#f87171"),
            EntityTypeDef("Process", "流程/规范", "发布流程、SOP、合规标准或架构决策", ["流程", "规范", "决策", "策略"], [], "#fbbf24"),
        ],
        relation_types=[
            RelationTypeDef("DEPENDS_ON", "依赖", "服务或组件对另一服务/存储的运行时依赖", ["依赖", "调用", "使用"], ["System", "Component"], ["System", "Component", "DataStore"], False, None),
            RelationTypeDef("CONTAINS", "包含", "系统包含子模块或组件", ["包含", "组成"], ["System", "Team"], ["Component", "System", "Person"], False, None),
            RelationTypeDef("OWNED_BY", "负责", "团队或人员负责维护某系统/组件", ["负责", "维护", "属于"], ["System", "Component", "DataStore", "Process"], ["Team", "Person"], False, None),
            RelationTypeDef("READS_WRITES", "读写", "服务/模块对数据存储的读写访问", ["读写", "写入", "读取", "存储于"], ["System", "Component"], ["DataStore"], False, None),
            RelationTypeDef("CAUSES", "导致", "缺陷、变更或组件引发故障或风险", ["导致", "引发", "触发"], ["System", "Component", "Incident", "Process"], ["Incident"], False, None),
            RelationTypeDef("MITIGATES", "缓解/修复", "方案、流程或组件缓解或修复故障", ["缓解", "修复", "解决", "防护"], ["Process", "Component", "System", "Team"], ["Incident"], False, None),
            RelationTypeDef("RELATED_TO", "相关", "其他架构或业务关联", ["相关", "关联"], [], [], True, "RELATED_TO"),
        ],
    ),
    "literature": Ontology(
        name="literature",
        version="2.0",
        description="文学、小说与历史研究本体（适用于如《白鹿原》等人物关系密集的长篇文本）。",
        strict_mode=False,
        entity_types=[
            EntityTypeDef("Character", "人物", "小说角色或历史人物", ["人物", "角色", "人", "Person"], ["nickname", "identity", "fate"], "#38bdf8"),
            EntityTypeDef("Family", "家族/宗族", "家族、氏族或血缘宗族", ["家族", "宗族", "家庭"], ["patriarch"], "#818cf8"),
            EntityTypeDef("Place", "地点", "村庄、城镇、宅院或地理区域", ["地点", "村庄", "地名", "Location"], [], "#34d399"),
            EntityTypeDef("Faction", "势力/组织", "党派、军阀、学堂、祠堂或民间组织", ["组织", "势力", "党派", "Organization"], [], "#a78bfa"),
            EntityTypeDef("Event", "事件", "关键情节、历史事变或冲突事件", ["事件", "情节"], ["period", "impact"], "#fbbf24"),
            EntityTypeDef("Artifact", "器物/象征", "具有叙事意义的物品、土地、契约或信物", ["物品", "器物", "象征"], [], "#fb923c"),
            EntityTypeDef("Era", "时代", "历史年代或社会时期", ["时间", "时代", "年代"], [], "#f472b6"),
        ],
        relation_types=[
            RelationTypeDef("FAMILY_OF", "亲属", "父子、兄弟、母女等血缘/宗族亲属关系", ["亲属", "父子", "母子", "兄弟", "姐妹", "祖孙", "儿子", "父亲"], ["Character"], ["Character"], False, None),
            RelationTypeDef("SPOUSE_OR_LOVER", "配偶/情感", "夫妻、婚姻或情感纠葛关系", ["配偶", "夫妻", "妻子", "丈夫", "情人", "恋爱"], ["Character"], ["Character"], True, "SPOUSE_OR_LOVER"),
            RelationTypeDef("MEMBER_OF", "隶属", "人物隶属于某家族或势力", ["属于", "隶属", "成员", "出身"], ["Character"], ["Family", "Faction"], False, None),
            RelationTypeDef("RIVAL_OF", "敌对/冲突", "人物、家族或势力之间的对立与恩怨", ["敌对", "仇恨", "冲突", "对抗", "背叛"], ["Character", "Family", "Faction"], ["Character", "Family", "Faction"], True, "RIVAL_OF"),
            RelationTypeDef("ALLY_OR_MENTOR", "盟友/师徒", "师徒、挚友、同盟或庇护关系", ["师徒", "朋友", "挚友", "盟友", "同盟", "尊敬"], ["Character", "Faction"], ["Character", "Faction"], False, None),
            RelationTypeDef("LIVES_IN", "居住/活动于", "人物或家族居住、出身或活动于某地点", ["位于", "居住于", "出身于", "活动于"], ["Character", "Family", "Faction"], ["Place"], False, None),
            RelationTypeDef("PARTICIPATED_IN", "参与", "人物或势力参与了关键事件", ["参与", "卷入", "主导"], ["Character", "Family", "Faction"], ["Event"], False, None),
            RelationTypeDef("OCCURRED_AT", "发生于", "事件发生的地点或时代", ["发生于", "发生在"], ["Event"], ["Place", "Era"], False, None),
            RelationTypeDef("RELATED_TO", "相关", "其他叙事关联", ["相关", "关联"], [], [], True, "RELATED_TO"),
        ],
    ),
    "legal_finance": Ontology(
        name="legal_finance",
        version="2.0",
        description="金融、法务与合规分析本体，适用于尽调报告、合同、监管法规与股权穿透。",
        strict_mode=False,
        entity_types=[
            EntityTypeDef("Company", "企业/机构", "公司、银行、基金、监管机构或法人实体", ["公司", "企业", "机构", "Organization"], ["ticker", "jurisdiction"], "#38bdf8"),
            EntityTypeDef("Person", "自然人", "高管、实控人、股东、法官或当事人", ["人物", "高管", "股东", "自然人"], ["role"], "#818cf8"),
            EntityTypeDef("Contract", "合同/协议", "投资协议、贷款合同、担保契约或章程", ["合同", "协议", "文件"], ["effective_date"], "#34d399"),
            EntityTypeDef("Regulation", "法规/条款", "法律、监管办法、行业标准或合规条款", ["法规", "法律", "条款", "政策"], ["authority"], "#fbbf24"),
            EntityTypeDef("Asset", "资产/标的", "股权、债券、不动产、知识产权或资金", ["资产", "股权", "标的", "产品"], ["valuation"], "#fb923c"),
            EntityTypeDef("RiskEvent", "风险/诉讼", "行政处罚、诉讼仲裁、违约或合规风险", ["风险", "诉讼", "处罚", "事件"], ["severity"], "#f87171"),
        ],
        relation_types=[
            RelationTypeDef("CONTROLS_OR_HOLDS", "控股/持股", "股权持有或实际控制关系", ["控股", "持股", "控制", "投资", "拥有"], ["Company", "Person"], ["Company", "Asset"], False, None),
            RelationTypeDef("PARTY_TO", "签署/当事方", "主体签署或作为某合同/诉讼当事方", ["签署", "签订", "当事方", "参与"], ["Company", "Person"], ["Contract", "RiskEvent"], False, None),
            RelationTypeDef("GOVERNED_BY", "受限于/适用", "主体或合同受某法规或条款约束", ["受限于", "适用", "遵守", "依据"], ["Company", "Contract", "Asset"], ["Regulation"], False, None),
            RelationTypeDef("VIOLATES", "违反/触发", "主体或行为违反法规或触发风险事件", ["违反", "违约", "触发", "导致"], ["Company", "Person", "Contract"], ["Regulation", "RiskEvent"], False, None),
            RelationTypeDef("GUARANTEES", "担保/质押", "为主体、合同或资产提供担保", ["担保", "质押", "抵押"], ["Company", "Person", "Asset"], ["Company", "Contract", "Asset"], False, None),
            RelationTypeDef("RELATED_TO", "相关", "其他关联关系", ["相关", "关联"], [], [], True, "RELATED_TO"),
        ],
    ),
}


def list_ontology_presets() -> List[dict]:
    """Return metadata summaries of all built-in ontology presets."""
    return [
        {
            "name": ont.name,
            "version": ont.version,
            "description": ont.description,
            "entity_type_count": len(ont.entity_types),
            "relation_type_count": len(ont.relation_types),
            "entity_types": [e.name for e in ont.entity_types],
            "relation_types": [r.name for r in ont.relation_types],
        }
        for ont in ONTOLOGY_PRESETS.values()
    ]


def get_preset_ontology(preset_name: str) -> Ontology:
    """Return a deep copy of a named built-in ontology preset."""
    key = (preset_name or "general").strip().lower()
    if key not in ONTOLOGY_PRESETS:
        raise ValueError(f"Unknown ontology preset '{preset_name}'. Available: {', '.join(ONTOLOGY_PRESETS)}")
    return copy.deepcopy(ONTOLOGY_PRESETS[key])


def _ontology_file_path(tenant_id: str) -> str:
    paths = get_tenant_paths(tenant_id)
    return os.path.join(paths.tenant_dir, "ontology.json")


def load_tenant_ontology(tenant_id: Optional[str]) -> Ontology:
    """Load the tenant's saved ontology, falling back to the ``general`` preset."""
    if not tenant_id:
        return get_preset_ontology("general")
    try:
        filepath = _ontology_file_path(tenant_id)
    except ValueError:
        return get_preset_ontology("general")

    if not os.path.exists(filepath):
        return get_preset_ontology("general")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return Ontology.from_dict(data)
    except Exception as e:
        logger.warning("Failed to load ontology for tenant=%s, using general preset: %s", tenant_id, e)
        return get_preset_ontology("general")


def save_tenant_ontology(tenant_id: str, ontology: Ontology) -> Ontology:
    """Atomically persist a tenant's ontology to disk."""
    filepath = _ontology_file_path(tenant_id)
    parent_dir = os.path.dirname(filepath)
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=parent_dir, prefix=".tmp_ont_", delete=False
        ) as f:
            tmp_path = f.name
            json.dump(ontology.to_dict(), f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, filepath)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return ontology


def apply_preset_to_tenant(tenant_id: str, preset_name: str) -> Ontology:
    """Apply a built-in preset to the tenant and persist it."""
    ont = get_preset_ontology(preset_name)
    return save_tenant_ontology(tenant_id, ont)


def suggest_ontology_from_text(sample_text: str, domain_hint: str = "") -> Ontology:
    """Use the configured language model to propose a tailored Ontology schema from sample text."""
    from azure_client import chat_completion, is_configured

    cleaned = (sample_text or "").strip()
    if not cleaned:
        raise ValueError("Sample text must not be empty.")
    if not is_configured():
        raise ValueError("Configure the server generation model to suggest an ontology.")

    snippet = cleaned[:6000]
    hint_line = f"领域提示：{domain_hint}\n" if domain_hint else ""
    prompt = f"""你是一位知识图谱本体设计专家。请分析以下样本文本，为该领域设计一套清晰、紧凑、实用的 Ontology（本体 Schema）。
{hint_line}
样本文本：
{snippet}

请仅返回合法 JSON，结构如下：
{{
  "name": "简短英文本体标识，如 medical_kb",
  "version": "1.0",
  "description": "一句话说明该本体适用范围",
  "strict_mode": false,
  "entity_types": [
    {{
      "name": "PascalCase英文类型名",
      "label": "中文显示名",
      "description": "该实体类型的边界说明",
      "aliases": ["常见同义称呼"],
      "properties": ["建议属性1", "建议属性2"],
      "color": "#38bdf8"
    }}
  ],
  "relation_types": [
    {{
      "name": "UPPER_SNAKE_CASE关系名",
      "label": "中文关系名",
      "description": "关系语义说明",
      "aliases": ["常见同义动词"],
      "source_types": ["允许的源实体类型name"],
      "target_types": ["允许的目标实体类型name"],
      "symmetric": false,
      "inverse": null
    }}
  ]
}}

要求：
1. 设计 5~9 个核心实体类型、6~12 个核心关系类型，避免过细或冗余；
2. 合理设置 source_types / target_types 作为 Domain/Range 约束；
3. 为不同实体类型分配有区分度的 HEX 颜色。"""

    raw = chat_completion(
        [{"role": "user", "content": prompt}],
        max_tokens=2500,
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    cleaned_json = _CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    data = json.loads(cleaned_json)
    return Ontology.from_dict(data)
