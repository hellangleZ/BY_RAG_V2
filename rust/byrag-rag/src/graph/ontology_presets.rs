//! Built-in Ontology preset literal tables (`general`, `enterprise`, `literature`, `legal_finance`).
//!
//! Copied verbatim from Python `ontology.py` `ONTOLOGY_PRESETS` (names, Chinese labels,
//! descriptions, aliases, properties, colors, source_types, target_types, symmetric,
//! inverse, version `2.0`, `strict_mode` `false`).

use serde_json::{json, Value};

use crate::ontology::{EntityTypeDef, Ontology, RelationTypeDef};

/// Canonical names of the built-in ontology presets, in Python `ONTOLOGY_PRESETS` order.
pub const PRESET_NAMES: [&str; 4] = ["general", "enterprise", "literature", "legal_finance"];

fn entity_def(
    name: &str,
    label: &str,
    description: &str,
    aliases: &[&str],
    properties: &[&str],
    color: &str,
) -> EntityTypeDef {
    EntityTypeDef {
        name: name.to_string(),
        label: label.to_string(),
        description: description.to_string(),
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
        properties: properties.iter().map(|s| (*s).to_string()).collect(),
        color: color.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn rel_def(
    name: &str,
    label: &str,
    description: &str,
    aliases: &[&str],
    source_types: &[&str],
    target_types: &[&str],
    symmetric: bool,
    inverse: Option<&str>,
) -> RelationTypeDef {
    RelationTypeDef {
        name: name.to_string(),
        label: label.to_string(),
        description: description.to_string(),
        aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
        source_types: source_types.iter().map(|s| (*s).to_string()).collect(),
        target_types: target_types.iter().map(|s| (*s).to_string()).collect(),
        symmetric,
        inverse: inverse.map(str::to_string),
    }
}

/// Return a fresh copy of a built-in preset (`general`, `enterprise`, `literature`, `legal_finance`).
pub fn get_preset_ontology(preset_name: &str) -> Result<Ontology, String> {
    let base = if preset_name.is_empty() {
        "general"
    } else {
        preset_name
    };
    let key = base.trim().to_lowercase();
    let ontology = match key.as_str() {
        "general" => general_preset(),
        "enterprise" => enterprise_preset(),
        "literature" => literature_preset(),
        "legal_finance" => legal_finance_preset(),
        _ => {
            return Err(format!(
                "Unknown ontology preset '{preset_name}'. Available: {}",
                PRESET_NAMES.join(", ")
            ));
        }
    };
    Ok(ontology)
}

/// Metadata summaries of all built-in presets, in Python order.
pub fn list_ontology_presets() -> Vec<Value> {
    PRESET_NAMES
        .iter()
        .filter_map(|name| get_preset_ontology(name).ok())
        .map(|ont| {
            json!({
                "name": ont.name,
                "version": ont.version,
                "description": ont.description,
                "entity_type_count": ont.entity_types.len(),
                "relation_type_count": ont.relation_types.len(),
                "entity_types": ont.entity_types.iter().map(|e| e.name.clone()).collect::<Vec<_>>(),
                "relation_types": ont.relation_types.iter().map(|r| r.name.clone()).collect::<Vec<_>>(),
            })
        })
        .collect()
}

pub(crate) fn general_preset() -> Ontology {
    Ontology {
        name: "general".to_string(),
        version: "2.0".to_string(),
        description: "通用知识图谱本体，适用于文档、百科、新闻与综合知识库。".to_string(),
        strict_mode: false,
        entity_types: vec![
            entity_def(
                "Person",
                "人物",
                "自然人、历史人物或角色",
                &["人物", "人", "角色"],
                &["role", "title", "affiliation"],
                "#38bdf8",
            ),
            entity_def(
                "Organization",
                "组织",
                "公司、机构、政府、团队、学校或社团",
                &["组织", "机构", "公司", "团队"],
                &["industry", "location"],
                "#818cf8",
            ),
            entity_def(
                "Location",
                "地点",
                "国家、城市、地区、建筑或地理场所",
                &["地点", "地名", "场所", "地区"],
                &["country", "region"],
                "#34d399",
            ),
            entity_def(
                "Event",
                "事件",
                "发生的事件、会议、战役、事故或项目里程碑",
                &["事件", "活动"],
                &["date", "outcome"],
                "#fbbf24",
            ),
            entity_def(
                "Concept",
                "概念",
                "理论、方法、术语、技术或抽象主题",
                &["概念", "主题", "技术", "术语"],
                &["domain"],
                "#f472b6",
            ),
            entity_def(
                "Work",
                "作品",
                "书籍、论文、软件、产品或艺术作品",
                &["作品", "产品", "文档", "物品"],
                &["creator", "year"],
                "#fb923c",
            ),
            entity_def(
                "Time",
                "时间",
                "年份、朝代、日期或关键时期",
                &["时间", "年代", "日期"],
                &[],
                "#a78bfa",
            ),
        ],
        relation_types: vec![
            rel_def(
                "BELONGS_TO",
                "属于",
                "成员隶属或从属关系",
                &["属于", "隶属于", "就职于", "任职于", "成员"],
                &["Person", "Organization", "Work"],
                &["Organization", "Concept"],
                false,
                Some("CONTAINS"),
            ),
            rel_def(
                "LOCATED_IN",
                "位于",
                "空间位置或地理归属",
                &["位于", "处于", "坐落于", "在"],
                &["Person", "Organization", "Location", "Event"],
                &["Location"],
                false,
                None,
            ),
            rel_def(
                "CREATED",
                "创建",
                "创立、编写、研发或发起",
                &["创建", "创立", "开发", "编写", "发明"],
                &["Person", "Organization"],
                &["Organization", "Work", "Concept", "Event"],
                false,
                None,
            ),
            rel_def(
                "PARTICIPATED_IN",
                "参与",
                "人物或组织参与了某个事件",
                &["参与", "参加", "出席", "主导"],
                &["Person", "Organization"],
                &["Event"],
                false,
                None,
            ),
            rel_def(
                "OWNS",
                "拥有",
                "所有权、掌控权或持有关系",
                &["拥有", "持有", "掌管"],
                &["Person", "Organization"],
                &["Work", "Organization", "Location"],
                false,
                None,
            ),
            rel_def(
                "KNOWS",
                "认识",
                "人与人之间的社交、合作或亲属联系",
                &["认识", "朋友", "亲属", "合作", "相关人物"],
                &["Person"],
                &["Person"],
                true,
                Some("KNOWS"),
            ),
            rel_def(
                "OCCURRED_AT",
                "发生于",
                "事件发生的时间或地点",
                &["发生于", "发生在"],
                &["Event"],
                &["Location", "Time"],
                false,
                None,
            ),
            rel_def(
                "CAUSES",
                "导致",
                "因果或触发关系",
                &["导致", "引发", "造成", "促成"],
                &["Event", "Concept", "Person", "Organization"],
                &["Event", "Concept"],
                false,
                None,
            ),
            rel_def(
                "CONTAINS",
                "包含",
                "整体与部分或层级包含关系",
                &["包含", "包括", "由...组成"],
                &[],
                &[],
                false,
                Some("BELONGS_TO"),
            ),
            rel_def(
                "RELATED_TO",
                "相关",
                "其他明确的语义关联",
                &["相关", "关联", "涉及"],
                &[],
                &[],
                true,
                Some("RELATED_TO"),
            ),
        ],
    }
}

pub(crate) fn enterprise_preset() -> Ontology {
    Ontology {
        name: "enterprise".to_string(),
        version: "2.0".to_string(),
        description: "企业与软件架构本体，适用于研发文档、微服务拓扑、运维故障与流程知识库。"
            .to_string(),
        strict_mode: false,
        entity_types: vec![
            entity_def(
                "System",
                "系统/服务",
                "应用系统、微服务、平台或中间件",
                &["系统", "服务", "微服务", "平台", "应用"],
                &["owner", "tier", "language"],
                "#38bdf8",
            ),
            entity_def(
                "Component",
                "模块/组件",
                "代码模块、SDK、API 接口或算法组件",
                &["模块", "组件", "接口", "API"],
                &["protocol", "version"],
                "#818cf8",
            ),
            entity_def(
                "DataStore",
                "数据存储",
                "数据库、缓存、对象存储或消息队列",
                &["数据库", "存储", "缓存", "队列"],
                &["engine"],
                "#34d399",
            ),
            entity_def(
                "Team",
                "团队/部门",
                "研发团队、业务部门或外部供应商",
                &["团队", "部门", "组织"],
                &["lead"],
                "#a78bfa",
            ),
            entity_def(
                "Person",
                "人员",
                "工程师、负责人、架构师或利益相关者",
                &["人员", "人物", "负责人"],
                &["role"],
                "#60a5fa",
            ),
            entity_def(
                "Incident",
                "故障/风险",
                "线上故障、缺陷、安全漏洞或性能瓶颈",
                &["故障", "缺陷", "漏洞", "风险", "问题"],
                &["severity", "status"],
                "#f87171",
            ),
            entity_def(
                "Process",
                "流程/规范",
                "发布流程、SOP、合规标准或架构决策",
                &["流程", "规范", "决策", "策略"],
                &[],
                "#fbbf24",
            ),
        ],
        relation_types: vec![
            rel_def(
                "DEPENDS_ON",
                "依赖",
                "服务或组件对另一服务/存储的运行时依赖",
                &["依赖", "调用", "使用"],
                &["System", "Component"],
                &["System", "Component", "DataStore"],
                false,
                None,
            ),
            rel_def(
                "CONTAINS",
                "包含",
                "系统包含子模块或组件",
                &["包含", "组成"],
                &["System", "Team"],
                &["Component", "System", "Person"],
                false,
                None,
            ),
            rel_def(
                "OWNED_BY",
                "负责",
                "团队或人员负责维护某系统/组件",
                &["负责", "维护", "属于"],
                &["System", "Component", "DataStore", "Process"],
                &["Team", "Person"],
                false,
                None,
            ),
            rel_def(
                "READS_WRITES",
                "读写",
                "服务/模块对数据存储的读写访问",
                &["读写", "写入", "读取", "存储于"],
                &["System", "Component"],
                &["DataStore"],
                false,
                None,
            ),
            rel_def(
                "CAUSES",
                "导致",
                "缺陷、变更或组件引发故障或风险",
                &["导致", "引发", "触发"],
                &["System", "Component", "Incident", "Process"],
                &["Incident"],
                false,
                None,
            ),
            rel_def(
                "MITIGATES",
                "缓解/修复",
                "方案、流程或组件缓解或修复故障",
                &["缓解", "修复", "解决", "防护"],
                &["Process", "Component", "System", "Team"],
                &["Incident"],
                false,
                None,
            ),
            rel_def(
                "RELATED_TO",
                "相关",
                "其他架构或业务关联",
                &["相关", "关联"],
                &[],
                &[],
                true,
                Some("RELATED_TO"),
            ),
        ],
    }
}

pub(crate) fn literature_preset() -> Ontology {
    Ontology {
        name: "literature".to_string(),
        version: "2.0".to_string(),
        description: "文学、小说与历史研究本体（适用于如《白鹿原》等人物关系密集的长篇文本）。"
            .to_string(),
        strict_mode: false,
        entity_types: vec![
            entity_def(
                "Character",
                "人物",
                "小说角色或历史人物",
                &["人物", "角色", "人", "Person"],
                &["nickname", "identity", "fate"],
                "#38bdf8",
            ),
            entity_def(
                "Family",
                "家族/宗族",
                "家族、氏族或血缘宗族",
                &["家族", "宗族", "家庭"],
                &["patriarch"],
                "#818cf8",
            ),
            entity_def(
                "Place",
                "地点",
                "村庄、城镇、宅院或地理区域",
                &["地点", "村庄", "地名", "Location"],
                &[],
                "#34d399",
            ),
            entity_def(
                "Faction",
                "势力/组织",
                "党派、军阀、学堂、祠堂或民间组织",
                &["组织", "势力", "党派", "Organization"],
                &[],
                "#a78bfa",
            ),
            entity_def(
                "Event",
                "事件",
                "关键情节、历史事变或冲突事件",
                &["事件", "情节"],
                &["period", "impact"],
                "#fbbf24",
            ),
            entity_def(
                "Artifact",
                "器物/象征",
                "具有叙事意义的物品、土地、契约或信物",
                &["物品", "器物", "象征"],
                &[],
                "#fb923c",
            ),
            entity_def(
                "Era",
                "时代",
                "历史年代或社会时期",
                &["时间", "时代", "年代"],
                &[],
                "#f472b6",
            ),
        ],
        relation_types: vec![
            rel_def(
                "FAMILY_OF",
                "亲属",
                "父子、兄弟、母女等血缘/宗族亲属关系",
                &[
                    "亲属", "父子", "母子", "兄弟", "姐妹", "祖孙", "儿子", "父亲",
                ],
                &["Character"],
                &["Character"],
                false,
                None,
            ),
            rel_def(
                "SPOUSE_OR_LOVER",
                "配偶/情感",
                "夫妻、婚姻或情感纠葛关系",
                &["配偶", "夫妻", "妻子", "丈夫", "情人", "恋爱"],
                &["Character"],
                &["Character"],
                true,
                Some("SPOUSE_OR_LOVER"),
            ),
            rel_def(
                "MEMBER_OF",
                "隶属",
                "人物隶属于某家族或势力",
                &["属于", "隶属", "成员", "出身"],
                &["Character"],
                &["Family", "Faction"],
                false,
                None,
            ),
            rel_def(
                "RIVAL_OF",
                "敌对/冲突",
                "人物、家族或势力之间的对立与恩怨",
                &["敌对", "仇恨", "冲突", "对抗", "背叛"],
                &["Character", "Family", "Faction"],
                &["Character", "Family", "Faction"],
                true,
                Some("RIVAL_OF"),
            ),
            rel_def(
                "ALLY_OR_MENTOR",
                "盟友/师徒",
                "师徒、挚友、同盟或庇护关系",
                &["师徒", "朋友", "挚友", "盟友", "同盟", "尊敬"],
                &["Character", "Faction"],
                &["Character", "Faction"],
                false,
                None,
            ),
            rel_def(
                "LIVES_IN",
                "居住/活动于",
                "人物或家族居住、出身或活动于某地点",
                &["位于", "居住于", "出身于", "活动于"],
                &["Character", "Family", "Faction"],
                &["Place"],
                false,
                None,
            ),
            rel_def(
                "PARTICIPATED_IN",
                "参与",
                "人物或势力参与了关键事件",
                &["参与", "卷入", "主导"],
                &["Character", "Family", "Faction"],
                &["Event"],
                false,
                None,
            ),
            rel_def(
                "OCCURRED_AT",
                "发生于",
                "事件发生的地点或时代",
                &["发生于", "发生在"],
                &["Event"],
                &["Place", "Era"],
                false,
                None,
            ),
            rel_def(
                "RELATED_TO",
                "相关",
                "其他叙事关联",
                &["相关", "关联"],
                &[],
                &[],
                true,
                Some("RELATED_TO"),
            ),
        ],
    }
}

pub(crate) fn legal_finance_preset() -> Ontology {
    Ontology {
        name: "legal_finance".to_string(),
        version: "2.0".to_string(),
        description: "金融、法务与合规分析本体，适用于尽调报告、合同、监管法规与股权穿透。"
            .to_string(),
        strict_mode: false,
        entity_types: vec![
            entity_def(
                "Company",
                "企业/机构",
                "公司、银行、基金、监管机构或法人实体",
                &["公司", "企业", "机构", "Organization"],
                &["ticker", "jurisdiction"],
                "#38bdf8",
            ),
            entity_def(
                "Person",
                "自然人",
                "高管、实控人、股东、法官或当事人",
                &["人物", "高管", "股东", "自然人"],
                &["role"],
                "#818cf8",
            ),
            entity_def(
                "Contract",
                "合同/协议",
                "投资协议、贷款合同、担保契约或章程",
                &["合同", "协议", "文件"],
                &["effective_date"],
                "#34d399",
            ),
            entity_def(
                "Regulation",
                "法规/条款",
                "法律、监管办法、行业标准或合规条款",
                &["法规", "法律", "条款", "政策"],
                &["authority"],
                "#fbbf24",
            ),
            entity_def(
                "Asset",
                "资产/标的",
                "股权、债券、不动产、知识产权或资金",
                &["资产", "股权", "标的", "产品"],
                &["valuation"],
                "#fb923c",
            ),
            entity_def(
                "RiskEvent",
                "风险/诉讼",
                "行政处罚、诉讼仲裁、违约或合规风险",
                &["风险", "诉讼", "处罚", "事件"],
                &["severity"],
                "#f87171",
            ),
        ],
        relation_types: vec![
            rel_def(
                "CONTROLS_OR_HOLDS",
                "控股/持股",
                "股权持有或实际控制关系",
                &["控股", "持股", "控制", "投资", "拥有"],
                &["Company", "Person"],
                &["Company", "Asset"],
                false,
                None,
            ),
            rel_def(
                "PARTY_TO",
                "签署/当事方",
                "主体签署或作为某合同/诉讼当事方",
                &["签署", "签订", "当事方", "参与"],
                &["Company", "Person"],
                &["Contract", "RiskEvent"],
                false,
                None,
            ),
            rel_def(
                "GOVERNED_BY",
                "受限于/适用",
                "主体或合同受某法规或条款约束",
                &["受限于", "适用", "遵守", "依据"],
                &["Company", "Contract", "Asset"],
                &["Regulation"],
                false,
                None,
            ),
            rel_def(
                "VIOLATES",
                "违反/触发",
                "主体或行为违反法规或触发风险事件",
                &["违反", "违约", "触发", "导致"],
                &["Company", "Person", "Contract"],
                &["Regulation", "RiskEvent"],
                false,
                None,
            ),
            rel_def(
                "GUARANTEES",
                "担保/质押",
                "为主体、合同或资产提供担保",
                &["担保", "质押", "抵押"],
                &["Company", "Person", "Asset"],
                &["Company", "Contract", "Asset"],
                false,
                None,
            ),
            rel_def(
                "RELATED_TO",
                "相关",
                "其他关联关系",
                &["相关", "关联"],
                &[],
                &[],
                true,
                Some("RELATED_TO"),
            ),
        ],
    }
}
