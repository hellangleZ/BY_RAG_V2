//! Optional decision service client (port of `decision_client.py`).
//!
//! Posts `{state, questions}` (plus `model` when `DECISION_MODEL` is set) to
//! `DECISION_API_URL` with `Authorization: Bearer <DECISION_API_KEY>` when set,
//! `trust_env = False` (`no_proxy()`), and `DECISION_TIMEOUT` (default 7.5s).
//! Every failure returns `None` (fail-open for routing, fail-closed per claim in
//! grounding). Proxies and other endpoints are never derived from client input.

use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::config::DecisionConfig;
use crate::grounding::GroundingReport;
use crate::state::AppState;

/// Default `DECISION_TIMEOUT` in seconds (matches Python `decision_client.py`).
const DEFAULT_DECISION_TIMEOUT_SECS: f64 = 7.5;

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn decision_timeout_from_env() -> Duration {
    let secs = std::env::var("DECISION_TIMEOUT")
        .ok()
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(DEFAULT_DECISION_TIMEOUT_SECS);
    Duration::from_secs_f64(secs)
}

/// Effective `DecisionConfig` (env `DECISION_API_URL`/`DECISION_API_KEY`/`DECISION_TIMEOUT` override AppState defaults).
pub fn config_for(state: &AppState) -> DecisionConfig {
    decision_config(state)
}

fn decision_config(state: &AppState) -> DecisionConfig {
    // Prefer AppState's configured client settings when its URL comes from config;
    // allow DECISION_API_URL env override for tests that set it dynamically.
    let url = env_non_empty("DECISION_API_URL").or_else(|| state.config.decision.url.clone());
    DecisionConfig {
        url,
        api_key: crate::config::Secret::new(
            std::env::var("DECISION_API_KEY")
                .ok()
                .filter(|k| !k.is_empty())
                .unwrap_or_else(|| state.config.decision.api_key.expose().to_string()),
        ),
        timeout: decision_timeout_from_env(),
        max_retries: 0,
    }
}

/// `true` when `DECISION_API_URL` (or configured URL) is non-empty.
pub fn is_configured(state: &AppState) -> bool {
    decision_config(state).url.is_some_and(|u| !u.trim().is_empty())
}

fn build_http(timeout: Duration) -> Option<reqwest::Client> {
    reqwest::Client::builder().timeout(timeout).no_proxy().build().ok()
}

/// POST `{state, questions}` to the configured Decision endpoint; returns `None` on any failure.
pub async fn post_decide_with(cfg: &DecisionConfig, state_text: &str, questions: &Value) -> Option<Value> {
    let url = cfg.url.as_deref()?.trim();
    if url.is_empty() {
        return None;
    }
    let http = build_http(cfg.timeout)?;
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(reqwest::header::CONTENT_TYPE, reqwest::header::HeaderValue::from_static("application/json"));
    let key = if !cfg.api_key.is_empty() {
        cfg.api_key.expose().to_string()
    } else {
        std::env::var("DECISION_API_KEY").unwrap_or_default()
    };
    if !key.is_empty() {
        if let Ok(value) = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}")) {
            headers.insert(reqwest::header::AUTHORIZATION, value);
        }
    }
    let mut payload = json!({ "state": state_text, "questions": questions });
    if let Some(model) = env_non_empty("DECISION_MODEL") {
        payload["model"] = Value::String(model);
    }
    let response = http.post(url).headers(headers).json(&payload).send().await.ok()?;
    if !response.status().is_success() {
        tracing::warn!(status = %response.status(), "Decision API returned non-success status; skipping decision step");
        return None;
    }
    response.json::<Value>().await.ok()
}

/// POST via the app state's decision configuration.
pub async fn post_decide(state: &AppState, state_text: &str, questions: &Value) -> Option<Value> {
    let cfg = decision_config(state);
    post_decide_with(&cfg, state_text, questions).await
}

fn route_questions() -> Value {
    json!({
        "need_graph": {
            "type": "choice",
            "instructions": "Does answering this user query benefit from Knowledge Graph entity relationships or multi-hop reasoning?",
            "criteria": {
                "yes": "Yes — asks about relationships, family/team hierarchy, conflicts, dependencies, connections, or multi-hop entity links.",
                "no": "No — straightforward definition, summary, or single-passage factual lookup."
            }
        },
        "need_bm25": {
            "type": "choice",
            "instructions": "Does this query contain exact names, codes, identifiers, or specific keywords where BM25 lexical matching helps?",
            "criteria": {
                "yes": "Yes — contains proper nouns, person/system names, error codes, numbers, or exact domain terms.",
                "no": "No — purely conceptual, open-ended, or paraphrased semantic question."
            }
        },
        "need_rerank": {
            "type": "choice",
            "instructions": "Should candidate passages be refined with a Cross-Encoder reranker for higher precision?",
            "criteria": {
                "yes": "Yes — nuanced, multi-part, comparative, or precision-sensitive question.",
                "no": "No — trivial greeting or very broad overview where coarse vector search suffices."
            }
        }
    })
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn is_number(v: &Value) -> bool {
    v.is_number() && v.as_f64().is_some_and(f64::is_finite)
}

/// Model verdict from `route_query` (`decision_client.py`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRoute {
    /// Model recommends graph.
    pub use_graph: bool,
    /// Model recommends BM25.
    pub use_bm25: bool,
    /// Model recommends rerank.
    pub use_rerank: bool,
    /// Raw `{need_graph: {choice, confidence}, ...}` verdicts (rounded to 4 decimals).
    pub raw: Map<String, Value>,
    /// Service-reported latency in ms, when numeric.
    pub decision_ms: Option<Value>,
}

/// Ask the configured Decision service which channels to use (`route_query`).
pub async fn route_query_with(
    cfg: &DecisionConfig,
    question: &str,
    bm25_available: bool,
    graph_available: bool,
    rerank_available: bool,
) -> Option<ModelRoute> {
    if cfg.url.as_deref().unwrap_or("").trim().is_empty() || question.is_empty() {
        return None;
    }
    let truncated: String = question.chars().take(1500).collect();
    let data = post_decide_with(cfg, &format!("User query: {truncated}"), &route_questions()).await?;
    let answers = data.get("answers")?.as_object()?;
    let mut raw = Map::new();
    for key in ["need_graph", "need_bm25", "need_rerank"] {
        let item = answers.get(key)?.as_object()?;
        let choice = item.get("choice")?.as_str()?;
        if !matches!(choice, "yes" | "no") {
            return None;
        }
        let confidence = item.get("confidence").filter(|v| is_number(v)).and_then(Value::as_f64).unwrap_or(0.0);
        if !(0.0..=1.0).contains(&confidence) {
            return None;
        }
        raw.insert(key.to_string(), json!({ "choice": choice, "confidence": round4(confidence) }));
    }
    let want = |key: &str| raw.get(key).and_then(|v| v.get("choice")).and_then(Value::as_str) == Some("yes");
    Some(ModelRoute {
        use_graph: want("need_graph") && graph_available,
        use_bm25: want("need_bm25") && bm25_available,
        use_rerank: want("need_rerank") && rerank_available,
        raw,
        decision_ms: data.get("ms").filter(|v| is_number(v)).cloned(),
    })
}

fn kinship_regex() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)父亲|母亲|爸|爹|娘亲|亲属|亲戚|姻亲|儿媳|媳妇|岳父|岳母|女婿|公公|婆婆|丈夫|妻子|夫妻|婚姻|儿子|女儿|子女|兄弟|姐妹|兄妹|亲子|父子|母子|祖父|祖母|爷爷|奶奶|\b(?:father|mother|parents?|daughter|son|siblings?|brother|sister|spouse|wife|husband|in-laws?|kinship)\b",
        )
        .expect("kinship regex")
    })
}

fn relation_regex() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)什么关系|什么联系|有何关联|有何关系|之间的?关系|关系如何|关系是|关系[吗呢？?]|谁和谁|从属|隶属|上下级|上级是谁|依赖关系|关联路径|共同(?:认识|参与|创办)|\b(?:relationship[s]?|related to|connection between|connected to|reports? to|depends? on|links? between)\b",
        )
        .expect("relation regex")
    })
}

/// `relationship_intent(question)` — returns `"kinship"`, `"relationship"` or `None`.
pub fn relationship_intent(question: &str) -> Option<&'static str> {
    if kinship_regex().is_match(question) {
        Some("kinship")
    } else if relation_regex().is_match(question) {
        Some("relationship")
    } else {
        None
    }
}

/// Effective routing decision returned in `routing_decision` (feat `select_channels` + `core_logic`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelSelection {
    /// `"model"` | `"manual"` | `"fallback"` | `"unconfigured"`.
    pub route_source: String,
    /// `"kinship"` | `"relationship"` | `"model"` | `"manual"` | `"skipped"`.
    pub graph_reason: String,
    /// Whether graph context is requested after routing.
    pub use_graph: bool,
    /// Whether BM25 is enabled after routing.
    pub use_bm25: bool,
    /// Whether reranking is enabled after routing.
    pub use_rerank: bool,
    /// `"applied"` | `"fallback"` | `"unavailable"` | `"skipped"`.
    pub rerank_status: String,
    /// `"hit"` | `"no_match"` | `"unavailable"` | `"skipped"` (filled after graph lookup).
    pub graph_status: String,
    /// Model's raw per-question answers when Decision model ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<Map<String, Value>>,
    /// Model latency reported by Decision service.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision_ms: Option<Value>,
}

/// Input parameters for `select_channels` (`decision_client.py`).
#[derive(Debug, Clone, Copy)]
pub struct SelectChannelsInput<'a> {
    /// Whether automatic channel routing is requested (`auto_route`).
    pub auto: bool,
    /// Explicit `use_bm25` request flag.
    pub bm25: bool,
    /// Explicit `use_graph` request flag.
    pub graph: bool,
    /// Explicit `use_rerank` request flag (`None` = decide by availability/model).
    pub rerank: Option<bool>,
    /// Whether the tenant corpus has a BM25 index available.
    pub bm25_available: bool,
    /// Whether the reranker service is configured.
    pub rerank_available: bool,
    /// Skip the remote Decision call (fallback local routing only).
    pub skip_remote: bool,
    /// The user's question text.
    pub question: &'a str,
}

/// Port of `decision_client.select_channels`. Returns the selection and the
/// model verdict's raw answers (if any) for compatibility with legacy consumers.
pub async fn select_channels_with(cfg: &DecisionConfig, input: &SelectChannelsInput<'_>) -> ChannelSelection {
    let mut model: Option<ModelRoute> = None;
    let mut intent: Option<&str> = None;
    let mut source = "manual";
    if input.auto {
        intent = relationship_intent(input.question);
        source = "unconfigured";
        if !cfg.url.as_deref().unwrap_or("").trim().is_empty() {
            if input.skip_remote {
                source = "fallback";
            } else {
                model = route_query_with(cfg, input.question, input.bm25_available, true, input.rerank_available).await;
                source = if model.is_some() { "model" } else { "fallback" };
            }
        }
    }

    let graph_reason = if input.graph {
        "manual"
    } else if model.as_ref().is_some_and(|m| m.use_graph) {
        "model"
    } else {
        intent.unwrap_or("skipped")
    };
    let auto_bm25 = model.as_ref().map_or(intent.is_some(), |m| m.use_bm25) || intent.is_some();
    let want_rerank = match input.rerank {
        Some(r) => r,
        None => model.as_ref().map_or(input.rerank_available, |m| m.use_rerank),
    };
    let (raw, decision_ms) = match model {
        Some(m) => (Some(m.raw), m.decision_ms),
        None => (None, None),
    };
    ChannelSelection {
        route_source: source.to_string(),
        graph_reason: graph_reason.to_string(),
        use_graph: graph_reason != "skipped",
        use_bm25: input.bm25 || (auto_bm25 && input.bm25_available),
        use_rerank: want_rerank && input.rerank_available,
        rerank_status: if want_rerank && !input.rerank_available { "unavailable" } else { "skipped" }.to_string(),
        graph_status: "skipped".to_string(),
        raw,
        decision_ms,
    }
}

/// Verify a generated answer with claim-level grounding (`grounding.verify`).
pub async fn check_groundedness(
    cfg: &DecisionConfig,
    question: &str,
    context: &str,
    answer: &str,
    documents: Option<&[crate::fusion::FusedDoc]>,
    graph_summary: Option<&str>,
) -> Option<GroundingReport> {
    if cfg.url.as_deref().unwrap_or("").trim().is_empty() || answer.is_empty() {
        return None;
    }
    let cfg = cfg.clone();
    let decide: std::sync::Arc<crate::grounding::DecideFn<'_>> =
        std::sync::Arc::new(move |state: &str, questions: Value| {
            let cfg = cfg.clone();
            Box::pin(async move { post_decide_with(&cfg, state, &questions).await })
        });
    Some(
        crate::grounding::verify_with(
            question,
            context,
            answer,
            documents,
            graph_summary,
            crate::grounding::max_calls_from_env(),
            decide,
        )
        .await,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relationship_intent_matches_python_examples() {
        assert_eq!(relationship_intent("谁是 Isa 的母亲？"), Some("kinship"));
        assert_eq!(relationship_intent("A 和 B 是什么关系？"), Some("relationship"));
        assert_eq!(relationship_intent("小红和小林他爸是什么关系"), Some("kinship"));
        assert_eq!(relationship_intent("What is the relationship between X and Y?"), Some("relationship"));
        assert_eq!(relationship_intent("Where is the river?"), None);
    }

    #[tokio::test]
    async fn select_channels_without_decision_matches_python() {
        let cfg = DecisionConfig {
            url: None,
            api_key: crate::config::Secret::default(),
            timeout: Duration::from_secs(1),
            max_retries: 0,
        };
        let sel = select_channels_with(
            &cfg,
            &SelectChannelsInput {
                auto: true,
                bm25: false,
                graph: false,
                rerank: None,
                bm25_available: true,
                rerank_available: false,
                skip_remote: false,
                question: "谁是 Isa 的母亲？",
            },
        )
        .await;
        assert_eq!(sel.route_source, "unconfigured");
        assert_eq!(sel.graph_reason, "kinship");
        assert!(sel.use_graph && sel.use_bm25 && !sel.use_rerank);
        assert_eq!(sel.rerank_status, "skipped");

        let manual = select_channels_with(
            &cfg,
            &SelectChannelsInput {
                auto: false,
                bm25: false,
                graph: false,
                rerank: Some(true),
                bm25_available: true,
                rerank_available: false,
                skip_remote: false,
                question: "A 和 B 是什么关系？",
            },
        )
        .await;
        assert_eq!(manual.route_source, "manual");
        assert!(!manual.use_graph);
        assert_eq!(manual.rerank_status, "unavailable");
    }
}
