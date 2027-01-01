//! Nemotron decision client: routing and groundedness verdicts.
//!
//! Both capabilities are optional and fail open: when the service is not
//! configured, returns 413/422, fails, or does not answer within
//! `DECISION_TIMEOUT`, the caller gets `None` and keeps its defaults.
//!
//! `DECISION_TIMEOUT` is the budget for *all* attempts together. Retries only
//! happen for 429 / 503 and only while enough of the budget is left for another
//! request plus its backoff; backoff is exponential with jitter.

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{body_snippet, build_client, json_headers};
use crate::config::DecisionConfig;
use crate::error::ApiResult;

/// Smallest per-attempt timeout; the remaining budget is never squeezed below it.
const MIN_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(250);
/// Base and cap of the retry backoff.
const BACKOFF_BASE_MS: u64 = 60;
const BACKOFF_MAX_MS: u64 = 400;

/// The routing questions, copied from `decision_client.route_query`.
pub fn routing_questions() -> Value {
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

/// The groundedness question, copied from `decision_client.check_groundedness`.
pub fn groundedness_questions() -> Value {
    json!({
        "groundedness": {
            "type": "choice",
            "instructions": "Is the Generated Answer factually supported by the Retrieved Evidence without hallucinated claims?",
            "criteria": {
                "grounded": "All key claims in the answer are supported by the retrieved evidence (or the answer honestly states evidence is insufficient).",
                "partial": "Mostly supported, with minor extrapolation beyond the retrieved evidence.",
                "ungrounded": "Contains fabricated facts or contradicts the retrieved evidence."
            }
        }
    })
}

/// The routing verdict, with the effective flags already AND-ed with availability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingDecision {
    /// Use the knowledge graph.
    pub use_graph: bool,
    /// Use lexical search.
    pub use_bm25: bool,
    /// Use the cross-encoder reranker.
    pub use_rerank: bool,
    /// Per-question choice and confidence.
    pub raw: Map<String, Value>,
    /// Decision latency reported by the service, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_ms: Option<f64>,
}

/// The groundedness verdict.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Groundedness {
    /// `grounded` | `partial` | `ungrounded` | `unknown`.
    pub verdict: String,
    /// Confidence in the verdict.
    pub confidence: f64,
    /// Per-choice probabilities, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<Value>,
    /// Decision latency reported by the service, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision_ms: Option<f64>,
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn decision_ms(body: &Value) -> Option<f64> {
    body.get("ms").and_then(Value::as_f64).filter(|ms| ms.is_finite())
}

/// Parse a routing response into a verdict. Returns `None` when the body has no
/// `answers` object, which the caller treats as "no decision".
pub fn parse_routing(
    body: &Value,
    bm25_available: bool,
    graph_available: bool,
    rerank_available: bool,
) -> Option<RoutingDecision> {
    let answers = body.get("answers").and_then(Value::as_object)?;
    let choice = |key: &str| -> bool {
        answers
            .get(key)
            .and_then(|answer| answer.get("choice"))
            .and_then(Value::as_str)
            .is_some_and(|choice| choice == "yes")
    };
    let mut raw = Map::new();
    for (key, answer) in answers {
        let confidence = answer
            .get("confidence")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .unwrap_or(0.0);
        raw.insert(
            key.clone(),
            json!({ "choice": answer.get("choice").cloned().unwrap_or(Value::Null), "confidence": round4(confidence) }),
        );
    }
    Some(RoutingDecision {
        use_graph: choice("need_graph") && graph_available,
        use_bm25: choice("need_bm25") && bm25_available,
        use_rerank: choice("need_rerank") && rerank_available,
        raw,
        decision_ms: decision_ms(body),
    })
}

/// Parse a groundedness response. Returns `None` when `answers.groundedness` is absent.
pub fn parse_groundedness(body: &Value) -> Option<Groundedness> {
    let answer = body.get("answers")?.get("groundedness")?;
    let confidence = answer
        .get("confidence")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
        .unwrap_or(0.0);
    Some(Groundedness {
        verdict: answer
            .get("choice")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        confidence: round4(confidence),
        probabilities: answer.get("probabilities").cloned(),
        decision_ms: decision_ms(body),
    })
}

/// What the decision service answered on one attempt.
enum Attempt {
    /// 200 with a JSON body.
    Body(Value),
    /// Retryable (429 / 503).
    Retry(String),
    /// Final failure: any other status, a transport error, or a malformed body.
    Failed(String),
}

/// Client for the decision service.
pub struct DecisionClient {
    config: DecisionConfig,
    http: reqwest::Client,
}

impl DecisionClient {
    /// Build the client from configuration.
    pub fn new(config: DecisionConfig) -> ApiResult<Self> {
        // The per-request timeout is always set from the remaining budget, so
        // the client-level timeout is only a backstop.
        let http = build_client(config.timeout)?;
        Ok(Self { config, http })
    }

    /// `true` when a URL is configured.
    pub fn is_configured(&self) -> bool {
        self.config.is_configured()
    }

    /// Decide which retrieval channels to use. `None` means "keep the defaults".
    pub async fn route_query(
        &self,
        question: &str,
        bm25_available: bool,
        graph_available: bool,
        rerank_available: bool,
    ) -> Option<RoutingDecision> {
        if !self.is_configured() || question.is_empty() {
            return None;
        }
        let state = format!("User query: {}", crate::util::truncate_chars(question, 1500));
        let body = self.decide(&state, &routing_questions()).await?;
        parse_routing(&body, bm25_available, graph_available, rerank_available)
    }

    /// Verify that `answer` is supported by `context`. `None` means "not checked".
    pub async fn check_groundedness(&self, question: &str, context: &str, answer: &str) -> Option<Groundedness> {
        if !self.is_configured() || answer.is_empty() || context.is_empty() {
            return None;
        }
        let state = format!(
            "Question: {}\n\nRetrieved Evidence:\n{}\n\nGenerated Answer:\n{}",
            crate::util::truncate_chars(question, 600),
            crate::util::truncate_chars(context, 5000),
            crate::util::truncate_chars(answer, 1500),
        );
        let body = self.decide(&state, &groundedness_questions()).await?;
        parse_groundedness(&body)
    }

    /// POST `{state, questions}` with retries inside the total budget.
    async fn decide(&self, state: &str, questions: &Value) -> Option<Value> {
        let url = self.config.url.as_deref()?;
        let headers = match json_headers(&self.config.api_key) {
            Ok(headers) => headers,
            Err(error) => {
                tracing::warn!(error = %error, "decision client misconfigured; skipping decision step");
                return None;
            }
        };
        let payload = json!({ "state": state, "questions": questions });
        let started = Instant::now();
        let budget = self.config.timeout;

        for attempt in 0..=self.config.max_retries {
            let elapsed = started.elapsed();
            let remaining = budget.checked_sub(elapsed).unwrap_or_default();
            let is_last = attempt == self.config.max_retries;
            if !is_last {
                let backoff = crate::util::backoff_with_jitter(attempt, BACKOFF_BASE_MS, BACKOFF_MAX_MS);
                if remaining < backoff + MIN_ATTEMPT_TIMEOUT {
                    tracing::debug!(attempt, "decision budget exhausted; not retrying");
                    break;
                }
            }
            let attempt_timeout = if is_last {
                remaining
            } else {
                remaining.saturating_sub(backoff_floor(attempt)).max(MIN_ATTEMPT_TIMEOUT)
            };
            if attempt_timeout.is_zero() {
                break;
            }

            match self.attempt(url, &headers, &payload, attempt_timeout).await {
                Attempt::Body(body) => return Some(body),
                Attempt::Retry(reason) => {
                    tracing::warn!(attempt, reason = %reason, "decision call throttled; retrying");
                    if !is_last {
                        tokio::time::sleep(crate::util::backoff_with_jitter(
                            attempt,
                            BACKOFF_BASE_MS,
                            BACKOFF_MAX_MS,
                        ))
                        .await;
                    }
                }
                Attempt::Failed(reason) => {
                    tracing::warn!(reason = %reason, "decision API call failed; skipping decision step");
                    return None;
                }
            }
        }
        tracing::warn!("decision API did not answer within its budget; skipping decision step");
        None
    }

    async fn attempt(
        &self,
        url: &str,
        headers: &reqwest::header::HeaderMap,
        payload: &Value,
        timeout: Duration,
    ) -> Attempt {
        let response = self
            .http
            .post(url)
            .headers(headers.clone())
            .timeout(timeout)
            .json(payload)
            .send()
            .await;
        let response = match response {
            Ok(response) => response,
            Err(err) => return Attempt::Failed(err.to_string()),
        };
        let status = response.status();
        if status.is_success() {
            return match response.json::<Value>().await {
                Ok(body) => Attempt::Body(body),
                Err(err) => Attempt::Failed(format!("invalid JSON body: {err}")),
            };
        }
        let snippet = body_snippet(&response.text().await.unwrap_or_default());
        let reason = format!("HTTP {status}: {snippet}");
        match status.as_u16() {
            429 | 503 => Attempt::Retry(reason),
            _ => Attempt::Failed(reason),
        }
    }
}

/// Deterministic lower bound of the backoff for `attempt`, used for budgeting.
fn backoff_floor(attempt: u32) -> Duration {
    let capped = BACKOFF_BASE_MS
        .saturating_mul(1u64 << attempt.min(6))
        .min(BACKOFF_MAX_MS);
    Duration::from_millis(capped / 2)
}

/// Convenience alias so callers can hold any client behind `Arc`.
pub type SharedDecisionClient = Arc<DecisionClient>;

#[cfg(test)]
mod tests {
    use super::*;

    fn answers(pairs: &[(&str, &str, f64)]) -> Value {
        let mut map = Map::new();
        for (key, choice, confidence) in pairs {
            map.insert((*key).to_string(), json!({ "choice": choice, "confidence": confidence }));
        }
        json!({ "answers": map, "ms": 75 })
    }

    #[test]
    fn routing_flags_are_anded_with_availability() {
        let body = answers(&[
            ("need_graph", "yes", 0.9),
            ("need_bm25", "yes", 0.8),
            ("need_rerank", "no", 0.7),
        ]);
        let decision = parse_routing(&body, true, true, true).unwrap();
        assert!(decision.use_graph);
        assert!(decision.use_bm25);
        assert!(!decision.use_rerank);
        assert_eq!(decision.raw["need_graph"]["confidence"], 0.9);
        assert_eq!(decision.decision_ms, Some(75.0));

        let decision = parse_routing(&body, false, false, true).unwrap();
        assert!(!decision.use_graph);
        assert!(!decision.use_bm25);
        assert!(!decision.use_rerank, "rerank was not wanted");
    }

    #[test]
    fn routing_requires_an_answers_object() {
        assert!(parse_routing(&json!({}), true, true, true).is_none());
        assert!(parse_routing(&json!({ "answers": [] }), true, true, true).is_none());
    }

    #[test]
    fn missing_answers_default_to_no() {
        let body = answers(&[("need_graph", "yes", 1.0)]);
        let decision = parse_routing(&body, true, true, true).unwrap();
        assert!(decision.use_graph);
        assert!(!decision.use_bm25);
        assert!(!decision.use_rerank);
    }

    #[test]
    fn groundedness_parsing() {
        let body = json!({
            "answers": { "groundedness": { "choice": "partial", "confidence": 0.123456, "probabilities": { "grounded": 0.4 } } },
            "ms": 80
        });
        let verdict = parse_groundedness(&body).unwrap();
        assert_eq!(verdict.verdict, "partial");
        assert_eq!(verdict.confidence, 0.1235);
        assert_eq!(verdict.decision_ms, Some(80.0));
        assert!(verdict.probabilities.is_some());

        let unknown = json!({ "answers": { "groundedness": {} } });
        assert_eq!(parse_groundedness(&unknown).unwrap().verdict, "unknown");
        assert!(parse_groundedness(&json!({ "answers": {} })).is_none());
        assert!(parse_groundedness(&json!({})).is_none());
    }

    #[test]
    fn question_texts_match_the_python_client() {
        let routing = routing_questions();
        assert_eq!(routing["need_graph"]["type"], "choice");
        assert!(routing["need_graph"]["criteria"]["yes"].as_str().unwrap().contains("multi-hop"));
        assert!(routing["need_bm25"]["instructions"].as_str().unwrap().contains("BM25"));
        assert!(routing["need_rerank"]["criteria"]["no"].as_str().unwrap().contains("greeting"));
        let groundedness = groundedness_questions();
        assert!(groundedness["groundedness"]["criteria"]["ungrounded"].is_string());
    }

    #[test]
    fn backoff_floor_is_bounded() {
        for attempt in 0..8 {
            assert!(backoff_floor(attempt) <= Duration::from_millis(BACKOFF_MAX_MS / 2));
        }
    }
}
