//! NVIDIA Nemotron decision router client.
//!
//! The decision API answers a handful of multiple-choice questions about a
//! state string in a single forward pass (~75ms, zero output tokens). Every
//! method here is fail-open: it returns `None` rather than an error, because
//! the caller always has a sensible default (hybrid retrieval, no rerank, ...).
//!
//! Transient statuses (429, 503) and transport failures are retried with
//! bounded exponential backoff plus jitter, never exceeding the total
//! `DECISION_TIMEOUT` budget. 413 and 422 fail fast.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::config::DecisionConfig;
use crate::error::ModelError;
use crate::http;

const SERVICE: &str = "decision";

/// First backoff delay; each retry multiplies it by [`BACKOFF_FACTOR`].
const BACKOFF_BASE: Duration = Duration::from_millis(120);
/// Growth factor between retries (120ms, 300ms, 750ms, ...).
const BACKOFF_FACTOR: f64 = 2.5;
/// Upper bound for a single backoff delay.
const BACKOFF_CAP: Duration = Duration::from_millis(1200);
/// Fraction of a backoff delay that jitter may add or remove.
const BACKOFF_JITTER: f64 = 0.25;
/// Share of the remaining budget granted to the first attempt, so that at
/// least one retry stays possible.
const FIRST_ATTEMPT_SHARE: f64 = 0.6;
/// A retry is only worth making if this much budget remains after the backoff.
const MIN_ATTEMPT: Duration = Duration::from_millis(50);

/// One answer to one question.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionAnswer {
    /// The chosen criterion key (for example `"yes"` or `"grounded"`).
    pub choice: String,
    /// Confidence in `0.0..=1.0`; defaults to `0.0` when absent.
    pub confidence: f64,
    /// Per-choice probabilities when the service provides them.
    pub probabilities: Option<Value>,
}

/// Raw result of one `/decide` call.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionResult {
    /// Answers keyed by question name.
    pub answers: BTreeMap<String, DecisionAnswer>,
    /// Server-side latency in milliseconds, when reported.
    pub ms: Option<f64>,
    /// Token usage, when reported.
    pub usage: Option<Value>,
    /// Number of HTTP attempts made, including the successful one.
    pub attempts: u32,
}

impl DecisionResult {
    /// Look up the answer to a question.
    pub fn answer(&self, question: &str) -> Option<&DecisionAnswer> {
        self.answers.get(question)
    }

    /// True when the answer to `question` chose `choice`.
    pub fn chose(&self, question: &str, choice: &str) -> bool {
        self.answer(question).is_some_and(|a| a.choice == choice)
    }
}

/// Per-question summary kept in [`RouteDecision`].
#[derive(Debug, Clone, PartialEq)]
pub struct RouteChoice {
    /// The raw choice (`"yes"` / `"no"`).
    pub choice: String,
    /// Confidence rounded to four decimals.
    pub confidence: f64,
}

/// Adaptive retrieval routing decision.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecision {
    /// Use knowledge-graph retrieval (wants graph *and* graph is available).
    pub use_graph: bool,
    /// Use BM25 lexical retrieval.
    pub use_bm25: bool,
    /// Rerank the fused candidates.
    pub use_rerank: bool,
    /// Raw answers, for observability.
    pub raw: BTreeMap<String, RouteChoice>,
    /// Server-side latency in milliseconds.
    pub decision_ms: Option<f64>,
}

/// Groundedness verdict for a generated answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Groundedness {
    /// `"grounded"`, `"partial"`, `"ungrounded"` or `"unknown"`.
    pub verdict: String,
    /// Confidence rounded to four decimals.
    pub confidence: f64,
    /// Per-choice probabilities when reported.
    pub probabilities: Option<Value>,
    /// Server-side latency in milliseconds.
    pub decision_ms: Option<f64>,
}

/// The subset of an entity needed for a duplicate check.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EntitySummary {
    /// Canonical name.
    pub name: String,
    /// Entity type.
    pub entity_type: String,
    /// Known aliases.
    pub aliases: Vec<String>,
    /// Free-text description.
    pub description: String,
}

/// Verdict on whether two entities are the same real-world thing.
#[derive(Debug, Clone, PartialEq)]
pub struct DuplicateDecision {
    /// True when the two entities are duplicates.
    pub are_duplicates: bool,
    /// Confidence rounded to four decimals.
    pub confidence: f64,
    /// Human-readable explanation.
    pub reasoning: String,
    /// The longer of the two names, suggested as the canonical one.
    pub suggested_name: String,
}

/// Fail-open client for the decision API.
#[derive(Debug, Clone)]
pub struct DecisionClient {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    http: reqwest::Client,
    url: Option<String>,
    api_key: crate::config::Secret,
    budget: Duration,
    max_retries: u32,
}

/// Why a single attempt ended.
enum Attempt {
    /// A usable answer.
    Done(DecisionResult),
    /// Retryable: 429, 503 or a transport failure.
    Retry(String),
    /// Not retryable: 413/422, other statuses, or a malformed body.
    Fail(String),
}

impl DecisionClient {
    /// Build the client from environment variables.
    pub fn from_env() -> Result<Self, ModelError> {
        Self::new(DecisionConfig::from_env())
    }

    /// Build the client from an explicit configuration.
    pub fn new(cfg: DecisionConfig) -> Result<Self, ModelError> {
        let inner = Inner {
            // Per-request timeout is set per attempt from the remaining budget.
            http: http::build_client(SERVICE, cfg.timeout)?,
            url: cfg
                .url
                .map(|u| u.trim().to_string())
                .filter(|u| !u.is_empty()),
            api_key: cfg.api_key,
            budget: cfg.timeout,
            max_retries: cfg.max_retries,
        };
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// True when `DECISION_API_URL` is set.
    pub fn is_configured(&self) -> bool {
        self.inner.url.is_some()
    }

    /// Total wall-clock budget for one [`DecisionClient::decide`] call.
    pub fn budget(&self) -> Duration {
        self.inner.budget
    }

    /// Ask the decision API to answer `questions` about `state`.
    ///
    /// `questions` is the raw question map, for example
    /// `{"need_graph": {"type": "choice", "instructions": ..., "criteria": {...}}}`.
    ///
    /// Returns `None` when the client is unconfigured, the budget is exhausted,
    /// the service answers with a non-retryable status, or the body has no
    /// `answers` object. Never panics.
    pub async fn decide(&self, state: &str, questions: Value) -> Option<DecisionResult> {
        let url = self.inner.url.as_deref()?;
        let body = json!({ "state": state, "questions": questions });
        let deadline = Instant::now() + self.inner.budget;
        let max_attempts = self.inner.max_retries.saturating_add(1);

        for attempt in 1..=max_attempts {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                tracing::debug!(attempt, "decision budget exhausted before attempt");
                return None;
            }
            let attempt_timeout = if attempt == 1 {
                let share = remaining.mul_f64(FIRST_ATTEMPT_SHARE);
                // Never grant more than what is left, even when the budget is tiny.
                if share < MIN_ATTEMPT {
                    remaining.min(MIN_ATTEMPT)
                } else {
                    share
                }
            } else {
                remaining
            };

            match self.attempt(url, &body, attempt, attempt_timeout).await {
                Attempt::Done(result) => return Some(result),
                Attempt::Fail(reason) => {
                    tracing::debug!(attempt, %reason, "decision call failed; not retrying");
                    return None;
                }
                Attempt::Retry(reason) => {
                    if attempt == max_attempts {
                        tracing::warn!(attempts = attempt, %reason, "decision call exhausted retries");
                        return None;
                    }
                    let left = deadline.saturating_duration_since(Instant::now());
                    let delay = backoff_delay(attempt);
                    // Leave room for the retry to do at least some work before the deadline.
                    if left <= delay + MIN_ATTEMPT {
                        tracing::warn!(attempt, %reason, "decision call failed; no budget left to retry");
                        return None;
                    }
                    tracing::debug!(attempt, %reason, ?delay, "decision call failed; retrying");
                    tokio::time::sleep(delay).await;
                }
            }
        }
        None
    }

    /// Decide which retrieval channels a query benefits from.
    ///
    /// Mirrors `route_query` in the Python `decision_client.py`: three
    /// yes/no choice questions (`need_graph`, `need_bm25`, `need_rerank`).
    /// A channel is enabled only when the router wants it *and* the caller
    /// says it is available.
    pub async fn route_query(
        &self,
        question: &str,
        bm25_available: bool,
        graph_available: bool,
        rerank_available: bool,
    ) -> Option<RouteDecision> {
        if !self.is_configured() || question.is_empty() {
            return None;
        }
        let state = format!("User query: {}", head_chars(question, 1500));
        let result = self.decide(&state, routing_questions()).await?;

        let want = |name: &str| result.chose(name, "yes");
        let raw = result
            .answers
            .iter()
            .map(|(name, answer)| {
                (
                    name.clone(),
                    RouteChoice {
                        choice: answer.choice.clone(),
                        confidence: round4(answer.confidence),
                    },
                )
            })
            .collect();

        Some(RouteDecision {
            use_graph: want("need_graph") && graph_available,
            use_bm25: want("need_bm25") && bm25_available,
            use_rerank: want("need_rerank") && rerank_available,
            raw,
            decision_ms: result.ms,
        })
    }

    /// Verify whether `answer` is supported by `context`.
    pub async fn check_groundedness(
        &self,
        question: &str,
        context: &str,
        answer: &str,
    ) -> Option<Groundedness> {
        if !self.is_configured() || answer.is_empty() || context.is_empty() {
            return None;
        }
        let state = format!(
            "Question: {}\n\nRetrieved Evidence:\n{}\n\nGenerated Answer:\n{}",
            head_chars(question, 600),
            head_chars(context, 5000),
            head_chars(answer, 1500)
        );
        let questions = json!({
            "groundedness": {
                "type": "choice",
                "instructions": "Is the Generated Answer factually supported by the Retrieved Evidence without hallucinated claims?",
                "criteria": {
                    "grounded": "All key claims in the answer are supported by the retrieved evidence (or the answer honestly states evidence is insufficient).",
                    "partial": "Mostly supported, with minor extrapolation beyond the retrieved evidence.",
                    "ungrounded": "Contains fabricated facts or contradicts the retrieved evidence.",
                },
            }
        });
        let result = self.decide(&state, questions).await?;
        let answer = result.answer("groundedness")?;
        Some(Groundedness {
            verdict: answer.choice.clone(),
            confidence: round4(answer.confidence),
            probabilities: answer.probabilities.clone(),
            decision_ms: result.ms,
        })
    }

    /// Decide whether two entities are duplicates before paying for an LLM call.
    pub async fn decide_entity_duplicate(
        &self,
        entity1: &EntitySummary,
        entity2: &EntitySummary,
    ) -> Option<DuplicateDecision> {
        if !self.is_configured() {
            return None;
        }
        let state = format!(
            "Entity A: name={}, type={}, aliases={:?}, desc={}\nEntity B: name={}, type={}, aliases={:?}, desc={}",
            entity1.name,
            entity1.entity_type,
            entity1.aliases,
            entity1.description,
            entity2.name,
            entity2.entity_type,
            entity2.aliases,
            entity2.description,
        );
        let questions = json!({
            "same_entity": {
                "type": "choice",
                "instructions": "Do Entity A and Entity B refer to the exact same real-world person, organization, place, or concept?",
                "criteria": {
                    "yes": "Yes, same real-world entity (e.g., alias, nickname, abbreviation, or spelling variant).",
                    "no": "No, distinct entities (e.g., different people, parent vs child, or merely related terms).",
                },
            }
        });
        let result = self.decide(&state, questions).await?;
        let answer = result.answer("same_entity")?;
        let suggested_name = if entity1.name.chars().count() >= entity2.name.chars().count() {
            entity1.name.clone()
        } else {
            entity2.name.clone()
        };
        let ms = result.ms.unwrap_or(0.0);
        Some(DuplicateDecision {
            are_duplicates: answer.choice == "yes",
            confidence: round4(answer.confidence),
            reasoning: format!("NVIDIA Nemotron-3.5-Decision-8B fast verdict ({ms}ms)"),
            suggested_name,
        })
    }

    /// One attempt, bounded by a single `timeout` covering both the request
    /// and reading the body.
    async fn attempt(&self, url: &str, body: &Value, attempt: u32, timeout: Duration) -> Attempt {
        let req = http::bearer(self.inner.http.post(url), &self.inner.api_key).json(body);
        let outcome = tokio::time::timeout(timeout, async {
            let resp = req.send().await?;
            let status = resp.status();
            let bytes = resp.bytes().await?;
            Ok::<_, reqwest::Error>((status, bytes))
        })
        .await;

        let (status, bytes) = match outcome {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) => return Attempt::Retry(format!("transport error: {err}")),
            Err(_) => return Attempt::Retry(format!("attempt timed out after {timeout:?}")),
        };

        let code = status.as_u16();
        if !status.is_success() {
            let body = http::truncate(&String::from_utf8_lossy(&bytes));
            let reason = format!("HTTP {code}: {body}");
            return if code == 429 || code == 503 {
                Attempt::Retry(reason)
            } else {
                Attempt::Fail(reason)
            };
        }

        match parse_result(&bytes, attempt) {
            Ok(result) => Attempt::Done(result),
            Err(reason) => Attempt::Fail(reason),
        }
    }
}

/// The three routing questions, copied from the Python `decision_client.py`.
pub fn routing_questions() -> Value {
    json!({
        "need_graph": {
            "type": "choice",
            "instructions": "Does answering this user query benefit from Knowledge Graph entity relationships or multi-hop reasoning?",
            "criteria": {
                "yes": "Yes — asks about relationships, family/team hierarchy, conflicts, dependencies, connections, or multi-hop entity links.",
                "no": "No — straightforward definition, summary, or single-passage factual lookup.",
            },
        },
        "need_bm25": {
            "type": "choice",
            "instructions": "Does this query contain exact names, codes, identifiers, or specific keywords where BM25 lexical matching helps?",
            "criteria": {
                "yes": "Yes — contains proper nouns, person/system names, error codes, numbers, or exact domain terms.",
                "no": "No — purely conceptual, open-ended, or paraphrased semantic question.",
            },
        },
        "need_rerank": {
            "type": "choice",
            "instructions": "Should candidate passages be refined with a Cross-Encoder reranker for higher precision?",
            "criteria": {
                "yes": "Yes — nuanced, multi-part, comparative, or precision-sensitive question.",
                "no": "No — trivial greeting or very broad overview where coarse vector search suffices.",
            },
        }
    })
}

/// Parse a decision response body into a [`DecisionResult`].
fn parse_result(bytes: &[u8], attempts: u32) -> Result<DecisionResult, String> {
    let root: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("body is not valid JSON: {e}"))?;
    let answers = root
        .get("answers")
        .and_then(Value::as_object)
        .ok_or_else(|| "body has no `answers` object".to_string())?;

    let mut parsed = BTreeMap::new();
    for (name, raw) in answers {
        let Some(obj) = raw.as_object() else {
            continue;
        };
        let choice = obj
            .get("choice")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let confidence = obj
            .get("confidence")
            .and_then(Value::as_f64)
            .filter(|c| c.is_finite())
            .unwrap_or(0.0);
        parsed.insert(
            name.clone(),
            DecisionAnswer {
                choice,
                confidence,
                probabilities: obj.get("probabilities").cloned(),
            },
        );
    }
    if parsed.is_empty() {
        return Err("`answers` contains no usable entries".to_string());
    }

    Ok(DecisionResult {
        answers: parsed,
        ms: root
            .get("ms")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite()),
        usage: root.get("usage").cloned(),
        attempts,
    })
}

/// Backoff for the retry that follows attempt `attempt` (1-based).
fn backoff_delay(attempt: u32) -> Duration {
    http::backoff_delay(
        attempt,
        BACKOFF_BASE,
        BACKOFF_CAP,
        BACKOFF_FACTOR,
        BACKOFF_JITTER,
    )
}

/// First `max_chars` characters of `text`, on a character (not byte) boundary.
fn head_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backoff_grows_and_stays_capped() {
        for attempt in 1..=6 {
            let delay = backoff_delay(attempt);
            assert!(
                delay >= Duration::from_millis(90),
                "attempt {attempt}: {delay:?}"
            );
            assert!(
                delay <= BACKOFF_CAP.mul_f64(1.0 + BACKOFF_JITTER),
                "attempt {attempt}: {delay:?}"
            );
        }
        let first = backoff_delay(1).as_millis();
        let third = backoff_delay(3).as_millis();
        assert!(third > first);
    }

    #[test]
    fn head_chars_is_char_safe() {
        assert_eq!(head_chars("héllo", 3), "hél");
        assert_eq!(head_chars("短", 5), "短");
        assert_eq!(head_chars("abc", 0), "");
    }

    #[test]
    fn parse_result_requires_answers() {
        assert!(parse_result(br#"{"ms": 5}"#, 1).is_err());
        assert!(parse_result(br#"{"answers": {}}"#, 1).is_err());
        assert!(parse_result(b"not json", 1).is_err());
    }

    #[test]
    fn parse_result_fills_defaults() {
        let body = br#"{"answers": {"need_graph": {"choice": "yes", "confidence": 0.912345}},
                        "ms": 75, "usage": {"tokens": 3}}"#;
        let result = parse_result(body, 2).expect("valid");
        assert_eq!(result.attempts, 2);
        assert_eq!(result.ms, Some(75.0));
        assert!(result.chose("need_graph", "yes"));
        assert!(!result.chose("need_bm25", "yes"));
        let answer = result.answer("need_graph").expect("present");
        assert!((answer.confidence - 0.912_345).abs() < 1e-9);
        assert!(answer.probabilities.is_none());
        assert_eq!(result.usage, Some(json!({"tokens": 3})));
    }

    #[test]
    fn routing_questions_have_three_choice_questions() {
        let questions = routing_questions();
        let obj = questions.as_object().expect("object");
        assert_eq!(obj.len(), 3);
        for name in ["need_graph", "need_bm25", "need_rerank"] {
            let q = &obj[name];
            assert_eq!(q["type"], "choice");
            let criteria = q["criteria"].as_object().expect("criteria");
            assert!(criteria.contains_key("yes") && criteria.contains_key("no"));
            assert!(q["instructions"].as_str().is_some_and(|s| !s.is_empty()));
        }
    }

    #[test]
    fn round4_rounds() {
        assert_eq!(round4(0.123_456), 0.1235);
        assert_eq!(round4(0.0), 0.0);
    }
}
