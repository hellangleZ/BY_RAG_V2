//! Self-contained stateful black-box test harness for original BY_RAG parity.
//!
//! Does NOT use `tests/common/mod.rs` (owned by other suites). Spins up a real
//! Axum mock server on `127.0.0.1:0` implementing:
//! - OpenAI `/v1/embeddings` (deterministic token-hash vectors, full input log)
//! - OpenAI `/v1/responses` & `/v1/chat/completions` (FIFO queue + prompt routing,
//!   non-streaming JSON and SSE streaming)
//! - `/v1/rerank` (overlap ranking) and `/decide` (Nemotron scenarios)
//! - Stateful Qdrant (`/qdrant/collections/...`) with filter `must`, dot-product
//!   search, scroll and delete
//! - Stateful Neo4j HTTP (`/neo4j/db/neo4j/tx/commit`) over a tenant-isolated
//!   property graph supporting Python `graph_builder.py` and Rust Cypher templates
//!
//! The application under test runs on a real `TcpListener` via `axum::serve` so
//! multipart bodies, chunked transfers, form encoding and SSE are exercised over
//! real sockets.

#![allow(dead_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};

pub const TEST_SECRET: &str = "test-secret-key-with-at-least-32-bytes!!";
pub const TEST_PASSWORD: &str = "TestPass1";

// ============================================================================
// Deterministic embeddings
// ============================================================================

/// Tokenize text into lowercase Latin words and CJK unigrams/bigrams so that
/// overlapping words correlate and identical strings map to identical vectors.
pub fn embed_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut cjk_run: Vec<char> = Vec::new();
    let flush_latin = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            out.push(std::mem::take(cur).to_lowercase());
        }
    };
    let flush_cjk = |run: &mut Vec<char>, out: &mut Vec<String>| {
        for ch in run.iter() {
            out.push(ch.to_string());
        }
        for pair in run.windows(2) {
            out.push(pair.iter().collect::<String>());
        }
        run.clear();
    };
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            flush_cjk(&mut cjk_run, &mut tokens);
            current.push(ch);
        } else if ('\u{4e00}'..='\u{9fff}').contains(&ch) {
            flush_latin(&mut current, &mut tokens);
            cjk_run.push(ch);
        } else {
            flush_latin(&mut current, &mut tokens);
            flush_cjk(&mut cjk_run, &mut tokens);
        }
    }
    flush_latin(&mut current, &mut tokens);
    flush_cjk(&mut cjk_run, &mut tokens);
    tokens
}

fn fnv1a(s: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in s.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

/// Deterministic normalized embedding vector of dimension `dim`.
pub fn embed_vec(text: &str, dim: usize) -> Vec<f64> {
    let dim = dim.max(1);
    let mut vec = vec![0.0_f64; dim];
    let tokens = embed_tokens(text);
    if tokens.is_empty() {
        vec[0] = 1.0;
        return vec;
    }
    for token in &tokens {
        let h = fnv1a(token);
        let slot = (h % dim as u64) as usize;
        let sign = if (h >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        vec[slot] += sign;
    }
    // Small bias on slot 0 so two distinct non-overlapping strings are not orthogonal to zero.
    vec[0] += 0.01 * tokens.len() as f64;
    let norm: f64 = vec.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
    vec.iter().map(|v| (v / norm * 1e6).round() / 1e6).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn overlap_score(query: &str, doc: &str) -> f64 {
    let q: HashSet<String> = embed_tokens(query).into_iter().collect();
    let d: HashSet<String> = embed_tokens(doc).into_iter().collect();
    if q.is_empty() {
        return 0.0;
    }
    q.intersection(&d).count() as f64 / q.len() as f64
}

// ============================================================================
// Mock data model
// ============================================================================

#[derive(Clone, Debug)]
pub struct RecordedHttp {
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub body: Value,
    pub raw_body: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct QdrantPoint {
    pub id: Value,
    pub vector: Vec<f64>,
    pub payload: Value,
}

#[derive(Clone, Debug)]
pub struct NeoNode {
    pub tenant_id: String, // empty string == NULL (legacy Graphiti)
    pub name: String,
    pub ntype: String,
    pub description: String,
    pub aliases: Vec<String>,
    pub attributes_json: String,
    pub source: String,
    pub sources: Vec<String>,
    pub ontology: String,
    pub group_id: String,
    pub labels: Vec<String>,
    pub summary: String,
}

impl NeoNode {
    pub fn new(tenant_id: &str, name: &str, ntype: &str) -> Self {
        Self {
            tenant_id: tenant_id.to_string(),
            name: name.to_string(),
            ntype: if ntype.is_empty() { "Concept".to_string() } else { ntype.to_string() },
            description: String::new(),
            aliases: Vec::new(),
            attributes_json: String::new(),
            source: String::new(),
            sources: Vec::new(),
            ontology: "general:2.0".to_string(),
            group_id: String::new(),
            labels: Vec::new(),
            summary: String::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct NeoEdge {
    pub tenant_id: String,
    pub src: String,
    pub dst: String,
    pub rtype: String,
    pub label: String, // "RELATES" or "RELATES_TO"
    pub description: String,
    pub confidence: f64,
    pub source: String, // document source tag
    pub fact: String,
    pub group_id: String,
}

#[derive(Clone, Debug)]
pub struct ScriptedReply {
    pub status: u16,
    pub body: Value,
}

#[derive(Default)]
pub struct EmbeddingStats {
    pub call_count: usize,
    pub total_items: usize,
    pub all_inputs: Vec<String>,
    pub last_inputs: Vec<String>,
}

pub struct MockState {
    pub dim: usize,
    pub embedding: EmbeddingStats,
    pub embedding_fail_status: Option<u16>,
    pub embedding_empty_data: bool,
    pub unique_questions_per_prompt: bool,
    pub llm_prompts: Vec<String>,
    pub llm_requests: Vec<Value>,
    pub llm_fifo: VecDeque<String>,
    pub llm_answer: String,
    pub llm_questions: String,
    pub llm_extract: String,
    pub llm_dedup: String,
    pub llm_suggest: String,
    pub llm_fail_status: Option<u16>,
    pub llm_next_raw_response: Option<Value>,
    pub rerank_calls: Vec<Value>,
    pub rerank_override: Option<Value>,
    pub decide_calls: Vec<Value>,
    pub decide_need_graph: String,
    pub decide_need_bm25: String,
    pub decide_need_rerank: String,
    pub decide_groundedness: String,
    pub decide_same_entity: String,
    pub decide_fail: bool,
    // Qdrant
    pub qdrant_online: bool,
    pub collections: HashSet<String>,
    pub points: HashMap<String, HashMap<String, QdrantPoint>>,
    pub qdrant_requests: Vec<RecordedHttp>,
    pub qdrant_fail: Option<(u16, Value)>,
    pub qdrant_empty_search: bool,
    // Neo4j
    pub neo4j_online: bool,
    pub neo4j_error_message: Option<String>,
    pub neo4j_cypher_scripts: VecDeque<(String, ScriptedReply)>,
    pub cypher_log: Vec<(String, Value)>,
    pub nodes: HashMap<(String, String), NeoNode>,
    pub edges: Vec<NeoEdge>,
}

impl Default for MockState {
    fn default() -> Self {
        Self {
            dim: 8,
            embedding: EmbeddingStats::default(),
            embedding_fail_status: None,
            embedding_empty_data: false,
            unique_questions_per_prompt: false,
            llm_prompts: Vec::new(),
            llm_requests: Vec::new(),
            llm_fifo: VecDeque::new(),
            llm_answer: "mock answer".to_string(),
            llm_questions: "第一个测试问题是什么？\n第二个测试问题是什么？\n第三个测试问题是什么？".to_string(),
            llm_extract: default_extract_json(),
            llm_dedup: json!({
                "are_duplicates": true,
                "confidence": 0.97,
                "reasoning": "mock entity alignment",
                "suggested_name": "田小娥"
            })
            .to_string(),
            llm_suggest: json!({
                "name": "medical_kb",
                "version": "1.0",
                "description": "医疗本体",
                "strict_mode": false,
                "entity_types": [
                    {"name": "Drug", "label": "药物", "aliases": ["药品"]},
                    {"name": "Disease", "label": "疾病", "aliases": ["病症"]}
                ],
                "relation_types": [
                    {"name": "TREATS", "label": "治疗", "source_types": ["Drug"], "target_types": ["Disease"]}
                ]
            })
            .to_string(),
            llm_fail_status: None,
            llm_next_raw_response: None,
            rerank_calls: Vec::new(),
            rerank_override: None,
            decide_calls: Vec::new(),
            decide_need_graph: "yes".to_string(),
            decide_need_bm25: "yes".to_string(),
            decide_need_rerank: "yes".to_string(),
            decide_groundedness: "grounded".to_string(),
            decide_same_entity: "yes".to_string(),
            decide_fail: false,
            qdrant_online: true,
            collections: HashSet::new(),
            points: HashMap::new(),
            qdrant_requests: Vec::new(),
            qdrant_fail: None,
            qdrant_empty_search: false,
            neo4j_online: true,
            neo4j_error_message: None,
            neo4j_cypher_scripts: VecDeque::new(),
            cypher_log: Vec::new(),
            nodes: HashMap::new(),
            edges: Vec::new(),
        }
    }
}

fn default_extract_json() -> String {
    json!({
        "entities": [
            {"name": "白嘉轩", "type": "人物", "description": "白鹿村族长", "aliases": ["嘉轩"], "attributes": {"role": "族长"}},
            {"name": "白孝文", "type": "角色", "description": "白嘉轩长子", "aliases": []},
            {"name": "白鹿村", "type": "地点", "description": "故事发生地", "aliases": []}
        ],
        "relations": [
            {"source": "白嘉轩", "target": "白孝文", "relation": "父子", "confidence": 0.95, "description": "父亲与儿子"},
            {"source": "白嘉轩", "target": "白鹿村", "relation": "位于", "confidence": 0.9, "description": "居住在白鹿村"}
        ]
    })
    .to_string()
}

// ============================================================================
// Stateful Qdrant filter matching
// ============================================================================

fn value_matches_match(cond: &Value, payload: &Value) -> bool {
    if let Some(items) = cond.get("any").and_then(Value::as_array) {
        match payload {
            Value::Array(vals) => vals.iter().any(|v| items.contains(v)),
            other => items.contains(other),
        }
    } else if let Some(val) = cond.get("value") {
        payload == val
    } else {
        true
    }
}

fn filter_matches(filter: &Value, point: &QdrantPoint) -> bool {
    if filter.is_null() {
        return true;
    }
    if let Some(must_not) = filter.get("must_not").and_then(Value::as_array) {
        for cond in must_not {
            let key = cond.get("key").and_then(Value::as_str).unwrap_or("");
            let m = cond.get("match").unwrap_or(&Value::Null);
            if value_matches_match(m, &point.payload[key]) {
                return false;
            }
        }
    }
    if let Some(must) = filter.get("must").and_then(Value::as_array) {
        for cond in must {
            if cond.get("is_empty").is_some() || cond.get("is_null").is_some() {
                continue;
            }
            let key = cond.get("key").and_then(Value::as_str).unwrap_or("");
            let m = cond.get("match").unwrap_or(&Value::Null);
            if !value_matches_match(m, &point.payload[key]) {
                return false;
            }
        }
    }
    true
}

fn point_key(id: &Value) -> String {
    match id {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn handle_qdrant(st: &mut MockState, method: &str, path: &str, body: &Value) -> (u16, Value) {
    let rel = path.strip_prefix("/qdrant/").unwrap_or(path);
    st.qdrant_requests.push(RecordedHttp {
        method: method.to_string(),
        path: path.to_string(),
        query: None,
        body: body.clone(),
        raw_body: Vec::new(),
    });
    if !st.qdrant_online {
        return (503, json!({"status": {"error": "qdrant offline"}}));
    }
    if let Some((code, val)) = st.qdrant_fail.clone() {
        st.qdrant_fail = None;
        return (code, val);
    }

    let parts: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
    if parts.first() != Some(&"collections") || parts.len() < 2 {
        return (404, json!({"status": {"error": format!("unhandled qdrant {method} {path}")}}));
    }
    let coll = parts[1].to_string();

    // Collection-level endpoints: GET / PUT / DELETE /collections/{name}
    if parts.len() == 2 {
        return match method {
            "GET" => {
                if st.collections.contains(&coll) {
                    let count = st.points.get(&coll).map(|m| m.len()).unwrap_or(0);
                    (200, json!({"result": {"status": "green", "vectors_count": count}, "status": "ok"}))
                } else {
                    (404, json!({"status": {"error": format!("Collection {coll} doesn't exist!")}}))
                }
            }
            "PUT" => {
                st.collections.insert(coll);
                (200, json!({"result": true, "status": "ok"}))
            }
            "DELETE" => {
                st.collections.remove(&coll);
                st.points.remove(&coll);
                (200, json!({"result": true, "status": "ok"}))
            }
            _ => (405, json!({"status": {"error": "method not allowed"}})),
        };
    }

    if parts[2] != "points" {
        return (404, json!({"status": {"error": format!("unhandled qdrant {method} {path}")}}));
    }
    let action = parts.get(3).copied();
    let store = st.points.entry(coll.clone()).or_default();

    match (method, action) {
        ("PUT", None) => {
            let points = body.get("points").and_then(Value::as_array).cloned().unwrap_or_default();
            for p in points {
                let id = p.get("id").cloned().unwrap_or(Value::Null);
                let vec = p.get("vector").and_then(Value::as_array).map(|arr| arr.iter().filter_map(Value::as_f64).collect::<Vec<f64>>()).unwrap_or_default();
                let payload = p.get("payload").cloned().unwrap_or_else(|| json!({}));
                store.insert(point_key(&id), QdrantPoint { id, vector: vec, payload });
            }
            (200, json!({"result": {"operation_id": 1, "status": "completed"}, "status": "ok"}))
        }
        ("POST", None) => {
            // Batch update endpoint: NEVER accepts upsert {"points": ...}
            if body.get("points").is_some() || body.get("ids").is_none() {
                (400, json!({"status": {"error": "Format error in JSON body: missing field `ids`"}}))
            } else {
                (200, json!({"result": {"operation_id": 1, "status": "completed"}, "status": "ok"}))
            }
        }
        ("POST", Some("search")) => {
            if st.qdrant_empty_search {
                return (200, json!({"result": [], "status": "ok"}));
            }
            let query_vec: Vec<f64> = body.get("vector").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<f64>>()).unwrap_or_default();
            let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(5) as usize;
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let threshold = body.get("score_threshold").and_then(Value::as_f64).unwrap_or(f64::NEG_INFINITY);
            let mut scored: Vec<(f64, &QdrantPoint)> = store.values()
                .filter(|p| filter_matches(&filter, p))
                .map(|p| (dot(&query_vec, &p.vector), p))
                .filter(|(score, _)| *score >= threshold)
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let result: Vec<Value> = scored.into_iter().take(limit).map(|(score, p)| {
                json!({"id": p.id, "score": score, "payload": p.payload})
            }).collect();
            (200, json!({"result": result, "status": "ok"}))
        }
        ("POST", Some("query")) => {
            if st.qdrant_empty_search {
                return (200, json!({"result": {"points": []}, "status": "ok"}));
            }
            let qv = body.get("query").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<f64>>()).unwrap_or_default();
            let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(5) as usize;
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let mut scored: Vec<(f64, &QdrantPoint)> = store.values()
                .filter(|p| filter_matches(&filter, p))
                .map(|p| (dot(&qv, &p.vector), p))
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let points: Vec<Value> = scored.into_iter().take(limit).map(|(score, p)| json!({"id": p.id, "score": score, "payload": p.payload})).collect();
            (200, json!({"result": {"points": points}, "status": "ok"}))
        }
        ("POST", Some("count")) => {
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let count = store.values().filter(|p| filter_matches(&filter, p)).count();
            (200, json!({"result": {"count": count}, "status": "ok"}))
        }
        ("POST", Some("scroll")) => {
            let filter = body.get("filter").cloned().unwrap_or(Value::Null);
            let limit = body.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;
            let pts: Vec<Value> = store.values()
                .filter(|p| filter_matches(&filter, p))
                .take(limit)
                .map(|p| json!({"id": p.id, "payload": p.payload}))
                .collect();
            (200, json!({"result": {"points": pts, "next_page_offset": null}, "status": "ok"}))
        }
        ("POST", Some("delete")) => {
            if let Some(ids) = body.get("points").and_then(Value::as_array) {
                for id in ids {
                    store.remove(&point_key(id));
                }
            }
            if let Some(filter) = body.get("filter") {
                let to_remove: Vec<String> = store.values().filter(|p| filter_matches(filter, p)).map(|p| point_key(&p.id)).collect();
                for k in to_remove {
                    store.remove(&k);
                }
            }
            (200, json!({"result": {"status": "completed"}, "status": "ok"}))
        }
        _ => (404, json!({"status": {"error": format!("unhandled qdrant {method} {path}")}})),
    }
}

// ============================================================================
// Mock HTTP server
// ============================================================================

fn extract_prompts(body: &Value) -> (String, bool) {
    let mut parts = Vec::new();
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if let Some(instr) = body.get("instructions").and_then(Value::as_str) {
        parts.push(instr.to_string());
    }
    if let Some(input) = body.get("input").and_then(Value::as_array) {
        for item in input {
            if let Some(s) = item.get("content").and_then(Value::as_str) {
                parts.push(s.to_string());
            }
        }
    } else if let Some(s) = body.get("input").and_then(Value::as_str) {
        parts.push(s.to_string());
    }
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(s) = m.get("content").and_then(Value::as_str) {
                parts.push(s.to_string());
            }
        }
    }
    if parts.is_empty() {
        parts.push(body.to_string());
    }
    (parts.join("\n"), stream)
}

fn llm_reply_for(st: &MockState, prompt: &str) -> String {
    if prompt.contains("实体对齐") {
        return st.llm_dedup.clone();
    }
    if prompt.contains("本体设计专家") || prompt.contains("为该领域设计一套清晰、紧凑、实用的 Ontology") {
        return st.llm_suggest.clone();
    }
    if prompt.contains("生成3个") || prompt.contains("最核心的问题") || prompt.contains("生成") && prompt.contains("问题") && prompt.contains("每行输出一个问题") {
        if st.unique_questions_per_prompt {
            let tag = &fnv1a(prompt).to_string()[..6];
            return format!("问题A{tag}的内容是什么？\n问题B{tag}的职责有哪些？\n问题C{tag}如何工作？");
        }
        return st.llm_questions.clone();
    }
    if prompt.contains("严格知识图谱本体") || prompt.contains("本体") || prompt.contains("抽取实体和关系") || prompt.contains("抽取专家") {
        return st.llm_extract.clone();
    }
    st.llm_answer.clone()
}

fn sse_response(events: Vec<(String, Value)>) -> Response {
    let mut text = String::new();
    for (ev, data) in events {
        text.push_str(&format!("event: {ev}\ndata: {data}\n\n"));
    }
    text.push_str("data: [DONE]\n\n");
    (StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")], text).into_response()
}

pub async fn mock_handle(State(state): State<Arc<Mutex<MockState>>>, req: Request) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let path = uri.path().to_string();
    let query = uri.query().map(str::to_string);
    let bytes = axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await.unwrap_or_default();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let method_str = method.as_str();

    // Qdrant routes under /qdrant/...
    if path.starts_with("/qdrant/") {
        let mut st = state.lock().expect("mock lock");
        let before = st.qdrant_requests.len();
        let (code, val) = handle_qdrant(&mut st, method_str, &path, &body);
        if let Some(last) = st.qdrant_requests.get_mut(before) {
            last.query = query;
            last.raw_body = bytes.to_vec();
        }
        return (StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(val)).into_response();
    }

    // Neo4j HTTP tx endpoint
    if path.ends_with("/tx/commit") {
        let mut st = state.lock().expect("mock lock");
        let (code, val) = crate::neo4j_engine::handle_neo4j(&mut st, &body);
        return (StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(val)).into_response();
    }

    // Embeddings
    if path.ends_with("/v1/embeddings") || path.ends_with("/embeddings") {
        let mut st = state.lock().expect("mock lock");
        if let Some(code) = st.embedding_fail_status {
            st.embedding_fail_status = None;
            return (StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(json!({"error": "mock embedding failure"}))).into_response();
        }
        let inputs: Vec<String> = match body.get("input") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(arr)) => arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
            _ => Vec::new(),
        };
        st.embedding.call_count += 1;
        st.embedding.total_items += inputs.len();
        st.embedding.all_inputs.extend(inputs.iter().cloned());
        st.embedding.last_inputs = inputs.clone();
        let dim = st.dim;
        if st.embedding_empty_data {
            return Json(json!({"object": "list", "data": [], "model": "mock-emb"})).into_response();
        }
        let data: Vec<Value> = inputs.iter().enumerate().map(|(i, t)| {
            json!({"object": "embedding", "index": i, "embedding": embed_vec(t, dim)})
        }).collect();
        return Json(json!({"object": "list", "data": data, "model": body.get("model").cloned().unwrap_or(json!("mock-emb")), "usage": {"prompt_tokens": 10, "total_tokens": 10}})).into_response();
    }

    // Rerank
    if path.ends_with("/rerank") {
        let mut st = state.lock().expect("mock lock");
        st.rerank_calls.push(body.clone());
        if let Some(custom) = st.rerank_override.take() {
            return Json(custom).into_response();
        }
        let query = body.get("query").and_then(Value::as_str).unwrap_or("");
        let docs: Vec<String> = body.get("documents").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
        let top_n = body.get("top_n").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(docs.len());
        let mut scored: Vec<(f64, usize)> = docs.iter().enumerate().map(|(i, d)| (overlap_score(query, d), i)).collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let results: Vec<Value> = scored.into_iter().take(top_n).map(|(s, i)| json!({"index": i, "relevance_score": s})).collect();
        return Json(json!({"results": results})).into_response();
    }

    // Decision
    if path.ends_with("/decide") {
        let mut st = state.lock().expect("mock lock");
        st.decide_calls.push(body.clone());
        if st.decide_fail {
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "mock decision error"}))).into_response();
        }
        let questions = body.get("questions").and_then(Value::as_object).cloned().unwrap_or_default();
        let mut answers = Map::new();
        for key in questions.keys() {
            let (choice, conf) = match key.as_str() {
                "need_graph" => (st.decide_need_graph.clone(), 0.91),
                "need_bm25" => (st.decide_need_bm25.clone(), 0.88),
                "need_rerank" => (st.decide_need_rerank.clone(), 0.95),
                "groundedness" => (st.decide_groundedness.clone(), 0.94),
                "same_entity" => (st.decide_same_entity.clone(), 0.92),
                _ => ("yes".to_string(), 0.9),
            };
            answers.insert(key.clone(), json!({"choice": choice, "confidence": conf}));
        }
        return Json(json!({"answers": answers, "ms": 42.5})).into_response();
    }

    // LLM (Responses / Chat Completions)
    if path.ends_with("/v1/responses") || path.ends_with("/responses") || path.ends_with("/chat/completions") {
        let (prompt, stream_flag) = extract_prompts(&body);
        let reply_text = {
            let mut st = state.lock().expect("mock lock");
            st.llm_requests.push(body.clone());
            st.llm_prompts.push(prompt.clone());
            if let Some(code) = st.llm_fail_status {
                st.llm_fail_status = None;
                return (StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(json!({"error": {"message": "mock llm failure"}}))).into_response();
            }
            if st.llm_next_raw_response.is_some() && !body.get("stream").and_then(Value::as_bool).unwrap_or(false) {
                None
            } else {
                Some(st.llm_fifo.pop_front().unwrap_or_else(|| llm_reply_for(&st, &prompt)))
            }
        };
        let is_chat = path.contains("/chat/completions");
        let stream = stream_flag || body.get("stream").and_then(Value::as_bool).unwrap_or(false);
        if !stream {
            if let Some(custom) = state.lock().expect("mock lock").llm_next_raw_response.take() {
                return Json(custom).into_response();
            }
        }
        let reply_text = reply_text.unwrap_or_default();
        if stream {
            let chunks: Vec<String> = reply_text.chars().collect::<Vec<_>>().chunks(4).map(|c| c.iter().collect()).collect();
            if is_chat {
                let mut events: Vec<(String, Value)> = chunks.into_iter().map(|piece| {
                    ("chat.completion.chunk".to_string(), json!({"choices": [{"index": 0, "delta": {"content": piece}}]}))
                }).collect();
                events.push(("chat.completion.chunk".to_string(), json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})));
                return sse_response(events);
            }
            let mut events: Vec<(String, Value)> = chunks.into_iter().map(|piece| {
                ("response.output_text.delta".to_string(), json!({"type": "response.output_text.delta", "delta": piece}))
            }).collect();
            // feat `azure_client._stream_http` requires `response.completed` (bare `[DONE]` is an error).
            events.push(("response.completed".to_string(), json!({"type": "response.completed", "response": {"status": "completed"}})));
            return sse_response(events);
        }
        if is_chat {
            return Json(json!({
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}, "finish_reason": "stop"}],
                "usage": {"total_tokens": 20}
            })).into_response();
        }
        return Json(json!({
            "output_text": reply_text,
            "output": [{"type": "message", "content": [{"type": "output_text", "text": reply_text}]}],
            "usage": {"total_tokens": 20}
        })).into_response();
    }

    (StatusCode::NOT_FOUND, Json(json!({"error": format!("unhandled mock route {path}")}))).into_response()
}

pub fn url_encode(input: &str) -> String {
    let mut out = String::new();
    for b in input.as_bytes() {
        match *b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(*b as char),
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

/// HS256 JWT signing helper for tests (expired / missing-sub / tampered tokens).
pub fn make_jwt(claims: Value, secret: &str) -> String {
    jsonwebtoken::encode(
        &jsonwebtoken::Header::new(jsonwebtoken::Algorithm::HS256),
        &claims,
        &jsonwebtoken::EncodingKey::from_secret(secret.as_bytes()),
    )
    .expect("encode jwt")
}

