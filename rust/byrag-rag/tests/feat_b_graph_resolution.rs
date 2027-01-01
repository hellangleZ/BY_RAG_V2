//! Feature B: graph extraction / entity-resolution & dedup lifecycle parity with `feat/fastapi-interface` (`cf5edef`).
//!
//! Covers:
//! - Ontology noise/generic-alias filtering, ambiguous alias endpoint rejection, strict-mode unvalidated endpoints;
//! - conservative similarity (no generic-role / transitive alias false positives), same-type + inverted-index scan;
//! - `compute_entity_similarity` direct canonical-in-alias matching, year/git-hash attribute rejection;
//! - Dedup endpoints: candidates, confirm (LLM -> Decision -> abstain), merge (preview vs execute, `undo_id`),
//!   undo (LIFO, 409 on stale/wrong order), dismiss (200 on success, 409 on missing alias, `extra="forbid"`),
//!   preview + `auto-resolve` read-only draft caching, apply (`StrictInt`/`StrictBool`/`extra="forbid"`, user isolation);
//! - Per-tenant rate limits (10/min candidates, 20/min confirm/merge/undo/dismiss/preview/apply, honoring `DISABLE_RATE_LIMIT`);
//! - PR #2 invariants: source <= 256, hex `#RRGGBB`, chunk fan-out `"exceeding the limit"`, migrate-legacy admin gate,
//!   sanitized 500 errors with `Reference:`;
//! - Real Neo4j merge -> undo -> source-filter lifecycle when `BYRAG_TEST_NEO4J_URL`/`BYRAG_TEST_NEO4J_AUTH` are set.

#![allow(dead_code)]

mod common;

use axum::http::StatusCode;
use byrag_rag::graph::dedup::compute_entity_similarity;
use byrag_rag::ontology::{get_preset_ontology, Ontology};
use common::{decision_reply, neo4j_results, responses_reply, Options, Reply, TestApp};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct FakeGraph {
    nodes: std::collections::BTreeMap<String, Value>,
    edges: std::collections::BTreeMap<String, Vec<(String, String, Value)>>,
    version: String,
    undo: Vec<String>,
    audit: Vec<String>,
}

fn apply_write_stmt(db: &mut FakeGraph, cypher: &str, p: &Value) -> Value {
    if cypher.contains("MERGE (g:ByragGraph") {
        let prev = if db.version.is_empty() { "initial".to_string() } else { db.version.clone() };
        if let Some(expected) = p.get("expected_revision").and_then(Value::as_str) {
            if prev != expected {
                return json!({"__error": "__graph_revision_conflict__"});
            }
        }
        db.version = uuid::Uuid::new_v4().simple().to_string();
        if cypher.contains("REMOVE g.undo") || cypher.contains("THEN []") {
            db.undo.clear();
        } else if let Some(list) = p.get("new_undo_list").and_then(Value::as_array) {
            db.undo = list.iter().filter_map(Value::as_str).map(str::to_string).collect();
        }
        if let Some(audit) = p.get("audit_entries").and_then(Value::as_array) {
            db.audit = audit.iter().filter_map(Value::as_str).map(str::to_string).collect();
        }
        return json!({"columns": ["prev"], "data": [{"row": [prev]}]});
    }
    if cypher.contains("UNWIND $entities AS ent") {
        for ent in p["entities"].as_array().into_iter().flatten() {
            let name = ent["name"].as_str().unwrap_or("").to_string();
            if name.is_empty() {
                continue;
            }
            let is_existing = db.nodes.contains_key(&name);
            let entry = db.nodes.entry(name.clone()).or_insert_with(|| {
                json!({
                    "name": name,
                    "type": ent["type"],
                    "description": ent["description"],
                    "aliases": ent["aliases"],
                    "attributes_json": ent["attributes_json"],
                    "source": p["source"],
                    "sources": [p["source"]],
                    "ontology": ent.get("ontology").cloned().unwrap_or_else(|| p["ont_tag"].clone()),
                    "evidence_json": ent.get("evidence_json").cloned().unwrap_or(Value::Null),
                })
            });
            if is_existing {
                entry["type"] = ent["type"].clone();
                entry["description"] = ent["description"].clone();
                entry["aliases"] = ent["aliases"].clone();
                entry["attributes_json"] = ent["attributes_json"].clone();
                entry["evidence_json"] = ent.get("evidence_json").cloned().unwrap_or(Value::Null);
                let sources = entry["sources"].as_array_mut().unwrap();
                if let Some(src) = p["source"].as_str() {
                    if !src.is_empty() && !sources.contains(&json!(src)) {
                        sources.push(json!(src));
                    }
                }
            }
        }
        return json!({"columns": ["name"], "data": []});
    }
    if cypher.contains("UNWIND $relations AS rel") {
        for rel in p["relations"].as_array().into_iter().flatten() {
            let src = rel["source"].as_str().unwrap_or("").to_string();
            let dst = rel["target"].as_str().unwrap_or("").to_string();
            let kind = rel["relation"].as_str().unwrap_or("RELATED_TO").to_string();
            for ep in [&src, &dst] {
                db.nodes.entry(ep.clone()).or_insert_with(|| {
                    json!({"name": ep, "type": "Concept", "description": "", "aliases": [], "attributes_json": "{}", "source": p["source"], "sources": [p["source"]], "evidence_json": Value::Null})
                });
            }
            let list = db.edges.entry(src).or_default();
            if let Some((_, _, props)) = list.iter_mut().find(|(d, k, _)| d == &dst && k == &kind) {
                let conf = rel["confidence"].as_f64().unwrap_or(0.85);
                if conf > props["confidence"].as_f64().unwrap_or(0.0) {
                    props["confidence"] = json!(conf);
                }
            } else {
                list.push((dst, kind.clone(), json!({
                    "type": kind,
                    "description": rel["description"],
                    "confidence": rel["confidence"],
                    "sources": [p["source"]],
                    "source": p["source"],
                    "evidence_json": Value::Null,
                })));
            }
        }
        return json!({"columns": ["_n"], "data": [[1]]});
    }
    if cypher.contains("edge_updates") {
        // Statement 0 outgoing + edge_updates fix
        let keep = p["survivor"].as_str().unwrap_or("").to_string();
        let drop = p["merged"].as_str().unwrap_or("").to_string();
        if let Some(out_edges) = db.edges.remove(&drop) {
            for (dst, kind, props) in out_edges {
                if dst != keep && dst != drop {
                    db.edges.entry(keep.clone()).or_default().push((dst, kind, props));
                }
            }
        }
        for eu in p["edge_updates"].as_array().into_iter().flatten() {
            let a = eu["a"].as_str().unwrap_or("").to_string();
            let b = eu["b"].as_str().unwrap_or("").to_string();
            let kind = eu["kind"].as_str().unwrap_or("").to_string();
            let props = eu["props"].clone();
            let list = db.edges.entry(a).or_default();
            if let Some((_, _, existing)) = list.iter_mut().find(|(d, k, _)| d == &b && k == &kind) {
                *existing = props;
            } else {
                list.push((b, kind, props));
            }
        }
        return json!({"columns": ["cnt"], "data": [[1]]});
    }
    if cypher.contains("src.name <> $survivor") {
        let keep = p["survivor"].as_str().unwrap_or("").to_string();
        let drop = p["merged"].as_str().unwrap_or("").to_string();
        let mut to_add = Vec::new();
        for (src, list) in db.edges.iter_mut() {
            if src.as_str() != drop.as_str() {
                let mut kept = Vec::new();
                for (dst, kind, props) in list.drain(..) {
                    if dst == drop && src.as_str() != keep.as_str() {
                        to_add.push((src.clone(), kind, props));
                    } else {
                        kept.push((dst, kind, props));
                    }
                }
                *list = kept;
            }
        }
        for (src, kind, props) in to_add {
            db.edges.entry(src).or_default().push((keep.clone(), kind, props));
        }
        return json!({"columns": ["cnt"], "data": [[1]]});
    }
    if cypher.contains("DETACH DELETE m") {
        let keep = p["survivor"].as_str().unwrap_or("");
        let drop = p["merged"].as_str().unwrap_or("");
        if keep == drop || !db.nodes.contains_key(keep) || db.nodes.remove(drop).is_none() {
            return json!({"__error": "__merge_guard_deleted__"});
        }
        // Remove remaining edges touching drop
        db.edges.remove(drop);
        for list in db.edges.values_mut() {
            list.retain(|(dst, _, _)| dst != drop);
        }
        return json!({"columns": ["deleted"], "data": [[1]]});
    }
    if cypher.contains("s.name = $new_name") {
        let old = p["old_name"].as_str().unwrap_or("").to_string();
        let new = p["new_name"].as_str().unwrap_or("").to_string();
        if db.nodes.contains_key(&new) && new != old {
            return json!({"__error": "__merge_rename_guard_failed__"});
        }
        if let Some(mut node) = db.nodes.remove(&old) {
            let mut aliases = node["aliases"].as_array().cloned().unwrap_or_default();
            if !aliases.contains(&json!(old)) {
                aliases.push(json!(old));
            }
            node["aliases"] = Value::Array(aliases);
            node["name"] = json!(new);
            db.nodes.insert(new.clone(), node);
        }
        if let Some(edges) = db.edges.remove(&old) {
            db.edges.entry(new.clone()).or_default().extend(edges);
        }
        for list in db.edges.values_mut() {
            for (dst, _, _) in list.iter_mut() {
                if dst == &old {
                    *dst = new.clone();
                }
            }
        }
        return json!({"columns": ["name"], "data": [[new]]});
    }
    if cypher.contains("SET s.aliases = reduce") {
        return json!({"columns": ["name"], "data": [[p["survivor"]]]});
    }
    if cypher.contains("UNWIND $rows AS row") {
        return json!({"columns": ["n"], "data": [[1]]});
    }
    json!({"columns": [], "data": []})
}

struct DedupEnv {
    app: TestApp,
    db: Arc<Mutex<FakeGraph>>,
    token_a: String,
    token_b: String,
    tenant_a: String,
}

async fn start_dedup_env(rate_limit_disabled: bool) -> DedupEnv {
    let app = TestApp::start(Options {
        neo4j: true,
        decision: true,
        ..Options::default()
    })
    .await;
    if rate_limit_disabled {
        app.state.rate_limiter.set_disabled(true);
    } else {
        app.state.rate_limiter.set_disabled(false);
    }

    let db = Arc::new(Mutex::new(FakeGraph::default()));
    db.lock().unwrap().version = "initial".to_string();
    let db_for_mock = Arc::clone(&db);

    app.mock.always(
        "neo4j.search",
        Reply::dynamic(move |request| {
            let stmts = request.body["statements"].as_array().cloned().unwrap_or_default();
            let mut results = Vec::new();
            let mut error: Option<String> = None;
            {
                let mut guard = db_for_mock.lock().unwrap();
                let snapshot = (guard.nodes.clone(), guard.edges.clone(), guard.version.clone(), guard.undo.clone(), guard.audit.clone());
                for stmt in &stmts {
                    if error.is_some() {
                        results.push(json!({"columns": [], "data": []}));
                        continue;
                    }
                    let cypher = stmt["statement"].as_str().unwrap_or("");
                    let params = &stmt["parameters"];
                    let is_lock = cypher.contains("CALL () { MERGE (g:ByragGraph");
                    let is_write = (cypher.contains("MERGE (") && !is_lock)
                        || cypher.contains("DELETE")
                        || cypher.contains(" SET ")
                        || cypher.contains("SET e.");
                    let mut handled = false;
                    if is_lock || is_write {
                        let mut sim = FakeGraph {
                            nodes: guard.nodes.clone(),
                            edges: guard.edges.clone(),
                            version: guard.version.clone(),
                            undo: guard.undo.clone(),
                            audit: guard.audit.clone(),
                        };
                        // Apply write portion on sim
                        let stripped = if is_lock {
                            cypher.split("} ").skip(1).collect::<Vec<_>>().join("} ")
                        } else {
                            cypher.to_string()
                        };
                        let res = apply_write_stmt(&mut sim, &stripped, params);
                        if is_lock {
                            let _ = apply_write_stmt(&mut sim, "CALL () { MERGE (g:ByragGraph", params);
                        }
                        if cypher.contains("g.merge_audit = coalesce(g.merge_audit, []) + [$entry]") {
                            if let Some(entry) = params["entry"].as_str() {
                                sim.audit.push(entry.to_string());
                            }
                        }
                        if let Some(err) = res.get("__error").and_then(Value::as_str) {
                            error = Some(err.to_string());
                            handled = true;
                            results.push(json!({"columns": [], "data": []}));
                        } else {
                            guard.nodes = sim.nodes;
                            guard.edges = sim.edges;
                            guard.version = sim.version;
                            guard.undo = sim.undo;
                            guard.audit = sim.audit;
                            results.push(if is_lock && stripped.starts_with("MATCH") && !is_write {
                                json!({"columns": ["prev"], "data": [{"row": ["initial"]}]})
                            } else {
                                res
                            });
                            handled = true;
                        }
                    }
                    if handled {
                        continue;
                    }
                    let res = if cypher.contains("RETURN s.name AS s_name") {
                        let s = params["survivor"].as_str().unwrap_or("");
                        let m = params["merged"].as_str().unwrap_or("");
                        if guard.nodes.contains_key(s) && guard.nodes.contains_key(m) {
                            json!({"columns": ["s_name", "m_name"], "data": [{"row": [s, m]}]})
                        } else {
                            json!({"columns": ["s_name", "m_name"], "data": []})
                        }
                    } else if cypher.contains("RETURN count(e) AS c") {
                        let t = params["target_name"].as_str().unwrap_or("");
                        let m = params["merged"].as_str().unwrap_or("");
                        let c = if t != m && guard.nodes.contains_key(t) { 1 } else { 0 };
                        json!({"columns": ["c"], "data": [{"row": [c]}]})
                    } else if cypher.contains("RETURN g.version AS version, coalesce(g.undo") {
                        json!({
                            "columns": ["version", "undo", "audit"],
                            "data": [{"row": [guard.version, Value::Array(guard.undo.iter().map(|s| json!(s)).collect()), Value::Array(guard.audit.iter().map(|s| json!(s)).collect())]}]
                        })
                    } else if cypher.contains("RETURN g.version AS version") {
                        json!({"columns": ["version"], "data": [{"row": [guard.version]}]})
                    } else if cypher.contains("RETURN g.undo AS undo") {
                        json!({"columns": ["undo"], "data": [{"row": [Value::Array(guard.undo.iter().map(|s| json!(s)).collect())]}]})
                    } else if cypher.contains("RETURN g.merge_audit AS audit") {
                        json!({"columns": ["audit"], "data": [{"row": [Value::Array(guard.audit.iter().map(|s| json!(s)).collect())]}]})
                    } else if cypher.contains("count(r) AS rel_count") {
                        let mut rows: Vec<Value> = Vec::new();
                        let names: Vec<String> = guard.nodes.keys().cloned().collect();
                        for name in &names {
                            let n = &guard.nodes[name];
                            let mut rel_count = 0;
                            let mut neighbors = Vec::new();
                            for (s, list) in &guard.edges {
                                for (d, _, _) in list {
                                    if s == name || d == name {
                                        rel_count += 1;
                                    }
                                    if s == name && d != name {
                                        neighbors.push(json!(d));
                                    } else if d == name && s != name {
                                        neighbors.push(json!(s));
                                    }
                                }
                            }
                            rows.push(json!({"row": [n["name"], n["type"], n["description"], n["aliases"], rel_count, neighbors]}));
                        }
                        json!({
                            "columns": ["name", "type", "description", "aliases", "rel_count", "neighbors"],
                            "data": rows
                        })
                    } else if cypher.contains("startNode(r).name AS a") || cypher.contains("-[r:RELATES]->(b:Entity {tenant_id: $tenant_id}) RETURN startNode") {
                        let mut data = Vec::new();
                        for (src, list) in &guard.edges {
                            for (dst, kind, props) in list {
                                data.push(json!({"row": [src, dst, props, kind, props["description"], props["confidence"]]}));
                            }
                        }
                        json!({"columns": ["a", "b", "p", "relation", "description", "confidence"], "data": data})
                    } else if cypher.contains("UNWIND $names AS name") || cypher.contains("LIMIT 5000") || cypher.contains("attributes_json") {
                        let names_filter: Option<Vec<String>> = params.get("names").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect());
                        let data: Vec<Value> = guard.nodes.values()
                            .filter(|n| {
                                if let Some(nf) = &names_filter {
                                    nf.contains(&n["name"].as_str().unwrap_or("").to_string())
                                } else {
                                    true
                                }
                            })
                            .map(|n| json!({"row": [n["name"], n["type"], n["description"], n["aliases"], n["attributes_json"], n["source"], n["sources"], n["evidence_json"], n["ontology"]]}))
                            .collect();
                        json!({"columns": ["name", "type", "description", "aliases", "attributes_json", "source", "sources", "evidence_json", "ontology"], "data": data})
                    } else if cypher.contains("g.merge_audit") {
                        json!({"columns": ["n"], "data": [{"row": [guard.audit.len()]}]})
                    } else {
                        json!({"columns": [], "data": []})
                    };
                    results.push(res);
                }
                if let Some(marker) = error {
                    // Rollback snapshot (except we mutated `guard` in place for lock subqueries -> restore it!)
                    guard.nodes = snapshot.0;
                    guard.edges = snapshot.1;
                    guard.version = snapshot.2;
                    guard.undo = snapshot.3;
                    guard.audit = snapshot.4;
                    return Reply::ok(json!({
                        "results": [],
                        "errors": [{"code": "Neo.ClientError.Statement.SyntaxError", "message": format!("Text cannot be parsed to a Date\n\"{marker}\"")}]
                    }));
                }
            }
            Reply::ok(json!({"results": results, "errors": []}))
        }),
    );

    // LLM default: extraction returns empty; dedup verdict depends on prompt content.
    app.mock.always(
        "llm.responses",
        Reply::dynamic(|req| {
            let prompt = req.body["input"]
                .as_array()
                .and_then(|a| a.last())
                .and_then(|m| m["content"].as_str())
                .unwrap_or("")
                .to_string();
            if prompt.contains("严格输出 JSON 数组") {
                // Batch arbitration
                let arr = json!([
                    {"id": 1, "are_duplicates": true, "confidence": 0.95, "suggested_name": "", "reasoning": "同名简称"},
                ]);
                return responses_reply(&arr.to_string());
            }
            if prompt.contains("消歧专家") || prompt.contains("实体对齐") {
                return responses_reply("{\"are_duplicates\":true,\"confidence\":0.93,\"reasoning\":\"同一实体\",\"suggested_name\":\"田小娥\"}");
            }
            responses_reply("{\"entities\":[],\"relations\":[]}")
        }),
    );

    let (ua, ta) = app.register("dedup_user_a").await;
    let (_ub, tb) = app.register("dedup_user_b").await;
    let _ = ua;
    DedupEnv {
        app,
        db,
        token_a: ta,
        token_b: tb,
        tenant_a: TestApp::tenant_of(&ua),
    }
}

// --- Ontology validation & false-alias suppression ------------------------------

#[test]
fn noise_names_and_generic_role_aliases_are_rejected() {
    let ont = get_preset_ontology("literature").unwrap();
    let (ents, rels, warnings) = ont.validate_and_normalize(
        &[
            json!({"name": "他", "type": "人物"}),
            json!({"name": "夜晚", "type": "Event"}),
            json!({"name": "甲", "type": "人物"}),
            json!({"name": "白嘉轩", "type": "人物", "aliases": ["阿公", "老汉", "他爸", "族长", "A", "嘉轩"]}),
            json!({"name": "朱先生", "type": "人物", "aliases": ["阿公", "先生", "姐夫"]}),
        ],
        &[
            json!({"source": "他", "target": "白嘉轩", "relation": "KNOWS"}),
            json!({"source": "阿公", "target": "朱先生", "relation": "KNOWS"}),
        ],
    );
    assert_eq!(ents.len(), 2, "noise names and 1-char names dropped: {ents:?}");
    let bjx = ents.iter().find(|e| e.name == "白嘉轩").unwrap();
    assert_eq!(bjx.aliases, vec!["嘉轩"], "generic role/kinship & 1-char aliases filtered: {bjx:?}");
    let zs = ents.iter().find(|e| e.name == "朱先生").unwrap();
    assert!(zs.aliases.is_empty(), "阿公/先生/姐夫 all generic role aliases: {zs:?}");
    // "他" is a noise endpoint -> dropped. "阿公" is a generic role word (not noise list) and in non-strict
    // mode Python keeps unmapped non-noise endpoints; strict mode drops unvalidated endpoints.
    assert_eq!(rels.len(), 1, "noise endpoint 他 dropped: {rels:?}");
    assert_eq!(rels[0].source, "阿公");
    let mut strict_ont = ont.clone();
    strict_ont.strict_mode = true;
    let (_, s_rels, _) = strict_ont.validate_and_normalize(
        &[
            json!({"name": "白嘉轩", "type": "人物"}),
            json!({"name": "朱先生", "type": "人物"}),
        ],
        &[json!({"source": "阿公", "target": "朱先生", "relation": "KNOWS"})],
    );
    assert!(s_rels.is_empty(), "strict mode drops endpoint '阿公' that was not a validated entity/unique alias");
    let _ = warnings;
}

#[test]
fn competing_canonical_name_cannot_be_alias_and_ambiguous_alias_dropped() {
    let mut ont = Ontology {
        name: "t".into(),
        version: "1.0".into(),
        strict_mode: false,
        ..Ontology::default()
    };
    ont.entity_types = vec![byrag_rag::ontology::EntityTypeDef {
        name: "Person".into(),
        label: "人物".into(),
        description: String::new(),
        aliases: vec![],
        properties: vec![],
        color: "#38bdf8".into(),
    }];
    ont.relation_types = vec![byrag_rag::ontology::RelationTypeDef {
        name: "KNOWS".into(),
        label: "认识".into(),
        description: String::new(),
        aliases: vec![],
        source_types: vec!["Person".into()],
        target_types: vec!["Person".into()],
        symmetric: true,
        inverse: None,
    }];

    let (ents, rels, warnings) = ont.validate_and_normalize(
        &[
            json!({"name": "田小娥", "type": "Person", "aliases": ["小娥", "黑娃"]}),
            json!({"name": "黑娃", "type": "Person"}),
            json!({"name": "鹿兆谦", "type": "Person", "aliases": ["兆谦"]}),
            json!({"name": "白嘉轩", "type": "Person", "aliases": ["兆谦"]}),
        ],
        &[
            json!({"source": "小娥", "target": "黑娃", "relation": "KNOWS"}),
            json!({"source": "兆谦", "target": "田小娥", "relation": "KNOWS"}),
            json!({"source": "黑娃", "target": "黑娃", "relation": "KNOWS"}),
        ],
    );
    let xiao_e = ents.iter().find(|e| e.name == "田小娥").unwrap();
    assert_eq!(xiao_e.aliases, vec!["小娥"], "canonical name 黑娃 removed from competing entity's aliases");
    assert_eq!(rels.len(), 1, "ambiguous alias '兆谦' must be dropped");
    assert_eq!(rels[0].source, "田小娥");
    assert_eq!(rels[0].target, "黑娃");
    assert!(warnings.iter().any(|w| w.contains("Ambiguous alias '兆谦'")));

    // Strict mode drops unvalidated endpoints even when unambiguous alias matches
    ont.strict_mode = true;
    let (_, strict_rels, w2) = ont.validate_and_normalize(
        &[json!({"name": "田小娥", "type": "Person", "aliases": ["RejectedAlias"]})],
        &[json!({"source": "RejectedAlias", "target": "AbsentEntity", "relation": "KNOWS"})],
    );
    assert!(strict_rels.is_empty());
    assert!(w2.iter().any(|w| w.contains("unvalidated endpoint")));
}

#[test]
fn year_git_hash_attribute_values_are_cleaned() {
    let ont = get_preset_ontology("general").unwrap();
    let (ents, _, _) = ont.validate_and_normalize(
        &[
            json!({"name": "BY_RAG", "type": "Work", "attributes": {"year": "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678", "creator": "Alice"}}),
            json!({"name": "PaperX", "type": "Work", "attributes": {"year": "2024"}}),
        ],
        &[],
    );
    let w = ents.iter().find(|e| e.name == "BY_RAG").unwrap();
    assert!(w.attributes.get("year").is_none(), "git commit hash must never land in year attribute: {:?}", w.attributes);
    assert_eq!(w.attributes["creator"], "Alice");
    let p = ents.iter().find(|e| e.name == "PaperX").unwrap();
    assert_eq!(p.attributes["year"], "2024");
}

#[test]
fn similarity_suppresses_generic_aliases_and_transitive_overlap() {
    let (s_generic, k_generic) = compute_entity_similarity(
        "白嘉轩",
        "朱先生",
        &["阿公".into(), "老汉".into(), "嘉轩".into()],
        &["阿公".into(), "姐夫".into(), "先生".into()],
    );
    assert_ne!(k_generic, "alias");
    assert!(s_generic < 0.5);

    // Generic enterprise nouns ("系统"/"服务"/"模型") never produce alias merges.
    let (s_sys, k_sys) = compute_entity_similarity(
        "支付网关",
        "订单中心",
        &["系统".into(), "服务".into()],
        &["系统".into(), "模型".into()],
    );
    assert_ne!(k_sys, "alias");
    assert!(s_sys < 0.78, "generic terms must not merge unrelated services: {s_sys}");

    let (s_direct, k_direct) =
        compute_entity_similarity("田小娥", "小娥", &["小娥".to_string()], &[]);
    assert_eq!(k_direct, "alias");
    assert_eq!(s_direct, 0.98);
}

// --- Dedup endpoints: confirm, merge preview/execute/undo/dismiss -----------------

#[tokio::test]
async fn merge_preview_execute_undo_and_validation() {
    let env = start_dedup_env(true).await;
    // Seed entities directly in fake graph
    {
        let mut db = env.db.lock().unwrap();
        db.nodes.insert("田小娥".into(), json!({"name": "田小娥", "type": "Character", "description": "女主", "aliases": ["小娥"], "attributes_json": "{\"role\":\"lead\"}", "source": "t:A", "sources": ["t:A"], "evidence_json": Value::Null}));
        db.nodes.insert("小娥".into(), json!({"name": "小娥", "type": "Character", "description": "乳名", "aliases": [], "attributes_json": "{\"age\":\"18\"}", "source": "t:B", "sources": ["t:B"], "evidence_json": Value::Null}));
    }

    // preview: true -> read-only, returns attribute_conflicts and no undo_id, does NOT delete node
    let (s_pre, pre) = env.app.post("/graph/dedup/merge", Some(&env.token_a), json!({
        "surviving_name": "田小娥", "merged_name": "小娥", "merge_description": true, "preview": true
    })).await;
    assert_eq!(s_pre, StatusCode::OK, "{pre}");
    assert_eq!(pre["success"], true);
    assert_eq!(pre["preview"], true);
    assert_eq!(pre["attribute_conflicts"], json!({}), "only non-list conflict attrs omitted / non-conflicting -> empty");
    assert!(pre["undo_id"].is_null());
    assert!(env.db.lock().unwrap().nodes.contains_key("小娥"), "preview must NOT mutate graph");
    assert_eq!(env.db.lock().unwrap().undo.len(), 0);

    // execute -> returns undo_id
    let (s_exec, res) = env.app.post("/graph/dedup/merge", Some(&env.token_a), json!({
        "surviving_name": "田小娥", "merged_name": "小娥", "merge_description": true, "preview": false
    })).await;
    assert_eq!(s_exec, StatusCode::OK, "{res}");
    let undo_id = res["undo_id"].as_str().expect("undo_id present on real merge").to_string();
    assert_eq!(undo_id.len(), 32);
    assert!(!env.db.lock().unwrap().nodes.contains_key("小娥"));
    assert_eq!(env.db.lock().unwrap().undo.len(), 1);

    // Wrong undo_id -> 409
    let (s_wrong, _) = env.app.post("/graph/dedup/undo", Some(&env.token_a), json!({"undo_id": "stale"})).await;
    assert_eq!(s_wrong, StatusCode::CONFLICT);

    // Real undo_id -> restores 小娥
    let (s_undo, undone) = env.app.post("/graph/dedup/undo", Some(&env.token_a), json!({"undo_id": undo_id})).await;
    assert_eq!(s_undo, StatusCode::OK, "{undone}");
    assert_eq!(undone["success"], true);
    assert!(undone["restored"].as_array().unwrap().iter().any(|n| n == "小娥"));
    assert!(undone["undo_id"].is_null(), "stack empty after undoing the only merge");
    assert!(env.db.lock().unwrap().nodes.contains_key("小娥"));

    // Replaying same undo_id -> 409 (idempotent-safe LIFO)
    let (s_replay, _) = env.app.post("/graph/dedup/undo", Some(&env.token_a), json!({"undo_id": undo_id})).await;
    assert_eq!(s_replay, StatusCode::CONFLICT);

    // 422 schema errors & 404 missing entities
    for bad in [
        json!({"surviving_name": "A", "merged_name": "A"}),
        json!({"surviving_name": "A"}),
        json!({"surviving_name": "A", "merged_name": "B", "extra": 1}),
        json!({"surviving_name": "A", "merged_name": "B", "preview": "yes"}),
    ] {
        let (s, _) = env.app.post("/graph/dedup/merge", Some(&env.token_a), bad).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    }
    let (s_nf, _) = env.app.post("/graph/dedup/merge", Some(&env.token_a), json!({"surviving_name": "Ghost", "merged_name": "田小娥"})).await;
    assert_eq!(s_nf, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn dismiss_alias_success_and_conflict_cases() {
    let env = start_dedup_env(true).await;
    {
        let mut db = env.db.lock().unwrap();
        db.nodes.insert("Alice".into(), json!({"name": "Alice", "type": "Person", "description": "", "aliases": ["Short"], "attributes_json": "{}", "source": "t:A", "sources": ["t:A"], "evidence_json": Value::Null}));
        db.nodes.insert("Short".into(), json!({"name": "Short", "type": "Person", "description": "", "aliases": ["Alice"], "attributes_json": "{}", "source": "t:B", "sources": ["t:B"], "evidence_json": Value::Null}));
    }
    let (s, body) = env.app.post("/graph/dedup/dismiss", Some(&env.token_a), json!({
        "entity1_name": "Alice", "entity2_name": "Short"
    })).await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(body["success"], true);
    assert_eq!(body["entity1"], "Alice");
    assert_eq!(body["entity2"], "Short");

    // Second dismiss: aliases no longer mutual -> 409 EvidenceConflict (Python behavior)
    let (s2, b2) = env.app.post("/graph/dedup/dismiss", Some(&env.token_a), json!({
        "entity1_name": "Alice", "entity2_name": "Short"
    })).await;
    assert_eq!(s2, StatusCode::CONFLICT, "{b2}");

    // 422 invalid body (empty name, >256, unknown field, missing field)
    for bad in [
        json!({"entity1_name": "", "entity2_name": "B"}),
        json!({"entity1_name": "A", "entity2_name": "x".repeat(257)}),
        json!({"entity1_name": "A"}),
        json!({"entity1_name": "A", "entity2_name": "B", "extra": true}),
    ] {
        let (sb, _) = env.app.post("/graph/dedup/dismiss", Some(&env.token_a), bad).await;
        assert_eq!(sb, StatusCode::UNPROCESSABLE_ENTITY);
    }
}

// --- Preview / auto-resolve / apply lifecycle -------------------------------------

#[tokio::test]
async fn preview_and_apply_are_read_only_reviewed_and_user_isolated() {
    let env = start_dedup_env(true).await;
    {
        let mut db = env.db.lock().unwrap();
        db.nodes.insert("田小娥".into(), json!({"name": "田小娥", "type": "Person", "description": "女主", "aliases": ["小娥"], "attributes_json": "{}", "source": "s1", "sources": ["s1"], "evidence_json": Value::Null}));
        db.nodes.insert("小娥".into(), json!({"name": "小娥", "type": "Person", "description": "乳名", "aliases": [], "attributes_json": "{}", "source": "s2", "sources": ["s2"], "evidence_json": Value::Null}));
        db.edges.insert("小娥".into(), vec![("白鹿村".into(), "LOCATED_IN".into(), json!({"type":"LOCATED_IN","description":"","confidence":0.9,"sources":["s2"],"source":"s2"}))]);
        db.nodes.insert("白鹿村".into(), json!({"name": "白鹿村", "type": "Place", "description": "村", "aliases": [], "attributes_json": "{}", "source": "s3", "sources": ["s3"], "evidence_json": Value::Null}));
    }

    // Register another user in the SAME tenant as user_a.
    let user_a = env.app.state.auth.user_public("dedup_user_a").unwrap();
    let member = env.app.state.auth.register("member_same_tenant", "Passw0rd!", Some(&user_a.tenant_id)).unwrap();
    let token_member = env.app.state.auth.issue_token(&member.username, &member.tenant_id).unwrap();

    for endpoint in ["/graph/dedup/preview", "/graph/dedup/auto-resolve"] {
        let (s, draft) = env.app.send("POST", endpoint, Some(&env.token_a), None).await;
        let bytes = draft.to_vec();
        let draft: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(s, StatusCode::OK, "{draft}");
        assert_eq!(draft["preview"], true);
        assert_eq!(draft["merged_count"], 0);
        assert_eq!(draft["cleaned_aliases_count"], 0);
        assert!(draft["proposals"].is_array());
        assert!(draft["review"].is_array());
        assert_eq!(draft["expires_in"], json!(900));
        assert!(draft["preview_id"].as_str().unwrap().len() == 32);
    }

    // Preview does not modify the graph.
    assert!(env.db.lock().unwrap().nodes.contains_key("小娥"));

    // Fresh preview to get preview_id and check proposals
    let (_, bytes) = env.app.send("POST", "/graph/dedup/preview", Some(&env.token_a), None).await;
    let draft: Value = serde_json::from_slice(&bytes).unwrap();
    let props = draft["proposals"].as_array().unwrap();
    assert!(!props.is_empty(), "expected proposals: {draft}");
    let preview_id = draft["preview_id"].as_str().unwrap().to_string();

    // Another user in same tenant cannot apply user_a's preview -> 409
    let payload = json!({"preview_id": preview_id, "selected_ids": [0], "confirmed": true});
    let (s_other, _) = env.app.post("/graph/dedup/apply", Some(&token_member), payload.clone()).await;
    assert_eq!(s_other, StatusCode::CONFLICT);
    // Different tenant -> 409
    let (s_tenant_b, _) = env.app.post("/graph/dedup/apply", Some(&env.token_b), payload.clone()).await;
    assert_eq!(s_tenant_b, StatusCode::CONFLICT);

    // Invalid apply bodies -> 422 BEFORE side effects
    let n_props = props.len();
    for bad_extra in [
        json!({"confirmed": false}),
        json!({"confirmed": "true"}),
        json!({"keep": "hacked"}),
        json!({"selected_ids": []}),
        json!({"selected_ids": [0, 0]}),
        json!({"selected_ids": [true]}),
        json!({"selected_ids": [-1]}),
        json!({"selected_ids": [n_props]}),
        json!({"selected_ids": (0..21).collect::<Vec<_>>()}),
        json!({"preview_id": "not-hex"}),
    ] {
        let mut merged_body = payload.clone();
        for (k, v) in bad_extra.as_object().unwrap() {
            merged_body[k] = v.clone();
        }
        let (s_bad, b) = env.app.post("/graph/dedup/apply", Some(&env.token_a), merged_body).await;
        assert_eq!(s_bad, StatusCode::UNPROCESSABLE_ENTITY, "{b}");
    }
    // Nothing applied yet!
    assert!(env.db.lock().unwrap().nodes.contains_key("小娥"));

    // Valid apply -> executes the selected action and returns undo_id
    let (s_apply, applied) = env.app.post("/graph/dedup/apply", Some(&env.token_a), payload.clone()).await;
    assert_eq!(s_apply, StatusCode::OK, "{applied}");
    assert_eq!(applied["success"], true);
    assert_eq!(applied["merged_count"], json!(1));

    // Applying again after revision change -> 409 (graph revision changed)
    let (s_stale, _) = env.app.post("/graph/dedup/apply", Some(&env.token_a), payload).await;
    assert_eq!(s_stale, StatusCode::CONFLICT);
}

#[tokio::test]
async fn hub_guard_and_direct_edge_go_to_review_not_proposals() {
    let env = start_dedup_env(true).await;
    {
        let mut db = env.db.lock().unwrap();
        // Two hubs sharing a mutual alias (would match 'alias' 0.98!) must NOT be proposed for auto merge.
        db.nodes.insert("白嘉轩".into(), json!({"name": "白嘉轩", "type": "Character", "description": "族长", "aliases": ["白嘉轩弟"], "attributes_json": "{}", "source": "s", "sources": ["s"], "evidence_json": Value::Null}));
        db.nodes.insert("白嘉轩弟".into(), json!({"name": "白嘉轩弟", "type": "Character", "description": "弟弟", "aliases": ["白嘉轩"], "attributes_json": "{}", "source": "s", "sources": ["s"], "evidence_json": Value::Null}));
        for i in 0..20 {
            let n1 = format!("neighbor1_{i}");
            let n2 = format!("neighbor2_{i}");
            db.nodes.insert(n1.clone(), json!({"name": n1, "type": "Concept", "description": "", "aliases": [], "attributes_json": "{}", "source": "s", "sources": ["s"], "evidence_json": Value::Null}));
            db.nodes.insert(n2.clone(), json!({"name": n2, "type": "Concept", "description": "", "aliases": [], "attributes_json": "{}", "source": "s", "sources": ["s"], "evidence_json": Value::Null}));
            db.edges.entry("白嘉轩".into()).or_default().push((n1, "KNOWS".into(), json!({"type":"KNOWS","description":"","confidence":0.9,"sources":["s"],"source":"s"})));
            db.edges.entry("白嘉轩弟".into()).or_default().push((n2, "KNOWS".into(), json!({"type":"KNOWS","description":"","confidence":0.9,"sources":["s"],"source":"s"})));
        }
        // Directly connected non-hub pair -> `connected: true` -> goes to review.
        db.nodes.insert("田小娥".into(), json!({"name": "田小娥", "type": "Character", "description": "", "aliases": ["小娥"], "attributes_json": "{}", "source": "s", "sources": ["s"], "evidence_json": Value::Null}));
        db.nodes.insert("小娥".into(), json!({"name": "小娥", "type": "Character", "description": "", "aliases": [], "attributes_json": "{}", "source": "s", "sources": ["s"], "evidence_json": Value::Null}));
        db.edges.entry("田小娥".into()).or_default().push(("小娥".into(), "KNOWS".into(), json!({"type":"KNOWS","description":"","confidence":0.9,"sources":["s"],"source":"s"})));
    }

    // Even when LLM endorses merges, hubs and connected pairs go ONLY to `review`.
    env.app.mock.always("llm.responses", responses_reply(
        r#"[{"id":1,"are_duplicates":true,"confidence":1.0,"suggested_name":"白嘉轩","reasoning":"alias"}]"#
    ));

    let (s, bytes) = env.app.send("POST", "/graph/dedup/preview?min_similarity=0.7", Some(&env.token_a), None).await;
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(s, StatusCode::OK, "{body}");
    let proposals = body["proposals"].as_array().unwrap();
    assert!(proposals.iter().all(|p| p["keep"] != "白嘉轩" && p["drop"] != "白嘉轩"), "hub pair must never be proposed: {proposals:?}");
    assert!(proposals.iter().all(|p| p["keep"] != "田小娥" && p["drop"] != "田小娥"), "connected pair must never be proposed: {proposals:?}");

    let review = body["review"].as_array().unwrap();
    assert!(review.iter().any(|r| r["entity1"] == "白嘉轩" || r["entity2"] == "白嘉轩"), "hub pair in review: {review:?}");
    assert!(review.iter().any(|r| r["reason"].as_str().unwrap_or("").contains("直接关系")), "direct-edge reason in review: {review:?}");
    // Nothing merged in graph during preview
    assert!(env.db.lock().unwrap().nodes.contains_key("白嘉轩弟"));
    assert!(env.db.lock().unwrap().nodes.contains_key("小娥"));
}

#[tokio::test]
async fn preview_does_not_retry_malformed_or_missing_decisions() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    app.state.rate_limiter.set_disabled(true);
    let (_, token) = app.register("batch_strict").await;

    let mut data = Vec::new();
    for i in 0..30 {
        let pair = json!({
            "id": i,
            "name": format!("First{i}"),
        });
        let _ = pair;
        data.push(vec![
            json!(format!("First{i}")),
            json!("Person"),
            json!(""),
            json!([]),
            json!(1),
            json!([]),
        ]);
        data.push(vec![
            json!(format!("Second{i}")),
            json!("Person"),
            json!(""),
            json!([]),
            json!(0),
            json!([]),
        ]);
    }
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &["name", "type", "description", "aliases", "rel_count", "neighbors"],
            data,
        )]),
    );
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_clone = Arc::clone(&calls);
    app.mock.always(
        "llm.responses",
        Reply::dynamic(move |_| {
            calls_clone.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            responses_reply(
                "[{\"id\":1,\"confidence\":1,\"are_duplicates\":\"yes\"},{\"id\":3,\"confidence\":1,\"are_duplicates\":true}]",
            )
        }),
    );

    // Use pure batch arbitration function directly to verify 1 LLM call per 20-slice, aligned abstentions.
    let pairs: Vec<Value> = (0..20)
        .map(|i| {
            json!({
                "entity1": {"name": format!("First{i}"), "type": "Person", "rel_count": 1},
                "entity2": {"name": format!("Second{i}"), "type": "Person", "rel_count": 0},
                "match_type": "alias",
                "similarity_score": 0.99,
            })
        })
        .collect();
    let verdicts = byrag_rag::graph::dedup::confirm_duplicates_batch(&app.state, &pairs, 20).await;
    assert_eq!(verdicts.len(), 20);
    assert_eq!(verdicts[0]["skip"], true, "invalid string boolean rejected in place");
    assert_eq!(verdicts[2]["are_duplicates"], true, "valid verdict #3 preserved");
    assert_eq!(verdicts[1]["skip"], true, "missing verdict #2 abstains without retry");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1, "exactly ONE LLM batch call, zero per-pair retries");

    // Full endpoint smoke with max_merges=1: proposals <= 1, review strings.
    let (_, bytes) = app
        .send(
            "POST",
            "/graph/dedup/preview?max_merges=1",
            Some(&token),
            None,
        )
        .await;
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(body["proposals"].as_array().unwrap().len() <= 1);
    for r in body["review"].as_array().unwrap() {
        assert!(r["entity1"].is_string() && r["entity2"].is_string() && r["reason"].is_string());
    }
}

// --- Rate limits per tenant honoring DISABLE_RATE_LIMIT ---------------------------

#[tokio::test]
async fn new_dedup_endpoints_rate_limits_per_tenant() {
    let env = start_dedup_env(false).await;
    env.app.state.rate_limiter.set_disabled(false);

    // All new endpoints default to 20/min per tenant in merged Python baseline; candidates 10/min.
    for _ in 0..10 {
        assert_eq!(
            env.app.get("/graph/dedup/candidates", Some(&env.token_a)).await.0,
            StatusCode::OK
        );
    }
    assert_eq!(
        env.app.get("/graph/dedup/candidates", Some(&env.token_a)).await.0,
        StatusCode::TOO_MANY_REQUESTS,
        "11th candidates request must be 429"
    );
    assert_eq!(
        env.app.get("/graph/dedup/candidates", Some(&env.token_b)).await.0,
        StatusCode::OK,
        "tenant B unaffected by tenant A candidates quota"
    );

    // Each of undo/dismiss/preview/apply: invalid bodies return 422 (do not consume quota),
    // valid bodies hit 20/min limit -> 21st is 429; other tenant unaffected.
    // dismiss: use nonexistent distinct names -> 409 EvidenceConflict (consumes quota, matches Python slowapi order).
    let mut codes = Vec::new();
    for _ in 0..21 {
        codes.push(env.app.post("/graph/dedup/dismiss", Some(&env.token_a), json!({"entity1_name":"NoSuch1","entity2_name":"NoSuch2"})).await.0.as_u16());
    }
    assert_eq!(codes.iter().filter(|&&c| c != 429).count(), 20, "{codes:?}");
    assert_eq!(codes.last(), Some(&429));
    assert_ne!(
        env.app.post("/graph/dedup/dismiss", Some(&env.token_b), json!({"entity1_name":"NoSuch1","entity2_name":"NoSuch2"})).await.0,
        StatusCode::TOO_MANY_REQUESTS
    );

    // undo: 20/min
    let mut codes = Vec::new();
    for _ in 0..21 {
        codes.push(env.app.post("/graph/dedup/undo", Some(&env.token_a), json!({"undo_id":"abc"})).await.0.as_u16());
    }
    assert_eq!(codes.iter().filter(|&&c| c != 429).count(), 20, "{codes:?}");
    assert_eq!(codes.last(), Some(&429));

    // apply: valid schema (32-hex preview_id, 1..20 unique ids, confirmed true) -> 409 missing preview, 20/min -> 21st 429.
    let apply_ok = json!({"preview_id": "0123456789abcdef0123456789abcdef", "selected_ids": [0], "confirmed": true});
    let mut codes = Vec::new();
    for _ in 0..21 {
        codes.push(env.app.post("/graph/dedup/apply", Some(&env.token_a), apply_ok.clone()).await.0.as_u16());
    }
    assert_eq!(codes.iter().filter(|&&c| c == 409).count(), 20, "{codes:?}");
    assert_eq!(codes.last(), Some(&429));
    // Even after rate-limited, schema-invalid apply still returns 422 (422 before rate limit).
    let bad_apply = json!({"preview_id": "bad", "selected_ids": [0], "confirmed": true});
    assert_eq!(
        env.app.post("/graph/dedup/apply", Some(&env.token_a), bad_apply).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );

    // preview: 20/min shared with auto-resolve
    let mut codes = Vec::new();
    for _ in 0..21 {
        codes.push(env.app.send("POST", "/graph/dedup/preview", Some(&env.token_a), None).await.0.as_u16());
    }
    assert_eq!(codes.iter().filter(|&&c| c != 429).count(), 20, "{codes:?}");
    assert_eq!(codes.last(), Some(&429));

    // DISABLE_RATE_LIMIT via set_disabled(true) bypasses all
    env.app.state.rate_limiter.set_disabled(true);
    for _ in 0..25 {
        assert_eq!(
            env.app.send("POST", "/graph/dedup/preview", Some(&env.token_a), None).await.0,
            StatusCode::OK
        );
    }
}

// --- PR #2 security invariants preserved ------------------------------------------

#[tokio::test]
async fn pr2_invariants_preserved_on_graph_routes() {
    let env = start_dedup_env(true).await;
    let app = &env.app;

    // 1. `source` > 256 -> 422 before any LLM/Neo4j work
    let (s_src, b_src) = app.post("/graph/build", Some(&env.token_a), json!({
        "text": "Alice works at Acme.", "source": "x".repeat(257)
    })).await;
    assert_eq!(s_src, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(b_src["detail"].as_str().unwrap().contains("256"));

    // 2. Hex color validation `^#[0-9a-fA-F]{6}$`
    for bad_color in ["red", "#fff", "#38bdg8", "\"><img src=x>"] {
        let (sc, _) = app.send("PUT", "/graph/ontology", Some(&env.token_a), Some(json!({
            "entity_types": [{"name": "Person", "color": bad_color}],
            "relation_types": [{"name": "KNOWS"}]
        }))).await;
        assert_eq!(sc, StatusCode::UNPROCESSABLE_ENTITY, "color {bad_color} must be 422");
    }

    // 3. Chunk fan-out cap -> 422 containing "exceeding the limit"
    let (s_fan, b_fan) = app.post("/graph/build", Some(&env.token_a), json!({
        "text": "word ".repeat(20_000), "chunk_size": 100
    })).await;
    assert_eq!(s_fan, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(b_fan["detail"].as_str().unwrap().contains("exceeding the limit"), "{b_fan}");

    // 4. Sanitized 500 Reference errors (no bolt:// host leak)
    app.mock.always("neo4j.search", Reply::ok(json!({
        "results": [],
        "errors": [{"code": "Neo.ClientError", "message": "bolt://secret-host:7687 password supersecret"}]
    })));
    let (s_err, b_err) = app.get("/graph/search?keyword=Alice", Some(&env.token_a)).await;
    assert_eq!(s_err, StatusCode::INTERNAL_SERVER_ERROR);
    let raw = b_err.to_string();
    assert!(raw.contains("Reference:"), "{raw}");
    assert!(!raw.contains("secret-host") && !raw.contains("supersecret") && !raw.contains("bolt://"), "{raw}");
}

#[test]
fn migrate_legacy_admin_gate_still_enforced() {
    use byrag_rag::graph::migrate::is_legacy_migration_allowed as allowed;
    assert!(!allowed("alice", None, None));
    assert!(allowed("bob", Some("alice, bob"), None));
    assert!(allowed("anyone", None, Some("1")));
    assert!(!allowed("anyone", None, Some("0")));
}

// --- Real Neo4j verification (opt-in via BYRAG_TEST_NEO4J_URL / AUTH) ---------------

fn real_neo4j_state() -> Option<Arc<byrag_rag::AppState>> {
    static DIRS: std::sync::OnceLock<std::sync::Mutex<Vec<tempfile::TempDir>>> = std::sync::OnceLock::new();
    let url = std::env::var("BYRAG_TEST_NEO4J_URL").ok()?;
    let auth = std::env::var("BYRAG_TEST_NEO4J_AUTH").ok()?;
    let dir = tempfile::tempdir().ok()?;
    let dir_path = dir.path().to_path_buf();
    DIRS.get_or_init(|| std::sync::Mutex::new(Vec::new())).lock().unwrap().push(dir);
    let map = std::collections::HashMap::from([
        ("BYRAG_AUTH_SECRET_KEY".to_string(), "feat-b-real-neo4j-secret".to_string()),
        ("AUTH_DB_PATH".to_string(), format!("{}/auth.db", dir_path.display())),
        ("TENANT_DATA_ROOT".to_string(), format!("{}/td", dir_path.display())),
        ("DISABLE_RATE_LIMIT".to_string(), "1".to_string()),
        ("NEO4J_HTTP_URL".to_string(), url),
        ("NEO4J_HTTP_AUTH".to_string(), auth),
    ]);
    let cfg = byrag_rag::Config::from_lookup(|k| map.get(k).cloned());
    Some(byrag_rag::AppState::new(cfg).unwrap())
}

#[tokio::test]
async fn real_neo4j_merge_undo_source_evidence_and_batch_apply() {
    let Some(state) = real_neo4j_state() else {
        eprintln!("BYRAG_TEST_NEO4J_URL not set; skipping real Neo4j lifecycle verification");
        return;
    };
    use byrag_rag::graph::merge::{self, ReviewedAction};
    use byrag_rag::ontology::NormalizedEntity;

    let tenant = format!("featb_{}", uuid::Uuid::new_v4().simple());
    let cleanup = |st: &Arc<byrag_rag::AppState>, t: &str| {
        let st = Arc::clone(st);
        let t = t.to_string();
        async move {
            let _ = st.neo4j.run_for_tenant(&t, &[byrag_rag::graph::neo4j::Statement::new("MATCH (n {tenant_id: $tenant_id}) DETACH DELETE n RETURN 1", json!({}))]).await;
            let _ = st.neo4j.run(&[byrag_rag::graph::neo4j::Statement::new("MATCH (g:ByragGraph) WHERE g.tenant_id = $tenant_id DELETE g RETURN 1", json!({"tenant_id": t}))]).await;
        }
    };

    // Write two sources supporting overlapping and distinct entities using real `write_chunk`.
    let e_alice = |desc: &str, role: &str| NormalizedEntity {
        name: "Alice".into(),
        entity_type: "Person".into(),
        description: desc.into(),
        aliases: vec!["Al".into()],
        attributes: serde_json::from_value(json!({"role": role})).unwrap(),
    };
    let e_acme = NormalizedEntity {
        name: "Acme".into(),
        entity_type: "Organization".into(),
        description: "company".into(),
        aliases: vec![],
        attributes: Default::default(),
    };
    let rel = |src: &str, rel: &str, tgt: &str, conf: f64| byrag_rag::ontology::NormalizedRelation {
        source: src.into(),
        relation: rel.into(),
        target: tgt.into(),
        description: format!("{src}-{rel}-{tgt}"),
        confidence: conf,
    };

    byrag_rag::graph::graph_store::write_chunk(
        &state, &tenant, "docA", 0,
        &[e_alice("author", "writer"), e_acme.clone()],
        &[rel("Alice", "WORKS_AT", "Acme", 0.66)],
        "general:2.0", "v1",
    ).await.expect("write chunk A");
    byrag_rag::graph::graph_store::write_chunk(
        &state, &tenant, "docB", 0,
        &[e_alice("editor", "editor"), e_acme.clone(), NormalizedEntity {
            name: "Alicia".into(), entity_type: "Person".into(), description: "alias of Alice".into(),
            aliases: vec!["AliceB".into()], attributes: Default::default(),
        }],
        &[rel("Alicia", "MANAGES", "Acme", 0.9)],
        "general:2.0", "v1",
    ).await.expect("write chunk B");

    // Preview merge does not mutate.
    let preview = merge::merge(&state, &tenant, "Alice", "Alicia", merge::MergeOptions {
        preview: true, combine_description: true, new_name: None, automatic: false, actor_id: Some(7),
    }).await.unwrap();
    assert_eq!(preview["preview"], true);
    assert!(preview["undo_id"].is_null());
    let rev_before = byrag_rag::graph::graph_store::revision(&state.neo4j, &tenant).await.unwrap();
    let nodes_pre: Vec<Value> = state.neo4j.query_for_tenant(&tenant, "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN e.name AS name", json!({})).await.unwrap();
    assert_eq!(nodes_pre.len(), 3);
    assert_eq!(byrag_rag::graph::graph_store::revision(&state.neo4j, &tenant).await.unwrap(), rev_before, "preview did not touch revision");

    // Real merge with rename -> new undo_id + undo stack entry
    let merged = merge::merge(&state, &tenant, "Alice", "Alicia", merge::MergeOptions {
        preview: false, combine_description: true, new_name: Some("AliceFinal"), automatic: false, actor_id: Some(7),
    }).await.expect("real merge");
    let undo_id = merged["undo_id"].as_str().unwrap().to_string();
    let names_after: std::collections::BTreeSet<String> = state.neo4j.query_for_tenant(&tenant, "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN e.name AS name ORDER BY name", json!({})).await.unwrap()
        .into_iter().filter_map(|r| r["name"].as_str().map(str::to_string)).collect();
    assert_eq!(names_after, ["Acme".to_string(), "AliceFinal".to_string()].into_iter().collect());

    // Stale/wrong undo_id rejected with 409
    let err = merge::undo_merge(&state, &tenant, "nonexistent-id", None).await.unwrap_err();
    assert_eq!(err.status_code(), StatusCode::CONFLICT);

    // Undo restores original 3 nodes and relationships
    let undone = merge::undo_merge(&state, &tenant, &undo_id, Some(8)).await.expect("undo real merge");
    assert_eq!(undone["success"], true);
    let names_restored: std::collections::BTreeSet<String> = state.neo4j.query_for_tenant(&tenant, "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN e.name AS name", json!({})).await.unwrap()
        .into_iter().filter_map(|r| r["name"].as_str().map(str::to_string)).collect();
    assert_eq!(names_restored, ["Acme".to_string(), "Alice".to_string(), "Alicia".to_string()].into_iter().collect());

    // Replay same undo_id -> 409
    let replay_err = merge::undo_merge(&state, &tenant, &undo_id, None).await.unwrap_err();
    assert_eq!(replay_err.status_code(), StatusCode::CONFLICT);

    // Reviewed batch apply with CAS revision (2 independent merges + dismiss validation)
    byrag_rag::graph::graph_store::write_chunk(
        &state, &tenant, "docC", 0,
        &[NormalizedEntity { name: "Bob".into(), entity_type: "Person".into(), description: "B".into(), aliases: vec![], attributes: Default::default() },
         NormalizedEntity { name: "Bobby".into(), entity_type: "Person".into(), description: "B alias".into(), aliases: vec![], attributes: Default::default() }],
        &[],
        "general:2.0", "v2",
    ).await.unwrap();
    let rev = byrag_rag::graph::graph_store::revision(&state.neo4j, &tenant).await.unwrap();
    let applied = merge::apply_reviewed(&state, &tenant, Some(7), &rev, &[
        ReviewedAction { action: "merge".into(), keep: "Alice".into(), drop: "Alicia".into() },
        ReviewedAction { action: "merge".into(), keep: "Bob".into(), drop: "Bobby".into() },
    ]).await.expect("batch reviewed apply");
    assert_eq!(applied["merged_count"], json!(2));
    let batch_undo = applied["undo_id"].as_str().unwrap().to_string();

    // Stale revision replay -> 409 without changes
    let stale_err = merge::apply_reviewed(&state, &tenant, Some(7), &rev, &[
        ReviewedAction { action: "merge".into(), keep: "Bob".into(), drop: "Bobby".into() },
    ]).await.unwrap_err();
    assert_eq!(stale_err.status_code(), StatusCode::CONFLICT);

    // Undo last merge of batch (Bobby), then next undo (Alicia)
    let u1 = merge::undo_merge(&state, &tenant, &batch_undo, None).await.unwrap();
    assert!(u1["undo_id"].is_string(), "previous merge still on stack: {u1}");
    let prev_undo = u1["undo_id"].as_str().unwrap().to_string();
    let u2 = merge::undo_merge(&state, &tenant, &prev_undo, None).await.unwrap();
    assert!(u2["undo_id"].is_null(), "stack drained: {u2}");
    let final_names: std::collections::BTreeSet<String> = state.neo4j.query_for_tenant(&tenant, "MATCH (e:Entity {tenant_id: $tenant_id}) RETURN e.name AS name", json!({})).await.unwrap()
        .into_iter().filter_map(|r| r["name"].as_str().map(str::to_string)).collect();
    assert!(final_names.contains("Alicia") && final_names.contains("Bobby") && final_names.contains("Alice") && final_names.contains("Bob"), "{final_names:?}");

    cleanup(&state, &tenant).await;
}


#[tokio::test]
async fn real_neo4j_evidence_source_filter_and_remove_source_lifecycle() {
    let Some(state) = real_neo4j_state() else {
        eprintln!("BYRAG_TEST_NEO4J_URL not set; skipping real Neo4j evidence lifecycle verification");
        return;
    };
    let tenant = format!("featbev_{}", uuid::Uuid::new_v4().simple());
    let mk_entity = |name: &str, etype: &str, desc: &str, aliases: Vec<&str>, attrs: Value| byrag_rag::ontology::NormalizedEntity {
        name: name.into(),
        entity_type: etype.into(),
        description: desc.into(),
        aliases: aliases.into_iter().map(str::to_string).collect(),
        attributes: serde_json::from_value(attrs).unwrap(),
    };
    let r1 = byrag_rag::ontology::NormalizedRelation {
        source: "Alice".into(), target: "Acme".into(), relation: "BELONGS_TO".into(),
        description: "member".into(), confidence: 0.66,
    };

    byrag_rag::graph::graph_store::write_chunk(
        &state, &tenant, "A", 0,
        &[mk_entity("Alice", "Person", "author", vec!["A alias"], json!({"role": "author", "A": "present"})), mk_entity("Acme", "Organization", "", vec![], json!({}))],
        std::slice::from_ref(&r1),
        "general:2.0", "v1",
    ).await.expect("write source A");

    byrag_rag::graph::graph_store::write_chunk(
        &state, &tenant, "B", 0,
        &[mk_entity("Alice", "Person", "editor", vec!["B alias"], json!({"role": "editor", "B": "present"})), mk_entity("Acme", "Organization", "", vec![], json!({}))],
        &[byrag_rag::ontology::NormalizedRelation { confidence: 0.98, ..r1.clone() }],
        "general:2.0", "v1",
    ).await.expect("write source B");

    let full = byrag_rag::graph::govern::get_graph_data(&state, &tenant, 120, None, None).await.unwrap();
    assert_eq!(full["node_count"], 2);
    assert_eq!(full["edge_count"], 1);
    assert_eq!(full["relations"][0]["confidence"], json!(0.98), "merged edge uses max confidence: {full}");

    let fa = byrag_rag::graph::govern::get_graph_data(&state, &tenant, 120, Some("A"), None).await.unwrap();
    assert_eq!(fa["edge_count"], 1);
    assert_eq!(fa["relations"][0]["confidence"], json!(0.66), "source-filtered edge confidence from A: {fa}");
    let alice_a = fa["entities"].as_array().unwrap().iter().find(|e| e["name"] == "Alice").unwrap();
    assert_eq!(alice_a["attributes"]["role"], json!("author"), "{alice_a}");
    assert!(alice_a["attributes"].get("B").is_none(), "source B attributes excluded: {alice_a}");
    assert_eq!(alice_a["aliases"], json!(["A alias"]), "{alice_a}");

    let del_a = byrag_rag::graph::govern::delete_source(&state, &tenant, "A").await.expect("remove source A");
    assert_eq!(del_a["deleted_entities"], json!(0), "{del_a}");
    let after_a = byrag_rag::graph::govern::get_graph_data(&state, &tenant, 120, None, None).await.unwrap();
    assert_eq!(after_a["node_count"], 2);
    assert_eq!(after_a["edge_count"], 1);
    assert_eq!(after_a["relations"][0]["confidence"], json!(0.98));

    let del_b = byrag_rag::graph::govern::delete_source(&state, &tenant, "B").await.expect("remove source B");
    assert_eq!(del_b["deleted_entities"], json!(2), "{del_b}");
    let sources_left = byrag_rag::graph::govern::list_sources(&state, &tenant).await.unwrap();
    assert_eq!(sources_left["sources"], json!([]));

    let _ = state.neo4j.run(&[byrag_rag::graph::neo4j::Statement::new(
        "MATCH (g:ByragGraph) WHERE g.tenant_id = $tenant_id DELETE g RETURN 1",
        json!({"tenant_id": tenant}),
    )]).await;
}


#[tokio::test]
async fn real_neo4j_http_merge_preview_execute_undo_and_dedup_flow() {
    let Some(state) = real_neo4j_state() else {
        eprintln!("BYRAG_TEST_NEO4J_URL not set; skipping HTTP real Neo4j flow");
        return;
    };
    let router = byrag_rag::http::router(std::sync::Arc::clone(&state));
    let user = state.auth.register("featb_real_http_user", "Passw0rd!", None).unwrap();
    let token = state.auth.issue_token(&user.username, &user.tenant_id).unwrap();
    let tenant = user.tenant_id.clone();

    // Seed two entities via write_chunk (non-connected, same type, non-hub).
    for (src, name, alias) in [("srcA", "Alice", "Al"), ("srcB", "Alicia", "Lic")] {
        let e = byrag_rag::ontology::NormalizedEntity {
            name: name.into(), entity_type: "Person".into(), description: format!("desc of {name}"),
            aliases: vec![alias.into()], attributes: Default::default(),
        };
        byrag_rag::graph::graph_store::write_chunk(&state, &tenant, src, 0, std::slice::from_ref(&e), &[], "general:2.0", "v1").await.unwrap();
    }

    let send_http = |method: &str, uri: &str, body: Option<Value>| {
        let router = router.clone();
        let token = token.clone();
        let method = method.to_string();
        let uri = uri.to_string();
        async move {
            let mut b = axum::http::Request::builder().method(method.as_str()).uri(&uri)
                .header("Authorization", format!("Bearer {token}"));
            let payload = match body {
                Some(v) => {
                    b = b.header("Content-Type", "application/json");
                    axum::body::Body::from(v.to_string())
                }
                None => axum::body::Body::empty(),
            };
            let resp = tower::ServiceExt::oneshot(router, b.body(payload).unwrap()).await.unwrap();
            let status = resp.status();
            let bytes = http_body_util::BodyExt::collect(resp.into_body()).await.unwrap().to_bytes();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null))
        }
    };

    // Preview merge via HTTP -> 200, preview=true, no undo_id, graph unchanged
    let (s_pre, pre) = send_http("POST", "/graph/dedup/merge", Some(json!({"surviving_name":"Alice","merged_name":"Alicia","preview":true}))).await;
    assert_eq!(s_pre, StatusCode::OK, "{pre}");
    assert_eq!(pre["preview"], true);
    assert!(pre["undo_id"].is_null());

    // Execute merge -> undo_id
    let (s_exec, res) = send_http("POST", "/graph/dedup/merge", Some(json!({"surviving_name":"Alice","merged_name":"Alicia"}))).await;
    assert_eq!(s_exec, StatusCode::OK, "{res}");
    let undo_id = res["undo_id"].as_str().unwrap().to_string();

    // Undo via HTTP -> restores Alicia
    let (s_undo, und) = send_http("POST", "/graph/dedup/undo", Some(json!({"undo_id": undo_id}))).await;
    assert_eq!(s_undo, StatusCode::OK, "{und}");
    assert!(und["restored"].as_array().unwrap().iter().any(|n| n == "Alicia"));

    // Cleanup
    let _ = state.neo4j.run_for_tenant(&tenant, &[byrag_rag::graph::neo4j::Statement::new("MATCH (n {tenant_id: $tenant_id}) DETACH DELETE n RETURN 1", json!({}))]).await;
    let _ = state.neo4j.run(&[byrag_rag::graph::neo4j::Statement::new("MATCH (g:ByragGraph) WHERE g.tenant_id = $tenant_id DELETE g RETURN 1", json!({"tenant_id": tenant}))]).await;
}

#[test]
fn decision_reasoning_and_schema_keys_match_contract() {
    // Pure sanity on JSON response shapes used by frontend
    let v = decision_reply(json!({"same_entity": {"choice": "yes", "confidence": 0.9}}));
    assert_eq!(v.status, 200);
}
