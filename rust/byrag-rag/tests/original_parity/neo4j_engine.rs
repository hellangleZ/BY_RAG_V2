//! Stateful in-memory Neo4j property-graph Cypher engine for the test mock.
//! Supports Python `graph_builder.py` and Rust `graph/mod.rs` Cypher templates,
//! merge transactions, ontology audit, dedup scan, legacy migration and paths.

// ============================================================================
// Stateful Neo4j Cypher engine
// ============================================================================

use std::collections::{HashMap, HashSet, VecDeque};

use serde_json::{json, Value};

use super::harness::{MockState, NeoEdge, NeoNode};

fn neo_result(columns: &[&str], rows: Vec<Vec<Value>>) -> Value {
    json!({
        "columns": columns,
        "data": rows.into_iter().map(|r| json!({"row": r})).collect::<Vec<_>>()
    })
}

fn neo_empty() -> Value {
    neo_result(&[], Vec::new())
}

fn s_param(p: &Value, key: &str) -> String {
    p.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

fn json_attrs(attrs: &Value) -> String {
    match attrs {
        Value::Object(map) if !map.is_empty() => Value::Object(map.clone()).to_string(),
        _ => String::new(),
    }
}

fn parse_depth(cypher: &str, default: usize) -> usize {
    if let Some(pos) = cypher.find("*1..") {
        let tail = &cypher[pos + 4..];
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(d) = digits.parse::<usize>() {
            return d.clamp(1, 6);
        }
    }
    default
}

fn edges_for_tenant<'a>(st: &'a MockState, tenant: &str) -> Vec<&'a NeoEdge> {
    st.edges.iter().filter(|e| e.label == "RELATES" && (e.tenant_id == tenant || (tenant.is_empty() && !e.group_id.is_empty()))).collect()
}

fn has_any_relates(st: &MockState, node: &NeoNode) -> bool {
    st.edges.iter().any(|e| {
        e.label == "RELATES"
            && e.tenant_id == node.tenant_id
            && (e.src == node.name || e.dst == node.name)
    })
}

fn upsert_neo_entity(st: &mut MockState, tenant: &str, row: &Value, source: &str, ont_tag: &str) {
    let name = row.get("name").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if name.is_empty() {
        return;
    }
    let key = (tenant.to_string(), name.clone());
    let ntype = row.get("type").and_then(Value::as_str).unwrap_or("");
    let desc = row.get("description").and_then(Value::as_str).unwrap_or("");
    let aliases: Vec<String> = row.get("aliases").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
    let attrs = match row.get("attributes_json") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => json_attrs(row.get("attributes").unwrap_or(&Value::Null)),
    };

    if let Some(existing) = st.nodes.get_mut(&key) {
        if !ntype.is_empty() {
            existing.ntype = ntype.to_string();
        }
        if existing.description.is_empty() && !desc.is_empty() {
            existing.description = desc.to_string();
        }
        for a in &aliases {
            if !existing.aliases.contains(a) && a != &name {
                existing.aliases.push(a.clone());
            }
        }
        if existing.attributes_json.is_empty() && !attrs.is_empty() {
            existing.attributes_json = attrs;
        }
        if !source.is_empty() {
            if existing.source.is_empty() {
                existing.source = source.to_string();
            }
            if !existing.sources.iter().any(|s| s == source) {
                existing.sources.push(source.to_string());
            }
        }
        if !ont_tag.is_empty() {
            existing.ontology = ont_tag.to_string();
        }
    } else {
        let mut node = NeoNode::new(tenant, &name, if ntype.is_empty() { "Concept" } else { ntype });
        node.description = desc.to_string();
        node.aliases = aliases.into_iter().filter(|a| a != &name).collect();
        node.attributes_json = attrs;
        node.source = source.to_string();
        if !source.is_empty() {
            node.sources = vec![source.to_string()];
        }
        if !ont_tag.is_empty() {
            node.ontology = ont_tag.to_string();
        }
        st.nodes.insert(key, node);
    }
}

fn upsert_neo_rel(st: &mut MockState, tenant: &str, row: &Value, source: &str, ont_tag: &str) {
    let src = row.get("source").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let dst = row.get("target").and_then(Value::as_str).unwrap_or("").trim().to_string();
    let rtype = row.get("relation").and_then(Value::as_str).unwrap_or("").trim().to_string();
    if src.is_empty() || dst.is_empty() || rtype.is_empty() || src == dst {
        return;
    }
    // MERGE endpoints (create as Concept if missing, just like Python & Rust)
    for ep in [&src, &dst] {
        st.nodes.entry((tenant.to_string(), ep.clone())).or_insert_with(|| {
            let mut n = NeoNode::new(tenant, ep, "Concept");
            n.source = source.to_string();
            if !source.is_empty() {
                n.sources = vec![source.to_string()];
            }
            n.ontology = ont_tag.to_string();
            n
        });
    }
    let desc = row.get("description").and_then(Value::as_str).unwrap_or("");
    let conf = row.get("confidence").and_then(Value::as_f64).unwrap_or(0.85);

    if let Some(existing) = st.edges.iter_mut().find(|e| {
        e.label == "RELATES" && e.tenant_id == tenant && e.src == src && e.dst == dst && e.rtype == rtype
    }) {
        if conf > existing.confidence {
            existing.confidence = conf;
        }
        if existing.description.is_empty() && !desc.is_empty() {
            existing.description = desc.to_string();
        }
    } else {
        st.edges.push(NeoEdge {
            tenant_id: tenant.to_string(),
            src,
            dst,
            rtype,
            label: "RELATES".to_string(),
            description: desc.to_string(),
            confidence: conf,
            source: source.to_string(),
            fact: String::new(),
            group_id: String::new(),
        });
    }
}

fn neo_neighbors_bfs(st: &MockState, tenant: &str, start: &str, max_depth: usize) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    seen.insert(start.to_string());
    let mut frontier: Vec<String> = vec![start.to_string()];
    for _ in 0..max_depth {
        let mut next = Vec::new();
        for cur in &frontier {
            for e in edges_for_tenant(st, tenant) {
                let other = if e.src == *cur { Some(&e.dst) } else if e.dst == *cur { Some(&e.src) } else { None };
                if let Some(o) = other {
                    if !seen.contains(o) {
                        seen.insert(o.clone());
                        next.push(o.clone());
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        frontier = next;
    }
    seen.into_iter().collect()
}

type PathRel = (String, String);
type PathStep = (String, Vec<String>, Vec<PathRel>);
type ShortestPath = (Vec<String>, Vec<PathRel>);

fn neo_shortest_path(st: &MockState, tenant: &str, from: &str, to: &str, max_depth: usize) -> Option<ShortestPath> {
    if !st.nodes.contains_key(&(tenant.to_string(), from.to_string())) || !st.nodes.contains_key(&(tenant.to_string(), to.to_string())) {
        return None;
    }
    if from == to {
        return Some((vec![from.to_string()], Vec::new()));
    }
    let mut queue: VecDeque<PathStep> = VecDeque::new();
    queue.push_back((from.to_string(), vec![from.to_string()], Vec::new()));
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(from.to_string());

    while let Some((cur, nodes, rels)) = queue.pop_front() {
        if nodes.len() > max_depth {
            continue;
        }
        for e in edges_for_tenant(st, tenant) {
            let (next_node, src_name, dst_name) = if e.src == cur {
                (e.dst.clone(), e.src.clone(), e.dst.clone())
            } else if e.dst == cur {
                (e.src.clone(), e.src.clone(), e.dst.clone())
            } else {
                continue;
            };
            let mut new_nodes = nodes.clone();
            new_nodes.push(next_node.clone());
            let mut new_rels = rels.clone();
            // Encode direction with an invisible prefix so caller can map cleanly
            new_rels.push((format!("{}:{}", e.rtype, if src_name == cur { "fwd" } else { "rev" }), e.description.clone()));
            let _ = dst_name;
            if next_node == to {
                return Some((new_nodes, new_rels));
            }
            if visited.insert(next_node.clone()) {
                queue.push_back((next_node, new_nodes, new_rels));
            }
        }
    }
    None
}

pub fn exec_cypher(st: &mut MockState, cypher: &str, p: &Value) -> Value {
    let c: String = cypher.split_whitespace().collect::<Vec<_>>().join(" ");
    let tenant = s_param(p, "tenant_id");

    // --- schema/index statements ---
    if c.starts_with("CREATE INDEX") || c.starts_with("CREATE CONSTRAINT") {
        return neo_empty();
    }

    // --- Merge transaction sequence (graph_builder.merge_entities) ---
    if c.contains("RETURN s.name AS s_name, m.name AS m_name") {
        let s_name = s_param(p, "survivor");
        let m_name = s_param(p, "merged");
        let has_s = st.nodes.contains_key(&(tenant.clone(), s_name.clone()));
        let has_m = st.nodes.contains_key(&(tenant.clone(), m_name.clone()));
        if has_s && has_m {
            return neo_result(&["s_name", "m_name"], vec![vec![json!(s_name), json!(m_name)]]);
        }
        return neo_result(&["s_name", "m_name"], vec![]);
    }
    // Collision checks for new_name (Python `$name`, A's `$target_name`)
    if (c.contains("name: $target_name") && c.contains("RETURN count(e) AS c")) || (c.contains("MATCH (e:Entity {tenant_id: $tenant_id, name: $name}) RETURN e LIMIT 1")) {
        let target = if p.get("target_name").is_some() { s_param(p, "target_name") } else { s_param(p, "name") };
        if st.nodes.contains_key(&(tenant.clone(), target.clone())) {
            return neo_result(&["c", "e"], vec![vec![json!(1), json!({"name": target})]]);
        }
        return neo_result(&["c", "e"], vec![vec![json!(0), Value::Null]]);
    }
    // Rename surviving node after merge
    if c.contains("s.name = $new_name") {
        let old_name = s_param(p, "old_name");
        let new_name = s_param(p, "new_name");
        if let Some(mut node) = st.nodes.remove(&(tenant.clone(), old_name.clone())) {
            if !node.aliases.contains(&old_name) {
                node.aliases.push(old_name.clone());
            }
            node.name = new_name.clone();
            st.nodes.insert((tenant.clone(), new_name.clone()), node);
        }
        for e in st.edges.iter_mut().filter(|e| e.tenant_id == tenant) {
            if e.src == old_name {
                e.src = new_name.clone();
            }
            if e.dst == old_name {
                e.dst = new_name.clone();
            }
        }
        if c.contains("RETURN s.name AS name") {
            return neo_result(&["name"], vec![vec![json!(new_name)]]);
        }
        return neo_empty();
    }
    // Merge aliases & description onto surviving node
    if c.contains("a IN (COALESCE(m.aliases, []) + [$merged])") || (c.contains("merge_desc") && c.contains("SET s.")) {
        let s_name = s_param(p, "survivor");
        let m_name = s_param(p, "merged");
        let merge_desc = p.get("merge_desc").and_then(Value::as_bool).unwrap_or(true);
        let m_node = st.nodes.get(&(tenant.clone(), m_name.clone())).cloned();
        if let Some(m) = m_node {
            if let Some(s) = st.nodes.get_mut(&(tenant.clone(), s_name.clone())) {
                let mut incoming = m.aliases.clone();
                incoming.push(m_name.clone());
                for a in incoming {
                    if a != s.name && !s.aliases.contains(&a) {
                        s.aliases.push(a);
                    }
                }
                if merge_desc && !m.description.is_empty() && !s.description.contains(&m.description) {
                    if s.description.is_empty() {
                        s.description = m.description.clone();
                    } else {
                        s.description = format!("{}；{}", s.description, m.description);
                    }
                }
            }
        }
        return neo_empty();
    }
    // Outgoing relation migration in merge
    if (c.contains("$merged})-[r:RELATES]->(") || c.contains("$merged})-[r]->(")) && c.contains("MERGE (s)") && !c.contains("m.name AS m_name") {
        let s_name = s_param(p, "survivor");
        let m_name = s_param(p, "merged");
        let mut migrated = 0usize;
        let mut new_edges = Vec::new();
        let mut remove_indices = Vec::new();
        for (i, e) in st.edges.iter().enumerate() {
            if e.tenant_id == tenant && e.src == m_name && e.dst != s_name {
                migrated += 1;
                remove_indices.push(i);
                new_edges.push(NeoEdge { src: s_name.clone(), ..e.clone() });
            }
        }
        for i in remove_indices.into_iter().rev() {
            st.edges.remove(i);
        }
        for ne in new_edges {
            upsert_neo_rel(st, &tenant, &json!({"source": ne.src, "target": ne.dst, "relation": ne.rtype, "description": ne.description, "confidence": ne.confidence}), &ne.source, "general:2.0");
        }
        return neo_result(&["cnt"], vec![vec![json!(migrated)]]);
    }
    // Incoming relation migration in merge
    if c.contains("]-[r:RELATES]->(m:Entity") && c.contains("name: $merged") {
        let s_name = s_param(p, "survivor");
        let m_name = s_param(p, "merged");
        let mut migrated = 0usize;
        let mut new_edges = Vec::new();
        let mut remove_indices = Vec::new();
        for (i, e) in st.edges.iter().enumerate() {
            if e.tenant_id == tenant && e.dst == m_name && e.src != s_name {
                migrated += 1;
                remove_indices.push(i);
                new_edges.push(NeoEdge { dst: s_name.clone(), ..e.clone() });
            }
        }
        for i in remove_indices.into_iter().rev() {
            st.edges.remove(i);
        }
        for ne in new_edges {
            upsert_neo_rel(st, &tenant, &json!({"source": ne.src, "target": ne.dst, "relation": ne.rtype, "description": ne.description, "confidence": ne.confidence}), &ne.source, "general:2.0");
        }
        return neo_result(&["cnt"], vec![vec![json!(migrated)]]);
    }

    // --- Writes: UNWIND upserts ---
    if c.contains("UNWIND $entities") || (c.contains("MERGE (e:Entity") && p.get("entities").is_some()) {
        let source = s_param(p, "source");
        let ont_tag = p.get("ont_tag").and_then(Value::as_str).unwrap_or("general:2.0").to_string();
        let rows = p.get("entities").and_then(Value::as_array).cloned().unwrap_or_default();
        for row in &rows {
            upsert_neo_entity(st, &tenant, row, &source, &ont_tag);
        }
        return neo_empty();
    }
    if c.contains("UNWIND $relations") || (c.contains("MERGE (a:Entity") && p.get("relations").is_some()) {
        let source = s_param(p, "source");
        let ont_tag = p.get("ont_tag").and_then(Value::as_str).unwrap_or("general:2.0").to_string();
        let rows = p.get("relations").and_then(Value::as_array).cloned().unwrap_or_default();
        for row in &rows {
            upsert_neo_rel(st, &tenant, row, &source, &ont_tag);
        }
        return neo_empty();
    }

    // --- Legacy migration ---
    if p.get("group_id").is_some() {
        let gid = s_param(p, "group_id");
        if c.contains("RELATES_TO|RELATES") || (c.contains("-[r:") && c.contains("COALESCE(a.group_id")) {
            let rows: Vec<Vec<Value>> = st.edges.iter().filter(|e| {
                e.group_id == gid
                    && st.nodes.contains_key(&(String::new(), e.src.clone()))
                    && st.nodes.contains_key(&(String::new(), e.dst.clone()))
            }).map(|e| {
                let rel_name = if e.rtype.is_empty() { "RELATED_TO".to_string() } else { e.rtype.clone() };
                let desc = if !e.fact.is_empty() { e.fact.clone() } else { e.description.clone() };
                vec![json!(e.src), json!(e.dst), json!(rel_name), json!(desc)]
            }).collect();
            return neo_result(&["source", "target", "relation", "description"], rows);
        }
        if c.contains("COALESCE(e.group_id, '') = $group_id") || c.contains("e.group_id = $group_id") {
            let rows: Vec<Vec<Value>> = st.nodes.values().filter(|n| {
                n.tenant_id.is_empty() && n.group_id == gid
            }).map(|n| {
                let desc = if !n.summary.is_empty() { n.summary.clone() } else { n.description.clone() };
                vec![json!(n.name), json!(n.ntype), json!(n.labels), json!(desc)]
            }).collect();
            return neo_result(&["name", "type", "labels", "description"], rows);
        }
    }

    // --- Deletes ---
    if c.contains("DELETE r") && c.contains("r.source = $source") {
        let src_tag = s_param(p, "source");
        let before = st.edges.len();
        st.edges.retain(|e| !(e.label == "RELATES" && (tenant.is_empty() || e.tenant_id == tenant) && e.source == src_tag));
        let deleted = before - st.edges.len();
        return neo_result(&["deleted_relations"], vec![vec![json!(deleted)]]);
    }
    if c.contains("DETACH DELETE m") && p.get("merged").is_some() {
        let m_name = s_param(p, "merged");
        st.nodes.remove(&(tenant.clone(), m_name.clone()));
        st.edges.retain(|e| !(e.tenant_id == tenant && (e.src == m_name || e.dst == m_name)));
        return neo_empty();
    }
    if c.contains("DETACH DELETE e") && c.contains("e.source = $source") {
        let src_tag = s_param(p, "source");
        let candidates: Vec<String> = st.nodes.values().filter(|n| {
            (tenant.is_empty() || n.tenant_id == tenant) && n.source == src_tag && !has_any_relates(st, n)
        }).map(|n| n.name.clone()).collect();
        let count = candidates.len();
        for name in &candidates {
            st.nodes.remove(&(tenant.clone(), name.clone()));
        }
        st.edges.retain(|e| !(e.tenant_id == tenant && (candidates.contains(&e.src) || candidates.contains(&e.dst))));
        return neo_result(&["deleted_entities"], vec![vec![json!(count)]]);
    }
    if c.contains("DETACH DELETE") && c.contains("$tenant_id") {
        let cnt = st.nodes.keys().filter(|(t, _)| *t == tenant).count();
        st.nodes.retain(|(t, _), _| *t != tenant);
        st.edges.retain(|e| e.tenant_id != tenant);
        return neo_result(&["deleted_entities", "cnt"], vec![vec![json!(cnt), json!(cnt)]]);
    }

    // --- Path (shortestPath) ---
    if c.contains("shortestPath") || p.get("from_name").is_some() {
        let from = if p.get("from_name").is_some() { s_param(p, "from_name") } else { s_param(p, "from_entity") };
        let to = if p.get("to_name").is_some() { s_param(p, "to_name") } else { s_param(p, "to_entity") };
        let depth = parse_depth(cypher, 4);
        if let Some((names, rels)) = neo_shortest_path(st, &tenant, &from, &to, depth) {
            let nodes_json: Vec<Value> = names.iter().map(|n| {
                let ty = st.nodes.get(&(tenant.clone(), n.clone())).map(|nd| nd.ntype.clone()).unwrap_or_else(|| "Concept".to_string());
                json!({"name": n, "type": ty})
            }).collect();
            let rels_json: Vec<Value> = rels.iter().map(|(tag, desc)| {
                let (rtype, _) = tag.split_once(':').unwrap_or((tag.as_str(), "fwd"));
                json!({
                    "type": rtype,
                    "relation": rtype,
                    "description": desc,
                    "desc": desc,
                    "confidence": 0.85
                })
            }).collect();
            if c.contains("AS rels") {
                return neo_result(&["nodes", "rels"], vec![vec![json!(nodes_json), json!(rels_json)]]);
            }
            return neo_result(&["nodes", "relations"], vec![vec![json!(nodes_json), json!(rels_json)]]);
        }
        return neo_result(&["nodes", "relations"], vec![]);
    }

    // --- Dedup scan rows (with rel_count) ---
    if c.contains("count(r) AS rel_count") {
        let mut rows: Vec<(usize, String, Vec<Value>)> = Vec::new();
        for ((_t, name), n) in st.nodes.iter().filter(|((_t, _), _)| *_t == tenant) {
            let rel_count = st.edges.iter().filter(|e| {
                e.label == "RELATES" && e.tenant_id == tenant
                    && (st.nodes.contains_key(&(tenant.clone(), e.src.clone())) && st.nodes.contains_key(&(tenant.clone(), e.dst.clone())))
                    && (e.src == *name || e.dst == *name)
            }).count();
            rows.push((rel_count, name.clone(), vec![
                json!(n.name),
                json!(if n.ntype.is_empty() { "Concept" } else { &n.ntype }),
                json!(n.description),
                json!(n.aliases),
                json!(rel_count),
            ]));
        }
        rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let out: Vec<Vec<Value>> = rows.into_iter().map(|(_, _, r)| r).collect();
        return neo_result(&["name", "type", "description", "aliases", "rel_count"], out);
    }

    // --- Ontology audit queries ---
    if c.contains("COALESCE(e.type, 'Unknown') AS type, count(e) AS cnt") {
        let mut counts: HashMap<String, i64> = HashMap::new();
        for ((_t, _), n) in st.nodes.iter().filter(|((t, _), _)| *t == tenant) {
            let ty = if n.ntype.is_empty() { "Unknown".to_string() } else { n.ntype.clone() };
            *counts.entry(ty).or_insert(0) += 1;
        }
        let rows: Vec<Vec<Value>> = counts.into_iter().map(|(k, v)| vec![json!(k), json!(v)]).collect();
        return neo_result(&["type", "cnt"], rows);
    }
    if c.contains("COALESCE(r.type, 'Unknown') AS relation") || (c.contains("AS source_type") && c.contains("a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity")) {
        let mut rows = Vec::new();
        for e in st.edges.iter().filter(|e| e.label == "RELATES" && e.tenant_id == tenant) {
            if let (Some(a), Some(b)) = (st.nodes.get(&(tenant.clone(), e.src.clone())), st.nodes.get(&(tenant.clone(), e.dst.clone()))) {
                let rtype = if e.rtype.is_empty() { "Unknown".to_string() } else { e.rtype.clone() };
                let aty = if a.ntype.is_empty() { "Unknown".to_string() } else { a.ntype.clone() };
                let bty = if b.ntype.is_empty() { "Unknown".to_string() } else { b.ntype.clone() };
                rows.push(vec![json!(a.name), json!(aty), json!(rtype), json!(b.name), json!(bty)]);
            }
        }
        return neo_result(&["source", "source_type", "relation", "target", "target_type"], rows);
    }

    // --- list_sources ---
    if c.contains("AS entity_count") {
        let mut counts: HashMap<String, i64> = HashMap::new();
        for ((_t, _), n) in st.nodes.iter().filter(|((t, _), _)| *t == tenant) {
            let src = if n.source.is_empty() { "unknown".to_string() } else { n.source.clone() };
            *counts.entry(src).or_insert(0) += 1;
        }
        let mut entries: Vec<(String, i64)> = counts.into_iter().collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let rows: Vec<Vec<Value>> = entries.into_iter().map(|(s, cnt)| vec![json!(s), json!(cnt)]).collect();
        return neo_result(&["source", "entity_count"], rows);
    }

    // --- get_graph_data nodes & edges ---
    if c.contains("AS degree") || (c.contains("WITH e, count(r) AS degree")) {
        let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(120).clamp(1, 500) as usize;
        let source_filter = p.get("source").and_then(Value::as_str).unwrap_or("");
        let type_filter = p.get("entity_type").and_then(Value::as_str).unwrap_or("");
        let mut items: Vec<(usize, String, Value)> = Vec::new();
        for ((t, name), n) in st.nodes.iter().filter(|((_t, _), _)| *_t == tenant) {
            if !source_filter.is_empty() && n.source != source_filter && !n.sources.iter().any(|s| s == source_filter) {
                continue;
            }
            if !type_filter.is_empty() && n.ntype != type_filter {
                continue;
            }
            let degree = edges_for_tenant(st, t).iter().filter(|e| e.src == *name || e.dst == *name).count();
            items.push((degree, name.clone(), json!({
                "name": n.name,
                "type": if n.ntype.is_empty() { "Concept" } else { &n.ntype },
                "description": n.description,
                "aliases": n.aliases,
                "attributes_json": n.attributes_json,
                "source": n.source,
                "degree": degree
            })));
        }
        items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let rows: Vec<Vec<Value>> = items.into_iter().take(limit).map(|(_, _, v)| {
            vec![v["name"].clone(), v["type"].clone(), v["description"].clone(), v["aliases"].clone(), v["attributes_json"].clone(), v["source"].clone(), v["degree"].clone()]
        }).collect();
        return neo_result(&["name", "type", "description", "aliases", "attributes_json", "source", "degree"], rows);
    }
    if c.contains("a.name IN $names") {
        let names: Vec<String> = p.get("names").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
        let limit = p.get("edge_limit").and_then(Value::as_u64).unwrap_or(960) as usize;
        let rows: Vec<Vec<Value>> = st.edges.iter().filter(|e| {
            e.label == "RELATES" && e.tenant_id == tenant
                && names.contains(&e.src) && names.contains(&e.dst)
                && st.nodes.contains_key(&(tenant.clone(), e.src.clone()))
                && st.nodes.contains_key(&(tenant.clone(), e.dst.clone()))
        }).take(limit).map(|e| {
            vec![json!(e.src), json!(e.dst), json!(e.rtype), json!(e.description), json!(e.confidence)]
        }).collect();
        return neo_result(&["source", "target", "relation", "description", "confidence"], rows);
    }

    // --- get_neighbors ---
    if c.contains("OPTIONAL MATCH (center)-[:RELATES*") || (c.contains("$name") && c.contains("center_name")) || (c.contains("UNWIND scope") && c.contains("$name")) {
        let name = s_param(p, "name");
        let depth = parse_depth(cypher, 1).clamp(1, 4);
        let Some(cn) = st.nodes.get(&(tenant.clone(), name.clone())).cloned() else {
            return neo_result(&["source"], vec![]);
        };
        let scope: Vec<String> = neo_neighbors_bfs(st, &tenant, &name, depth);
        let scope_set: HashSet<&String> = scope.iter().collect();
        let mut scoped_edges: Vec<&NeoEdge> = edges_for_tenant(st, &tenant).into_iter().filter(|e| scope_set.contains(&e.src) && scope_set.contains(&e.dst)).collect();
        scoped_edges.sort_by(|a, b| (&a.src, &a.rtype, &a.dst).cmp(&(&b.src, &b.rtype, &b.dst)));

        let cols = ["source", "source_type", "relation", "description", "confidence", "target", "target_type", "center_name", "center_type", "center_desc", "center_aliases"];
        let mut rows: Vec<Vec<Value>> = Vec::new();
        if scoped_edges.is_empty() {
            rows.push(vec![Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, Value::Null, json!(cn.name), json!(cn.ntype), json!(cn.description), json!(cn.aliases)]);
        } else {
            for e in &scoped_edges {
                let st_type = st.nodes.get(&(tenant.clone(), e.src.clone())).map(|n| n.ntype.clone()).unwrap_or_else(|| "Concept".to_string());
                let tt_type = st.nodes.get(&(tenant.clone(), e.dst.clone())).map(|n| n.ntype.clone()).unwrap_or_else(|| "Concept".to_string());
                rows.push(vec![json!(e.src), json!(st_type), json!(e.rtype), json!(e.description), json!(e.confidence), json!(e.dst), json!(tt_type), json!(cn.name), json!(cn.ntype), json!(cn.description), json!(cn.aliases)]);
            }
        }
        return neo_result(&cols, rows);
    }

    // --- get_entity_relations ---
    if c.contains("UNION ALL") || ((c.contains("-[r:RELATES]->(other") || c.contains("-[r:RELATES]->(b") || c.contains("]->(e:Entity") || c.contains("RELATES]->(e")) && c.contains("$name") && c.contains("RETURN")) {
        let name = s_param(p, "name");
        let is_incoming_only = !c.contains("UNION ALL") && (c.contains("(other:Entity)-[r:RELATES]->(e") || c.contains("(src:Entity)-[r:RELATES]->(e") || c.contains("]->(e:Entity {tenant_id: $tenant_id, name: $name})"));
        let is_outgoing_only = !c.contains("UNION ALL") && !is_incoming_only && (c.contains("(e:Entity {tenant_id: $tenant_id, name: $name})-[r:RELATES]->(other") || c.contains("(e:Entity {name: $name})-[r:RELATES]->(other") || c.contains("name: $name})-[r:"));
        let desc_col = if c.contains("AS rel_desc") { "rel_desc" } else { "description" };
        let want_target_type = c.contains("AS target_type");
        let want_source_type = c.contains("AS source_type");

        let mut cols: Vec<&str> = vec!["source", "relation", "target", desc_col, "confidence"];
        if want_target_type {
            cols.push("target_type");
        }
        if want_source_type {
            cols.push("source_type");
        }

        let mut rows: Vec<Vec<Value>> = Vec::new();
        for e in edges_for_tenant(st, &tenant) {
            if !st.nodes.contains_key(&(tenant.clone(), e.src.clone())) || !st.nodes.contains_key(&(tenant.clone(), e.dst.clone())) {
                continue;
            }
            let include = if is_incoming_only {
                e.dst == name
            } else if is_outgoing_only {
                e.src == name
            } else {
                e.src == name || e.dst == name
            };
            if include {
                let mut r = vec![json!(e.src), json!(e.rtype), json!(e.dst), json!(e.description), json!(e.confidence)];
                if want_target_type {
                    let tt = st.nodes.get(&(tenant.clone(), e.dst.clone())).map(|n| n.ntype.clone()).unwrap_or_else(|| "Concept".to_string());
                    r.push(json!(tt));
                }
                if want_source_type {
                    let st_ty = st.nodes.get(&(tenant.clone(), e.src.clone())).map(|n| n.ntype.clone()).unwrap_or_else(|| "Concept".to_string());
                    r.push(json!(st_ty));
                }
                rows.push(r);
            }
        }
        return neo_result(&cols, rows);
    }

    // --- get_stats ---
    if c.contains("count(e) AS cnt") && !c.contains("COALESCE") {
        let cnt = st.nodes.keys().filter(|(t, _)| *t == tenant).count();
        return neo_result(&["cnt"], vec![vec![json!(cnt)]]);
    }
    if c.contains("count(r) AS cnt") && !c.contains("rel_count") {
        let cnt = st.edges.iter().filter(|e| {
            e.label == "RELATES" && e.tenant_id == tenant
                && st.nodes.contains_key(&(tenant.clone(), e.src.clone()))
                && st.nodes.contains_key(&(tenant.clone(), e.dst.clone()))
        }).count();
        return neo_result(&["cnt"], vec![vec![json!(cnt)]]);
    }
    if c.contains("count(*) AS cnt") {
        let mut counts: HashMap<String, i64> = HashMap::new();
        for ((_t, _), n) in st.nodes.iter().filter(|((t, _), _)| *t == tenant) {
            let ty = if n.ntype.is_empty() { "Concept".to_string() } else { n.ntype.clone() };
            *counts.entry(ty).or_insert(0) += 1;
        }
        let mut entries: Vec<(String, i64)> = counts.into_iter().collect();
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.1));
        let rows: Vec<Vec<Value>> = entries.into_iter().map(|(k, v)| vec![json!(k), json!(v)]).collect();
        return neo_result(&["type", "cnt"], rows);
    }

    // --- search_entities ---
    if p.get("keyword").is_some() && c.contains("RETURN") {
        let kw = s_param(p, "keyword").to_lowercase();
        let limit = p.get("limit").and_then(Value::as_u64).unwrap_or(20).clamp(1, 200) as usize;
        let mut matched: Vec<&NeoNode> = st.nodes.values().filter(|n| {
            n.tenant_id == tenant && (
                n.name.to_lowercase().contains(&kw)
                    || n.description.to_lowercase().contains(&kw)
                    || n.aliases.iter().any(|a| a.to_lowercase().contains(&kw))
            )
        }).collect();
        matched.sort_by(|a, b| a.name.cmp(&b.name));
        let rows: Vec<Vec<Value>> = matched.into_iter().take(limit).map(|n| {
            vec![
                json!(n.name),
                json!(if n.ntype.is_empty() { "Concept" } else { &n.ntype }),
                json!(n.description),
                json!(n.aliases),
                json!(n.attributes_json),
            ]
        }).collect();
        return neo_result(&["name", "type", "description", "aliases", "attributes_json"], rows);
    }

    neo_empty()
}

pub fn handle_neo4j(st: &mut MockState, body: &Value) -> (u16, Value) {
    if !st.neo4j_online {
        return (503, json!({"message": "Neo4j unavailable"}));
    }
    if let Some(msg) = &st.neo4j_error_message {
        return (500, json!({
            "message": msg,
            "results": [],
            "errors": [{"code": "Neo.DatabaseError.General.UnknownError", "message": msg}]
        }));
    }
    let statements = body.get("statements").and_then(Value::as_array).cloned().unwrap_or_default();
    let mut results = Vec::new();
    for stmt in &statements {
        let cypher = stmt.get("statement").and_then(Value::as_str).unwrap_or("");
        let params = stmt.get("parameters").cloned().unwrap_or_else(|| json!({}));
        st.cypher_log.push((cypher.to_string(), params.clone()));

        // Scripted overrides by substring (FIFO among matching scripts).
        let script_pos = st.neo4j_cypher_scripts.iter().position(|(needle, _)| cypher.contains(needle.as_str()));
        if let Some(pos) = script_pos {
            let (_, scripted) = st.neo4j_cypher_scripts.remove(pos).expect("pos valid");
            if scripted.status != 200 {
                return (scripted.status, scripted.body);
            }
            results.push(scripted.body);
            continue;
        }
        results.push(exec_cypher(st, cypher, &params));
    }
    (200, json!({"results": results, "errors": []}))
}

