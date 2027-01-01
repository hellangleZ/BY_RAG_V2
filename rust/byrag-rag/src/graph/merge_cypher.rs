//! Cypher statement builders for atomic merge write/pre-check batches.

use serde_json::{json, Map, Value};

use crate::graph::graph_store as gs;
use crate::graph::neo4j::Statement;

pub(crate) fn base_merge_params(tenant_id: &str, survivor: &str, merged: &str) -> Value {
    json!({
        "tenant_id": tenant_id,
        "survivor": survivor,
        "merged": merged,
    })
}


/// Prefix `CALL` block locking `ByragGraph` with CAS revision check and undo-stack write.
///
/// Placed at the start of statement 0 of the write transaction: `MERGE (g:ByragGraph ...)`
/// acquires the Neo4j write lock on `g`, blocking concurrent writers until this transaction commits.
fn lock_subquery_cypher(invalidate_undo: bool) -> &'static str {
    if invalidate_undo {
        "CALL () { MERGE (g:ByragGraph {tenant_id: $tenant_id}) SET g.generation = coalesce(g.generation, 0) + 1 WITH g, coalesce(g.version, 'initial') AS previous SET g.version = randomUUID() WITH g, previous SET g.undo = CASE WHEN previous = $expected_revision THEN [] ELSE date('__graph_revision_conflict__') END, g.merge_audit = $audit_entries RETURN previous AS prev } "
    } else {
        "CALL () { MERGE (g:ByragGraph {tenant_id: $tenant_id}) SET g.generation = coalesce(g.generation, 0) + 1 WITH g, coalesce(g.version, 'initial') AS previous SET g.version = randomUUID() WITH g, previous SET g.undo = CASE WHEN previous = $expected_revision THEN $new_undo_list ELSE date('__graph_revision_conflict__') END, g.merge_audit = $audit_entries RETURN previous AS prev } "
    }
}


/// Lock + guard Cypher fragment embedded in a write statement when not placed at statement 0.
fn lock_statement_params(expected_rev: &str, new_undo: &[String], audit: &[String]) -> Value {
    json!({
        "expected_revision": expected_rev,
        "new_undo_list": new_undo,
        "audit_entries": audit,
    })
}


fn merge_lock_params(
    tenant_id: &str,
    survivor: &str,
    merged: &str,
    expected_rev: &str,
    new_undo: &[String],
    audit: &[String],
) -> Value {
    let mut obj = match lock_statement_params(expected_rev, new_undo, audit).as_object() {
        Some(m) => m.clone(),
        None => Map::new(),
    };
    obj.insert("tenant_id".to_string(), json!(tenant_id));
    obj.insert("survivor".to_string(), json!(survivor));
    obj.insert("merged".to_string(), json!(merged));
    Value::Object(obj)
}


#[allow(clippy::too_many_arguments)]
pub(crate) fn write_batch_statements(
    tenant_id: &str,
    keep: &str,
    drop: &str,
    target: Option<&str>,
    merge_description: bool,
    computed: &gs::MergeComputed,
    expected_rev: &str,
    next_history: &[String],
    audit_entries: &[String],
) -> Vec<Statement> {
    // Statement 0: outgoing relation migration (`MERGE (s)-[nr:RELATES...]`) + edge projection updates via CALL.
    // Excludes edges between keep/drop themselves and self-loops so internal edges are collapsed by DETACH DELETE m.
    let edge_updates: Vec<Value> = computed
        .merged_edges
        .iter()
        .map(|(a, b, kind, props)| {
            json!({
                "a": a,
                "b": b,
                "kind": kind,
                "props": props,
            })
        })
        .collect();

    let mut s0_params = merge_lock_params(
        tenant_id,
        keep,
        drop,
        expected_rev,
        next_history,
        audit_entries,
    );
    s0_params["edge_updates"] = json!(edge_updates);
    let s0 = Statement::new(
        format!(
            "{}MATCH (s:Entity {{tenant_id: $tenant_id, name: $survivor}}), (m:Entity {{tenant_id: $tenant_id, name: $merged}})-[r:RELATES]->(t:Entity) \
             WHERE t.tenant_id = $tenant_id AND t.name <> $survivor \
             MERGE (s)-[nr:RELATES {{tenant_id: $tenant_id, type: r.type}}]->(t) \
             ON CREATE SET nr.description = r.description, nr.confidence = r.confidence, nr.source = r.source, nr.created_at = r.created_at \
             DELETE r \
             WITH count(*) AS cnt \
             CALL (cnt) {{ \
                 UNWIND $edge_updates AS eu \
                 MATCH (a:Entity {{tenant_id: $tenant_id, name: eu.a}}), (b:Entity {{tenant_id: $tenant_id, name: eu.b}}) \
                 MERGE (a)-[ur:RELATES {{tenant_id: $tenant_id, type: eu.kind}}]->(b) \
                 SET ur += eu.props \
                 RETURN count(ur) AS _fixed \
             }} \
             RETURN cnt AS cnt",
            lock_subquery_cypher(false)
        ),
        s0_params,
    );

    let s1 = Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (src:Entity {tenant_id: $tenant_id})-[r:RELATES]->(m:Entity {tenant_id: $tenant_id, name: $merged}) \
         WHERE src.name <> $survivor \
         MERGE (src)-[nr:RELATES {tenant_id: $tenant_id, type: r.type}]->(s) \
         ON CREATE SET nr.description = r.description, nr.confidence = r.confidence, nr.source = r.source, nr.created_at = r.created_at \
         DELETE r \
         RETURN count(*) AS cnt",
        base_merge_params(tenant_id, keep, drop),
    );

    let mut s2_params = base_merge_params(tenant_id, keep, drop);
    s2_params["merge_desc"] = json!(merge_description);
    s2_params["final_attributes_json"] = computed.final_props["attributes_json"].clone();
    s2_params["final_evidence_json"] = computed.final_props["evidence_json"].clone();
    s2_params["final_sources"] = computed.final_props["sources"].clone();
    s2_params["final_source"] = computed.final_props["source"].clone();
    let s2 = Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) \
         SET s.aliases = reduce( \
                 acc = COALESCE(s.aliases, []), \
                 a IN (COALESCE(m.aliases, []) + [$merged]) | \
                 CASE WHEN a IN acc OR a = s.name THEN acc ELSE acc + a END \
             ), \
             s.description = CASE \
                 WHEN $merge_desc AND COALESCE(m.description, '') <> '' AND NOT COALESCE(s.description, '') CONTAINS m.description \
                 THEN CASE \
                     WHEN COALESCE(s.description, '') = '' THEN m.description \
                     ELSE s.description + '；' + m.description \
                 END \
                 ELSE COALESCE(s.description, '') \
             END \
         WITH s \
         SET s.attributes_json = $final_attributes_json, s.evidence_json = $final_evidence_json, s.sources = $final_sources, s.source = $final_source \
         RETURN s.name AS name",
        s2_params,
    );

    let mut del_params = base_merge_params(tenant_id, keep, drop);
    del_params["expected_revision"] = json!(expected_rev);
    del_params["new_undo_list"] = json!(next_history);
    del_params["audit_entries"] = json!(audit_entries);
    let s3 = Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) \
         WHERE s <> m \
         DETACH DELETE m \
         WITH count(*) AS deleted \
         RETURN CASE WHEN deleted > 0 THEN deleted ELSE date('__merge_guard_deleted__') END AS deleted",
        del_params,
    );

    let mut out = vec![s0, s1, s2, s3];
    if let Some(target_name) = target {
        out.push(rename_statement(tenant_id, keep, drop, target_name));
    }
    out
}


fn rename_statement(
    tenant_id: &str,
    surviving_name: &str,
    merged_name: &str,
    target: &str,
) -> Statement {
    Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $old_name}) \
         CALL { WITH s RETURN count { (e:Entity {tenant_id: $tenant_id, name: $new_name}) WHERE e <> s } AS target_cnt } \
         WITH s, CASE WHEN target_cnt = 0 THEN true ELSE date('__merge_rename_guard_failed__') END AS _guard \
         SET s.name = $new_name, \
             s.aliases = CASE WHEN $old_name IN COALESCE(s.aliases, []) THEN s.aliases ELSE COALESCE(s.aliases, []) + $old_name END \
         RETURN s.name AS name",
        json!({
            "tenant_id": tenant_id,
            "old_name": surviving_name,
            "survivor": surviving_name,
            "merged": merged_name,
            "new_name": target,
        }),
    )
}


/// Read-only pre-check statements for existence and `new_name` collision (never contain `MERGE`/`DELETE`).
pub(crate) fn pre_check_statements(
    tenant_id: &str,
    survivor: &str,
    merged: &str,
    target: Option<&str>,
) -> Vec<Statement> {
    let mut out = vec![Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) \
         RETURN s.name AS s_name, m.name AS m_name",
        base_merge_params(tenant_id, survivor, merged),
    )];
    if let Some(target_name) = target {
        out.push(Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id, name: $target_name}) WHERE e.name <> $merged RETURN count(e) AS c",
            json!({
                "tenant_id": tenant_id,
                "target_name": target_name,
                "merged": merged,
            }),
        ));
    }
    out
}

