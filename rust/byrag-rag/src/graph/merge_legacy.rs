//! Legacy guarded-Cypher merge statements (kept for direct callers and tests).
//!
//! The HTTP `/graph/dedup/merge` route uses [`crate::graph::merge::merge`] (evidence
//! snapshots + undo stack) inside an explicit Neo4j transaction. The functions below
//! keep the PR #2 `__merge_guard_deleted__` / `__merge_rename_guard_failed__` guard
//! contract for callers that invoke `merge_entities` or `merge_statements` directly.

use serde_json::{json, Value};

use crate::error::{ApiError, ApiResult};
use crate::graph::graph_store as gs;
use crate::graph::merge::validate_merge_input;
use crate::graph::neo4j::Statement;
use crate::state::AppState;
use crate::util::validate_tenant_id;

fn row_i64(value: Option<&Value>) -> i64 {
    value
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
        .unwrap_or(0)
}

fn base_merge_params(tenant_id: &str, survivor: &str, merged: &str) -> Value {
    json!({
        "tenant_id": tenant_id,
        "survivor": survivor,
        "merged": merged,
    })
}


fn rename_target(new_name: Option<&str>, surviving_name: &str) -> Option<String> {
    new_name
        .map(str::trim)
        .filter(|n| !n.is_empty() && *n != surviving_name)
        .map(str::to_string)
}


fn rename_statement(
    tenant_id: &str,
    surviving_name: &str,
    merged_name: &str,
    target: &str,
) -> Statement {
    Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $old_name})
         CALL {
             WITH s
             RETURN count { (e:Entity {tenant_id: $tenant_id, name: $new_name}) WHERE e <> s } AS target_cnt
         }
         WITH s, CASE WHEN target_cnt = 0 THEN true ELSE date('__merge_rename_guard_failed__') END AS _guard
         SET s.aliases = CASE
                 WHEN $old_name IN COALESCE(s.aliases, []) THEN s.aliases
                 ELSE COALESCE(s.aliases, []) + $old_name
             END,
             s.name = $new_name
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


/// Pure Cypher merge statement batch (legacy atomic guard template retained for callers/tests).
pub fn merge_statements(
    tenant_id: &str,
    surviving_name: &str,
    merged_name: &str,
    merge_description: bool,
    new_name: Option<&str>,
) -> Vec<Statement> {
    let target = rename_target(new_name, surviving_name);
    let mut write_statements = vec![
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged})-[r:RELATES]->(t:Entity)
             WHERE t.tenant_id = $tenant_id AND t.name <> $survivor
             MERGE (s)-[nr:RELATES {tenant_id: $tenant_id, type: r.type}]->(t)
             ON CREATE SET nr.description = r.description, nr.confidence = r.confidence, nr.source = r.source, nr.created_at = r.created_at
             DELETE r
             RETURN count(*) AS cnt",
            base_merge_params(tenant_id, surviving_name, merged_name),
        ),
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (src:Entity {tenant_id: $tenant_id})-[r:RELATES]->(m:Entity {tenant_id: $tenant_id, name: $merged})
             WHERE src.name <> $survivor
             MERGE (src)-[nr:RELATES {tenant_id: $tenant_id, type: r.type}]->(s)
             ON CREATE SET nr.description = r.description, nr.confidence = r.confidence, nr.source = r.source, nr.created_at = r.created_at
             DELETE r
             RETURN count(*) AS cnt",
            base_merge_params(tenant_id, surviving_name, merged_name),
        ),
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged})
             SET s.aliases = reduce(
                     acc = COALESCE(s.aliases, []),
                     a IN (COALESCE(m.aliases, []) + [$merged]) |
                     CASE WHEN a IN acc OR a = s.name THEN acc ELSE acc + a END
                 ),
                 s.description = CASE
                     WHEN $merge_desc AND COALESCE(m.description, '') <> '' AND NOT COALESCE(s.description, '') CONTAINS m.description
                     THEN CASE
                         WHEN COALESCE(s.description, '') = '' THEN m.description
                         ELSE s.description + '；' + m.description
                     END
                     ELSE COALESCE(s.description, '')
                 END
             RETURN s.name AS name",
            json!({
                "tenant_id": tenant_id,
                "survivor": surviving_name,
                "merged": merged_name,
                "merge_desc": merge_description,
            }),
        ),
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged})
             WHERE s <> m
             DETACH DELETE m
             WITH count(*) AS deleted
             RETURN CASE WHEN deleted > 0 THEN deleted ELSE date('__merge_guard_deleted__') END AS deleted",
            base_merge_params(tenant_id, surviving_name, merged_name),
        ),
    ];

    if let Some(target) = target.as_deref() {
        write_statements.push(rename_statement(
            tenant_id,
            surviving_name,
            merged_name,
            target,
        ));
    }

    let mut statements = vec![Statement::new(
        "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) \
         RETURN s.name AS s_name, m.name AS m_name",
        base_merge_params(tenant_id, surviving_name, merged_name),
    )];
    if let Some(target) = target.as_deref() {
        statements.push(Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id, name: $target_name}) WHERE e.name <> $merged RETURN count(e) AS c",
            json!({
                "tenant_id": tenant_id,
                "target_name": target,
                "merged": merged_name,
            }),
        ));
    }
    statements.extend(write_statements);
    statements
}


fn existence_confirmed(rows: &[Value]) -> bool {
    rows.iter().any(|row| {
        let has_counts = row.get("s_cnt").is_some() || row.get("m_cnt").is_some();
        if has_counts {
            return row_i64(row.get("s_cnt")) > 0 && row_i64(row.get("m_cnt")) > 0;
        }
        row.get("s_name").is_some_and(|v| !v.is_null())
            && row.get("m_name").is_some_and(|v| !v.is_null())
    })
}


/// Legacy non-evidence merge entrypoint (`graph::merge::merge_entities`).
///
/// Kept with its exact 6-argument signature for callers/tests that exercise the
/// guarded Cypher batch; HTTP `/graph/dedup/merge` uses [`merge`] (evidence + undo).
pub async fn merge_entities(
    state: &AppState,
    tenant_id: &str,
    surviving_name: &str,
    merged_name: &str,
    merge_description: bool,
    new_name: Option<&str>,
) -> ApiResult<Value> {
    validate_tenant_id(tenant_id)?;
    let (survivor, merged, new_clean) =
        validate_merge_input(surviving_name, merged_name, new_name)?;
    let target_new = rename_target(new_clean.as_deref(), &survivor);
    let has_new_name = target_new.is_some();
    let statements = merge_statements(
        tenant_id,
        &survivor,
        &merged,
        merge_description,
        target_new.as_deref(),
    );

    let pre_check_count = if has_new_name { 2 } else { 1 };
    let pre_results = state.neo4j.run(&statements[..pre_check_count]).await?;
    let pre_rows = pre_results.first().map(Vec::as_slice).unwrap_or(&[]);
    if !existence_confirmed(pre_rows) {
        return Err(ApiError::not_found(
            "未找到指定实体（或实体不属于当前租户）。",
        ));
    }
    if has_new_name {
        let collision = pre_results
            .get(1)
            .and_then(|r| r.first())
            .map(|first| {
                if first.get("c").is_some() {
                    row_i64(first.get("c")) > 0
                } else {
                    true
                }
            })
            .unwrap_or(false);
        if collision {
            return Err(ApiError::unprocessable(
                "目标名称已被当前租户内其他实体占用，无法重命名。",
            ));
        }
    }

    let write_results = state
        .neo4j
        .run_for_tenant(tenant_id, &statements[pre_check_count..])
        .await
        .map_err(gs::sanitize_store_error)?;

    let mut out_migrated = 0i64;
    let mut in_migrated = 0i64;
    for (i, rows) in write_results.iter().enumerate().take(2) {
        let cnt = row_i64(rows.first().and_then(|r| {
            r.get("cnt")
                .or_else(|| r.get("out_cnt"))
                .or_else(|| r.get("in_cnt"))
        }));
        if i == 0 {
            out_migrated = cnt;
        } else {
            in_migrated = cnt;
        }
    }
    let total = out_migrated + in_migrated;
    let final_name = target_new.clone().unwrap_or(survivor);
    Ok(json!({
        "success": true,
        "surviving_name": final_name,
        "merged_name": merged,
        "relationships_migrated": total,
        "message": format!("成功将 '{merged}' 合并入 '{final_name}'，迁移了 {total} 条关系。"),
    }))
}


/// Build a lightweight preview map for batch proposals without side effects.
pub fn proposals_actions_map(proposals: &[Value]) -> Vec<Value> {
    proposals
        .iter()
        .map(|p| {
            json!({
                "action": p.get("action").cloned().unwrap_or(Value::Null),
                "keep": p.get("keep").cloned().unwrap_or(Value::Null),
                "drop": p.get("drop").cloned().unwrap_or(Value::Null),
            })
        })
        .collect()
}

