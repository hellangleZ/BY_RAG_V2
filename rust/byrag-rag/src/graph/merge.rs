//! Atomic entity merge (`GraphQuerier.merge_entities`).

use serde_json::{json, Value};

use crate::error::{ApiError, ApiResult};
use crate::graph::neo4j::Statement;
use crate::graph::{validate_name, MAX_NAME_CHARS};
use crate::state::AppState;
use crate::util::{char_len, validate_tenant_id};

const MERGE_NOT_FOUND_MESSAGE: &str = "未找到指定实体（或实体不属于当前租户）。";
const MERGE_COLLISION_MESSAGE: &str = "目标名称已被当前租户内其他实体占用，无法重命名。";
const MERGE_CONCURRENT_DELETE_MESSAGE: &str = "实体已被并发删除，合并未执行";

fn row_u64(row: &Value, key: &str) -> u64 {
    row.get(key)
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_i64().map(|n| n.max(0) as u64))
                .or_else(|| v.as_f64().map(|f| f.max(0.0) as u64))
        })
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

fn rename_statement(tenant_id: &str, surviving_name: &str, merged_name: &str, target: &str) -> Statement {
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

/// Cypher statements for merging `merged` into `surviving` in a single write transaction.
///
/// Index 0 is a read-only existence check (`s_name`/`m_name`); callers run it first
/// (with the optional collision pre-check at index 1) and abort before any write when
/// either node is missing or `new_name` collides. Every write statement requires BOTH
/// nodes (except the delete/rename steps, which execute strictly in this order):
/// 1. outgoing relation migration (`cnt`),
/// 2. incoming relation migration (`cnt`),
/// 3. survivor aliases + description merge (`s.name AS name`),
/// 4. `DETACH DELETE m` verified by `deleted` (a `CASE` guard aborts and rolls back
///    the whole transaction if `deleted = 0`),
/// 5. optional rename of the survivor AFTER `m` is deleted (independent of `m` and
///    guarded by a collision check inside the same transaction).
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

    let mut statements = vec![
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) \
             RETURN s.name AS s_name, m.name AS m_name",
            base_merge_params(tenant_id, surviving_name, merged_name),
        ),
    ];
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

/// Validate merge request fields; returns trimmed `(surviving, merged, new_name_opt)` or a 422 `ApiError`.
pub fn validate_merge_input(
    surviving_name: &str,
    merged_name: &str,
    new_name: Option<&str>,
) -> ApiResult<(String, String, Option<String>)> {
    let survivor = surviving_name.trim();
    let merged = merged_name.trim();
    if survivor.is_empty() || merged.is_empty() {
        return Err(ApiError::unprocessable(
            "surviving_name and merged_name are required.",
        ));
    }
    if char_len(survivor) > MAX_NAME_CHARS || char_len(merged) > MAX_NAME_CHARS {
        return Err(ApiError::unprocessable(format!(
            "Entity names must be at most {MAX_NAME_CHARS} characters."
        )));
    }
    if survivor == merged || surviving_name == merged_name {
        return Err(ApiError::unprocessable(
            "Cannot merge an entity with itself.",
        ));
    }
    validate_name(survivor)?;
    validate_name(merged)?;
    let new_clean = new_name
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string);
    if let Some(ref target) = new_clean {
        if char_len(target) > MAX_NAME_CHARS {
            return Err(ApiError::unprocessable(format!(
                "new_name must be at most {MAX_NAME_CHARS} characters."
            )));
        }
        validate_name(target)?;
    }
    Ok((survivor.to_string(), merged.to_string(), new_clean))
}

fn existence_confirmed(rows: &[Value]) -> bool {
    rows.iter().any(|row| {
        let has_counts = row.get("s_cnt").is_some() || row.get("m_cnt").is_some();
        if has_counts {
            return row_u64(row, "s_cnt") > 0 && row_u64(row, "m_cnt") > 0;
        }
        row.get("s_name").is_some_and(|v| !v.is_null())
            && row.get("m_name").is_some_and(|v| !v.is_null())
    })
}

fn precheck_collision(results: &[Vec<Value>], has_new_name: bool) -> bool {
    if !has_new_name {
        return false;
    }
    let Some(rows) = results.get(1) else {
        return false;
    };
    let Some(first) = rows.first() else {
        return false;
    };
    if first.get("c").is_some() {
        return row_u64(first, "c") > 0;
    }
    // Non-empty rows without a `c` count column indicate an existing matching node.
    true
}

fn cnt_at(results: &[Vec<Value>], index: usize) -> u64 {
    results
        .get(index)
        .and_then(|rows| rows.first())
        .map(|row| {
            if row.get("cnt").is_some() {
                row_u64(row, "cnt")
            } else if row.get("out_cnt").is_some() {
                row_u64(row, "out_cnt")
            } else {
                row_u64(row, "in_cnt")
            }
        })
        .unwrap_or(0)
}

/// Extract the verified `deleted` count from the `DETACH DELETE m` result rows.
///
/// `Ok(None)` means the driver did not return a `deleted` column (scripted mock);
/// callers only treat an explicit `Some(0)` as "nothing was deleted".
fn deleted_count(rows: &[Value]) -> Option<u64> {
    let first = rows.first()?;
    if first.get("deleted").is_some() {
        return Some(row_u64(first, "deleted"));
    }
    if first.get("cnt").is_some() {
        return Some(row_u64(first, "cnt"));
    }
    None
}

fn persisted_name(rows: &[Value]) -> Option<String> {
    let first = rows.first()?;
    first
        .get("name")
        .or_else(|| first.get("new_name"))
        .or_else(|| first.get("final_name"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|name| !name.is_empty())
}

/// Merge `merged_name` into `surviving_name` atomically for `tenant_id`.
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

    // Read-only pre-checks (existence + optional rename collision): never send write
    // statements when either node is missing or `new_name` is already taken.
    let pre_check_count = if has_new_name { 2 } else { 1 };
    let pre_results = state.neo4j.run(&statements[..pre_check_count]).await?;
    let pre_rows = pre_results.first().map(Vec::as_slice).unwrap_or(&[]);
    if !existence_confirmed(pre_rows) {
        return Err(ApiError::not_found(MERGE_NOT_FOUND_MESSAGE));
    }
    if precheck_collision(&pre_results, has_new_name) {
        return Err(ApiError::unprocessable(MERGE_COLLISION_MESSAGE));
    }

    let write_statements = &statements[pre_check_count..];
    let write_results = match state.neo4j.run(write_statements).await {
        Ok(results) => results,
        Err(err) => {
            // The Cypher guards abort and roll back the whole write transaction when
            // `m` was concurrently deleted or `new_name` became occupied in between.
            let guard_triggered = match &err {
                ApiError::BadGateway { detail, .. } => {
                    detail.contains("__merge_guard_deleted__")
                        || detail.contains("__merge_rename_guard_failed__")
                }
                _ => false,
            };
            if guard_triggered {
                return Err(ApiError::not_found(MERGE_CONCURRENT_DELETE_MESSAGE));
            }
            return Err(err);
        }
    };

    // Statement layout inside write_results:
    // [0] outgoing rels, [1] incoming rels, [2] aliases/desc, [3] DETACH DELETE m, optional [4] rename.
    let out_migrated = cnt_at(&write_results, 0);
    let in_migrated = cnt_at(&write_results, 1);
    let delete_rows = write_results.get(3).map(Vec::as_slice).unwrap_or(&[]);
    if deleted_count(delete_rows) == Some(0) {
        return Err(ApiError::not_found(MERGE_CONCURRENT_DELETE_MESSAGE));
    }

    let mut final_name = survivor.clone();
    if let Some(target) = &target_new {
        let rename_rows = write_results.get(4).map(Vec::as_slice).unwrap_or(&[]);
        let Some(actual_name) = persisted_name(rename_rows) else {
            // Never trust a client-side assumption: the rename statement did not persist a row.
            return Err(ApiError::not_found(MERGE_CONCURRENT_DELETE_MESSAGE));
        };
        if actual_name != *target {
            return Err(ApiError::upstream(
                "neo4j",
                format!("rename verification mismatch (expected '{target}')"),
            ));
        }
        final_name = actual_name;
    }

    let total = out_migrated + in_migrated;
    Ok(json!({
        "success": true,
        "surviving_name": final_name,
        "merged_name": merged,
        "relationships_migrated": total,
        "message": format!("成功将 '{merged}' 合并入 '{final_name}'，迁移了 {total} 条关系。"),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_input_validation_rules() {
        assert!(validate_merge_input("A", "A", None).is_err());
        assert!(validate_merge_input(" ", "B", None).is_err());
        assert!(validate_merge_input(&"x".repeat(257), "B", None).is_err());
        assert!(validate_merge_input("A", "B", Some("ok")).is_ok());
        assert_eq!(validate_merge_input(" A ", "B", None).unwrap().0, "A");
    }

    #[test]
    fn merge_statements_scope_every_write_to_tenant() {
        let stmts = merge_statements("tenant1", "A", "B", true, Some("C"));
        assert_eq!(stmts.len(), 7);
        for stmt in &stmts {
            assert!(stmt.cypher.contains("$tenant_id"), "{}", stmt.cypher);
            assert_eq!(stmt.parameters["tenant_id"], "tenant1");
        }
        assert!(!stmts[1].cypher.contains("'A'"));
        // Pre-checks are read-only; write batch is [2..=6].
        for pre in &stmts[..2] {
            assert!(!pre.cypher.contains("DELETE") && !pre.cypher.contains("MERGE"));
            assert!(!pre.cypher.contains("SET s."));
        }
        // Delete runs BEFORE rename, and never depends on the deleted `m`.
        let delete_idx = stmts.iter().position(|s| s.cypher.contains("DETACH DELETE m")).unwrap();
        let rename_idx = stmts.iter().position(|s| s.cypher.contains("s.name = $new_name")).unwrap();
        assert!(delete_idx < rename_idx, "rename must run after DETACH DELETE m");
        assert!(stmts[rename_idx].cypher.contains("name: $old_name"));
        assert!(!stmts[rename_idx].cypher.contains("MATCH (m:Entity"));
        assert!(stmts[delete_idx].cypher.contains("name: $survivor"));
        assert!(stmts[delete_idx].cypher.contains("name: $merged"));
        for stmt in &stmts[2..delete_idx] {
            assert!(stmt.cypher.contains("name: $survivor"), "{}", stmt.cypher);
            assert!(stmt.cypher.contains("name: $merged"), "{}", stmt.cypher);
        }
    }

    #[test]
    fn rename_never_depends_on_deleted_m_or_aliases_of_m() {
        let stmts = merge_statements("t1", "Alice", "Alicia", true, Some("AliceRenamed"));
        let rename = stmts.last().unwrap();
        assert_eq!(rename.parameters["old_name"], "Alice");
        assert_eq!(rename.parameters["new_name"], "AliceRenamed");
        assert!(!rename.cypher.contains("name: $merged"));
        assert!(rename.cypher.contains("s.name = $new_name"));
        assert!(rename.cypher.contains("RETURN s.name AS name"));
    }
}
