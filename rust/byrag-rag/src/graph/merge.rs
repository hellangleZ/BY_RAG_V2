//! Atomic entity merge (`GraphQuerier.merge_entities`).

use serde_json::{json, Value};

use crate::error::{ApiError, ApiResult};
use crate::graph::neo4j::Statement;
use crate::graph::{validate_name, MAX_NAME_CHARS};
use crate::state::AppState;
use crate::util::{char_len, validate_tenant_id};

const MERGE_NOT_FOUND_MESSAGE: &str = "未找到指定实体（或实体不属于当前租户）。";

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

/// Cypher statements for merging `merged` into `surviving` in a single transaction.
///
/// Statement 0 is a read-only existence check (`s_name`/`m_name`); callers MUST run it
/// first and abort with 404 when it returns zero rows before sending the write batch.
/// Every write statement also matches BOTH `(s)` and `(m)` so a concurrent delete
/// between the pre-check and the write transaction yields zero rows (no partial writes).
pub fn merge_statements(
    tenant_id: &str,
    surviving_name: &str,
    merged_name: &str,
    merge_description: bool,
    new_name: Option<&str>,
) -> Vec<Statement> {
    let mut statements = vec![
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) \
             RETURN s.name AS s_name, m.name AS m_name",
            base_merge_params(tenant_id, surviving_name, merged_name),
        ),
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
                 END",
            json!({
                "tenant_id": tenant_id,
                "survivor": surviving_name,
                "merged": merged_name,
                "merge_desc": merge_description,
            }),
        ),
        Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $survivor}), (m:Entity {tenant_id: $tenant_id, name: $merged}) DETACH DELETE m RETURN count(*) AS deleted",
            base_merge_params(tenant_id, surviving_name, merged_name),
        ),
    ];

    if let Some(target) = new_name
        .map(str::trim)
        .filter(|n| !n.is_empty() && *n != surviving_name)
    {
        statements.push(Statement::new(
            "MATCH (e:Entity {tenant_id: $tenant_id, name: $target_name}) RETURN count(e) AS c",
            json!({ "tenant_id": tenant_id, "target_name": target }),
        ));
        statements.push(Statement::new(
            "MATCH (s:Entity {tenant_id: $tenant_id, name: $old_name})
             WHERE NOT EXISTS { MATCH (e:Entity {tenant_id: $tenant_id, name: $new_name}) }
               AND EXISTS { MATCH (m:Entity {tenant_id: $tenant_id, name: $merged}) RETURN 1 }
             SET s.aliases = CASE
                     WHEN $old_name IN COALESCE(s.aliases, []) THEN s.aliases
                     ELSE COALESCE(s.aliases, []) + $old_name
                 END,
                 s.name = $new_name
             RETURN s.name AS name",
            json!({
                "tenant_id": tenant_id,
                "old_name": surviving_name,
                "new_name": target,
                "merged": merged_name,
            }),
        ));
    }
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

fn name_collision(results: &[Vec<Value>]) -> bool {
    let Some(rows) = results.get(5) else {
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
        .map(|row| row_u64(row, "cnt"))
        .unwrap_or(0)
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
    let target_new = new_clean.filter(|n| n != &survivor);
    let statements = merge_statements(
        tenant_id,
        &survivor,
        &merged,
        merge_description,
        target_new.as_deref(),
    );
    // Read-only existence pre-check: never send write statements when either node
    // is missing in this tenant (Neo4j commits successful statements in a batch even
    // when another statement matched zero rows).
    let pre_results = state.neo4j.run(&statements[..1]).await?;
    let pre_rows = pre_results.first().map(Vec::as_slice).unwrap_or(&[]);
    if !existence_confirmed(pre_rows) {
        return Err(ApiError::not_found(MERGE_NOT_FOUND_MESSAGE));
    }
    let mut results = state.neo4j.run(&statements[1..]).await?;
    results.insert(0, pre_results.into_iter().next().unwrap_or_default());

    let out_migrated = cnt_at(&results, 1);
    let in_migrated = cnt_at(&results, 2);
    let mut final_name = survivor.clone();
    if let Some(target) = &target_new {
        if !name_collision(&results) {
            final_name = target.clone();
        }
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
        // Pre-check is read-only; every write statement requires both nodes.
        assert!(!stmts[0].cypher.contains("DELETE") && !stmts[0].cypher.contains("MERGE"));
        assert!(stmts[4].cypher.contains("DETACH DELETE m"));
        assert!(stmts[4].cypher.contains("name: $survivor"));
        assert!(stmts[4].cypher.contains("name: $merged"));
        for stmt in &stmts[1..4] {
            assert!(stmt.cypher.contains("name: $survivor"), "{}", stmt.cypher);
            assert!(stmt.cypher.contains("name: $merged"), "{}", stmt.cypher);
        }
        assert!(stmts[6].cypher.contains("MATCH (m:Entity {tenant_id: $tenant_id, name: $merged})"));
    }
}
