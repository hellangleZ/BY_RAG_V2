//! Qdrant filter construction and local visibility checks.

use serde_json::{json, Value};

use crate::error::VectorError;
use crate::types::{VectorHit, VectorQuery, ALLOWED_RECALL_TIERS, PRIVATE_TIERS, SHARED_TIERS};

/// `{"key": <key>, "match": {"value": <value>}}`
pub(crate) fn match_value(key: &str, value: &str) -> Value {
    json!({"key": key, "match": {"value": value}})
}

/// `{"key": <key>, "match": {"any": [<values>]}}`
pub(crate) fn match_any(key: &str, values: &[String]) -> Value {
    json!({"key": key, "match": {"any": values}})
}

/// Filter for a delete request: tenant AND workspace AND (entry_id OR path).
pub(crate) fn delete_filter(
    tenant_id: &str,
    workspace_id: &str,
    entry_id: Option<&str>,
    path: Option<&str>,
) -> Result<Value, VectorError> {
    require(tenant_id, "tenant_id")?;
    require(workspace_id, "workspace_id")?;
    let selector = match (entry_id, path) {
        (Some(entry_id), _) if !entry_id.is_empty() => match_value("entry_id", entry_id),
        (_, Some(path)) if !path.is_empty() => match_value("path", path),
        _ => {
            return Err(VectorError::InvalidArgument(
                "delete requires entry_id or path; refusing to delete a whole workspace".into(),
            ))
        }
    };
    Ok(json!({
        "must": [
            match_value("amf_tenant_id", tenant_id),
            match_value("amf_workspace_id", workspace_id),
            selector,
        ]
    }))
}

/// Filter for a batched delete: tenant AND workspace AND `entry_id IN ids`.
///
/// An empty or blank-only id list matches nothing and is rejected, so a call can
/// never delete a whole workspace.
pub(crate) fn delete_many_filter(
    tenant_id: &str,
    workspace_id: &str,
    entry_ids: &[String],
) -> Result<Value, VectorError> {
    require(tenant_id, "tenant_id")?;
    require(workspace_id, "workspace_id")?;
    let ids: Vec<String> = entry_ids
        .iter()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect();
    if ids.is_empty() {
        return Err(VectorError::InvalidArgument(
            "delete_many requires at least one entry_id; refusing to delete a whole workspace"
                .into(),
        ));
    }
    Ok(json!({
        "must": [
            match_value("amf_tenant_id", tenant_id),
            match_value("amf_workspace_id", workspace_id),
            match_any("entry_id", &ids),
        ]
    }))
}

/// Filter for an orphan cleanup: tenant AND workspace AND `entry_id NOT IN keep_ids`.
///
/// An empty or blank-only `keep_ids` list yields a filter without `must_not`,
/// so every point of the workspace is selected — an empty `any` array is never
/// sent (Qdrant rejects it) and a `must_not` over nothing would be ambiguous.
pub(crate) fn prune_filter(
    tenant_id: &str,
    workspace_id: &str,
    keep_entry_ids: &[String],
) -> Result<Value, VectorError> {
    require(tenant_id, "tenant_id")?;
    require(workspace_id, "workspace_id")?;
    let must = vec![
        match_value("amf_tenant_id", tenant_id),
        match_value("amf_workspace_id", workspace_id),
    ];
    let ids: Vec<String> = keep_entry_ids
        .iter()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
        .collect();
    if ids.is_empty() {
        return Ok(json!({ "must": must }));
    }
    Ok(json!({
        "must": must,
        "must_not": [match_any("entry_id", &ids)],
    }))
}

/// Filter for a search request.
///
/// Always restricts to tenant AND workspace. Unless the actor is a workspace
/// admin/owner, it also restricts visibility to shared tiers or the actor's own
/// private entries; that clause is evaluated by Qdrant, so other users' private
/// entries are never transferred. Path prefixes are not expressible here and
/// are applied locally by the caller.
pub(crate) fn search_filter(query: &VectorQuery) -> Value {
    let mut must = vec![
        match_value("amf_tenant_id", &query.tenant_id),
        match_value("amf_workspace_id", &query.workspace_id),
    ];
    if let Some(clause) = visibility_clause(query) {
        must.push(clause);
    } else {
        // Privileged callers skip the visibility clause; still pin `tier` to the
        // supported allowlist so legacy `wm`/`graph` Qdrant points never recall.
        must.push(match_any("tier", &tier_allowlist(query)));
    }
    for (key, values) in [
        ("tier", &query.tiers),
        ("scope", &query.scopes),
        ("memory_kind", &query.memory_kinds),
    ] {
        if key == "tier" && query.actor_is_privileged() {
            // Already constrained by `tier_allowlist` above; avoid duplicate key.
            continue;
        }
        let values = cleaned(values);
        if !values.is_empty() {
            must.push(match_any(key, &values));
        }
    }
    json!({ "must": must })
}

/// The allowed Qdrant `tier` values for this query (intersection of caller's
/// `tiers` filter and [`ALLOWED_RECALL_TIERS`]; falls back to allowlist when the
/// intersection is empty so nothing matches).
fn tier_allowlist(query: &VectorQuery) -> Vec<String> {
    let caller = cleaned(&query.tiers);
    if caller.is_empty() {
        return ALLOWED_RECALL_TIERS.iter().map(|s| s.to_string()).collect();
    }
    let allowed: Vec<String> = caller
        .into_iter()
        .filter(|t| ALLOWED_RECALL_TIERS.contains(&t.as_str()))
        .collect();
    if allowed.is_empty() {
        vec!["__no_matching_tier__".to_string()]
    } else {
        allowed
    }
}

/// The actor-visibility clause, or `None` when the actor sees everything.
fn visibility_clause(query: &VectorQuery) -> Option<Value> {
    if query.actor_is_privileged() {
        return None;
    }
    // Non-privileged actors see ONLY `semantic` (shared) or their own
    // `preferences`/`stm` entries; legacy `wm`/`graph` points can never match.
    let mut should = vec![match_any("tier", &shared_tiers())];
    if let Some(actor) = query
        .actor_user_id
        .as_deref()
        .map(str::trim)
        .filter(|actor| !actor.is_empty())
    {
        should.push(json!({
            "must": [
                match_any("tier", &private_tiers()),
                match_value("owner_user_id", actor),
            ]
        }));
    }
    Some(json!({ "should": should }))
}

fn shared_tiers() -> Vec<String> {
    SHARED_TIERS
        .iter()
        .map(|tier| (*tier).to_string())
        .collect()
}

fn private_tiers() -> Vec<String> {
    PRIVATE_TIERS
        .iter()
        .map(|tier| (*tier).to_string())
        .collect()
}

/// Trim a list and drop empty entries.
pub(crate) fn cleaned(values: &Option<Vec<String>>) -> Vec<String> {
    values
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .collect()
}

/// Whether any optional list is present but empty (which matches nothing).
pub(crate) fn has_empty_list(query: &VectorQuery) -> bool {
    [
        &query.tiers,
        &query.scopes,
        &query.memory_kinds,
        &query.path_prefixes,
    ]
    .iter()
    .any(|values| {
        values
            .as_deref()
            .is_some_and(|values| values.iter().all(|value| value.trim().is_empty()))
    })
}

/// Whether `path` starts with one of `prefixes`.
pub(crate) fn matches_path_prefix(path: &str, prefixes: &[String]) -> bool {
    prefixes.iter().any(|prefix| path.starts_with(prefix))
}

/// Local re-check of the server-side filter.
///
/// Qdrant already enforces tenant, workspace and visibility. This second check
/// keeps a misbehaving proxy from leaking entries of another tenant or another
/// user's private entries. `payload_tenant_id` / `payload_workspace_id` are the
/// values stored on the point, or `None` when the payload omitted them.
pub(crate) fn is_visible(
    hit: &VectorHit,
    query: &VectorQuery,
    payload_tenant_id: Option<&str>,
    payload_workspace_id: Option<&str>,
) -> bool {
    if payload_tenant_id.is_some_and(|tenant| tenant != query.tenant_id) {
        return false;
    }
    if payload_workspace_id.is_some_and(|workspace| workspace != query.workspace_id) {
        return false;
    }
    if !ALLOWED_RECALL_TIERS.contains(&hit.tier.as_str()) {
        return false;
    }
    if query.actor_is_privileged() {
        return true;
    }
    if SHARED_TIERS.contains(&hit.tier.as_str()) {
        return true;
    }
    PRIVATE_TIERS.contains(&hit.tier.as_str())
        && query
            .actor_user_id
            .as_deref()
            .map(str::trim)
            .is_some_and(|actor| !actor.is_empty() && hit.owner_user_id == actor)
}

fn require(value: &str, name: &str) -> Result<(), VectorError> {
    if value.trim().is_empty() {
        return Err(VectorError::InvalidArgument(format!("{name} is required")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn must(filter: &Value) -> &Vec<Value> {
        filter["must"].as_array().expect("must array")
    }

    #[test]
    fn delete_filter_requires_tenant_workspace_and_selector() {
        let filter = delete_filter("t1", "w1", Some("e1"), None).expect("filter");
        assert_eq!(
            filter,
            json!({"must": [
                {"key": "amf_tenant_id", "match": {"value": "t1"}},
                {"key": "amf_workspace_id", "match": {"value": "w1"}},
                {"key": "entry_id", "match": {"value": "e1"}},
            ]})
        );

        let by_path = delete_filter("t1", "w1", None, Some("memory/a.md")).expect("filter");
        assert_eq!(
            must(&by_path)[2],
            json!({"key": "path", "match": {"value": "memory/a.md"}})
        );

        // entry_id wins when both are given.
        let both = delete_filter("t1", "w1", Some("e1"), Some("p")).expect("filter");
        assert_eq!(both, filter);
    }

    #[test]
    fn delete_filter_rejects_missing_selector_and_ids() {
        assert!(matches!(
            delete_filter("t1", "w1", None, None),
            Err(VectorError::InvalidArgument(_))
        ));
        assert!(matches!(
            delete_filter("t1", "w1", Some(""), Some("")),
            Err(VectorError::InvalidArgument(_))
        ));
        assert!(matches!(
            delete_filter("", "w1", Some("e1"), None),
            Err(VectorError::InvalidArgument(_))
        ));
        assert!(matches!(
            delete_filter("t1", "  ", Some("e1"), None),
            Err(VectorError::InvalidArgument(_))
        ));
    }

    #[test]
    fn delete_many_filter_scopes_tenant_workspace_and_ids() {
        let filter = delete_many_filter("t1", "w1", &["e1".into(), " e2 ".into(), "".into()])
            .expect("filter");
        assert_eq!(
            filter,
            json!({"must": [
                {"key": "amf_tenant_id", "match": {"value": "t1"}},
                {"key": "amf_workspace_id", "match": {"value": "w1"}},
                {"key": "entry_id", "match": {"any": ["e1", "e2"]}},
            ]})
        );
    }

    #[test]
    fn delete_many_filter_rejects_empty_ids_and_blank_scope() {
        assert!(matches!(
            delete_many_filter("t1", "w1", &[]),
            Err(VectorError::InvalidArgument(_))
        ));
        assert!(matches!(
            delete_many_filter("t1", "w1", &[" ".into(), "".into()]),
            Err(VectorError::InvalidArgument(_))
        ));
        assert!(matches!(
            delete_many_filter("", "w1", &["e1".into()]),
            Err(VectorError::InvalidArgument(_))
        ));
        assert!(matches!(
            delete_many_filter("t1", "  ", &["e1".into()]),
            Err(VectorError::InvalidArgument(_))
        ));
    }

    #[test]
    fn search_filter_has_tenant_workspace_and_actor_clause() {
        let query = VectorQuery::new("q", "t1", "w1").with_actor(Some("u1".into()), None);
        let filter = search_filter(&query);
        let must = must(&filter);
        assert_eq!(must.len(), 3);
        assert_eq!(
            must[0],
            json!({"key": "amf_tenant_id", "match": {"value": "t1"}})
        );
        assert_eq!(
            must[1],
            json!({"key": "amf_workspace_id", "match": {"value": "w1"}})
        );
        assert_eq!(
            must[2],
            json!({"should": [
                {"key": "tier", "match": {"any": ["semantic"]}},
                {"must": [
                    {"key": "tier", "match": {"any": ["private", "stm", "preferences"]}},
                    {"key": "owner_user_id", "match": {"value": "u1"}},
                ]},
            ]})
        );
    }

    #[test]
    fn anonymous_actor_only_sees_shared_tiers() {
        let filter = search_filter(&VectorQuery::new("q", "t1", "w1"));
        assert_eq!(
            must(&filter)[2],
            json!({"should": [{"key": "tier", "match": {"any": ["semantic"]}}]})
        );
    }

    #[test]
    fn privileged_actor_has_no_visibility_clause() {
        let query =
            VectorQuery::new("q", "t1", "w1").with_actor(Some("u1".into()), Some("admin".into()));
        let must = must(&search_filter(&query)).clone();
        assert_eq!(must.len(), 3);
        assert!(must
            .iter()
            .all(|condition| condition.get("should").is_none()));
    }

    #[test]
    fn optional_filters_are_combined_with_must() {
        let mut query = VectorQuery::new("q", "t1", "w1");
        query.tiers = Some(vec!["semantic".into(), " ".into()]);
        query.scopes = Some(vec!["workspace".into()]);
        query.memory_kinds = Some(vec!["note".into(), "fact".into()]);
        let must = must(&search_filter(&query)).clone();
        assert_eq!(must.len(), 6);
        assert_eq!(
            must[3],
            json!({"key": "tier", "match": {"any": ["semantic"]}})
        );
        assert_eq!(
            must[4],
            json!({"key": "scope", "match": {"any": ["workspace"]}})
        );
        assert_eq!(
            must[5],
            json!({"key": "memory_kind", "match": {"any": ["note", "fact"]}})
        );
    }

    #[test]
    fn empty_lists_are_detected() {
        let mut query = VectorQuery::new("q", "t1", "w1");
        assert!(!has_empty_list(&query));
        query.tiers = Some(vec![" ".into()]);
        assert!(has_empty_list(&query));
        query.tiers = None;
        query.path_prefixes = Some(vec![]);
        assert!(has_empty_list(&query));
    }

    #[test]
    fn path_prefix_matching_is_local() {
        let prefixes = vec!["memory/".to_string(), "docs/".to_string()];
        assert!(matches_path_prefix("memory/a.md", &prefixes));
        assert!(matches_path_prefix("docs/x/y.md", &prefixes));
        assert!(!matches_path_prefix("other/a.md", &prefixes));
        assert!(!matches_path_prefix("", &prefixes));
    }

    #[test]
    fn local_visibility_mirrors_the_server_clause() {
        let hit = |tier: &str, owner: &str| VectorHit {
            tier: tier.into(),
            owner_user_id: owner.into(),
            ..VectorHit::default()
        };
        let member = VectorQuery::new("q", "t1", "w1").with_actor(Some("u1".into()), None);
        assert!(is_visible(
            &hit("semantic", ""),
            &member,
            Some("t1"),
            Some("w1")
        ));
        // Legacy `wm`/`graph` tiers are never visible, even to owners or admins.
        for legacy in ["graph", "wm"] {
            assert!(!is_visible(
                &hit(legacy, "u1"),
                &member,
                Some("t1"),
                Some("w1")
            ));
            assert!(!is_visible(
                &hit(legacy, ""),
                &member,
                Some("t1"),
                Some("w1")
            ));
        }
        assert!(is_visible(
            &hit("private", "u1"),
            &member,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("private", "u2"),
            &member,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("private", ""),
            &member,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("team", "u1"),
            &member,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("semantic", ""),
            &member,
            Some("t2"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("semantic", ""),
            &member,
            Some("t1"),
            Some("w2")
        ));

        let admin =
            VectorQuery::new("q", "t1", "w1").with_actor(Some("u1".into()), Some("owner".into()));
        assert!(is_visible(
            &hit("private", "u2"),
            &admin,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("private", "u2"),
            &admin,
            Some("t2"),
            Some("w1")
        ));

        let anonymous = VectorQuery::new("q", "t1", "w1");
        assert!(!is_visible(&hit("private", "u1"), &anonymous, None, None));
    }

    #[test]
    fn contract_private_tiers_are_owner_scoped() {
        let hit = |tier: &str, owner: &str| VectorHit {
            tier: tier.into(),
            owner_user_id: owner.into(),
            ..VectorHit::default()
        };
        let member = VectorQuery::new("q", "t1", "w1").with_actor(Some("u1".into()), None);
        for tier in ["stm", "preferences"] {
            assert!(
                is_visible(&hit(tier, "u1"), &member, Some("t1"), Some("w1")),
                "{tier}"
            );
            assert!(
                !is_visible(&hit(tier, "u2"), &member, Some("t1"), Some("w1")),
                "{tier}"
            );
            assert!(
                !is_visible(&hit(tier, ""), &member, Some("t1"), Some("w1")),
                "{tier}"
            );
        }
        let anonymous = VectorQuery::new("q", "t1", "w1");
        assert!(!is_visible(&hit("stm", "u1"), &anonymous, None, None));
        let admin = VectorQuery::new("q", "t1", "w1").with_actor(None, Some("admin".into()));
        assert!(is_visible(
            &hit("stm", "u2"),
            &admin,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("wm", "u2"),
            &admin,
            Some("t1"),
            Some("w1")
        ));
        assert!(!is_visible(
            &hit("graph", "u2"),
            &admin,
            Some("t1"),
            Some("w1")
        ));
    }
}
