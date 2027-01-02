//! Unit tests for the persistence layer.

use super::*;
use crate::config::{MemoryConfig, TenantAllowList};
use byrag_types::{Metadata, Scope, Tier};

fn state(root: &Path) -> Arc<WorkspaceState> {
    let config = MemoryConfig::new(root, Some("k".into()), TenantAllowList::parse("*"));
    WorkspaceRegistry::new()
        .get_or_open(&config, "t1", "w1")
        .unwrap()
}

fn plan(tier: Tier, path: &str, mode: WriteMode, key: Option<&str>, content: &str) -> WritePlan {
    let mut metadata = Metadata::new();
    metadata.insert("user_id".into(), Value::String("alice".into()));
    if let Some(key) = key {
        metadata.insert("key".into(), Value::String(key.into()));
    }
    WritePlan {
        tier,
        scope: Scope::Project,
        path: path.to_string(),
        content: content.to_string(),
        metadata,
        mode,
        owner: Some("alice".into()),
        pref_key: key.map(str::to_string),
        logical_key: key.map(|key| format!("preferences:alice:{key}")),
        ttl_s: None,
        expires_at: None,
        supersedes: Vec::new(),
        auto_supersede: false,
    }
}

#[test]
fn append_assigns_line_start_and_indexes_entry() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());

    let first = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Semantic,
            "memory/x.md",
            WriteMode::Append,
            None,
            "alpha",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    assert_eq!(first.line_start, 1);

    let second = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Semantic,
            "memory/x.md",
            WriteMode::Append,
            None,
            "beta",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    assert_eq!(second.line_start, 3);
    assert_eq!(state.index.count_entries().unwrap(), 2);
    assert_eq!(state.index.file_line_count("memory/x.md").unwrap(), Some(4));
}

#[test]
fn preference_upsert_leaves_a_single_logical_entry() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    let path = "preferences/alice.md";

    let first = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Preferences,
            path,
            WriteMode::ReplaceInFile,
            Some("lang"),
            "- lang: zh",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    let second = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Preferences,
            path,
            WriteMode::ReplaceInFile,
            Some("lang"),
            "- lang: en",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    let other = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Preferences,
            path,
            WriteMode::ReplaceInFile,
            Some("theme"),
            "- theme: dark",
        )),
        "t1",
        "w1",
    )
    .unwrap();

    assert!(first.superseded_entry_ids.is_empty(), "first version");
    assert_eq!(second.superseded_entry_ids, vec![first.entry_id.clone()]);
    assert!(
        other.superseded_entry_ids.is_empty(),
        "a new key replaces nothing"
    );

    let rows = state.index.entries_for_path(path).unwrap();
    assert_eq!(rows.len(), 2);
    let lang = rows
        .iter()
        .find(|row| row.pref_key.as_deref() == Some("lang"))
        .unwrap();
    assert_eq!(lang.entry_id, second.entry_id);
    assert_eq!(lang.content, "- lang: en");
    assert_ne!(lang.entry_id, first.entry_id);
    assert!(rows.iter().any(|row| row.entry_id == other.entry_id));
    assert_eq!(state.index.entry_by_id(&first.entry_id).unwrap(), None);

    let text = std::fs::read_to_string(state.root.join(path)).unwrap();
    assert_eq!(iter_entries(&text).len(), 2);
}

#[test]
fn adding_a_key_keeps_the_other_keys_indexed() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    let path = "preferences/alice.md";
    for (key, body) in [("lang", "- lang: zh"), ("theme", "- theme: dark")] {
        persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Preferences,
                path,
                WriteMode::ReplaceInFile,
                Some(key),
                body,
            )),
            "t1",
            "w1",
        )
        .unwrap();
    }
    let rows = state.index.entries_for_path(path).unwrap();
    assert_eq!(rows.len(), 2, "second key must not evict the first");
    let text = std::fs::read_to_string(state.root.join(path)).unwrap();
    assert_eq!(iter_entries(&text).len(), 2);

    // rewriting the first key still leaves exactly two logical entries
    persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Preferences,
            path,
            WriteMode::ReplaceInFile,
            Some("lang"),
            "- lang: en",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    let rows = state.index.entries_for_path(path).unwrap();
    assert_eq!(rows.len(), 2);
    let lang = rows
        .iter()
        .find(|row| row.pref_key.as_deref() == Some("lang"))
        .unwrap();
    assert_eq!(lang.content, "- lang: en");
    let text = std::fs::read_to_string(state.root.join(path)).unwrap();
    assert_eq!(iter_entries(&text).len(), 2);
}

#[tokio::test]
async fn explicit_supersedes_marks_old_semantic_entries_and_excludes_them_from_search() {
    let dir = tempfile::tempdir().unwrap();
    let service = crate::service::MemoryService::new(crate::config::MemoryConfig::new(
        dir.path(),
        Some("k".into()),
        crate::config::TenantAllowList::parse("*"),
    ));
    let first = service
        .write(
            serde_json::from_value(serde_json::json!({
                "tenant_id": "t1", "workspace_id": "w1", "tier": "semantic",
                "actor_user_id": "alice", "content": "old rollback window is 30 minutes"
            }))
            .unwrap(),
        )
        .await
        .unwrap();
    let second = service
        .write(serde_json::from_value(serde_json::json!({
            "tenant_id": "t1", "workspace_id": "w1", "tier": "semantic",
            "actor_user_id": "alice", "content": "new rollback window is 15 minutes",
            "data": {"text": "new rollback window is 15 minutes", "supersedes": [first.entry_id]}
        })).unwrap())
        .await
        .unwrap();
    assert!(
        second.superseded_entry_ids.is_empty(),
        "append mode reports superseded via metadata"
    );

    let search = |q: &str, include: bool| byrag_types::SearchRequest {
        tenant_id: "t1".into(),
        workspace_id: "w1".into(),
        query: q.into(),
        top_k: Some(10),
        tiers: None,
        scopes: None,
        memory_kinds: None,
        path_prefixes: None,
        include_superseded: include,
        target: None,
        entity: None,
        relation: None,
        as_of: None,
        valid_at: None,
        actor_user_id: Some("alice".into()),
        actor_role: None,
    };
    let default_hits = service
        .search(search("rollback window", false))
        .await
        .unwrap()
        .hits;
    assert_eq!(default_hits.len(), 1);
    assert_eq!(
        default_hits[0].entry_id.as_deref(),
        Some(second.entry_id.as_str())
    );

    let all_hits = service
        .search(search("rollback window", true))
        .await
        .unwrap()
        .hits;
    assert_eq!(all_hits.len(), 2);
    let old_hit = all_hits
        .iter()
        .find(|h| h.entry_id.as_deref() == Some(first.entry_id.as_str()))
        .unwrap();
    assert_eq!(
        old_hit.metadata["superseded_by"],
        serde_json::json!(second.entry_id)
    );
}

#[test]
fn replace_in_file_reports_only_the_previous_version_of_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    let path = "preferences/alice.md";
    let mut ids = Vec::new();
    for round in 0..3 {
        let response = persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Preferences,
                path,
                WriteMode::ReplaceInFile,
                Some("lang"),
                &format!("- lang: v{round}"),
            )),
            "t1",
            "w1",
        )
        .unwrap();
        let expected: Vec<String> = ids.last().cloned().into_iter().collect();
        assert_eq!(response.superseded_entry_ids, expected, "round {round}");
        ids.push(response.entry_id);
    }
    assert_eq!(state.index.count_entries().unwrap(), 1);
}

#[test]
fn append_reports_no_superseded_entry() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    for content in ["alpha", "beta"] {
        let response = persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Semantic,
                "memory/x.md",
                WriteMode::Append,
                None,
                content,
            )),
            "t1",
            "w1",
        )
        .unwrap();
        assert!(response.superseded_entry_ids.is_empty());
    }
}

#[test]
fn rebuild_restores_index_from_markdown() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Semantic,
            "memory/x.md",
            WriteMode::Append,
            None,
            "alpha",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Stm,
            "stm/alice/c1.md",
            WriteMode::Append,
            None,
            "conversation note",
        )),
        "t1",
        "w1",
    )
    .unwrap();

    state
        .index
        .with_writer(|tx| {
            tx.execute("DELETE FROM entries", [])?;
            Ok(())
        })
        .unwrap();
    assert_eq!(state.index.count_entries().unwrap(), 0);

    let indexed = rebuild(&state).unwrap();
    assert_eq!(indexed, 2);
    assert_eq!(state.index.count_entries().unwrap(), 2);
    assert_eq!(state.index.distinct_paths().unwrap().len(), 2);
}

#[test]
fn rows_from_markdown_skips_entries_without_id_or_content() {
    let mut text = format_entry(&Metadata::new(), "no id");
    let mut meta = Metadata::new();
    meta.insert("id".into(), Value::String("a".into()));
    text.push_str(&format_entry(&meta, ""));
    meta.insert("tier".into(), Value::String("wm".into()));
    text.push_str(&format_entry(&meta, "state"));
    let rows = rows_from_markdown("wm/alice/t.md", &text);
    assert_eq!(rows.len(), 0, "legacy wm entries are never indexed");

    let mut ok_text = String::new();
    let mut ok_meta = Metadata::new();
    ok_meta.insert("id".into(), Value::String("b".into()));
    ok_meta.insert("tier".into(), Value::String("stm".into()));
    ok_text.push_str(&format_entry(&ok_meta, "summary text"));
    let ok_rows = rows_from_markdown("stm/alice/t.md", &ok_text);
    assert_eq!(ok_rows.len(), 1);
    assert_eq!(ok_rows[0].tier, Tier::Stm);
    assert_eq!(ok_rows[0].logical_key.as_deref(), None);
}

#[tokio::test]
async fn delete_matching_compacts_file_and_index() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    let first = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Semantic,
            "memory/x.md",
            WriteMode::Append,
            None,
            "alpha",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Semantic,
            "memory/x.md",
            WriteMode::Append,
            None,
            "beta",
        )),
        "t1",
        "w1",
    )
    .unwrap();

    let removed = delete_matching(
        state.clone(),
        "memory/x.md".to_string(),
        vec![first.entry_id.clone()],
    )
    .await
    .unwrap();
    assert_eq!(removed, vec![first.entry_id]);
    assert_eq!(state.index.count_entries().unwrap(), 1);

    let missing = delete_matching(
        state.clone(),
        "memory/nope.md".to_string(),
        vec!["x".into()],
    )
    .await
    .unwrap();
    assert!(missing.is_empty());
}

/// Map each entry id in `text` to the 1-based line of its `am:entry` header.
fn header_lines_on_disk(text: &str) -> std::collections::BTreeMap<String, u64> {
    text.lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let meta = byrag_types::parse_entry_header(line)?;
            let id = meta.get("id")?.as_str()?.to_string();
            Some((id, idx as u64 + 1))
        })
        .collect()
}

#[test]
fn replace_in_file_resyncs_every_line_number_after_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    let path = "preferences/alice.md";

    // Four 1-line preferences share one file: headers start on lines 1, 3, 5, 7.
    let keys = ["k1", "k2", "k3", "k4"];
    let mut entry_ids = std::collections::HashMap::new();
    for key in keys {
        let written = persist_entry(
            &state,
            &prepare_write(plan(
                Tier::Preferences,
                path,
                WriteMode::ReplaceInFile,
                Some(key),
                &format!("{key}_initial_value"),
            )),
            "t1",
            "w1",
        )
        .unwrap();
        assert_eq!(written.line_start, 2 * (entry_ids.len() as u64) + 1);
        entry_ids.insert(key, written.entry_id);
    }

    // Overwrite `k2` (middle of the file) with a much longer body. Compaction
    // removes the old `k2` and appends the new one at EOF, so `k3` and `k4` shift
    // up by 2 lines while their superseding-free rows are untouched in disk order.
    let long_k2 = (0..8)
        .map(|n| format!("{key}_long_body_{n}", key = "k2"))
        .collect::<Vec<_>>()
        .join("\n");
    let k2_v2 = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Preferences,
            path,
            WriteMode::ReplaceInFile,
            Some("k2"),
            &long_k2,
        )),
        "t1",
        "w1",
    )
    .unwrap();
    assert_eq!(k2_v2.superseded_entry_ids, vec![entry_ids["k2"].clone()]);
    entry_ids.insert("k2", k2_v2.entry_id.clone());

    // After compaction + append, on-disk header lines are:
    // k1 -> 1, k3 -> 3, k4 -> 5, k2(v2) -> 7 (appended at EOF).
    assert_eq!(k2_v2.line_start, 7);
    assert_path_lines_match_disk(&state, path, &entry_ids);

    // Now overwrite `k1` (first entry) with a 1-line body again. Removing `k1`
    // shifts `k3` from 3 -> 1, `k4` from 5 -> 3, and `k2` from 7 -> 5; the new
    // `k1` lands after them on line 14 (NOT line 1!).
    let k1_v2 = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Preferences,
            path,
            WriteMode::ReplaceInFile,
            Some("k1"),
            "k1_replaced_short",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    assert_eq!(k1_v2.superseded_entry_ids, vec![entry_ids["k1"].clone()]);
    entry_ids.insert("k1", k1_v2.entry_id.clone());

    let disk = std::fs::read_to_string(state.root.join(path)).unwrap();
    assert!(disk.contains("k1_replaced_short"));
    assert!(!disk.contains("k1_initial_value"));
    assert!(!disk.contains("k2_initial_value"));

    assert_path_lines_match_disk(&state, path, &entry_ids);
    assert_eq!(
        k1_v2.line_start, 14,
        "line_start returned for the appended replacement must match its actual EOF header line"
    );

    // Search for tokens on entries AFTER the compacted entries: each must come
    // back at its current line, never the stale pre-compact line.
    for (key, token, expected_line, stale_line) in [
        ("k3", "k3_initial_value", 1, 5),
        ("k4", "k4_initial_value", 3, 7),
        ("k2", "k2_long_body_5", 5, 7),
    ] {
        let hits = state
            .index
            .search(
                &crate::tokenizer::build_match_queries(token)[0],
                &crate::index::SearchFilters::default(),
                10,
            )
            .unwrap();
        let hit = hits
            .iter()
            .find(|hit| hit.row.entry_id == entry_ids[key])
            .unwrap_or_else(|| panic!("expected search hit for {key} ({token})"));
        assert_eq!(
            hit.row.line, expected_line,
            "{key} line stale? expected {expected_line}, not pre-compact {stale_line}"
        );
        assert_ne!(hit.row.line, stale_line);
        assert!(hit.row.content.contains(token));
    }
}

fn assert_path_lines_match_disk(
    state: &WorkspaceState,
    path: &str,
    expected_ids: &std::collections::HashMap<&str, String>,
) {
    let text = std::fs::read_to_string(state.root.join(path)).unwrap();
    let disk_lines = header_lines_on_disk(&text);
    assert_eq!(disk_lines.len(), expected_ids.len());
    let rows = state.index.entries_for_path(path).unwrap();
    assert_eq!(rows.len(), expected_ids.len());
    let mut seen_lines = std::collections::BTreeSet::new();
    for row in &rows {
        assert_eq!(
            disk_lines.get(&row.entry_id),
            Some(&row.line),
            "index line {} for {:?} differs from disk header line {:?}",
            row.line,
            row.pref_key,
            disk_lines.get(&row.entry_id)
        );
        assert!(
            seen_lines.insert(row.line),
            "two rows share line {}",
            row.line
        );
        let header_line = text.lines().nth((row.line - 1) as usize).unwrap();
        assert!(byrag_types::parse_entry_header(header_line).is_some());
    }
    for (key, id) in expected_ids {
        assert!(
            rows.iter().any(|row| &row.entry_id == id),
            "missing current id for key {key}"
        );
    }
}

#[tokio::test]
async fn memory_service_search_reports_shifted_lines_after_replace_in_file() {
    use crate::{MemoryService, TenantAllowList};
    use byrag_types::{SearchRequest, WriteRequest};

    let dir = tempfile::tempdir().unwrap();
    let config = MemoryConfig::new(dir.path(), Some("k".into()), TenantAllowList::parse("*"));
    let service = MemoryService::new(config);

    let write_pref = |key: &str, body: &str| -> WriteRequest {
        serde_json::from_value(serde_json::json!({
            "tenant_id": "t1",
            "workspace_id": "w1",
            "tier": "preferences",
            "scope": "project",
            "content": body,
            "key": key,
            "actor_user_id": "alice",
        }))
        .unwrap()
    };

    let mut written = Vec::new();
    for (key, body) in [
        ("pkeyone", "zebraone\nextra line one\nextra line two"),
        ("pkeytwo", "zebratwo single line"),
        ("pkeythree", "zebrathree trailing uniquezebra"),
    ] {
        written.push(service.write(write_pref(key, body)).await.unwrap());
    }
    let path = written[0].path.clone();
    assert_eq!(written[1].path, path);
    assert_eq!(written[2].path, path);

    let third_line_before = service
        .search(SearchRequest {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            query: "uniquezebra".into(),
            top_k: Some(5),
            tiers: None,
            scopes: None,
            memory_kinds: None,
            path_prefixes: None,
            include_superseded: false,
            target: None,
            entity: None,
            relation: None,
            as_of: None,
            valid_at: None,
            actor_user_id: Some("alice".into()),
            actor_role: None,
        })
        .await
        .unwrap()
        .hits
        .into_iter()
        .find(|hit| hit.entry_id.as_deref() == Some(written[2].entry_id.as_str()))
        .expect("third preference indexed")
        .line;

    // Replacing the first preference (4 lines -> 2 lines) compacts the file and
    // shifts every following entry up by 2 lines.
    let replaced = service
        .write(write_pref("pkeyone", "zebraone replaced"))
        .await
        .unwrap();
    assert_eq!(
        replaced.superseded_entry_ids,
        vec![written[0].entry_id.clone()]
    );

    let root = dir.path().join("t1").join("w1");
    let disk = std::fs::read_to_string(root.join(&path)).unwrap();
    let expected_lines = header_lines_on_disk(&disk);
    assert_eq!(expected_lines.len(), 3);

    let third_hit = service
        .search(SearchRequest {
            tenant_id: "t1".into(),
            workspace_id: "w1".into(),
            query: "uniquezebra".into(),
            top_k: Some(5),
            tiers: None,
            scopes: None,
            memory_kinds: None,
            path_prefixes: None,
            include_superseded: false,
            target: None,
            entity: None,
            relation: None,
            as_of: None,
            valid_at: None,
            actor_user_id: Some("alice".into()),
            actor_role: None,
        })
        .await
        .unwrap()
        .hits
        .into_iter()
        .find(|hit| hit.entry_id.as_deref() == Some(written[2].entry_id.as_str()))
        .expect("third preference still searchable");

    assert_ne!(
        third_hit.line, third_line_before,
        "search hit must not report the pre-compact stale line"
    );
    assert!(third_hit.line < third_line_before);
    assert_eq!(third_hit.line, expected_lines[&written[2].entry_id]);
    assert!(third_hit.snippet.contains("zebrathree"));

    assert!(disk.contains("zebraone replaced"));
    assert!(disk.contains("zebraone replaced"));
    assert!(!disk.contains("extra line one"));
    assert_eq!(
        disk.lines()
            .nth((third_hit.line - 1) as usize)
            .map(|line| line.starts_with("<!-- am:entry ")),
        Some(true)
    );
}
