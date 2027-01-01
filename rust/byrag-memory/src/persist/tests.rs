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

#[test]
fn overwrite_file_keeps_one_entry_and_line_one() {
    let dir = tempfile::tempdir().unwrap();
    let state = state(dir.path());
    let path = "wm/alice/t1.md";

    let first = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Wm,
            path,
            WriteMode::OverwriteFile,
            None,
            "{\"step\":1}",
        )),
        "t1",
        "w1",
    )
    .unwrap();
    let second = persist_entry(
        &state,
        &prepare_write(plan(
            Tier::Wm,
            path,
            WriteMode::OverwriteFile,
            None,
            "{\"step\":2}",
        )),
        "t1",
        "w1",
    )
    .unwrap();

    assert_eq!(first.line_start, 1);
    assert_eq!(second.line_start, 1);
    assert!(first.superseded_entry_ids.is_empty(), "first version");
    assert_eq!(second.superseded_entry_ids, vec![first.entry_id.clone()]);
    assert_eq!(state.index.count_entries().unwrap(), 1);
    assert!(state.index.entry_by_id(&first.entry_id).unwrap().is_none());
    assert_eq!(
        state
            .index
            .entry_by_id(&second.entry_id)
            .unwrap()
            .unwrap()
            .content,
        "{\"step\":2}"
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
            Tier::Graph,
            "graph/relations/x.md",
            WriteMode::Append,
            None,
            "- (a) -[r]-> (b)",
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
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].tier, Tier::Wm);
    assert_eq!(rows[0].logical_key.as_deref(), None);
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
