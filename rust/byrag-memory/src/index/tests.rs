//! Unit tests for the SQLite index layer.

use super::*;
use serde_json::json;

fn row(entry_id: &str, path: &str, tier: Tier, owner: Option<&str>, content: &str) -> IndexRow {
    let mut metadata = Metadata::new();
    metadata.insert("memory_kind".into(), json!(tier.memory_kind().as_str()));
    IndexRow {
        entry_id: entry_id.to_string(),
        path: path.to_string(),
        line: 1,
        tier,
        scope: Scope::Project,
        memory_kind: tier.memory_kind(),
        owner_user_id: owner.map(str::to_string),
        created_at: "2026-01-01T00:00:00+00:00".to_string(),
        content: content.to_string(),
        metadata,
        pref_key: None,
        logical_key: None,
    }
}

fn index() -> (tempfile::TempDir, WorkspaceIndex) {
    let dir = tempfile::tempdir().unwrap();
    let index = WorkspaceIndex::open(dir.path().join(".index/index.sqlite"), 2).unwrap();
    (dir, index)
}

fn filters(viewer: Viewer) -> SearchFilters {
    SearchFilters {
        viewer: Some(viewer),
        ..SearchFilters::default()
    }
}

#[test]
fn schema_is_applied_once_and_versioned() {
    let (_dir, index) = index();
    assert_eq!(index.count_entries().unwrap(), 0);
    let reopened = WorkspaceIndex::open(index.db_path(), 2).unwrap();
    assert_eq!(reopened.count_entries().unwrap(), 0);
}

#[test]
fn chinese_bigram_recall() {
    let (_dir, index) = index();
    index
        .insert_rows(&[row(
            "a",
            "memory/2026-01-01.md",
            Tier::Semantic,
            None,
            "用户偏好使用中文回答，喜欢简洁格式",
        )])
        .unwrap();

    let hits = index
        .search(
            &tokenizer::build_match_queries("中文回答 偏好")[0],
            &filters(Viewer::User(None)),
            5,
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].row.entry_id, "a");
    assert!(hits[0].score > 0.0);
}

#[test]
fn private_tiers_are_hidden_from_other_actors_and_shared_tiers_are_not() {
    let (_dir, index) = index();
    index
        .insert_rows(&[
            row(
                "p",
                "stm/alice/c1.md",
                Tier::Stm,
                Some("alice"),
                "alice private note",
            ),
            row(
                "s",
                "memory/2026-01-01.md",
                Tier::Semantic,
                None,
                "shared note",
            ),
        ])
        .unwrap();
    let query = &tokenizer::build_match_queries("note")[0];

    let bob = index
        .search(query, &filters(Viewer::User(Some("bob".into()))), 10)
        .unwrap();
    assert_eq!(bob.len(), 1);
    assert_eq!(bob[0].row.entry_id, "s");

    let alice = index
        .search(query, &filters(Viewer::User(Some("alice".into()))), 10)
        .unwrap();
    assert_eq!(alice.len(), 2);

    let anon = index
        .search(query, &filters(Viewer::User(None)), 10)
        .unwrap();
    assert_eq!(anon.len(), 1);

    let admin = index
        .search(query, &filters(Viewer::Privileged), 10)
        .unwrap();
    assert_eq!(admin.len(), 2);
}

#[test]
fn limit_applies_after_visibility_filter() {
    let (_dir, index) = index();
    index
        .insert_rows(&[
            row(
                "p1",
                "stm/alice/c1.md",
                Tier::Stm,
                Some("alice"),
                "note one",
            ),
            row(
                "p2",
                "stm/alice/c2.md",
                Tier::Stm,
                Some("alice"),
                "note two",
            ),
            row(
                "s1",
                "memory/2026-01-01.md",
                Tier::Semantic,
                None,
                "note three",
            ),
        ])
        .unwrap();
    let hits = index
        .search(
            &tokenizer::build_match_queries("note")[0],
            &filters(Viewer::User(Some("bob".into()))),
            1,
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].row.entry_id, "s1");
}

#[test]
fn filters_combine_tiers_kinds_and_prefixes() {
    let (_dir, index) = index();
    index
        .insert_rows(&[
            row(
                "g",
                "graph/relations/2026-01-01.md",
                Tier::Graph,
                None,
                "alice knows bob",
            ),
            row(
                "s",
                "memory/2026-01-01.md",
                Tier::Semantic,
                None,
                "alice likes tea",
            ),
        ])
        .unwrap();
    let hits = index
        .search(
            &tokenizer::build_match_queries("alice")[0],
            &SearchFilters {
                tiers: Some(vec![Tier::Graph]),
                memory_kinds: Some(vec![MemoryKind::KgRelation]),
                path_prefixes: Some(vec!["graph/relations/".to_string()]),
                viewer: Some(Viewer::User(None)),
                ..SearchFilters::default()
            },
            10,
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].row.entry_id, "g");
}

#[test]
fn replace_path_removes_stale_rows() {
    let (_dir, index) = index();
    index
        .insert_rows(&[row(
            "old",
            "wm/alice/t1.md",
            Tier::Wm,
            Some("alice"),
            "old state",
        )])
        .unwrap();
    index
        .replace_path(
            "wm/alice/t1.md",
            &[row(
                "new",
                "wm/alice/t1.md",
                Tier::Wm,
                Some("alice"),
                "new state",
            )],
        )
        .unwrap();
    assert_eq!(index.count_entries().unwrap(), 1);
    assert!(index.entry_by_id("old").unwrap().is_none());
    assert!(index.entry_by_id("new").unwrap().is_some());
    let hits = index
        .search(
            &tokenizer::build_match_queries("old")[0],
            &filters(Viewer::Privileged),
            10,
        )
        .unwrap();
    assert!(hits.is_empty());
}

#[test]
fn delete_helpers_report_removed_rows() {
    let (_dir, index) = index();
    index
        .insert_rows(&[
            row("a", "memory/x.md", Tier::Semantic, None, "alpha"),
            row("b", "memory/x.md", Tier::Semantic, None, "beta"),
        ])
        .unwrap();
    let deleted = index
        .delete_entries("memory/x.md", &["b".into(), "zzz".into()])
        .unwrap();
    assert_eq!(deleted, vec!["b".to_string()]);
    assert_eq!(index.count_entries().unwrap(), 1);

    let mut keyed = row(
        "c",
        "preferences/alice.md",
        Tier::Preferences,
        Some("alice"),
        "v",
    );
    keyed.logical_key = Some("preferences:alice:lang".into());
    index.insert_rows(&[keyed]).unwrap();
    let removed = index.delete_logical_key("preferences:alice:lang").unwrap();
    assert_eq!(removed.len(), 1);

    index
        .insert_rows(&[row("d", "memory/y.md", Tier::Semantic, None, "gamma")])
        .unwrap();
    let removed = index.delete_path("memory/y.md").unwrap();
    assert_eq!(removed.len(), 1);
    assert!(index.file_line_count("memory/y.md").unwrap().is_none());
}

#[test]
fn batch_lookup_and_logical_prefix() {
    let (_dir, index) = index();
    let mut first = row(
        "p1",
        "preferences/alice.md",
        Tier::Preferences,
        Some("alice"),
        "zh",
    );
    first.logical_key = Some("preferences:alice:lang".into());
    first.pref_key = Some("lang".into());
    let mut second = row(
        "p2",
        "preferences/alice.md",
        Tier::Preferences,
        Some("alice"),
        "dark",
    );
    second.logical_key = Some("preferences:alice:theme".into());
    second.pref_key = Some("theme".into());
    let mut third = row(
        "p3",
        "preferences/bob.md",
        Tier::Preferences,
        Some("bob"),
        "en",
    );
    third.logical_key = Some("preferences:bob:lang".into());
    index.insert_rows(&[first, second, third]).unwrap();

    let found = index.entries_by_ids(&["p2".into(), "nope".into()]).unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].entry_id, "p2");

    let alice = index
        .entries_with_logical_prefix("preferences:alice:")
        .unwrap();
    assert_eq!(alice.len(), 2);
    assert!(
        index
            .entries_with_logical_prefix("preferences:")
            .unwrap()
            .len()
            == 3
    );
}

#[test]
fn file_state_round_trips() {
    let (_dir, index) = index();
    assert_eq!(index.file_line_count("memory/x.md").unwrap(), None);
    index.set_file_state("memory/x.md", 12, 340).unwrap();
    assert_eq!(index.file_line_count("memory/x.md").unwrap(), Some(12));
    index.clear_file_state("memory/x.md").unwrap();
    assert_eq!(index.file_line_count("memory/x.md").unwrap(), None);
}

#[test]
fn upsert_replaces_same_entry_id() {
    let (_dir, index) = index();
    let mut first = row("a", "memory/x.md", Tier::Semantic, None, "first version");
    first.line = 1;
    let mut second = row("a", "memory/x.md", Tier::Semantic, None, "second version");
    second.line = 9;
    index.insert_rows(&[first]).unwrap();
    index.insert_rows(&[second]).unwrap();
    let stored = index.entry_by_id("a").unwrap().unwrap();
    assert_eq!(stored.line, 9);
    assert_eq!(stored.content, "second version");
    assert_eq!(index.count_entries().unwrap(), 1);
}

#[test]
fn like_wildcards_in_prefixes_are_escaped() {
    assert_eq!(escape_like("a%b_c\\d"), "a\\%b\\_c\\\\d");
}

#[test]
fn query_tokens_never_break_fts_syntax() {
    let (_dir, index) = index();
    index
        .insert_rows(&[row("a", "memory/x.md", Tier::Semantic, None, "hello world")])
        .unwrap();
    for query in ["hello\" OR (", "NEAR(", "a*b", "^hello", "col:val"] {
        for expression in tokenizer::build_match_queries(query) {
            let result = index.search(&expression, &filters(Viewer::Privileged), 5);
            assert!(result.is_ok(), "query {query:?} broke FTS: {result:?}");
        }
    }
}

#[test]
fn grouped_counts_and_path_count_are_computed_in_sql() {
    let (_dir, index) = index();
    assert_eq!(index.count_paths().unwrap(), 0);
    assert!(index.counts_by_tier().unwrap().is_empty());

    index
        .insert_rows(&[
            row("a", "memory/x.md", Tier::Semantic, None, "alpha"),
            row("b", "memory/x.md", Tier::Graph, None, "beta"),
            row("c", "stm/alice/c1.md", Tier::Stm, Some("alice"), "gamma"),
        ])
        .unwrap();

    assert_eq!(index.count_entries().unwrap(), 3);
    assert_eq!(index.count_paths().unwrap(), 2);
    assert_eq!(
        index.counts_by_tier().unwrap(),
        BTreeMap::from([
            ("graph".to_string(), 1),
            ("semantic".to_string(), 1),
            ("stm".to_string(), 1),
        ])
    );
    assert_eq!(
        index.counts_by_scope().unwrap(),
        BTreeMap::from([("project".to_string(), 3)])
    );
    assert_eq!(
        index.counts_by_memory_kind().unwrap(),
        BTreeMap::from([
            ("kg_relation".to_string(), 1),
            ("semantic_fact".to_string(), 1),
            ("stm_summary".to_string(), 1),
        ])
    );
    assert_eq!(index.schema_version().unwrap(), SCHEMA_VERSION);
    assert!(index.fts_available());
}

#[test]
fn with_reader_pool_never_exceeds_max_readers() {
    let dir = tempfile::tempdir().unwrap();
    let index = WorkspaceIndex::open(dir.path().join(".index/index.sqlite"), 2).unwrap();

    // Simulate concurrent readers that check out without holding permits by
    // running nested `with_reader` calls (outer holds a connection, inner opens
    // more), so multiple connections finish at once and race to return.
    for _ in 0..6 {
        index
            .with_reader(|_| {
                index.with_reader(|_| {
                    index.with_reader(|_| {
                        for _ in 0..16 {
                            std::thread::scope(|scope| {
                                for _ in 0..4 {
                                    scope.spawn(|| {
                                        for _ in 0..4 {
                                            index
                                                .with_reader(|conn| {
                                                    conn.query_row(
                                                        "SELECT COUNT(*) FROM entries",
                                                        [],
                                                        |row| row.get::<_, i64>(0),
                                                    )?;
                                                    Ok(())
                                                })
                                                .unwrap();
                                        }
                                    });
                                }
                            });
                        }
                        Ok(())
                    })
                })
            })
            .unwrap();
    }

    let pooled = index
        .readers
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .len();
    assert!(
        pooled <= 2,
        "reader pool must stay capped at pool_size, got {pooled}"
    );
    assert!(index.fts_available());
}
