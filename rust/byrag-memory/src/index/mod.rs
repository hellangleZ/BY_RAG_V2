//! Per-workspace SQLite index: `entries` (metadata, source of truth for filters)
//! plus an external-content FTS5 table `memory_fts` over pre-tokenized text.
//!
//! * The schema is created **once** when a workspace is opened, never per request.
//! * WAL mode, `synchronous=NORMAL`, `busy_timeout` for cross-process readers.
//! * Readers check a connection out of a small pool; all writes go through a
//!   single writer connection, so readers never block on writers.
//! * `file_state` caches each Markdown file's line count so appends never have to
//!   re-read the file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use byrag_types::{MemoryKind, Metadata, Scope, Tier};
use rusqlite::types::Value as SqlValue;
use rusqlite::{Connection, OpenFlags, OptionalExtension};

use crate::tokenizer;

/// Bumped whenever [`SCHEMA_SQL`] changes in an incompatible way.
pub const SCHEMA_VERSION: i64 = 1;

/// Index file name inside `<workspace>/.index/`.
pub const INDEX_FILE_NAME: &str = "index.sqlite";

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS entries (
  id             INTEGER PRIMARY KEY AUTOINCREMENT,
  entry_id       TEXT NOT NULL UNIQUE,
  path           TEXT NOT NULL,
  line           INTEGER NOT NULL,
  tier           TEXT NOT NULL,
  scope          TEXT NOT NULL,
  memory_kind    TEXT NOT NULL,
  owner_user_id  TEXT,
  created_at     TEXT NOT NULL,
  content        TEXT NOT NULL,
  metadata_json  TEXT NOT NULL,
  pref_key       TEXT,
  logical_key    TEXT,
  tokens         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entries_path ON entries(path);
CREATE INDEX IF NOT EXISTS idx_entries_tier ON entries(tier);
CREATE INDEX IF NOT EXISTS idx_entries_scope ON entries(scope);
CREATE INDEX IF NOT EXISTS idx_entries_kind ON entries(memory_kind);
CREATE INDEX IF NOT EXISTS idx_entries_logical ON entries(logical_key);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
  entry_id UNINDEXED,
  path UNINDEXED,
  line UNINDEXED,
  tier UNINDEXED,
  scope UNINDEXED,
  memory_kind UNINDEXED,
  owner_user_id UNINDEXED,
  created_at UNINDEXED,
  content UNINDEXED,
  tokens,
  content='entries',
  content_rowid='id',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
  INSERT INTO memory_fts(rowid, entry_id, path, line, tier, scope, memory_kind, owner_user_id, created_at, content, tokens)
  VALUES (new.id, new.entry_id, new.path, new.line, new.tier, new.scope, new.memory_kind, new.owner_user_id, new.created_at, new.content, new.tokens);
END;

CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
  INSERT INTO memory_fts(memory_fts, rowid, entry_id, path, line, tier, scope, memory_kind, owner_user_id, created_at, content, tokens)
  VALUES ('delete', old.id, old.entry_id, old.path, old.line, old.tier, old.scope, old.memory_kind, old.owner_user_id, old.created_at, old.content, old.tokens);
END;

CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
  INSERT INTO memory_fts(memory_fts, rowid, entry_id, path, line, tier, scope, memory_kind, owner_user_id, created_at, content, tokens)
  VALUES ('delete', old.id, old.entry_id, old.path, old.line, old.tier, old.scope, old.memory_kind, old.owner_user_id, old.created_at, old.content, old.tokens);
  INSERT INTO memory_fts(rowid, entry_id, path, line, tier, scope, memory_kind, owner_user_id, created_at, content, tokens)
  VALUES (new.id, new.entry_id, new.path, new.line, new.tier, new.scope, new.memory_kind, new.owner_user_id, new.created_at, new.content, new.tokens);
END;

CREATE TABLE IF NOT EXISTS file_state (
  path       TEXT PRIMARY KEY,
  line_count INTEGER NOT NULL,
  byte_len   INTEGER NOT NULL
);
"#;

const ENTRY_COLUMNS: &str = "entries.entry_id, entries.path, entries.line, entries.tier, entries.scope, entries.memory_kind, entries.owner_user_id, entries.created_at, entries.content, entries.metadata_json, entries.pref_key, entries.logical_key";

/// One indexed entry.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexRow {
    /// Entry id (unique per workspace).
    pub entry_id: String,
    /// Workspace-relative Markdown path.
    pub path: String,
    /// 1-based header line.
    pub line: u64,
    /// Entry tier.
    pub tier: Tier,
    /// Entry scope.
    pub scope: Scope,
    /// Fixed memory kind.
    pub memory_kind: MemoryKind,
    /// Owner (private tiers only).
    pub owner_user_id: Option<String>,
    /// ISO-8601 UTC creation timestamp.
    pub created_at: String,
    /// Entry body.
    pub content: String,
    /// Full entry metadata.
    pub metadata: Metadata,
    /// Preference key (`preferences` tier only).
    pub pref_key: Option<String>,
    /// Key that identifies the single logical entry an upsert replaces.
    pub logical_key: Option<String>,
}

impl IndexRow {
    /// Text handed to the tokenizer: body plus the fields that make an entry
    /// findable by name (preference key, semantic tags, STM summary).
    pub fn index_text(&self) -> String {
        let mut text = byrag_types::enriched_text(&self.metadata, &self.content);
        text.reserve(64);
        if let Some(key) = &self.pref_key {
            text.push(' ');
            text.push_str(key);
        }
        if let Some(tags) = self.metadata.get("tags").and_then(|v| v.as_array()) {
            for tag in tags.iter().filter_map(|v| v.as_str()) {
                text.push(' ');
                text.push_str(tag);
            }
        }
        text
    }

    fn tokens(&self) -> String {
        tokenizer::tokenize_for_index(&self.index_text())
    }
}

/// A row plus its lexical relevance score.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredRow {
    /// The indexed entry.
    pub row: IndexRow,
    /// Higher is better (`-bm25`).
    pub score: f64,
}

/// Who is asking; drives the private-tier predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Viewer {
    /// Admin/owner/service role: sees every entry in the workspace.
    Privileged,
    /// Regular actor. `None` (or an empty id) means shared tiers only.
    User(Option<String>),
}

/// Server-side filters applied **before** `LIMIT`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SearchFilters {
    /// Restrict to these tiers.
    pub tiers: Option<Vec<Tier>>,
    /// Restrict to these scopes.
    pub scopes: Option<Vec<Scope>>,
    /// Restrict to these memory kinds.
    pub memory_kinds: Option<Vec<MemoryKind>>,
    /// Restrict to these workspace-relative path prefixes (each ends with `/`).
    pub path_prefixes: Option<Vec<String>>,
    /// Visibility of private tiers.
    pub viewer: Option<Viewer>,
}

/// Errors of the index layer.
#[derive(Debug, thiserror::Error)]
pub enum IndexError {
    /// SQLite reported a failure.
    #[error("search index error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    /// The index file cannot be used and should be rebuilt.
    #[error("search index is corrupted or incompatible; rebuild the index")]
    Corrupted,
}

/// Open index for one workspace.
pub struct WorkspaceIndex {
    db_path: PathBuf,
    writer: Mutex<Connection>,
    readers: Mutex<Vec<Connection>>,
    max_readers: usize,
    reader_permits: Arc<tokio::sync::Semaphore>,
}

impl std::fmt::Debug for WorkspaceIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkspaceIndex")
            .field("db_path", &self.db_path)
            .finish_non_exhaustive()
    }
}

impl WorkspaceIndex {
    /// Open (creating if needed) the index at `db_path`, applying the schema once.
    ///
    /// `pool_size` bounds the number of reader connections.
    pub fn open(db_path: impl AsRef<Path>, pool_size: usize) -> Result<Self, IndexError> {
        let db_path = db_path.as_ref().to_path_buf();
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|_| IndexError::Corrupted)?;
        }

        let writer = open_connection(&db_path)?;
        apply_schema(&writer)?;

        let pool_size = pool_size.max(1);
        Ok(Self {
            db_path,
            writer: Mutex::new(writer),
            readers: Mutex::new(Vec::with_capacity(pool_size)),
            max_readers: pool_size,
            reader_permits: Arc::new(tokio::sync::Semaphore::new(pool_size)),
        })
    }

    /// Path of the SQLite file.
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Acquire an owned reader permit. Hold it across the blocking read call so
    /// that at most `pool_size` reads run concurrently per workspace.
    pub async fn reader_permit(&self) -> tokio::sync::OwnedSemaphorePermit {
        self.reader_permits
            .clone()
            .acquire_owned()
            .await
            .expect("reader semaphore is never closed")
    }

    /// Run `f` with a pooled reader connection (blocking; call inside `spawn_blocking`).
    pub fn with_reader<T>(
        &self,
        f: impl FnOnce(&Connection) -> Result<T, IndexError>,
    ) -> Result<T, IndexError> {
        let pooled = self
            .readers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop();
        let connection = match pooled {
            Some(connection) => connection,
            None => open_connection(&self.db_path)?,
        };
        let result = f(&connection);
        {
            let mut pool = self
                .readers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if pool.len() < self.max_readers {
                pool.push(connection);
            }
        }
        result
    }

    /// Run `f` with the writer connection inside a transaction (blocking).
    pub fn with_writer<T>(
        &self,
        f: impl FnOnce(&rusqlite::Transaction<'_>) -> Result<T, IndexError>,
    ) -> Result<T, IndexError> {
        let mut guard = self
            .writer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let transaction = guard.transaction()?;
        let value = f(&transaction)?;
        transaction.commit()?;
        Ok(value)
    }

    /// Insert rows, replacing any existing row with the same `entry_id`.
    pub fn insert_rows(&self, rows: &[IndexRow]) -> Result<(), IndexError> {
        if rows.is_empty() {
            return Ok(());
        }
        self.with_writer(|tx| {
            for row in rows {
                upsert_row(tx, row)?;
            }
            Ok(())
        })
    }

    /// Replace every indexed entry of `path` with `rows` (used by overwrite
    /// writes, compaction and rebuilds).
    pub fn replace_path(&self, path: &str, rows: &[IndexRow]) -> Result<(), IndexError> {
        self.with_writer(|tx| {
            tx.execute("DELETE FROM entries WHERE path = ?1", [path])?;
            for row in rows {
                upsert_row(tx, row)?;
            }
            Ok(())
        })
    }

    /// Delete the entries of `path` whose `entry_id` is in `ids`; returns the deleted ids.
    pub fn delete_entries(&self, path: &str, ids: &[String]) -> Result<Vec<String>, IndexError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.with_writer(|tx| {
            let mut deleted = Vec::new();
            for id in ids {
                let affected = tx.execute(
                    "DELETE FROM entries WHERE path = ?1 AND entry_id = ?2",
                    [path, id.as_str()],
                )?;
                if affected > 0 {
                    deleted.push(id.clone());
                }
            }
            Ok(deleted)
        })
    }

    /// Delete every entry of `path`; returns the deleted rows.
    pub fn delete_path(&self, path: &str) -> Result<Vec<IndexRow>, IndexError> {
        self.with_writer(|tx| {
            let rows = select_rows(tx, "WHERE path = ?1", &[SqlValue::Text(path.to_string())])?;
            tx.execute("DELETE FROM entries WHERE path = ?1", [path])?;
            tx.execute("DELETE FROM file_state WHERE path = ?1", [path])?;
            Ok(rows)
        })
    }

    /// Delete rows by logical key; returns the deleted rows.
    pub fn delete_logical_key(&self, logical_key: &str) -> Result<Vec<IndexRow>, IndexError> {
        self.with_writer(|tx| {
            let rows = select_rows(
                tx,
                "WHERE logical_key = ?1",
                &[SqlValue::Text(logical_key.to_string())],
            )?;
            tx.execute("DELETE FROM entries WHERE logical_key = ?1", [logical_key])?;
            Ok(rows)
        })
    }

    /// Look up one entry by id.
    pub fn entry_by_id(&self, entry_id: &str) -> Result<Option<IndexRow>, IndexError> {
        self.with_reader(|connection| {
            let mut statement = connection.prepare(&format!(
                "SELECT {ENTRY_COLUMNS} FROM entries WHERE entry_id = ?1"
            ))?;
            let row = statement
                .query_row([entry_id], read_row)
                .optional()
                .map_err(IndexError::from)?;
            Ok(row)
        })
    }

    /// Every indexed entry of `path`, ordered by line (line is append order).
    pub fn entries_for_path(&self, path: &str) -> Result<Vec<IndexRow>, IndexError> {
        self.with_reader(|connection| {
            let mut statement = connection.prepare(&format!(
                "SELECT {ENTRY_COLUMNS} FROM entries WHERE path = ?1 ORDER BY line ASC"
            ))?;
            let rows = statement
                .query_map([path], read_row)
                .map_err(IndexError::from)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(IndexError::from)?;
            Ok(rows)
        })
    }

    /// Lexical search. `match_expression` must come from [`tokenizer::build_match_queries`].
    pub fn search(
        &self,
        match_expression: &str,
        filters: &SearchFilters,
        limit: usize,
    ) -> Result<Vec<ScoredRow>, IndexError> {
        // `?1` is the MATCH expression, so filter parameters start at `?2`.
        const FIRST_FILTER_PARAM: usize = 2;
        let (filter_sql, mut params) = build_filter_sql(filters, FIRST_FILTER_PARAM);
        let sql = format!(
            "SELECT {ENTRY_COLUMNS}, bm25(memory_fts) AS rank \
             FROM memory_fts \
             JOIN entries ON entries.id = memory_fts.rowid \
             WHERE memory_fts MATCH ?1 {filter_sql} \
             ORDER BY rank ASC \
             LIMIT ?{}",
            params.len() + FIRST_FILTER_PARAM
        );
        params.insert(0, SqlValue::Text(match_expression.to_string()));
        params.push(SqlValue::Integer(limit as i64));

        self.with_reader(|connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement
                .query_map(rusqlite::params_from_iter(params.iter()), |raw| {
                    let row = read_row(raw)?;
                    let rank: f64 = raw.get("rank")?;
                    Ok(ScoredRow {
                        row,
                        score: if rank.is_finite() { -rank } else { 0.0 },
                    })
                })
                .map_err(IndexError::from)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(IndexError::from)?;
            Ok(rows)
        })
    }

    /// Every distinct path that currently has indexed entries.
    pub fn distinct_paths(&self) -> Result<Vec<String>, IndexError> {
        self.with_reader(|connection| {
            let mut statement =
                connection.prepare("SELECT DISTINCT path FROM entries ORDER BY path")?;
            let paths = statement
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(IndexError::from)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(IndexError::from)?;
            Ok(paths)
        })
    }

    /// Number of indexed entries.
    pub fn count_entries(&self) -> Result<u64, IndexError> {
        self.with_reader(|connection| {
            let count: i64 =
                connection.query_row("SELECT COUNT(*) FROM entries", [], |row| row.get(0))?;
            Ok(count.max(0) as u64)
        })
    }

    /// Number of Markdown files with at least one indexed entry.
    pub fn count_paths(&self) -> Result<u64, IndexError> {
        self.with_reader(|connection| {
            let count: i64 =
                connection.query_row("SELECT COUNT(DISTINCT path) FROM entries", [], |row| {
                    row.get(0)
                })?;
            Ok(count.max(0) as u64)
        })
    }

    /// Entry counts per tier.
    pub fn counts_by_tier(&self) -> Result<BTreeMap<String, u64>, IndexError> {
        self.grouped_counts("SELECT tier, COUNT(*) FROM entries GROUP BY tier")
    }

    /// Entry counts per scope.
    pub fn counts_by_scope(&self) -> Result<BTreeMap<String, u64>, IndexError> {
        self.grouped_counts("SELECT scope, COUNT(*) FROM entries GROUP BY scope")
    }

    /// Entry counts per `memory_kind`.
    pub fn counts_by_memory_kind(&self) -> Result<BTreeMap<String, u64>, IndexError> {
        self.grouped_counts("SELECT memory_kind, COUNT(*) FROM entries GROUP BY memory_kind")
    }

    /// Run one of the fixed `GROUP BY` statements above.
    fn grouped_counts(&self, sql: &str) -> Result<BTreeMap<String, u64>, IndexError> {
        self.with_reader(|connection| {
            let mut statement = connection.prepare(sql)?;
            let rows = statement
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                })
                .map_err(IndexError::from)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(IndexError::from)?;
            Ok(rows
                .into_iter()
                .map(|(key, count)| (key, count.max(0) as u64))
                .collect())
        })
    }

    /// Schema version stored in the index file.
    pub fn schema_version(&self) -> Result<i64, IndexError> {
        self.with_reader(|connection| {
            let version: i64 =
                connection.pragma_query_value(None, "user_version", |row| row.get(0))?;
            Ok(version)
        })
    }

    /// `true` when the FTS5 table answers a probe query.
    pub fn fts_available(&self) -> bool {
        self.with_reader(|connection| {
            Ok(connection.query_row(
                "SELECT COUNT(*) FROM memory_fts WHERE memory_fts MATCH '\"byrag_probe\"'",
                [],
                |row| row.get::<_, i64>(0),
            )?)
        })
        .is_ok()
    }

    /// Cached `(line_count, byte_len)` of a Markdown file, if known.
    ///
    /// The byte length lets the writer detect an externally modified file and
    /// fall back to counting lines from disk.
    pub fn file_state(&self, path: &str) -> Result<Option<(u64, u64)>, IndexError> {
        self.with_reader(|connection| {
            let state = connection
                .query_row(
                    "SELECT line_count, byte_len FROM file_state WHERE path = ?1",
                    [path],
                    |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
                )
                .optional()
                .map_err(IndexError::from)?;
            Ok(state.map(|(lines, bytes)| (lines.max(0) as u64, bytes.max(0) as u64)))
        })
    }

    /// Cached line count of a Markdown file, if known.
    pub fn file_line_count(&self, path: &str) -> Result<Option<u64>, IndexError> {
        Ok(self.file_state(path)?.map(|(lines, _)| lines))
    }

    /// Look up several entries by id. Unknown ids are skipped.
    pub fn entries_by_ids(&self, ids: &[String]) -> Result<Vec<IndexRow>, IndexError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.with_reader(|connection| {
            let mut statement = connection.prepare(&format!(
                "SELECT {ENTRY_COLUMNS} FROM entries WHERE entry_id = ?1 AND tier IN ('preferences', 'semantic', 'stm')"
            ))?;
            let mut rows = Vec::new();
            for id in ids {
                if let Some(row) = statement
                    .query_row([id.as_str()], read_row)
                    .optional()
                    .map_err(IndexError::from)?
                {
                    rows.push(row);
                }
            }
            Ok(rows)
        })
    }

    /// Every entry whose logical key starts with `prefix`, oldest first.
    pub fn entries_with_logical_prefix(&self, prefix: &str) -> Result<Vec<IndexRow>, IndexError> {
        self.with_prefix("logical_key", prefix)
    }

    /// Every entry whose path starts with `prefix`, ordered by path then line.
    pub fn entries_with_path_prefix(&self, prefix: &str) -> Result<Vec<IndexRow>, IndexError> {
        self.with_prefix("path", prefix)
    }

    /// Prefix range scan on a text column (`prefix … prefix + U+10FFFF`).
    fn with_prefix(&self, column: &str, prefix: &str) -> Result<Vec<IndexRow>, IndexError> {
        let upper = format!("{prefix}\u{10FFFF}");
        self.with_reader(|connection| {
            let mut statement = connection.prepare(&format!(
                "SELECT {ENTRY_COLUMNS} FROM entries \
                 WHERE {column} >= ?1 AND {column} < ?2 \
                 ORDER BY {column} ASC, line ASC"
            ))?;
            let rows = statement
                .query_map([prefix, upper.as_str()], read_row)
                .map_err(IndexError::from)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(IndexError::from)?;
            Ok(rows)
        })
    }

    /// Record the line/byte counts of a Markdown file.
    pub fn set_file_state(
        &self,
        path: &str,
        line_count: u64,
        byte_len: u64,
    ) -> Result<(), IndexError> {
        self.with_writer(|tx| {
            tx.execute(
                "INSERT INTO file_state(path, line_count, byte_len) VALUES (?1, ?2, ?3) \
                 ON CONFLICT(path) DO UPDATE SET line_count = excluded.line_count, byte_len = excluded.byte_len",
                rusqlite::params![path, line_count as i64, byte_len as i64],
            )?;
            Ok(())
        })
    }

    /// Drop the cached state of a file (after it was removed or rewritten externally).
    pub fn clear_file_state(&self, path: &str) -> Result<(), IndexError> {
        self.with_writer(|tx| {
            tx.execute("DELETE FROM file_state WHERE path = ?1", [path])?;
            Ok(())
        })
    }
}

fn open_connection(db_path: &Path) -> Result<Connection, IndexError> {
    let connection = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "synchronous", "NORMAL")?;
    connection.pragma_update(None, "busy_timeout", 5_000i64)?;
    connection.pragma_update(None, "foreign_keys", "ON")?;
    Ok(connection)
}

fn apply_schema(connection: &Connection) -> Result<(), IndexError> {
    let version: i64 = connection.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if version > SCHEMA_VERSION {
        return Err(IndexError::Corrupted);
    }
    connection.execute_batch(SCHEMA_SQL)?;
    if version != SCHEMA_VERSION {
        connection.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    }
    Ok(())
}

fn upsert_row(tx: &rusqlite::Transaction<'_>, row: &IndexRow) -> Result<(), IndexError> {
    let metadata_json = serde_json::to_string(&row.metadata).map_err(|_| IndexError::Corrupted)?;
    tx.execute(
        "INSERT INTO entries (entry_id, path, line, tier, scope, memory_kind, owner_user_id, created_at, content, metadata_json, pref_key, logical_key, tokens) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13) \
         ON CONFLICT(entry_id) DO UPDATE SET \
           path = excluded.path, line = excluded.line, tier = excluded.tier, scope = excluded.scope, \
           memory_kind = excluded.memory_kind, owner_user_id = excluded.owner_user_id, \
           created_at = excluded.created_at, content = excluded.content, \
           metadata_json = excluded.metadata_json, pref_key = excluded.pref_key, \
           logical_key = excluded.logical_key, tokens = excluded.tokens",
        rusqlite::params![
            row.entry_id,
            row.path,
            row.line as i64,
            row.tier.as_str(),
            row.scope.as_str(),
            row.memory_kind.as_str(),
            row.owner_user_id,
            row.created_at,
            row.content,
            metadata_json,
            row.pref_key,
            row.logical_key,
            row.tokens(),
        ],
    )?;
    Ok(())
}

fn select_rows(
    tx: &rusqlite::Transaction<'_>,
    where_clause: &str,
    params: &[SqlValue],
) -> Result<Vec<IndexRow>, IndexError> {
    let sql = format!("SELECT {ENTRY_COLUMNS} FROM entries {where_clause} ORDER BY line ASC");
    let mut statement = tx.prepare(&sql)?;
    let rows = statement
        .query_map(rusqlite::params_from_iter(params.iter()), read_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

fn read_row(raw: &rusqlite::Row<'_>) -> rusqlite::Result<IndexRow> {
    let tier_text: String = raw.get(3)?;
    let scope_text: String = raw.get(4)?;
    let kind_text: String = raw.get(5)?;
    let metadata_json: String = raw.get(9)?;
    let line: i64 = raw.get(2)?;
    Ok(IndexRow {
        entry_id: raw.get(0)?,
        path: raw.get(1)?,
        line: line.max(1) as u64,
        tier: tier_text.parse().unwrap_or(Tier::Semantic),
        scope: scope_text
            .parse()
            .unwrap_or_else(|_| Scope::from(scope_text.as_str())),
        memory_kind: kind_text.parse().unwrap_or(MemoryKind::SemanticFact),
        owner_user_id: raw.get(6)?,
        created_at: raw.get(7)?,
        content: raw.get(8)?,
        metadata: serde_json::from_str::<Metadata>(&metadata_json).unwrap_or_default(),
        pref_key: raw.get(10)?,
        logical_key: raw.get(11)?,
    })
}

/// Canonical allowlist applied to every SQL query so legacy `wm`/`graph` rows
/// (and legacy `memory_kind` rows such as `kg_relation` / `working_state` that
/// carry a non-allowlisted tier string) can never surface in recall.
const SUPPORTED_TIERS_SQL: &str = "entries.tier IN ('preferences', 'semantic', 'stm')";

/// Build the `AND …` filter clause and its parameters.
///
/// `first_param` is the placeholder number of the first filter parameter; the
/// caller must reserve the placeholders before it (`?1` is the MATCH expression).
fn build_filter_sql(filters: &SearchFilters, first_param: usize) -> (String, Vec<SqlValue>) {
    let mut clauses: Vec<String> = vec![SUPPORTED_TIERS_SQL.to_string()];
    let mut params: Vec<SqlValue> = Vec::new();
    let next = |params: &Vec<SqlValue>| params.len() + first_param;

    if let Some(tiers) = non_empty(&filters.tiers) {
        clauses.push(in_clause(
            "entries.tier",
            &mut params,
            first_param,
            |tier| SqlValue::Text(tier.as_str().to_string()),
            tiers,
        ));
    }
    if let Some(scopes) = non_empty(&filters.scopes) {
        clauses.push(in_clause(
            "entries.scope",
            &mut params,
            first_param,
            |scope| SqlValue::Text(scope.as_str().to_string()),
            scopes,
        ));
    }
    if let Some(kinds) = non_empty(&filters.memory_kinds) {
        clauses.push(in_clause(
            "entries.memory_kind",
            &mut params,
            first_param,
            |kind| SqlValue::Text(kind.as_str().to_string()),
            kinds,
        ));
    }
    if let Some(prefixes) = non_empty(&filters.path_prefixes) {
        let mut group = Vec::with_capacity(prefixes.len());
        for prefix in prefixes {
            group.push(format!("entries.path LIKE ?{} ESCAPE '\\'", next(&params)));
            params.push(SqlValue::Text(format!("{}%", escape_like(prefix))));
        }
        clauses.push(format!("({})", group.join(" OR ")));
    }

    const PRIVATE_TIERS: &str = "entries.tier NOT IN ('stm', 'preferences')";
    match &filters.viewer {
        None | Some(Viewer::Privileged) => {}
        Some(Viewer::User(Some(user))) if !user.is_empty() => {
            clauses.push(format!(
                "({PRIVATE_TIERS} OR entries.owner_user_id = ?{})",
                next(&params)
            ));
            params.push(SqlValue::Text(user.clone()));
        }
        Some(Viewer::User(_)) => {
            clauses.push(PRIVATE_TIERS.to_string());
        }
    }

    (format!("AND {}", clauses.join(" AND ")), params)
}

fn non_empty<T>(values: &Option<Vec<T>>) -> Option<&Vec<T>> {
    values.as_ref().filter(|list| !list.is_empty())
}

fn in_clause<T>(
    column: &str,
    params: &mut Vec<SqlValue>,
    first_param: usize,
    to_sql: impl Fn(&T) -> SqlValue,
    values: &[T],
) -> String {
    let placeholders: Vec<String> = (0..values.len())
        .map(|offset| format!("?{}", params.len() + first_param + offset))
        .collect();
    for value in values {
        params.push(to_sql(value));
    }
    format!("{column} IN ({})", placeholders.join(", "))
}

/// Escape `%` / `_` / `\` so a path prefix cannot act as a wildcard.
fn escape_like(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        if matches!(ch, '%' | '_' | '\\') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    escaped
}

#[cfg(test)]
mod tests;
