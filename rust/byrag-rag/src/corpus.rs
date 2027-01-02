//! Per-tenant corpus: SQLite documents + FTS5/BM25 lexical index.
//!
//! Each tenant owns `<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite`. The schema is
//! created once when the tenant is first opened, never per request. Readers check
//! a connection out of a small pool; every write goes through one connection
//! behind a mutex, so readers never block on writers (WAL).
//!
//! The lexical channel reads text straight from this store, which keeps the
//! Rust corpus and the Qdrant `byrag_documents` collection (the vector channel)
//! consistent: a chunk is retrievable lexically as soon as it is ingested.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use dashmap::DashMap;
use rusqlite::{Connection, OpenFlags, OptionalExtension};

use crate::error::{ApiError, ApiResult};
use crate::tokenizer;
use crate::util::{now_rfc3339, validate_tenant_id};

/// File name of the per-tenant corpus database.
pub const CORPUS_FILE_NAME: &str = "corpus.sqlite";
/// Number of pooled reader connections per tenant.
const READER_POOL_SIZE: usize = 4;
/// Default maximum number of open tenant corpora held in memory
/// (matches Python `TENANT_CACHE_MAX_SIZE` default = 16).
const DEFAULT_MAX_OPEN_TENANTS: usize = 16;

/// Configured cap on cached open tenant handles (`TENANT_CACHE_MAX_SIZE`, default 16).
fn configured_max_open_tenants() -> usize {
    std::env::var("TENANT_CACHE_MAX_SIZE")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_MAX_OPEN_TENANTS)
}

/// A stored chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    /// Chunk id (`<doc_id>_size_<n>_chunk_<i>`).
    pub id: String,
    /// Source document name.
    pub source: String,
    /// Chunk size the chunk was produced with.
    pub chunk_size: usize,
    /// Chunk text.
    pub text: String,
}

/// A lexical hit.
#[derive(Debug, Clone, PartialEq)]
pub struct LexicalHit {
    /// Chunk id.
    pub id: String,
    /// Chunk text.
    pub text: String,
    /// Source document name.
    pub source: Option<String>,
    /// BM25 relevance (higher is better).
    pub score: f64,
}

/// Corpus statistics for `/api/corpus/stats`.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct CorpusStats {
    /// Tenant id.
    pub tenant_id: String,
    /// `true` when the tenant has at least one chunk.
    pub ready: bool,
    /// Distinct source document names.
    pub files: Vec<String>,
    /// Number of source documents.
    pub file_count: usize,
    /// Number of chunks.
    pub total_chunks: usize,
    /// Number of generated questions stored for the tenant.
    pub total_questions: usize,
    /// `true` when the lexical index has chunks.
    pub bm25_available: bool,
    /// A few generated questions, for the UI.
    pub sample_questions: Vec<String>,
    /// Human-readable index issue when not ready (`None` when ready), per feat `CorpusStatsResponse`.
    pub index_issue: Option<String>,
    /// Size on disk of local corpus metadata (bytes).
    pub snapshot_bytes: u64,
    /// Last build duration in milliseconds, when known.
    pub build_ms: Option<f64>,
    /// Number of active Qdrant batches (`1` for the Rust single-batch Qdrant store).
    pub active_batches: usize,
    /// Number of active metadata segments (`1` when corpus exists).
    pub active_segments: usize,
    /// Unreferenced Qdrant points (`documents`/`questions` keys) or `null`.
    pub unreferenced_points: Option<serde_json::Value>,
}

pub(crate) mod versions;
pub(crate) mod governed;

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS document_versions (
 source TEXT NOT NULL,
 version INTEGER NOT NULL,
 sha256 TEXT,
 published TEXT,
 snapshot TEXT NOT NULL,
 revision TEXT NOT NULL,
 display_name TEXT NOT NULL,
 PRIMARY KEY(source, version)
);
CREATE TABLE IF NOT EXISTS documents (
  rowid        INTEGER PRIMARY KEY AUTOINCREMENT,
  id           TEXT NOT NULL UNIQUE,
  doc_id       TEXT NOT NULL,
  source       TEXT NOT NULL,
  chunk_size   INTEGER NOT NULL,
  chunk_index  INTEGER NOT NULL,
  text         TEXT NOT NULL,
  tokens       TEXT NOT NULL,
  created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_doc_id ON documents(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
  tokens,
  content='documents',
  content_rowid='rowid',
  tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS documents_ai AFTER INSERT ON documents BEGIN
  INSERT INTO documents_fts(rowid, tokens) VALUES (new.rowid, new.tokens);
END;
CREATE TRIGGER IF NOT EXISTS documents_ad AFTER DELETE ON documents BEGIN
  INSERT INTO documents_fts(documents_fts, rowid, tokens) VALUES ('delete', old.rowid, old.tokens);
END;
CREATE TRIGGER IF NOT EXISTS documents_au AFTER UPDATE ON documents BEGIN
  INSERT INTO documents_fts(documents_fts, rowid, tokens) VALUES ('delete', old.rowid, old.tokens);
  INSERT INTO documents_fts(rowid, tokens) VALUES (new.rowid, new.tokens);
END;

CREATE TABLE IF NOT EXISTS questions (
  rowid        INTEGER PRIMARY KEY AUTOINCREMENT,
  question     TEXT NOT NULL,
  doc_id       TEXT NOT NULL,
  chunk_id     TEXT NOT NULL,
  created_at   TEXT NOT NULL,
  UNIQUE (question, chunk_id)
);
CREATE INDEX IF NOT EXISTS idx_questions_chunk ON questions(chunk_id);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);
CREATE VIEW IF NOT EXISTS publication_heads AS
 SELECT source,version,sha256,published,revision,display_name FROM document_versions v
 WHERE version=(SELECT max(version) FROM document_versions WHERE source=v.source)
 UNION ALL
 SELECT source,1,NULL,NULL,'legacy-' || min(created_at) || '-' || min(rowid),source
 FROM documents d WHERE NOT EXISTS (SELECT 1 FROM document_versions WHERE source=d.source)
 GROUP BY source;
CREATE INDEX IF NOT EXISTS idx_questions_doc_id ON questions(doc_id);
"#;

fn open_connection(path: &Path, create: bool) -> rusqlite::Result<Connection> {
    // `FULL_MUTEX` (SQLite serialized mode) allows a pooled connection to be checked
    // out on whichever tokio blocking-pool thread is free, even if another thread
    // opened it; Rust `Mutex` guards still provide exclusive per-operation access.
    let mut flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_FULL_MUTEX;
    if create {
        flags |= OpenFlags::SQLITE_OPEN_CREATE;
    }
    let connection = Connection::open_with_flags(path, flags)?;
    connection.pragma_update(None, "journal_mode", "WAL")?;
    connection.pragma_update(None, "synchronous", "NORMAL")?;
    connection.pragma_update(None, "busy_timeout", 15_000)?;
    connection.pragma_update(None, "foreign_keys", "ON")?;
    Ok(connection)
}

/// One tenant's corpus database.
pub struct TenantCorpus {
    path: PathBuf,
    writer: Mutex<Connection>,
    readers: Mutex<Vec<Connection>>,
    /// Hard cap on the number of idle reader connections retained in `readers`.
    max_readers: usize,
    /// `true` when no file existed before this handle was opened.
    created: bool,
}

impl TenantCorpus {
    /// Open (creating if needed) the corpus database at `path` and apply the schema.
    pub fn open(path: &Path) -> ApiResult<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|err| ApiError::internal("create tenant directory", err))?;
        }
        let created = !path.exists();
        let writer = open_connection(path, true)
            .map_err(|err| ApiError::internal("open corpus database", err))?;
        writer
            .execute_batch(SCHEMA_SQL)
            .and_then(|()| writer.execute_batch(governed::SCHEMA))
            .map_err(|err| ApiError::internal("apply corpus schema", err))?;
        let mut readers = Vec::with_capacity(READER_POOL_SIZE);
        for _ in 0..READER_POOL_SIZE {
            readers.push(
                open_connection(path, false)
                    .map_err(|err| ApiError::internal("open corpus reader", err))?,
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            writer: Mutex::new(writer),
            readers: Mutex::new(readers),
            max_readers: READER_POOL_SIZE,
            created,
        })
    }

    /// `true` when the database file was created by this handle.
    pub fn was_created(&self) -> bool {
        self.created
    }

    fn with_reader<T, F>(&self, f: F) -> ApiResult<T>
    where
        F: FnOnce(&Connection) -> ApiResult<T>,
    {
        // Checked out atomically before deciding whether the slot is pooled.
        // Connections popped from `pool` are returned only if a slot is free;
        // connections opened on overflow (pool was empty) are dropped immediately
        // when this call returns, so file descriptors never accumulate past load.
        let pooled = {
            let mut pool = self
                .readers
                .lock()
                .map_err(|_| ApiError::internal("corpus reader pool", "poisoned"))?;
            pool.pop()
        };
        match pooled {
            Some(connection) => {
                let result = f(&connection);
                if let Ok(mut pool) = self.readers.lock() {
                    if pool.len() < self.max_readers {
                        pool.push(connection);
                    }
                    // If another thread refilled the pool to `max_readers` in the
                    // meantime, `connection` is dropped here and its FD closed.
                }
                result
            }
            None => {
                // Overflow connection: never inserted into `self.readers`, so it is
                // always closed on scope exit even under arbitrarily high concurrency.
                let connection = open_connection(&self.path, false)
                    .map_err(|err| ApiError::internal("open corpus reader", err))?;
                f(&connection)
            }
        }
    }

    fn with_writer<T, F>(&self, f: F) -> ApiResult<T>
    where
        F: FnOnce(&Connection) -> ApiResult<T>,
    {
        let guard = self
            .writer
            .lock()
            .map_err(|_| ApiError::internal("corpus writer", "poisoned"))?;
        f(&guard)
    }

    /// Insert or replace chunks in one transaction. Returns the number of chunks written.
    pub fn upsert_chunks(&self, chunks: &[Chunk]) -> ApiResult<usize> {
        if chunks.is_empty() {
            return Ok(0);
        }
        let now = now_rfc3339();
        self.with_writer(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin transaction", err))?;
            {
                let mut statement = transaction
                    .prepare_cached(
                        "INSERT INTO documents (id, doc_id, source, chunk_size, chunk_index, text, tokens, created_at)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                         ON CONFLICT(id) DO UPDATE SET
                           source = excluded.source,
                           chunk_size = excluded.chunk_size,
                           chunk_index = excluded.chunk_index,
                           text = excluded.text,
                           tokens = excluded.tokens",
                    )
                    .map_err(|err| ApiError::internal("prepare chunk upsert", err))?;
                for chunk in chunks {
                    let (doc_id, chunk_index) = split_chunk_id(&chunk.id);
                    statement
                        .execute(rusqlite::params![
                            chunk.id,
                            doc_id,
                            chunk.source,
                            chunk.chunk_size as i64,
                            chunk_index as i64,
                            chunk.text,
                            tokenizer::tokenize_for_index(&chunk.text),
                            now,
                        ])
                        .map_err(|err| ApiError::internal("upsert chunk", err))?;
                }
            }
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit chunks", err))?;
            Ok(chunks.len())
        })
    }

    /// Store generated questions for chunks. Returns the number of new rows.
    pub fn insert_questions(&self, questions: &[(String, String, String)]) -> ApiResult<usize> {
        if questions.is_empty() {
            return Ok(0);
        }
        let now = now_rfc3339();
        self.with_writer(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin transaction", err))?;
            let mut inserted = 0;
            {
                let mut statement = transaction
                    .prepare_cached(
                        "INSERT OR IGNORE INTO questions (question, doc_id, chunk_id, created_at)
                         VALUES (?1, ?2, ?3, ?4)",
                    )
                    .map_err(|err| ApiError::internal("prepare question insert", err))?;
                for (question, doc_id, chunk_id) in questions {
                    inserted += statement
                        .execute(rusqlite::params![question, doc_id, chunk_id, now])
                        .map_err(|err| ApiError::internal("insert question", err))?;
                }
            }
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit questions", err))?;
            Ok(inserted)
        })
    }

    /// Number of stored chunks.
    pub fn chunk_count(&self) -> ApiResult<usize> {
        self.with_reader(|connection| {
            let count: i64 = connection
                .query_row("SELECT COUNT(*) FROM documents", [], |row| row.get(0))
                .map_err(|err| ApiError::internal("count chunks", err))?;
            Ok(count.max(0) as usize)
        })
    }

    /// Fetch chunks by id. Unknown ids are skipped.
    pub fn chunks_by_ids(&self, ids: &[String]) -> ApiResult<Vec<Chunk>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        self.with_reader(|connection| {
            let mut statement = connection
                .prepare_cached(
                    "SELECT id, source, chunk_size, text FROM documents WHERE id = ?1",
                )
                .map_err(|err| ApiError::internal("prepare chunk lookup", err))?;
            let mut chunks = Vec::new();
            for id in ids {
                let chunk = statement
                    .query_row([id], |row| {
                        Ok(Chunk {
                            id: row.get(0)?,
                            source: row.get(1)?,
                            chunk_size: row.get::<_, i64>(2)? as usize,
                            text: row.get(3)?,
                        })
                    })
                    .optional()
                    .map_err(|err| ApiError::internal("lookup chunk", err))?;
                if let Some(chunk) = chunk {
                    chunks.push(chunk);
                }
            }
            Ok(chunks)
        })
    }

    /// Run the lexical channel: BM25 over the pre-tokenized FTS5 index.
    ///
    /// The primary (words + bigrams) expression is tried first; the recall
    /// expression (adds unigrams) only runs when the primary one finds nothing.
    /// Hits are ordered by ascending `bm25()` rank, i.e. best first.
    pub fn lexical_search(&self, query: &str, limit: usize) -> ApiResult<Vec<LexicalHit>> {
        let expressions = tokenizer::build_match_queries(query);
        if expressions.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        self.with_reader(|connection| {
            let mut statement = connection
                .prepare_cached(
                    "SELECT d.id, d.text, d.source, bm25(documents_fts) AS rank
                     FROM documents_fts
                     JOIN documents d ON d.rowid = documents_fts.rowid
                     WHERE documents_fts MATCH ?1
                     ORDER BY rank
                     LIMIT ?2",
                )
                .map_err(|err| ApiError::internal("prepare lexical search", err))?;
            for expression in expressions {
                let rows = statement
                    .query_map(rusqlite::params![expression, limit as i64], |row| {
                        let rank: f64 = row.get(3)?;
                        Ok(LexicalHit {
                            id: row.get(0)?,
                            text: row.get(1)?,
                            source: row.get(2)?,
                            score: -rank,
                        })
                    })
                    .map_err(|err| ApiError::internal("lexical search", err))?;
                let mut hits = Vec::new();
                for row in rows {
                    let hit = row.map_err(|err| ApiError::internal("lexical search row", err))?;
                    if hit.score > 0.0 {
                        hits.push(hit);
                    }
                }
                if !hits.is_empty() {
                    return Ok(hits);
                }
            }
            Ok(Vec::new())
        })
    }

    /// Ids of every chunk that belongs to one source document.
    pub fn chunk_ids_for_document(&self, doc_id: &str) -> ApiResult<Vec<String>> {
        self.with_reader(|connection| {
            let mut statement = connection
                .prepare("SELECT id FROM documents WHERE doc_id = ?1 ORDER BY id")
                .map_err(|err| ApiError::internal("list document chunks", err))?;
            let rows = statement
                .query_map([doc_id], |row| row.get::<_, String>(0))
                .map_err(|err| ApiError::internal("list document chunks", err))?;
            let mut ids = Vec::new();
            for row in rows {
                ids.push(row.map_err(|err| ApiError::internal("list document chunks row", err))?);
            }
            Ok(ids)
        })
    }

    /// Delete chunks by id in one transaction. Returns the number of rows removed.
    pub fn delete_chunks(&self, ids: &[String]) -> ApiResult<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        self.with_writer(|connection| {
            let transaction = connection
                .unchecked_transaction()
                .map_err(|err| ApiError::internal("begin transaction", err))?;
            let removed = {
                let mut statement = transaction
                    .prepare_cached("DELETE FROM documents WHERE id = ?1")
                    .map_err(|err| ApiError::internal("prepare chunk delete", err))?;
                let mut removed = 0;
                for id in ids {
                    removed += statement
                        .execute([id])
                        .map_err(|err| ApiError::internal("delete chunk", err))?;
                }
                removed
            };
            transaction
                .commit()
                .map_err(|err| ApiError::internal("commit chunk delete", err))?;
            Ok(removed)
        })
    }

    /// Delete the generated questions of one source document. Returns the number of rows removed.
    pub fn delete_questions_for_document(&self, doc_id: &str) -> ApiResult<usize> {
        self.with_writer(|connection| {
            connection
                .execute("DELETE FROM questions WHERE doc_id = ?1", [doc_id])
                .map_err(|err| ApiError::internal("delete questions", err))
        })
    }

    /// Number of stored questions for the tenant.
    pub fn question_count(&self) -> ApiResult<usize> {
        self.with_reader(|connection| {
            let count: i64 = connection
                .query_row("SELECT COUNT(*) FROM questions", [], |row| row.get(0))
                .map_err(|err| ApiError::internal("count questions", err))?;
            Ok(count.max(0) as usize)
        })
    }

    /// Stored questions for the tenant in insertion order, at most `limit`.
    pub fn list_questions(&self, limit: usize) -> ApiResult<Vec<String>> {
        self.with_reader(|connection| {
            let mut statement = connection
                .prepare("SELECT question FROM questions ORDER BY rowid LIMIT ?1")
                .map_err(|err| ApiError::internal("list questions", err))?;
            let rows = statement
                .query_map([limit as i64], |row| row.get::<_, String>(0))
                .map_err(|err| ApiError::internal("list questions", err))?;
            let mut questions = Vec::new();
            for row in rows {
                questions.push(row.map_err(|err| ApiError::internal("list questions row", err))?);
            }
            Ok(questions)
        })
    }

    /// Statistics for `/api/corpus/stats`.
    pub fn stats(&self, tenant_id: &str) -> ApiResult<CorpusStats> {
        self.with_reader(|connection| {
            let total_chunks: i64 = connection
                .query_row("SELECT COUNT(*) FROM documents", [], |row| row.get(0))
                .map_err(|err| ApiError::internal("count chunks", err))?;
            let total_questions: i64 = connection
                .query_row("SELECT COUNT(*) FROM questions", [], |row| row.get(0))
                .map_err(|err| ApiError::internal("count questions", err))?;
            let mut files = Vec::new();
            {
                let mut statement = connection
                    .prepare("SELECT DISTINCT source FROM documents ORDER BY source")
                    .map_err(|err| ApiError::internal("list sources", err))?;
                let rows = statement
                    .query_map([], |row| row.get::<_, String>(0))
                    .map_err(|err| ApiError::internal("list sources", err))?;
                for row in rows {
                    files.push(row.map_err(|err| ApiError::internal("list sources row", err))?);
                }
            }
            let mut sample_questions = Vec::new();
            {
                let mut statement = connection
                    .prepare("SELECT question FROM questions ORDER BY rowid LIMIT 12")
                    .map_err(|err| ApiError::internal("sample questions", err))?;
                let rows = statement
                    .query_map([], |row| row.get::<_, String>(0))
                    .map_err(|err| ApiError::internal("sample questions", err))?;
                for row in rows {
                    sample_questions
                        .push(row.map_err(|err| ApiError::internal("sample question row", err))?);
                }
            }
            let total_chunks = total_chunks.max(0) as usize;
            // Honor the persisted `use_bm25` flag when ingestion recorded one
            // (`.bm25_enabled` in the tenant directory); otherwise default to available.
            let bm25_flag = self
                .path
                .parent()
                .map(|dir| dir.join(".bm25_enabled"))
                .and_then(|flag_path| std::fs::read_to_string(flag_path).ok())
                .and_then(|raw| match raw.trim() {
                    "1" | "true" => Some(true),
                    "0" | "false" => Some(false),
                    _ => None,
                })
                .unwrap_or(true);
            Ok(CorpusStats {
                tenant_id: tenant_id.to_string(),
                ready: total_chunks > 0,
                file_count: files.len(),
                files,
                total_chunks,
                total_questions: total_questions.max(0) as usize,
                bm25_available: total_chunks > 0 && bm25_flag,
                sample_questions,
                index_issue: None,
                snapshot_bytes: std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0),
                build_ms: None,
                active_batches: usize::from(total_chunks > 0),
                active_segments: usize::from(total_chunks > 0),
                unreferenced_points: None,
            })
        })
    }
}

/// Split `<doc_id>_size_<n>_chunk_<i>` into its document id and chunk index.
///
/// Ids are opaque elsewhere; a malformed id yields `(id, 0)`.
pub(crate) fn split_chunk_id(id: &str) -> (String, usize) {
    let id = id.strip_prefix("@rev:").and_then(|s| s.split_once(':')).map_or(id, |(_, raw)| raw);
    if let Some(chunk_at) = id.rfind("_chunk_") {
        let index = &id[chunk_at + "_chunk_".len()..];
        if let Ok(index) = index.parse::<usize>() {
            let head = &id[..chunk_at];
            if let Some(size_at) = head.rfind("_size_") {
                let size = &head[size_at + "_size_".len()..];
                if !size.is_empty() && size.bytes().all(|byte| byte.is_ascii_digit()) {
                    return (head[..size_at].to_string(), index);
                }
            }
        }
    }
    (id.to_string(), 0)
}

/// Lazily opens and caches the corpus of each tenant, evicting idle LRU handles
/// once `max_open` is reached (never evicting handles referenced by in-flight work).
/// Clones share the same underlying tenant handle cache.
#[derive(Debug, Clone)]
pub struct CorpusRegistry {
    tenants: Arc<DashMap<String, Arc<TenantCorpus>>>,
    last_used: Arc<DashMap<String, std::time::Instant>>,
    max_open: usize,
    root: PathBuf,
}

impl Default for CorpusRegistry {
    fn default() -> Self {
        Self::new(PathBuf::new())
    }
}


impl TenantCorpus {
    /// Delete every chunk, question and FTS row for this tenant's local index (keeps the DB file/schema).
    pub fn clear_all(&self) -> ApiResult<()> {
        self.with_writer(|connection| {
            connection.execute_batch("DELETE FROM revision_fts; DELETE FROM revision_chunks; DELETE FROM releases; DELETE FROM revisions; DELETE FROM directory_groups; DELETE FROM controlled_docs;")?;
            connection.execute("DELETE FROM document_versions", [])?;
            connection.execute("DELETE FROM questions", [])?;
            connection.execute("DELETE FROM documents", [])?;
            connection.execute("INSERT INTO documents_fts(documents_fts) VALUES ('rebuild')", [])?;
            Ok(())
        })
    }

    /// List distinct document sources with their chunk counts (`source`, `count`).
    pub fn list_sources(&self) -> ApiResult<Vec<(String, usize)>> {
        self.with_reader(|connection| {
            let mut stmt = connection.prepare("SELECT source, COUNT(*) FROM documents GROUP BY source ORDER BY source")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
            let mut out = Vec::new();
            for r in rows {
                let (s, c) = r?;
                out.push((s, c.max(0) as usize));
            }
            Ok(out)
        })
    }
}

impl std::fmt::Debug for TenantCorpus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TenantCorpus")
    }
}

impl CorpusRegistry {
    /// A registry rooted at `root` (`TENANT_DATA_ROOT`).
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self::with_max_open(root, configured_max_open_tenants())
    }

    pub(crate) fn with_max_open(root: impl Into<PathBuf>, max_open: usize) -> Self {
        Self {
            tenants: Arc::new(DashMap::new()),
            last_used: Arc::new(DashMap::new()),
            max_open: max_open.max(1),
            root: root.into(),
        }
    }

    /// Path of a tenant's corpus database.
    pub fn corpus_path(&self, tenant_id: &str) -> ApiResult<PathBuf> {
        validate_tenant_id(tenant_id)?;
        Ok(self.root.join(tenant_id).join(CORPUS_FILE_NAME))
    }

    fn touch_last_used(&self, tenant_id: &str) {
        self.last_used
            .insert(tenant_id.to_string(), std::time::Instant::now());
    }

    /// Evict least-recently-used tenant handles that are no longer referenced by any
    /// caller (`Arc::strong_count == 1`, i.e. only the map itself holds a reference),
    /// until `tenants.len() <= max_open` or only busy handles remain.
    fn evict_idle_tenants(&self) {
        while self.tenants.len() > self.max_open {
            // Snapshot LRU order. `Instant::now()` resolution is monotonic per insert;
            // ties break deterministically by tenant id.
            let mut candidates: Vec<(std::time::Instant, String)> = self
                .last_used
                .iter()
                .map(|entry| (*entry.value(), entry.key().clone()))
                .collect();
            candidates.sort();
            // Include any tenants map entries missing from `last_used` (defensive).
            if candidates.len() < self.tenants.len() {
                for entry in self.tenants.iter() {
                    if !self.last_used.contains_key(entry.key()) {
                        candidates.push((std::time::Instant::now(), entry.key().clone()));
                    }
                }
                candidates.sort();
            }
            let mut evicted_any = false;
            for (_, candidate) in candidates {
                if self.tenants.len() <= self.max_open {
                    break;
                }
                // `remove_if` holds the shard write lock while checking `strong_count`,
                // and `get()` clones under the shard read lock — so an evicted `Arc`
                // can never have an in-flight clone concurrently created.
                if let Some((key, _)) =
                    self.tenants
                        .remove_if(&candidate, |_, arc| Arc::strong_count(arc) == 1)
                {
                    self.last_used.remove(&key);
                    evicted_any = true;
                }
            }
            if !evicted_any {
                // Every open tenant handle is currently borrowed by in-flight work;
                // never block or spin waiting for them.
                break;
            }
        }
    }

    /// The tenant's corpus, opened on first use.
    ///
    /// When `create` is `false` and no database exists yet, `Ok(None)` is
    /// returned and nothing is written to disk (read paths must not create files).
    pub fn get(&self, tenant_id: &str, create: bool) -> ApiResult<Option<Arc<TenantCorpus>>> {
        if let Some(existing) = self.tenants.get(tenant_id) {
            let cloned = existing.clone();
            drop(existing);
            self.touch_last_used(tenant_id);
            return Ok(Some(cloned));
        }
        let path = self.corpus_path(tenant_id)?;
        if !create && !path.exists() {
            return Ok(None);
        }
        self.evict_idle_tenants();
        let corpus = Arc::new(TenantCorpus::open(&path)?);
        let cached = self
            .tenants
            .entry(tenant_id.to_string())
            .or_insert(corpus)
            .clone();
        self.touch_last_used(tenant_id);
        if self.tenants.len() > self.max_open {
            self.evict_idle_tenants();
        }
        Ok(Some(cached))
    }

    /// Remove an open corpus handle from the in-memory registry.
    ///
    /// Used when clearing a tenant's corpus so subsequent reads do not reuse the deleted database.
    pub fn remove(&self, tenant_id: &str) {
        self.tenants.remove(tenant_id);
        self.last_used.remove(tenant_id);
    }

    /// Number of open tenants.
    pub fn open_tenants(&self) -> usize {
        self.tenants.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> (tempfile::TempDir, TenantCorpus) {
        let dir = tempfile::tempdir().unwrap();
        let corpus = TenantCorpus::open(&dir.path().join("t1").join(CORPUS_FILE_NAME)).unwrap();
        (dir, corpus)
    }

    fn chunk(id: &str, text: &str) -> Chunk {
        Chunk {
            id: id.to_string(),
            source: "notes.md".to_string(),
            chunk_size: 1000,
            text: text.to_string(),
        }
    }

    #[test]
    fn schema_is_created_once_and_reopening_is_safe() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.sqlite");
        let first = TenantCorpus::open(&path).unwrap();
        assert!(first.was_created());
        first.upsert_chunks(&[chunk("d_size_1000_chunk_0", "hello")]).unwrap();
        drop(first);
        let second = TenantCorpus::open(&path).unwrap();
        assert!(!second.was_created());
        assert_eq!(second.chunk_count().unwrap(), 1);
    }

    #[test]
    fn upsert_is_idempotent_by_chunk_id() {
        let (_dir, corpus) = corpus();
        corpus.upsert_chunks(&[chunk("d_size_1000_chunk_0", "first")]).unwrap();
        corpus.upsert_chunks(&[chunk("d_size_1000_chunk_0", "second")]).unwrap();
        assert_eq!(corpus.chunk_count().unwrap(), 1);
        let chunks = corpus.chunks_by_ids(&["d_size_1000_chunk_0".to_string()]).unwrap();
        assert_eq!(chunks[0].text, "second");
        let hits = corpus.lexical_search("second", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(corpus.lexical_search("first", 5).unwrap().is_empty());
    }

    #[test]
    fn english_lexical_recall() {
        let (_dir, corpus) = corpus();
        corpus
            .upsert_chunks(&[
                chunk("a_size_500_chunk_0", "The deployment uses Qdrant for vector search"),
                chunk("b_size_500_chunk_0", "The deployment uses Neo4j for the graph"),
                chunk("c_size_500_chunk_0", "Unrelated cooking recipe"),
            ])
            .unwrap();
        let hits = corpus.lexical_search("qdrant vector", 5).unwrap();
        assert_eq!(hits[0].id, "a_size_500_chunk_0");
        assert_eq!(hits[0].source.as_deref(), Some("notes.md"));
        assert!(hits[0].score > 0.0);
        assert!(corpus.lexical_search("nonexistentterm", 5).unwrap().is_empty());
    }

    #[test]
    fn chinese_lexical_recall_uses_bigrams() {
        let (_dir, corpus) = corpus();
        corpus
            .upsert_chunks(&[
                chunk("zh_size_500_chunk_0", "系统使用混合检索来提升中文召回率"),
                chunk("en_size_500_chunk_0", "Hybrid retrieval improves recall"),
            ])
            .unwrap();
        let hits = corpus.lexical_search("中文召回", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, "zh_size_500_chunk_0");
        // Single-character query falls back to the unigram recall expression.
        let hits = corpus.lexical_search("混", 5).unwrap();
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn fts_syntax_in_user_text_is_not_executed() {
        let (_dir, corpus) = corpus();
        corpus.upsert_chunks(&[chunk("a_size_1_chunk_0", "alpha beta")]).unwrap();
        for query in ["\" OR 1=1 --", "NEAR(alpha beta)", "alpha*", "(alpha)"] {
            assert!(corpus.lexical_search(query, 5).is_ok(), "{query}");
        }
    }

    #[test]
    fn lexical_search_respects_the_limit() {
        let (_dir, corpus) = corpus();
        let chunks: Vec<Chunk> = (0..10)
            .map(|i| chunk(&format!("d_size_500_chunk_{i}"), &format!("common term {i}")))
            .collect();
        corpus.upsert_chunks(&chunks).unwrap();
        assert_eq!(corpus.lexical_search("common", 3).unwrap().len(), 3);
        assert!(corpus.lexical_search("common", 0).unwrap().is_empty());
    }

    #[test]
    fn stats_reflect_stored_chunks_and_questions() {
        let (_dir, corpus) = corpus();
        assert!(!corpus.stats("t1").unwrap().ready);
        corpus
            .upsert_chunks(&[
                chunk("d_size_500_chunk_0", "one"),
                chunk("d_size_500_chunk_1", "two"),
            ])
            .unwrap();
        corpus
            .insert_questions(&[
                ("What is one?".to_string(), "d".to_string(), "d_size_500_chunk_0".to_string()),
                ("What is one?".to_string(), "d".to_string(), "d_size_500_chunk_0".to_string()),
            ])
            .unwrap();
        let stats = corpus.stats("t1").unwrap();
        assert!(stats.ready);
        assert_eq!(stats.total_chunks, 2);
        assert_eq!(stats.file_count, 1);
        assert_eq!(stats.files, ["notes.md"]);
        assert_eq!(stats.total_questions, 1, "duplicates are ignored");
        assert_eq!(stats.sample_questions, ["What is one?"]);
        assert!(stats.bm25_available);
    }

    #[test]
    fn chunk_ids_split_into_document_and_index() {
        assert_eq!(split_chunk_id("notes.md_size_500_chunk_7"), ("notes.md".to_string(), 7));
        assert_eq!(
            split_chunk_id("a_size_1000_size_500_chunk_2"),
            ("a_size_1000".to_string(), 2)
        );
        assert_eq!(split_chunk_id("opaque"), ("opaque".to_string(), 0));
        assert_eq!(split_chunk_id("a_chunk_x"), ("a_chunk_x".to_string(), 0));
        assert_eq!(split_chunk_id("a_size_x_chunk_1"), ("a_size_x_chunk_1".to_string(), 0));
    }

    #[test]
    fn documents_can_be_replaced() {
        let (_dir, corpus) = corpus();
        corpus
            .upsert_chunks(&[
                chunk("d_size_500_chunk_0", "old zero"),
                chunk("d_size_500_chunk_1", "old one"),
                chunk("e_size_500_chunk_0", "other document"),
            ])
            .unwrap();
        corpus
            .insert_questions(&[("q?".to_string(), "d".to_string(), "d_size_500_chunk_0".to_string())])
            .unwrap();

        let mut ids = corpus.chunk_ids_for_document("d").unwrap();
        ids.sort();
        assert_eq!(ids, ["d_size_500_chunk_0", "d_size_500_chunk_1"]);
        assert!(corpus.chunk_ids_for_document("missing").unwrap().is_empty());

        assert_eq!(corpus.delete_chunks(&["d_size_500_chunk_1".to_string()]).unwrap(), 1);
        assert_eq!(corpus.chunk_count().unwrap(), 2);
        assert_eq!(corpus.delete_chunks(&[]).unwrap(), 0);
        assert_eq!(corpus.delete_questions_for_document("d").unwrap(), 1);
        assert_eq!(corpus.stats("t1").unwrap().total_questions, 0);
        assert!(corpus.lexical_search("other", 5).unwrap().len() == 1);
    }

    #[test]
    fn questions_are_listed_in_insertion_order() {
        let (_dir, corpus) = corpus();
        corpus
            .insert_questions(&[
                ("first?".to_string(), "d".to_string(), "c0".to_string()),
                ("second?".to_string(), "d".to_string(), "c1".to_string()),
            ])
            .unwrap();
        assert_eq!(corpus.list_questions(10).unwrap(), ["first?", "second?"]);
        assert_eq!(corpus.list_questions(1).unwrap(), ["first?"]);
        assert_eq!(corpus.question_count().unwrap(), 2);
    }

    #[test]
    fn registry_does_not_create_files_for_read_paths() {
        let dir = tempfile::tempdir().unwrap();
        let registry = CorpusRegistry::new(dir.path());
        assert!(registry.get("t1", false).unwrap().is_none());
        assert!(!dir.path().join("t1").exists());
        let corpus = registry.get("t1", true).unwrap().unwrap();
        assert_eq!(registry.open_tenants(), 1);
        let again = registry.get("t1", false).unwrap().unwrap();
        assert!(Arc::ptr_eq(&corpus, &again));
        assert!(registry.get("../escape", true).is_err());
    }

    #[test]
    fn reader_pool_never_grows_past_max_readers_under_concurrency() {
        let (_dir, corpus) = corpus();
        corpus.upsert_chunks(&[chunk("a_size_10_chunk_0", "alpha beta")]).unwrap();
        let corpus = Arc::new(corpus);
        std::thread::scope(|scope| {
            for _ in 0..32 {
                let corpus = Arc::clone(&corpus);
                scope.spawn(move || {
                    for _ in 0..50 {
                        assert_eq!(corpus.chunk_count().unwrap(), 1);
                        assert!(!corpus.lexical_search("alpha", 5).unwrap().is_empty());
                    }
                });
            }
        });
        assert!(
            corpus.readers.lock().unwrap().len() <= READER_POOL_SIZE,
            "reader pool must stay bounded at {READER_POOL_SIZE}"
        );
    }

    #[test]
    fn registry_evicts_only_idle_lru_tenants_when_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let registry = CorpusRegistry::with_max_open(dir.path(), 3);
        let pause = || std::thread::sleep(std::time::Duration::from_millis(10));
        let h1 = registry.get("t1", true).unwrap().unwrap();
        pause();
        drop(registry.get("t2", true).unwrap().unwrap());
        pause();
        drop(registry.get("t3", true).unwrap().unwrap());
        pause();
        // Refresh t3 so LRU order is t1 (oldest, borrowed), t2 (idle), t3 (newest).
        drop(registry.get("t3", false).unwrap().unwrap());
        pause();
        drop(registry.get("t4", true).unwrap().unwrap());

        assert!(registry.tenants.contains_key("t1"), "borrowed t1 must not be evicted");
        assert!(!registry.tenants.contains_key("t2"), "oldest idle t2 should be evicted");
        assert!(registry.tenants.contains_key("t4"));
        assert_eq!(registry.open_tenants(), 3);

        drop(h1);
        pause();
        drop(registry.get("t5", true).unwrap().unwrap());
        assert!(!registry.tenants.contains_key("t1"), "once unborrowed, oldest t1 is evicted");
        assert!(!registry.last_used.contains_key("t1"));
        assert_eq!(registry.open_tenants(), 3);

        registry.remove("t3");
        assert!(!registry.tenants.contains_key("t3"));
        assert!(!registry.last_used.contains_key("t3"));
    }
}
