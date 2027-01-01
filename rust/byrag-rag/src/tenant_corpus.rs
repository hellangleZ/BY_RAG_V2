//! Per-tenant async locks and persisted ingestion metadata (hashes, BM25 flag, files manifest).
//! Owned by Worker B2 (`TenantDataRegistry` is constructed by `state.rs`).
//!
//! Layout per tenant under `<TENANT_DATA_ROOT>/<tenant_id>/` (matching `core_logic.py`):
//! - `documents/<filename>` — stored copy of each uploaded source file.
//! - `documents/processed_hashes.txt` — newline-delimited SHA-256 hex of processed files.
//! - `documents/processed_files.txt` — newline-delimited stored filenames.
//! - `.byrag_processed.json` — combined JSON snapshot `{hashes: [...], files: [...]}`.
//! - `.file_hashes.json` — JSON map `filename -> sha256` for JSON replace-by-name builds.
//! - `.bm25_enabled` — `"1"` or `"0"` (SQLite FTS5 BM25 model availability flag).

#![allow(missing_docs)]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dashmap::DashMap;
use serde_json::Value;

use crate::error::{ApiError, ApiResult};
use crate::util::validate_tenant_id;

const META_HASHES_FILE: &str = ".byrag_processed.json";
const FILE_HASHES_FILE: &str = ".file_hashes.json";
const BM25_FLAG_FILE: &str = ".bm25_enabled";
pub const PROCESSED_FILES_TXT: &str = "processed_files.txt";
pub const PROCESSED_HASHES_TXT: &str = "processed_hashes.txt";

#[derive(Clone)]
pub struct TenantDataRegistry {
    root: PathBuf,
    locks: Arc<DashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

impl std::fmt::Debug for TenantDataRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantDataRegistry")
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

impl TenantDataRegistry {
    pub fn new(root: PathBuf) -> Self {
        Self {
            root,
            locks: Arc::new(DashMap::new()),
        }
    }

    /// Shared per-tenant async mutex (same `Arc` for every caller in this process).
    pub fn tenant_lock(&self, tenant_id: &str) -> ApiResult<Arc<tokio::sync::Mutex<()>>> {
        validate_tenant_id(tenant_id)?;
        Ok(self
            .locks
            .entry(tenant_id.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone())
    }

    /// Alias for [`Self::tenant_lock`] (per-tenant async mutex shared by all clones of this registry).
    pub fn lock_for(&self, tenant_id: &str) -> ApiResult<Arc<tokio::sync::Mutex<()>>> {
        self.tenant_lock(tenant_id)
    }

    pub fn tenant_dir(&self, tenant_id: &str) -> ApiResult<PathBuf> {
        validate_tenant_id(tenant_id)?;
        Ok(self.root.join(tenant_id))
    }

    pub fn documents_dir(&self, tenant_id: &str) -> ApiResult<PathBuf> {
        Ok(self.tenant_dir(tenant_id)?.join("documents"))
    }

    pub fn ensure_documents_dir(&self, tenant_id: &str) -> ApiResult<PathBuf> {
        let dir = self.documents_dir(tenant_id)?;
        std::fs::create_dir_all(&dir)
            .map_err(|err| ApiError::internal("create tenant documents directory", err))?;
        Ok(dir)
    }

    pub fn bm25_flag_path(&self, tenant_id: &str) -> ApiResult<PathBuf> {
        Ok(self.tenant_dir(tenant_id)?.join(BM25_FLAG_FILE))
    }

    /// Explicitly stored BM25 availability flag: `None` when no build recorded one yet.
    pub fn bm25_enabled(&self, tenant_id: &str) -> Option<bool> {
        let path = self.bm25_flag_path(tenant_id).ok()?;
        let raw = std::fs::read_to_string(path).ok()?;
        match raw.trim() {
            "1" | "true" => Some(true),
            "0" | "false" => Some(false),
            _ => None,
        }
    }

    pub fn set_bm25_enabled(&self, tenant_id: &str, enabled: bool) -> ApiResult<()> {
        let dir = self.tenant_dir(tenant_id)?;
        std::fs::create_dir_all(&dir)
            .map_err(|err| ApiError::internal("create tenant directory", err))?;
        let path = self.bm25_flag_path(tenant_id)?;
        write_atomic(&path, if enabled { b"1" } else { b"0" })
    }

    /// Persisted processed SHA-256 hashes (append-hash multipart semantics).
    pub fn processed_hashes(&self, tenant_id: &str) -> ApiResult<HashSet<String>> {
        let docs = self.documents_dir(tenant_id)?;
        let mut hashes = HashSet::new();
        if let Ok(content) = std::fs::read_to_string(docs.join(PROCESSED_HASHES_TXT)) {
            for line in content
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
            {
                hashes.insert(line.to_string());
            }
        }
        if let Ok(content) = std::fs::read_to_string(docs.join(META_HASHES_FILE)) {
            if let Ok(value) = serde_json::from_str::<Value>(&content) {
                if let Some(items) = value.get("hashes").and_then(Value::as_array) {
                    for item in items.iter().filter_map(Value::as_str) {
                        hashes.insert(item.to_string());
                    }
                }
            }
        }
        Ok(hashes)
    }

    pub fn processed_files(&self, tenant_id: &str) -> ApiResult<Vec<String>> {
        let docs = self.documents_dir(tenant_id)?;
        let mut names = BTreeMap::<String, ()>::new();
        if let Ok(content) = std::fs::read_to_string(docs.join(PROCESSED_FILES_TXT)) {
            for line in content
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
            {
                names.insert(line.to_string(), ());
            }
        }
        Ok(names.into_keys().collect())
    }

    pub fn record_processed(&self, tenant_id: &str, entries: &[(String, String)]) -> ApiResult<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let docs = self.ensure_documents_dir(tenant_id)?;
        let mut hashes: Vec<String> = self.processed_hashes(tenant_id)?.into_iter().collect();
        let mut files = self.processed_files(tenant_id)?;
        for (name, hash) in entries {
            if !files.contains(name) {
                files.push(name.clone());
            }
            if !hashes.contains(hash) {
                hashes.push(hash.clone());
            }
        }
        files.sort();
        files.dedup();
        hashes.sort();
        hashes.dedup();
        write_lines_atomic(&docs.join(PROCESSED_FILES_TXT), &files)?;
        write_lines_atomic(&docs.join(PROCESSED_HASHES_TXT), &hashes)?;
        let snapshot = serde_json::json!({ "files": files, "hashes": hashes });
        let encoded = serde_json::to_vec_pretty(&snapshot)
            .map_err(|err| ApiError::internal("encode processed metadata", err))?;
        write_atomic(&docs.join(META_HASHES_FILE), &encoded)
    }

    /// Per-filename `sha256` map (used by JSON replace-by-name builds).
    pub fn file_hashes(&self, tenant_id: &str) -> ApiResult<HashMap<String, String>> {
        let path = self.tenant_dir(tenant_id)?.join(FILE_HASHES_FILE);
        let Ok(content) = std::fs::read_to_string(path) else {
            return Ok(HashMap::new());
        };
        Ok(serde_json::from_str(&content).unwrap_or_default())
    }

    pub fn save_file_hashes(
        &self,
        tenant_id: &str,
        map: &HashMap<String, String>,
    ) -> ApiResult<()> {
        let dir = self.tenant_dir(tenant_id)?;
        std::fs::create_dir_all(&dir)
            .map_err(|err| ApiError::internal("create tenant directory", err))?;
        let mut sorted: Vec<(&String, &String)> = map.iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));
        let ordered: BTreeMap<&String, &String> = sorted.into_iter().collect();
        let encoded = serde_json::to_vec_pretty(&ordered)
            .map_err(|err| ApiError::internal("encode file hashes", err))?;
        write_atomic(&dir.join(FILE_HASHES_FILE), &encoded)
    }

    /// Whether the filename already has a stored copy in `documents/` (from any hash).
    pub fn stored_file_exists(&self, tenant_id: &str, filename: &str) -> ApiResult<bool> {
        let base = Path::new(filename)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if base.is_empty() {
            return Ok(false);
        }
        Ok(self.documents_dir(tenant_id)?.join(base).exists())
    }

    /// Clear persisted ingestion metadata (`documents/` + BM25 flag) for a tenant.
    pub fn clear_metadata(&self, tenant_id: &str) -> ApiResult<bool> {
        let tenant_dir = self.tenant_dir(tenant_id)?;
        let mut existed = false;
        let docs = tenant_dir.join("documents");
        if docs.exists() {
            std::fs::remove_dir_all(&docs)
                .map_err(|err| ApiError::internal("remove tenant documents dir", err))?;
            existed = true;
        }
        for name in [FILE_HASHES_FILE, BM25_FLAG_FILE] {
            let path = tenant_dir.join(name);
            if path.exists() {
                std::fs::remove_file(&path)
                    .map_err(|err| ApiError::internal("remove tenant metadata file", err))?;
                existed = true;
            }
        }
        Ok(existed)
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> ApiResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|err| ApiError::internal("create metadata parent dir", err))?;
    }
    let mut tmp_name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    std::fs::write(&tmp, bytes).map_err(|err| ApiError::internal("write temp metadata", err))?;
    std::fs::rename(&tmp, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        ApiError::internal("rename metadata into place", err)
    })
}

fn write_lines_atomic(path: &Path, lines: &[String]) -> ApiResult<()> {
    let mut body = String::new();
    for line in lines {
        body.push_str(line);
        body.push('\n');
    }
    write_atomic(path, body.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn locks_and_persisted_metadata_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let reg = TenantDataRegistry::new(dir.path().to_path_buf());
        let l1 = reg.tenant_lock("t1").unwrap();
        let l2 = reg.lock_for("t1").unwrap();
        assert!(Arc::ptr_eq(&l1, &l2));
        assert!(reg.tenant_lock("../bad").is_err());

        assert_eq!(reg.bm25_enabled("t1"), None);
        reg.set_bm25_enabled("t1", false).unwrap();
        assert_eq!(reg.bm25_enabled("t1"), Some(false));
        reg.set_bm25_enabled("t1", true).unwrap();
        assert_eq!(reg.bm25_enabled("t1"), Some(true));

        reg.record_processed("t1", &[("a.txt".into(), "hash1".into())])
            .unwrap();
        reg.record_processed(
            "t1",
            &[
                ("b.txt".into(), "hash2".into()),
                ("a.txt".into(), "hash1".into()),
            ],
        )
        .unwrap();
        assert_eq!(
            reg.processed_files("t1").unwrap(),
            vec!["a.txt".to_string(), "b.txt".to_string()]
        );
        let hashes = reg.processed_hashes("t1").unwrap();
        assert_eq!(hashes.len(), 2);
        assert!(!reg.stored_file_exists("t1", "sub/a.txt").unwrap());
        std::fs::write(reg.documents_dir("t1").unwrap().join("a.txt"), b"hi").unwrap();
        assert!(reg.stored_file_exists("t1", "sub/a.txt").unwrap());

        assert!(reg.clear_metadata("t1").unwrap());
        assert_eq!(reg.bm25_enabled("t1"), None);
        assert!(reg.processed_hashes("t1").unwrap().is_empty());
    }
}
