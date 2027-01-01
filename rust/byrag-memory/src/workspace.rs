//! Workspace registry: per `(tenant_id, workspace_id)` state, index and locks.
//!
//! One [`WorkspaceState`] is created lazily on first use and kept for the process
//! lifetime. Writes take an async mutex per workspace; reads only check a reader
//! connection out of the pool, so searches are never blocked by a write that is
//! waiting on the lock.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use byrag_types::{ApiError, ApiResult};
use dashmap::DashMap;
use tokio::sync::Mutex as AsyncMutex;

use crate::config::MemoryConfig;
use crate::index::{IndexError, WorkspaceIndex};

/// Index of a workspace, plus the write lock that serializes mutations.
#[derive(Debug)]
pub struct WorkspaceState {
    /// Absolute directory holding this workspace's Markdown files.
    pub root: PathBuf,
    /// SQLite index (WAL, pooled readers).
    pub index: WorkspaceIndex,
    /// Serializes appends, overwrites and compactions of this workspace.
    pub write_lock: Arc<AsyncMutex<()>>,
}

/// Lazily populated map of open workspaces.
#[derive(Debug, Default)]
pub struct WorkspaceRegistry {
    states: DashMap<(String, String), Arc<WorkspaceState>>,
}

impl WorkspaceRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of open workspaces.
    pub fn len(&self) -> usize {
        self.states.len()
    }

    /// `true` when no workspace has been opened yet.
    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Get (or create) the state of one workspace.
    ///
    /// The workspace directory is created with mode `0700` so that per-tenant
    /// data is not world-readable. Schema creation happens once, here.
    pub fn get_or_open(
        &self,
        config: &MemoryConfig,
        tenant_id: &str,
        workspace_id: &str,
    ) -> ApiResult<Arc<WorkspaceState>> {
        let key = (tenant_id.to_string(), workspace_id.to_string());
        if let Some(existing) = self.states.get(&key) {
            return Ok(existing.clone());
        }

        let tenant_dir = crate::path_id::encode_dir_component(tenant_id, "tenant_id")?;
        let workspace_dir = crate::path_id::encode_dir_component(workspace_id, "workspace_id")?;
        let root = config.data_root.join(tenant_dir).join(workspace_dir);
        if !byrag_types::paths::is_lexically_within(&config.data_root, &root) {
            return Err(ApiError::unprocessable("Workspace path escapes data root"));
        }
        create_private_dir(&config.data_root)?;
        create_private_dir(&root)?;
        let canonical_root = config
            .data_root
            .canonicalize()
            .map_err(|_| ApiError::internal("Storage root is unavailable"))?;
        let canonical_root_path = root
            .canonicalize()
            .map_err(|_| ApiError::internal("Workspace root is unavailable"))?;
        if !canonical_root_path.starts_with(&canonical_root) {
            return Err(ApiError::unprocessable("Workspace path escapes data root"));
        }
        let index = WorkspaceIndex::open(
            root.join(".index").join(crate::index::INDEX_FILE_NAME),
            config.index_pool_size,
        )
        .map_err(index_error)?;
        let state = Arc::new(WorkspaceState {
            root,
            index,
            write_lock: Arc::new(AsyncMutex::new(())),
        });

        Ok(self.states.entry(key).or_insert(state).clone())
    }

    /// Take the workspace write lock. The returned guard is `Send + 'static`, so it
    /// can be moved into a blocking task that performs the whole mutation.
    pub async fn lock_for_write(state: &Arc<WorkspaceState>) -> tokio::sync::OwnedMutexGuard<()> {
        state.write_lock.clone().lock_owned().await
    }

    /// Absolute path of a workspace-relative file, rejecting escapes and symlinks.
    pub fn resolve_existing(state: &WorkspaceState, relative: &str) -> ApiResult<PathBuf> {
        byrag_types::paths::resolve_within(&state.root, relative)
    }

    /// Absolute path for a file that may not exist yet.
    pub fn resolve_for_write(state: &WorkspaceState, relative: &str) -> ApiResult<PathBuf> {
        byrag_types::paths::join_within(&state.root, relative)
    }
}

/// Map an index failure onto the service error contract.
pub(crate) fn index_error(error: IndexError) -> ApiError {
    match error {
        IndexError::Corrupted => {
            ApiError::unavailable("Search index is corrupted or incompatible; rebuild the index")
        }
        IndexError::Sqlite(inner) => {
            tracing::error!(error = %inner, "index failure");
            ApiError::unavailable("Search index error")
        }
    }
}

/// Run a blocking index operation on the blocking pool and map its error.
///
/// `permits` is a reader permit held for the duration of a read; pass `None` for
/// write operations (which are serialized by the workspace write lock instead).
pub(crate) async fn blocking_index<T, E>(
    permits: Option<tokio::sync::OwnedSemaphorePermit>,
    operation: impl FnOnce() -> Result<T, E> + Send + 'static,
) -> Result<T, ApiError>
where
    T: Send + 'static,
    E: Into<ApiError> + Send + 'static,
{
    let result = tokio::task::spawn_blocking(move || {
        let _permit = permits;
        operation()
    })
    .await;
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(error.into()),
        Err(join_error) => {
            tracing::error!(error = %join_error, "index task panicked");
            Err(ApiError::internal("Internal server error"))
        }
    }
}

impl From<IndexError> for ApiError {
    fn from(error: IndexError) -> Self {
        index_error(error)
    }
}

fn create_private_dir(path: &Path) -> ApiResult<()> {
    std::fs::create_dir_all(path).map_err(|error| {
        tracing::error!(error = %error, "failed to create workspace directory");
        ApiError::internal("Storage is unavailable")
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Best effort: a pre-existing directory may legitimately be group-readable.
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::TenantAllowList;

    fn config(root: &Path) -> MemoryConfig {
        MemoryConfig::new(root, Some("k".into()), TenantAllowList::parse("*"))
    }

    #[test]
    fn open_is_idempotent_and_creates_private_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let registry = WorkspaceRegistry::new();
        assert!(registry.is_empty());

        let first = registry
            .get_or_open(&config(dir.path()), "t1", "w1")
            .unwrap();
        let second = registry
            .get_or_open(&config(dir.path()), "t1", "w1")
            .unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(registry.len(), 1);

        let other = registry
            .get_or_open(&config(dir.path()), "t1", "w2")
            .unwrap();
        assert!(!Arc::ptr_eq(&first, &other));
        assert_eq!(registry.len(), 2);
        assert!(first.root.join(".index/index.sqlite").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&first.root).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
    }

    #[test]
    fn resolve_rejects_escapes_and_allows_new_files() {
        let dir = tempfile::tempdir().unwrap();
        let registry = WorkspaceRegistry::new();
        let state = registry
            .get_or_open(&config(dir.path()), "t1", "w1")
            .unwrap();

        let target = WorkspaceRegistry::resolve_for_write(&state, "memory/x.md").unwrap();
        assert!(target.starts_with(&state.root));
        assert!(WorkspaceRegistry::resolve_for_write(&state, "../x.md").is_err());
        assert!(WorkspaceRegistry::resolve_existing(&state, "memory/missing.md").is_err());
    }
}
