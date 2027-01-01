//! Safe path handling for the per-tenant/workspace storage layout.
//!
//! Layout (relative to `TENANT_DATA_ROOT`):
//!
//! ```text
//! <tenant_id>/<workspace_id>/memory/<YYYY-MM-DD>.md
//! <tenant_id>/<workspace_id>/graph/relations/<YYYY-MM-DD>.md
//! <tenant_id>/<workspace_id>/stm/<actor>/<conversation_id>.md
//! <tenant_id>/<workspace_id>/wm/<actor>/<task_id>.md
//! <tenant_id>/<workspace_id>/preferences/<actor>.md
//! <tenant_id>/<workspace_id>/.index/index.sqlite
//! ```

use std::path::{Component, Path, PathBuf};

use crate::error::{ApiError, ApiResult};

/// Maximum length of any validated path part.
pub const MAX_PATH_PART_LEN: usize = 200;

/// Validate a value used verbatim as a directory name (`tenant_id`,
/// `workspace_id`, actor ids).
///
/// Fails closed: the value must be non-empty after trimming, at most
/// [`MAX_PATH_PART_LEN`] bytes, and must not contain `/`, `\`, `.`, or any
/// control character. Trailing/leading whitespace is trimmed.
pub fn validate_path_part(value: &str, field: &str) -> ApiResult<String> {
    let trimmed = value.trim();
    let invalid = || ApiError::unprocessable(format!("Invalid {field}"));
    if trimmed.is_empty() || trimmed.len() > MAX_PATH_PART_LEN {
        return Err(invalid());
    }
    if trimmed
        .chars()
        .any(|ch| ch == '/' || ch == '\\' || ch == '.' || ch.is_control())
    {
        return Err(invalid());
    }
    Ok(trimmed.to_string())
}

/// Validate an opaque identifier used as a file name (`conversation_id`, `task_id`).
///
/// Less strict than [`validate_path_part`]: interior dots are allowed (ids such as
/// `conv.42` are common), but separators, control characters, leading dots and
/// over-long values are rejected.
pub fn validate_opaque_id(value: &str, field: &str) -> ApiResult<String> {
    let trimmed = value.trim();
    let invalid = || ApiError::unprocessable(format!("Invalid {field}"));
    if trimmed.is_empty() || trimmed.len() > MAX_PATH_PART_LEN {
        return Err(invalid());
    }
    if trimmed.starts_with('.') {
        return Err(invalid());
    }
    if trimmed
        .chars()
        .any(|ch| ch == '/' || ch == '\\' || ch.is_control())
    {
        return Err(invalid());
    }
    Ok(trimmed.to_string())
}

/// Normalize a workspace-relative Markdown path and reject anything that could
/// escape the workspace root.
///
/// Rejects empty paths, absolute paths, `..` segments, backslashes, NUL bytes,
/// non-`.md` suffixes and Windows drive prefixes.
pub fn normalize_relative_path(relative: &str) -> ApiResult<String> {
    let invalid = || ApiError::unprocessable("Invalid path");
    let normalized = relative.trim().replace('\\', "/");
    let normalized = normalized.trim_start_matches('/');
    if normalized.is_empty() || normalized.contains('\0') {
        return Err(invalid());
    }
    if !normalized.to_ascii_lowercase().ends_with(".md") {
        return Err(ApiError::unprocessable("Only .md files are allowed"));
    }
    let mut parts: Vec<&str> = Vec::new();
    for part in normalized.split('/') {
        match part {
            "" | "." => return Err(invalid()),
            ".." => return Err(invalid()),
            other => parts.push(other),
        }
    }
    if parts.first().is_some_and(|first| first.ends_with(':')) {
        return Err(invalid());
    }
    Ok(parts.join("/"))
}

/// Join a validated relative path onto `root`, then verify that the result stays
/// inside `root` even after symlinks are resolved.
///
/// `root` must already exist. Returns the canonical absolute path.
pub fn resolve_within(root: &Path, relative: &str) -> ApiResult<PathBuf> {
    let relative = normalize_relative_path(relative)?;
    let candidate = root.join(&relative);
    reject_symlinked_components(root, &relative)?;

    let canonical_root = root
        .canonicalize()
        .map_err(|_| ApiError::internal("Workspace root is unavailable"))?;
    let canonical = match candidate.canonicalize() {
        Ok(path) => path,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(ApiError::not_found("Not found"));
        }
        Err(_) => return Err(ApiError::internal("Path resolution failed")),
    };
    if !canonical.starts_with(&canonical_root) {
        return Err(ApiError::unprocessable("Path escapes workspace root"));
    }
    Ok(canonical)
}

/// Join a validated relative path onto `root` for a file that may not exist yet.
///
/// Same rules as [`resolve_within`] (no `..`, no absolute paths, no symlinked
/// components) but missing components are allowed, which is what write paths need.
pub fn join_within(root: &Path, relative: &str) -> ApiResult<PathBuf> {
    let relative = normalize_relative_path(relative)?;
    let mut current = root.to_path_buf();
    for part in relative.split('/') {
        current.push(part);
        if let Ok(meta) = std::fs::symlink_metadata(&current) {
            if meta.file_type().is_symlink() {
                return Err(ApiError::unprocessable("Symlinked paths are not allowed"));
            }
        }
    }
    Ok(current)
}

/// Reject any component of `relative` (including the final file) that is a symlink.
fn reject_symlinked_components(root: &Path, relative: &str) -> ApiResult<()> {
    let mut current = root.to_path_buf();
    for part in relative.split('/') {
        current.push(part);
        match std::fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(ApiError::unprocessable("Symlinked paths are not allowed"));
            }
            Ok(_) => {}
            Err(_) => return Err(ApiError::not_found("Not found")),
        }
    }
    Ok(())
}

/// `true` when `candidate` is lexically inside `root` (no filesystem access).
///
/// Both paths are compared component-wise with `.` segments dropped and `..`
/// segments resolved lexically; the candidate must not climb above `root`.
pub fn is_lexically_within(root: &Path, candidate: &Path) -> bool {
    let root_stem = lexical_stem(root);
    let candidate_stem = lexical_stem(candidate);
    candidate_stem.len() >= root_stem.len() && candidate_stem[..root_stem.len()] == root_stem[..]
}

/// The normalized `Normal` components of `path`; `None` when it is not purely relative/absolute.
fn lexical_stem(path: &Path) -> Vec<&std::ffi::OsStr> {
    let mut stack: Vec<&std::ffi::OsStr> = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => stack.push(part),
            Component::ParentDir => {
                stack.pop();
            }
            Component::CurDir => {}
            _ => {}
        }
    }
    stack
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_parts_reject_separators_and_dots() {
        assert_eq!(
            validate_path_part(" tenant-a ", "tenant_id").unwrap(),
            "tenant-a"
        );
        assert_eq!(validate_path_part("用户甲", "actor").unwrap(), "用户甲");
        for bad in ["", "  ", "..", ".", "a/b", "a\\b", "a.b", "a\nb", "a\0b"] {
            assert!(
                validate_path_part(bad, "tenant_id").is_err(),
                "should reject {bad:?}"
            );
        }
        assert!(validate_path_part(&"x".repeat(201), "tenant_id").is_err());
    }

    #[test]
    fn opaque_ids_allow_interior_dots_but_not_traversal() {
        assert_eq!(
            validate_opaque_id("conv.42", "conversation_id").unwrap(),
            "conv.42"
        );
        for bad in ["", "..", ".", ".hidden", "a/b", "a\\b", "a\nb"] {
            assert!(
                validate_opaque_id(bad, "conversation_id").is_err(),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn relative_paths_are_normalized_and_escapes_rejected() {
        assert_eq!(
            normalize_relative_path("/memory/2026-01-01.md").unwrap(),
            "memory/2026-01-01.md"
        );
        assert_eq!(
            normalize_relative_path("stm\\alice\\c1.md").unwrap(),
            "stm/alice/c1.md"
        );
        for bad in [
            "",
            "..",
            "../x.md",
            "memory/../../etc/passwd.md",
            "memory/./x.md",
            "/etc/passwd",
            "C:/x.md",
            "memory/x.txt",
            "memory//x.md",
        ] {
            assert!(
                normalize_relative_path(bad).is_err(),
                "should reject {bad:?}"
            );
        }
    }

    #[test]
    fn resolve_within_rejects_symlink_escape() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("memory")).unwrap();
        std::fs::write(root.join("memory/ok.md"), "x").unwrap();
        let outside = dir.path().parent().unwrap().join("outside.md");
        std::fs::write(&outside, "secret").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("memory/link.md")).unwrap();

        assert!(resolve_within(root, "memory/ok.md").is_ok());
        assert!(resolve_within(root, "memory/missing.md").is_err());
        #[cfg(unix)]
        assert!(resolve_within(root, "memory/link.md").is_err());
    }

    #[test]
    fn join_within_allows_missing_files_but_not_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::create_dir_all(root.join("memory")).unwrap();
        let joined = join_within(root, "memory/new.md").unwrap();
        assert!(joined.ends_with("memory/new.md"));
        assert!(join_within(root, "../escape.md").is_err());
        #[cfg(unix)]
        {
            let outside = root.parent().unwrap().join("outside.md");
            std::fs::write(&outside, "secret").unwrap();
            std::os::unix::fs::symlink(&outside, root.join("memory/link.md")).unwrap();
            assert!(join_within(root, "memory/link.md").is_err());
        }
    }

    #[test]
    fn lexical_containment() {
        assert!(is_lexically_within(Path::new("/a"), Path::new("/a/b/c.md")));
        assert!(!is_lexically_within(
            Path::new("/a"),
            Path::new("/a/../b.md")
        ));
    }
}
