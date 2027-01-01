//! Markdown storage for one workspace: append / atomic overwrite / compaction.
//!
//! Invariants:
//!
//! * every entry starts with an `<!-- am:entry {json} -->` header line, so
//!   `path:line` stays traceable;
//! * appends never re-read the file (line numbers come from the index's
//!   `file_state` cache and are verified against the file size);
//! * overwrites and compactions write a temp file and `rename` it into place.

use std::io::Write;
use std::path::{Path, PathBuf};

use byrag_types::{format_entry, iter_entries, ApiError, ApiResult};

/// Result of appending one entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Appended {
    /// 1-based line of the header line that was appended.
    pub line_start: u64,
    /// New total line count of the file.
    pub line_count: u64,
    /// New file size in bytes.
    pub byte_len: u64,
}

/// Cached size of a file, used to skip re-reading it on append.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileState {
    /// Number of lines in the file.
    pub line_count: u64,
    /// Size of the file in bytes.
    pub byte_len: u64,
}

/// What an append did to the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppendOutcome {
    /// The cached line/byte counts matched the file, so it was appended to
    /// without being read.
    Appended(Appended),
    /// The cache was unknown or stale, so the file was read once and the
    /// `Appended` value was derived from disk. Callers must re-index this file.
    Resynced(Appended),
}

impl AppendOutcome {
    /// The append result regardless of how it was derived.
    pub fn appended(&self) -> &Appended {
        match self {
            AppendOutcome::Appended(appended) | AppendOutcome::Resynced(appended) => appended,
        }
    }

    /// `true` when the file was read and the index must be rebuilt from it.
    pub fn needs_resync(&self) -> bool {
        matches!(self, AppendOutcome::Resynced(_))
    }
}

/// Append `text` to `path` (creating it and its parents) in a single write call.
///
/// `known` is the cached line/byte count of the file. It is trusted only when its
/// byte length still matches the file on disk; otherwise (or when unknown) the
/// file is read once to establish the starting line, so a stale cache can never
/// produce a wrong `line_start`. A file that does not end with a newline (only
/// possible after an external edit) gets one first, so the entry header can never
/// be glued onto a partial line.
pub fn append_entry(path: &Path, text: &str, known: Option<FileState>) -> ApiResult<AppendOutcome> {
    let entry = if text.ends_with('\n') {
        text.to_string()
    } else {
        format!("{text}\n")
    };

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(storage_error)?;
    }

    let existing_len = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    let (line_start, needs_newline, from_cache) = match known {
        Some(state) if state.byte_len == existing_len && existing_len > 0 => {
            (state.line_count + 1, false, true)
        }
        _ => {
            let scan = scan_file(path)?;
            (scan.next_line, scan.needs_newline, false)
        }
    };

    let mut payload = String::with_capacity(entry.len() + 1);
    if needs_newline {
        payload.push('\n');
    }
    payload.push_str(&entry);

    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(storage_error)?;
    file.write_all(payload.as_bytes()).map_err(storage_error)?;
    file.flush().map_err(storage_error)?;

    let entry_lines = byrag_types::count_lines(&entry) as u64;
    let appended = Appended {
        line_start,
        line_count: line_start + entry_lines - 1,
        byte_len: existing_len + payload.len() as u64,
    };
    Ok(if from_cache {
        AppendOutcome::Appended(appended)
    } else {
        AppendOutcome::Resynced(appended)
    })
}

/// Where the next appended line starts, and whether a newline must be written first.
struct Scan {
    next_line: u64,
    needs_newline: bool,
}

/// Read `path` once to find the line the next append starts on.
fn scan_file(path: &Path) -> ApiResult<Scan> {
    match std::fs::read(path) {
        Ok(bytes) if bytes.is_empty() => Ok(Scan {
            next_line: 1,
            needs_newline: false,
        }),
        Ok(bytes) => {
            let newlines = bytes.iter().filter(|byte| **byte == b'\n').count() as u64;
            if bytes.last() == Some(&b'\n') {
                Ok(Scan {
                    next_line: newlines + 1,
                    needs_newline: false,
                })
            } else {
                // The last line is partial: terminate it, then start on the next line.
                Ok(Scan {
                    next_line: newlines + 2,
                    needs_newline: true,
                })
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Scan {
            next_line: 1,
            needs_newline: false,
        }),
        Err(error) => Err(storage_error(error)),
    }
}

/// Atomically replace `path` with `text` (temp file + rename).
pub fn write_atomic(path: &Path, text: &str) -> ApiResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(storage_error)?;
    }
    let temp = temp_sibling(path);
    {
        let mut file = std::fs::File::create(&temp).map_err(storage_error)?;
        file.write_all(text.as_bytes()).map_err(storage_error)?;
        file.flush().map_err(storage_error)?;
    }
    std::fs::rename(&temp, path).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        storage_error(error)
    })
}

/// Remove every entry of `path` whose `id` is in `ids` and return the removed
/// ids plus the remaining text.
///
/// The file is read once and, when something was removed, rewritten atomically.
/// The returned text is the file's content afterwards (`Some("")` when the file
/// was deleted because nothing was left, `None` when the file does not exist), so
/// callers can re-index without reading it again.
pub fn compact_entries(path: &Path, ids: &[String]) -> ApiResult<(Vec<String>, Option<String>)> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok((Vec::new(), None));
        }
        Err(error) => return Err(storage_error(error)),
    };

    let mut removed = Vec::new();
    let mut kept = String::with_capacity(text.len());
    for entry in iter_entries(&text) {
        let entry_id = entry
            .metadata
            .get("id")
            .and_then(|value| value.as_str())
            .unwrap_or_default();
        if ids.iter().any(|id| id == entry_id) {
            removed.push(entry_id.to_string());
            continue;
        }
        kept.push_str(&format_entry(&entry.metadata, &entry.content));
    }

    if removed.is_empty() {
        return Ok((Vec::new(), Some(text)));
    }
    if kept.is_empty() {
        std::fs::remove_file(path).map_err(storage_error)?;
        return Ok((removed, Some(String::new())));
    }
    write_atomic(path, &kept)?;
    Ok((removed, Some(kept)))
}

/// Read a file, mapping "not found" to `404`.
pub fn read_text(path: &Path) -> ApiResult<String> {
    std::fs::read_to_string(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            ApiError::not_found("Not found")
        } else {
            storage_error(error)
        }
    })
}

fn temp_sibling(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp.{}", uuid::Uuid::new_v4().simple()));
    path.with_file_name(name)
}

fn storage_error(error: std::io::Error) -> ApiError {
    match error.kind() {
        std::io::ErrorKind::NotFound => ApiError::not_found("Not found"),
        std::io::ErrorKind::PermissionDenied => ApiError::forbidden("Permission denied"),
        _ => {
            tracing::error!(error = %error, "storage I/O failure");
            ApiError::internal("Storage I/O error")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta(id: &str) -> byrag_types::Metadata {
        let mut map = byrag_types::Metadata::new();
        map.insert("id".into(), json!(id));
        map.insert("created_at".into(), json!("2026-01-01T00:00:00+00:00"));
        map
    }

    #[test]
    fn append_reports_starting_line_and_running_totals() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested/memory/x.md");

        let first = append_entry(&path, &format_entry(&meta("a"), "one"), None).unwrap();
        assert!(first.needs_resync());
        let first = first.appended();
        assert_eq!(first.line_start, 1);
        assert_eq!(first.line_count, 2);

        let cached = FileState {
            line_count: first.line_count,
            byte_len: first.byte_len,
        };
        let second = append_entry(&path, &format_entry(&meta("b"), "two"), Some(cached)).unwrap();
        assert!(
            !second.needs_resync(),
            "cached append must not read the file"
        );
        let second = second.appended();
        assert_eq!(second.line_start, 3);
        assert_eq!(second.line_count, 4);
        assert!(second.byte_len > first.byte_len);

        let text = std::fs::read_to_string(&path).unwrap();
        let entries = iter_entries(&text);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1].start_line, 3);
        assert_eq!(entries[1].content, "two");
    }

    #[test]
    fn append_without_cache_reads_the_file_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.md");
        append_entry(&path, &format_entry(&meta("a"), "one\ntwo"), None).unwrap();
        let appended = append_entry(&path, &format_entry(&meta("b"), "three"), None).unwrap();
        assert!(appended.needs_resync());
        assert_eq!(appended.appended().line_start, 4);
    }

    #[test]
    fn append_terminates_a_partial_last_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.md");
        std::fs::write(&path, "a\nb").unwrap();

        let outcome = append_entry(&path, &format_entry(&meta("id"), "body"), None).unwrap();
        assert!(outcome.needs_resync());
        assert_eq!(outcome.appended().line_start, 3);
        assert_eq!(outcome.appended().line_count, 4);

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("a\nb\n<!-- am:entry "));
        let entries = iter_entries(&text);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].start_line, 3);
    }

    #[test]
    fn stale_cache_is_ignored_when_the_file_size_changed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.md");
        append_entry(&path, &format_entry(&meta("a"), "one"), None).unwrap();
        let stale = FileState {
            line_count: 99,
            byte_len: 3,
        };
        let appended = append_entry(&path, &format_entry(&meta("b"), "two"), Some(stale)).unwrap();
        assert!(appended.needs_resync());
        assert_eq!(appended.appended().line_start, 3);
    }

    #[test]
    fn write_atomic_replaces_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.md");
        write_atomic(&path, "first").unwrap();
        write_atomic(&path, "second").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "second");
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn compact_removes_only_the_requested_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.md");
        let mut text = format_entry(&meta("a"), "one");
        text.push_str(&format_entry(&meta("b"), "two"));
        text.push_str(&format_entry(&meta("c"), "three"));
        write_atomic(&path, &text).unwrap();

        let (removed, remaining) = compact_entries(&path, &["b".to_string()]).unwrap();
        assert_eq!(removed, vec!["b".to_string()]);
        let remaining = remaining.unwrap();
        let entries = iter_entries(&remaining);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].content, "one");
        assert_eq!(entries[1].content, "three");
        assert_eq!(entries[1].start_line, 3);
    }

    #[test]
    fn compact_of_last_entry_removes_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("x.md");
        write_atomic(&path, &format_entry(&meta("a"), "one")).unwrap();
        let (removed, remaining) = compact_entries(&path, &["a".to_string()]).unwrap();
        assert_eq!(removed.len(), 1);
        assert_eq!(remaining, Some(String::new()));
        assert!(!path.exists());
    }

    #[test]
    fn compact_of_missing_file_is_a_no_op() {
        let dir = tempfile::tempdir().unwrap();
        let (removed, remaining) =
            compact_entries(&dir.path().join("x.md"), &["a".into()]).unwrap();
        assert!(removed.is_empty());
        assert!(remaining.is_none());
    }

    #[test]
    fn read_text_maps_missing_file_to_404() {
        let dir = tempfile::tempdir().unwrap();
        let error = read_text(&dir.path().join("missing.md")).unwrap_err();
        assert_eq!(error.code, 404);
    }
}
