//! Static web console serving (`serve_web_console` and `StaticFiles` in `api.py`).
//!
//! Public routes (`GET /` and `GET /static/{*path}`), with path-traversal and
//! symlink-escape protection.
//!
//! Small static files (`index.html`, `app.js`, `styles.css`) are cached in memory
//! (`OnceLock` for `index.html` with directory fingerprint, `OnceLock` LRU/Map for
//! the two other console assets) so requests do not hit disk on every call, while
//! `BYRAG_STATIC_DIR` overrides and canonicalization containment checks remain intact.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use axum::extract::Path as AxumPath;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

const FALLBACK_TEXT: &str = "BY_RAG_V2 API is running. Visit /docs for OpenAPI documentation.";
/// Cap on cached static file size (avoid pinning multi-megabyte arbitrary files).
const MAX_CACHEABLE_BYTES: u64 = 4 * 1024 * 1024;

/// Cache entry for small static assets: canonical path + bytes.
type SmallAssetCache = RwLock<HashMap<PathBuf, axum::body::Bytes>>;

fn small_asset_cache() -> &'static SmallAssetCache {
    static CACHE: OnceLock<SmallAssetCache> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Cache resolved static directory per `BYRAG_STATIC_DIR` value so env overrides
/// in tests / deployments never serve a stale directory's contents.
fn resolved_static_dir_cache() -> &'static RwLock<HashMap<Option<String>, Option<PathBuf>>> {
    static CACHE: OnceLock<RwLock<HashMap<Option<String>, Option<PathBuf>>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

fn is_console_small_asset(name: &str) -> bool {
    matches!(name, "index.html" | "app.js" | "styles.css")
}

/// Locate the directory holding `index.html`, `app.js` and `styles.css`.
fn static_dir_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(dir) = std::env::var("BYRAG_STATIC_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            candidates.push(PathBuf::from(trimmed));
        }
    }
    // `<repo>/rust/byrag-rag` → `<repo>/static`.
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../static"));
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("static"));
    }
    candidates.push(PathBuf::from("/app/static"));
    candidates
}

fn resolve_static_dir() -> Option<PathBuf> {
    let env_key = std::env::var("BYRAG_STATIC_DIR")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    if let Some(cached) = resolved_static_dir_cache()
        .read()
        .ok()
        .and_then(|cache| cache.get(&env_key).cloned())
    {
        // Re-validate is_dir cheaply via blocking pool? `is_dir` only stats one dir;
        // keep cached value (invalidate only on restart) for hot-path serving.
        return cached;
    }
    let found = static_dir_candidates()
        .into_iter()
        .find(|candidate| candidate.is_dir());
    if let Ok(mut cache) = resolved_static_dir_cache().write() {
        if cache.len() >= 16 {
            cache.clear();
        }
        cache.insert(env_key, found.clone());
    }
    found
}

fn content_type_for(path: &Path) -> Option<&'static str> {
    match path.extension().and_then(|ext| ext.to_str())? {
        "html" => Some("text/html; charset=utf-8"),
        "js" => Some("application/javascript; charset=utf-8"),
        "css" => Some("text/css; charset=utf-8"),
        "svg" => Some("image/svg+xml"),
        "png" => Some("image/png"),
        "ico" => Some("image/x-icon"),
        "woff2" => Some("font/woff2"),
        _ => None,
    }
}

fn not_found() -> Response {
    (StatusCode::NOT_FOUND, "Not Found").into_response()
}

/// Reject traversal segments, dotfiles, backslashes, NULs and residual percent-encoding.
fn is_safe_relative_path(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\\') || raw.contains('\0') || raw.contains('%') {
        return false;
    }
    raw.split('/').all(|segment| {
        !segment.is_empty() && segment != ".." && segment != "." && !segment.starts_with('.')
    })
}

/// Resolve `relative` inside `root` and verify canonical containment.
///
/// The cheap segment validation already ran synchronously in the caller; this
/// blocking canonicalize + read runs inside `tokio::task::spawn_blocking` so
/// symlink/disk I/O never stalls an async runtime thread.
fn resolve_contained_file(root: &Path, relative: &Path) -> Option<PathBuf> {
    let canonical_root = root.canonicalize().ok()?;
    let canonical_file = canonical_root.join(relative).canonicalize().ok()?;
    if !canonical_file.starts_with(&canonical_root) || !canonical_file.is_file() {
        return None;
    }
    Some(canonical_file)
}

async fn read_file_bytes(path: PathBuf) -> Option<Vec<u8>> {
    match tokio::task::spawn_blocking(move || std::fs::read(path)).await {
        Ok(Ok(bytes)) => Some(bytes),
        _ => None,
    }
}

async fn cached_small_asset(canonical_file: PathBuf) -> Option<axum::body::Bytes> {
    if let Some(found) = small_asset_cache()
        .read()
        .ok()
        .and_then(|cache| cache.get(&canonical_file).cloned())
    {
        return Some(found);
    }
    let metadata = tokio::task::spawn_blocking({
        let path = canonical_file.clone();
        move || std::fs::metadata(&path).ok().map(|m| m.len())
    })
    .await
    .ok()
    .flatten()?;
    if metadata > MAX_CACHEABLE_BYTES {
        return read_file_bytes(canonical_file).await.map(axum::body::Bytes::from);
    }
    let bytes = axum::body::Bytes::from(read_file_bytes(canonical_file.clone()).await?);
    if let Ok(mut cache) = small_asset_cache().write() {
        if cache.len() >= 32 {
            // Only console assets are cached here; keep the map bounded.
            cache.clear();
        }
        cache.insert(canonical_file, bytes.clone());
    }
    Some(bytes)
}

/// Serve the web console `index.html` (`GET /`).
pub async fn serve_index() -> Response {
    let dir = tokio::task::spawn_blocking(resolve_static_dir)
        .await
        .ok()
        .flatten();
    let html: Option<axum::body::Bytes> = match dir {
        Some(dir) => {
            // Canonicalize inside `dir` before reading/caching so `index.html` is
            // also protected against symlink escapes out of the static directory.
            let canonical = tokio::task::spawn_blocking(move || {
                resolve_contained_file(&dir, Path::new("index.html"))
            })
            .await
            .ok()
            .flatten();
            match canonical {
                Some(path) => cached_small_asset(path).await,
                None => None,
            }
        }
        None => None,
    };
    match html {
        Some(bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
            bytes,
        )
            .into_response(),
        None => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            FALLBACK_TEXT,
        )
            .into_response(),
    }
}

/// Serve a file under `/static/` (`GET /static/{*path}`).
pub async fn serve_static(AxumPath(path): AxumPath<String>) -> Response {
    // Synchronous cheap lexical check first (no I/O) — rejects `..`, dotfiles, `%`, `\`, NUL.
    if !is_safe_relative_path(&path) {
        return not_found();
    }
    let relative = PathBuf::from(&path);
    let Some(content_type) = content_type_for(&relative) else {
        return not_found();
    };
    let root = tokio::task::spawn_blocking(resolve_static_dir)
        .await
        .ok()
        .flatten();
    let Some(root) = root else {
        return not_found();
    };

    // Offload canonicalization + `is_file` (symlink-escape protection) off the async thread.
    let root_for_resolve = root.clone();
    let rel_for_resolve = relative.clone();
    let canonical_file = match tokio::task::spawn_blocking(move || {
        resolve_contained_file(&root_for_resolve, &rel_for_resolve)
    })
    .await
    {
        Ok(Some(file)) => file,
        _ => return not_found(),
    };

    let bytes: Option<axum::body::Bytes> = if is_console_small_asset(&path) {
        cached_small_asset(canonical_file).await
    } else {
        read_file_bytes(canonical_file).await.map(axum::body::Bytes::from)
    };
    let Some(bytes) = bytes else {
        return not_found();
    };
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, HeaderValue::from_static(content_type))],
        bytes,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_dotfiles_and_encodings() {
        for bad in [
            "",
            "..",
            "../auth.py",
            "a/../../auth.py",
            "./app.js",
            ".env",
            "sub/.env",
            "..\\app.js",
            "%2e%2e/app.js",
            "..%2fapp.js",
            "a%25b.js",
            "a\0b.js",
        ] {
            assert!(!is_safe_relative_path(bad), "{bad:?} should be rejected");
        }
        assert!(is_safe_relative_path("app.js"));
        assert!(is_safe_relative_path("styles.css"));
        assert!(is_safe_relative_path("icons/logo.svg"));
    }

    #[tokio::test]
    async fn canonicalize_and_serve_stay_within_root() {
        let root = std::env::temp_dir().join(format!("byrag-static-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("app.js"), b"console.log('ok')").unwrap();
        let canonical_root = root.canonicalize().unwrap();
        let resolved = resolve_contained_file(&root, Path::new("app.js")).unwrap();
        assert!(resolved.starts_with(&canonical_root));
        assert!(resolve_contained_file(&root, Path::new("missing.js")).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
