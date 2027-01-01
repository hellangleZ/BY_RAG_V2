//! Static web console serving (`serve_web_console` and `StaticFiles` in `api.py`).
//!
//! Public routes (`GET /` and `GET /static/{*path}`), with path-traversal and
//! symlink-escape protection.

use std::path::{Path, PathBuf};

use axum::extract::Path as AxumPath;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};

const FALLBACK_TEXT: &str = "BY_RAG_V2 API is running. Visit /docs for OpenAPI documentation.";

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
    static_dir_candidates()
        .into_iter()
        .find(|candidate| candidate.is_dir())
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

/// Serve the web console `index.html` (`GET /`).
pub async fn serve_index() -> Response {
    let html = resolve_static_dir().and_then(|dir| std::fs::read(dir.join("index.html")).ok());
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
    if !is_safe_relative_path(&path) {
        return not_found();
    }
    let relative = Path::new(&path);
    let Some(content_type) = content_type_for(relative) else {
        return not_found();
    };
    let Some(root) = resolve_static_dir() else {
        return not_found();
    };
    let Ok(canonical_root) = root.canonicalize() else {
        return not_found();
    };
    let Ok(canonical_file) = canonical_root.join(relative).canonicalize() else {
        return not_found();
    };
    if !canonical_file.starts_with(&canonical_root) || !canonical_file.is_file() {
        return not_found();
    }
    let Ok(bytes) = std::fs::read(&canonical_file) else {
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
}
