//! Integration tests for the 60fps Graph Studio + Portal static frontend
//! (`static/index.html`, `static/app.js`, `static/graph_canvas.js`, `static/styles.css`)
//! served by `rust/byrag-rag/src/static_web.rs`.

mod common;

use axum::body::Body;
use axum::http::{header, Request, StatusCode};
use common::{Options, TestApp};
use http_body_util::BodyExt;
use tower::ServiceExt;

async fn get_response(app: &TestApp, uri: &str) -> (StatusCode, String, Vec<u8>) {
    let response = app
        .router
        .clone()
        .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
        .await
        .expect("router oneshot");
    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes()
        .to_vec();
    (status, content_type, bytes)
}

#[tokio::test]
async fn root_serves_new_canvas_console_without_auth() {
    let app = TestApp::start(Options::default()).await;
    let (status, ct, bytes) = get_response(&app, "/").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ct, "text/html; charset=utf-8");
    let html = String::from_utf8(bytes).expect("utf-8 html");

    assert!(html.contains("<html lang=\"zh-CN\" data-theme=\"dark\">"), "{html:.200}");
    assert!(html.contains("BY_RAG_V2"));
    assert!(html.contains("id=\"kg-canvas-host\""), "index.html must provide canvas host container");
    assert!(html.contains("href=\"/static/styles.css\""), "index.html must load /static/styles.css");

    let graph_script = html.find("<script src=\"/static/graph_canvas.js\"></script>");
    let app_script = html.find("<script src=\"/static/app.js\"></script>");
    assert!(graph_script.is_some(), "index.html must load /static/graph_canvas.js");
    assert!(app_script.is_some(), "index.html must load /static/app.js");
    assert!(
        graph_script < app_script,
        "graph_canvas.js must load before app.js so KnowledgeGraphCanvas is defined"
    );
}

#[tokio::test]
async fn static_assets_are_served_publicly_with_correct_content_types() {
    let app = TestApp::start(Options::default()).await;

    let cases: [(&str, &str, &str); 4] = [
        ("/static/app.js", "application/javascript; charset=utf-8", "submitStreamingQuery"),
        (
            "/static/graph_canvas.js",
            "application/javascript; charset=utf-8",
            "window.KnowledgeGraphCanvas = KnowledgeGraphCanvas;",
        ),
        ("/static/styles.css", "text/css; charset=utf-8", "--bg:"),
        ("/static/index.html", "text/html; charset=utf-8", "/static/graph_canvas.js"),
    ];

    for (uri, expected_ct, marker) in cases {
        // Explicitly verify no Authorization header is needed.
        let response = app
            .router
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{uri}");
        let ct = response
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert_eq!(ct, expected_ct, "{uri} content-type");
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains(marker), "{uri} missing marker {marker:?}");
        assert!(!text.contains("computeForceLayout"), "{uri} must not contain old SVG layout");
    }

    // `app.js` instantiates `window.KnowledgeGraphCanvas` and passes entities/relations.
    let (_, _, app_bytes) = get_response(&app, "/static/app.js").await;
    let app_js = String::from_utf8_lossy(&app_bytes);
    assert!(app_js.contains("new window.KnowledgeGraphCanvas("));
    assert!(app_js.contains("kg.setData(data.entities || [], data.relations || []"));
    assert!(app_js.contains("function safeColor("));

    let (_, _, canvas_bytes) = get_response(&app, "/static/graph_canvas.js").await;
    let canvas_js = String::from_utf8_lossy(&canvas_bytes);
    assert!(canvas_js.contains("setData(entities, relations, options = {})"));
    assert!(canvas_js.contains("function safeColor("));

    // `graph_canvas.js` stays under the 4 MiB cacheable cap and matches static/graph_canvas.js on disk.
    assert!((canvas_bytes.len() as u64) < 4 * 1024 * 1024);
    let disk_bytes = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../static/graph_canvas.js")).unwrap();
    assert_eq!(canvas_bytes, disk_bytes, "served graph_canvas.js must match static/graph_canvas.js");
}

#[tokio::test]
async fn static_traversal_and_non_frontend_files_are_rejected() {
    let app = TestApp::start(Options::default()).await;

    for bad in [
        "/static/",
        "/static/missing.js",
        "/static/graph_canvas.js.map",
        "/static/graph_canvas.js%00.txt",
        "/static/.env",
        "/static/.git/config",
        "/static/auth.py",
        "/static/api.py",
        "/static/Cargo.toml",
        "/static/../Cargo.toml",
        "/static/../../Cargo.toml",
        "/static/..%2f..%2fCargo.toml",
        "/static/%2e%2e/%2e%2e/Cargo.toml",
        "/static/%2e%2e%2fgraph_canvas.js",
        "/static/sub/../../graph_canvas.js",
        "/static/%5c..%5cCargo.toml",
        "/static/..\\Cargo.toml",
        "/static/APP.PY",
    ] {
        let (status, _, _) = get_response(&app, bad).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{bad} must return 404");
    }

    // POST/PUT/DELETE are not allowed on static asset routes.
    for method in ["POST", "PUT", "DELETE"] {
        let req = Request::builder()
            .method(method)
            .uri("/static/graph_canvas.js")
            .body(Body::empty())
            .unwrap();
        let resp = app.router.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED, "{method} /static/graph_canvas.js");
    }
}
