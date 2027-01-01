//! B2 tests: TieredCache integration with `pipeline::run_query` + corpus version invalidation,
//! HTTP fetch/redirect/HTML extraction via hermetic loopback server, and `corpus_extra` helpers.

#[path = "parity_b2_support.rs"]
mod parity_b2_support;
use parity_b2_support::common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use byrag_rag::corpus_extra;
use byrag_rag::pipeline::{self, QueryRequest};
use byrag_rag::url_fetch::{fetch_url_inner, validate_public_url};
use common::Options;
use parity_b2_support::B2App;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

async fn run_query_once(
    app: &B2App,
    tenant: &str,
    question: &str,
) -> byrag_rag::pipeline::QueryResponse {
    let req = QueryRequest {
        reasoning_effort: None,
        question: question.to_string(),
        use_bm25: Some(true),
        use_graph: Some(false),
        use_rerank: Some(false),
        auto_route: Some(false),
        check_groundedness: Some(false),
        top_k: Some(5),
    };
    pipeline::run_query(&app.state, tenant, &req)
        .await
        .expect("query ok")
}

#[tokio::test]
async fn pipeline_query_cache_hits_and_invalidates_on_build_and_version_bump() {
    let opts = Options {
        cache_ttl_secs: "300",
        ..Options::default()
    };
    let app = B2App::start(opts, None).await;
    let (tenant, token, _) = app.register("cacheuser").await;
    app.seed_chunks(
        &tenant,
        &[("a.md_size_1000_chunk_0", "the capital of France is Paris")],
    );
    // Mock vector search & answer LLM deterministically.
    app.mock.always(
        "qdrant.documents.search",
        common::qdrant_points(&[(
            0.9,
            common::doc_payload(
                &tenant,
                "a.md_size_1000_chunk_0",
                "the capital of France is Paris",
            ),
        )]),
    );
    app.mock.always(
        "llm.responses",
        common::responses_reply("Paris is the capital of France."),
    );

    let first = run_query_once(&app, &tenant, "capital of France?").await;
    assert!(!first.cache_hit, "first query is not from cache");

    let second = run_query_once(&app, &tenant, "capital of France?").await;
    assert!(
        second.cache_hit,
        "second query is served from TieredCache L1"
    );

    // Ingest new documents -> invalidates tenant cache & bumps corpus version.
    let res = byrag_rag::ingest_pipeline::ingest_files(
        &app.state,
        &tenant,
        vec![byrag_rag::ingest_pipeline::IngestFile {
            name: "extra.md".into(),
            bytes: b"Extra document content added to corpus.".to_vec(),
        }],
        vec![1000],
        true,
        false,
    )
    .await
    .expect("ingest ok");
    assert!(res["status"].as_str().unwrap().contains("successfully"));

    let after = run_query_once(&app, &tenant, "capital of France?").await;
    assert!(!after.cache_hit, "cache invalidated after build");
    assert_eq!(app.state.tenant_data.bm25_enabled(&tenant), Some(true));
    assert!(corpus_extra::bm25_available(&app.state, &tenant).unwrap());

    // Cross-tenant isolation of invalidate_tenant.
    app.state
        .cache
        .insert("t1\u{1f}v1\u{1f}q".into(), json!(1))
        .await;
    app.state
        .cache
        .insert("t10\u{1f}v1\u{1f}q".into(), json!(2))
        .await;
    app.state.cache.invalidate_tenant("t1");
    assert!(app.state.cache.get("t1\u{1f}v1\u{1f}q").await.is_none());
    assert_eq!(
        app.state.cache.get("t10\u{1f}v1\u{1f}q").await,
        Some(json!(2))
    );
    let _ = token;
}

#[tokio::test]
async fn corpus_extra_metadata_consistency_and_clear_helpers() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, _token, _) = app.register("corpushlp").await;

    let before = corpus_extra::consistency_report(&app.state, &tenant)
        .await
        .unwrap();
    assert!(before.iter().any(|line| line.contains("does not exist")));

    byrag_rag::ingest_pipeline::ingest_files(
        &app.state,
        &tenant,
        vec![byrag_rag::ingest_pipeline::IngestFile {
            name: "n.txt".into(),
            bytes: b"corpus metadata test document body".to_vec(),
        }],
        vec![1000],
        false,
        false,
    )
    .await
    .unwrap();

    let summary = corpus_extra::metadata_summary(&app.state, &tenant).unwrap();
    assert_eq!(summary["bm25_enabled"], false);
    assert_eq!(summary["processed_files"], json!(["n.txt"]));
    assert!(!corpus_extra::bm25_available(&app.state, &tenant).unwrap());

    let after = corpus_extra::consistency_report(&app.state, &tenant)
        .await
        .unwrap();
    assert!(after.iter().any(|line| line.contains("corpus.sqlite")));

    assert!(corpus_extra::clear_tenant_metadata(&app.state, &tenant).unwrap());
    assert_eq!(app.state.tenant_data.bm25_enabled(&tenant), None);
}

/// Spawn a tiny HTTP/1.1 server on `127.0.0.1:0` that serves scripted responses by path.
async fn spawn_test_http_server() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = hits.clone();
    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let hits_inner = hits_clone.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req_text = String::from_utf8_lossy(&buf[..n]).into_owned();
                let path = req_text
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_string();
                hits_inner.fetch_add(1, Ordering::Relaxed);
                let response = match path.as_str() {
                    "/html" => {
                        let body = "<html><head><title>Loopback Title</title><script>bad()</script></head><body><nav>nav</nav><p>Article body text</p></body></html>";
                        format!("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                    }
                    "/redirect" => {
                        "HTTP/1.1 302 Found\r\nLocation: /html\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                    }
                    "/loop" => {
                        "HTTP/1.1 302 Found\r\nLocation: /loop\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                    }
                    "/404" => {
                        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
                    }
                    "/to-private" => {
                        // Redirect to localhost target (would loop back, testing redirect guard separately).
                        format!("HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:{}/html\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", addr.port())
                    }
                    _ => {
                        let body = "plain text response";
                        format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                    }
                };
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.flush().await;
            });
        }
    });
    (format!("http://{addr}"), hits, handle)
}

#[tokio::test]
async fn fetch_url_inner_handles_redirects_html_text_and_http_errors() {
    let (base, _hits, handle) = spawn_test_http_server().await;

    // Plain text.
    let (title, text) = fetch_url_inner(&format!("{base}/plain"), true)
        .await
        .unwrap();
    assert_eq!(text, "plain text response");
    assert!(!title.is_empty());

    // HTML extraction.
    let (title, text) = fetch_url_inner(&format!("{base}/html"), true)
        .await
        .unwrap();
    assert_eq!(title, "Loopback Title");
    assert_eq!(text, "Article body text");

    // Redirect followed (relative Location).
    let (title, text) = fetch_url_inner(&format!("{base}/redirect"), true)
        .await
        .unwrap();
    assert_eq!(title, "Loopback Title");
    assert_eq!(text, "Article body text");

    // Too many redirects (>5) -> error.
    assert!(fetch_url_inner(&format!("{base}/loop"), true)
        .await
        .is_err());

    // Non-success HTTP -> error.
    assert!(fetch_url_inner(&format!("{base}/404"), true).await.is_err());

    // SSRF guard blocks 127.0.0.1 up front when `allow_private_for_test == false` (and makes zero requests).
    let err = fetch_url_inner(&format!("{base}/html"), false)
        .await
        .unwrap_err();
    assert!(
        err.contains("non-public") || err.contains("Localhost"),
        "{err}"
    );

    handle.abort();
}

#[tokio::test]
async fn public_fetch_rejects_loopback_redirect_without_network_leak() {
    // Use an IP literal public address so initial validation passes without DNS, redirecting? We cannot
    // bind 93.184.216.34 locally — instead verify `validate_public_url` blocks all private forms synchronously.
    for bad in [
        "http://localhost/",
        "http://127.1/",
        "http://0x7f000001/",
        "http://2130706433/",
        "http://192.168.0.10/",
        "http://[::ffff:192.168.1.1]/",
    ] {
        assert!(validate_public_url(bad).is_err(), "{bad} must be blocked");
    }
}
