//! Integration tests for full Python `/graph/*` + ontology parity.
//!
//! Users are registered directly through `AuthStore` so these tests exercise the
//! graph surface independently of any sibling worker's auth HTTP module.

#![allow(dead_code)]

mod common;

use std::io::{Cursor, Write};

use axum::http::StatusCode;
use byrag_rag::graph::dedup::compute_entity_similarity;
use byrag_rag::ontology::{get_preset_ontology, Ontology};
use common::{decision_reply, neo4j_results, responses_reply, Options, Reply, TestApp};
use lopdf::{dictionary, Document, Object, Stream};
use serde_json::{json, Value};
use zip::write::SimpleFileOptions;

async fn user_token(app: &TestApp, username: &str) -> (String, String) {
    let user = app
        .state
        .auth
        .register(username, "Passw0rd", Some("Parity Tenant"))
        .expect("register user");
    let token = app
        .state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .expect("issue token");
    (user.tenant_id, token)
}

fn cypher_statements(app: &TestApp) -> Vec<(String, Value)> {
    app.mock
        .all_requests()
        .into_iter()
        .filter(|request| request.path.ends_with("/tx/commit"))
        .flat_map(|request| {
            request.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .map(|stmt| {
                    (
                        stmt["statement"].as_str().unwrap_or_default().to_string(),
                        stmt["parameters"].clone(),
                    )
                })
        })
        .collect()
}

fn find_statement<'a>(stmts: &'a [(String, Value)], needle: &str) -> Option<&'a (String, Value)> {
    stmts.iter().find(|(cypher, _)| cypher.contains(needle))
}

fn multipart_bytes(boundary: &str, fields: &[(&str, Option<&str>, &[u8])]) -> (Vec<u8>, String) {
    let mut body = Vec::new();
    for (name, filename, content) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        match filename {
            Some(fname) => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\nContent-Type: application/octet-stream\r\n\r\n")
                    .as_bytes(),
            ),
            None => body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            ),
        }
        body.extend_from_slice(content);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

fn build_pdf(pages: &[&str]) -> Vec<u8> {
    let mut doc = Document::with_version("1.5");
    let pages_id = doc.new_object_id();
    let font_id = doc.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let mut page_ids = Vec::new();
    for text in pages {
        let content = format!("BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n");
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.into_bytes()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
            "Contents" => content_id,
            "Resources" => dictionary! { "Font" => dictionary! { "F1" => font_id } },
        });
        page_ids.push(page_id);
    }
    let kids: Vec<Object> = page_ids.iter().map(|id| (*id).into()).collect();
    doc.set_object(
        pages_id,
        dictionary! {
            "Type" => "Pages",
            "Kids" => kids,
            "Count" => page_ids.len() as i64,
        },
    );
    let catalog_id = doc.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    doc.trailer.set("Root", catalog_id);
    let mut buffer = Vec::new();
    doc.save_to(&mut buffer).expect("save pdf");
    buffer
}

fn build_docx() -> Vec<u8> {
    let xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>第一章 系统架构总览</w:t></w:r></w:p>
    <w:p><w:r><w:t>BY_RAG_V2 支持混合检索与本体知识图谱。</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>模块</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>职责</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;
    let mut zip_writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default();
    zip_writer
        .start_file("[Content_Types].xml", options)
        .unwrap();
    zip_writer
        .write_all(b"<?xml version=\"1.0\"?><Types/>")
        .unwrap();
    zip_writer.start_file("word/document.xml", options).unwrap();
    zip_writer.write_all(xml.as_bytes()).unwrap();
    zip_writer.finish().unwrap().into_inner()
}

// --- Ontology HTTP endpoints ---------------------------------------------------

#[tokio::test]
async fn ontology_get_default_put_validation_and_tenant_isolation() {
    let app = TestApp::start(Options::default()).await;
    let (tenant_a, token_a) = user_token(&app, "user_alpha").await;
    let (_tenant_b, token_b) = user_token(&app, "user_beta").await;

    let (status, ont) = app.get("/graph/ontology", Some(&token_a)).await;
    assert_eq!(status, StatusCode::OK, "{ont}");
    assert_eq!(ont["name"], "general");
    assert_eq!(ont["version"], "2.0");
    assert_eq!(ont["strict_mode"], false);
    assert_eq!(ont["entity_types"].as_array().unwrap().len(), 7);
    assert_eq!(ont["relation_types"].as_array().unwrap().len(), 10);

    // Invalid ontology bodies -> 422.
    for bad in [
        json!({"name": "bad", "entity_types": [], "relation_types": []}),
        json!({"name": "bad", "entity_types": [{"name": "X"}]}),
        json!({"entity_types": [{"name": "  "}], "relation_types": [{"name": "R"}]}),
        json!({"entity_types": [{"name": "X"}], "relation_types": [{"name": ""}]}),
        json!([1, 2, 3]),
    ] {
        let (status, _) = app
            .send("PUT", "/graph/ontology", Some(&token_a), Some(bad.clone()))
            .await
            .pipe_json();
        assert_eq!(
            status,
            StatusCode::UNPROCESSABLE_ENTITY,
            "expected 422 for {bad}"
        );
    }

    // Custom ontology save with defaults applied.
    let custom = json!({
        "name": "medical",
        "strict_mode": true,
        "entity_types": [{"name": "Drug", "aliases": ["药品"]}, {"name": "Disease", "label": "疾病"}],
        "relation_types": [{"name": "TREATS", "aliases": ["主治"], "source_types": ["Drug"], "target_types": ["Disease"]}],
    });
    let (status, raw_saved) = app
        .send(
            "PUT",
            "/graph/ontology",
            Some(&token_a),
            Some(custom.clone()),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&raw_saved)
    );
    let saved: Value = serde_json::from_slice(&raw_saved).unwrap();
    assert_eq!(saved["version"], "1.0");
    assert_eq!(saved["description"], "");
    assert_eq!(saved["strict_mode"], true);
    assert_eq!(saved["entity_types"][0]["label"], "Drug");
    assert_eq!(saved["entity_types"][0]["color"], "#38bdf8");
    assert_eq!(saved["entity_types"][1]["label"], "疾病");
    assert_eq!(saved["entity_types"][0]["properties"], json!([]));

    let ont_path = app
        .state
        .config
        .tenant_data_root
        .join(&tenant_a)
        .join("ontology.json");
    assert!(ont_path.exists(), "ontology.json written under tenant dir");

    // Isolation: tenant B still gets the default general preset.
    let (_, ont_b) = app.get("/graph/ontology", Some(&token_b)).await;
    assert_eq!(ont_b["name"], "general");

    // Persisted reload for tenant A.
    let (_, ont_a_reloaded) = app.get("/graph/ontology", Some(&token_a)).await;
    assert_eq!(ont_a_reloaded["name"], "medical");
    assert_eq!(ont_a_reloaded["strict_mode"], true);
}

trait PipeJson: Sized {
    fn pipe_json(self) -> (StatusCode, Value);
}

impl PipeJson for (StatusCode, axum::body::Bytes) {
    fn pipe_json(self) -> (StatusCode, Value) {
        let value = serde_json::from_slice(&self.1).unwrap_or(Value::Null);
        (self.0, value)
    }
}

#[tokio::test]
async fn ontology_presets_list_apply_and_unknown_400() {
    let app = TestApp::start(Options::default()).await;
    let (_, token) = user_token(&app, "preset_user").await;

    let (status, presets) = app.get("/graph/ontology/presets", Some(&token)).await;
    assert_eq!(status, StatusCode::OK);
    let list = presets["presets"].as_array().unwrap();
    assert_eq!(list.len(), 4);
    assert_eq!(
        list.iter()
            .map(|p| p["name"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["general", "enterprise", "literature", "legal_finance"]
    );
    assert_eq!(list[0]["entity_types"].as_array().unwrap().len(), 7);
    assert_eq!(list[0]["relation_types"].as_array().unwrap().len(), 10);
    assert_eq!(list[2]["entity_types"].as_array().unwrap().len(), 7);
    assert_eq!(list[2]["relation_types"].as_array().unwrap().len(), 9);
    assert_eq!(list[3]["entity_types"].as_array().unwrap().len(), 6);

    let (status, applied) = app
        .post(
            "/graph/ontology/presets/Literature",
            Some(&token),
            json!({}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{applied}");
    assert_eq!(applied["name"], "literature");
    assert_eq!(applied["version"], "2.0");

    let (_, current) = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(current["name"], "literature");

    let (status, err) = app
        .post(
            "/graph/ontology/presets/unknown_preset",
            Some(&token),
            json!({}),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(err["detail"]
        .as_str()
        .unwrap()
        .contains("Unknown ontology preset"));
}

#[tokio::test]
async fn ontology_suggest_validates_input_handles_llm_and_requires_no_persistence() {
    // Unconfigured LLM -> 400 mentioning not configured.
    let no_llm_app = TestApp::start(Options::default()).await;
    let config = byrag_rag::Config::from_lookup(|key| match key {
        "BYRAG_AUTH_SECRET_KEY" => Some("mock-signing-secret".to_string()),
        "AUTH_DB_PATH" => Some(
            no_llm_app
                .dir
                .path()
                .join("auth2.db")
                .to_string_lossy()
                .into_owned(),
        ),
        "TENANT_DATA_ROOT" => Some(
            no_llm_app
                .dir
                .path()
                .join("td2")
                .to_string_lossy()
                .into_owned(),
        ),
        "BYRAG_BCRYPT_COST" => Some("4".to_string()),
        _ => None,
    });
    let state2 = byrag_rag::AppState::new(config).unwrap();
    let router2 = byrag_rag::http::router(state2.clone());
    let user = state2
        .auth
        .register("nollm_user", "Passw0rd", Some("NL"))
        .unwrap();
    let token2 = state2
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();

    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/graph/ontology/suggest")
        .header("Authorization", format!("Bearer {token2}"))
        .header("Content-Type", "application/json")
        .body(axum::body::Body::from(
            json!({"sample_text": "这是一段足够长度的样本文本用于测试本体自动建议。"}).to_string(),
        ))
        .unwrap();
    let response = tower::ServiceExt::oneshot(router2.clone(), req)
        .await
        .unwrap();
    let status = response.status();
    let bytes = http_body_util::BodyExt::collect(response.into_body())
        .await
        .unwrap()
        .to_bytes();
    let err: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    assert_eq!(status, StatusCode::BAD_REQUEST, "{err}");
    assert!(err["detail"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .contains("not configured"));

    // With mocked LLM.
    let app = TestApp::start(Options::default()).await;
    let (_, token) = user_token(&app, "suggest_user").await;

    // Sample text length validation -> 422.
    for sample in ["too short", &"x".repeat(20_001)] {
        let (status, _) = app
            .post(
                "/graph/ontology/suggest",
                Some(&token),
                json!({ "sample_text": sample }),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    app.mock.always(
        "llm.responses",
        responses_reply(
            "```json\n{\"name\":\"medical_kb\",\"entity_types\":[{\"name\":\"Drug\",\"label\":\"药物\"}],\"relation_types\":[{\"name\":\"TREATS\",\"label\":\"治疗\"}]}\n```",
        ),
    );
    let (status, suggested) = app
        .post(
            "/graph/ontology/suggest",
            Some(&token),
            json!({
                "sample_text": "阿司匹林用于治疗头痛，布洛芬也是一种常见非处方止痛药。",
                "domain_hint": "医药",
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{suggested}");
    assert_eq!(suggested["name"], "medical_kb");
    assert_eq!(suggested["version"], "1.0");
    assert_eq!(suggested["entity_types"][0]["name"], "Drug");

    // Preview only: tenant's saved ontology was NOT modified.
    let (_, current) = app.get("/graph/ontology", Some(&token)).await;
    assert_eq!(current["name"], "general");

    // Invalid LLM JSON -> 400.
    app.mock
        .always("llm.responses", responses_reply("I cannot help with that"));
    let (status, _) = app
        .post(
            "/graph/ontology/suggest",
            Some(&token),
            json!({ "sample_text": "阿司匹林用于治疗头痛，布洛芬也是一种常见非处方止痛药。" }),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // LLM invalid schema -> 400.
    app.mock.always(
        "llm.responses",
        responses_reply("{\"name\":\"x\",\"entity_types\":[]}"),
    );
    let (status, _) = app
        .post(
            "/graph/ontology/suggest",
            Some(&token),
            json!({ "sample_text": "阿司匹林用于治疗头痛，布洛芬也是一种常见非处方止痛药。" }),
        )
        .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn ontology_audit_computes_compliance_score_with_mock_neo4j() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "audit_user").await;
    let (status, _) = app
        .post(
            "/graph/ontology/presets/literature",
            Some(&token),
            json!({}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);

    app.mock.always(
        "neo4j.stats",
        neo4j_results(&[
            (
                &["type", "cnt"],
                vec![
                    vec![json!("Character"), json!(2)],
                    vec![json!("AlienType"), json!(1)],
                ],
            ),
            (
                &["source", "source_type", "relation", "target", "target_type"],
                vec![
                    vec![
                        json!("田小娥"),
                        json!("Character"),
                        json!("SPOUSE_OR_LOVER"),
                        json!("黑娃"),
                        json!("Character"),
                    ],
                    vec![
                        json!("白鹿村"),
                        json!("Place"),
                        json!("SPOUSE_OR_LOVER"),
                        json!("黑娃"),
                        json!("Character"),
                    ],
                    vec![
                        json!("田小娥"),
                        json!("Character"),
                        json!("WEIRD_REL"),
                        json!("黑娃"),
                        json!("Character"),
                    ],
                ],
            ),
        ]),
    );

    let (status, report) = app.get("/graph/ontology/audit", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{report}");
    assert_eq!(report["ontology_name"], "literature");
    assert_eq!(report["compliance_score"], 50.0);
    assert_eq!(report["unmodeled_entity_types"], json!({"AlienType": 1}));
    assert_eq!(report["unmodeled_relation_types"], json!({"WEIRD_REL": 1}));
    assert_eq!(report["constraint_violations"].as_array().unwrap().len(), 1);

    for (stmt, params) in cypher_statements(&app) {
        assert!(stmt.contains("tenant_id"), "{stmt}");
        assert_eq!(params["tenant_id"], tenant);
    }

    // Unconfigured Neo4j -> 503.
    let offline = TestApp::start(Options::default()).await;
    let (_, token_offline) = user_token(&offline, "audit_offline").await;
    let (status, _) = offline
        .get("/graph/ontology/audit", Some(&token_offline))
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

// --- Build-file extraction + graph build --------------------------------------

#[tokio::test]
async fn build_file_txt_gbk_md_csv_pdf_docx_and_validation() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "file_user").await;
    app.mock.always(
        "llm.responses",
        responses_reply(
            "{\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\"}],\"relations\":[]}",
        ),
    );

    // GBK encoded .txt with Chinese path prefix in filename -> basename + tenant prefix.
    let gbk_bytes: Vec<u8> = {
        let (cow, _, _) = encoding_rs::GBK.encode("田小娥住在白鹿原上，她喜欢西安的历史。");
        cow.into_owned()
    };
    let (body, content_type) = multipart_bytes(
        "BOUNDARY1",
        &[
            ("file", Some("C:\\fakepath\\白鹿.txt"), &gbk_bytes),
            ("chunk_size", None, b"1000"),
        ],
    );
    let (status, raw) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&raw));
    let result: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(result["status"], "success");
    let llm_req = app.mock.last("llm.responses").unwrap();
    let prompt = llm_req.body["input"][0]["content"].as_str().unwrap();
    assert!(prompt.contains("田小娥住在白鹿原上"), "{prompt}");
    assert!(
        prompt.contains("Person"),
        "prompt contains ontology entity types: {prompt}"
    );
    let stmts = cypher_statements(&app);
    let (_, params) = find_statement(&stmts, "MERGE (e:Entity").expect("entity upsert");
    assert_eq!(params["source"], format!("{tenant}:白鹿.txt"));
    assert_eq!(params["tenant_id"], tenant);

    // `.md` UTF-8 and `.csv` via `files` field name.
    for (field_name, filename, bytes, expected) in [
        (
            "file",
            "notes.md",
            "# 标题\nMarkdown 内容".as_bytes(),
            "Markdown 内容",
        ),
        (
            "files",
            "table.CSV",
            "id,text\n1,CSV 内容\n".as_bytes(),
            "CSV 内容",
        ),
    ] {
        let (body, content_type) =
            multipart_bytes("BOUNDARY2", &[(field_name, Some(filename), bytes)]);
        let (status, raw) = app
            .send_raw(
                "POST",
                "/graph/build-file",
                Some(&token),
                Some((body, &content_type)),
            )
            .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "{filename}: {}",
            String::from_utf8_lossy(&raw)
        );
        let llm_req = app.mock.last("llm.responses").unwrap();
        assert!(
            llm_req.body["input"][0]["content"]
                .as_str()
                .unwrap()
                .contains(expected),
            "{filename} extracted text mismatch"
        );
    }

    // PDF with two pages.
    let pdf = build_pdf(&["Hello PDF page one", "Hello PDF page two"]);
    let (body, content_type) = multipart_bytes("BOUNDARY3", &[("file", Some("doc.pdf"), &pdf)]);
    let (status, raw) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "pdf: {}",
        String::from_utf8_lossy(&raw)
    );
    let llm_req = app.mock.last("llm.responses").unwrap();
    let prompt = llm_req.body["input"][0]["content"].as_str().unwrap();
    assert!(
        prompt.contains("Hello PDF page one") && prompt.contains("Hello PDF page two"),
        "{prompt}"
    );

    // DOCX with paragraphs and a 2-cell table.
    let docx = build_docx();
    let (body, content_type) = multipart_bytes("BOUNDARY4", &[("file", Some("spec.docx"), &docx)]);
    let (status, raw) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "docx: {}",
        String::from_utf8_lossy(&raw)
    );
    let llm_req = app.mock.last("llm.responses").unwrap();
    let prompt = llm_req.body["input"][0]["content"].as_str().unwrap();
    assert!(prompt.contains("系统架构总览"), "{prompt}");
    assert!(prompt.contains("模块 | 职责"), "{prompt}");

    // Validation failures:
    // Unsupported extension -> 422 (or 400, but our contract is 422 per spec).
    let (body, content_type) =
        multipart_bytes("BOUNDARY5", &[("file", Some("evil.exe"), b"MZ payload")]);
    let (status, _) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Out-of-range chunk_size -> 422.
    let (body, content_type) = multipart_bytes(
        "BOUNDARY6",
        &[
            ("file", Some("a.txt"), b"hello"),
            ("chunk_size", None, b"50"),
        ],
    );
    let (status, _) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Empty file -> 400.
    let (body, content_type) =
        multipart_bytes("BOUNDARY7", &[("file", Some("empty.txt"), b"   \n  ")]);
    let (status, err) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST,
        "{}",
        String::from_utf8_lossy(&err)
    );

    // Missing file part -> 422.
    let (body, content_type) = multipart_bytes("BOUNDARY8", &[("chunk_size", None, b"500")]);
    let (status, _) = app
        .send_raw(
            "POST",
            "/graph/build-file",
            Some(&token),
            Some((body, &content_type)),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn build_file_enforces_max_upload_size_413() {
    // Build AppState with MAX_FILE_SIZE_MB=1 and 2MB+ file.
    let base = TestApp::start(Options::default()).await;
    let dir_path = base.dir.path().to_path_buf();
    let mut pairs: Vec<(&str, String)> = vec![
        ("BYRAG_AUTH_SECRET_KEY", "mock-signing-secret".to_string()),
        (
            "AUTH_DB_PATH",
            dir_path.join("auth.db").to_string_lossy().into_owned(),
        ),
        (
            "TENANT_DATA_ROOT",
            dir_path.join("td").to_string_lossy().into_owned(),
        ),
        ("BYRAG_BCRYPT_COST", "4".to_string()),
        ("LLM_BASE_URL", base.mock.url("/v1")),
        ("LLM_MODEL", "mock-model".to_string()),
        ("NEO4J_HTTP_URL", base.mock.url("/neo4j/tx/commit")),
        ("MAX_FILE_SIZE_MB", "1".to_string()),
    ];
    pairs.push(("BYRAG_BCRYPT_COST", "4".to_string()));
    let config = byrag_rag::Config::from_lookup(|key| {
        pairs
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
    });
    let state = byrag_rag::AppState::new(config).unwrap();
    let router = byrag_rag::http::router(state.clone());
    let user = state
        .auth
        .register("bigfile_user", "Passw0rd", Some("BF"))
        .unwrap();
    let token = state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();

    let big = vec![b'a'; 1024 * 1024 + 1024];
    let (body, content_type) = multipart_bytes("BIGBOUND", &[("file", Some("big.txt"), &big)]);
    let request = axum::http::Request::builder()
        .method("POST")
        .uri("/graph/build-file")
        .header("Authorization", format!("Bearer {token}"))
        .header("Content-Type", content_type)
        .body(axum::body::Body::from(body))
        .unwrap();
    let response = tower::ServiceExt::oneshot(router, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn graph_build_uses_tenant_custom_ontology_and_strict_mode() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "custom_ont_builder").await;
    let (status, _) = app.put_custom_ontology(&token).await;
    assert_eq!(status, StatusCode::OK);

    app.mock.always(
        "llm.responses",
        responses_reply(
            "{\"entities\":[{\"name\":\"阿司匹林\",\"type\":\"药品\",\"aliases\":[\"Aspirin\"],\"attributes\":{\"dose\":\"100mg\"}},{\"name\":\"头痛\",\"type\":\"Disease\"}],\"relations\":[{\"source\":\"Aspirin\",\"target\":\"头痛\",\"relation\":\"主治\",\"confidence\":0.99}]}",
        ),
    );
    let (status, response) = app
        .post(
            "/graph/build",
            Some(&token),
            json!({ "text": "阿司匹林主治头痛。", "source": "clinical_notes", "chunk_size": 2000 }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{response}");
    assert_eq!(response["ontology_name"], "medical");
    assert_eq!(response["ontology_version"], "1.1");
    assert_eq!(response["total_entities"], 2);
    assert_eq!(response["total_relations"], 1);
    assert_eq!(response["unique_entities"], 2);
    assert_eq!(response["unique_relations"], 1);

    let llm_req = app.mock.last("llm.responses").unwrap();
    let prompt = llm_req.body["input"][0]["content"].as_str().unwrap();
    assert!(
        prompt.contains("Drug (药物)") && prompt.contains("TREATS"),
        "{prompt}"
    );
    assert!(llm_req.body["instructions"]
        .as_str()
        .unwrap()
        .contains("valid JSON object"));

    let stmts = cypher_statements(&app);
    let (_, params) = find_statement(&stmts, "MERGE (e:Entity").expect("entity upsert");
    assert_eq!(params["source"], format!("{tenant}:clinical_notes"));
    assert_eq!(params["entities"][0]["type"], "Drug");
    assert_eq!(params["entities"][0]["aliases"], json!(["Aspirin"]));
    let (_, rel_params) = find_statement(&stmts, "MERGE (a)-[r:RELATES").expect("relation upsert");
    assert_eq!(rel_params["relations"][0]["relation"], "TREATS");
    assert_eq!(
        rel_params["relations"][0]["source"], "阿司匹林",
        "alias resolved to canonical name"
    );
}

trait PutOntology {
    async fn put_custom_ontology(&self, token: &str) -> (StatusCode, Value);
}

impl PutOntology for TestApp {
    async fn put_custom_ontology(&self, token: &str) -> (StatusCode, Value) {
        let payload = json!({
            "name": "medical",
            "version": "1.1",
            "strict_mode": true,
            "entity_types": [
                {"name": "Drug", "label": "药物", "aliases": ["药品"]},
                {"name": "Disease", "label": "疾病"}
            ],
            "relation_types": [
                {"name": "TREATS", "label": "治疗", "aliases": ["主治"], "source_types": ["Drug"], "target_types": ["Disease"]}
            ]
        });
        let (status, bytes) = self
            .send("PUT", "/graph/ontology", Some(token), Some(payload))
            .await;
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }
}

// --- Graph data, documents, delete, clear -------------------------------------

#[tokio::test]
async fn graph_data_nodes_edges_color_map_filters_and_offline_fallback() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "data_user").await;

    // Offline/unconfigured -> graceful fallback with color_map.
    let offline = TestApp::start(Options::default()).await;
    let (_, offline_token) = user_token(&offline, "offline_data").await;
    let (status, fallback) = offline.get("/graph/data", Some(&offline_token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fallback["neo4j_available"], false);
    assert_eq!(fallback["node_count"], 0);
    assert_eq!(fallback["edge_count"], 0);
    assert_eq!(fallback["entities"], json!([]));
    assert_eq!(fallback["color_map"]["Person"], "#38bdf8");
    assert_eq!(fallback["color_map"]["人物"], "#38bdf8");
    assert_eq!(
        offline.mock.total_requests(),
        0,
        "no upstream calls when offline"
    );

    // Online with dynamic reply inspecting source/entity_type filters.
    let tenant_for_reply = tenant.clone();
    app.mock.always(
        "neo4j.search",
        Reply::dynamic(move |request| {
            let stmts = request.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let first = stmts.first().cloned().unwrap_or(Value::Null);
            let cypher = first["statement"].as_str().unwrap_or_default();
            if cypher.contains("a.name IN $names") {
                assert_eq!(first["parameters"]["edge_limit"], 400);
                return neo4j_results(&[(
                    &["source", "target", "relation", "description", "confidence"],
                    vec![vec![
                        json!("Alice"),
                        json!("Bob"),
                        json!("KNOWS"),
                        json!("colleagues"),
                        json!(0.9),
                    ]],
                )]);
            }
            assert_eq!(first["parameters"]["tenant_id"], tenant_for_reply);
            assert_eq!(first["parameters"]["source"], "book.md");
            assert_eq!(first["parameters"]["entity_type"], "Person");
            assert_eq!(first["parameters"]["limit"], 50);
            neo4j_results(&[(
                &[
                    "name",
                    "type",
                    "description",
                    "aliases",
                    "attributes_json",
                    "source",
                    "degree",
                ],
                vec![vec![
                    json!("Alice"),
                    json!("Person"),
                    json!("Engineer"),
                    json!(["Ally"]),
                    json!("{\"role\":\"lead\"}"),
                    json!("book.md"),
                    json!(3),
                ]],
            )])
        }),
    );

    let (status, data) = app
        .get(
            "/graph/data?limit=50&source=book.md&entity_type=Person",
            Some(&token),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{data}");
    assert_eq!(data["neo4j_available"], true);
    assert_eq!(data["node_count"], 1);
    assert_eq!(data["edge_count"], 1);
    assert_eq!(data["entities"][0]["attributes"]["role"], "lead");
    assert_eq!(data["relations"][0]["target"], "Bob");
    assert_eq!(data["color_map"]["Organization"], "#818cf8");

    // Out of range limit -> 422.
    assert_eq!(
        app.get("/graph/data?limit=0", Some(&token)).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert_eq!(
        app.get("/graph/data?limit=501", Some(&token)).await.0,
        StatusCode::UNPROCESSABLE_ENTITY
    );
}

#[tokio::test]
async fn documents_list_delete_with_slashes_and_clear_tenant_graph() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant_a, token_a) = user_token(&app, "doc_tenant_a").await;
    let (tenant_b, token_b) = user_token(&app, "doc_tenant_b").await;

    app.mock.always(
        "neo4j.search",
        Reply::dynamic(|request| {
            let stmts = request.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let mut results = Vec::new();
            for stmt in &stmts {
                let cypher = stmt["statement"].as_str().unwrap_or_default();
                if cypher.contains("entity_count") {
                    results.push((
                        &["source", "entity_count"][..],
                        vec![
                            vec![json!("docs/a.md"), json!(5)],
                            vec![json!("unknown"), json!(2)],
                        ],
                    ));
                } else if cypher.contains("DETACH DELETE n") {
                    results.push((&["deleted_entities"][..], vec![vec![json!(42)]]));
                } else if cypher.contains("count(e) AS deleted_entities") {
                    results.push((&["deleted_entities"][..], vec![vec![json!(3)]]));
                } else if cypher.contains("count(r) AS deleted_relations") {
                    results.push((&["deleted_relations"][..], vec![vec![json!(7)]]));
                }
            }
            if results.is_empty() {
                neo4j_results(&[])
            } else {
                neo4j_results(&results)
            }
        }),
    );

    app.mock.always(
        "neo4j.stats",
        neo4j_results(&[(&["deleted_entities"], vec![vec![json!(42)]])]),
    );

    // list sources
    let (status, docs) = app.get("/graph/documents", Some(&token_a)).await;
    assert_eq!(status, StatusCode::OK, "{docs}");
    assert_eq!(docs["neo4j_available"], true);
    assert_eq!(
        docs["sources"][0],
        json!({ "source": "docs/a.md", "entity_count": 5 })
    );

    // delete source containing a slash (nested path and percent-encoded both).
    let source_name = format!("{tenant_a}:docs/a.md");
    let encoded_source = source_name.replace('/', "%2F");
    let (status, deleted) = app
        .send(
            "DELETE",
            &format!("/graph/documents/{encoded_source}"),
            Some(&token_a),
            None,
        )
        .await
        .pipe_json();
    assert_eq!(status, StatusCode::OK, "{deleted}");
    assert_eq!(deleted["source"], source_name);
    assert_eq!(deleted["deleted_entities"], 3);
    assert_eq!(deleted["deleted_relations"], 7);

    let (status, deleted2) = app
        .send(
            "DELETE",
            &format!("/graph/documents/{source_name}"),
            Some(&token_a),
            None,
        )
        .await
        .pipe_json();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(deleted2["source"], source_name);

    let stmts = cypher_statements(&app);
    let delete_stmts: Vec<_> = stmts
        .iter()
        .filter(|(c, _)| c.contains("$source"))
        .collect();
    assert!(delete_stmts.len() >= 2);
    for (cypher, params) in &delete_stmts {
        assert!(
            !cypher.contains(&source_name),
            "source is parameterized, never interpolated"
        );
        assert!(cypher.contains("$tenant_id"));
        assert_eq!(params["source"], source_name);
        assert_eq!(params["tenant_id"], tenant_a);
    }

    // clear tenant graph: tenant A clear only affects tenant A, and tenant B clear uses tenant B.
    let (status, cleared) = app
        .send("DELETE", "/graph", Some(&token_a), None)
        .await
        .pipe_json();
    assert_eq!(status, StatusCode::OK, "{cleared}");
    assert_eq!(
        cleared,
        json!({"tenant_id": tenant_a, "deleted_entities": 42})
    );

    let (status, cleared_b) = app
        .send("DELETE", "/graph", Some(&token_b), None)
        .await
        .pipe_json();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared_b["tenant_id"], tenant_b);

    let all_stmts = cypher_statements(&app);
    let clears: Vec<_> = all_stmts
        .iter()
        .filter(|(c, _)| c.contains("DETACH DELETE n"))
        .collect();
    assert_eq!(clears.len(), 2);
    assert_eq!(clears[0].1["tenant_id"], tenant_a);
    assert_eq!(clears[1].1["tenant_id"], tenant_b);
    for (c, _) in &clears {
        assert!(c.contains("tenant_id: $tenant_id"));
    }

    // Offline graceful fallbacks for documents; 503 for deletes when unconfigured.
    let offline = TestApp::start(Options::default()).await;
    let (_, off_token) = user_token(&offline, "offline_doc").await;
    let (status, docs_off) = offline.get("/graph/documents", Some(&off_token)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(docs_off, json!({"neo4j_available": false, "sources": []}));
    assert_eq!(
        offline
            .send("DELETE", "/graph", Some(&off_token), None)
            .await
            .0,
        StatusCode::SERVICE_UNAVAILABLE
    );
}

// --- Dedup endpoints ----------------------------------------------------------

#[test]
fn entity_similarity_pure_cases_match_python() {
    let (s_alias, k_alias) =
        compute_entity_similarity("田小娥", "小娥", &["小娥".to_string()], &[]);
    assert_eq!(k_alias, "alias");
    assert!(s_alias >= 0.95);
    let (s_fp, _) = compute_entity_similarity("国民", "国民革命", &[], &[]);
    assert!(s_fp < 0.78);
    let (s_exact, k_exact) = compute_entity_similarity("OpenAI Inc.", "openai inc", &[], &[]);
    assert_eq!(k_exact, "exact");
    assert_eq!(s_exact, 1.0);
}

#[tokio::test]
async fn dedup_scan_online_offline_and_params() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "dedup_user").await;
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &["name", "type", "description", "aliases", "rel_count"],
            vec![
                vec![
                    json!("田小娥"),
                    json!("Character"),
                    json!("女性角色"),
                    json!(["小娥"]),
                    json!(12),
                ],
                vec![
                    json!("小娥"),
                    json!("Character"),
                    json!(""),
                    json!([]),
                    json!(2),
                ],
                vec![
                    json!("白嘉轩"),
                    json!("Character"),
                    json!("族长"),
                    json!([]),
                    json!(20),
                ],
            ],
        )]),
    );

    let (status, scan) = app.get("/graph/dedup/candidates", Some(&token)).await;
    assert_eq!(status, StatusCode::OK, "{scan}");
    assert_eq!(scan["neo4j_available"], true);
    assert_eq!(scan["count"], 1);
    assert_eq!(scan["candidates"][0]["entity1"]["name"], "田小娥");
    assert_eq!(scan["candidates"][0]["entity2"]["name"], "小娥");
    assert_eq!(scan["candidates"][0]["match_type"], "alias");
    assert_eq!(scan["candidates"][0]["entity1"]["rel_count"], 12);

    for (stmt, params) in cypher_statements(&app) {
        assert!(
            stmt.contains("e.tenant_id = $tenant_id")
                && stmt.contains("other.tenant_id = $tenant_id")
        );
        assert_eq!(params["tenant_id"], tenant);
    }

    // Param validation.
    for bad_q in [
        "min_similarity=0.2",
        "min_similarity=1.2",
        "max_results=0",
        "max_results=201",
    ] {
        let (status, _) = app
            .get(&format!("/graph/dedup/candidates?{bad_q}"), Some(&token))
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad_q}");
    }

    // Offline fallback with 0 upstream calls.
    let offline = TestApp::start(Options::default()).await;
    let (_, off_token) = user_token(&offline, "dedup_offline").await;
    let (status, fallback) = offline
        .get("/graph/dedup/candidates", Some(&off_token))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fallback["neo4j_available"], false);
    assert_eq!(fallback["count"], 0);
    assert_eq!(fallback["candidates"], json!([]));
    assert_eq!(offline.mock.total_requests(), 0);
}

#[tokio::test]
async fn dedup_confirm_decision_llm_and_similarity_fallbacks() {
    // cf5edef `confirm_duplicate_with_llm`: LLM (if configured) -> Decision -> _inconclusive.
    // 1. LLM configured and returning a valid verdict short-circuits Decision.
    let app = TestApp::start(Options {
        decision: true,
        ..Options::default()
    })
    .await;
    let (_, token) = user_token(&app, "confirm_decision").await;
    app.mock.always(
        "decide",
        decision_reply(json!({"same_entity": {"choice": "no", "confidence": 0.987654}})),
    );
    app.mock.always(
        "llm.responses",
        responses_reply("{\"are_duplicates\":true,\"confidence\":0.91,\"reasoning\":\"同一人物\",\"suggested_name\":\"田小娥\"}"),
    );
    let e1 =
        json!({"name": "田小娥", "type": "Character", "aliases": ["小娥"], "description": "女主"});
    let e2 = json!({"name": "小娥", "type": "Character", "aliases": [], "description": ""});
    let (status, verdict) = app
        .post(
            "/graph/dedup/confirm",
            Some(&token),
            json!({"entity1": e1, "entity2": e2}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{verdict}");
    assert_eq!(verdict["are_duplicates"], true);
    assert_eq!(verdict["confidence"], 0.91);
    assert_eq!(verdict["reasoning"], "同一人物");
    assert_eq!(app.mock.count("decide"), 0, "valid LLM verdict short-circuits Decision");

    // Missing fields -> 422 before LLM call.
    let (status, _) = app
        .post("/graph/dedup/confirm", Some(&token), json!({"entity1": e1}))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // 2. Invalid LLM verdict falls back to Decision (with 0.55 margin and no raw aliases).
    app.mock.always(
        "llm.responses",
        responses_reply("{\"are_duplicates\":\"yes\",\"confidence\":1.0}"),
    );
    app.mock.always(
        "decide",
        decision_reply(json!({"same_entity": {"choice": "yes", "confidence": 0.987654}})),
    );
    let (status, v_dec) = app
        .post(
            "/graph/dedup/confirm",
            Some(&token),
            json!({"entity1": e1, "entity2": e2}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{v_dec}");
    assert_eq!(v_dec["are_duplicates"], true);
    assert_eq!(v_dec["confidence"], 0.9877);
    assert_eq!(v_dec["suggested_name"], "田小娥");
    assert!(v_dec.get("skip").is_none(), "{v_dec}");
    // State text omits polluted raw aliases.
    let decide_req = app.mock.last("decide").unwrap();
    assert!(!decide_req.body["state"].as_str().unwrap_or_default().contains("aliases"), "{decide_req:?}");

    // 3. Decision fails/unconfigured AND LLM unavailable -> abstain (`skip: true`).
    app.mock.always("decide", Reply::json(500, json!({"error": "boom"})));
    app.mock.always("llm.responses", Reply::json(500, json!({"error": "overload"})));
    let (status, abstain) = app
        .post(
            "/graph/dedup/confirm",
            Some(&token),
            json!({"entity1": e1, "entity2": e2}),
        )
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(abstain["skip"], true, "{abstain}");
    assert_eq!(abstain["are_duplicates"], false);
    assert_eq!(abstain["confidence"], json!(0.0));

    // Low-margin Decision "yes" (0.27 < 0.55) must NOT confirm duplicate.
    app.mock.always(
        "decide",
        decision_reply(json!({"same_entity": {"choice": "yes", "confidence": 0.27}})),
    );
    let (_, low_margin) = app
        .post(
            "/graph/dedup/confirm",
            Some(&token),
            json!({"entity1": e1, "entity2": e2}),
        )
        .await;
    assert_eq!(low_margin["are_duplicates"], false, "{low_margin}");
}

#[tokio::test]
async fn dedup_confirm_similarity_when_llm_and_decision_unconfigured() {
    // Neither LLM nor Decision configured -> Python `_inconclusive` abstention (`skip: true`).
    let base = TestApp::start(Options::default()).await;
    let dir_path = base.dir.path().to_path_buf();
    let config = byrag_rag::Config::from_lookup(|key| match key {
        "BYRAG_AUTH_SECRET_KEY" => Some("mock-signing-secret".to_string()),
        "AUTH_DB_PATH" => Some(dir_path.join("auth.db").to_string_lossy().into_owned()),
        "TENANT_DATA_ROOT" => Some(dir_path.join("td").to_string_lossy().into_owned()),
        "BYRAG_BCRYPT_COST" => Some("4".to_string()),
        _ => None,
    });
    let state = byrag_rag::AppState::new(config).unwrap();
    let router = byrag_rag::http::router(state.clone());
    let user = state
        .auth
        .register("similarity_only", "Passw0rd", Some("SO"))
        .unwrap();
    let token = state
        .auth
        .issue_token(&user.username, &user.tenant_id)
        .unwrap();

    for (e1, e2) in [
        (json!({"name": "OpenAI Inc."}), json!({"name": "openai inc"})),
        (json!({"name": "国民"}), json!({"name": "国民革命"})),
    ] {
        let body = json!({"entity1": e1, "entity2": e2}).to_string();
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/graph/dedup/confirm")
            .header("Authorization", format!("Bearer {token}"))
            .header("Content-Type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap();
        let resp = tower::ServiceExt::oneshot(router.clone(), req)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = http_body_util::BodyExt::collect(resp.into_body())
            .await
            .unwrap()
            .to_bytes();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["skip"], json!(true), "{value}");
        assert_eq!(value["are_duplicates"], json!(false));
        assert_eq!(value["confidence"], json!(0.0));
    }
}

#[tokio::test]
async fn dedup_merge_happy_path_rename_and_errors_in_one_transaction() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "merge_user").await;

    // Same name -> 422.
    let (status, _) = app
        .post(
            "/graph/dedup/merge",
            Some(&token),
            json!({"surviving_name": "A", "merged_name": "A"}),
        )
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Missing or >256 -> 422.
    for body in [
        json!({"surviving_name": "", "merged_name": "B"}),
        json!({"surviving_name": "x".repeat(257), "merged_name": "B"}),
        json!({"surviving_name": "A"}),
    ] {
        let (status, _) = app.post("/graph/dedup/merge", Some(&token), body).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    // 404 when entities missing (empty existence result set).
    app.mock.always(
        "neo4j.search",
        Reply::dynamic(|request| {
            let stmts = request.body["statements"].as_array().cloned().unwrap_or_default();
            let survivor = stmts[0]["parameters"]["survivor"].as_str().unwrap_or_default().to_string();
            let results: Vec<Value> = stmts
                .iter()
                .map(|stmt| {
                    let cypher = stmt["statement"].as_str().unwrap_or_default();
                    if cypher.contains("AS s_name") {
                        if survivor == "Missing" {
                            json!({"columns": ["s_name", "m_name"], "data": []})
                        } else {
                            json!({"columns": ["s_name", "m_name"], "data": [{"row": ["田小娥", "小娥"]}]})
                        }
                    } else if cypher.contains("RETURN count(e) AS c") {
                        json!({"columns": ["c"], "data": [{"row": [0]}]})
                    } else if cypher.contains("count(*) AS cnt") {
                        json!({"columns": ["cnt"], "data": [{"row": [4]}]})
                    } else if cypher.contains("DETACH DELETE m") {
                        json!({"columns": ["deleted"], "data": [{"row": [1]}]})
                    } else if cypher.contains("s.name = $new_name") {
                        json!({"columns": ["name"], "data": [{"row": ["田小娥（女主）"]}]})
                    } else if cypher.contains("RETURN s.name AS name") {
                        json!({"columns": ["name"], "data": [{"row": ["田小娥"]}]})
                    } else {
                        json!({"columns": [], "data": []})
                    }
                })
                .collect();
            Reply::ok(json!({"results": results, "errors": []}))
        }),
    );

    let (status, missing) = app
        .post(
            "/graph/dedup/merge",
            Some(&token),
            json!({"surviving_name": "Missing", "merged_name": "Nobody"}),
        )
        .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{missing}");

    // Happy path with new_name rename, in ONE transaction (`/tx/commit` request).
    app.mock.requests("neo4j.search");
    let before_tx = app
        .mock
        .all_requests()
        .into_iter()
        .filter(|r| r.path.ends_with("/tx/commit"))
        .count();
    let (status, merged) = app
        .post(
            "/graph/dedup/merge",
            Some(&token),
            json!({
                "surviving_name": "田小娥",
                "merged_name": "小娥",
                "merge_description": true,
                "new_name": "田小娥（女主）"
            }),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{merged}");
    assert_eq!(merged["success"], true);
    assert_eq!(merged["surviving_name"], "田小娥（女主）");
    assert_eq!(merged["merged_name"], "小娥");
    assert_eq!(merged["relationships_migrated"], 8);
    assert_eq!(
        merged["message"],
        "成功将 '小娥' 合并入 '田小娥（女主）'，迁移了 8 条关系。"
    );

    let tx_requests: Vec<_> = app
        .mock
        .all_requests()
        .into_iter()
        .filter(|r| r.path.ends_with("/tx/commit"))
        .collect();
    // H-3: one read-only existence pre-check tx + one atomic write tx.
    assert_eq!(
        tx_requests.len() - before_tx,
        2,
        "one read-only existence pre-check tx + one atomic write tx"
    );
    let pre_check_stmts = tx_requests[tx_requests.len() - 2].body["statements"]
        .as_array()
        .unwrap();
    assert!(!pre_check_stmts.is_empty());
    for s in pre_check_stmts {
        let cypher = s["statement"].as_str().unwrap_or_default();
        assert!(
            !cypher.contains("DETACH DELETE")
                && !cypher.contains("MERGE (")
                && !cypher.contains(" SET "),
            "pre-check must be read-only: {cypher}"
        );
    }
    let write_tx = &tx_requests[tx_requests.len() - 1];
    let stmts = write_tx.body["statements"].as_array().unwrap();
    assert_eq!(
        stmts.len(),
        5,
        "single atomic write batch: out rels, in rels, aliases/desc, DETACH DELETE, rename"
    );
    let delete_pos = stmts
        .iter()
        .position(|s| s["statement"].as_str().unwrap_or_default().contains("DETACH DELETE m"))
        .expect("DETACH DELETE m in write tx");
    let rename_pos = stmts
        .iter()
        .position(|s| s["statement"].as_str().unwrap_or_default().contains("s.name = $new_name"))
        .expect("rename in write tx");
    assert!(delete_pos < rename_pos, "rename must run after m is deleted");
    assert!(stmts
        .iter()
        .any(|s| s["statement"].as_str().unwrap_or_default().contains("MERGE (")));
    for s in stmts {
        assert_eq!(s["parameters"]["tenant_id"], tenant);
        assert!(s["statement"].as_str().unwrap().contains("tenant_id"));
        assert!(
            !s["statement"].as_str().unwrap().contains("田小娥"),
            "never interpolated"
        );
    }

    // Merge unconfigured Neo4j -> 503.
    let offline = TestApp::start(Options::default()).await;
    let (_, off_token) = user_token(&offline, "merge_offline").await;
    let (status, _) = offline
        .post(
            "/graph/dedup/merge",
            Some(&off_token),
            json!({"surviving_name": "A", "merged_name": "B"}),
        )
        .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

static LEGACY_ADMIN_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct LegacyAdminEnvGuard {
    prev_admin: Option<String>,
    prev_allow: Option<String>,
}

impl LegacyAdminEnvGuard {
    fn grant(username: &str) -> Self {
        let prev_admin = std::env::var("BYRAG_ADMIN_USERS").ok();
        let prev_allow = std::env::var("BYRAG_ALLOW_LEGACY_MIGRATION").ok();
        std::env::set_var("BYRAG_ADMIN_USERS", username);
        std::env::remove_var("BYRAG_ALLOW_LEGACY_MIGRATION");
        Self { prev_admin, prev_allow }
    }
}

impl Drop for LegacyAdminEnvGuard {
    fn drop(&mut self) {
        match self.prev_admin.take() {
            Some(v) => std::env::set_var("BYRAG_ADMIN_USERS", v),
            None => std::env::remove_var("BYRAG_ADMIN_USERS"),
        }
        match self.prev_allow.take() {
            Some(v) => std::env::set_var("BYRAG_ALLOW_LEGACY_MIGRATION", v),
            None => std::env::remove_var("BYRAG_ALLOW_LEGACY_MIGRATION"),
        }
    }
}

#[tokio::test]
async fn migrate_legacy_happy_path_and_empty_case_tenant_scoped() {
    let _lock = LEGACY_ADMIN_ENV_LOCK.lock().await;
    let _env_guard = LegacyAdminEnvGuard::grant("migrator_user");
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "migrator_user").await;
    // Default group_id empty case first.
    app.mock.always(
        "neo4j.search",
        Reply::dynamic(|request| {
            let stmts = request.body["statements"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let group_id = stmts
                .first()
                .and_then(|s| s["parameters"]["group_id"].as_str())
                .unwrap_or("");
            let results: Vec<Value> = stmts
                .iter()
                .map(|stmt| {
                    let cypher = stmt["statement"].as_str().unwrap_or_default();
                    // write_chunk also reads a tenant-scoped revision and snapshots before the write.
                    if stmt["parameters"].get("group_id").is_none() {
                        assert!(cypher.contains("tenant_id: $tenant_id"));
                        assert!(stmt["parameters"]["tenant_id"].is_string());
                        return json!({"columns": [], "data": []});
                    }
                    assert!(cypher.contains("tenant_id IS NULL"));
                    assert_eq!(stmt["parameters"]["group_id"], group_id);
                    if cypher.contains("labels") {
                        if group_id == "legacy_grp" {
                            json!({
                                "columns": ["name", "type", "labels", "description"],
                                "data": [
                                    {"row": ["田小娥", "", ["Entity", "Person"], "旧人物摘要"]},
                                    {"row": ["白鹿原", "Location", ["Entity"], "旧地名"]}
                                ]
                            })
                        } else {
                            json!({"columns": ["name"], "data": []})
                        }
                    } else if cypher.contains("RELATES_TO|RELATES") {
                        if group_id == "legacy_grp" {
                            json!({
                                "columns": ["source", "target", "relation", "description"],
                                "data": [{"row": ["田小娥", "白鹿原", "LOCATED_IN", "居住在"]}]
                            })
                        } else {
                            json!({"columns": ["source"], "data": []})
                        }
                    } else {
                        json!({"columns": [], "data": []})
                    }
                })
                .collect();
            Reply::ok(json!({"results": results, "errors": []}))
        }),
    );

    // Empty case.
    let (status, empty) = app
        .post("/graph/migrate-legacy", Some(&token), json!({}))
        .await;
    assert_eq!(status, StatusCode::OK, "{empty}");
    assert_eq!(empty["migrated_entities"], 0);
    assert_eq!(empty["migrated_relations"], 0);
    assert_eq!(empty["from_group_id"], "");
    assert!(empty["message"].as_str().unwrap().contains("group_id=''"));

    // Also accept empty JSON body `{}` only? Spec: body `{from_group_id: String = ""}`.
    // Happy path.
    let (status, migrated) = app
        .post(
            "/graph/migrate-legacy",
            Some(&token),
            json!({"from_group_id": "legacy_grp"}),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{migrated}");
    assert_eq!(migrated["migrated_entities"], 2);
    assert_eq!(migrated["migrated_relations"], 1);
    assert_eq!(migrated["from_group_id"], "legacy_grp");
    assert_eq!(
        migrated["message"],
        "成功从旧 Graphiti (group_id='legacy_grp') 迁移 2 个实体、1 条关系。"
    );

    // Verify writes used caller's tenant_id and never wrote group_id.
    let all_stmts = cypher_statements(&app);
    let writes: Vec<_> = all_stmts
        .iter()
        .filter(|(c, _)| c.contains("MERGE (e:Entity") || c.contains("MERGE (a:Entity"))
        .collect();
    assert!(
        writes.len() >= 2,
        "entities and relations written: {writes:?}"
    );
    for (cypher, params) in &writes {
        assert_eq!(params["tenant_id"], tenant);
        assert!(
            params.get("group_id").is_none(),
            "group_id not leaked into graph writes"
        );
        assert!(cypher.contains("tenant_id: $tenant_id"));
        assert!(params["source"]
            .as_str()
            .unwrap()
            .starts_with("legacy_graphiti:legacy_grp"));
    }
}

// --- Existing endpoints behavior & cross-tenant safety -------------------------

#[tokio::test]
async fn path_accepts_python_param_names_and_neighbors_handles_center_columns() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant, token) = user_token(&app, "path_user").await;

    app.mock.always(
        "neo4j.path",
        neo4j_results(&[(
            &["nodes", "relations"],
            vec![vec![
                json!([{ "name": "Alice", "type": "Person" }, { "name": "Acme", "type": "Organization" }]),
                json!([{ "type": "WORKS_AT", "description": "works", "confidence": 0.95 }]),
            ]],
        )]),
    );
    let (status, found) = app
        .get(
            "/graph/path?from_entity=Alice&to_entity=Acme&max_depth=3",
            Some(&token),
        )
        .await;
    assert_eq!(status, StatusCode::OK, "{found}");
    assert_eq!(found["found"], true);
    assert_eq!(found["path"]["relations"][0]["source"], "Alice");
    assert_eq!(found["path"]["relations"][0]["relation"], "WORKS_AT");
    assert_eq!(found["path"]["relations"][0]["confidence"], 0.95);

    // Neighbors with Python center_name columns.
    app.mock.always(
        "neo4j.search",
        neo4j_results(&[(
            &[
                "source",
                "source_type",
                "relation",
                "description",
                "confidence",
                "target",
                "target_type",
                "center_name",
                "center_type",
                "center_desc",
                "center_aliases",
            ],
            vec![
                vec![
                    json!("Alice"),
                    json!("Person"),
                    json!("WORKS_AT"),
                    json!("at"),
                    json!(0.9),
                    json!("Acme"),
                    json!("Organization"),
                    json!("Alice"),
                    json!("Person"),
                    json!("Engineer"),
                    json!(["Ally"]),
                ],
                vec![
                    Value::Null,
                    Value::Null,
                    Value::Null,
                    json!(""),
                    json!(0.85),
                    Value::Null,
                    Value::Null,
                    json!("Alice"),
                    json!("Person"),
                    json!("Engineer"),
                    json!(["Ally"]),
                ],
            ],
        )]),
    );
    let (status, nb) = app
        .get("/graph/entity/Alice/neighbors?depth=2", Some(&token))
        .await;
    assert_eq!(status, StatusCode::OK, "{nb}");
    assert_eq!(nb["entities"][0]["name"], "Alice");
    assert_eq!(nb["entities"][0]["description"], "Engineer");
    assert_eq!(nb["entities"][0]["aliases"], json!(["Ally"]));
    assert!(nb["entities"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["name"] == "Acme"));
    assert_eq!(nb["relations"].as_array().unwrap().len(), 1);
    assert_eq!(nb["relations"][0]["source_type"], "Person");

    // Every cypher statement sent to Neo4j across endpoints carries $tenant_id equal to tenant.
    for (stmt, params) in cypher_statements(&app) {
        assert!(stmt.contains("$tenant_id"), "{stmt}");
        assert_eq!(params["tenant_id"], tenant);
    }
}

#[tokio::test]
async fn cross_tenant_user_input_cannot_spoof_tenant_id_and_errors_are_sanitized() {
    let app = TestApp::start(Options {
        neo4j: true,
        ..Options::default()
    })
    .await;
    let (tenant_a, token_a) = user_token(&app, "tenant_owner_a").await;

    // Query param `tenant_id` is ignored on reads; body `tenant_id` on build is
    // rejected by merged baseline `GraphBuildRequest` (`extra="forbid"`) -> 422 before any LLM/Neo4j call.
    app.mock.always(
        "llm.responses",
        responses_reply("{\"entities\":[{\"name\":\"Alice\",\"type\":\"Person\"}],\"relations\":[]}"),
    );
    let (spoof_status, _) = app
        .post(
            "/graph/build",
            Some(&token_a),
            json!({"text": "hello", "tenant_id": "victim"}),
        )
        .await;
    assert_eq!(spoof_status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(app.mock.count("llm.responses"), 0, "spoofed body rejected before LLM fan-out");

    app.mock.always(
        "neo4j.search",
        Reply::ok(json!({
            "results": [],
            "errors": [{"code": "Neo.ClientError", "message": "bolt://secret-host:7687 auth failed with super-secret-password"}]
        })),
    );
    let (status, err) = app
        .get("/graph/search?q=a&tenant_id=victim", Some(&token_a))
        .await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!err.to_string().contains("secret-host"));
    assert!(!err.to_string().contains("super-secret-password"));

    let stmts = cypher_statements(&app);
    assert!(stmts
        .iter()
        .any(|(_, p)| p.get("tenant_id") == Some(&json!(tenant_a))));
    assert!(stmts
        .iter()
        .all(|(_, p)| p.get("tenant_id") != Some(&json!("victim"))));

    // Auth required: unauthenticated requests rejected (401), not 200.
    let (status, _) = app.get("/graph/ontology", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let (status, _) = app.get("/graph/stats", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn ontology_types_match_python_presets_exact_dict_structure() {
    // Sanity check on `Ontology` public types and `to_value` key ordering.
    let presets = ["general", "enterprise", "literature", "legal_finance"];
    for name in presets {
        let ont = get_preset_ontology(name).unwrap();
        assert_eq!(ont.version, "2.0");
        let dict = ont.to_value();
        assert_eq!(dict["name"], name);
        assert_eq!(dict["strict_mode"], false);
        assert!(dict.get("description").is_some());
        assert!(dict.get("entity_types").is_some());
        assert!(dict.get("relation_types").is_some());
        let roundtrip = Ontology::from_value(&dict).unwrap();
        assert_eq!(roundtrip, ont);
    }
}
