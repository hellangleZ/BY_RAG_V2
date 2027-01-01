//! Pure harness self-tests that must pass on ANY branch (they verify the
//! harness's own mock Qdrant, Neo4j, embeddings, LLM and fixture builders work).

use serde_json::{json, Value};
use zip::ZipArchive;

use super::fixtures::{build_docx, build_pdf};
use super::harness::embed_vec;
use super::test_app::{AppOptions, TestApp};

#[test]
fn deterministic_embeddings_correlate_shared_tokens() {
    let a1 = embed_vec("Query: 白嘉轩有几个儿子？", 8);
    let a2 = embed_vec("Query: 白嘉轩有几个儿子？", 8);
    assert_eq!(a1, a2, "identical strings get identical vectors");
    assert_eq!(a1.len(), 8);
    let related = embed_vec("白嘉轩的儿子白孝文", 8);
    let unrelated = embed_vec("astronomy stars telescope orbit", 8);
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    assert!(dot(&a1, &related) > dot(&a1, &unrelated), "overlapping Chinese tokens correlate more than unrelated English");
}

#[test]
fn docx_builder_produces_valid_ooxml_zip() {
    let bytes = build_docx(&["第一章 系统架构总览", "第二段"], &[("模块", "职责")]);
    assert_eq!(&bytes[..2], b"PK");
    let cursor = std::io::Cursor::new(bytes);
    let mut archive = ZipArchive::new(cursor).expect("valid zip archive");
    let mut doc_xml = String::new();
    {
        let mut f = archive.by_name("word/document.xml").expect("word/document.xml present");
        std::io::Read::read_to_string(&mut f, &mut doc_xml).expect("read document.xml");
    }
    assert!(doc_xml.contains("第一章 系统架构总览"));
    assert!(doc_xml.contains("<w:tbl>"));
    assert!(doc_xml.contains("模块") && doc_xml.contains("职责"));
    assert!(archive.by_name("[Content_Types].xml").is_ok());
}

#[test]
fn pdf_builder_produces_valid_xref_offsets() {
    let bytes = build_pdf(&["(PDFParityHello) world"]);
    assert!(bytes.starts_with(b"%PDF-1.4\n"));
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("xref\ntrailer") || text.contains("xref\n0 6\n"));
    let startxref_pos = text.rfind("startxref\n").expect("startxref present");
    let after = &text[startxref_pos + "startxref\n".len()..];
    let declared_offset: usize = after.lines().next().unwrap().trim().parse().unwrap();
    assert_eq!(&bytes[declared_offset..declared_offset + 4], b"xref", "startxref offset points to exact xref byte offset");
    // Also parse with the lopdf crate available in the crate's dependencies to prove a real PDF parser accepts it.
    let doc = lopdf::Document::load_mem(&bytes).expect("lopdf can parse generated PDF");
    let extracted = doc.extract_text(&[1]).expect("extract text from page 1");
    assert!(extracted.contains("PDFParityHello"), "lopdf extracts PDFParityHello, got: {extracted}");
}

#[tokio::test]
async fn mock_qdrant_and_neo4j_stateful_backends_work_over_http() {
    // Test Qdrant stateful REST mock directly via HTTP client.
    let app = TestApp::start_with(AppOptions { neo4j: true, ..AppOptions::all_services() }).await;
    let qbase = format!("{}/qdrant", app.mock_base);
    let resp = app.http.put(format!("{qbase}/collections/test_coll")).json(&json!({"vectors": {"size": 8, "distance": "Cosine"}})).send().await.unwrap();
    assert_eq!(resp.status(), 200);
    // GET collection
    assert_eq!(app.http.get(format!("{qbase}/collections/test_coll")).send().await.unwrap().status(), 200);

    // Upsert two points
    let v1 = embed_vec("apple fruit", 8);
    let v2 = embed_vec("tractor engine", 8);
    let up = app.http.put(format!("{qbase}/collections/test_coll/points?wait=true")).json(&json!({
        "points": [
            {"id": "p1", "vector": v1, "payload": {"tenant_id": "t1", "doc_id": "d1", "text": "apple fruit"}},
            {"id": "p2", "vector": v2, "payload": {"tenant_id": "t2", "doc_id": "d2", "text": "tractor engine"}}
        ]
    })).send().await.unwrap();
    assert_eq!(up.status(), 200);

    // POST /points batch update must reject upsert-shaped body
    let bad_post = app.http.post(format!("{qbase}/collections/test_coll/points")).json(&json!({"points": []})).send().await.unwrap();
    assert_eq!(bad_post.status(), 400, "POST /points with points body rejected with 400");

    // Search with tenant filter must only return t1's point.
    let search: Value = app.http.post(format!("{qbase}/collections/test_coll/points/search")).json(&json!({
        "vector": v1, "limit": 10, "filter": {"must": [{"key": "tenant_id", "match": {"value": "t1"}}]}
    })).send().await.unwrap().json().await.unwrap();
    let results = search["result"].as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0]["id"], json!("p1"));

    // Delete by filter removes only t1's point.
    let del = app.http.post(format!("{qbase}/collections/test_coll/points/delete")).json(&json!({
        "filter": {"must": [{"key": "tenant_id", "match": {"value": "t1"}}]}
    })).send().await.unwrap();
    assert_eq!(del.status(), 200);
    let search2: Value = app.http.post(format!("{qbase}/collections/test_coll/points/search")).json(&json!({
        "vector": v2, "limit": 10
    })).send().await.unwrap().json().await.unwrap();
    assert_eq!(search2["result"].as_array().unwrap().len(), 1);

    // Neo4j stateful mock roundtrip through Neo4jClient on AppState
    let q = byrag_rag::graph::neo4j::Statement::new(
        "UNWIND $entities AS ent MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})",
        json!({"entities": [{"name": "甲", "type": "Person", "description": "", "aliases": [], "attributes_json": ""}], "source": "t:selftest.txt", "tenant_id": "selftest"}),
    );
    app.state.neo4j.query_for_tenant("selftest", &q.cypher, q.parameters).await.unwrap();
    let s2 = byrag_rag::graph::search_statement("甲", 10).unwrap();
    let rows = app.state.neo4j.query_for_tenant("selftest", &s2.cypher, s2.parameters).await.unwrap();
    assert_eq!(rows.len(), 1, "stateful Neo4j roundtrip returns upserted entity: {rows:?}");
    assert_eq!(rows[0]["name"], json!("甲"));
}
