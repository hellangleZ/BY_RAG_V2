//! Only the live snapshot belongs in documents, questions and FTS.
use super::{split_chunk_id, tokenizer, Chunk, TenantCorpus};
use crate::clients::qdrant::{DocumentHit, QuestionHit};
use crate::error::{ApiError, ApiResult};
use crate::ingest_files::sha256_hex;
use crate::util::now_rfc3339;
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};

pub(crate) type File = (String, String, Vec<u8>);

// A separate SQLite file serializes API and worker processes sharing TENANT_DATA_ROOT.
// Dropping the handle (including on cancellation or crash) releases the reservation.
pub(crate) fn reserve(
    state: &crate::state::AppState,
    tenant: &str,
) -> ApiResult<rusqlite::Connection> {
    let root = state.tenant_data.tenant_dir(tenant)?;
    std::fs::create_dir_all(&root).map_err(|e| ApiError::internal("publication directory", e))?;
    let db = rusqlite::Connection::open(root.join(".publication.lock"))?;
    db.busy_timeout(std::time::Duration::ZERO)?;
    db.execute_batch("BEGIN IMMEDIATE")
        .map_err(|_| ApiError::conflict("Corpus publication in progress. Retry the batch."))?;
    Ok(db)
}

impl TenantCorpus {
    pub(crate) fn epoch(&self) -> ApiResult<Option<String>> {
        self.with_reader(|db| {
            Ok(db
                .query_row(
                    "SELECT revision FROM document_versions ORDER BY rowid DESC LIMIT 1",
                    [],
                    |r| r.get(0),
                )
                .optional()?)
        })
    }

    pub(crate) fn stamp(&self, hits: &mut [crate::retrieval::DocumentSource]) -> ApiResult<bool> {
        self.with_reader(|db| {
            let tx = db.unchecked_transaction()?;
            let mut find = tx.prepare(
                "SELECT d.source,h.version,h.revision,h.display_name FROM documents d
                JOIN publication_heads h ON h.source=d.source WHERE d.id=? AND d.text=?",
            )?;
            for hit in hits {
                if hit.id.as_deref().is_some_and(|id|id.starts_with("controlled:")) {continue;}
                let Some((source, version, revision, label)) = find
                    .query_row(params![hit.id, hit.text], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                        ))
                    })
                    .optional()?
                else {
                    return Ok(false);
                };
                hit.document_id = source.clone();
                hit.source = Some(label);
                hit.document_version = Some(version);
                hit.document_revision = Some(revision);
            }
            Ok(true)
        })
    }

    pub(crate) fn has_versions(&self) -> ApiResult<bool> {
        self.with_reader(|db| {
            Ok(db
                .prepare("SELECT 1 FROM document_versions LIMIT 1")?
                .exists([])?)
        })
    }

    pub(crate) fn head(&self, name: &str) -> ApiResult<Option<(Option<String>, String)>> {
        self.with_reader(|db| {
            Ok(db
                .query_row(
                    "SELECT sha256,revision FROM publication_heads WHERE source=?",
                    [name],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?)
        })
    }

    pub(crate) fn live_ids(&self, name: &str) -> ApiResult<Vec<String>> {
        self.with_reader(|db| {
            let mut q = db.prepare("SELECT id FROM documents WHERE source=?")?;
            let ids = q
                .query_map([name], |r| r.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ids)
        })
    }

    pub(crate) fn publish(
        &self,
        files: &[File],
        labels: &std::collections::HashMap<String, String>,
        old: &[(String, Option<Vec<u8>>)],
        chunks: &[Chunk],
        questions: &[(String, String)],
    ) -> ApiResult<()> {
        self.with_writer(|db| {
            let tx = db.unchecked_transaction()?;
            let now = now_rfc3339();
            for (name, hash, _) in files {
                let mut version: i64 = tx.query_row("SELECT coalesce(max(version),0) FROM document_versions WHERE source=?", [name], |r| r.get(0))?;
                if version == 0 {
                    let digest = old.iter().find(|(n, _)| n == name).and_then(|(_, b)| b.as_deref()).map(sha256_hex);
                    version = tx.execute("INSERT INTO document_versions SELECT ?1,1,?2,NULL,json_group_array(json_object('id',id,'text',text,'chunk_size',chunk_size)),(SELECT revision FROM publication_heads WHERE source=?1),?1 FROM documents WHERE source=?1 HAVING count(*)>0", params![name, digest])? as i64;
                }
                tx.execute("DELETE FROM questions WHERE chunk_id IN (SELECT id FROM documents WHERE source=?)", [name])?;
                tx.execute("DELETE FROM documents WHERE source=?", [name])?;
                let snapshot: Vec<_> = chunks.iter().filter(|c| c.source == *name).map(|c| json!({"id":c.id,"text":c.text,"chunk_size":c.chunk_size})).collect();
                if snapshot.is_empty() {
                    return Err(ApiError::unprocessable(format!("No extractable content for {name}")));
                }
                let label = labels.get(name).unwrap_or(name);
                tx.execute("INSERT INTO document_versions VALUES(?,?,?,?,?,?,?)", params![name, version + 1, hash, now, Value::Array(snapshot).to_string(), uuid::Uuid::new_v4().to_string(), label])?;
            }
            let mut insert = tx.prepare("INSERT INTO documents(id,doc_id,source,chunk_size,chunk_index,text,tokens,created_at) VALUES(?,?,?,?,?,?,?,?)")?;
            for c in chunks {
                let (doc, index) = split_chunk_id(&c.id);
                insert.execute(params![c.id, doc, c.source, c.chunk_size as i64, index as i64, c.text, tokenizer::tokenize_for_index(&c.text), now])?;
            }
            drop(insert);
            for (q, id) in questions {
                tx.execute("INSERT OR IGNORE INTO questions(question,doc_id,chunk_id,created_at) VALUES(?,?,?,?)", params![q, split_chunk_id(id).0, id, now])?;
            }
            tx.commit()?;
            Ok(())
        })
    }

    pub(crate) fn history(&self, source: Option<String>, version: Option<i64>) -> ApiResult<Value> {
        self.with_reader(|db| {
            if let Some(n) = version {
                let raw: String = db
                    .query_row(
                        "SELECT snapshot FROM document_versions WHERE source=?1 AND version=?2
                    UNION ALL SELECT json_group_array(json_object('id',id,'text',text,'chunk_size',chunk_size)) FROM documents
                    WHERE source=?1 AND ?2=1 AND NOT EXISTS (SELECT 1 FROM document_versions WHERE source=?1) HAVING count(*)>0",
                        params![source, n],
                        |r| r.get(0),
                    )
                    .optional()?
                    .ok_or_else(|| ApiError::not_found("Unknown document version"))?;
                let snapshot: Value = serde_json::from_str(&raw).map_err(|e| ApiError::internal("version snapshot", e))?;
                return Ok(json!({"source":source,"version":n,"chunks":snapshot}));
            }
            let mut q = db.prepare(
                "SELECT source,version,sha256,published,1,revision,display_name FROM publication_heads WHERE ?1 IS NULL OR source=?1
                UNION ALL SELECT source,version,sha256,published,0,revision,display_name FROM document_versions v
                WHERE (?1 IS NULL OR source=?1) AND version<(SELECT max(version) FROM document_versions WHERE source=v.source)
                ORDER BY source, version DESC",
            )?;
            let rows = q
                .query_map([source], |r| {
                    Ok(json!({"source":r.get::<_,String>(0)?,"version":r.get::<_,i64>(1)?,"sha256":r.get::<_,Option<String>>(2)?,"published":r.get::<_,Option<String>>(3)?,"active":r.get::<_,bool>(4)?,"revision":r.get::<_,String>(5)?,"display_name":r.get::<_,String>(6)?,"document_id":r.get::<_,String>(0)?}))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"versions":rows}))
        })
    }

    // Qdrant cleanup is best effort. Validate both channels against one committed snapshot.
    pub(crate) fn filter_live(
        &self,
        docs: &mut Vec<DocumentHit>,
        questions: &mut Vec<QuestionHit>,
    ) -> ApiResult<()> {
        self.with_reader(|db| {
            let tx = db.unchecked_transaction()?;
            let mut check = tx.prepare("SELECT 1 FROM documents WHERE id=? AND text=?")?;
            let mut links = tx.prepare("SELECT 1 FROM questions JOIN documents ON documents.id=questions.chunk_id WHERE question=? AND chunk_id=?")?;
            for hit in docs.iter_mut() {
                if !check.exists(params![hit.doc_id, hit.text])? {
                    hit.doc_id.clear();
                }
            }
            docs.retain(|h| !h.doc_id.is_empty());
            for hit in questions.iter_mut() {
                let mut live = Vec::new();
                for id in &hit.doc_ids {
                    if links.exists(params![hit.question, id])? {
                        live.push(id.clone());
                    }
                }
                hit.doc_ids = live;
            }
            questions.retain(|h| !h.doc_ids.is_empty());
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_vectors_and_question_edges_cannot_reenter_live_results() {
        let temp = tempfile::tempdir().unwrap();
        let db = TenantCorpus::open(&temp.path().join("test.db")).unwrap();
        let chunk = Chunk {
            id: "original".into(),
            source: "policy".into(),
            text: "old".into(),
            chunk_size: 100,
        };
        db.upsert_chunks(&[chunk]).unwrap();
        let current = Chunk {
            id: "now".into(),
            source: "policy".into(),
            text: "active".into(),
            chunk_size: 100,
        };
        db.publish(
            &[("policy".into(), "digest".into(), vec![])],
            &Default::default(),
            &[],
            &[current],
            &[("live".into(), "now".into())],
        )
        .unwrap();
        assert_eq!(
            db.history(Some("policy".into()), Some(1)).unwrap()["chunks"][0]["text"],
            "old"
        );
        let mut docs = ["original", "now"]
            .map(|id| DocumentHit {
                doc_id: id.into(),
                text: "old".into(),
                source: None,
                distance: 0.1,
            })
            .to_vec();
        let mut qs = ["stale", "live"]
            .map(|q| QuestionHit {
                question: q.into(),
                doc_ids: vec!["original".into(), "now".into()],
                distance: 0.1,
            })
            .to_vec();
        db.filter_live(&mut docs, &mut qs).unwrap();
        assert!(docs.is_empty());
        assert_eq!(qs.len(), 1);
        assert_eq!(qs[0].doc_ids, ["now"]);
        db.clear_all().unwrap();
        assert!(!db.has_versions().unwrap());
    }
}
