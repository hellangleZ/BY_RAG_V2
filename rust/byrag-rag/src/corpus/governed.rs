//! Tenant-local, access-controlled candidates and an append-only publication timeline.
//! Never put protected content in the unscoped legacy indexes, graph or answer cache.
use super::{Chunk, TenantCorpus};
use crate::{
    error::{ApiError, ApiResult},
    tokenizer,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

pub(crate) const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS controlled_docs(
 id TEXT PRIMARY KEY, owner TEXT NOT NULL, origin TEXT, object_key TEXT, client_key TEXT,
 readers TEXT NOT NULL DEFAULT '[]', policy TEXT, acl_seq INTEGER NOT NULL DEFAULT 0,
 UNIQUE(owner,client_key), UNIQUE(owner,origin,object_key));
CREATE TABLE IF NOT EXISTS revisions(
 id TEXT PRIMARY KEY, doc TEXT NOT NULL, ordinal INTEGER NOT NULL, label TEXT NOT NULL,
 parent TEXT, author TEXT NOT NULL, digest TEXT NOT NULL, note TEXT NOT NULL, submitted INTEGER NOT NULL,
 UNIQUE(doc,ordinal));
CREATE TABLE IF NOT EXISTS revision_chunks(
 id TEXT PRIMARY KEY, rev TEXT NOT NULL, body TEXT NOT NULL, features TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_by_revision ON revision_chunks(rev);
CREATE VIRTUAL TABLE IF NOT EXISTS revision_fts USING fts5(tokens);
CREATE TABLE IF NOT EXISTS releases(
 id TEXT PRIMARY KEY, doc TEXT NOT NULL, rev TEXT NOT NULL, scope TEXT NOT NULL,
 starts INTEGER NOT NULL, ends INTEGER, actor TEXT NOT NULL, reason TEXT NOT NULL, recorded INTEGER NOT NULL,
 UNIQUE(doc,scope,starts));
CREATE TABLE IF NOT EXISTS directory_groups(
 owner TEXT NOT NULL, origin TEXT NOT NULL, group_id TEXT NOT NULL, seq INTEGER NOT NULL,
 expires INTEGER NOT NULL, members TEXT NOT NULL, PRIMARY KEY(owner,origin,group_id));
"#;

pub(crate) fn now() -> i64 {
    chrono::Utc::now().timestamp_millis()
}
fn uid() -> String {
    uuid::Uuid::new_v4().to_string()
}
fn absent() -> ApiError {
    ApiError::not_found("Document or revision unavailable")
}
fn check(ok: bool, msg: &str) -> ApiResult<()> {
    if ok {
        Ok(())
    } else {
        Err(ApiError::unprocessable(msg))
    }
}

#[derive(Clone, Default, Debug)]
pub(crate) struct View {
    pub actor: String,
    pub scope: String,
    pub at: Option<i64>,
}
tokio::task_local! { pub(crate) static VIEW: View; }
pub(crate) fn view() -> View {
    VIEW.try_with(Clone::clone).unwrap_or_default()
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct Submission {
    pub document_id: Option<String>,
    pub base_revision: Option<String>,
    pub client_key: Option<String>,
    pub note: String,
    pub origin: Option<String>,
    pub object_key: Option<String>,
}
pub(crate) struct Indexed {
    pub label: String,
    pub digest: String,
    pub chunks: Vec<(Chunk, Features)>,
    pub input: Submission,
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Features {
    pub vector: Vec<f32>,
    pub questions: Vec<(String, Vec<f32>)>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Release {
    pub document_id: String,
    pub revision_id: String,
    pub scope: String,
    pub expected_release_id: Option<String>,
    pub starts_ms: Option<i64>,
    pub ends_ms: Option<i64>,
    pub reason: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Policy {
    pub document_id: String,
    pub origin: String,
    pub object_key: String,
    pub seq: i64,
    pub expires_ms: i64,
    pub complete: bool,
    pub content_sha256: Option<String>,
    pub allow_users: Vec<String>,
    pub deny_users: Vec<String>,
    pub allow_groups: Vec<String>,
    pub deny_groups: Vec<String>,
    pub inherited_from: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Readers {
    pub document_id: String,
    pub expected_seq: i64,
    pub readers: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Group {
    pub origin: String,
    pub group_id: String,
    pub seq: i64,
    pub expires_ms: i64,
    pub members: Vec<String>,
}

impl Policy {
    fn permits(&self, db: &Connection, owner: &str, actor: &str, clock: i64) -> ApiResult<bool> {
        if !self.complete || self.expires_ms <= clock || self.deny_users.iter().any(|u| u == actor)
        {
            return Ok(false);
        }
        let mut allow = self.allow_users.iter().any(|u| u == actor);
        for group in self.deny_groups.iter().chain(&self.allow_groups) {
            let Some((expires, members)) = db.query_row("SELECT expires,members FROM directory_groups WHERE owner=? AND origin=? AND group_id=?", params![owner, self.origin, group], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))).optional()? else { return Ok(false) };
            if expires <= clock {
                return Ok(false);
            }
            if serde_json::from_str::<HashSet<String>>(&members)?.contains(actor) {
                if self.deny_groups.contains(group) {
                    return Ok(false);
                }
                allow = true;
            }
        }
        Ok(allow)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Allowed {
    pub doc: String,
    pub revision: String,
    pub release: String,
    pub label: String,
    pub version: i64,
    pub scope: String,
    pub starts: i64,
    pub ends: Option<i64>,
}
pub(crate) type Selection = HashMap<String, Allowed>;

impl TenantCorpus {
    pub(crate) fn controlled(&self) -> ApiResult<bool> {
        self.with_reader(|db| {
            Ok(db
                .prepare("SELECT 1 FROM controlled_docs LIMIT 1")?
                .exists([])?)
        })
    }
    pub(crate) fn submit(&self, actor: &str, batch: Vec<Indexed>) -> ApiResult<Value> {
        self.with_writer(|db| {
            let tx = db.unchecked_transaction()?;
            let mut created = Vec::new();
            for entry in batch {
                let s = entry.input;
                check(!s.note.trim().is_empty() && s.note.len() <= 2048, "Provide a change note")?;
                let doc = if let Some(doc) = s.document_id {
                    let base = s.base_revision.ok_or_else(|| ApiError::conflict("A revision requires its parent"))?;
                    let matched = tx.prepare("SELECT 1 FROM controlled_docs d JOIN revisions r ON r.doc=d.id WHERE d.id=? AND d.owner=? AND r.id=?")?.exists(params![doc, actor, base])?;
                    if !matched {
                        return Err(absent());
                    }
                    check(s.origin.is_none() && s.object_key.is_none(), "Cannot change the origin of an existing document")?;
                    if tx.prepare("SELECT 1 FROM revisions WHERE id=? AND digest=? AND label=?")?.exists(params![base, entry.digest, entry.label])? {
                        return Err(ApiError::conflict("Content unchanged from base revision"));
                    }
                    (doc, Some(base))
                } else {
                    check(s.base_revision.is_none(), "Missing document_id")?;
                    check(matches!((&s.origin, &s.object_key), (None, None) | (Some(_), Some(_))) && s.origin.as_ref().is_none_or(|v| !v.trim().is_empty()) && s.object_key.as_ref().is_none_or(|v| !v.trim().is_empty()), "Provide origin and object_key together")?;
                    let id = uid();
                    if tx.execute("INSERT OR IGNORE INTO controlled_docs(id,owner,origin,object_key,client_key) VALUES(?,?,?,?,?)", params![id, actor, s.origin, s.object_key,s.client_key])? == 0 {
                        return Err(ApiError::conflict("Source object already exists. Select its document_id."));
                    }
                    (id, None)
                };
                let number: i64 = tx.query_row("SELECT coalesce(max(ordinal),0)+1 FROM revisions WHERE doc=?", [&doc.0], |r| r.get(0))?;
                let revision = uid();
                tx.execute("INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?,?)", params![revision, doc.0, number, entry.label, doc.1, actor, entry.digest, s.note, now()])?;
                for (i, (chunk, features)) in entry.chunks.into_iter().enumerate() {
                    let id = format!("controlled:{revision}:{i}");
                    tx.execute("INSERT INTO revision_chunks VALUES(?,?,?,?)", params![id, revision, chunk.text, serde_json::to_string(&features)?])?;
                    tx.execute("INSERT INTO revision_fts(rowid,tokens) VALUES(?,?)", params![tx.last_insert_rowid(), tokenizer::tokenize_for_index(&chunk.text)])?;
                }
                created.push(json!({"document_id":doc.0,"revision_id":revision,"version":number,"display_name":entry.label,"sha256":entry.digest,"state":"candidate"}));
            }
            tx.commit()?;
            Ok(json!({"candidates":created}))
        })
    }

    pub(crate) fn release(&self, actor: &str, input: Release) -> ApiResult<Value> {
        self.with_writer(|db| {
            let tx = db.unchecked_transaction()?;
            let clock = now();
            let starts = input.starts_ms.unwrap_or(clock);
            check(starts >= clock && input.ends_ms.is_none_or(|e| e > starts), "Invalid effective interval or backdated start")?;
            check(!input.scope.trim().is_empty() && input.scope.len() <= 96 && input.scope.is_ascii() && input.scope.trim() == input.scope && !input.reason.trim().is_empty(), "Provide a scope and release reason")?;
            let parent: Option<String> = tx.query_row("SELECT parent FROM revisions r JOIN controlled_docs d ON d.id=r.doc WHERE r.id=? AND d.id=? AND d.owner=?", params![input.revision_id, input.document_id, actor], |r| r.get(0)).optional()?.ok_or_else(absent)?;
            let prev = tx.query_row("SELECT id,rev,starts FROM releases WHERE doc=? AND scope=? ORDER BY starts DESC LIMIT 1", params![input.document_id, input.scope], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?))).optional()?;
            if prev.as_ref().map(|p| &p.0) != input.expected_release_id.as_ref() || prev.as_ref().is_some_and(|p| p.2 >= starts) {
                return Err(ApiError::conflict("Stale release or overlapping schedule. Review the timeline."));
            }
            if let Some((_, prior, _)) = &prev {
                let rollback = tx.prepare("SELECT 1 FROM releases WHERE doc=? AND scope=? AND rev=?")?.exists(params![input.document_id, input.scope, input.revision_id])?;
                if input.revision_id == *prior || (!rollback && parent.as_ref() != Some(prior)) {
                    return Err(ApiError::conflict("Candidate does not descend from the selected edition"));
                }
            }
            let id = uid();
            tx.execute("INSERT INTO releases VALUES(?,?,?,?,?,?,?,?,?)", params![id, input.document_id, input.revision_id, input.scope, starts, input.ends_ms, actor, input.reason, clock])?;
            tx.commit()?;
            Ok(json!({"release_id":id,"starts_ms":starts,"scope":input.scope,"revision_id":input.revision_id}))
        })
    }

    pub(crate) fn sync_policy(&self, actor: &str, p: Policy) -> ApiResult<Value> {
        check(p.seq > 0, "Invalid sequence")?;
        self.with_writer(|db| {
            if db.execute("UPDATE controlled_docs SET policy=?,acl_seq=? WHERE owner=? AND id=? AND origin=? AND object_key=? AND acl_seq<?", params![serde_json::to_string(&p)?, p.seq, actor, p.document_id, p.origin, p.object_key, p.seq])? != 1 {
                return Err(ApiError::conflict("Unknown object or stale ACL sequence"));
            }
            Ok(json!({"applied":true,"seq":p.seq}))
        })
    }
    pub(crate) fn readers(&self, actor: &str, input: Readers) -> ApiResult<Value> {
        self.with_writer(|db| {
            if db.execute("UPDATE controlled_docs SET readers=?,acl_seq=acl_seq+1 WHERE owner=? AND id=? AND origin IS NULL AND acl_seq=?", params![serde_json::to_string(&input.readers)?, actor, input.document_id, input.expected_seq])? != 1 {
                return Err(ApiError::conflict("Unknown document, external ACL or stale permission revision"));
            }
            Ok(json!({"seq":input.expected_seq+1}))
        })
    }

    pub(crate) fn sync_group(&self, actor: &str, g: Group) -> ApiResult<Value> {
        check(
            g.seq > 0 && !g.group_id.is_empty() && !g.origin.is_empty(),
            "Invalid group",
        )?;
        self.with_writer(|db| {
            if db.execute("INSERT INTO directory_groups VALUES(?,?,?,?,?,?) ON CONFLICT(owner,origin,group_id) DO UPDATE SET seq=excluded.seq,expires=excluded.expires,members=excluded.members WHERE excluded.seq>directory_groups.seq", params![actor, g.origin, g.group_id, g.seq, g.expires_ms, serde_json::to_string(&g.members)?])? != 1 {
                return Err(ApiError::conflict("Stale group sequence"));
            }
            Ok(json!({"applied":true,"seq":g.seq}))
        })
    }

    pub(crate) fn selection(&self, v: &View) -> ApiResult<Selection> {
        if v.actor.is_empty() || v.actor == "anonymous" {
            return Ok(HashMap::new());
        }
        self.with_reader(|db| {
            let tx = db.unchecked_transaction()?;
            let clock = now();
            let at = v.at.unwrap_or(clock);
            let mut stmt = tx.prepare(
                "WITH timeline AS (
 SELECT *,lead(starts) OVER(PARTITION BY doc,scope ORDER BY starts) AS next_start
 FROM releases WHERE scope=?1 OR scope='global')
 SELECT t.doc,t.rev,t.id,r.label,r.ordinal,t.scope,t.starts,
 CASE WHEN t.ends IS NULL THEN next_start WHEN next_start IS NULL THEN t.ends ELSE min(t.ends,next_start) END,
 d.owner,d.origin,d.policy,d.readers,r.digest FROM timeline t JOIN revisions r ON t.rev=r.id JOIN controlled_docs d ON d.id=t.doc
 WHERE t.starts<=?2 AND (next_start IS NULL OR ?2<next_start) AND (t.ends IS NULL OR ?2<t.ends)
 ORDER BY t.scope='global' DESC",
            )?;
            let mut rows = stmt.query(params![v.scope, at])?;
            let mut result = HashMap::new();
            while let Some(row) = rows.next()? {
                let owner: String = row.get(8)?;
                let origin: Option<String> = row.get(9)?;
                let raw: Option<String> = row.get(10)?;
                if origin.is_some() {
                    let Some(raw) = raw else { continue };
                    let policy=serde_json::from_str::<Policy>(&raw)?;
                    let digest:String=row.get(12)?;
                    if policy.content_sha256.as_ref().is_some_and(|hash|*hash!=digest) || !policy.permits(&tx, &owner, &v.actor, clock)? {
                        continue;
                    }
                } else if owner != v.actor && !serde_json::from_str::<HashSet<String>>(&row.get::<_, String>(11)?)?.contains(&v.actor) {
                    continue;
                }
                let item = Allowed {
                    doc: row.get(0)?,
                    revision: row.get(1)?,
                    release: row.get(2)?,
                    label: row.get(3)?,
                    version: row.get(4)?,
                    scope: row.get(5)?,
                    starts: row.get(6)?,
                    ends: row.get(7)?,
                };
                if result.insert(item.doc.clone(), item.clone()).is_some_and(|old: Allowed| old.scope == item.scope) {
                    return Err(ApiError::conflict("Conflicting effective releases"));
                }
            }
            Ok(result.into_values().map(|a| (a.revision.clone(), a)).collect())
        })
    }
}

fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    let (dot, x, y) = a.iter().zip(b).fold((0., 0., 0.), |(dot, x, y), (&l, &r)| {
        let (l, r) = (l as f64, r as f64);
        (dot + l * r, x + l * l, y + r * r)
    });
    (x * y > 0.).then(|| 1. - dot / (x * y).sqrt())
}

impl TenantCorpus {
    pub(crate) fn catalog(&self, actor: &str, preview: Option<String>) -> ApiResult<Value> {
        self.with_reader(|db| {
            if let Some(id) = preview {
                let mut stmt = db.prepare("SELECT c.body FROM revision_chunks c JOIN revisions r ON r.id=c.rev JOIN controlled_docs d ON r.doc=d.id WHERE d.owner=? AND d.origin IS NULL AND c.rev=? ORDER BY c.rowid")?;
                let chunks = stmt.query_map(params![actor, id], |r| r.get::<_, String>(0))?.collect::<Result<Vec<_>, _>>()?;
                if chunks.is_empty() {
                    return Err(absent());
                }
                return Ok(json!({"chunks":chunks}));
            }
            let mut q = db.prepare("SELECT d.id,r.id,r.ordinal,r.parent,r.label,r.author,r.digest,r.note,r.submitted,d.origin,d.object_key,d.acl_seq,d.readers,d.client_key FROM revisions r JOIN controlled_docs d ON d.id=r.doc WHERE d.owner=? ORDER BY r.rowid DESC")?;
            let rows = q
                .query_map([actor], |r| {
                    Ok(json!({"document_id":r.get::<_,String>(0)?,"revision_id":r.get::<_,String>(1)?,"version":r.get::<_,i64>(2)?,"parent":r.get::<_,Option<String>>(3)?,"display_name":r.get::<_,String>(4)?,"author":r.get::<_,String>(5)?,"sha256":r.get::<_,String>(6)?,"note":r.get::<_,String>(7)?,"submitted_ms":r.get::<_,i64>(8)?,"origin":r.get::<_,Option<String>>(9)?,"object_key":r.get::<_,Option<String>>(10)?,"acl_seq":r.get::<_,i64>(11)?,"client_key":r.get::<_,Option<String>>(13)?,"readers":serde_json::from_str::<Vec<String>>(&r.get::<_,String>(12)?).unwrap_or_default()}))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            let mut q = db.prepare("SELECT id,doc,rev,scope,starts,ends,actor,reason,recorded FROM releases WHERE actor=? ORDER BY starts DESC")?;
            let timeline = q
                .query_map([actor], |r| Ok(json!({"release_id":r.get::<_,String>(0)?,"document_id":r.get::<_,String>(1)?,"revision_id":r.get::<_,String>(2)?,"scope":r.get::<_,String>(3)?,"starts_ms":r.get::<_,i64>(4)?,"ends_ms":r.get::<_,Option<i64>>(5)?,"actor":r.get::<_,String>(6)?,"reason":r.get::<_,String>(7)?,"recorded_ms":r.get::<_,i64>(8)?})))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(json!({"revisions":rows,"releases":timeline}))
        })
    }

    pub(crate) fn resolve_controlled(&self, id: &str, v: &View) -> ApiResult<Chunk> {
        let selected = self.selection(v)?;
        let item = selected
            .get(id.split(':').nth(1).unwrap_or(""))
            .ok_or_else(absent)?;
        self.with_reader(|db| {
            let text = db
                .query_row(
                    "SELECT body FROM revision_chunks WHERE id=? AND rev=?",
                    params![id, item.revision],
                    |r| r.get(0),
                )
                .optional()?
                .ok_or_else(absent)?;
            Ok(Chunk {
                id: id.to_owned(),
                source: item.label.clone(),
                text,
                chunk_size: 0,
            })
        })
    }

    pub(crate) fn search_selected(
        &self,
        selected: &Selection,
        question: &str,
        vector: Option<&[f32]>,
        bm25: bool,
        limit: usize,
    ) -> ApiResult<Vec<crate::fusion::Channel>> {
        use crate::fusion::{Channel, ChannelHit};
        self.with_reader(|db| {
            let mut dense = Vec::new();
            let mut queries = Vec::new();
            let mut lexical = Vec::new();
            let mut chunks = db.prepare("SELECT id,body,features FROM revision_chunks WHERE rev=?")?;
            let mut fts = db.prepare("SELECT c.id,c.body,bm25(revision_fts) FROM revision_fts JOIN revision_chunks c ON c.rowid=revision_fts.rowid WHERE revision_fts MATCH ? AND c.rev=? ORDER BY 3 LIMIT ?")?;
            let terms = tokenizer::build_match_queries(question);
            for a in selected.values() {
                if let Some(qv) = vector {
                    let mut rows = chunks.query([&a.revision])?;
                    while let Some(r) = rows.next()? {
                        let features: Features = serde_json::from_str(&r.get::<_, String>(2)?)?;
                        let id: String = r.get(0)?;
                        let text: String = r.get(1)?;
                        let hit = || ChannelHit::new(id.clone(), text.clone(), Some(a.label.clone()));
                        if let Some(dist) = cosine(qv, &features.vector) {
                            dense.push((dist, hit().with_distance(dist)))
                        }
                        if let Some(dist) = features.questions.iter().filter_map(|(_, v)| cosine(qv, v)).min_by(f64::total_cmp) {
                            queries.push((dist, hit().with_question_distance(dist)))
                        }
                    }
                }
                if bm25 {
                    for expr in &terms {
                        let mut rows = fts.query(params![expr, a.revision, limit as i64])?;
                        let mut matched = false;
                        while let Some(r) = rows.next()? {
                            let score: f64 = r.get(2)?;
                            lexical.push((score, ChannelHit::new(r.get::<_, String>(0)?, r.get::<_, String>(1)?, Some(a.label.clone())).with_bm25_score(-score)));
                            matched = true;
                        }
                        if matched {
                            break;
                        }
                    }
                }
            }
            let mut out = Vec::new();
            for (name, mut items) in [("document_vector", dense), ("question_vector", queries), ("bm25", lexical)] {
                items.sort_by(|a, b| a.0.total_cmp(&b.0));
                if !items.is_empty() {
                    out.push(Channel { name, weight: 1., hits: items.into_iter().take(limit).map(|(_, h)| h).collect() })
                }
            }
            Ok(out)
        })
    }
}

impl TenantCorpus {
    pub(crate) fn visible_count(&self, revision: &str) -> ApiResult<usize> {
        self.with_reader(|db| {
            Ok(db.query_row(
                "SELECT count(*) FROM revision_chunks WHERE rev=?",
                [revision],
                |row| row.get::<_, i64>(0),
            )? as usize)
        })
    }
}
