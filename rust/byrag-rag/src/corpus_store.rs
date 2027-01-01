//! Tenant corpus epoch and manifest helpers (port of `corpus_store.py` concepts
//! onto the Rust SQLite + Qdrant storage layout).
//!
//! Rust persists chunks in `<TENANT_DATA_ROOT>/<tenant_id>/corpus.sqlite` and vectors
//! in Qdrant collections `byrag_documents` / `byrag_questions` (never signed pickles).
//! This module owns the shared epoch marker (`<tenant_dir>/.corpus.epoch`) so a
//! corpus clear by EITHER a Python API/worker or a Rust API/worker cancels queued
//! `build_corpus` jobs (`corpus_epoch` in the job payload), plus manifest validation
//! and embedding-space identity helpers used by job execution and maintenance.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::error::{ApiError, ApiResult};

/// File name of the per-tenant epoch marker (Python `corpus_store.TenantPaths.epoch`).
pub const EPOCH_FILE_NAME: &str = ".corpus.epoch";
/// Default epoch value before the first clear (`corpus_store.TenantPaths.epoch`).
pub const INITIAL_EPOCH: &str = "initial";

/// Validate a hex UUID-simple segment id (`[a-f0-9]{32}`) used for segment names.
pub fn is_valid_segment_id(part_id: &str) -> bool {
    part_id.len() == 32 && part_id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Path of `<tenant_dir>/.corpus.epoch`.
pub fn epoch_path(tenant_dir: &Path) -> PathBuf {
    tenant_dir.join(EPOCH_FILE_NAME)
}

/// Read the tenant's current epoch (`"initial"` when the file does not exist,
/// matching Python `TenantPaths.epoch()`).
pub fn read_epoch(tenant_dir: &Path) -> String {
    std::fs::read_to_string(epoch_path(tenant_dir))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| INITIAL_EPOCH.to_string())
}

/// Atomically advance the tenant's epoch to a fresh random hex string
/// (mirrors `TenantPaths.advance_epoch`). Returns the new epoch value.
pub fn advance_epoch(tenant_dir: &Path) -> ApiResult<String> {
    std::fs::create_dir_all(tenant_dir).map_err(|err| ApiError::internal("create tenant dir", err))?;
    let next = uuid::Uuid::new_v4().simple().to_string();
    let tmp = tenant_dir.join(format!(".epoch-{next}"));
    std::fs::write(&tmp, next.as_bytes()).map_err(|err| ApiError::internal("write epoch file", err))?;
    std::fs::rename(&tmp, epoch_path(tenant_dir)).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        ApiError::internal("rename epoch file", err)
    })?;
    Ok(next)
}

/// `true` when `expected` is `None` (no epoch constraint) or equals `read_epoch(tenant_dir)`.
pub fn epoch_matches(tenant_dir: &Path, expected: Option<&str>) -> bool {
    match expected.map(str::trim).filter(|s| !s.is_empty()) {
        Some(expected) => read_epoch(tenant_dir) == expected,
        None => true,
    }
}

/// Deterministic embedding-space fingerprint (`corpus_store.embedding_id`):
/// SHA-256 over `[model_type, embedding_model, model_name, api_base, query_prefix, collection_prefix]`
/// (never includes API keys).
pub fn embedding_id(params: &Value, query_prefix_default: &str, collection_prefix: &str) -> String {
    let get = |key: &str| -> String {
        params.get(key).and_then(Value::as_str).unwrap_or("").to_string()
    };
    let qp = params
        .get("query_prefix")
        .and_then(Value::as_str)
        .unwrap_or(query_prefix_default);
    let prefix = if collection_prefix.trim().is_empty() {
        "byrag"
    } else {
        collection_prefix
    };
    let arr = json!([
        get("model_type"),
        get("embedding_model"),
        get("model_name"),
        get("api_base"),
        qp,
        prefix,
    ]);
    let mut bytes = Vec::new();
    write_canonical_json(&arr, &mut bytes);
    let digest = Sha256::digest(&bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn write_canonical_json(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                write_canonical_json(item, out);
            }
            out.push(b']');
        }
        Value::String(s) => {
            out.extend_from_slice(serde_json::to_string(s).unwrap_or_default().as_bytes());
        }
        other => out.extend_from_slice(other.to_string().as_bytes()),
    }
}

/// Copy/merge question -> chunk-id mappings without mutating shared lists
/// (`corpus_store.merge_mappings`): single ids stay strings, multiple ids become
/// deduplicated arrays in first-seen order.
pub fn merge_mappings(target: &Value, incoming: &Value) -> Value {
    let mut out = target.as_object().cloned().unwrap_or_default();
    let Some(incoming_map) = incoming.as_object() else {
        return target.clone();
    };
    for (question, ids) in incoming_map {
        let as_vec = |v: &Value| -> Vec<String> {
            match v {
                Value::String(s) => vec![s.clone()],
                Value::Array(items) => items.iter().filter_map(Value::as_str).map(str::to_string).collect(),
                _ => Vec::new(),
            }
        };
        if !out.contains_key(question) {
            out.insert(question.clone(), ids.clone());
            continue;
        }
        let mut combined = as_vec(&out[question]);
        for id in as_vec(ids) {
            if !combined.contains(&id) {
                combined.push(id);
            }
        }
        let merged = if combined.len() == 1 {
            Value::String(combined.into_iter().next().unwrap_or_default())
        } else {
            serde_json::Value::Array(combined.into_iter().map(Value::String).collect())
        };
        out.insert(question.clone(), merged);
    }
    Value::Object(out)
}

/// Pure metadata consistency validation (`corpus_store._validate`):
/// non-empty documents/questions/batches, unique chunk ids, every question mapped
/// to existing chunk ids. Returns `doc_by_id` map on success or a human-safe message.
pub fn validate_manifest_metadata(
    documents: &[Value],
    questions: &[String],
    batches: &[String],
    mapping: &Value,
) -> Result<(), String> {
    let by_id: HashSet<&str> = documents.iter().filter_map(|d| d.get("id").and_then(Value::as_str)).collect();
    if documents.is_empty() || questions.is_empty() || batches.is_empty() {
        return Err("Incomplete corpus snapshot. Rebuild from the source documents.".to_string());
    }
    if by_id.len() != documents.len() {
        return Err("Duplicate chunk IDs detected. Rebuild from source documents.".to_string());
    }
    let empty = serde_json::Map::new();
    let map_obj = mapping.as_object().unwrap_or(&empty);
    let unique_q: HashSet<&str> = questions.iter().map(String::as_str).collect();
    for q in unique_q {
        let Some(ids) = map_obj.get(q) else {
            return Err("Question mapping does not match the corpus. Rebuild from source documents.".to_string());
        };
        let refs: Vec<&str> = match ids {
            Value::String(s) => vec![s.as_str()],
            Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if refs.is_empty() || refs.iter().any(|id| !by_id.contains(id)) {
            return Err("Question mapping does not match the corpus. Rebuild from source documents.".to_string());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_roundtrip_and_missing_default() {
        let dir = tempfile::tempdir().unwrap();
        let td = dir.path().join("t1");
        assert_eq!(read_epoch(&td), "initial");
        assert!(epoch_matches(&td, None));
        assert!(epoch_matches(&td, Some("initial")));
        let next = advance_epoch(&td).unwrap();
        assert_eq!(next.len(), 32);
        assert_eq!(read_epoch(&td), next);
        assert!(epoch_matches(&td, Some(&next)));
        assert!(!epoch_matches(&td, Some("initial")));
        let later = advance_epoch(&td).unwrap();
        assert_ne!(later, next);
    }

    #[test]
    fn embedding_id_ignores_api_key_and_merges_mappings() {
        let a = json!({"model_type": "openai_compatible", "api_base": "http://x/v1", "embedding_model": "m", "api_key": "k1"});
        let b = json!({"model_type": "openai_compatible", "api_base": "http://x/v1", "embedding_model": "m", "api_key": "k2"});
        assert_eq!(embedding_id(&a, "", "byrag"), embedding_id(&b, "", "byrag"));

        let merged = merge_mappings(
            &json!({"q1": "c1", "q2": "c1"}),
            &json!({"q1": "c2", "q3": "c3", "both": ["x"]}),
        );
        assert_eq!(merged["q1"], json!(["c1", "c2"]));
        assert_eq!(merged["q2"], "c1");
        assert_eq!(merged["q3"], "c3");
    }

    #[test]
    fn manifest_validation_checks_ids_and_mappings() {
        let docs = vec![json!({"id": "a"}), json!({"id": "b"})];
        let map = json!({"q1": "a"});
        assert!(validate_manifest_metadata(&docs, &["q1".into()], &["batch1".into()], &map).is_ok());
        assert!(validate_manifest_metadata(&docs, &["q1".into()], &[], &map).is_err());
        let dup = vec![json!({"id": "a"}), json!({"id": "a"})];
        assert!(validate_manifest_metadata(&dup, &["q1".into()], &["b".into()], &map).is_err());
        let bad_map = json!({"q1": "missing"});
        assert!(validate_manifest_metadata(&docs, &["q1".into()], &["b".into()], &bad_map).is_err());
    }
}
