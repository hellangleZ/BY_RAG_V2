//! Ontology-guided knowledge graph construction (shared by `/graph/build`, URL ingest and jobs).
//! Implemented by Worker A. Public signatures here are frozen by the scaffold.
#![allow(missing_docs)]

use serde::Serialize;

use crate::error::ApiResult;
use crate::state::AppState;

/// Result of an ontology-guided graph build (wire keys match Python `GraphBuildResponse`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OntologyGraphBuildOutcome {
    pub status: String,
    pub total_entities: usize,
    pub total_relations: usize,
    pub unique_entities: usize,
    pub unique_relations: usize,
    pub chunks_processed: usize,
    pub duration_seconds: f64,
    pub ontology_name: String,
    pub ontology_version: String,
    pub ontology_warnings: Vec<String>,
    pub errors: Vec<String>,
}

/// Run ontology-guided extraction + normalization + Neo4j upsert for `text` under `tenant_id`.
/// `source` is stored as the entity `source`/`sources` tag (callers pass `<tenant_id>:<name>` for full files).
pub async fn build_ontology_graph(
    _state: &AppState,
    _tenant_id: &str,
    _text: &str,
    _source: &str,
    _chunk_size: usize,
) -> ApiResult<OntologyGraphBuildOutcome> {
    unimplemented!("worker A")
}
