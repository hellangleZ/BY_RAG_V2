//! Publish an approved fact as evidence. No extraction, implicit endpoints or fallback ontology.
use super::*;
use crate::graph::graph_ops;
use crate::graph::graph_store::GraphApiResult;
use crate::http_projection::ProjectionAuth;
use crate::ontology::{NormalizedEntity, NormalizedRelation};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashSet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Endpoint {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    attributes: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fact {
    entry_id: String,
    schema_revision: String,
    subject: Endpoint,
    relation: String,
    object: Endpoint,
    #[serde(default = "preview")]
    dry_run: bool,
}

fn preview() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Retraction {
    entry_id: String,
}

fn revision(ont: &Ontology) -> String {
    format!(
        "{:x}",
        Sha256::digest(ont.to_value().to_string().as_bytes())
    )
}

fn declared_schema(state: &AppState, tenant: &str) -> ApiResult<Ontology> {
    let path = state.tenant_data.tenant_dir(tenant)?.join("ontology.json");
    let raw = std::fs::read(path)
        .map_err(|_| ApiError::conflict("Save a tenant ontology before publishing facts"))?;
    let ont: Ontology =
        serde_json::from_slice(&raw).map_err(|_| ApiError::conflict("Invalid tenant ontology"))?;
    let names: HashSet<_> = ont.entity_types.iter().map(|et| et.name.as_str()).collect();
    let relations: HashSet<_> = ont
        .relation_types
        .iter()
        .map(|rt| rt.name.as_str())
        .collect();
    if ont.name.trim().is_empty()
        || ont.version.trim().is_empty()
        || names.is_empty()
        || relations.is_empty()
        || names.len() != ont.entity_types.len()
        || relations.len() != ont.relation_types.len()
        || names
            .iter()
            .chain(&relations)
            .any(|k| k.trim().is_empty() || k.trim() != *k || k.chars().any(char::is_control))
        || ont.entity_types.iter().any(|et| {
            et.properties
                .iter()
                .any(|k| k.trim().is_empty() || k.trim() != k)
        })
        || ont.relation_types.iter().any(|r| {
            r.source_types
                .iter()
                .chain(&r.target_types)
                .any(|k| !names.contains(k.as_str()))
        })
    {
        return Err(ApiError::conflict("Ambiguous or invalid tenant ontology"));
    }
    Ok(ont)
}

fn entity(ep: Endpoint, ont: &Ontology) -> ApiResult<NormalizedEntity> {
    validate_name(&ep.name)?;
    if ep.name != ep.name.trim() || ep.name.chars().any(char::is_control) {
        return Err(ApiError::unprocessable("Canonical entity name required"));
    }
    let def = ont
        .entity_types
        .iter()
        .find(|et| et.name == ep.kind)
        .ok_or_else(|| ApiError::unprocessable("Unknown entity type"))?;
    for (k, v) in &ep.attributes {
        if !def.properties.contains(k)
            || v.trim().is_empty()
            || v.chars().count() > 512
            || v.chars().any(char::is_control)
            || !crate::graph::ontology_validate::is_plausible_attribute_value(k, v)
        {
            return Err(ApiError::unprocessable(
                "Unknown or invalid entity attribute",
            ));
        }
    }
    Ok(NormalizedEntity {
        name: ep.name,
        entity_type: ep.kind,
        description: String::new(),
        aliases: vec![],
        attributes: ep
            .attributes
            .into_iter()
            .map(|(k, v)| (k, Value::String(v)))
            .collect(),
    })
}

fn validate(fact: Fact, ont: &Ontology) -> ApiResult<([NormalizedEntity; 2], NormalizedRelation)> {
    if fact.schema_revision != revision(ont) {
        return Err(ApiError::conflict(
            "Ontology revision changed. Review and resubmit.",
        ));
    }
    let from = entity(fact.subject, ont)?;
    let to = entity(fact.object, ont)?;
    let r = ont
        .relation_types
        .iter()
        .find(|r| r.name == fact.relation)
        .ok_or_else(|| ApiError::unprocessable("Unknown relation type"))?;
    // Even for a lenient document extractor, AMF facts need an explicit domain AND range.
    if !r.source_types.contains(&from.entity_type)
        || !r.target_types.contains(&to.entity_type)
        || from.name == to.name
    {
        return Err(ApiError::unprocessable(
            "Invalid domain, range or self-reference",
        ));
    }
    let relation = NormalizedRelation {
        source: from.name.clone(),
        relation: r.name.clone(),
        target: to.name.clone(),
        description: String::new(),
        confidence: 1.0,
    };
    Ok(([from, to], relation))
}

fn source(parts: &axum::http::request::Parts, entry: &str) -> ApiResult<String> {
    let projection = parts
        .extensions
        .get::<ProjectionAuth>()
        .filter(|p| p.source == ProjectionAuth::SERVICE_KEY)
        .and_then(|p| p.external_tenant_id.as_deref())
        .ok_or_else(|| ApiError::forbidden("A tenant projection service is required"))?;
    let ws = parts
        .headers
        .get("X-Workspace-Id")
        .and_then(|v| v.to_str().ok())
        .filter(|w| !w.trim().is_empty())
        .ok_or_else(|| ApiError::unprocessable("Workspace required"))?;
    if entry.is_empty()
        || entry.len() > 128
        || !entry
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b))
    {
        return Err(ApiError::unprocessable("Invalid fact origin"));
    }
    let scope = Sha256::digest(json!([projection, ws]).to_string().as_bytes());
    Ok(format!("amf:{scope:x}:{entry}"))
}

pub(super) async fn schema(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> ApiResult<Json<Value>> {
    let p = caller(&request)?;
    let ont = declared_schema(&state, &p.tenant_id)?;
    let allowed: Vec<_> = ont
        .relation_types
        .iter()
        .filter(|r| !r.source_types.is_empty() && !r.target_types.is_empty())
        .collect();
    Ok(Json(
        json!({"name":ont.name,"version":ont.version,"schema_revision":revision(&ont),
        "strict_mode":true,"entity_types":ont.entity_types,"relation_types":allowed}),
    ))
}

pub(super) async fn publish(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> GraphApiResult<Json<Value>> {
    let p = caller(&request)?;
    let (parts, body) = request.into_parts();
    let fact: Fact = read_strict_json(&parts.headers, body).await?;
    let key = source(&parts, &fact.entry_id)?;
    require_tenant_rate_limit(&state, &p.tenant_id, "rate:graph:publish", 120)?;
    let lock = state.tenant_data.tenant_lock(&p.tenant_id)?;
    let _guard = lock.lock().await;
    let ont = declared_schema(&state, &p.tenant_id)?;
    let dry_run = fact.dry_run;
    let digest = fact.schema_revision.clone();
    let (nodes, edge) = validate(fact, &ont)?;
    if !dry_run {
        require_neo4j(&state)?;
        let tag = format!("{}@{}", ont.name, ont.version);
        graph_ops::write_chunk(
            &state,
            &p.tenant_id,
            &key,
            0,
            &nodes,
            &[edge],
            &tag,
            &digest,
        )
        .await?;
    }
    Ok(Json(
        json!({"validated":true,"published":!dry_run,"source":key,"schema_revision":digest}),
    ))
}

pub(super) async fn retract(
    State(state): State<Arc<AppState>>,
    request: Request,
) -> GraphApiResult<Json<Value>> {
    let p = caller(&request)?;
    let (parts, body) = request.into_parts();
    let fact: Retraction = read_strict_json(&parts.headers, body).await?;
    let key = source(&parts, &fact.entry_id)?;
    require_tenant_rate_limit(&state, &p.tenant_id, "rate:graph:retract", 120)?;
    require_neo4j(&state)?;
    let lock = state.tenant_data.tenant_lock(&p.tenant_id)?;
    let _guard = lock.lock().await;
    graph_ops::remove_source(&state, &p.tenant_id, &key).await?;
    Ok(Json(json!({"retracted":true,"source":key})))
}
