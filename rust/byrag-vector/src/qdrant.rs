//! Minimal Qdrant REST client: collection guard, upsert, delete, query.

use serde_json::{json, Value};

use crate::config::{validate_collection, QdrantConfig};
use crate::error::VectorError;
use crate::http::{send, status_error};

const SERVICE: &str = "qdrant";

/// Maximum number of points sent in one upsert request.
const UPSERT_CHUNK: usize = 256;

/// A raw Qdrant search result.
#[derive(Debug)]
pub(crate) struct ScoredPoint {
    pub(crate) score: f32,
    pub(crate) payload: Value,
}

/// Build `<base>/collections/<name><suffix>` after re-checking the name.
fn collection_url(config: &QdrantConfig, suffix: &str) -> Result<String, VectorError> {
    let base_url = config
        .base_url
        .as_deref()
        .ok_or(VectorError::NotConfigured("QDRANT_URL"))?;
    validate_collection(&config.collection)?;
    Ok(format!(
        "{base_url}/collections/{}{suffix}",
        config.collection
    ))
}

fn authenticate(
    request: reqwest::RequestBuilder,
    config: &QdrantConfig,
) -> reqwest::RequestBuilder {
    match config.auth_header() {
        Some((name, value)) => request.header(name, value),
        None => request,
    }
}

/// Create the memory collection when it does not exist yet.
///
/// An existing collection is never modified; a `409` from a concurrent creator
/// is accepted. When Qdrant reports the vector size of an existing collection
/// and it differs from [`QdrantConfig::vector_dim`], the call fails instead of
/// letting the first upsert fail later with an opaque error.
pub(crate) async fn ensure_collection(
    http: &reqwest::Client,
    config: &QdrantConfig,
) -> Result<(), VectorError> {
    let url = collection_url(config, "")?;
    let secrets = [config.api_key.as_deref()];
    let request = authenticate(http.get(&url).timeout(config.write_timeout), config);
    let (status, body) = send(request, SERVICE, &secrets).await?;
    if status == reqwest::StatusCode::NOT_FOUND {
        return create_collection(http, config, &url).await;
    }
    if !status.is_success() {
        return Err(status_error(SERVICE, status, &body, &secrets));
    }
    verify_vector_dim(&body, config.vector_dim)
}

async fn create_collection(
    http: &reqwest::Client,
    config: &QdrantConfig,
    url: &str,
) -> Result<(), VectorError> {
    let body = json!({
        "vectors": {"size": config.vector_dim, "distance": "Cosine"}
    });
    let request = authenticate(
        http.put(url).timeout(config.write_timeout).json(&body),
        config,
    );
    let secrets = [config.api_key.as_deref()];
    let (status, response) = send(request, SERVICE, &secrets).await?;
    if status.is_success() || status == reqwest::StatusCode::CONFLICT {
        return Ok(());
    }
    Err(status_error(SERVICE, status, &response, &secrets))
}

/// Fail when an existing collection reports a different vector size.
///
/// Bodies that do not carry a numeric `result.config.params.vectors.size`
/// (named vectors, proxies with other envelopes) are accepted as-is.
fn verify_vector_dim(body: &str, expected: usize) -> Result<(), VectorError> {
    let size = serde_json::from_str::<Value>(body).ok().and_then(|value| {
        value
            .pointer("/result/config/params/vectors/size")
            .and_then(Value::as_u64)
    });
    match size {
        Some(size) if size != expected as u64 => Err(VectorError::Response {
            service: SERVICE,
            reason: format!(
                "collection has vector size {size} but VECTOR_DIM is {expected}; \
                 use a new QDRANT_COLLECTION and re-index"
            ),
        }),
        _ => Ok(()),
    }
}

/// Upsert points (`[{"id", "vector", "payload"}]`), waiting for completion.
pub(crate) async fn upsert_points(
    http: &reqwest::Client,
    config: &QdrantConfig,
    points: &[Value],
) -> Result<(), VectorError> {
    let url = collection_url(config, "/points?wait=true")?;
    let secrets = [config.api_key.as_deref()];
    for chunk in points.chunks(UPSERT_CHUNK) {
        let request = authenticate(
            http.put(&url)
                .timeout(config.write_timeout)
                .json(&json!({"points": chunk})),
            config,
        );
        let (status, body) = send(request, SERVICE, &secrets).await?;
        if !status.is_success() {
            return Err(status_error(SERVICE, status, &body, &secrets));
        }
    }
    Ok(())
}

/// Delete every point matching `filter`, waiting for completion.
pub(crate) async fn delete_points(
    http: &reqwest::Client,
    config: &QdrantConfig,
    filter: &Value,
) -> Result<(), VectorError> {
    let url = collection_url(config, "/points/delete?wait=true")?;
    let secrets = [config.api_key.as_deref()];
    let request = authenticate(
        http.post(&url)
            .timeout(config.write_timeout)
            .json(&json!({"filter": filter})),
        config,
    );
    let (status, body) = send(request, SERVICE, &secrets).await?;
    if !status.is_success() {
        return Err(status_error(SERVICE, status, &body, &secrets));
    }
    Ok(())
}

/// Query nearest points, returning score and payload only.
pub(crate) async fn query_points(
    http: &reqwest::Client,
    config: &QdrantConfig,
    vector: &[f32],
    limit: usize,
    filter: &Value,
) -> Result<Vec<ScoredPoint>, VectorError> {
    let url = collection_url(config, "/points/query")?;
    let secrets = [config.api_key.as_deref()];
    let body = json!({
        "query": vector,
        "limit": limit,
        "filter": filter,
        "with_payload": true,
        "with_vector": false,
    });
    let request = authenticate(http.post(&url).timeout(config.timeout).json(&body), config);
    let (status, response) = send(request, SERVICE, &secrets).await?;
    if !status.is_success() {
        return Err(status_error(SERVICE, status, &response, &secrets));
    }
    parse_query_response(&response)
}

/// Delete every point matching `filter`, waiting for completion.
///
/// Unlike [`delete_points`] this is the caller's contract that the filter is
/// complete: it is used with tenant + workspace (+ `must_not`), never with a
/// bare selector.
pub(crate) async fn delete_by_filter(
    http: &reqwest::Client,
    config: &QdrantConfig,
    filter: &Value,
) -> Result<(), VectorError> {
    let url = collection_url(config, "/points/delete?wait=true")?;
    let secrets = [config.api_key.as_deref()];
    let request = authenticate(
        http.post(&url)
            .timeout(config.write_timeout)
            .json(&json!({"filter": filter})),
        config,
    );
    let (status, body) = send(request, SERVICE, &secrets).await?;
    if !status.is_success() {
        return Err(status_error(SERVICE, status, &body, &secrets));
    }
    Ok(())
}

/// Parse `{"result": {"points": [...]}}` (and the legacy `{"result": [...]}`).
fn parse_query_response(body: &str) -> Result<Vec<ScoredPoint>, VectorError> {
    let value: Value = serde_json::from_str(body).map_err(|error| VectorError::Response {
        service: SERVICE,
        reason: error.to_string(),
    })?;
    let items = value.get("result").and_then(|result| {
        result
            .as_array()
            .or_else(|| result.get("points").and_then(Value::as_array))
    });
    let Some(items) = items else {
        return Err(VectorError::Response {
            service: SERVICE,
            reason: "missing `result` points array".into(),
        });
    };
    Ok(items
        .iter()
        .filter_map(|item| {
            let score = item.get("score").and_then(Value::as_f64)? as f32;
            score.is_finite().then(|| ScoredPoint {
                score,
                payload: item.get("payload").cloned().unwrap_or(Value::Null),
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn config(base_url: Option<&str>, collection: &str) -> QdrantConfig {
        QdrantConfig {
            base_url: base_url.map(str::to_string),
            api_key: None,
            collection: collection.to_string(),
            timeout: Duration::from_secs(1),
            write_timeout: Duration::from_secs(10),
            vector_dim: 1024,
        }
    }

    #[test]
    fn collection_url_requires_configuration_and_valid_name() {
        assert_eq!(
            collection_url(
                &config(Some("http://h:6333"), "byrag_amf_memory"),
                "/points"
            )
            .unwrap(),
            "http://h:6333/collections/byrag_amf_memory/points"
        );
        assert!(matches!(
            collection_url(&config(None, "byrag_amf_memory"), ""),
            Err(VectorError::NotConfigured("QDRANT_URL"))
        ));
        assert!(matches!(
            collection_url(&config(Some("http://h:6333"), "byrag_documents"), ""),
            Err(VectorError::InvalidCollection { .. })
        ));
    }

    #[test]
    fn existing_collection_dimension_is_verified_when_reported() {
        let body =
            r#"{"result":{"config":{"params":{"vectors":{"size":768,"distance":"Cosine"}}}}}"#;
        assert!(verify_vector_dim(body, 1024).is_err());
        assert!(verify_vector_dim(body, 768).is_ok());
        assert!(verify_vector_dim(r#"{"result":{}}"#, 1024).is_ok());
        assert!(verify_vector_dim("not json", 1024).is_ok());
        assert!(verify_vector_dim(
            r#"{"result":{"config":{"params":{"vectors":{"name":{"size":768}}}}}}"#,
            1024
        )
        .is_ok());
    }

    #[test]
    fn query_response_accepts_both_envelopes() {
        let point = |score: f64| json!({"id": "x", "score": score, "payload": {"entry_id": "e1"}});
        let modern = json!({"result": {"points": [point(0.5), point(0.25)]}});
        let legacy = json!({"result": [point(0.5), point(0.25)]});
        for body in [modern.to_string(), legacy.to_string()] {
            let points = parse_query_response(&body).expect("points");
            assert_eq!(points.len(), 2);
            assert_eq!(points[0].score, 0.5);
            assert_eq!(points[1].score, 0.25);
            assert_eq!(points[0].payload["entry_id"], "e1");
        }
    }

    #[test]
    fn query_response_skips_unusable_items() {
        let body = json!({"result": {"points": [
            {"score": 0.9, "payload": {}},
            {"payload": {}},
            {"score": 0.4},
        ]}})
        .to_string();
        let points = parse_query_response(&body).expect("points");
        assert_eq!(points.len(), 2);
        assert_eq!(points[1].payload, Value::Null);
        assert!(parse_query_response(r#"{"status":"ok"}"#).is_err());
        assert!(parse_query_response("[]").is_err());
    }
}
