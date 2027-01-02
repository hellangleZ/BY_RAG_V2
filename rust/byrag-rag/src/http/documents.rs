//! Candidate preparation, publishing, delegated ACL and group synchronization.
use super::*;
use crate::corpus::{governed::*, TenantCorpus};
use crate::{ingest_pipeline as ingest, util::blocking};
use std::collections::HashMap;

pub(super) fn request_view(req: &Request, p: &Principal) -> ApiResult<View> {
    let header = |name: &str| {
        req.headers()
            .get(name)
            .map(|h| {
                h.to_str()
                    .map_err(|_| ApiError::unprocessable("Invalid scope header"))
            })
            .transpose()
    };
    let scope = header("x-business-scope")?.unwrap_or("global").to_owned();
    let at = header("x-as-of-ms")?
        .map(|s| {
            s.parse::<i64>()
                .map_err(|_| ApiError::unprocessable("Invalid X-As-Of-Ms"))
        })
        .transpose()?;
    if scope.is_empty() || scope.len() > 96 || at.is_some_and(|t| t > now()) {
        return Err(ApiError::unprocessable(
            "Invalid scope or future query time",
        ));
    }
    Ok(View {
        actor: p.username.clone(),
        scope,
        at,
    })
}

fn identity(req: &Request) -> ApiResult<Principal> {
    let p = caller(req.extensions())?;
    if p.username == crate::auth::ANONYMOUS_TENANT || p.username.is_empty() {
        return Err(ApiError::forbidden("A named account is required"));
    }
    Ok(p)
}
fn db(state: &AppState, p: &Principal) -> ApiResult<Arc<TenantCorpus>> {
    state
        .corpus
        .get(&p.tenant_id, true)?
        .ok_or_else(|| ApiError::internal("open controlled corpus", "missing handle"))
}
#[derive(Deserialize)]
pub(super) struct Preview {
    revision_id: Option<String>,
}
pub(super) async fn catalog(
    State(state): State<Arc<AppState>>,
    Query(q): Query<Preview>,
    req: Request,
) -> ApiResult<Json<Value>> {
    let p = identity(&req)?;
    let Some(db) = state.corpus.get(&p.tenant_id, false)? else {
        return Ok(Json(json!({"revisions":[],"releases":[]})));
    };
    blocking(move || db.catalog(&p.username, q.revision_id))
        .await
        .map(Json)
}

pub(super) async fn stage(
    State(state): State<Arc<AppState>>,
    req: Request,
) -> ApiResult<Json<Value>> {
    let p = identity(&req)?;
    ingest::check_build_rate_limit(&state, &p.tenant_id)?;
    let mut form = ingest::parse_multipart_upload(&state, req).await?;
    if form.files.is_empty() || form.files.len() > crate::build::MAX_DOCUMENTS {
        return Err(ApiError::unprocessable("Invalid batch size"));
    }
    let sizes = ingest::parse_raw_chunk_sizes(form.chunk_sizes_raw.as_deref().unwrap_or("1000"))?;
    let mut batch = Vec::new();
    if form.submissions.len() != form.files.len()
        || !form.expected_revisions.is_empty()
        || form.also_build_graph == Some(true)
    {
        return Err(ApiError::unprocessable(
            "Use one submission per candidate and no shared build options",
        ));
    }
    let mut total = 0;
    let _reservation = crate::corpus::versions::reserve(&state, &p.tenant_id)?;
    for file in form.files {
        let label = form
            .display_names
            .remove(&file.name)
            .unwrap_or_else(|| file.name.clone());
        let input = form.submissions.remove(&file.name).ok_or_else(|| {
            ApiError::unprocessable("Provide submissions with a note for each part")
        })?;
        let digest = sha256_hex(&file.bytes);
        let chunks =
            ingest::extract_and_chunk_blocking(&[(file.name, digest.clone(), file.bytes)], &sizes)
                .await?;
        total += chunks.len();
        if chunks.is_empty() || total > state.config.build.max_chunks {
            return Err(ApiError::unprocessable(
                "Empty document or batch exceeds chunk budget",
            ));
        }
        let pairs = if form.generate_questions.unwrap_or(false) {
            let pairs = crate::build::generate_questions_strict(
                &state.llm,
                &chunks,
                state.config.build.questions_per_chunk,
                state.config.build.question_concurrency,
            )
            .await?;
            if pairs.is_empty() {
                return Err(ApiError::unprocessable("No Q2Q questions generated"));
            }
            pairs
        } else {
            Vec::new()
        };
        let texts: Vec<_> = chunks
            .iter()
            .map(|c| c.text.as_str())
            .chain(pairs.iter().map(|(q, _)| q.as_str()))
            .collect();
        let mut vectors = state.embedding.embed_documents(&texts).await?;
        if vectors.len() != texts.len() {
            return Err(ApiError::upstream("embedding", "Invalid vector count"));
        }
        let mut by_chunk: HashMap<String, Vec<_>> = HashMap::new();
        for ((question, id), v) in pairs.into_iter().zip(vectors.split_off(chunks.len())) {
            by_chunk.entry(id).or_default().push((question, v));
        }
        let chunks = chunks
            .into_iter()
            .zip(vectors)
            .map(|(chunk, vector)| {
                let questions = by_chunk.remove(&chunk.id).unwrap_or_default();
                (chunk, Features { vector, questions })
            })
            .collect();
        batch.push(Indexed {
            input,
            label,
            digest,
            chunks,
        });
    }
    let db = db(&state, &p)?;
    let result = blocking(move || db.submit(&p.username, batch)).await?;
    state.cache.invalidate_tenant(&p.tenant_id);
    Ok(Json(result))
}

use crate::ingest_files::sha256_hex;
macro_rules! action {
    ($handler:ident,$body:ty,$method:ident) => {
        pub(super) async fn $handler(
            State(state): State<Arc<AppState>>,
            req: Request,
        ) -> ApiResult<Json<Value>> {
            let p = identity(&req)?;
            let (parts, body) = req.into_parts();
            let input = read_json::<$body>(parts.headers, body).await?;
            let db = db(&state, &p)?;
            blocking(move || db.$method(&p.username, input))
                .await
                .map(Json)
        }
    };
}
action!(publish, Release, release);
action!(readers, Readers, readers);
action!(acl, Policy, sync_policy);
action!(groups, Group, sync_group);
