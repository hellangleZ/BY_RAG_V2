#[path = "parity_b2_support.rs"]
mod parity_b2_support;
use axum::{body::Body, http::Request};
use http_body_util::BodyExt;
use parity_b2_support::{common::Options, B2App};
use serde_json::{json, Value};
use tower::ServiceExt;

async fn stage(app: &B2App, token: &str, s: Value, text: &str) -> Value {
    let (status, r) = app
        .post_multipart(
            "/api/documents/stage",
            Some(token),
            &[
                ("files", Some("policy.txt"), text.as_bytes()),
                (
                    "submissions",
                    None,
                    json!({"policy.txt":s}).to_string().as_bytes(),
                ),
            ],
        )
        .await;
    assert_eq!(status, 200, "{r}");
    r["candidates"][0].clone()
}
async fn post(app: &B2App, token: &str, route: &str, input: Value, expected: u16) -> Value {
    let (s, r) = app
        .post_json(&format!("/api/documents/{route}"), Some(token), input)
        .await;
    assert_eq!(s, expected, "{r}");
    r
}
fn publish(c: &Value, scope: &str, expected: &Value) -> Value {
    json!({"document_id":c["document_id"],"revision_id":c["revision_id"],"scope":scope,"reason":"approved","expected_release_id":expected["release_id"]})
}
async fn hits(app: &B2App, token: &str, scope: &str, at: Option<i64>) -> Vec<Value> {
    let mut b = Request::builder()
        .method("POST")
        .uri("/api/retrieve")
        .header("Content-Type", "application/json")
        .header("Authorization", format!("Bearer {token}"))
        .header("X-Business-Scope", scope);
    if let Some(t) = at {
        b = b.header("X-As-Of-Ms", t);
    }
    let res = app
        .router
        .clone()
        .oneshot(
            b.body(Body::from(
                json!({"question":"policy","use_bm25":true,"auto_route":false,"use_rerank":false})
                    .to_string(),
            ))
            .unwrap(),
        )
        .await
        .unwrap();
    let status = res.status();
    let v: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(status, 200, "{v}");
    v["source_documents"].as_array().unwrap().clone()
}
#[tokio::test]
async fn calendar_scope_rollback_and_same_name_documents() {
    let app = B2App::start(Options::default(), None).await;
    let (_, t, _) = app.register("author").await;
    let a = stage(&app, &t, json!({"note":"v1"}), "policy alpha").await;
    let other = stage(&app, &t, json!({"note":"other"}), "policy beta").await;
    assert_ne!(a["document_id"], other["document_id"]);
    assert!(hits(&app, &t, "global", None).await.is_empty());
    let initial = post(
        &app,
        &t,
        "publish",
        publish(&a, "global", &Value::Null),
        200,
    )
    .await;
    let b = stage(
        &app,
        &t,
        json!({"note":"new terms","document_id":a["document_id"],"base_revision":a["revision_id"]}),
        "policy updated",
    )
    .await;
    post(
        &app,
        &t,
        "publish",
        publish(&b, "global", &Value::Null),
        409,
    )
    .await;
    let local = post(&app, &t, "publish", publish(&b, "eu", &Value::Null), 200).await;
    assert_eq!(
        hits(&app, &t, "eu", None).await[0]["text"],
        "policy updated"
    );
    assert_eq!(hits(&app, &t, "us", None).await[0]["text"], "policy alpha");
    let mut future = publish(&b, "global", &initial);
    future["starts_ms"] = json!(chrono::Utc::now().timestamp_millis() + 86_400_000);
    post(&app, &t, "publish", future, 200).await;
    assert_eq!(
        hits(&app, &t, "global", None).await[0]["document_version"],
        1
    );
    let earlier = local["starts_ms"].as_i64().unwrap();
    // Publish an earlier edition in EU first, then restore the prior EU release.
    let mut schedule = publish(&b, "eu", &local);
    schedule["starts_ms"] = json!(earlier + 10000);
    post(&app, &t, "publish", schedule, 409).await;
    let b2=stage(&app,&t,json!({"note":"correction","document_id":a["document_id"],"base_revision":b["revision_id"]}),"policy correction").await;
    let changed = post(&app, &t, "publish", publish(&b2, "eu", &local), 200).await;
    assert_eq!(
        hits(&app, &t, "eu", None).await[0]["text"],
        "policy correction"
    );
    post(&app, &t, "publish", publish(&b, "eu", &changed), 200).await;
    assert_eq!(
        hits(&app, &t, "eu", None).await[0]["text"],
        "policy updated"
    );
    assert_eq!(
        hits(&app, &t, "eu", Some(changed["starts_ms"].as_i64().unwrap())).await[0]["text"],
        "policy correction"
    );
    post(
        &app,
        &t,
        "publish",
        publish(&other, "global", &Value::Null),
        200,
    )
    .await;
    assert_eq!(hits(&app, &t, "global", None).await.len(), 2);
}

#[tokio::test]
async fn source_revocation_filters_cached_evidence_and_rejects_old_events() {
    let app = B2App::start(Options::default(), None).await;
    let (tenant, t, _) = app.register("bridge").await;
    for name in ["alice", "bobby"] {
        app.state
            .auth
            .create_in_tenant(name, "Secret123!", &tenant)
            .unwrap();
    }
    let a = app.state.auth.issue_token("alice", &tenant).unwrap();
    let b = app.state.auth.issue_token("bobby", &tenant).unwrap();
    let c = stage(
        &app,
        &t,
        json!({"note":"opaque source","origin":"finance","object_key":"item-42"}),
        "policy protected",
    )
    .await;
    post(
        &app,
        &t,
        "publish",
        publish(&c, "global", &Value::Null),
        200,
    )
    .await;
    assert!(hits(&app, &a, "global", None).await.is_empty());
    let expires = chrono::Utc::now().timestamp_millis() + 60000;
    let acl = json!({"document_id":c["document_id"],"origin":"finance","object_key":"item-42","seq":1,"expires_ms":expires,"complete":true,"allow_users":[],"deny_users":["bobby"],"allow_groups":["readers"],"deny_groups":[],"inherited_from":"parent"});
    post(&app, &t, "acl", acl.clone(), 200).await;
    assert!(hits(&app, &a, "global", None).await.is_empty());
    let group = json!({"origin":"finance","group_id":"readers","seq":1,"expires_ms":expires,"members":["alice","bobby"]});
    post(&app, &t, "groups", group.clone(), 200).await;
    let evidence = hits(&app, &a, "global", None).await;
    assert_eq!(evidence.len(), 1);
    assert!(hits(&app, &b, "global", None).await.is_empty());
    let cite = json!({"id":evidence[0]["id"],"passage_revision":evidence[0]["passage_revision"]});
    assert_eq!(
        app.post_json("/api/passage", Some(&a), cite.clone())
            .await
            .0,
        200
    );
    let mut removed = group.clone();
    removed["seq"] = json!(2);
    removed["members"] = json!([]);
    post(&app, &t, "groups", removed, 200).await;
    post(&app, &t, "groups", group, 409).await;
    assert!(hits(&app, &a, "global", None).await.is_empty());
    assert_eq!(app.post_json("/api/passage", Some(&a), cite).await.0, 404);
    let mut expired = acl.clone();
    expired["seq"] = json!(2);
    expired["expires_ms"] = json!(1);
    expired["allow_users"] = json!(["alice"]);
    post(&app, &t, "acl", expired, 200).await;
    post(&app, &t, "acl", acl.clone(), 409).await;
    post(&app, &b, "acl", acl, 409).await;
    assert!(hits(&app, &a, "global", None).await.is_empty());
}
