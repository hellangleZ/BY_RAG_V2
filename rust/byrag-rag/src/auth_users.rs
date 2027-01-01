//! Tenant member operations on AuthStore. Owned by Worker B.
#![allow(dead_code)]
#![allow(unused_variables)]
#![allow(missing_docs)]
use crate::error::ApiResult;
use crate::auth::UserPublic;

impl crate::auth::AuthStore {
    pub fn create_in_tenant(&self, _username: &str, _password: &str, _tenant_id: &str) -> ApiResult<UserPublic> {
        unimplemented!("worker B")
    }
    pub fn list_tenant_users(&self, _tenant_id: &str) -> ApiResult<Vec<serde_json::Value>> {
        unimplemented!("worker B")
    }
    pub fn tenant_name(&self, _tenant_id: &str) -> ApiResult<Option<String>> {
        unimplemented!("worker B")
    }
}
