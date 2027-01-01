//! Per-tenant locks and metadata. Owned by Worker B.
#![allow(dead_code)]
#![allow(unused_variables)]
#![allow(missing_docs)]
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct TenantDataRegistry;
impl TenantDataRegistry {
    pub fn new(_root: PathBuf) -> Self { Self }
}
