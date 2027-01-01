# Test-Only OIDC RSA Key Fixtures

These RSA keypairs are **test fixtures only**, generated locally with OpenSSL solely
for `tests/tenant_projection.rs` to sign/verify RS256 JWTs against an in-process
loopback JWKS server on `127.0.0.1:0`.

**Never** use them in production, deployment configurations, or any real identity provider.
