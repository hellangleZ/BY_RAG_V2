"""Unit tests for auth.py (password hashing, tenant/user store, JWT)."""

import datetime as dt

import pytest
from jose import JWTError


def test_password_hash_roundtrip(fresh_db):
    import auth
    h = auth.hash_password("hunter2")
    assert h != "hunter2"
    assert auth.verify_password("hunter2", h)
    assert not auth.verify_password("wrong", h)


def test_password_long_input_truncation(fresh_db):
    import auth
    # Inputs that share the first 72 bytes are treated as equal by bcrypt.
    base = "a" * 72
    h = auth.hash_password(base + "EXTRA")
    assert auth.verify_password(base + "different-tail", h)


def test_create_user_creates_unique_tenant(fresh_db):
    import auth
    u1 = auth.create_user("alice", "pw1")
    u2 = auth.create_user("bob", "pw2")
    assert u1["tenant_id"] != u2["tenant_id"]
    assert auth.tenant_exists(u1["tenant_id"])


def test_create_user_join_existing_tenant(fresh_db):
    import auth
    u1 = auth.create_user("alice", "pw1")
    u2 = auth.create_user("alice_admin", "pw2", tenant_id=u1["tenant_id"])
    assert u2["tenant_id"] == u1["tenant_id"]


def test_create_user_duplicate_username(fresh_db):
    import auth
    auth.create_user("alice", "pw1")
    with pytest.raises(ValueError, match="already exists"):
        auth.create_user("alice", "pw2")


def test_create_user_unknown_tenant(fresh_db):
    import auth
    with pytest.raises(ValueError, match="Unknown tenant_id"):
        auth.create_user("alice", "pw1", tenant_id="does-not-exist")


def test_create_user_invalid_username(fresh_db):
    import auth
    with pytest.raises(ValueError, match="Invalid username"):
        auth.create_user("ab", "pw1")  # too short
    with pytest.raises(ValueError, match="Invalid username"):
        auth.create_user("has space", "pw1")


def test_authenticate_user(fresh_db):
    import auth
    auth.create_user("alice", "pw1")
    assert auth.authenticate_user("alice", "pw1") is not None
    assert auth.authenticate_user("alice", "bad") is None
    assert auth.authenticate_user("ghost", "pw1") is None


def test_inactive_user_cannot_authenticate(fresh_db):
    import sqlite3
    import auth
    auth.create_user("alice", "pw1")
    # Deactivate directly in the store.
    with sqlite3.connect(auth.get_db_path()) as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE username = ?", ("alice",))
        conn.commit()
    assert auth.authenticate_user("alice", "pw1") is None


def test_jwt_roundtrip(fresh_db):
    import auth
    token = auth.create_access_token({"sub": "alice", "tenant_id": "t1"})
    payload = auth.decode_access_token(token)
    assert payload["sub"] == "alice"
    assert payload["tenant_id"] == "t1"


def test_jwt_expired(fresh_db):
    import auth
    token = auth.create_access_token(
        {"sub": "alice"}, expires_delta=dt.timedelta(seconds=-1)
    )
    with pytest.raises(JWTError):
        auth.decode_access_token(token)


def test_jwt_tampered(fresh_db):
    import auth
    token = auth.create_access_token({"sub": "alice"})
    with pytest.raises(JWTError):
        auth.decode_access_token(token + "tampered")
