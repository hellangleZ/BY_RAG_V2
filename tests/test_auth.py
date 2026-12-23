"""Unit tests for auth.py (password hashing, tenant/user store, JWT).

Note: Passwords must meet strength requirements (8+ chars, uppercase, lowercase, digit).
"""

import datetime as dt

import pytest
from jwt import InvalidTokenError as JWTError

# Valid password for tests (meets strength requirements)
TEST_PASSWORD = "TestPass1"


def test_password_hash_roundtrip(fresh_db):
    import auth
    h = auth.hash_password(TEST_PASSWORD)
    assert h != TEST_PASSWORD
    assert auth.verify_password(TEST_PASSWORD, h)
    assert not auth.verify_password("WrongPass1", h)


def test_password_long_input_truncation(fresh_db):
    import auth
    # Inputs that share the first 72 bytes are treated as equal by bcrypt.
    # Password still needs to meet strength requirements
    base = "Aa1" + "a" * 69  # 72 chars, meets requirements
    h = auth.hash_password(base + "EXTRA")
    assert auth.verify_password(base + "different-tail", h)


def test_create_user_creates_unique_tenant(fresh_db):
    import auth
    u1 = auth.create_user("alice", TEST_PASSWORD)
    u2 = auth.create_user("bob", TEST_PASSWORD)
    assert u1["tenant_id"] != u2["tenant_id"]
    assert auth.tenant_exists(u1["tenant_id"])


def test_create_user_join_existing_tenant(fresh_db):
    import auth
    u1 = auth.create_user("alice", TEST_PASSWORD)
    u2 = auth.create_user("alice_admin", TEST_PASSWORD, tenant_id=u1["tenant_id"])
    assert u2["tenant_id"] == u1["tenant_id"]


def test_create_user_duplicate_username(fresh_db):
    import auth
    auth.create_user("alice", TEST_PASSWORD)
    with pytest.raises(ValueError, match="already exists"):
        auth.create_user("alice", TEST_PASSWORD)


def test_create_user_unknown_tenant(fresh_db):
    import auth
    with pytest.raises(ValueError, match="Unknown tenant_id"):
        auth.create_user("alice", TEST_PASSWORD, tenant_id="does-not-exist")


def test_create_user_invalid_username(fresh_db):
    import auth
    with pytest.raises(ValueError, match="Invalid username"):
        auth.create_user("ab", TEST_PASSWORD)  # too short
    with pytest.raises(ValueError, match="Invalid username"):
        auth.create_user("has space", TEST_PASSWORD)


def test_password_strength_validation(fresh_db):
    """Test that weak passwords are rejected."""
    import auth
    # Too short
    with pytest.raises(ValueError, match="at least 8 characters"):
        auth.hash_password("Short1")
    # No uppercase
    with pytest.raises(ValueError, match="uppercase"):
        auth.hash_password("lowercase1")
    # No lowercase
    with pytest.raises(ValueError, match="lowercase"):
        auth.hash_password("UPPERCASE1")
    # No digit
    with pytest.raises(ValueError, match="digit"):
        auth.hash_password("NoDigitHere")


def test_authenticate_user(fresh_db):
    import auth
    auth.create_user("alice", TEST_PASSWORD)
    assert auth.authenticate_user("alice", TEST_PASSWORD) is not None
    assert auth.authenticate_user("alice", "BadPass123") is None
    assert auth.authenticate_user("ghost", TEST_PASSWORD) is None


def test_inactive_user_cannot_authenticate(fresh_db):
    import sqlite3
    import auth
    auth.create_user("alice", TEST_PASSWORD)
    # Deactivate directly in the store.
    with sqlite3.connect(auth.get_db_path()) as conn:
        conn.execute("UPDATE users SET is_active = 0 WHERE username = ?", ("alice",))
        conn.commit()
    assert auth.authenticate_user("alice", TEST_PASSWORD) is None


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


def test_weak_password_does_not_create_orphan_tenant(fresh_db):
    import auth
    assert auth.count_tenants() == 0
    with pytest.raises(ValueError, match="at least 8 characters"):
        auth.create_user("alice", "weak")
    assert auth.count_tenants() == 0


def test_list_tenant_users_scoped(fresh_db):
    import auth
    u1 = auth.create_user("alice", TEST_PASSWORD, tenant_name="Team A")
    auth.create_user("alice2", TEST_PASSWORD, tenant_id=u1["tenant_id"])
    auth.create_user("bob", TEST_PASSWORD, tenant_name="Team B")

    members = auth.list_tenant_users(u1["tenant_id"])
    assert [m["username"] for m in members] == ["alice", "alice2"]
    assert auth.count_tenants() == 2
