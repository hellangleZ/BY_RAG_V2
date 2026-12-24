"""Authentication and tenant/user management.

Provides:
    * A small SQLite-backed store for tenants and users.
    * Password hashing/verification (bcrypt).
    * JWT access-token creation/decoding (PyJWT).
    * FastAPI dependencies used to protect endpoints and resolve the calling
      user's tenant.

The database location can be overridden with the ``AUTH_DB_PATH`` environment
variable (useful for tests). The JWT signing secret comes from
``AUTH_SECRET_KEY``; a random per-process fallback is used when it is not set,
and a warning is logged once so it is not silently relied upon in production.
"""

import os
import re
import uuid
import sqlite3
import secrets
import logging
import datetime as _dt
from contextlib import contextmanager
from typing import List, Optional

import bcrypt
import jwt
from jwt import InvalidTokenError as JWTError
from pydantic import BaseModel
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

logger = logging.getLogger(__name__)

# --- Configuration --------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DB_PATH = os.path.join(BASE_DIR, "auth.db")

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

# Random per-process fallback secret, used only when AUTH_SECRET_KEY is unset.
_EPHEMERAL_SECRET = secrets.token_urlsafe(64)
_EPHEMERAL_WARNED = False

# bcrypt only hashes the first 72 bytes of the input.
_BCRYPT_MAX_BYTES = 72

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.@+-]{3,64}$")

# Password requirements
_PASSWORD_MIN_LENGTH = 8
_PASSWORD_PATTERN = re.compile(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d).+$')

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="api/auth/token")


def get_secret_key() -> str:
    """Returns the JWT signing secret.

    Prefers ``AUTH_SECRET_KEY``; otherwise falls back to a random per-process
    secret (logged once) so there is never a publicly-known default that
    could be used to forge tokens.
    """
    global _EPHEMERAL_WARNED
    secret = os.getenv("AUTH_SECRET_KEY")
    if not secret:
        if not _EPHEMERAL_WARNED:
            logger.warning(
                "AUTH_SECRET_KEY not set; using a random per-process secret. "
                "Tokens will not survive a restart or work across multiple workers. "
                "Set AUTH_SECRET_KEY for any real deployment."
            )
            _EPHEMERAL_WARNED = True
        return _EPHEMERAL_SECRET
    return secret


def get_db_path() -> str:
    """Returns the SQLite database path (env-overridable, read at call time)."""
    return os.getenv("AUTH_DB_PATH", _DEFAULT_DB_PATH)


# --- Pydantic models ------------------------------------------------------
class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserCreate(BaseModel):
    username: str
    password: str
    # If tenant_id is provided, join that existing tenant; otherwise a new
    # tenant is created using tenant_name (or the username) as its display name.
    tenant_id: Optional[str] = None
    tenant_name: Optional[str] = None


class TenantUserCreate(BaseModel):
    """Payload for adding a member to the caller's own tenant."""
    username: str
    password: str


class UserPublic(BaseModel):
    id: int
    username: str
    tenant_id: str
    is_active: bool


# --- Database layer -------------------------------------------------------

@contextmanager
def _connect():
    conn = sqlite3.connect(get_db_path(), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        # Enforce foreign keys and busy timeout for safe concurrent access.
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 15000;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Creates the tenants/users tables if they do not exist."""
    db_dir = os.path.dirname(get_db_path())
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    with _connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tenants (
                id         TEXT PRIMARY KEY,
                name       TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                username        TEXT NOT NULL UNIQUE,
                hashed_password TEXT NOT NULL,
                tenant_id       TEXT NOT NULL,
                is_active       INTEGER NOT NULL DEFAULT 1,
                created_at      TEXT NOT NULL,
                FOREIGN KEY (tenant_id) REFERENCES tenants(id)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_users_tenant_id ON users(tenant_id);"
        )


# --- Password helpers -----------------------------------------------------

def _to_bcrypt_bytes(password: str) -> bytes:
    """Encodes and safely truncates a password for bcrypt's 72-byte limit."""
    return password.encode("utf-8")[:_BCRYPT_MAX_BYTES]


def validate_password(password: str) -> None:
    """Validate password strength.

    Raises:
        ValueError: If password doesn't meet requirements.
    """
    if not password:
        raise ValueError("Password must not be empty.")
    if len(password) < _PASSWORD_MIN_LENGTH:
        raise ValueError(f"Password must be at least {_PASSWORD_MIN_LENGTH} characters.")
    if not _PASSWORD_PATTERN.match(password):
        raise ValueError(
            "Password must contain at least one uppercase letter, "
            "one lowercase letter, and one digit."
        )


def hash_password(password: str) -> str:
    validate_password(password)
    return bcrypt.hashpw(_to_bcrypt_bytes(password), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(_to_bcrypt_bytes(password), hashed_password.encode("utf-8"))
    except (ValueError, TypeError):
        return False


# --- Tenant / user operations --------------------------------------------

def create_tenant(name: str) -> str:
    """Creates a new tenant with a generated id and returns the id."""
    tenant_id = uuid.uuid4().hex  # 32 hex chars -> valid tenant id
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO tenants (id, name, created_at) VALUES (?, ?, ?)",
            (tenant_id, name, now),
        )
    return tenant_id


def tenant_exists(tenant_id: str) -> bool:
    with _connect() as conn:
        row = conn.execute("SELECT 1 FROM tenants WHERE id = ?", (tenant_id,)).fetchone()
    return row is not None


def get_tenant_info(tenant_id: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, name, created_at FROM tenants WHERE id = ?", (tenant_id,)
        ).fetchone()
    return dict(row) if row else None


def count_tenants() -> int:
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM tenants").fetchone()
    return int(row["cnt"]) if row else 0


def list_tenant_users(tenant_id: str) -> List[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, username, tenant_id, is_active, created_at FROM users "
            "WHERE tenant_id = ? ORDER BY id ASC",
            (tenant_id,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "username": r["username"],
            "tenant_id": r["tenant_id"],
            "is_active": bool(r["is_active"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_user_by_username(username: str) -> Optional[dict]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
    return dict(row) if row else None


def create_user(username: str, password: str,
                tenant_id: Optional[str] = None,
                tenant_name: Optional[str] = None) -> dict:
    """Creates a user. Creates a new tenant when ``tenant_id`` is not given.

    Validates username & password BEFORE creating any tenant row so failed
    registrations never leave orphan tenants behind.
    """
    if not _USERNAME_RE.match(username or ""):
        raise ValueError("Invalid username. Use 3-64 chars of [A-Za-z0-9_.@+-].")
    if not password:
        raise ValueError("Password must not be empty.")
    if get_user_by_username(username) is not None:
        raise ValueError("Username already exists.")

    # Validate & hash password before touching the database to avoid orphan tenants.
    hashed = hash_password(password)
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()

    try:
        with _connect() as conn:
            if tenant_id is None:
                tenant_id = uuid.uuid4().hex
                conn.execute(
                    "INSERT INTO tenants (id, name, created_at) VALUES (?, ?, ?)",
                    (tenant_id, (tenant_name or username).strip() or username, now),
                )
            else:
                row = conn.execute(
                    "SELECT 1 FROM tenants WHERE id = ?", (tenant_id,)
                ).fetchone()
                if row is None:
                    raise ValueError("Unknown tenant_id.")

            cur = conn.execute(
                "INSERT INTO users (username, hashed_password, tenant_id, is_active, created_at) "
                "VALUES (?, ?, ?, 1, ?)",
                (username, hashed, tenant_id, now),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError:
        raise ValueError("Username already exists.")

    return {
        "id": user_id,
        "username": username,
        "tenant_id": tenant_id,
        "is_active": True,
    }


def authenticate_user(username: str, password: str) -> Optional[dict]:
    """Returns the user dict if credentials are valid and the user is active."""
    user = get_user_by_username(username)
    if not user:
        return None
    if not user["is_active"]:
        return None
    if not verify_password(password, user["hashed_password"]):
        return None
    return user


# --- JWT helpers ----------------------------------------------------------

def create_access_token(data: dict, expires_delta: Optional[_dt.timedelta] = None) -> str:
    to_encode = data.copy()
    expire = _dt.datetime.now(_dt.timezone.utc) + (
        expires_delta or _dt.timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode["exp"] = expire
    return jwt.encode(to_encode, get_secret_key(), algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    """Decodes a token, raising ``JWTError`` on any problem."""
    return jwt.decode(token, get_secret_key(), algorithms=[ALGORITHM])


# --- FastAPI dependency ---------------------------------------------------

def get_current_user(token: str = Depends(oauth2_scheme)) -> UserPublic:
    """FastAPI dependency that resolves and validates the calling user."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = decode_access_token(token)
        username = payload.get("sub")
        if not username:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    user = get_user_by_username(username)
    if user is None:
        raise credentials_exception
    if not user["is_active"]:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Inactive user"
        )
    return UserPublic(
        id=user["id"],
        username=user["username"],
        tenant_id=user["tenant_id"],
        is_active=bool(user["is_active"]),
    )
