"""Secure serialization utilities with integrity verification.

Provides HMAC-based integrity checking for pickle files to prevent
deserialization attacks if files are tampered with.
"""

import os
import hmac
import pickle
import hashlib
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Secret key for HMAC - should be set via environment variable in production
_HMAC_SECRET: Optional[bytes] = None


def _get_hmac_secret() -> bytes:
    """Get the HMAC secret key for integrity verification."""
    global _HMAC_SECRET
    if _HMAC_SECRET is None:
        secret = os.getenv("PICKLE_HMAC_SECRET")
        if secret:
            _HMAC_SECRET = secret.encode("utf-8")
        else:
            # Generate a machine-specific secret based on hostname + path
            # This provides some protection but should use env var in production
            import socket
            fallback = f"{socket.gethostname()}:{os.path.dirname(__file__)}"
            _HMAC_SECRET = hashlib.sha256(fallback.encode()).digest()
            logger.warning(
                "PICKLE_HMAC_SECRET not set. Using machine-specific fallback. "
                "Set PICKLE_HMAC_SECRET for production deployments."
            )
    return _HMAC_SECRET


def _compute_hmac(data: bytes) -> bytes:
    """Compute HMAC-SHA256 for data."""
    return hmac.new(_get_hmac_secret(), data, hashlib.sha256).digest()


def secure_pickle_dump(obj: Any, filepath: str) -> None:
    """Serialize object to file with HMAC integrity check.

    Args:
        obj: Object to serialize
        filepath: Destination file path
    """
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    signature = _compute_hmac(payload)

    with open(filepath, "wb") as f:
        f.write(signature)  # 32 bytes HMAC-SHA256
        f.write(payload)

    logger.debug(f"Wrote secure pickle to {filepath}")


def secure_pickle_load(filepath: str) -> Any:
    """Load and verify pickle file with HMAC integrity check.

    Args:
        filepath: Source file path

    Returns:
        Deserialized object

    Raises:
        ValueError: If integrity check fails
        FileNotFoundError: If file doesn't exist
    """
    with open(filepath, "rb") as f:
        stored_signature = f.read(32)  # HMAC-SHA256 is 32 bytes
        payload = f.read()

    expected_signature = _compute_hmac(payload)

    if not hmac.compare_digest(stored_signature, expected_signature):
        raise ValueError(
            f"Integrity check failed for {filepath}. "
            "File may have been tampered with or created with different secret."
        )

    return pickle.loads(payload)


def migrate_pickle_file(filepath: str) -> bool:
    """Migrate an old (unsigned) pickle file to secure format.

    Args:
        filepath: Path to pickle file

    Returns:
        True if migration was performed, False if already secure or failed
    """
    if not os.path.exists(filepath):
        return False

    try:
        # Try loading as secure pickle first
        secure_pickle_load(filepath)
        return False  # Already secure
    except ValueError:
        pass  # Not secure, need to migrate
    except Exception:
        pass  # Other error, try migration

    try:
        # Load as regular pickle
        with open(filepath, "rb") as f:
            obj = pickle.load(f)

        # Save as secure pickle
        secure_pickle_dump(obj, filepath)
        logger.info(f"Migrated {filepath} to secure format")
        return True
    except Exception as e:
        logger.error(f"Failed to migrate {filepath}: {e}")
        return False
