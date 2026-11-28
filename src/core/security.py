"""Password hashing (PBKDF2-HMAC-SHA256) and JWT helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from src.core.config import get_settings
from src.core.constants import TokenType
from src.core.exceptions import AuthenticationError

_ITERATIONS = 600_000
_SALT_BYTES = 16


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _unb64(data: str) -> bytes:
    return base64.urlsafe_b64decode(data.encode("ascii"))


def hash_password(password: str, *, iterations: int = _ITERATIONS) -> str:
    """Return `pbkdf2_sha256$iterations$salt$hash`."""
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iters, salt_s, hash_s = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), _unb64(salt_s), int(iters))
        return hmac.compare_digest(digest, _unb64(hash_s))
    except (ValueError, TypeError):
        return False


def validate_password_strength(password: str) -> list[str]:
    """Return a list of problems (empty list means acceptable)."""
    problems = []
    if len(password) < 10:
        problems.append("must be at least 10 characters")
    if not any(c.islower() for c in password):
        problems.append("must contain a lowercase letter")
    if not any(c.isupper() for c in password):
        problems.append("must contain an uppercase letter")
    if not any(c.isdigit() for c in password):
        problems.append("must contain a digit")
    return problems


def hash_token(token: str) -> str:
    """SHA-256 of a token, so refresh tokens are stored without the raw value."""
    return hashlib.sha256(token.encode()).hexdigest()


def create_token(
    subject: str, token_type: TokenType, *, extra: dict[str, Any] | None = None
) -> tuple[str, str, datetime]:
    """Create a signed JWT. Returns (token, jti, expires_at)."""
    s = get_settings()
    now = datetime.now(UTC)
    delta = (
        timedelta(minutes=s.access_token_minutes)
        if token_type is TokenType.ACCESS
        else timedelta(days=s.refresh_token_days)
    )
    jti = uuid.uuid4().hex
    exp = now + delta
    payload = {
        "sub": subject,
        "type": token_type.value,
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
        **(extra or {}),
    }
    return jwt.encode(payload, s.secret_key, algorithm=s.jwt_algorithm), jti, exp


def decode_token(token: str, expected_type: TokenType) -> dict[str, Any]:
    s = get_settings()
    try:
        payload = jwt.decode(token, s.secret_key, algorithms=[s.jwt_algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token expired") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid token") from exc
    if payload.get("type") != expected_type.value:
        raise AuthenticationError("Wrong token type")
    return payload
