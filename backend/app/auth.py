"""Demo authentication: one shared username and password, HMAC-SHA256 bearer tokens.

This is a demonstration login, not production authentication. It has one
account, no password hashing, no rate limiting and no token revocation. It uses
only the Python standard library.

Token format: base64url(JSON payload) "." base64url(HMAC-SHA256(secret, payload_part)).
The payload holds "sub" (username), "iat" and "exp" (Unix seconds).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import time
from dataclasses import dataclass

TOKEN_TTL_SECONDS = 8 * 60 * 60
DEV_DEFAULT_USERNAME = "demo"
DEV_DEFAULT_PASSWORD = "demo123"
DEV_DEFAULT_SECRET = "dev-only-insecure-secret-change-me"
MIN_PRODUCTION_SECRET_LENGTH = 32

logger = logging.getLogger("ser.auth")


class AuthConfigurationError(RuntimeError):
    """Required authentication settings are missing or too weak for production."""


class InvalidTokenError(Exception):
    """A bearer token is malformed, tampered with, or expired."""


@dataclass(frozen=True)
class AuthConfig:
    username: str
    password: str
    secret: str
    using_development_defaults: bool


def is_production() -> bool:
    return os.environ.get("SER_ENVIRONMENT", "development").lower() == "production"


def load_auth_config() -> AuthConfig:
    """Read DEMO_USERNAME, DEMO_PASSWORD and AUTH_SECRET.

    In production all three are required and the secret must be long enough.
    In development, documented defaults are used and a warning is logged.
    """
    username = os.environ.get("DEMO_USERNAME", "")
    password = os.environ.get("DEMO_PASSWORD", "")
    secret = os.environ.get("AUTH_SECRET", "")
    if is_production():
        missing = [name for name, value in (("DEMO_USERNAME", username), ("DEMO_PASSWORD", password), ("AUTH_SECRET", secret)) if not value]
        if missing:
            raise AuthConfigurationError(f"Refusing to start in production: set {', '.join(missing)}.")
        if len(secret) < MIN_PRODUCTION_SECRET_LENGTH:
            raise AuthConfigurationError(f"AUTH_SECRET must be at least {MIN_PRODUCTION_SECRET_LENGTH} characters in production.")
        return AuthConfig(username, password, secret, using_development_defaults=False)

    using_defaults = not (username and password and secret)
    config = AuthConfig(
        username=username or DEV_DEFAULT_USERNAME,
        password=password or DEV_DEFAULT_PASSWORD,
        secret=secret or DEV_DEFAULT_SECRET,
        using_development_defaults=using_defaults,
    )
    if using_defaults:
        logger.warning(
            "Using development demo login defaults (%s / %s). Set DEMO_USERNAME, DEMO_PASSWORD and AUTH_SECRET to override.",
            DEV_DEFAULT_USERNAME,
            DEV_DEFAULT_PASSWORD,
        )
    return config


def check_credentials(username: str, password: str, config: AuthConfig) -> bool:
    """Compare both fields in constant time; both comparisons always run."""
    username_matches = hmac.compare_digest(username.encode("utf-8"), config.username.encode("utf-8"))
    password_matches = hmac.compare_digest(password.encode("utf-8"), config.password.encode("utf-8"))
    return username_matches and password_matches


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: str, body: str) -> str:
    return _b64encode(hmac.new(secret.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).digest())


def create_token(username: str, secret: str, now: int | None = None, ttl_seconds: int = TOKEN_TTL_SECONDS) -> tuple[str, int]:
    """Return (token, expires_at) for the given username."""
    issued_at = int(time.time()) if now is None else now
    expires_at = issued_at + ttl_seconds
    payload = json.dumps({"sub": username, "iat": issued_at, "exp": expires_at}, separators=(",", ":"), sort_keys=True)
    body = _b64encode(payload.encode("utf-8"))
    return f"{body}.{_sign(secret, body)}", expires_at


def verify_token(token: str, secret: str, now: int | None = None) -> str:
    """Return the username for a valid, unexpired token, or raise InvalidTokenError."""
    if not isinstance(token, str) or token.count(".") != 1:
        raise InvalidTokenError("malformed token")
    body, signature = token.split(".")
    expected = _sign(secret, body)
    if not hmac.compare_digest(signature.encode("utf-8"), expected.encode("ascii")):
        raise InvalidTokenError("bad signature")
    try:
        payload = json.loads(_b64decode(body))
    except (binascii.Error, ValueError, UnicodeDecodeError) as error:
        raise InvalidTokenError("unreadable payload") from error
    username = payload.get("sub") if isinstance(payload, dict) else None
    expires_at = payload.get("exp") if isinstance(payload, dict) else None
    if not isinstance(username, str) or not username or not isinstance(expires_at, int):
        raise InvalidTokenError("missing claims")
    current = int(time.time()) if now is None else now
    if expires_at <= current:
        raise InvalidTokenError("expired")
    return username
