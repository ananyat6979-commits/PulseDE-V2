"""Bearer tokens for the API, the WebSocket and the dashboard.

Create one by hand:  python -m src.serving.auth <name>
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

from jose import JWTError, jwt

from config.settings import settings

_MIN_KEY_LENGTH = 32


class InsecureKeyError(RuntimeError):
    pass


def signing_key() -> str:
    """The configured key. Refuses a missing, short or published one, since anyone could forge tokens."""
    key = settings.api.secret_key.get_secret_value()
    if len(key) < _MIN_KEY_LENGTH or key.startswith("change-me"):
        raise InsecureKeyError(
            f"Set API_SECRET_KEY to a private value of at least {_MIN_KEY_LENGTH} characters, "
            "for example from: openssl rand -hex 32"
        )
    return key


def create_access_token(subject: str) -> str:
    expire = datetime.now(UTC) + timedelta(minutes=settings.api.access_token_expire_minutes)
    token: str = jwt.encode(
        {"sub": subject, "exp": expire}, signing_key(), algorithm=settings.api.algorithm
    )
    return token


def subject_of(authorization: str | None) -> str | None:
    """Who the Authorization header belongs to, or None if it does not hold a valid token."""
    if not authorization or not authorization.startswith("Bearer "):
        return None
    try:
        payload = jwt.decode(
            authorization.removeprefix("Bearer ").strip(),
            signing_key(),
            algorithms=[settings.api.algorithm],
        )
    except JWTError:
        return None
    subject = payload.get("sub")
    return subject if isinstance(subject, str) and subject else None


if __name__ == "__main__":
    print(create_access_token(sys.argv[1] if len(sys.argv) > 1 else "local"))
