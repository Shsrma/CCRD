"""Password hashing, JWT handling, API keys and TOTP second factor."""

import base64
import hashlib
import hmac
import secrets
import struct
import time
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from urllib.parse import quote

import bcrypt
import jwt
from cryptography.fernet import Fernet, InvalidToken

from app.core.errors import unauthorized

# bcrypt ignores everything after 72 bytes, so longer passwords are rejected at registration.
BCRYPT_MAX_BYTES = 72

TOTP_STEP_SECONDS = 30
TOTP_DIGITS = 6


# --- Passwords -----------------------------------------------------------------------------------


def hash_password(password: str) -> str:
    raw = password.encode("utf-8")
    if len(raw) > BCRYPT_MAX_BYTES:
        raise ValueError(f"Password must be at most {BCRYPT_MAX_BYTES} bytes")
    return bcrypt.hashpw(raw, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        raw = plain_password.encode("utf-8")[:BCRYPT_MAX_BYTES]
        return bcrypt.checkpw(raw, hashed_password.encode("utf-8"))
    except ValueError:
        return False


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return hash_password(secrets.token_urlsafe(16))


def burn_password_check(plain_password: str) -> None:
    """Spend the same time as a real check, so timing does not reveal which usernames exist."""
    verify_password(plain_password, _dummy_hash())


# --- JWT -----------------------------------------------------------------------------------------


def create_access_token(
    data: dict,
    secret_key: str,
    algorithm: str = "HS256",
    expires_delta: timedelta | None = None,
) -> str:
    now = datetime.now(UTC)
    claims = {
        **data,
        "iat": now,
        "exp": now + (expires_delta or timedelta(minutes=30)),
    }
    return jwt.encode(claims, secret_key, algorithm=algorithm)


def decode_token(token: str, secret_key: str, algorithm: str = "HS256") -> dict:
    """Decode a token, requiring a valid signature, an expiry and a subject."""
    try:
        return jwt.decode(
            token, secret_key, algorithms=[algorithm], options={"require": ["exp", "sub"]}
        )
    except jwt.ExpiredSignatureError as exc:
        raise unauthorized("Token has expired", "token_expired") from exc
    except jwt.InvalidTokenError as exc:
        raise unauthorized("Invalid token", "invalid_token") from exc


# --- API keys ------------------------------------------------------------------------------------


def hash_api_key(raw_key: str) -> str:
    """API keys carry 160 bits of randomness, so a fast unsalted hash is sufficient."""
    return hashlib.sha256(raw_key.strip().encode("utf-8")).hexdigest()


def generate_api_key(environment: str = "live") -> tuple[str, str, str]:
    """Return ``(raw_key, display_prefix, stored_hash)``. The raw key is shown once, never stored."""
    env = "live" if environment == "live" else "test"
    raw_key = f"ccrd_{env}_{secrets.token_hex(20)}"
    return raw_key, raw_key[:14], hash_api_key(raw_key)


# --- TOTP (RFC 6238) -----------------------------------------------------------------------------


def _fernet(secret_key: str) -> Fernet:
    digest = hashlib.sha256(b"ccrd-totp-encryption:" + secret_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def generate_totp_secret() -> str:
    """160-bit secret from the operating system CSPRNG, base32-encoded."""
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii")


def encrypt_totp_secret(secret: str, secret_key: str) -> str:
    return _fernet(secret_key).encrypt(secret.encode("ascii")).decode("ascii")


def decrypt_totp_secret(stored: str, secret_key: str) -> str | None:
    """Return the secret, or None if it was not encrypted with the current SECRET_KEY."""
    try:
        return _fernet(secret_key).decrypt(stored.encode("ascii")).decode("ascii")
    except InvalidToken:
        return None


def totp_code(secret: str, step: int) -> str:
    digest = hmac.new(base64.b32decode(secret), struct.pack(">Q", step), hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    number = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(number % 10**TOTP_DIGITS).zfill(TOTP_DIGITS)


def verify_totp(secret: str, code: str, last_used_step: int | None = None) -> int | None:
    """Return the matched time step, or None.

    One step of clock drift is tolerated either way. A step at or before ``last_used_step`` is
    refused, so a code that was observed in transit cannot be replayed.
    """
    current = int(time.time()) // TOTP_STEP_SECONDS
    for step in (current, current - 1, current + 1):
        if last_used_step is not None and step <= last_used_step:
            continue
        if hmac.compare_digest(totp_code(secret, step).encode(), code.encode("utf-8")):
            return step
    return None


def totp_uri(secret: str, username: str) -> str:
    return f"otpauth://totp/CCRD:{quote(username)}?secret={secret}&issuer=CCRD"
