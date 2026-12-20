"""Signup, login, logout, profile and optional TOTP second factor."""

from datetime import timedelta

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.core.errors import ApiError, unauthorized
from app.core.logger import logger
from app.core.permissions import ROLE_PERMISSIONS, Role
from app.core.rate_limit import login_limiter, signup_limiter
from app.core.security import (
    burn_password_check,
    create_access_token,
    decrypt_totp_secret,
    encrypt_totp_secret,
    generate_totp_secret,
    hash_password,
    totp_uri,
    verify_password,
    verify_totp,
)
from app.database.engine import get_db
from app.models import User
from app.schemas import (
    LoginInput,
    MfaSetupResponse,
    OtpCode,
    ProfileResponse,
    Token,
    UserCreate,
    UserResponse,
)
from app.services.tenants import provision_organization, unique_slug

router = APIRouter()

# A shared address may hold several users, so it gets a larger allowance than one username.
_ATTEMPTS_PER_IP_FACTOR = 4


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@router.post("/signup", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register_user(user_data: UserCreate, request: Request, db: Session = Depends(get_db)):
    """Create an account together with a new, empty organization that it administers.

    Signup can never join an existing organization; its admin adds members explicitly.
    """
    settings = get_settings()
    ip = _client_ip(request)
    signup_limiter.check(
        ip, settings.signup_rate_limit_attempts, settings.signup_rate_limit_window_seconds
    )
    signup_limiter.record(ip)

    if db.query(User.id).filter(User.username == user_data.username).first():
        raise ApiError(400, "Username already exists", "username_taken")

    org_name = user_data.organization_name or f"{user_data.username}'s organization"
    user = User(
        username=user_data.username,
        email=user_data.email,
        hashed_password=hash_password(user_data.password),
        role=Role.TENANT_ADMIN.value,
        organization=provision_organization(db, org_name, unique_slug(org_name)),
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ApiError(400, "Username already exists", "username_taken") from exc
    logger.info("Registered user id=%s in organization id=%s", user.id, user.organization_id)
    return user


def _check_second_factor(user: User, otp_code: str | None) -> None:
    if not user.otp_enabled:
        return
    if otp_code is None:
        raise unauthorized("A two-factor code is required", "mfa_required")
    secret = decrypt_totp_secret(user.otp_secret or "", get_settings().secret_key)
    step = verify_totp(secret, otp_code, user.otp_last_step) if secret else None
    if step is None:
        raise unauthorized("Incorrect two-factor code", "mfa_invalid")
    user.otp_last_step = step


@router.post("/login", response_model=Token)
def login(form_data: LoginInput, request: Request, db: Session = Depends(get_db)):
    """Exchange a username and password (and a TOTP code, if enabled) for a Bearer token."""
    settings = get_settings()
    window = settings.login_rate_limit_window_seconds
    ip = _client_ip(request)
    ip_key = f"ip:{ip}"
    user_key = f"user:{ip}:{form_data.username.lower()}"
    login_limiter.check(
        ip_key, settings.login_rate_limit_attempts * _ATTEMPTS_PER_IP_FACTOR, window
    )
    login_limiter.check(user_key, settings.login_rate_limit_attempts, window)

    user = db.query(User).filter(User.username == form_data.username).first()
    try:
        if user is None:
            burn_password_check(form_data.password)
            raise unauthorized("Incorrect username or password", "invalid_credentials")
        if not verify_password(form_data.password, user.hashed_password):
            raise unauthorized("Incorrect username or password", "invalid_credentials")
        if not user.is_active:
            raise ApiError(403, "User account is disabled", "account_disabled")
        _check_second_factor(user, form_data.otp_code)
    except ApiError as exc:
        # Being asked for a code is a normal step of a two-factor login, not a failed attempt.
        if exc.code != "mfa_required":
            login_limiter.record(ip_key)
            login_limiter.record(user_key)
            logger.warning("Failed login from %s (%s)", ip, exc.code)
        raise

    login_limiter.reset(user_key)
    db.commit()

    lifetime = timedelta(minutes=settings.access_token_expire_minutes)
    token = create_access_token(
        {"sub": user.username, "tv": user.token_version},
        settings.secret_key,
        settings.algorithm,
        lifetime,
    )
    logger.info("User id=%s logged in", user.id)
    return Token(access_token=token, expires_in=int(lifetime.total_seconds()))


@router.post("/logout")
def logout(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Revoke every token issued to this user so far, on all devices."""
    user.token_version += 1
    db.commit()
    return {"message": "Logged out. All existing sessions have been revoked."}


@router.get("/me", response_model=ProfileResponse)
def profile(user: User = Depends(get_current_user)):
    """The signed-in user, their organization, and what they may do."""
    return {
        "user": user,
        "organization": user.organization,
        "permissions": sorted(p.value for p in ROLE_PERMISSIONS.get(user.role, frozenset())),
    }


@router.post("/mfa/setup", response_model=MfaSetupResponse)
def mfa_setup(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Create a TOTP secret. Two-factor login starts once `/mfa/enable` confirms a code."""
    if user.otp_enabled:
        raise ApiError(409, "Two-factor login is already enabled", "mfa_already_enabled")
    secret = generate_totp_secret()
    user.otp_secret = encrypt_totp_secret(secret, get_settings().secret_key)
    user.otp_last_step = None
    db.commit()
    return MfaSetupResponse(secret=secret, otpauth_uri=totp_uri(secret, user.username))


def _verify_mfa_code(user: User, code: str) -> None:
    """Check a code for a signed-in user, with the same attempt limit as login."""
    settings = get_settings()
    key = f"mfa:{user.id}"
    login_limiter.check(
        key, settings.login_rate_limit_attempts, settings.login_rate_limit_window_seconds
    )
    secret = decrypt_totp_secret(user.otp_secret or "", settings.secret_key)
    step = verify_totp(secret, code, user.otp_last_step) if secret else None
    if step is None:
        login_limiter.record(key)
        raise ApiError(400, "Incorrect two-factor code", "mfa_invalid")
    user.otp_last_step = step


@router.post("/mfa/enable", response_model=UserResponse)
def mfa_enable(
    body: OtpCode, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    """Turn on two-factor login after proving that the authenticator app works."""
    if user.otp_enabled:
        raise ApiError(409, "Two-factor login is already enabled", "mfa_already_enabled")
    _verify_mfa_code(user, body.otp_code)
    user.otp_enabled = True
    db.commit()
    return user


@router.post("/mfa/disable", response_model=UserResponse)
def mfa_disable(
    body: OtpCode, user: User = Depends(get_current_user), db: Session = Depends(get_db)
):
    """Turn off two-factor login. Requires a current code."""
    if not user.otp_enabled:
        raise ApiError(409, "Two-factor login is not enabled", "mfa_not_enabled")
    _verify_mfa_code(user, body.otp_code)
    user.otp_enabled = False
    user.otp_secret = None
    user.otp_last_step = None
    db.commit()
    return user
