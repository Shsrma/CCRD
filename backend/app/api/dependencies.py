"""Authentication, tenant resolution and authorization.

Every protected route obtains its identity here. There is no anonymous fallback of any kind.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta

from fastapi import Depends, Header
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.clock import utcnow
from app.core.config import get_settings
from app.core.errors import ApiError, unauthorized
from app.core.logger import logger
from app.core.permissions import API_SERVICE, Permission, Role, has_permission
from app.core.security import decode_token, hash_api_key
from app.database.engine import get_db
from app.models import ApiKey, Organization, TenantConfig, User
from app.rules_engine.config import RulesConfig
from app.services.tenants import load_rules_config

# auto_error=False: this module raises its own 401s, in the API's error format.
bearer_scheme = HTTPBearer(auto_error=False, description="JWT from POST /api/v1/auth/login")
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass
class TenantContext:
    """The authenticated caller and the one tenant this request may touch."""

    organization: Organization
    config: TenantConfig
    role: str
    user: User | None = None
    api_key: ApiKey | None = None
    rules_config: RulesConfig = field(default_factory=RulesConfig)

    @property
    def tenant_id(self) -> int:
        return self.organization.id


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Return the active user identified by a valid Bearer token, or raise 401."""
    if credentials is None:
        raise unauthorized("Authentication required", "not_authenticated")

    settings = get_settings()
    payload = decode_token(credentials.credentials, settings.secret_key, settings.algorithm)
    user = db.query(User).filter(User.username == payload["sub"]).first()
    if user is None or not user.is_active:
        raise unauthorized("User account is not available", "invalid_token")
    if payload.get("tv") != user.token_version:
        raise unauthorized("Session has been revoked", "token_revoked")
    return user


def _build_context(
    db: Session,
    org: Organization,
    role: str,
    user: User | None = None,
    api_key: ApiKey | None = None,
) -> TenantContext:
    config = org.config
    if config is None:
        config = TenantConfig(
            organization_id=org.id, low_threshold=0.30, high_threshold=0.70, rules_config="{}"
        )
        db.add(config)
        db.commit()
    return TenantContext(
        organization=org,
        config=config,
        role=role,
        user=user,
        api_key=api_key,
        rules_config=load_rules_config(config),
    )


def _context_from_api_key(db: Session, raw_key: str) -> TenantContext:
    api_key = (
        db.query(ApiKey)
        .filter(ApiKey.hashed_key == hash_api_key(raw_key), ApiKey.is_active.is_(True))
        .first()
    )
    if api_key is None or not api_key.organization.is_active:
        logger.warning("Rejected an invalid or revoked API key")
        raise unauthorized("Invalid or revoked API key", "invalid_api_key")

    now = utcnow()
    # Once a minute is precise enough and avoids a write on every scored transaction.
    if api_key.last_used_at is None or now - api_key.last_used_at > timedelta(minutes=1):
        api_key.last_used_at = now
        db.commit()
    return _build_context(db, api_key.organization, API_SERVICE, api_key=api_key)


def _context_from_user(db: Session, user: User, organization_id: int | None) -> TenantContext:
    org = user.organization
    if organization_id is not None and organization_id != user.organization_id:
        if user.role != Role.SUPERADMIN.value:
            raise ApiError(403, "You cannot access another organization", "forbidden")
        org = db.get(Organization, organization_id)
        if org is None:
            raise ApiError(404, "Organization not found", "not_found")

    if org is None:
        if user.role == Role.SUPERADMIN.value:
            raise ApiError(
                400,
                "Select an organization with the X-Organization-Id header",
                "organization_required",
            )
        raise ApiError(403, "Your account does not belong to an organization", "no_organization")
    if not org.is_active and user.role != Role.SUPERADMIN.value:
        raise ApiError(403, "Your organization is disabled", "organization_disabled")
    return _build_context(db, org, user.role, user=user)


def get_tenant_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    raw_api_key: str | None = Depends(api_key_scheme),
    organization_id: int | None = Header(
        None, alias="X-Organization-Id", description="Superadmin only: the tenant to act on"
    ),
    db: Session = Depends(get_db),
) -> TenantContext:
    """Resolve the caller from an API key or a Bearer token. An API key takes precedence."""
    if raw_api_key:
        return _context_from_api_key(db, raw_api_key)
    return _context_from_user(db, get_current_user(credentials, db), organization_id)


def _deny(role: str, permission: Permission) -> ApiError:
    logger.warning("Denied %s to role %s", permission.value, role)
    return ApiError(403, "You do not have permission to perform this action", "forbidden")


def require_permission(permission: Permission) -> Callable[..., TenantContext]:
    """Dependency for tenant routes: returns the context if its role holds ``permission``."""

    def checker(context: TenantContext = Depends(get_tenant_context)) -> TenantContext:
        if not has_permission(context.role, permission):
            raise _deny(context.role, permission)
        return context

    return checker


def require_platform_permission(permission: Permission) -> Callable[..., User]:
    """Dependency for routes that are not about one tenant. API keys are never accepted."""

    def checker(user: User = Depends(get_current_user)) -> User:
        if not has_permission(user.role, permission):
            raise _deny(user.role, permission)
        return user

    return checker
