"""Organizations, tenant configuration, members and API keys."""

from typing import List

from fastapi import APIRouter, Depends, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import (
    TenantContext,
    require_permission,
    require_platform_permission,
)
from app.core.errors import ApiError
from app.core.logger import logger
from app.core.permissions import Permission
from app.core.security import generate_api_key, hash_password
from app.database.engine import get_db
from app.models import ApiKey, Organization, User
from app.schemas import (
    ApiKeyCreate,
    ApiKeyCreatedResponse,
    ApiKeyResponse,
    MemberCreate,
    MemberUpdate,
    OrganizationCreate,
    OrganizationResponse,
    TenantConfigResponse,
    TenantConfigUpdate,
    UserResponse,
)
from app.services.tenants import provision_organization

router = APIRouter()

_can_create_org = require_platform_permission(Permission.ORG_CREATE)
_can_manage_keys = require_permission(Permission.API_KEY_MANAGE)
_can_manage_users = require_permission(Permission.USER_MANAGE)


# --- Organizations -------------------------------------------------------------------------------


@router.post("", response_model=OrganizationResponse, status_code=status.HTTP_201_CREATED)
def create_organization(
    org_in: OrganizationCreate,
    user: User = Depends(_can_create_org),
    db: Session = Depends(get_db),
):
    """Provision an organization with default configuration. Superadmin only."""
    try:
        org = provision_organization(db, org_in.name, org_in.slug, org_in.plan)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ApiError(
            400, f"Organization slug '{org_in.slug}' already exists", "slug_taken"
        ) from exc
    logger.info("Organization id=%s created by user id=%s", org.id, user.id)
    return org


@router.get("", response_model=List[OrganizationResponse])
def list_organizations(_: User = Depends(_can_create_org), db: Session = Depends(get_db)):
    """List every organization, to choose an X-Organization-Id from. Superadmin only."""
    return db.query(Organization).order_by(Organization.id).all()


@router.get("/me", response_model=OrganizationResponse)
def get_current_organization(
    context: TenantContext = Depends(require_permission(Permission.ORG_READ)),
):
    return context.organization


# --- Configuration -------------------------------------------------------------------------------


@router.get("/me/config", response_model=TenantConfigResponse)
def get_tenant_configuration(
    context: TenantContext = Depends(require_permission(Permission.CONFIG_READ)),
):
    """The organization's decision thresholds and rule parameters."""
    return context.config


@router.put("/me/config", response_model=TenantConfigResponse)
def update_tenant_configuration(
    cfg_in: TenantConfigUpdate,
    context: TenantContext = Depends(require_permission(Permission.CONFIG_WRITE)),
    db: Session = Depends(get_db),
):
    """Update the fields that were sent. Invalid configuration is rejected before it is stored."""
    config = context.config
    changes = cfg_in.model_dump(exclude_unset=True)
    # Only the webhook can be cleared with null; the other columns are required.
    changes = {k: v for k, v in changes.items() if v is not None or k == "webhook_url"}

    low = changes.get("low_threshold", config.low_threshold)
    high = changes.get("high_threshold", config.high_threshold)
    if low >= high:
        raise ApiError(
            422, "low_threshold must be lower than high_threshold", "invalid_thresholds"
        )

    for name, value in changes.items():
        setattr(config, name, value)
    db.commit()
    db.refresh(config)
    logger.info("Configuration of organization id=%s updated", context.tenant_id)
    return config


# --- Members -------------------------------------------------------------------------------------


@router.get("/me/users", response_model=List[UserResponse])
def list_members(
    context: TenantContext = Depends(_can_manage_users), db: Session = Depends(get_db)
):
    return db.query(User).filter(User.organization_id == context.tenant_id).order_by(User.id).all()


@router.post("/me/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def add_member(
    member: MemberCreate,
    context: TenantContext = Depends(_can_manage_users),
    db: Session = Depends(get_db),
):
    """Create a user inside the caller's organization."""
    user = User(
        username=member.username,
        email=member.email,
        hashed_password=hash_password(member.password),
        role=member.role.value,
        organization_id=context.tenant_id,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise ApiError(400, "Username already exists", "username_taken") from exc
    logger.info("User id=%s added to organization id=%s", user.id, context.tenant_id)
    return user


@router.patch("/me/users/{user_id}", response_model=UserResponse)
def update_member(
    user_id: int,
    changes: MemberUpdate,
    context: TenantContext = Depends(_can_manage_users),
    db: Session = Depends(get_db),
):
    """Change a member's role or active state, and end their current sessions."""
    member = (
        db.query(User)
        .filter(User.id == user_id, User.organization_id == context.tenant_id)
        .first()
    )
    if member is None or member.role == "superadmin":
        raise ApiError(404, "User not found", "not_found")
    if context.user is not None and member.id == context.user.id:
        # Also guarantees that an organization always keeps at least one admin.
        raise ApiError(400, "You cannot change your own role or status", "self_update")
    if changes.role is not None:
        member.role = changes.role.value
    if changes.is_active is not None:
        member.is_active = changes.is_active
    member.token_version += 1
    db.commit()
    return member


# --- API keys ------------------------------------------------------------------------------------


@router.post(
    "/me/api-keys", response_model=ApiKeyCreatedResponse, status_code=status.HTTP_201_CREATED
)
def create_tenant_api_key(
    key_in: ApiKeyCreate,
    context: TenantContext = Depends(_can_manage_keys),
    db: Session = Depends(get_db),
):
    """Create an API key for programmatic scoring. The secret is returned only here."""
    raw_key, prefix, hashed = generate_api_key(key_in.environment)
    record = ApiKey(
        organization_id=context.tenant_id,
        key_name=key_in.key_name,
        key_prefix=prefix,
        hashed_key=hashed,
    )
    db.add(record)
    db.commit()
    logger.info("API key id=%s created for organization id=%s", record.id, context.tenant_id)
    return ApiKeyCreatedResponse(
        id=record.id,
        key_name=record.key_name,
        key_prefix=prefix,
        raw_key=raw_key,
        created_at=record.created_at,
    )


@router.get("/me/api-keys", response_model=List[ApiKeyResponse])
def list_tenant_api_keys(
    context: TenantContext = Depends(_can_manage_keys), db: Session = Depends(get_db)
):
    """List the active keys of the organization. Secrets are never returned."""
    return (
        db.query(ApiKey)
        .filter(ApiKey.organization_id == context.tenant_id, ApiKey.is_active.is_(True))
        .order_by(ApiKey.created_at.desc(), ApiKey.id.desc())
        .all()
    )


@router.delete("/me/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
def revoke_tenant_api_key(
    key_id: int,
    context: TenantContext = Depends(_can_manage_keys),
    db: Session = Depends(get_db),
) -> None:
    """Revoke a key immediately."""
    key = (
        db.query(ApiKey)
        .filter(ApiKey.id == key_id, ApiKey.organization_id == context.tenant_id)
        .first()
    )
    if key is None:
        raise ApiError(404, "API key not found", "not_found")
    key.is_active = False
    db.commit()
    logger.info("API key id=%s revoked for organization id=%s", key_id, context.tenant_id)
