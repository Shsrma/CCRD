"""Roles, and the single table that says what each role may do."""

from enum import Enum


class Role(str, Enum):
    """Roles that can be stored on a user."""

    SUPERADMIN = "superadmin"
    TENANT_ADMIN = "tenant_admin"
    ANALYST = "analyst"
    VIEWER = "viewer"


# Not a user role: the identity of a caller that authenticated with an API key.
API_SERVICE = "api_service"


class Permission(str, Enum):
    ORG_CREATE = "organization:create"
    ORG_READ = "organization:read"
    CONFIG_READ = "config:read"
    CONFIG_WRITE = "config:write"
    API_KEY_MANAGE = "api_key:manage"
    USER_MANAGE = "user:manage"
    TX_SCORE = "transaction:score"
    TX_READ = "transaction:read"
    ALERT_READ = "alert:read"
    ALERT_WRITE = "alert:write"
    MODEL_READ = "model:read"
    SETTINGS_READ = "settings:read"
    SETTINGS_WRITE = "settings:write"


_VIEWER = frozenset(
    {
        Permission.ORG_READ,
        Permission.CONFIG_READ,
        Permission.TX_READ,
        Permission.ALERT_READ,
        Permission.MODEL_READ,
        Permission.SETTINGS_READ,
    }
)
_ANALYST = _VIEWER | {Permission.TX_SCORE, Permission.ALERT_WRITE}
_TENANT_ADMIN = _ANALYST | {
    Permission.CONFIG_WRITE,
    Permission.API_KEY_MANAGE,
    Permission.USER_MANAGE,
}

ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    Role.VIEWER.value: _VIEWER,
    Role.ANALYST.value: _ANALYST,
    Role.TENANT_ADMIN.value: _TENANT_ADMIN,
    Role.SUPERADMIN.value: frozenset(Permission),
    API_SERVICE: frozenset({Permission.ORG_READ, Permission.TX_SCORE, Permission.TX_READ}),
}


def has_permission(role: str, permission: Permission) -> bool:
    """Unknown roles have no permissions."""
    return permission in ROLE_PERMISSIONS.get(role, frozenset())
