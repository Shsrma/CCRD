"""Pydantic schemas for API requests and responses."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.permissions import Role
from app.core.security import BCRYPT_MAX_BYTES
from app.core.webhooks import validate_webhook_url
from app.models import AlertStatus
from app.rules_engine.config import parse_rules_config

# Re-exported so that routes import every schema from one place.
from ml.preprocessing.schema import (
    B2BTransaction,
    CurrencyCode,
    MerchantCategory,
    RecommendedAction,
    RiskLevel,
    TransactionScoreResponse,
)

__all__ = [
    "B2BTransaction",
    "CurrencyCode",
    "MerchantCategory",
    "RecommendedAction",
    "RiskLevel",
    "TransactionScoreResponse",
]


# ============================================================================
# RETIRED PCA ENDPOINT
# ============================================================================


class TransactionInput(BaseModel):
    """Request body of the retired /predict endpoint."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "amount": 123.45,
                "timestamp": 1704067200.0,
                "features": [0.5, -0.3, 0.1, 0.2],
            }
        }
    )

    amount: float = Field(
        ..., gt=0, le=1_000_000, description="Transaction amount in currency units"
    )
    timestamp: float = Field(..., description="Unix timestamp of transaction")
    features: List[float] = Field(..., min_length=1, description="Feature vector for ML model")


# ============================================================================
# TRANSACTION SCHEMAS
# ============================================================================


class TransactionDetailResponse(BaseModel):
    """Detailed record of a persisted transaction."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_reference: Optional[str] = None
    amount: float
    currency: str
    merchant_category: Optional[str] = None
    transaction_hour: Optional[int] = None
    country: Optional[str] = None
    customer_age_days: Optional[int] = None
    transactions_last_hour: Optional[int] = None
    average_transaction_amount: Optional[float] = None
    failed_transactions_last_day: Optional[int] = None
    device_trust_score: Optional[float] = None
    risk_score: Optional[float] = None
    risk_level: Optional[str] = None
    recommended_action: Optional[str] = None
    reason_codes: Optional[str] = None
    triggered_rules: Optional[str] = None
    model_version: Optional[str] = None
    created_at: datetime


class PaginatedTransactionsResponse(BaseModel):
    """Paginated list of transactions."""

    total: int
    skip: int
    limit: int
    transactions: List[TransactionDetailResponse]


# ============================================================================
# USER & AUTHENTICATION SCHEMAS
# ============================================================================


def _check_password(value: str) -> str:
    if len(value.encode("utf-8")) > BCRYPT_MAX_BYTES:
        raise ValueError(f"Password must be at most {BCRYPT_MAX_BYTES} bytes")
    if not any(char.isupper() for char in value):
        raise ValueError("Password must contain at least one uppercase letter")
    if not any(char.isdigit() for char in value):
        raise ValueError("Password must contain at least one digit")
    return value


class TenantRole(str, Enum):
    """Roles a tenant admin may assign. Superadmins are created from the command line only."""

    TENANT_ADMIN = Role.TENANT_ADMIN.value
    ANALYST = Role.ANALYST.value
    VIEWER = Role.VIEWER.value


class _NewUser(BaseModel):
    username: str = Field(..., min_length=3, max_length=100, pattern=r"^[A-Za-z0-9._@-]+$")
    email: Optional[str] = Field(None, max_length=255, pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    password: str = Field(..., min_length=8, max_length=BCRYPT_MAX_BYTES)

    _password_rules = field_validator("password")(_check_password)


class UserCreate(_NewUser):
    """Self-service signup. Always creates a new organization, never joins an existing one."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "username": "jane.doe",
                "email": "jane@example.com",
                "password": "a-Strong-passphrase-1",
                "organization_name": "Example Payments",
            }
        }
    )

    organization_name: Optional[str] = Field(None, min_length=2, max_length=100)


class MemberCreate(_NewUser):
    """A user added to the caller's organization by its admin."""

    role: TenantRole = TenantRole.VIEWER


class MemberUpdate(BaseModel):
    role: Optional[TenantRole] = None
    is_active: Optional[bool] = None


class UserResponse(BaseModel):
    """Public view of a user account."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: Optional[str] = None
    role: str
    is_active: bool
    organization_id: Optional[int] = None
    otp_enabled: bool = False
    created_at: datetime


class LoginInput(BaseModel):
    username: str = Field(..., min_length=1, max_length=100)
    password: str = Field(..., min_length=1, max_length=255)
    otp_code: Optional[str] = Field(
        None, pattern=r"^\d{6}$", description="Required when two-factor login is enabled"
    )


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(..., description="Token lifetime in seconds")


class MfaSetupResponse(BaseModel):
    secret: str = Field(..., description="Base32 TOTP secret. Shown once.")
    otpauth_uri: str


class OtpCode(BaseModel):
    otp_code: str = Field(..., pattern=r"^\d{6}$")


# ============================================================================
# ALERT SCHEMAS
# ============================================================================


class AlertResponse(BaseModel):
    """Schema for fraud alert response."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: int
    transaction_reference: Optional[str] = None
    fraud_score: float = Field(..., ge=0.0, le=1.0)
    threshold: float
    severity: str
    alert_status: str
    created_at: datetime
    updated_at: Optional[datetime] = None


class AlertUpdate(BaseModel):
    status: AlertStatus


# ============================================================================
# SYSTEM, MODEL & SETTINGS SCHEMAS
# ============================================================================


class RuleInfo(BaseModel):
    name: str
    description: str
    enabled: bool
    severity: str = Field(..., description="Highest severity the rule can produce")
    score_boost: float = Field(..., description="Largest score contribution of the rule")


class ModelInfoResponse(BaseModel):
    """The model in use. Metrics are null when no model is loaded."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: Optional[str]
    model_type: Optional[str]
    version: str
    is_operational: bool
    unavailable_reason: Optional[str] = None
    trained_at: Optional[str] = None
    threshold_config: Dict[str, float]
    input_features: List[str]
    registered_rules: List[RuleInfo]
    evaluation_metrics: Optional[Dict[str, Any]] = None
    evaluation_context: Optional[str] = None
    synthetic_disclaimer: str


class GlobalSettings(BaseModel):
    """Platform settings. ``fraud_threshold`` is the decline threshold given to new tenants."""

    fraud_threshold: float = Field(default=0.7, gt=0.30, le=1.0)
    language: str = Field(default="en", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    timezone: str = Field(default="UTC", max_length=64, pattern=r"^[A-Za-z0-9_+/-]+$")


class SettingsUpdate(BaseModel):
    """Change one setting."""

    model_config = ConfigDict(
        json_schema_extra={"example": {"type": "fraud_threshold", "value": 0.6}}
    )

    setting_type: Literal["fraud_threshold", "language", "timezone"] = Field(..., alias="type")
    value: float | str


class ActionCounts(BaseModel):
    approve: int = 0
    review: int = 0
    decline: int = 0


class ScoreBucket(BaseModel):
    range: str
    count: int


class AnalyticsSummary(BaseModel):
    """Dashboard totals over all of the tenant's scored transactions."""

    total: int
    actions: ActionCounts
    score_buckets: List[ScoreBucket]
    alerts_by_status: Dict[str, int]
    open_alerts: int


# ============================================================================
# MULTI-TENANT & API KEY SCHEMAS
# ============================================================================


class OrganizationCreate(BaseModel):
    """Schema for tenant/merchant organization registration."""

    name: str = Field(..., min_length=2, max_length=100)
    slug: str = Field(..., min_length=2, max_length=100, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    plan: Literal["standard", "enterprise"] = "standard"


class OrganizationResponse(BaseModel):
    """Schema for organization details."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    slug: str
    plan: str
    is_active: bool
    created_at: datetime


class ProfileResponse(BaseModel):
    """The signed-in user and what they may do."""

    user: UserResponse
    organization: Optional[OrganizationResponse] = None
    permissions: List[str]


class TenantConfigUpdate(BaseModel):
    """Schema for updating tenant-specific thresholds and rules."""

    low_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    high_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    rules_config: Optional[str | Dict[str, Any]] = Field(
        None, description="Rule parameters as a JSON object, or as a JSON-encoded string"
    )
    webhook_url: Optional[str] = Field(None, max_length=500)

    @field_validator("rules_config")
    @classmethod
    def _validate_rules(cls, value: str | Dict[str, Any] | None) -> str | None:
        if value is None:
            return None
        return parse_rules_config(value).model_dump_json(exclude_unset=True)

    @field_validator("webhook_url")
    @classmethod
    def _validate_webhook(cls, value: str | None) -> str | None:
        return validate_webhook_url(value) if value else None

    @model_validator(mode="after")
    def _validate_threshold_order(self) -> "TenantConfigUpdate":
        low, high = self.low_threshold, self.high_threshold
        if low is not None and high is not None and low >= high:
            raise ValueError("low_threshold must be lower than high_threshold")
        return self


class TenantConfigResponse(BaseModel):
    """Schema for tenant fraud risk configuration."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    organization_id: int
    low_threshold: float
    high_threshold: float
    rules_config: str
    webhook_url: Optional[str] = None
    updated_at: Optional[datetime] = None


class ApiKeyCreate(BaseModel):
    """Schema for requesting a new B2B API Key."""

    key_name: str = Field(default="Live Ingestion Key", min_length=1, max_length=100)
    environment: Literal["live", "test"] = "live"


class ApiKeyResponse(BaseModel):
    """Masked API Key metadata for UI management."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    key_name: str
    key_prefix: str
    is_active: bool
    created_at: datetime
    last_used_at: Optional[datetime] = None


class ApiKeyCreatedResponse(BaseModel):
    """Response returned once when an API Key is freshly minted."""

    id: int
    key_name: str
    key_prefix: str
    raw_key: str = Field(
        ..., description="Full secret API key. Store safely, will not be shown again."
    )
    created_at: datetime
