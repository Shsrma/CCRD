"""SQLAlchemy ORM models.

Every business record belongs to exactly one organization: ``organization_id`` is NOT NULL on
transactions, predictions and alerts, so an unowned row that several tenants might see cannot exist.
"""

from datetime import datetime
from enum import Enum

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.clock import utcnow
from app.core.permissions import Role
from app.database.engine import Base


class AlertStatus(str, Enum):
    PENDING = "pending"
    INVESTIGATING = "investigating"
    REVIEWED = "reviewed"
    RESOLVED = "resolved"
    FALSE_POSITIVE = "false_positive"


# Alerts that still need an analyst.
OPEN_ALERT_STATUSES = (AlertStatus.PENDING.value, AlertStatus.INVESTIGATING.value)


def _in_list(column: str, values: type[Enum]) -> str:
    return f"{column} IN ({', '.join(repr(v.value) for v in values)})"


class Organization(Base):
    """A tenant (merchant or enterprise customer)."""

    __tablename__ = "organizations"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(100))
    slug: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    plan: Mapped[str] = mapped_column(String(50), default="standard")
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    users: Mapped[list["User"]] = relationship(back_populates="organization")
    config: Mapped["TenantConfig | None"] = relationship(
        back_populates="organization", cascade="all, delete-orphan"
    )
    api_keys: Mapped[list["ApiKey"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan"
    )
    transactions: Mapped[list["Transaction"]] = relationship(back_populates="organization")


class TenantConfig(Base):
    """Per-tenant decision thresholds and rule parameters."""

    __tablename__ = "tenant_configs"
    __table_args__ = (CheckConstraint("low_threshold < high_threshold", name="threshold_order"),)

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    organization_id: Mapped[int] = mapped_column(
        ForeignKey("organizations.id"), unique=True, index=True
    )
    low_threshold: Mapped[float] = mapped_column(Float, default=0.30)
    high_threshold: Mapped[float] = mapped_column(Float, default=0.70)
    rules_config: Mapped[str] = mapped_column(Text, default="{}")  # JSON, see rules_engine/config
    webhook_url: Mapped[str | None] = mapped_column(String(500))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    organization: Mapped[Organization] = relationship(back_populates="config")


class ApiKey(Base):
    """API key for programmatic scoring. Only the SHA-256 hash is stored."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    organization_id: Mapped[int] = mapped_column(ForeignKey("organizations.id"), index=True)
    key_name: Mapped[str] = mapped_column(String(100))
    key_prefix: Mapped[str] = mapped_column(String(20))
    hashed_key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime)

    organization: Mapped[Organization] = relationship(back_populates="api_keys")


class User(Base):
    """User account. ``organization_id`` may only be empty for platform superadmins."""

    __tablename__ = "users"
    __table_args__ = (CheckConstraint(_in_list("role", Role), name="role_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(100), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    email: Mapped[str | None] = mapped_column(String(255), index=True)
    role: Mapped[str] = mapped_column(String(50), default=Role.VIEWER.value)
    organization_id: Mapped[int | None] = mapped_column(ForeignKey("organizations.id"), index=True)
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    # Incremented at logout and on admin changes; tokens carrying an older value are rejected.
    token_version: Mapped[int] = mapped_column(default=0, server_default="0")
    # TOTP secret, encrypted with a key derived from SECRET_KEY.
    otp_secret: Mapped[str | None] = mapped_column(String(255))
    otp_enabled: Mapped[bool] = mapped_column(default=False)
    otp_last_step: Mapped[int | None] = mapped_column()

    organization: Mapped[Organization | None] = relationship(back_populates="users")
    transactions: Mapped[list["Transaction"]] = relationship(back_populates="created_by_user")


class Transaction(Base):
    """A scored transaction. A merchant's reference is unique within that merchant only."""

    __tablename__ = "transactions"
    __table_args__ = (
        UniqueConstraint(
            "organization_id", "transaction_reference", name="uq_transactions_org_reference"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    transaction_reference: Mapped[str | None] = mapped_column(String(64), index=True)
    organization_id: Mapped[int] = mapped_column(ForeignKey("organizations.id"), index=True)

    amount: Mapped[float] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(3), default="USD")
    merchant_category: Mapped[str | None] = mapped_column(String(50))
    transaction_hour: Mapped[int | None] = mapped_column()
    country: Mapped[str | None] = mapped_column(String(2))

    customer_age_days: Mapped[int | None] = mapped_column()
    transactions_last_hour: Mapped[int | None] = mapped_column()
    average_transaction_amount: Mapped[float | None] = mapped_column(Float)
    failed_transactions_last_day: Mapped[int | None] = mapped_column()
    device_trust_score: Mapped[float | None] = mapped_column(Float)

    # Written only by the retired PCA prototype; kept so historical rows are not lost.
    timestamp: Mapped[float | None] = mapped_column(Float)
    features: Mapped[str | None] = mapped_column(String)
    fraud_prediction: Mapped[int | None] = mapped_column()
    fraud_probability: Mapped[float | None] = mapped_column(Float)

    risk_score: Mapped[float | None] = mapped_column(Float)
    risk_level: Mapped[str | None] = mapped_column(String(20))
    recommended_action: Mapped[str | None] = mapped_column(String(20))
    reason_codes: Mapped[str | None] = mapped_column(String)  # JSON list
    triggered_rules: Mapped[str | None] = mapped_column(String)  # JSON list
    model_version: Mapped[str | None] = mapped_column(String(50))

    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    organization: Mapped[Organization] = relationship(back_populates="transactions")
    alerts: Mapped[list["Alert"]] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )
    predictions: Mapped[list["FraudPrediction"]] = relationship(
        back_populates="transaction", cascade="all, delete-orphan"
    )
    created_by_user: Mapped[User | None] = relationship(back_populates="transactions")


class FraudPrediction(Base):
    """Audit record of one risk decision. The API only ever inserts these."""

    __tablename__ = "fraud_predictions"

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transactions.id"), index=True)
    transaction_reference: Mapped[str] = mapped_column(String(64), index=True)
    organization_id: Mapped[int] = mapped_column(ForeignKey("organizations.id"), index=True)
    risk_score: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(20))
    recommended_action: Mapped[str] = mapped_column(String(20))
    reason_codes: Mapped[str] = mapped_column(String)
    triggered_rules: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    transaction: Mapped[Transaction] = relationship(back_populates="predictions")


class Alert(Base):
    """Raised when a transaction is sent to review or declined."""

    __tablename__ = "alerts"
    __table_args__ = (CheckConstraint(_in_list("alert_status", AlertStatus), name="status_valid"),)

    id: Mapped[int] = mapped_column(primary_key=True, index=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transactions.id"), index=True)
    transaction_reference: Mapped[str | None] = mapped_column(String(64), index=True)
    organization_id: Mapped[int] = mapped_column(ForeignKey("organizations.id"), index=True)

    fraud_score: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)  # the threshold that the score crossed
    severity: Mapped[str] = mapped_column(String(20), default="MEDIUM")
    alert_status: Mapped[str] = mapped_column(String(50), default=AlertStatus.PENDING.value)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    transaction: Mapped[Transaction] = relationship(back_populates="alerts")


class SystemSetting(Base):
    """Platform-wide setting, edited by superadmins."""

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(50), primary_key=True)
    value: Mapped[str] = mapped_column(String(255))
    updated_at: Mapped[datetime | None] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
