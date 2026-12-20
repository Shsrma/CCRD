"""Baseline: the seven-table schema that earlier versions built with create_all().

Databases that already have these tables are stamped with this revision instead of running it.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

_TABLES = (
    "alerts",
    "fraud_predictions",
    "transactions",
    "users",
    "api_keys",
    "tenant_configs",
    "organizations",
)


def _pk() -> sa.Column:
    return sa.Column("id", sa.Integer(), primary_key=True)


def _org(nullable: bool) -> sa.Column:
    return sa.Column(
        "organization_id", sa.Integer(), sa.ForeignKey("organizations.id"), nullable=nullable
    )


def _created() -> sa.Column:
    return sa.Column("created_at", sa.DateTime(), nullable=False)


def _updated() -> sa.Column:
    return sa.Column("updated_at", sa.DateTime())


def _indexes(table: str, columns: list[str], unique: tuple[str, ...] = ()) -> None:
    for column in columns:
        op.create_index(f"ix_{table}_{column}", table, [column], unique=column in unique)


def upgrade() -> None:
    op.create_table(
        "organizations",
        _pk(),
        sa.Column("name", sa.String(100), nullable=False),
        sa.Column("slug", sa.String(100), nullable=False),
        sa.Column("plan", sa.String(50), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        _created(),
        _updated(),
    )
    _indexes("organizations", ["id", "slug"], unique=("slug",))

    op.create_table(
        "tenant_configs",
        _pk(),
        _org(nullable=False),
        sa.Column("low_threshold", sa.Float(), nullable=False),
        sa.Column("high_threshold", sa.Float(), nullable=False),
        sa.Column("rules_config", sa.Text(), nullable=False),
        sa.Column("webhook_url", sa.String(500)),
        _created(),
        _updated(),
    )
    _indexes("tenant_configs", ["id", "organization_id"], unique=("organization_id",))

    op.create_table(
        "api_keys",
        _pk(),
        _org(nullable=False),
        sa.Column("key_name", sa.String(100), nullable=False),
        sa.Column("key_prefix", sa.String(20), nullable=False),
        sa.Column("hashed_key", sa.String(64), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        _created(),
        sa.Column("last_used_at", sa.DateTime()),
    )
    _indexes("api_keys", ["id", "organization_id", "hashed_key"], unique=("hashed_key",))

    op.create_table(
        "users",
        _pk(),
        sa.Column("username", sa.String(100), nullable=False),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("email", sa.String(255)),
        sa.Column("role", sa.String(50), nullable=False),
        _org(nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        _created(),
        _updated(),
        sa.Column("otp_secret", sa.String(255)),
    )
    _indexes("users", ["id", "username", "email", "organization_id"], unique=("username",))

    op.create_table(
        "transactions",
        _pk(),
        sa.Column("transaction_reference", sa.String(64)),
        _org(nullable=True),
        sa.Column("amount", sa.Float(), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column("merchant_category", sa.String(50)),
        sa.Column("transaction_hour", sa.Integer()),
        sa.Column("country", sa.String(2)),
        sa.Column("customer_age_days", sa.Integer()),
        sa.Column("transactions_last_hour", sa.Integer()),
        sa.Column("average_transaction_amount", sa.Float()),
        sa.Column("failed_transactions_last_day", sa.Integer()),
        sa.Column("device_trust_score", sa.Float()),
        sa.Column("timestamp", sa.Float()),
        sa.Column("features", sa.String()),
        sa.Column("fraud_prediction", sa.Integer()),
        sa.Column("fraud_probability", sa.Float()),
        sa.Column("risk_score", sa.Float()),
        sa.Column("risk_level", sa.String(20)),
        sa.Column("recommended_action", sa.String(20)),
        sa.Column("reason_codes", sa.String()),
        sa.Column("triggered_rules", sa.String()),
        sa.Column("model_version", sa.String(50)),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id")),
        _created(),
    )
    _indexes(
        "transactions",
        ["id", "organization_id", "transaction_reference"],
        unique=("transaction_reference",),
    )

    op.create_table(
        "fraud_predictions",
        _pk(),
        sa.Column(
            "transaction_id", sa.Integer(), sa.ForeignKey("transactions.id"), nullable=False
        ),
        sa.Column("transaction_reference", sa.String(64), nullable=False),
        _org(nullable=True),
        sa.Column("risk_score", sa.Float(), nullable=False),
        sa.Column("risk_level", sa.String(20), nullable=False),
        sa.Column("recommended_action", sa.String(20), nullable=False),
        sa.Column("reason_codes", sa.String(), nullable=False),
        sa.Column("triggered_rules", sa.String(), nullable=False),
        sa.Column("model_version", sa.String(50), nullable=False),
        _created(),
    )
    _indexes(
        "fraud_predictions", ["id", "organization_id", "transaction_id", "transaction_reference"]
    )

    op.create_table(
        "alerts",
        _pk(),
        sa.Column(
            "transaction_id", sa.Integer(), sa.ForeignKey("transactions.id"), nullable=False
        ),
        sa.Column("transaction_reference", sa.String(64)),
        _org(nullable=True),
        sa.Column("fraud_score", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(20), nullable=False),
        sa.Column("alert_status", sa.String(50), nullable=False),
        _created(),
        _updated(),
    )
    _indexes(
        "alerts",
        ["id", "organization_id", "transaction_id", "transaction_reference", "created_at"],
    )


def downgrade() -> None:
    for table in _TABLES:
        op.drop_table(table)
