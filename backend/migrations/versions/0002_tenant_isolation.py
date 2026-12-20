"""Tenant isolation, standard roles, MFA columns and platform settings.

Data changes, applied before the constraints that depend on them:

* Records without an organization inherit it from their creator or parent transaction. Records whose
  owner cannot be determined go to an inactive quarantine organization. Nothing is deleted.
* Old role names are mapped to the four supported roles; unknown ones become ``viewer``.
* Alert statuses outside the enum return to ``pending``; inverted thresholds return to defaults.
* The demo account and demo API key, whose credentials were published in Git, are disabled.
* Old plaintext one-time codes are erased. No feature ever used them.

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

_QUARANTINE_SLUG = "quarantine-unowned-records"
_PUBLISHED_DEMO_USER = "fraud_analyst"
_PUBLISHED_DEMO_KEY_HASH = "392724ac202d7ce84651840f6615daf341568f44c8b2d4397fdf76415fd40034"

_ROLES = ("superadmin", "tenant_admin", "analyst", "viewer")
_ROLE_MAP = {"super_admin": "superadmin", "admin": "tenant_admin", "fraud_officer": "analyst"}
_STATUSES = ("pending", "investigating", "reviewed", "resolved", "false_positive")
_OWNED_TABLES = ("transactions", "fraud_predictions", "alerts")


def _quoted(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{v}'" for v in values)


def _assign_owners(conn: sa.Connection) -> None:
    conn.execute(
        sa.text(
            "UPDATE transactions SET organization_id = "
            "(SELECT u.organization_id FROM users u WHERE u.id = transactions.created_by) "
            "WHERE organization_id IS NULL"
        )
    )
    unowned = sum(
        conn.execute(
            sa.text(f"SELECT COUNT(*) FROM {table} WHERE organization_id IS NULL")
        ).scalar_one()
        for table in _OWNED_TABLES
    )
    if not unowned:
        return

    conn.execute(
        sa.text(
            "INSERT INTO organizations (name, slug, plan, is_active, created_at, updated_at) "
            "VALUES ('Quarantine: records without an owner', :slug, 'standard', :inactive, "
            "CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
        ),
        {"slug": _QUARANTINE_SLUG, "inactive": False},
    )
    quarantine_id = conn.execute(
        sa.text("SELECT id FROM organizations WHERE slug = :slug"), {"slug": _QUARANTINE_SLUG}
    ).scalar_one()
    conn.execute(
        sa.text("UPDATE transactions SET organization_id = :org WHERE organization_id IS NULL"),
        {"org": quarantine_id},
    )
    for table in ("fraud_predictions", "alerts"):
        conn.execute(
            sa.text(
                f"UPDATE {table} SET organization_id = COALESCE((SELECT t.organization_id "
                f"FROM transactions t WHERE t.id = {table}.transaction_id), :org) "
                "WHERE organization_id IS NULL"
            ),
            {"org": quarantine_id},
        )


def _clean_data(conn: sa.Connection) -> None:
    _assign_owners(conn)
    for old, new in _ROLE_MAP.items():
        conn.execute(
            sa.text("UPDATE users SET role = :new WHERE role = :old"), {"new": new, "old": old}
        )
    conn.execute(
        sa.text(f"UPDATE users SET role = 'viewer' WHERE role NOT IN ({_quoted(_ROLES)})")
    )
    conn.execute(sa.text("UPDATE users SET otp_secret = NULL"))
    conn.execute(
        sa.text(
            "UPDATE alerts SET alert_status = 'pending' "
            f"WHERE alert_status NOT IN ({_quoted(_STATUSES)})"
        )
    )
    conn.execute(
        sa.text(
            "UPDATE tenant_configs SET low_threshold = 0.3, high_threshold = 0.7 "
            "WHERE low_threshold >= high_threshold"
        )
    )
    conn.execute(
        sa.text("UPDATE users SET is_active = :off WHERE username = :name"),
        {"off": False, "name": _PUBLISHED_DEMO_USER},
    )
    conn.execute(
        sa.text("UPDATE api_keys SET is_active = :off WHERE hashed_key = :digest"),
        {"off": False, "digest": _PUBLISHED_DEMO_KEY_HASH},
    )


def upgrade() -> None:
    _clean_data(op.get_bind())

    op.create_table(
        "system_settings",
        sa.Column("key", sa.String(50), primary_key=True),
        sa.Column("value", sa.String(255), nullable=False),
        sa.Column("updated_at", sa.DateTime()),
    )

    with op.batch_alter_table("users") as batch:
        batch.add_column(
            sa.Column("token_version", sa.Integer(), nullable=False, server_default="0")
        )
        batch.add_column(
            sa.Column("otp_enabled", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch.add_column(sa.Column("otp_last_step", sa.Integer()))
        batch.create_check_constraint("role_valid", f"role IN ({_quoted(_ROLES)})")

    with op.batch_alter_table("tenant_configs") as batch:
        batch.create_check_constraint("threshold_order", "low_threshold < high_threshold")

    op.drop_index("ix_transactions_transaction_reference", table_name="transactions")
    with op.batch_alter_table("transactions") as batch:
        batch.alter_column("organization_id", existing_type=sa.Integer(), nullable=False)
        batch.create_unique_constraint(
            "uq_transactions_org_reference", ["organization_id", "transaction_reference"]
        )
    op.create_index("ix_transactions_transaction_reference", "transactions", ["transaction_reference"])

    with op.batch_alter_table("fraud_predictions") as batch:
        batch.alter_column("organization_id", existing_type=sa.Integer(), nullable=False)
    with op.batch_alter_table("alerts") as batch:
        batch.alter_column("organization_id", existing_type=sa.Integer(), nullable=False)
        batch.create_check_constraint("status_valid", f"alert_status IN ({_quoted(_STATUSES)})")


def downgrade() -> None:
    """Restore the old schema. Cleaned data is not reverted.

    Fails if two tenants have used the same transaction reference, because the old schema cannot
    represent that.
    """
    with op.batch_alter_table("alerts") as batch:
        batch.drop_constraint(op.f("ck_alerts_status_valid"), type_="check")
        batch.alter_column("organization_id", existing_type=sa.Integer(), nullable=True)
    with op.batch_alter_table("fraud_predictions") as batch:
        batch.alter_column("organization_id", existing_type=sa.Integer(), nullable=True)

    op.drop_index("ix_transactions_transaction_reference", table_name="transactions")
    with op.batch_alter_table("transactions") as batch:
        batch.drop_constraint("uq_transactions_org_reference", type_="unique")
        batch.alter_column("organization_id", existing_type=sa.Integer(), nullable=True)
    op.create_index(
        "ix_transactions_transaction_reference",
        "transactions",
        ["transaction_reference"],
        unique=True,
    )

    with op.batch_alter_table("tenant_configs") as batch:
        batch.drop_constraint(op.f("ck_tenant_configs_threshold_order"), type_="check")
    with op.batch_alter_table("users") as batch:
        batch.drop_constraint(op.f("ck_users_role_valid"), type_="check")
        batch.drop_column("otp_last_step")
        batch.drop_column("otp_enabled")
        batch.drop_column("token_version")
    op.drop_table("system_settings")
