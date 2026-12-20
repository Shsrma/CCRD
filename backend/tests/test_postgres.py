"""Migrations and scoring on PostgreSQL.

Runs when TEST_POSTGRES_URL names a server, as in CI. The tests create and drop a database of their
own and never touch the one in the URL.
"""

import os
import secrets

import pytest
from alembic import command
from conftest import fraud_tx
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session

from app.api.dependencies import TenantContext
from app.core.config import resolve_database_url
from app.database.engine import build_engine
from app.database.migrate import alembic_config, ensure_schema_ready, migrate
from app.fraud_engine import FraudDecisionEngine
from app.models import Alert, Organization, Transaction
from app.services.scoring import score_and_record
from app.services.tenants import provision_organization
from ml.preprocessing.schema import B2BTransaction

SERVER = os.environ.get("TEST_POSTGRES_URL")
pytestmark = pytest.mark.skipif(not SERVER, reason="TEST_POSTGRES_URL is not set")


@pytest.fixture
def engine():
    url = make_url(resolve_database_url(SERVER or ""))
    name = f"ccrd_test_{secrets.token_hex(6)}"
    admin = create_engine(url, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f"CREATE DATABASE {name}"))
    engine = build_engine(url.set(database=name).render_as_string(hide_password=False))
    yield engine
    engine.dispose()
    with admin.connect() as connection:
        connection.execute(text(f"DROP DATABASE {name} WITH (FORCE)"))
    admin.dispose()


def test_migrations_repair_old_data_and_match_the_models(engine):
    command.upgrade(alembic_config(engine), "0001")
    with engine.begin() as connection:
        for statement in (
            "INSERT INTO organizations (name, slug, plan, is_active, created_at) "
            "VALUES ('A', 'a', 'standard', TRUE, now())",
            "INSERT INTO users (username, hashed_password, role, organization_id, is_active, "
            "created_at) VALUES ('officer', 'h', 'fraud_officer', 1, TRUE, now())",
            "INSERT INTO transactions (transaction_reference, organization_id, created_by, amount, "
            "currency, created_at) VALUES ('by-officer', NULL, 1, 5, 'USD', now()), "
            "('unknown', NULL, NULL, 5, 'USD', now())",
        ):
            connection.execute(text(statement))

    migrate(engine)
    ensure_schema_ready(engine)
    command.check(alembic_config(engine))
    with engine.connect() as connection:
        owners = connection.execute(
            text(
                "SELECT t.transaction_reference, o.slug LIKE 'quarantine%' FROM transactions t "
                "JOIN organizations o ON o.id = t.organization_id ORDER BY t.id"
            )
        ).all()
        role = connection.execute(text("SELECT role FROM users")).scalar()
    assert [tuple(row) for row in owners] == [("by-officer", False), ("unknown", True)]
    assert role == "analyst"

    command.downgrade(alembic_config(engine), "0001")
    command.upgrade(alembic_config(engine), "head")
    command.check(alembic_config(engine))


def test_scoring_is_stored_per_tenant(engine):
    migrate(engine)
    scorer = FraudDecisionEngine()
    with Session(engine) as db:
        for slug in ("one", "two"):
            provision_organization(db, slug, slug)
        db.commit()
        for org in db.query(Organization).all():
            context = TenantContext(organization=org, config=org.config, role="api_service")
            tx = B2BTransaction.model_validate(fraud_tx("same_reference"))
            first = score_and_record(db, scorer, context, tx)
            assert score_and_record(db, scorer, context, tx) == first
        assert db.query(Transaction).count() == db.query(Alert).count() == 2
