"""Configuration, migrations and startup checks, on temporary databases only."""

import sqlite3

import pytest
from alembic import command
from pydantic import ValidationError

from app import PROJECT_ROOT
from app.core.config import Settings, resolve_database_url
from app.database.engine import build_engine
from app.database.migrate import SchemaError, alembic_config, ensure_schema_ready, migrate

GOOD_KEY = "k9" * 20


class TestSettings:
    @pytest.mark.parametrize(
        "key", ["", "short", "CHANGE_ME_IN_PRODUCTION_123456789000", "replace-me-" + "x" * 40]
    )
    def test_weak_secret_is_refused(self, key):
        with pytest.raises(ValidationError):
            Settings(secret_key=key, _env_file=None)

    def test_secret_has_no_default(self, monkeypatch):
        monkeypatch.delenv("SECRET_KEY")
        with pytest.raises(ValidationError):
            Settings(_env_file=None)

    @pytest.mark.parametrize(
        "unsafe", [{"demo_mode": True}, {"debug": True}, {"cors_origins": "*"}]
    )
    def test_production_refuses_unsafe_options(self, unsafe):
        options = {"secret_key": GOOD_KEY, "environment": "production", "_env_file": None}
        Settings(**options)
        with pytest.raises(ValidationError):
            Settings(**options, **unsafe)

    def test_database_path_ignores_working_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        expected = f"sqlite:///{(PROJECT_ROOT / 'fraud.db').as_posix()}"
        assert resolve_database_url("sqlite:///fraud.db") == expected
        assert resolve_database_url("sqlite:///./fraud.db") == expected

    def test_postgres_uses_the_installed_driver(self):
        assert resolve_database_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def engine(db_path):
    engine = build_engine(f"sqlite:///{db_path.as_posix()}")
    yield engine
    engine.dispose()


def execute(path, *statements):
    connection = sqlite3.connect(path)
    try:
        with connection:
            rows = [connection.execute(s).fetchall() for s in statements]
    finally:
        connection.close()
    return rows[-1]


NOW = "'2026-01-01 00:00:00'"
ORG = (
    "INSERT INTO organizations (id, name, slug, plan, is_active, created_at, updated_at) "
    "VALUES ({id}, '{slug}', '{slug}', 'standard', 1, " + NOW + ", " + NOW + ")"
)


def make_old_database(engine, path):
    """An unversioned database in the earlier schema, containing the problems it allowed."""
    command.upgrade(alembic_config(engine), "0001")
    tx = (
        "INSERT INTO transactions (id, transaction_reference, organization_id, created_by, "
        "amount, currency, created_at)"
    )
    alert = (
        "INSERT INTO alerts (id, transaction_id, organization_id, fraud_score, threshold, "
        "severity, alert_status, created_at)"
    )
    user = (
        "INSERT INTO users (id, username, hashed_password, role, organization_id, is_active, "
        "created_at, otp_secret)"
    )
    execute(
        path,
        "DROP TABLE alembic_version",
        ORG.format(id=1, slug="a"),
        "INSERT INTO tenant_configs (id, organization_id, low_threshold, high_threshold, "
        f"rules_config, created_at, updated_at) VALUES (1, 1, 0.9, 0.2, '{{}}', {NOW}, {NOW})",
        f"{user} VALUES (1, 'officer', 'h', 'fraud_officer', 1, 1, {NOW}, '123456')",
        f"{user} VALUES (2, 'stranger', 'h', 'wizard', NULL, 1, {NOW}, NULL)",
        f"{user} VALUES (3, 'fraud_analyst', 'h', 'analyst', 1, 1, {NOW}, NULL)",
        f"{tx} VALUES (1, 'owned', 1, 1, 5, 'USD', {NOW})",
        f"{tx} VALUES (2, 'by-officer', NULL, 1, 5, 'USD', {NOW})",
        f"{tx} VALUES (3, 'unknown', NULL, NULL, 5, 'USD', {NOW})",
        f"{alert} VALUES (1, 2, NULL, 0.9, 0.3, 'HIGH', 'BOGUS', {NOW})",
        f"{alert} VALUES (2, 3, NULL, 0.9, 0.3, 'HIGH', 'resolved', {NOW})",
    )


class TestMigrations:
    def test_empty_database_is_created_at_startup(self, engine):
        ensure_schema_ready(engine)
        ensure_schema_ready(engine)
        command.check(alembic_config(engine))  # models and migrations agree

    def test_existing_database_needs_an_explicit_migration(self, engine, db_path):
        make_old_database(engine, db_path)
        before = db_path.read_bytes()
        with pytest.raises(SchemaError, match="app.database.migrate"):
            ensure_schema_ready(engine)
        assert db_path.read_bytes() == before

    def test_upgrade_keeps_and_repairs_data(self, engine, db_path):
        make_old_database(engine, db_path)
        before = db_path.read_bytes()
        backup = migrate(engine)
        assert backup.read_bytes() == before
        ensure_schema_ready(engine)

        quarantine = execute(
            db_path, "SELECT id, is_active FROM organizations WHERE slug LIKE 'quarantine%'"
        )
        assert quarantine == [(2, 0)]
        owners = execute(db_path, "SELECT id, organization_id FROM transactions ORDER BY id")
        assert owners == [(1, 1), (2, 1), (3, 2)]
        alerts = execute(
            db_path, "SELECT id, organization_id, alert_status FROM alerts ORDER BY id"
        )
        assert alerts == [(1, 1, "pending"), (2, 2, "resolved")]
        users = execute(
            db_path, "SELECT username, role, is_active, otp_secret FROM users ORDER BY id"
        )
        assert users == [
            ("officer", "analyst", 1, None),
            ("stranger", "viewer", 1, None),
            ("fraud_analyst", "analyst", 0, None),
        ]
        limits = execute(db_path, "SELECT low_threshold, high_threshold FROM tenant_configs")
        assert limits == [(0.3, 0.7)]
        assert migrate(engine) is None  # already current: no second backup

    def test_references_are_unique_per_tenant(self, engine, db_path):
        migrate(engine)
        tx = (
            "INSERT INTO transactions (transaction_reference, organization_id, amount, currency, "
            "created_at)"
        )
        execute(
            db_path,
            ORG.format(id=1, slug="a"),
            ORG.format(id=2, slug="b"),
            f"{tx} VALUES ('same-ref', 1, 5, 'USD', {NOW})",
            f"{tx} VALUES ('same-ref', 2, 5, 'USD', {NOW})",
        )
        for org in ("1", "NULL"):
            with pytest.raises(sqlite3.IntegrityError):
                execute(db_path, f"{tx} VALUES ('same-ref', {org}, 5, 'USD', {NOW})")

    def test_downgrade_and_upgrade(self, engine):
        migrate(engine)
        command.downgrade(alembic_config(engine), "0001")
        command.upgrade(alembic_config(engine), "head")
        command.check(alembic_config(engine))

    def test_unrelated_database_is_refused_untouched(self, engine, db_path):
        execute(db_path, "CREATE TABLE transactions (id INTEGER)", "CREATE TABLE users (id INT)")
        before = db_path.read_bytes()
        with pytest.raises(SchemaError):
            migrate(engine)
        assert db_path.read_bytes() == before
        assert list(db_path.parent.glob("*backup*")) == []
