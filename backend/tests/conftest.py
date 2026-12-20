"""Shared fixtures. Every test runs against its own in-memory database."""

import os
import secrets

# Set before the application is imported, so the developer's .env, database and logs stay out of it.
os.environ.update(
    ENVIRONMENT="test",
    SECRET_KEY=secrets.token_hex(32),
    DATABASE_URL="sqlite:///:memory:",
    SERVE_FRONTEND="false",
    DEMO_MODE="false",
    LOG_LEVEL="WARNING",
)

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.rate_limit import login_limiter, signup_limiter  # noqa: E402
from app.core.security import create_access_token, hash_password  # noqa: E402
from app.database.engine import Base, enable_sqlite_foreign_keys, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import User  # noqa: E402
from app.services.tenants import provision_organization  # noqa: E402
from ml.artifact_store import TRAIN_COMMAND  # noqa: E402

PASSWORD = "TestPass123"
_PASSWORD_HASH = hash_password(PASSWORD)  # bcrypt is slow, so hash once


@pytest.fixture
def test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    enable_sqlite_foreign_keys(engine)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override():
        db = factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    login_limiter.clear()
    signup_limiter.clear()
    session = factory()
    try:
        yield session
    finally:
        session.close()
        app.dependency_overrides.clear()
        engine.dispose()


@pytest.fixture
def client(test_db):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def operational_model():
    """For tests about model behaviour. Fails, rather than skips, when no model is available."""
    engine = app.state.fraud_engine
    if not engine.is_operational():
        pytest.fail(f"These tests need a trained model. Run `{TRAIN_COMMAND}` first.")
    return engine


@pytest.fixture
def make_tenant(test_db, client):
    """Create an organization with one signed-in user per role."""

    def _make(slug: str) -> SimpleNamespace:
        org = provision_organization(test_db, slug.title(), slug)
        headers = {}
        for role in ("tenant_admin", "analyst", "viewer"):
            username = f"{slug}-{role}"
            test_db.add(
                User(
                    username=username,
                    hashed_password=_PASSWORD_HASH,
                    role=role,
                    organization_id=org.id,
                )
            )
            test_db.commit()
            headers[role] = _session(test_db, username)
        return SimpleNamespace(
            id=org.id,
            slug=slug,
            admin=headers["tenant_admin"],
            analyst=headers["analyst"],
            viewer=headers["viewer"],
        )

    return _make


@pytest.fixture
def tenant(make_tenant):
    return make_tenant("alpha")


@pytest.fixture
def other_tenant(make_tenant):
    return make_tenant("beta")


@pytest.fixture
def superadmin(test_db, client):
    test_db.add(User(username="root", hashed_password=_PASSWORD_HASH, role="superadmin"))
    test_db.commit()
    return _session(test_db, "root")


def _session(db, username: str) -> dict[str, str]:
    """Issue a token directly. Password login is covered by test_auth.py and is slow by design."""
    user = db.query(User).filter(User.username == username).one()
    claims = {"sub": user.username, "tv": user.token_version}
    token = create_access_token(claims, get_settings().secret_key)
    return {"Authorization": f"Bearer {token}"}


def login(client: TestClient, username: str, password: str = PASSWORD) -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/login", json={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def legit_tx(reference: str = "tx_legit_0001", **changes) -> dict:
    return {
        "transaction_reference": reference,
        "amount": 42.5,
        "currency": "USD",
        "merchant_category": "grocery",
        "transaction_hour": 15,
        "country": "US",
        "customer_age_days": 300,
        "transactions_last_hour": 0,
        "average_transaction_amount": 40.0,
        "failed_transactions_last_day": 0,
        "device_trust_score": 0.95,
        **changes,
    }


def fraud_tx(reference: str = "tx_fraud_0001", **changes) -> dict:
    return legit_tx(
        reference,
        amount=12.0,
        merchant_category="digital_goods",
        transaction_hour=3,
        customer_age_days=5,
        transactions_last_hour=9,
        average_transaction_amount=30.0,
        failed_transactions_last_day=5,
        device_trust_score=0.08,
        **changes,
    )
