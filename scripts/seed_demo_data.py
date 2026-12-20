"""Create a demo organization with sample transactions, scored by the real engine.

    python scripts/seed_demo_data.py

Runs only when DEMO_MODE=true (in the environment or .env), which production refuses. Every run sets
new random passwords and replaces the demo API key. They are printed once and stored only as hashes.
Transactions are added once; running the script again only rotates the credentials.
"""

import secrets
import sys

import _bootstrap  # noqa: F401  isort: skip
from sqlalchemy.orm import Session

from app.api.dependencies import TenantContext
from app.core.config import get_settings
from app.core.permissions import API_SERVICE, Role
from app.core.security import generate_api_key, hash_password
from app.database.engine import SessionLocal, engine
from app.database.migrate import SchemaError, ensure_schema_ready
from app.fraud_engine import FraudDecisionEngine
from app.models import ApiKey, Organization, User
from app.services.scoring import score_and_record
from app.services.tenants import provision_organization
from ml.preprocessing.schema import B2BTransaction

DEMO_SLUG = "ccrd-demo"
DEMO_KEY_NAME = "Demo ingestion key"
DEMO_ROLES = (Role.TENANT_ADMIN, Role.ANALYST, Role.VIEWER)

# amount, currency, category, hour, country, account age, tx last hour, average, failures, trust
SAMPLES = [
    (34.50, "USD", "grocery", 11, "US", 840, 0, 35.0, 0, 0.96),
    (12.80, "GBP", "retail", 13, "GB", 620, 1, 15.0, 0, 0.92),
    (5000, "JPY", "grocery", 17, "JP", 900, 0, 4500, 0, 0.91),
    (2500, "INR", "retail", 19, "IN", 410, 0, 2200, 0, 0.88),
    (620.0, "EUR", "travel", 21, "FR", 1200, 0, 140.0, 0, 0.90),
    (2200.0, "USD", "electronics", 15, "US", 800, 1, 150.0, 0, 0.90),
    (49.99, "CAD", "digital_goods", 1, "CA", 520, 0, 50.0, 0, 0.95),
    (115.0, "AUD", "grocery", 18, "AU", 380, 1, 90.0, 0, 0.91),
    (6500.0, "USD", "travel", 14, "US", 1500, 0, 400.0, 0, 0.90),
    (480.0, "USD", "travel", 15, "US", 45, 2, 90.0, 1, 0.52),
    (550.0, "USD", "gaming", 23, "US", 15, 2, 70.0, 1, 0.30),
    (12.0, "USD", "digital_goods", 3, "US", 30, 9, 60.0, 4, 0.12),
    (3500.0, "USD", "electronics", 3, "US", 800, 2, 60.0, 2, 0.10),
    (1500.0, "USD", "crypto", 22, "US", 2, 1, 900.0, 1, 0.28),
    (2900.0, "EUR", "transfer", 4, "DE", 600, 4, 80.0, 3, 0.14),
]


def seed(db: Session, scorer: FraudDecisionEngine) -> dict[str, str]:
    """Create or refresh the demo tenant and return its new credentials."""
    org = db.query(Organization).filter(Organization.slug == DEMO_SLUG).first()
    if org is None:
        org = provision_organization(db, "CCRD Demo Merchant", DEMO_SLUG)

    credentials = {}
    for role in DEMO_ROLES:
        username = f"demo_{role.value}"
        user = db.query(User).filter(User.username == username).first()
        if user is None:
            user = User(username=username, role=role.value, organization_id=org.id, token_version=0)
            db.add(user)
        elif user.organization_id != org.id:
            raise RuntimeError(f"User {username!r} already exists in another organization")
        password = secrets.token_urlsafe(12) + "A1"  # meets the password policy
        user.hashed_password = hash_password(password)
        user.token_version += 1  # sign out sessions opened with the old password
        credentials[username] = password

    db.query(ApiKey).filter(
        ApiKey.organization_id == org.id, ApiKey.key_name == DEMO_KEY_NAME
    ).delete()
    raw_key, prefix, hashed = generate_api_key("test")
    db.add(
        ApiKey(organization_id=org.id, key_name=DEMO_KEY_NAME, key_prefix=prefix, hashed_key=hashed)
    )
    db.commit()
    if org.config is None:
        raise RuntimeError("The demo organization has no configuration")
    credentials["API key"] = raw_key

    context = TenantContext(organization=org, config=org.config, role=API_SERVICE)
    for number, values in enumerate(SAMPLES, start=1):
        fields = dict(zip(B2BTransaction.model_fields, (f"tx_demo_{number:04d}", *values)))
        score_and_record(db, scorer, context, B2BTransaction.model_validate(fields))
    return credentials


def main() -> int:
    settings = get_settings()
    if not settings.demo_mode or settings.environment == "production":
        print("Refusing to seed: set DEMO_MODE=true outside production first.", file=sys.stderr)
        return 1
    try:
        ensure_schema_ready(engine)
    except SchemaError as exc:
        print(exc, file=sys.stderr)
        return 1

    scorer = FraudDecisionEngine()
    if not scorer.is_operational():
        print(
            "Warning: no trained model, so the samples are scored by rules only.", file=sys.stderr
        )
    with SessionLocal() as db:
        credentials = seed(db, scorer)
    print("Demo organization ready. These credentials are shown only once:")
    for name, value in credentials.items():
        print(f"  {name:<20} {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
