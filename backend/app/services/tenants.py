"""Tenant provisioning and configuration loading."""

import re
import secrets

from sqlalchemy.orm import Session

from app.core.logger import logger
from app.models import Organization, TenantConfig
from app.rules_engine.config import RulesConfig, parse_rules_config
from app.services.settings import read_settings

DEFAULT_LOW_THRESHOLD = 0.30


def unique_slug(name: str) -> str:
    """Readable slug with a random suffix, so signups cannot probe for existing tenants."""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:80] or "org"
    return f"{base}-{secrets.token_hex(4)}"


def provision_organization(
    db: Session, name: str, slug: str, plan: str = "standard"
) -> Organization:
    """Add an organization with its default configuration. The caller commits."""
    org = Organization(name=name, slug=slug, plan=plan)
    org.config = TenantConfig(
        low_threshold=DEFAULT_LOW_THRESHOLD,
        high_threshold=float(read_settings(db)["fraud_threshold"]),
        rules_config="{}",
    )
    db.add(org)
    db.flush()
    return org


def load_rules_config(config: TenantConfig) -> RulesConfig:
    """Parse the stored rules. A corrupt row falls back to defaults instead of failing requests."""
    try:
        return parse_rules_config(config.rules_config or "{}")
    except ValueError:
        logger.error(
            "Stored rules_config of organization %s is invalid; using default rules",
            config.organization_id,
        )
        return RulesConfig()
