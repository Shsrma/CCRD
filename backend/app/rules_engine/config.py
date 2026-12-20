"""Schema for the per-tenant ``rules_config`` JSON document.

Unknown sections, unknown keys and out-of-range values are rejected when the configuration is
saved, so scoring never meets a configuration that it cannot use. Amounts are in USD.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_RULES_CONFIG_LENGTH = 4096


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True


class HighAmountConfig(_Section):
    absolute_threshold: float = Field(5000.0, gt=0, le=1_000_000)
    ratio_threshold: float = Field(8.0, gt=1, le=1000)


class HighVelocityConfig(_Section):
    velocity_threshold: int = Field(5, ge=1, le=1000)


class UnusualNightHourConfig(_Section):
    amount_threshold: float = Field(300.0, ge=0, le=1_000_000)


class FailedAttemptsConfig(_Section):
    failure_threshold: int = Field(3, ge=1, le=500)


class UntrustedDeviceConfig(_Section):
    trust_threshold: float = Field(0.25, ge=0, le=1)


class NewAccountConfig(_Section):
    max_age_days: int = Field(14, ge=0, le=3650)
    min_amount: float = Field(200.0, ge=0, le=1_000_000)


class RulesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    high_amount: HighAmountConfig = Field(default_factory=HighAmountConfig)
    high_velocity: HighVelocityConfig = Field(default_factory=HighVelocityConfig)
    unusual_night_hour: UnusualNightHourConfig = Field(default_factory=UnusualNightHourConfig)
    failed_attempts: FailedAttemptsConfig = Field(default_factory=FailedAttemptsConfig)
    untrusted_device: UntrustedDeviceConfig = Field(default_factory=UntrustedDeviceConfig)
    new_account_high_risk: NewAccountConfig = Field(default_factory=NewAccountConfig)


def parse_rules_config(raw: str | dict[str, Any]) -> RulesConfig:
    """Parse a JSON string or object. Raises ValueError with a readable message."""
    if isinstance(raw, str):
        if len(raw) > MAX_RULES_CONFIG_LENGTH:
            raise ValueError("rules_config is too long")
        try:
            raw = json.loads(raw)
        except (ValueError, RecursionError):
            raise ValueError("rules_config is not valid JSON") from None
    if not isinstance(raw, dict):
        raise ValueError("rules_config must be a JSON object")
    try:
        return RulesConfig.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        raise ValueError(f"rules_config is invalid: {problems}") from None
