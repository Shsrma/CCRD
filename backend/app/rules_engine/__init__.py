"""
Rules Engine package.
"""

from app.rules_engine.base import BaseRule, RuleResult
from app.rules_engine.engine import RulesEngine
from app.rules_engine.rules import (
    HighAmountRule,
    HighVelocityRule,
    MultipleFailedAttemptsRule,
    NewAccountHighRiskCategoryRule,
    UntrustedDeviceRule,
    UnusualNightHourRule,
)

__all__ = [
    "BaseRule",
    "RuleResult",
    "RulesEngine",
    "HighAmountRule",
    "HighVelocityRule",
    "UnusualNightHourRule",
    "MultipleFailedAttemptsRule",
    "UntrustedDeviceRule",
    "NewAccountHighRiskCategoryRule",
]
