"""
Rules Engine coordinator for CCRD Fraud Intelligence Platform.
Executes configured rules in sequence, aggregates triggered results, and produces reason codes.
"""

from typing import Any, Dict, List, Optional, Tuple

from app.rules_engine.base import BaseRule, RuleResult
from app.rules_engine.config import RulesConfig
from app.rules_engine.rules import (
    HighAmountRule,
    HighVelocityRule,
    MultipleFailedAttemptsRule,
    NewAccountHighRiskCategoryRule,
    UntrustedDeviceRule,
    UnusualNightHourRule,
)


class RulesEngine:
    """
    Evaluates transactions across a registered collection of business fraud rules.
    """

    def __init__(self, rules: Optional[List[BaseRule]] = None):
        self.rules = rules if rules is not None else self._build(RulesConfig())

    @classmethod
    def from_config(cls, config: RulesConfig) -> "RulesEngine":
        """Build the rule suite using a tenant's parameters."""
        return cls(cls._build(config))

    @staticmethod
    def _build(config: RulesConfig) -> List[BaseRule]:
        return [
            HighAmountRule(**config.high_amount.model_dump()),
            HighVelocityRule(**config.high_velocity.model_dump()),
            UnusualNightHourRule(**config.unusual_night_hour.model_dump()),
            MultipleFailedAttemptsRule(**config.failed_attempts.model_dump()),
            UntrustedDeviceRule(**config.untrusted_device.model_dump()),
            NewAccountHighRiskCategoryRule(**config.new_account_high_risk.model_dump()),
        ]

    def evaluate(self, transaction: Any) -> Tuple[List[RuleResult], float]:
        """
        Executes all active rules against a transaction.

        Returns:
            Tuple of (triggered_rule_results, composite_rule_risk_modifier)
        """
        triggered = []
        total_boost = 0.0

        for rule in self.rules:
            result = rule.evaluate(transaction)
            if result is not None:
                triggered.append(result)
                total_boost += result.risk_boost

        # Cap the rule risk modifier to at most 0.85
        rule_modifier = min(total_boost, 0.85)
        return triggered, rule_modifier

    def get_registered_rules(self) -> List[Dict[str, Any]]:
        """Returns metadata about all registered rules."""
        return [
            {
                "name": rule.name,
                "description": rule.description,
                "enabled": rule.enabled,
                "severity": rule.max_severity,
                "score_boost": rule.max_risk_boost,
            }
            for rule in self.rules
        ]
