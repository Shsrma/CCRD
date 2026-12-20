"""Fraud decision engine: deterministic rules plus the calibrated ML model.

Sequence for each transaction: run the tenant's rules, estimate the fraud probability, combine the
two, then map the score to APPROVE / REVIEW / DECLINE with the tenant's thresholds.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from app.fraud_engine.scoring import combine_scores
from app.rules_engine import RulesEngine
from ml.artifact_store import METADATA_PATH, MODEL_PATH, ArtifactError, load_artifact
from ml.feature_engineering.transformer import INPUT_FEATURES
from ml.preprocessing.schema import (
    B2BTransaction,
    RecommendedAction,
    RiskLevel,
    TransactionScoreResponse,
)

logger = logging.getLogger("app.fraud_engine")

RULES_ONLY_VERSION = "rules-only"
DEFAULT_LOW_THRESHOLD = 0.30
DEFAULT_HIGH_THRESHOLD = 0.70


class FraudDecisionEngine:
    """Arbitrates between business rules and the model's probability estimate."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        rules_engine: Optional[RulesEngine] = None,
    ):
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self.metadata_path = Path(metadata_path) if metadata_path else METADATA_PATH
        self.rules_engine = rules_engine or RulesEngine()
        self.load()

    def load(self) -> None:
        """(Re)load the artifact. An unusable one leaves the engine in explicit rules-only mode."""
        self.pipeline: Any = None
        self.metadata: Dict[str, Any] = {}
        self.version = RULES_ONLY_VERSION
        self.load_error: Optional[str] = None
        self.low_threshold = DEFAULT_LOW_THRESHOLD
        self.high_threshold = DEFAULT_HIGH_THRESHOLD
        try:
            self.pipeline, self.metadata = load_artifact(self.model_path, self.metadata_path)
        except ArtifactError as exc:
            self.load_error = str(exc)
            logger.warning("ML model unavailable, scoring with rules only: %s", exc)
            return
        self.version = self.metadata["version"]
        thresholds = self.metadata.get("threshold_config", {})
        self.low_threshold = thresholds.get("low_risk_upper_bound", DEFAULT_LOW_THRESHOLD)
        self.high_threshold = thresholds.get("medium_risk_upper_bound", DEFAULT_HIGH_THRESHOLD)
        logger.info("Loaded fraud model version %s", self.version)

    def is_operational(self) -> bool:
        """True only when a verified ML model is loaded."""
        return self.pipeline is not None

    def _ml_probability(self, tx: B2BTransaction) -> Optional[float]:
        if self.pipeline is None:
            return None
        row = pd.DataFrame([{name: getattr(tx, name) for name in INPUT_FEATURES}])
        try:
            return float(self.pipeline.predict_proba(row)[0][1])
        except Exception:
            # One failed inference must not block payments; the response says rules_only.
            logger.exception("ML inference failed for %s", tx.transaction_reference)
            return None

    def evaluate_transaction(
        self,
        tx: B2BTransaction,
        low_threshold: Optional[float] = None,
        high_threshold: Optional[float] = None,
        rules_engine: Optional[RulesEngine] = None,
    ) -> TransactionScoreResponse:
        """Score one transaction, optionally with a tenant's own thresholds and rules."""
        low = self.low_threshold if low_threshold is None else low_threshold
        high = self.high_threshold if high_threshold is None else high_threshold

        rule_results, rule_boost = (rules_engine or self.rules_engine).evaluate(tx)
        ml_probability = self._ml_probability(tx)
        score = combine_scores(ml_probability, rule_results, rule_boost)

        if score >= high:
            risk_level, action = RiskLevel.HIGH, RecommendedAction.DECLINE
        elif score >= low:
            risk_level, action = RiskLevel.MEDIUM, RecommendedAction.REVIEW
        else:
            risk_level, action = RiskLevel.LOW, RecommendedAction.APPROVE

        reason_codes = [r.reason_code for r in rule_results]
        if ml_probability is None:
            reason_codes.append("ML_UNAVAILABLE_RULES_ONLY")
        elif ml_probability >= high:
            reason_codes.append("ML_HIGH_RISK_PATTERN")
        elif ml_probability >= low:
            reason_codes.append("ML_MODERATE_RISK_ELEVATION")
        elif not reason_codes:
            reason_codes.append("NORMAL_TRANSACTION_PATTERN")

        return TransactionScoreResponse(
            transaction_reference=tx.transaction_reference,
            risk_score=score,
            risk_level=risk_level,
            recommended_action=action,
            reason_codes=reason_codes,
            triggered_rules=[r.rule_name for r in rule_results],
            model_version=self.version if ml_probability is not None else RULES_ONLY_VERSION,
            scoring_mode="hybrid" if ml_probability is not None else "rules_only",
            is_synthetic_evaluation=True,
        )
