"""Offline evaluation of the decision a merchant receives: rules and model combined.

Uses the production rules engine and score combination, so offline numbers describe deployed code.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.fraud_engine.scoring import combine_scores  # noqa: E402
from app.rules_engine import RuleResult, RulesEngine  # noqa: E402
from ml.feature_engineering.transformer import INPUT_FEATURES  # noqa: E402
from ml.preprocessing.schema import B2BTransaction  # noqa: E402

RuleOutcome = Tuple[List[RuleResult], float]

# Illustrative business costs in USD. They are assumptions, not measurements.
COSTS = {"missed_fraud": 250.0, "declined_customer": 40.0, "manual_review": 5.0}
# Share of reviewed fraud that analysts are assumed to catch.
REVIEW_CATCH_RATE = 0.85


def evaluate_rules(df: pd.DataFrame) -> List[RuleOutcome]:
    engine = RulesEngine()
    columns = ["transaction_reference", *INPUT_FEATURES]
    return [
        engine.evaluate(B2BTransaction.model_validate(record))
        for record in df[columns].to_dict("records")
    ]


def hybrid_scores(probabilities: np.ndarray, outcomes: List[RuleOutcome]) -> np.ndarray:
    return np.array(
        [
            combine_scores(float(p), results, boost)
            for p, (results, boost) in zip(probabilities, outcomes, strict=True)
        ]
    )


def previous_policy_scores(probabilities: np.ndarray, outcomes: List[RuleOutcome]) -> np.ndarray:
    """The earlier combination, where any single HIGH rule forced a decline. For comparison only."""
    scores = []
    for p, (results, boost) in zip(probabilities, outcomes, strict=True):
        if any(r.severity == "HIGH" for r in results):
            scores.append(max(0.75, min(1.0, p + boost)))
        else:
            scores.append(min(1.0, max(p, p * 0.70 + boost * 0.30)))
    return np.array(scores)


def decision_metrics(
    y_true: np.ndarray, scores: np.ndarray, low: float, high: float
) -> Dict[str, Any]:
    """How legitimate and fraudulent transactions are routed by the two thresholds."""
    declined = scores >= high
    reviewed = (scores >= low) & ~declined
    fraud = y_true == 1
    legit = ~fraud
    cost = (
        COSTS["missed_fraud"] * (fraud & ~declined & ~reviewed).sum()
        + COSTS["missed_fraud"] * (1 - REVIEW_CATCH_RATE) * (fraud & reviewed).sum()
        + COSTS["declined_customer"] * (legit & declined).sum()
        + COSTS["manual_review"] * reviewed.sum()
    )

    def rate(mask: np.ndarray, group: np.ndarray) -> float:
        return round(float((mask & group).sum() / max(1, group.sum())), 4)

    return {
        "legitimate_approved": rate(~declined & ~reviewed, legit),
        "legitimate_reviewed": rate(reviewed, legit),
        "legitimate_declined": rate(declined, legit),
        "fraud_declined": rate(declined, fraud),
        "fraud_reviewed": rate(reviewed, fraud),
        "fraud_missed": rate(~declined & ~reviewed, fraud),
        "review_rate": round(float(reviewed.mean()), 4),
        "expected_cost_per_1000_tx": round(float(cost / len(y_true) * 1000), 2),
    }


def choose_thresholds(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Cheapest (low, high) pair. ``high`` stays at or below 0.75, the corroborated-rule floor."""
    pairs = [
        (round(low, 2), round(high, 2))
        for low in np.arange(0.05, 0.36, 0.01)
        for high in np.arange(0.40, 0.76, 0.05)
    ]
    return min(
        pairs,
        key=lambda pair: decision_metrics(y_true, scores, *pair)["expected_cost_per_1000_tx"],
    )
