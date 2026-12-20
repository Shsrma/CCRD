"""The hybrid engine: model plus rules."""

import pytest
from conftest import fraud_tx, legit_tx

from app.fraud_engine import FraudDecisionEngine
from app.fraud_engine.scoring import combine_scores
from app.rules_engine import RuleResult
from ml.evaluation.probes import PROBES
from ml.preprocessing.schema import B2BTransaction


def decide(engine, **fields):
    return engine.evaluate_transaction(B2BTransaction(**fields))


def test_legitimate_transaction_is_approved(operational_model):
    decision = decide(operational_model, **legit_tx())
    assert decision.risk_score < 0.30
    assert (decision.risk_level, decision.recommended_action) == ("LOW", "APPROVE")
    assert decision.is_synthetic_evaluation is True


@pytest.mark.parametrize(
    "fields",
    [
        fraud_tx(),
        legit_tx(
            amount=4200,
            merchant_category="electronics",
            transaction_hour=2,
            country="MX",
            transactions_last_hour=2,
            average_transaction_amount=50,
            failed_transactions_last_day=1,
            device_trust_score=0.08,
        ),
    ],
    ids=["card_testing", "account_takeover"],
)
def test_obvious_fraud_is_declined(operational_model, fields):
    decision = decide(operational_model, **fields)
    assert decision.risk_score >= 0.70
    assert (decision.risk_level, decision.recommended_action) == ("HIGH", "DECLINE")
    assert len(decision.triggered_rules) >= 2


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p["name"])
def test_audit_examples(operational_model, probe):
    """The audit's false positives and the demo fraud cases, at the default tenant thresholds."""
    decision = decide(operational_model, transaction_reference="probe_case", **probe["fields"])
    unwanted = "DECLINE" if probe["expectation"] == "not_declined" else "APPROVE"
    assert decision.recommended_action != unwanted


def test_equal_value_in_another_currency_scores_the_same_risk(operational_model):
    """¥5,000 is about $30, so it must not look like $5,000."""
    yen = decide(
        operational_model,
        **legit_tx(amount=5000, average_transaction_amount=4800, currency="JPY", country="JP"),
    )
    assert yen.recommended_action == "APPROVE"
    assert yen.triggered_rules == []


def rule(severity: str) -> RuleResult:
    return RuleResult(
        rule_name="r", reason_code="R", severity=severity, risk_boost=0.1, description="d"
    )


@pytest.mark.parametrize(
    ("ml", "severities", "low", "high"),
    [
        (0.01, [], 0.0, 0.02),  # the model alone
        (0.01, ["HIGH"], 0.35, 0.69),  # one strong rule: a person looks at it
        (0.01, ["HIGH", "MEDIUM"], 0.75, 1.0),  # corroborated by another rule
        (0.40, ["HIGH"], 0.75, 1.0),  # corroborated by the model
        (None, ["HIGH", "HIGH"], 0.75, 1.0),  # no model
    ],
)
def test_rule_policy(ml, severities, low, high):
    score = combine_scores(ml, [rule(s) for s in severities], 0.1 * len(severities))
    assert low <= score <= high


def test_missing_model_is_reported(tmp_path):
    engine = FraudDecisionEngine(str(tmp_path / "a.joblib"), str(tmp_path / "a.json"))
    assert engine.is_operational() is False
    assert decide(engine, **legit_tx()).scoring_mode == "rules_only"
