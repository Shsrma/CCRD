"""Scoring a transaction and recording the decision."""

import json
import logging

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.dependencies import TenantContext
from app.core.errors import ApiError
from app.fraud_engine import FraudDecisionEngine
from app.fraud_engine.engine import RULES_ONLY_VERSION
from app.models import Alert, FraudPrediction, Transaction
from app.rules_engine import RulesEngine
from ml.feature_engineering.transformer import INPUT_FEATURES
from ml.preprocessing.schema import (
    B2BTransaction,
    RecommendedAction,
    RiskLevel,
    TransactionScoreResponse,
)

logger = logging.getLogger("app.scoring")


def parse_json_list(raw: str | None) -> list[str]:
    try:
        value = json.loads(raw or "[]")
    except ValueError:
        return []
    return value if isinstance(value, list) else []


def _find_existing(db: Session, organization_id: int, reference: str) -> Transaction | None:
    return (
        db.query(Transaction)
        .filter(
            Transaction.organization_id == organization_id,
            Transaction.transaction_reference == reference,
        )
        .first()
    )


def _replay(existing: Transaction, tx: B2BTransaction) -> TransactionScoreResponse:
    """Return the stored decision for a repeated request, if it really is the same request."""
    same_request = all(getattr(existing, f) == getattr(tx, f) for f in INPUT_FEATURES)
    if not same_request or existing.risk_score is None:
        raise ApiError(
            409,
            "transaction_reference was already used for a transaction with different details",
            "reference_conflict",
        )
    version = existing.model_version or RULES_ONLY_VERSION
    return TransactionScoreResponse(
        transaction_reference=tx.transaction_reference,
        risk_score=existing.risk_score,
        risk_level=RiskLevel(existing.risk_level),
        recommended_action=RecommendedAction(existing.recommended_action),
        reason_codes=parse_json_list(existing.reason_codes),
        triggered_rules=parse_json_list(existing.triggered_rules),
        model_version=version,
        scoring_mode="rules_only" if version == RULES_ONLY_VERSION else "hybrid",
    )


def score_and_record(
    db: Session, engine: FraudDecisionEngine, context: TenantContext, tx: B2BTransaction
) -> TransactionScoreResponse:
    """Score ``tx`` for the tenant, storing transaction, audit record and alert atomically."""
    org_id = context.tenant_id
    existing = _find_existing(db, org_id, tx.transaction_reference)
    if existing is not None:
        return _replay(existing, tx)

    low, high = context.config.low_threshold, context.config.high_threshold
    decision = engine.evaluate_transaction(
        tx,
        low_threshold=low,
        high_threshold=high,
        rules_engine=RulesEngine.from_config(context.rules_config),
    )
    action = RecommendedAction(decision.recommended_action)
    outcome = {
        "risk_score": decision.risk_score,
        "risk_level": RiskLevel(decision.risk_level).value,
        "recommended_action": action.value,
        "reason_codes": json.dumps(decision.reason_codes),
        "triggered_rules": json.dumps(decision.triggered_rules),
        "model_version": decision.model_version,
    }
    record = Transaction(
        transaction_reference=tx.transaction_reference,
        organization_id=org_id,
        created_by=context.user.id if context.user else None,
        **{name: getattr(tx, name) for name in INPUT_FEATURES},
        **outcome,
    )
    record.predictions.append(
        FraudPrediction(
            transaction_reference=tx.transaction_reference, organization_id=org_id, **outcome
        )
    )
    if action is not RecommendedAction.APPROVE:
        declined = action is RecommendedAction.DECLINE
        record.alerts.append(
            Alert(
                transaction_reference=tx.transaction_reference,
                organization_id=org_id,
                fraud_score=decision.risk_score,
                threshold=high if declined else low,
                severity="HIGH" if declined else "MEDIUM",
            )
        )

    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        # A concurrent request with the same reference won the race; answer like a repeat.
        db.rollback()
        existing = _find_existing(db, org_id, tx.transaction_reference)
        if existing is None:
            raise
        return _replay(existing, tx)

    logger.info("Scored transaction id=%s organization id=%s: %s", record.id, org_id, action.value)
    return decision
