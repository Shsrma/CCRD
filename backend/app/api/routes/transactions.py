"""Transaction scoring and history. Every query is limited to the caller's organization."""

import re

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.orm import Session

from app.api.dependencies import TenantContext, require_permission
from app.core.errors import ApiError
from app.core.permissions import Permission
from app.database.engine import get_db
from app.fraud_engine import FraudDecisionEngine
from app.models import Transaction
from app.schemas import (
    B2BTransaction,
    PaginatedTransactionsResponse,
    RecommendedAction,
    RiskLevel,
    TransactionDetailResponse,
    TransactionInput,
    TransactionScoreResponse,
)
from app.services.scoring import score_and_record

router = APIRouter()

_can_read = require_permission(Permission.TX_READ)
_can_score = require_permission(Permission.TX_SCORE)

_MAX_SQL_INTEGER = 2**31 - 1


def get_fraud_engine(request: Request) -> FraudDecisionEngine:
    return request.app.state.fraud_engine


@router.post("/score", response_model=TransactionScoreResponse)
def score_transaction(
    tx: B2BTransaction,
    context: TenantContext = Depends(_can_score),
    engine: FraudDecisionEngine = Depends(get_fraud_engine),
    db: Session = Depends(get_db),
):
    """Score a transaction with the tenant's rules and the ML model, and store the decision.

    `transaction_reference` is an idempotency key within the organization. Repeating an identical
    request returns the original decision; reusing the reference for different data returns 409.
    """
    return score_and_record(db, engine, context, tx)


def _choice(enum_type: type[RiskLevel] | type[RecommendedAction], value: str, field: str) -> str:
    """Case-insensitive filter value, rejected when unknown instead of matching nothing."""
    try:
        return enum_type(value.upper()).value
    except ValueError:
        valid = [member.value for member in enum_type]
        raise ApiError(400, f"Invalid {field}. Valid options: {valid}", "invalid_filter") from None


def _list(
    db: Session,
    context: TenantContext,
    skip: int,
    limit: int,
    risk_level: str | None = None,
    action: str | None = None,
) -> PaginatedTransactionsResponse:
    query = db.query(Transaction).filter(Transaction.organization_id == context.tenant_id)
    if risk_level:
        query = query.filter(Transaction.risk_level == _choice(RiskLevel, risk_level, "risk_level"))
    if action:
        query = query.filter(
            Transaction.recommended_action == _choice(RecommendedAction, action, "action")
        )
    total = query.count()
    records = (
        query.order_by(Transaction.created_at.desc(), Transaction.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return PaginatedTransactionsResponse(
        total=total,
        skip=skip,
        limit=limit,
        transactions=[TransactionDetailResponse.model_validate(r) for r in records],
    )


@router.get("", response_model=PaginatedTransactionsResponse)
def list_transactions(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=1000),
    risk_level: str | None = None,
    action: str | None = None,
    context: TenantContext = Depends(_can_read),
    db: Session = Depends(get_db),
):
    """List scored transactions, newest first. `total` counts every match, not just this page."""
    return _list(db, context, skip, limit, risk_level, action)


# Fixed paths must be declared before "/{reference_or_id}", which would otherwise capture them.
@router.get("/history", response_model=PaginatedTransactionsResponse, deprecated=True)
def get_legacy_transaction_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    context: TenantContext = Depends(_can_read),
    db: Session = Depends(get_db),
):
    """Deprecated alias of `GET /api/v1/transactions`."""
    return _list(db, context, skip, limit)


@router.post("/predict", deprecated=True)
def predict_legacy_transaction(_: TransactionInput, __: TenantContext = Depends(_can_score)):
    """Retired. The PCA model behind it was never part of this project; use `/score`."""
    raise ApiError(
        410, "This endpoint is retired. Use POST /api/v1/transactions/score", "endpoint_retired"
    )


@router.get("/{reference_or_id}", response_model=TransactionDetailResponse)
def get_transaction(
    reference_or_id: str,
    context: TenantContext = Depends(_can_read),
    db: Session = Depends(get_db),
):
    """Get one transaction by merchant reference, or by numeric id if no reference matches."""
    query = db.query(Transaction).filter(Transaction.organization_id == context.tenant_id)
    tx = query.filter(Transaction.transaction_reference == reference_or_id).first()
    if tx is None and re.fullmatch(r"[0-9]{1,10}", reference_or_id):
        if int(reference_or_id) <= _MAX_SQL_INTEGER:
            tx = query.filter(Transaction.id == int(reference_or_id)).first()
    if tx is None:
        raise ApiError(404, "Transaction not found", "not_found")
    return tx
