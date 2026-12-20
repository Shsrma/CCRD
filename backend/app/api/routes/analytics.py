"""Dashboard aggregates computed in the database over all of the tenant's transactions."""

from fastapi import APIRouter, Depends
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.api.dependencies import TenantContext, require_permission
from app.core.permissions import Permission
from app.database.engine import get_db
from app.models import OPEN_ALERT_STATUSES, Alert, AlertStatus, Transaction
from app.schemas import ActionCounts, AnalyticsSummary, ScoreBucket

router = APIRouter()

_BUCKETS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]


@router.get("/summary", response_model=AnalyticsSummary)
def get_summary(
    context: TenantContext = Depends(require_permission(Permission.TX_READ)),
    db: Session = Depends(get_db),
):
    """Totals by decision, risk-score distribution and alert counts."""
    scored = (
        Transaction.organization_id == context.tenant_id,
        Transaction.risk_score.is_not(None),
    )
    action_rows = (
        db.query(Transaction.recommended_action, func.count())
        .filter(*scored)
        .group_by(Transaction.recommended_action)
        .all()
    )
    bucket = case(
        (Transaction.risk_score < 0.2, 0),
        (Transaction.risk_score < 0.4, 1),
        (Transaction.risk_score < 0.6, 2),
        (Transaction.risk_score < 0.8, 3),
        else_=4,
    ).label("bucket")
    bucket_rows = db.query(bucket, func.count()).filter(*scored).group_by(bucket).all()
    alert_rows = (
        db.query(Alert.alert_status, func.count())
        .filter(Alert.organization_id == context.tenant_id)
        .group_by(Alert.alert_status)
        .all()
    )

    actions = {row[0]: row[1] for row in action_rows}
    buckets = {row[0]: row[1] for row in bucket_rows}
    stored_alerts = {row[0]: row[1] for row in alert_rows}
    alerts = {s.value: stored_alerts.get(s.value, 0) for s in AlertStatus}

    return AnalyticsSummary(
        total=sum(actions.values()),
        actions=ActionCounts(
            approve=actions.get("APPROVE", 0),
            review=actions.get("REVIEW", 0),
            decline=actions.get("DECLINE", 0),
        ),
        score_buckets=[
            ScoreBucket(range=label, count=buckets.get(i, 0)) for i, label in enumerate(_BUCKETS)
        ],
        alerts_by_status=alerts,
        open_alerts=sum(alerts[s] for s in OPEN_ALERT_STATUSES),
    )
