"""Fraud alert queue. Every query is limited to the caller's organization."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.dependencies import TenantContext, require_permission
from app.core.errors import ApiError
from app.core.logger import logger
from app.core.permissions import Permission
from app.database.engine import get_db
from app.models import Alert, AlertStatus
from app.schemas import AlertResponse, AlertUpdate

router = APIRouter()

_can_read = require_permission(Permission.ALERT_READ)
_can_write = require_permission(Permission.ALERT_WRITE)


def _parse_status(value: str) -> AlertStatus:
    """Query-string statuses answer 400, as they always have in this API."""
    try:
        return AlertStatus(value)
    except ValueError:
        valid = [s.value for s in AlertStatus]
        raise ApiError(400, f"Invalid status. Valid options: {valid}", "invalid_status") from None


def _get_tenant_alert(db: Session, context: TenantContext, alert_id: int) -> Alert:
    """Another tenant's alert is reported exactly like one that does not exist."""
    alert = (
        db.query(Alert)
        .filter(Alert.id == alert_id, Alert.organization_id == context.tenant_id)
        .first()
    )
    if alert is None:
        raise ApiError(404, "Alert not found", "not_found")
    return alert


def _set_status(
    db: Session, context: TenantContext, alert_id: int, new_status: AlertStatus
) -> Alert:
    alert = _get_tenant_alert(db, context, alert_id)
    alert.alert_status = new_status.value
    db.commit()
    db.refresh(alert)
    user_id = context.user.id if context.user else None
    logger.info("Alert %s set to %s by user id=%s", alert_id, new_status.value, user_id)
    return alert


@router.get("", response_model=list[AlertResponse])
@router.get("/", response_model=list[AlertResponse], include_in_schema=False)
def get_alerts(
    alert_status: str | None = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    context: TenantContext = Depends(_can_read),
    db: Session = Depends(get_db),
):
    """List alerts, newest first."""
    query = db.query(Alert).filter(Alert.organization_id == context.tenant_id)
    if alert_status:
        query = query.filter(Alert.alert_status == _parse_status(alert_status).value)
    return query.order_by(Alert.created_at.desc(), Alert.id.desc()).offset(skip).limit(limit).all()


@router.get("/pending/count")
def get_pending_alerts_count(
    context: TenantContext = Depends(_can_read), db: Session = Depends(get_db)
):
    """Number of pending alerts in the caller's organization."""
    count = (
        db.query(Alert)
        .filter(
            Alert.organization_id == context.tenant_id,
            Alert.alert_status == AlertStatus.PENDING.value,
        )
        .count()
    )
    return {"pending_count": count}


@router.get("/{alert_id}", response_model=AlertResponse)
def get_alert(
    alert_id: int, context: TenantContext = Depends(_can_read), db: Session = Depends(get_db)
):
    return _get_tenant_alert(db, context, alert_id)


@router.put("/{alert_id}", response_model=AlertResponse)
def update_alert(
    alert_id: int,
    payload: AlertUpdate,
    context: TenantContext = Depends(_can_write),
    db: Session = Depends(get_db),
):
    """Change the status of an alert. Used by the dashboard."""
    return _set_status(db, context, alert_id, payload.status)


@router.patch("/{alert_id}/status", response_model=AlertResponse)
def update_alert_status(
    alert_id: int,
    new_status: str,
    context: TenantContext = Depends(_can_write),
    db: Session = Depends(get_db),
):
    """Change the status of an alert through a query parameter."""
    return _set_status(db, context, alert_id, _parse_status(new_status))
