"""Health and model metadata."""

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import __version__
from app.api.dependencies import TenantContext, require_permission
from app.api.routes.transactions import get_fraud_engine
from app.core.logger import logger
from app.core.permissions import Permission
from app.database.engine import get_db
from app.fraud_engine import FraudDecisionEngine
from app.rules_engine import RulesEngine
from app.schemas import ModelInfoResponse, RuleInfo
from ml.feature_engineering.transformer import INPUT_FEATURES

router = APIRouter(tags=["System"])


@router.get("/health")
@router.get("/api/v1/health")
def health_check(
    engine: FraudDecisionEngine = Depends(get_fraud_engine), db: Session = Depends(get_db)
):
    """`healthy`, `degraded` (scoring with rules only) or `unavailable` (503, no database)."""
    try:
        db.execute(text("SELECT 1"))
        database_ok = True
    except SQLAlchemyError:
        logger.exception("Health check could not reach the database")
        database_ok = False

    operational = engine.is_operational()
    if not database_ok:
        state = "unavailable"
    else:
        state = "healthy" if operational else "degraded"
    body = {
        "status": state,
        "service": "CCRD Real-Time Fraud Intelligence API",
        "version": __version__,
        "database_connected": database_ok,
        "product_model_operational": operational,
        "model_version": engine.version,
    }
    return JSONResponse(body, status_code=200 if database_ok else 503)


@router.get("/api/v1/model/info", response_model=ModelInfoResponse)
def get_model_info(
    context: TenantContext = Depends(require_permission(Permission.MODEL_READ)),
    engine: FraudDecisionEngine = Depends(get_fraud_engine),
):
    """The loaded model, its recorded evaluation, and the tenant's effective thresholds and rules.

    Metrics come from the metadata of the artifact that is loaded, and are null without one.
    """
    metadata = engine.metadata
    return ModelInfoResponse(
        model_name=metadata.get("model_name"),
        model_type=metadata.get("model_type"),
        version=engine.version,
        is_operational=engine.is_operational(),
        unavailable_reason=engine.load_error,
        trained_at=metadata.get("training_timestamp"),
        threshold_config={
            "low_risk_upper_bound": context.config.low_threshold,
            "medium_risk_upper_bound": context.config.high_threshold,
        },
        input_features=list(INPUT_FEATURES),
        registered_rules=[
            RuleInfo(**rule)
            for rule in RulesEngine.from_config(context.rules_config).get_registered_rules()
        ],
        evaluation_metrics=metadata.get("evaluation_metrics"),
        evaluation_context=metadata.get("evaluation_context"),
        synthetic_disclaimer=metadata.get("dataset_metadata", {}).get(
            "synthetic_disclaimer",
            "No trained model is loaded. Scores come from deterministic rules only.",
        ),
    )
