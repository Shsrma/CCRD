"""Platform settings: readable by signed-in users, writable by superadmins, stored in the DB."""

from fastapi import APIRouter, Depends
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.api.dependencies import require_platform_permission
from app.core.errors import ApiError
from app.core.logger import logger
from app.core.permissions import Permission
from app.database.engine import get_db
from app.models import User
from app.schemas import GlobalSettings, SettingsUpdate
from app.services.settings import read_settings, write_settings

router = APIRouter()

_can_read = require_platform_permission(Permission.SETTINGS_READ)
_can_write = require_platform_permission(Permission.SETTINGS_WRITE)


def _save(db: Session, user: User, changes: dict) -> GlobalSettings:
    try:
        validated = GlobalSettings.model_validate({**read_settings(db), **changes})
    except ValidationError as exc:
        raise ApiError(
            422, f"Invalid value: {exc.errors()[0]['msg']}", "validation_error"
        ) from exc
    write_settings(db, {key: str(getattr(validated, key)) for key in changes})
    logger.info("Settings %s changed by user id=%s", sorted(changes), user.id)
    return validated


@router.get("", response_model=GlobalSettings, include_in_schema=False)
@router.get("/", response_model=GlobalSettings)
def read_platform_settings(_: User = Depends(_can_read), db: Session = Depends(get_db)):
    return read_settings(db)


@router.patch("/", response_model=GlobalSettings)
def update_settings(
    updates: GlobalSettings, user: User = Depends(_can_write), db: Session = Depends(get_db)
):
    """Update the fields that were sent."""
    return _save(db, user, updates.model_dump(exclude_unset=True))


@router.patch("/single")
def update_single_setting(
    payload: SettingsUpdate, user: User = Depends(_can_write), db: Session = Depends(get_db)
):
    """Update one setting, for example `{"type": "fraud_threshold", "value": 0.6}`."""
    saved = _save(db, user, {payload.setting_type: payload.value})
    return {
        "status": "updated",
        "setting": payload.setting_type,
        "value": getattr(saved, payload.setting_type),
        "all_settings": saved,
    }
