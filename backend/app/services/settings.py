"""Platform-wide settings stored in the database."""

from sqlalchemy.orm import Session

from app.models import SystemSetting

DEFAULT_SETTINGS = {"fraud_threshold": "0.7", "language": "en", "timezone": "UTC"}


def read_settings(db: Session) -> dict[str, str]:
    stored = {row.key: row.value for row in db.query(SystemSetting).all()}
    return {**DEFAULT_SETTINGS, **{k: v for k, v in stored.items() if k in DEFAULT_SETTINGS}}


def write_settings(db: Session, changes: dict[str, str]) -> dict[str, str]:
    for key, value in changes.items():
        db.merge(SystemSetting(key=key, value=value))
    db.commit()
    return read_settings(db)
