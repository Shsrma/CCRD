"""Logging configuration: console plus a rotating file under ``<project root>/logs``."""

import logging
import logging.config

from app import PROJECT_ROOT
from app.core.config import get_settings

LOG_DIR = PROJECT_ROOT / "logs"


def configure_logging() -> logging.Logger:
    settings = get_settings()
    level = settings.log_level.upper()
    handlers: dict = {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "stream": "ext://sys.stdout",
        }
    }
    # Tests log to the console only, so they never write to the developer's log files.
    if settings.environment != "test":
        LOG_DIR.mkdir(exist_ok=True)
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "formatter": "detailed",
            "filename": str(LOG_DIR / "app.log"),
            "maxBytes": 10 * 1024 * 1024,
            "backupCount": 5,
            "encoding": "utf-8",
        }

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "standard": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"},
                "detailed": {
                    "format": "%(asctime)s %(levelname)s %(name)s "
                    "%(filename)s:%(lineno)d %(funcName)s(): %(message)s"
                },
            },
            "handlers": handlers,
            "loggers": {"app": {"level": level, "handlers": list(handlers), "propagate": False}},
        }
    )
    return logging.getLogger("app")


logger = configure_logging()
