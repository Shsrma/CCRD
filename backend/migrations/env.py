"""Alembic environment. The database URL is taken from the application settings."""

from alembic import context
from sqlalchemy import URL, create_engine, event, make_url, pool

import app.models  # noqa: F401  (registers the tables on Base.metadata)
from app.core.config import get_settings
from app.database.engine import Base


def _url() -> URL:
    return context.config.attributes.get("database_url") or make_url(get_settings().database_url)


def _configure(**kwargs) -> None:
    context.configure(
        target_metadata=Base.metadata, render_as_batch=True, compare_type=True, **kwargs
    )


def run_offline() -> None:
    _configure(url=_url(), literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    url = _url()
    engine = create_engine(url, poolclass=pool.NullPool)
    if url.get_backend_name() == "sqlite":
        # The sqlite3 driver does not open a transaction before DDL. Doing it here makes a failed
        # migration roll back completely instead of leaving a half-changed schema.
        # Foreign keys stay off (the SQLite default) because batch mode recreates tables.
        @event.listens_for(engine, "connect")
        def _manual_transactions(dbapi_connection, _record) -> None:
            dbapi_connection.isolation_level = None

        @event.listens_for(engine, "begin")
        def _begin(connection) -> None:
            connection.exec_driver_sql("BEGIN")

    with engine.connect() as connection:
        _configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_offline()
else:
    run_online()
