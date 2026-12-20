"""Schema checks at startup, and a safe migration command.

    python -m app.database.migrate        (from backend/, or with backend/ on PYTHONPATH)

The command recognises databases made by earlier versions, which have the tables but no Alembic
history, and copies a SQLite file before changing it.
"""

import shutil
import sys
from datetime import datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, inspect

BACKEND_DIR = Path(__file__).resolve().parents[2]
BASELINE_REVISION = "0001"
MIGRATE_COMMAND = "python -m app.database.migrate"

_BASELINE_TABLES = {
    "organizations",
    "tenant_configs",
    "api_keys",
    "users",
    "transactions",
    "fraud_predictions",
    "alerts",
}


class SchemaError(RuntimeError):
    """The database schema is not one that this application can use."""


def alembic_config(engine: Engine) -> Config:
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    # Passed as an object: rendering it would percent-encode Windows drive letters.
    config.attributes["database_url"] = engine.url
    return config


def head_revision(engine: Engine) -> str | None:
    return ScriptDirectory.from_config(alembic_config(engine)).get_current_head()


def current_revision(engine: Engine) -> str | None:
    with engine.connect() as connection:
        return MigrationContext.configure(connection).get_current_revision()


def _tables(engine: Engine) -> set[str]:
    return set(inspect(engine).get_table_names()) - {"alembic_version"}


def _require_baseline_schema(engine: Engine, tables: set[str]) -> None:
    """Refuse an unversioned database unless an earlier CCRD version made it."""
    recognised = _BASELINE_TABLES <= tables and "organization_id" in {
        column["name"] for column in inspect(engine).get_columns("transactions")
    }
    if not recognised:
        raise SchemaError(
            "This database was not created by a supported CCRD version (it may be the old "
            "three-table prototype). It was left unchanged. Point DATABASE_URL at another database."
        )


def _backup_sqlite(engine: Engine) -> Path | None:
    path = engine.url.database
    if engine.dialect.name != "sqlite" or not path or path == ":memory:":
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = Path(path).with_name(f"{Path(path).stem}.backup-{stamp}.db")
    if target.exists():
        raise SchemaError(f"Backup file {target.name} already exists")
    shutil.copy2(path, target)
    return target


def _check_foreign_keys(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return
    with engine.connect() as connection:
        broken = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    if broken:
        print(f"Warning: {len(broken)} rows refer to records that no longer exist.")


def migrate(engine: Engine) -> Path | None:
    """Bring ``engine``'s database to the latest schema. Returns the backup path, if one was made."""
    tables = _tables(engine)
    if tables and current_revision(engine) == head_revision(engine):
        return None
    unversioned = bool(tables) and current_revision(engine) is None
    if unversioned:
        _require_baseline_schema(engine, tables)
    backup = _backup_sqlite(engine) if tables else None
    engine.dispose()
    if unversioned:
        command.stamp(alembic_config(engine), BASELINE_REVISION)
    command.upgrade(alembic_config(engine), "head")
    _check_foreign_keys(engine)
    return backup


def ensure_schema_ready(engine: Engine) -> None:
    """Create the schema in an empty SQLite database; otherwise require it to be up to date.

    Existing data is never migrated implicitly: that is an explicit command with a backup.
    """
    tables = _tables(engine)
    if not tables and engine.dialect.name == "sqlite":
        migrate(engine)
        return
    if current_revision(engine) != head_revision(engine):
        raise SchemaError(
            f"The database schema is not up to date. Run `{MIGRATE_COMMAND}` from backend/."
        )


def main() -> int:
    from app.database.engine import engine

    try:
        backup = migrate(engine)
    except SchemaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if backup:
        print(f"Backup of the previous database: {backup}")
    print(f"Database is at revision {current_revision(engine)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
