"""Create a platform administrator. The API has no way to do this, on purpose.

    python scripts/create_superadmin.py USERNAME

The password is prompted for, or read from CCRD_SUPERADMIN_PASSWORD when there is no terminal.
"""

import argparse
import getpass
import os
import sys

import _bootstrap  # noqa: F401  isort: skip
from pydantic import ValidationError

from app.core.permissions import Role
from app.core.security import hash_password
from app.database.engine import SessionLocal, engine
from app.database.migrate import SchemaError, ensure_schema_ready
from app.models import User
from app.schemas import UserCreate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    username = parser.parse_args().username
    password = os.environ.get("CCRD_SUPERADMIN_PASSWORD") or getpass.getpass("Password: ")
    try:
        checked = UserCreate(
            username=username, password=password, organization_name="Platform administration"
        )
    except ValidationError as exc:
        print("; ".join(error["msg"] for error in exc.errors()), file=sys.stderr)
        return 1

    try:
        ensure_schema_ready(engine)
    except SchemaError as exc:
        print(exc, file=sys.stderr)
        return 1
    with SessionLocal() as db:
        if db.query(User).filter(User.username == checked.username).first():
            print("That username already exists.", file=sys.stderr)
            return 1
        db.add(
            User(
                username=checked.username,
                hashed_password=hash_password(password),
                role=Role.SUPERADMIN.value,
            )
        )
        db.commit()
    print(f"Created superadmin {checked.username!r}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
