"""The command-line scripts, run the way a person runs them, on temporary databases."""

import os
import secrets
import sqlite3
import subprocess
import sys

import pytest

from app import PROJECT_ROOT


@pytest.fixture
def run(tmp_path):
    database = tmp_path / "demo.db"

    def _run(script: str, *args: str, **env: str):
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args],
            cwd=tmp_path,
            env={
                **os.environ,
                "DATABASE_URL": f"sqlite:///{database.as_posix()}",
                "SECRET_KEY": "0a" * 32,
                **env,
            },
            capture_output=True,
            text=True,
            timeout=180,
        )
        return result, database

    return _run


def query(database, sql):
    connection = sqlite3.connect(database)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def test_seeding_requires_demo_mode(run):
    result, database = run("seed_demo_data.py")
    assert result.returncode == 1
    assert "DEMO_MODE" in result.stderr
    assert not database.exists()


def test_seeding_twice_rotates_credentials_and_keeps_transactions(run):
    first, database = run("seed_demo_data.py", DEMO_MODE="true")
    assert first.returncode == 0, first.stderr
    hashes = query(database, "SELECT hashed_password FROM users ORDER BY id")
    count = query(database, "SELECT count(*) FROM transactions")
    actions = query(database, "SELECT DISTINCT recommended_action FROM transactions")
    assert {"APPROVE", "REVIEW", "DECLINE"} == {a for (a,) in actions}

    second, _ = run("seed_demo_data.py", DEMO_MODE="true")
    assert second.returncode == 0, second.stderr
    assert query(database, "SELECT count(*) FROM transactions") == count
    assert query(database, "SELECT count(*) FROM users") == [(3,)]
    assert query(database, "SELECT count(*) FROM api_keys") == [(1,)]
    new_hashes = query(database, "SELECT hashed_password FROM users ORDER BY id")
    assert not set(new_hashes) & set(hashes)
    assert first.stdout != second.stdout


def test_create_superadmin(run):
    password = "Aa1" + secrets.token_hex(8)
    weak, database = run("create_superadmin.py", "root", CCRD_SUPERADMIN_PASSWORD="weakweak")
    assert weak.returncode == 1
    assert "weakweak" not in weak.stdout + weak.stderr

    created, _ = run("create_superadmin.py", "root", CCRD_SUPERADMIN_PASSWORD=password)
    assert created.returncode == 0, created.stderr
    assert password not in created.stdout + created.stderr
    assert query(database, "SELECT username, role, organization_id FROM users") == [
        ("root", "superadmin", None)
    ]
    again, _ = run("create_superadmin.py", "root", CCRD_SUPERADMIN_PASSWORD=password)
    assert again.returncode == 1
