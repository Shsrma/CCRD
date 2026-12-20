"""CCRD backend package.

The authoritative ML pipeline lives in the top-level ``ml`` package, so the project root has to be
importable however the app is launched (repo root, ``backend/``, Docker, pytest, Alembic).
"""

import sys
from pathlib import Path

__version__ = "2.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
