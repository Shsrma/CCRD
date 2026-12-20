#!/usr/bin/env bash
# Set up and start CCRD locally at http://localhost:8000. Safe to run again.
set -euo pipefail
cd "$(dirname "$0")"

[ -d .venv ] || "${PYTHON:-python3}" -m venv .venv
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; else PY=.venv/Scripts/python; fi

"$PY" -m pip install -q -r backend/requirements.txt
[ -f .env ] || "$PY" scripts/init_env.py
[ -f ml/artifacts/product_fraud_model.joblib ] ||
    "$PY" -m ml.training.train_product_model --reuse-params
(cd frontend && npm ci --no-fund --no-audit && npm run build)
exec "$PY" -m uvicorn app.main:app --app-dir backend --port "${PORT:-8000}"
