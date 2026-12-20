@echo off
rem Set up and start CCRD locally at http://localhost:8000. Safe to run again.
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
if not defined PORT set PORT=8000

if not exist %PY% python -m venv .venv || goto failed
%PY% -m pip install -q -r backend\requirements.txt || goto failed
if not exist .env %PY% scripts\init_env.py || goto failed
if not exist ml\artifacts\product_fraud_model.joblib %PY% -m ml.training.train_product_model --reuse-params || goto failed
pushd frontend
call npm ci --no-fund --no-audit && call npm run build || (popd & goto failed)
popd
%PY% -m uvicorn app.main:app --app-dir backend --port %PORT%
exit /b %errorlevel%

:failed
echo Setup failed. See the message above.
exit /b 1
