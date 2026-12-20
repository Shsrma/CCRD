# CCRD – README Claims Verification

| # | `README.md` Claim | Reality / Audit Verdict | Evidence |
|---|---|---|---|
| 1 | "Advanced ML Models: LR, RF, XGBoost, SVM, Naive Bayes" | **PARTIAL** | All 5 exist in legacy `backend/app/ml/models.py` (broken trainer); active `ml/training/train_product_model.py` trains only LR, RF, XGBoost. |
| 2 | "Class Imbalance Handling: SMOTE, ADASYN, class weights" | **PARTIAL** | Implemented in legacy `backend/app/ml/imbalancer.py` (not used in active pipeline, which uses `class_weight='balanced'` / `scale_pos_weight`). |
| 3 | "Download `creditcard.csv` from Kaggle and place in `data/`" | **CONTRADICTED** | `data/creditcard.csv` is already committed in repo as a 20-row hand-typed dummy file! |
| 4 | "Run `cd backend && python -m ml.train_model --model random_forest ...`" | **FALSE / BROKEN** | Crashes immediately with `ValueError: not enough values to unpack (expected 3, got 2)`. |
| 5 | "Run `cd backend && python -m app.main`" | **PARTIAL / BROKEN** | Opens committed legacy 3-table `backend/fraud.db`, causing `OperationalError` on queries! Must run from repo root against root `fraud.db`. |
| 6 | "Open `frontend/index.html` in your browser" | **FALSE / BROKEN** | `frontend/index.html` is a Vite React entry point (`/src/main.tsx`), NOT a standalone static HTML page. |
| 7 | Model table: RF `0.9992 / 0.9310 / 0.7241 / 0.8148`, XGB `0.9991`, LR `0.9990` | **UNVERIFIED / CONTRADICTED** | Cannot be reproduced from any script/dataset in repo. Active `model_metadata.json` reports `1.0000` (synthetic); `ModelInfoModal.tsx` hardcodes `0.9995 / 0.9972 / 0.9634`! |
| 8 | API endpoints: `POST /predict`, `GET /alerts`, `POST /api/v1/auth/login`, `POST /api/v1/auth/signup`, `GET /health` | **INACCURATE / OUTDATED** | Mixes legacy (`/predict`, `/alerts`) and v1 (`/api/v1/auth/*`). Real active scoring endpoint is `POST /api/v1/transactions/score` and alerts are `/api/v1/alerts`. |
| 9 | "Production Ready: FastAPI backend with authentication, logging, and monitoring" | **FALSE** | Auth is bypassed in `dependencies.py`; no monitoring/Prometheus/alerting exists; `.env` is committed. |
| 10 | "Security: JWT-based authentication and secure API endpoints" | **FALSE** | Both `get_current_user` and `get_tenant_context` allow unauthenticated access; live API key creation works without auth. |
| 11 | "Reproducible Training: Configurable experiments with full reproducibility" | **PARTIAL** | Active `train_product_model.py` is reproducible (fixed seeds), but `.joblib` is gitignored and `requirements.txt` doesn't match Python 3.14 runtime. |
| 12 | README directory tree lists `index.html, alerts.html, login.html, style.css` | **OUTDATED** | Omits `frontend/src/` React app, `ml/` product pipeline, `organizations`/`rules_engine`/`fraud_engine`, and `scripts/`. |
