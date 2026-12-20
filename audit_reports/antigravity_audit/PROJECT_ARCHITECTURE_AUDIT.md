# CCRD – Project Architecture Audit

**Category Score:** **7.5 / 15**

## 1. High-Level Architecture Overview

CCRD contains **two overlapping architectures** inside the same repository:
1. **Active Modern Architecture (B2B SaaS Fraud Intelligence Platform)**
   - **Backend:** FastAPI (`backend/app/main.py`) with modular routers (`auth`, `organizations`, `transactions`, `alerts`, `settings`), SQLAlchemy 2.0 ORM (7 tables), `RulesEngine` (6 deterministic rules), `FraudDecisionEngine` (hybrid rules + ML).
   - **ML Pipeline:** `ml/` package (`synthetic_generator.py`, `transformer.py`, `schema.py`, `metrics.py`, `train_product_model.py`, `artifacts/product_fraud_model.joblib`).
   - **Frontend:** React 18 + Vite 5 + TypeScript + Tailwind CSS + Recharts (`frontend/src/`), compiled into `frontend/dist/` and optionally mounted as `StaticFiles` by FastAPI.
   - **Database:** Root `fraud.db` (SQLite, 7-table schema, seeded by `scripts/seed_demo_data.py`).
2. **Legacy / Abandoned Architecture (Still Present & Conflicting)**
   - **Legacy Backend:** `backend/app.py`, `backend/database.py`, `backend/models.py`, `backend/schemas.py`, `backend/utils.py`, `backend/fraud.db` (3-table schema, committed to Git).
   - **Legacy ML Module:** `backend/ml/train_model.py`, `backend/app/ml/*` (broken `ModelTrainer`, Kaggle PCA schema expecting `data/creditcard.csv`, `pickle` serialization).
   - **Legacy Frontend:** `frontend/login.html`, `frontend/alerts.html`, `frontend/profile.html`, `frontend/setting.html`, `frontend/config.js`, `frontend/aw.js`, `frontend/style.css`, exact duplicates under `frontend/legacy/`, and accidental Kaggle script `frontend/AS.py`.
   - **Leftover Root Configs:** `package.json` (`@angular/fire`, `firebase`), `next.config.js` (Next.js config), broken `vercel.json` (`frontend/out`), broken `Dockerfile` (`COPY requirements.txt .`).

## 2. Actual Runtime Interaction Diagram

```mermaid
flowchart LR
    User["Browser / API Client"]
    React["React + Vite SPA (frontend/src -> frontend/dist)"]
    LegacyHTML["Legacy HTML Pages (frontend/*.html)"]
    API["FastAPI App (backend/app/main.py)"]
    Deps["dependencies.py (JWT / X-API-Key / BYPASS Fallback)"]
    TxRoute["routes/transactions.py"]
    OrgRoute["routes/organizations.py"]
    AlertRoute["routes/alerts.py"]
    AuthRoute["routes/auth.py"]
    SetRoute["routes/settings.py (In-Memory / Broken)"]
    FDE["FraudDecisionEngine"]
    Rules["RulesEngine (6 Deterministic Rules)"]
    ML["product_fraud_model.joblib (CalibratedClassifierCV + LR)"]
    LegacyML["Legacy ModelPredictor (model.pkl MISSING -> 503)"]
    RootDB["fraud.db (Root: 7-table B2B schema)"]
    LegacyDB["backend/fraud.db (Legacy: 3-table schema, committed)"]

    User --> React
    User -. "broken routes" .-> LegacyHTML
    React -->|"GET/POST /api/v1/* (NO Auth header)"| API
    LegacyHTML -. "/login, /alerts, /profile (404)" .-> API

    API --> Deps
    API --> AuthRoute
    API --> OrgRoute
    API --> TxRoute
    API --> AlertRoute
    API --> SetRoute

    TxRoute --> FDE
    TxRoute -. "/predict -> 503" .-> LegacyML
    FDE --> Rules
    FDE --> ML

    TxRoute --> RootDB
    AlertRoute --> RootDB
    OrgRoute --> RootDB
    AuthRoute --> RootDB
    API -. "if cwd=backend/ (OperationalError!)" .-> LegacyDB
```

## 3. Critical Architectural Findings

| ID | Area | Finding | Impact |
|---|---|---|---|
| ARCH-01 | Import Coupling | `backend/app/api/routes/transactions.py:32` and `backend/app/fraud_engine/engine.py:27` import `from backend.app.*` while sibling modules import `from app.*`, relying on `sys.path` mutation in `backend/app/main.py:16-20`. | Importing `backend.app.fraud_engine.engine` from repo root without `backend/` on `sys.path` raises `ModuleNotFoundError: No module named 'app'`. |
| ARCH-02 | Dual Divergent DBs | Default `DATABASE_URL=sqlite:///./fraud.db` resolves to root `fraud.db` (7 tables) when run from repo root, vs committed `backend/fraud.db` (3 legacy tables) when run from `backend/`. | Following README (`cd backend && python -m app.main`) opens an incompatible schema and fails queries; also mutates tracked `backend/fraud.db` on startup! |
| ARCH-03 | No Database Migrations | `alembic` is listed in `requirements.txt` but there is **zero** `alembic.ini` or `migrations/` directory. Schema relies solely on `Base.metadata.create_all()`. | Existing tables are never altered when ORM models evolve. |
| ARCH-04 | Broken Container Build | `Dockerfile:15` executes `COPY requirements.txt .`, but no root `requirements.txt` exists (`backend/requirements.txt`). | `docker build .` fails immediately. |
| ARCH-05 | Broken Compose Config | `docker-compose.yml` mounts `./backend:/app` (hiding root `ml/` package!), runs `python main.py` (relative paths break), and references non-existent `./nginx.conf` and `./ssl`. | Docker Compose deployment is non-functional. |
| ARCH-06 | Broken Vercel Config | `vercel.json` sets `outputDirectory: "frontend/out"` (Vite outputs `frontend/dist`), rewrites `/api/(.*)` to `http://localhost:8000/api/$1`, and uses `NEXT_PUBLIC_API_URL`. | Vercel deployment cannot serve the app or reach a backend. |
| ARCH-07 | Duplicate Legacy Code | Coexistence of `backend/app.py` vs `backend/app/main.py`, `backend/app/ml` vs `ml/`, `frontend/*.html` vs `frontend/legacy/*` vs `frontend/src/*`, unused `package.json` (`@angular/fire`), unused `next.config.js`, and stray `frontend/AS.py`. | Severe confusion, dead code, security surface inflation, and broken IDE/CI references. |
| ARCH-08 | Dual ML Model Paths | `main.py` lifespan loads `settings.model_path` (`backend/ml/models/model.pkl` via `pickle.load`), while actual scoring uses `FraudDecisionEngine` (`ml/artifacts/product_fraud_model.joblib`). | `/api/info` reports `ml_model_loaded: False` even while `/health` reports `product_model_operational: True`. |
| ARCH-09 | Environment Drift | Committed `venv/` points to an unlaunchable WindowsApps Python 3.12 stub; `backend/venv/` contains only `pip 25.3`; local execution relies on global Python 3.14.10 with newer packages (`scikit-learn 1.9.0`, `numpy 2.5.0`) than `requirements.txt` (`scikit-learn 1.3.2`, `numpy 1.26.2`, invalid `imblearn==0.11.0`). | Non-reproducible environment across machines. |

## 4. Architecture Score Justification (7.5 / 15)

- **Strengths (+7.5):** Good separation of concerns in the modern `backend/app/` layer (`routes`, `core`, `database`, `models`, `schemas`, `rules_engine`, `fraud_engine`), clean scikit-learn `Pipeline` encapsulation in `ml/`, and cohesive React component decomposition in `frontend/src/`.
- **Deductions (-7.5):** Two competing backends/frontends/ML pipelines, incompatible dual SQLite DBs, zero migrations, broken Docker/Compose/Vercel configs, stray Angular/Next.js/Kaggle artifacts, and `sys.path` import fragility.
