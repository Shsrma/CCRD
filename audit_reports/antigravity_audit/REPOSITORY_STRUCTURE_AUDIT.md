# CCRD – Repository Structure Audit

**Repository Root:** `d:/GIT HUB/project/project/CCRD`  
**Git Branch:** `main` (tracking `origin/main` = `https://github.com/Shsrma/CCRD.git`)  
**Latest Commit:** `ee6d27f2a3ec45ce9814a5b2f67bee7fc25580e1` (`version-q2`, 2026-11-23)  
**Working Tree Status (start & end of audit):** Clean (no modified/untracked original files)

## 1. Git Hygiene & Sensitive Files Check

*No secret values are displayed in this report.*

| File | Git Tracked? | `.gitignore` Rule? | Size | Audit Finding |
|---|---:|---:|---:|---|
| `.env` | **YES** (commit `232e072`) | YES (`.env`) | 349 B | **CRITICAL:** Committed before ignore rule or force-added. Contains `SECRET_KEY` (len=66), `GROQ_API_KEY` (len=58), `GOOGLE_API_KEY` (len=41) — all appear non-placeholder. |
| `backend/fraud.db` | **YES** (commit `d663147`) | YES (`*.db`, `fraud.db`) | 32,768 B | **HIGH:** Legacy 3-table SQLite DB committed despite `.gitignore`. |
| `venv/` | **YES** | YES (`venv/`) | Huge | **MEDIUM:** Entire Windows Python 3.12 virtualenv committed to Git, pointing to unlaunchable WindowsApps path. |
| `backend/__pycache__/*.pyc` | **YES** | YES (`__pycache__/`, `*.py[cod]`) | Small | **LOW:** Compiled bytecode tracked in Git. |
| `ml/artifacts/product_fraud_model.joblib` | **NO** | YES (`*.joblib`) | 16,352 B | **HIGH:** Active ML model exists locally (SHA-256 prefix `65ef0530f8a7c126`) but is **not** in GitHub! Fresh clones lack the trained model. |
| `ml/artifacts/model_metadata.json` | YES (`ee6d27f`) | NO | 3,301 B | Tracked without its corresponding `.joblib` artifact. |
| `ml/artifacts/feature_names.json` | YES (`ee6d27f`) | NO | 238 B | Tracked. |
| `fraud.db` (root) | NO | YES (`*.db`, `fraud.db`) | 151,552 B | Local 7-table seeded DB (SHA-256 prefix `c3af17d77d1ebff8`). |
| `data/creditcard.csv` | YES | NO | 5,266 B | Only 20 hand-typed dummy rows (SHA-256 prefix `16e24c1192ffe841`). |

## 2. Commit History (Recent 9 Commits)

```
ee6d27f version-q2
3135422 v11
d23132d Version 20
232e072 v4          <-- .env committed here!
76d3f79 v3
e654f5d second attempt
1dd61ea Version-2
d663147 Prototype version 1.0  <-- backend/fraud.db committed here!
89a5ee6 Initial commit
```

Commit messages are non-descriptive (`v3`, `v4`, `v11`, `Version 20`, `version-q2`).

## 3. Directory Inventory & Classification

### Active Components
- `backend/app/` — Modern FastAPI backend (`main.py`, `api/`, `core/`, `database/`, `fraud_engine/`, `rules_engine/`, `models/`, `schemas/`).
- `backend/tests/` — 9 pytest modules (54 tests).
- `ml/` — Active B2B ML pipeline (`datasets/`, `feature_engineering/`, `preprocessing/`, `evaluation/`, `training/`, `artifacts/`, `tests/`).
- `frontend/src/` — Active React 18 + TypeScript + Tailwind + Vite dashboard (`App.tsx`, `services/api.ts`, `types/index.ts`, 8 components).
- `scripts/seed_demo_data.py` — Seeds root `fraud.db` (contains hardcoded demo password & API key!).

### Legacy / Duplicate / Orphaned Components
- `backend/app.py`, `backend/database.py`, `backend/models.py`, `backend/schemas.py`, `backend/utils.py` — Legacy flat FastAPI backend (non-functional without missing `.pkl` files).
- `backend/ml/train_model.py` & `backend/app/ml/` — Legacy Kaggle PCA ML pipeline (broken `ModelTrainer`).
- `backend/fraud.db` — Committed empty 3-table legacy SQLite DB.
- `frontend/alerts.html`, `login.html`, `profile.html`, `setting.html`, `aw.js`, `config.js`, `style.css` — Legacy static HTML frontend pointing to old routes.
- `frontend/legacy/*` — Exact duplicate copy of the legacy static HTML files.
- `frontend/AS.py` — Accidental Kaggle starter Python template inside `frontend/`.
- `package.json` & `package-lock.json` (root) — Unused `@angular/fire` and `firebase` dependencies.
- `next.config.js` (root) — Unused Next.js configuration.
- `venv/` (tracked) & `backend/venv/` (ignored, only `pip 25.3`).
- `.github/modernize/` (ignored) — Tooling hook leftovers.

### Configuration & CI/CD
- `.github/workflows/tests.yml` — Runs `flake8`, `black --check`, `isort --check-only`, `mypy`, `pytest --cov`. *(Currently would FAIL on `flake8`, `black`, and `pytest`!)*
- `.github/workflows/docker.yml`, `.github/workflows/codeql.yml`.
- `Dockerfile`, `docker-compose.yml`, `vercel.json`, `RUN_PROJECT.bat`, `RUN_PROJECT.sh`, `scripts/deploy-vercel.{ps1,sh}`.

### Documentation (`docs/` + Root Markdown)
- Root: `README.md`, `QUICK_START.md`, `IMPLEMENTATION_SUMMARY.md`, `VERCEL_DEPLOYMENT_REPORT.md`, `CONTRIBUTING.md`, `LICENSE`.
- `docs/`: 17 markdown files (`API.md`, `PROJECT_AUDIT.md` [dated 2026-11-23, pre-`ee6d27f`], `PHASE_1..4_REPORT.md`, `ML_PIPELINE.md`, `MULTI_TENANCY.md`, etc.).

## 4. Notable Artifacts Snapshot (Read-Only Check)

| Path | Bytes | SHA-256 Prefix |
|---|---:|---|
| `fraud.db` | 151,552 | `c3af17d77d1ebff8` |
| `backend/fraud.db` | 32,768 | `14abee8c476371d7` |
| `ml/artifacts/product_fraud_model.joblib` | 16,352 | `65ef0530f8a7c126` |
| `data/creditcard.csv` | 5,266 | `16e24c1192ffe841` |
