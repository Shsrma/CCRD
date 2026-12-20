# CCRD — Independent Test & Verification Results

**Date:** 20 December 2026  
**Environment:** Windows 11; `.venv` Python 3.12.10 (`scikit-learn 1.10.0`, `fastapi 0.168.3`, `pytest 9.2.0`); Node / Vitest `v5.1.2` / Vite `v7.3.8`.

## 1. Automated Tests

| Suite | Command | Result |
|---|---|---|
| Backend + ML + scripts (`.venv` Python 3.12.10) | `$env:DEBUG='false'; Push-Location backend; .\.venv\Scripts\python.exe -m pytest; Pop-Location` | **326 passed** (SQLite/ML/scripts), **2 skipped** (PostgreSQL), `1 warning` (245.60s; prior 325-test coverage run was **96%**) |
| PostgreSQL integration tests (`test_postgres.py`) | Same run (no `TEST_POSTGRES_URL` set) | **2 skipped** (not executed here). When `TEST_POSTGRES_URL` is configured, the fixture connects to that server, creates a uniquely named database (`ccrd_test_<random hex>`), runs migrations/scoring against it, and drops it afterward without touching the database in the URL |
| System Python 3.14.10 check | `$env:DEBUG='false'; Push-Location backend; python -m pytest; Pop-Location` | **297 passed, 2 skipped, 1 failed, 27 errors** — expected due to `scikit-learn 1.9.0` vs artifact `1.10.0` (verified `artifact_store.py` blocks mismatched sklearn version) and loky pool error inside sandbox |
| Frontend tests (Vitest) | `Push-Location frontend; npm test; Pop-Location` | **2 test files passed, 22 passed (22)** (10.67s) |

> **Note:** In this Windows environment, a shell variable `DEBUG=WARN` is set externally. Pydantic expects a boolean for `DEBUG`, so `$env:DEBUG='false'` was passed when running pytest.

### Coverage highlights (`.venv` Python 3.12.10)

- Total: **96%** (CI threshold: 85%)
- `app/api/routes/alerts.py`, `analytics.py`, `settings.py`, `transactions.py`: 100%
- `app/core/config.py`, `errors.py`, `permissions.py`, `models/__init__.py`: 100%
- `app/fraud_engine/scoring.py`, `app/rules_engine/engine.py`: 100%
- `ml/datasets/synthetic_generator.py`, `ml/evaluation/metrics.py`, `ml/feature_engineering/transformer.py`, `ml/preprocessing/currency.py`, `ml/preprocessing/schema.py`: 100%
- Lowest covered files: `app/database/engine.py` (81%), `app/database/migrate.py` (81%) — largely PostgreSQL/CLI branches not exercised under SQLite.

## 2. Static Checks & Production Build

| Check | Command | Result |
|---|---|---|
| `black` | `.venv\Scripts\python.exe -m black --check backend/app backend/tests backend/migrations ml scripts` | **PASS** (71 files unchanged) |
| `isort` | `.venv\Scripts\python.exe -m isort --check-only backend/app backend/tests backend/migrations ml scripts` | **PASS** (exit 0; fixed in `80bd6f4` by reordering `from conftest import fraud_tx` in `backend/tests/test_postgres.py`) |
| `flake8` | `.venv\Scripts\python.exe -m flake8 backend ml scripts` | **PASS** (0 issues) |
| `mypy` | `.venv\Scripts\python.exe -m mypy backend/app ml scripts` | **PASS** (57 source files, 0 issues) |
| Frontend typecheck | `npm run typecheck` (`tsc --noEmit`) | **PASS** |
| Frontend lint | `npm run lint` (`eslint . --max-warnings 0`) | **PASS** |
| Frontend `npm audit` | `npm audit --audit-level=high` (in `frontend/`) | **PASS** (`found 0 vulnerabilities`) |
| Backend `pip-audit` | `.venv\Scripts\python.exe -m pip_audit -r backend/requirements.txt` | **PASS** (`No known vulnerabilities found`) |
| Frontend production build | `npm run build` (`tsc --noEmit && vite build`) | **PASS** (warning: `dist/assets/index-m3BU6N6p.js` is 610.16 kB > 500 kB chunk limit) |

## 3. Comparison of Old vs. New Tests

Remediation replaced several legacy test files (`test_alerts.py`, `test_b2b_api.py`, `test_integration.py`, `test_ml.py`, `test_multitenancy.py`, `test_transactions.py`, `ml/tests/test_product_pipeline.py`) with `test_api.py`, `test_database.py`, `test_permissions.py`, `test_postgres.py`, `test_scripts.py`, `test_tenant_isolation.py`, and `ml/tests/test_ml_pipeline.py`.

Inspection of the git diff (`ee6d27f..HEAD`) confirms the tests were **strengthened, not weakened**:
- Old `test_multitenancy.py` called route functions directly in Python without HTTP/auth checks; new `test_tenant_isolation.py` exercises full HTTP endpoints with separate tenants and asserts `404` on cross-tenant reads/writes, `X-Organization-Id` spoofing prevention, disabled org lockout, and per-tenant reference idempotency.
- Old `test_alerts.py` only checked 200/400 codes; new `test_permissions.py` tests every endpoint across all 4 roles + API key + anonymous callers and dynamically sweeps `app.openapi()["paths"]` so newly added unprotected routes fail automatically.
- New `test_auth.py` validates password policy, non-echoing 422 validation errors, rate limiting, forged/expired/`none`-alg/revoked JWTs, logout revocation, and encrypted TOTP replay protection.
- New `test_database.py` validates fail-closed `SECRET_KEY` rules, Alembic backup/repair migrations, role mapping, quarantine of unowned rows, and disabling of the published demo user/key.
- New `ml/tests/test_ml_pipeline.py` checks synthetic non-separability, temporal split non-overlap, currency invariance, artifact checksum refusal prior to unpickling, metadata mismatch rejection, and consistency of the installed model with `ml/reports/evaluation_report.json`.

## 4. Not Executed in This Environment

- PostgreSQL runtime tests (`test_postgres.py`, 2 tests) — **SKIPPED** (no PostgreSQL server / `TEST_POSTGRES_URL` configured locally).
- `snyk_code_scan` — not authenticated in this environment.
- `actionlint` — not installed locally.
- Live GitHub Actions execution of the updated `.github/workflows/codeql.yml` and Dependabot rescan on `main` (requires integrating `80bd6f4` into `main`).
