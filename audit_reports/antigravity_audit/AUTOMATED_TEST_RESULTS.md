# CCRD – Automated Test Results

**Category Score:** **5.5 / 10**

## 1. Test & Quality Execution Summary

| Tool / Suite | Exact Command | Status | Result Summary |
|---|---|---|---|
| Backend pytest | `python -m pytest backend/tests -v --tb=short` | **FAIL** | **46 passed, 8 failed, 335 warnings** (26.45s) |
| ML pipeline pytest | `python -m pytest ml/tests -v --tb=short` | **PASS** | **5 passed, 32 warnings** (8.27s) |
| Frontend TypeScript | `cd frontend; npx tsc --noEmit` | **PASS** | Exit code `0` (0 errors; note wrong types in `types/index.ts`) |
| Frontend prod build | `cd frontend; npm run build` | **PASS** | Exit code `0` (Vite 5.4.21, `600.64 kB` JS bundle > 500 kB warning) |
| Frontend tests | *(none defined)* | **NOT IMPLEMENTED** | No test runner or test files in `frontend/` |
| Frontend lint | *(none defined)* | **NOT IMPLEMENTED** | No ESLint script in `frontend/package.json` |
| flake8 critical | `python -m flake8 backend/app backend/tests --count --select=E9,F63,F7,F82 --show-source --statistics` | **FAIL** | **2 critical `F821` undefined name errors** |
| flake8 style/complexity | `python -m flake8 backend/app backend/tests --count --max-complexity=10 --max-line-length=100 --statistics` | **FAIL** | **705 issues** (`480 W293`, `61 E501`, `52 F401`, `39 W291`, `35 E128`, `16 E402`, `2 F821`, `1 F811`, `1 F841`, etc.) |
| black format check | `python -m black --check backend/app backend/tests` | **FAIL** | **31 files would reformat**, 12 unchanged |
| Snyk SAST scan | `snyk_code_scan` on `backend/app` | **BLOCKED** | Unauthenticated (`Please run 'snyk_auth' first`) |
| Independent API probe | `python backend_probe.py` (scratch) | **MIXED** | Verified real ML scoring + reproduced auth bypasses, IDORs, JSON DoS |
| Independent ML audit | `python ml_audit.py` (scratch) | **PASS (reproduced)** | Reproduced `1.0000` synthetic metrics; exposed collapse on overlapping fraud |
| Legacy `ModelTrainer` test | Inline Python check | **FAIL** | `ValueError: not enough values to unpack (expected 3, got 2)` |
| Docker build / compose | *(not executed — static audit)* | **SKIPPED / BROKEN** | `Dockerfile:15` references missing root `requirements.txt` |

## 2. Exact Breakdown of the 8 Failing Backend Tests

| # | Test | Error | Root Cause |
|---|---|---|---|
| 1 | `test_auth.py::TestUserRegistration::test_signup_duplicate_username` | `KeyError: 'detail'` | `main.py` custom `http_exception_handler` returns `{"error": ...}`, not `{"detail": ...}` |
| 2 | `test_auth.py::TestLogin::test_login_wrong_password` | `KeyError: 'detail'` | Same custom `http_exception_handler` mismatch |
| 3 | `test_auth.py::TestTokenValidation::test_protected_route_without_token` | `assert 200 == 403` | **Auth bypass** — `GET /api/v1/alerts/` returns `200 OK` without a token! |
| 4 | `test_integration.py::TestHealthCheck::test_api_root` | `JSONDecodeError` | `GET /` serves HTML `frontend/dist/index.html` instead of JSON |
| 5 | `test_transactions.py::TestTransactionPrediction::test_predict_legitimate_transaction` | `assert 503 == 200` | Legacy PCA model missing |
| 6 | `test_transactions.py::TestTransactionPrediction::test_predict_without_authentication` | `assert 401 == 403` | `oauth2_scheme` has `auto_error=False`; returns `401` on empty DB (and bypasses auth if DB has users!) |
| 7 | `test_transactions.py::TestTransactionHistory::test_get_empty_history` | `assert 404 == 200` | Route shadowing: `/{reference_or_id}` declared before `/history` |
| 8 | `test_transactions.py::TestTransactionHistory::test_get_transaction_by_id` | `assert 503 == 200` | Legacy PCA model missing |

## 3. Notable Test Quality Gaps

- **335 pytest warnings** (192 NumPy 2.5 `joblib` DeprecationWarnings, 125+ SQLAlchemy/security `datetime.utcnow()`, `declarative_base()`, `HTTP_422_UNPROCESSABLE_ENTITY`, Starlette `httpx` deprecation).
- **CI (`.github/workflows/tests.yml`) is effectively red:** would fail `flake8`, `black --check`, and `pytest`.
- `backend/tests/test_ml.py::test_model_loading` is an empty `pass` stub!
- `backend/tests/test_b2b_api.py` and `test_multitenancy.py` call route functions directly instead of `TestClient`, missing HTTP middleware/dependency/auth bugs (like the unauthenticated bypass and cross-tenant idempotency leak).
- `ml/tests/test_product_pipeline.py` has only 5 smoke tests — no check for class separability, calibration, out-of-distribution inputs, or `currency` handling.
- `backend/pytest.ini` overrides `pyproject.toml` pytest config (`WARNING: ignoring pytest config in pyproject.toml!`).

## 4. Testing & Reliability Score Justification (5.5 / 10)

Good test coverage breadth in the modern B2B modules (46 passing backend + 5 passing ML tests), but severely penalized by 8 failing backend tests, 2 `F821` undefined-name bugs, 705 flake8 issues, 31 unformatted black files, zero frontend tests, broken `requirements.txt` pins, and unrunnable legacy training scripts.
