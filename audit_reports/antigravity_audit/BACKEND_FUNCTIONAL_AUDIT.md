# CCRD – Backend Functional Audit

**Category Score:** **8.0 / 15**

## 1. Execution Findings

1. **Running from repo root (`python -m uvicorn app.main:app --app-dir backend`):**
   - Starts cleanly, loads `product_fraud_model.joblib` (`is_operational() == True`, `version = 1.0.0`), connects to root `fraud.db` (7-table schema, 23 transactions, 11 alerts), mounts `frontend/dist/`, and serves `/health`, `/api/v1/health`, `/api/v1/model/info`, `/api/info`, `/docs`, `/openapi.json` (23 paths).
2. **Running from `backend/` (as `README.md` instructs):**
   - Opens committed legacy 3-table `backend/fraud.db`!
   - `Base.metadata.create_all()` creates the 4 missing tables on the tracked DB file **without altering the 3 legacy tables** (mutating a git-tracked file during startup; we restored it byte-for-byte afterward).
   - Queries fail with `OperationalError: no such column: transactions.transaction_reference`, `alerts.transaction_reference`, `users.email`.
   - Live HTTP probe to `GET /api/v1/transactions?limit=5` on the `backend/` server timed out after 5s (`TimeoutError`).
3. **Legacy `backend/app.py`:** Non-functional (calls `load_model()` at import time, missing `model.pkl`/`scaler.pkl`, mismatched imports).

## 2. Functional Component Matrix

| Component | File | Status | Notes |
|---|---|---|---|
| App bootstrap & lifespan | `backend/app/main.py` | PARTIAL | Works from root; lifespan loads missing legacy `.pkl` causing `/api/info` to say `ml_model_loaded: False`. |
| Auth routes | `backend/app/api/routes/auth.py` | PARTIAL | Signup (201, bcrypt `$2b$12$`), login (200, HS256 JWT 30m), logout (no-op). Uses `random.randint` for `otp_secret`. Assigns `role="fraud_officer"` and `organization_id=None`. |
| Dependencies / Auth middleware | `backend/app/api/dependencies.py` | **BROKEN (CRITICAL)** | `get_current_user` returns first DB user if no token; `get_tenant_context` returns default org `analyst` if no token/API key. `json.loads(config.rules_config)` uncaught -> HTTP 500 DoS. |
| Real-time scoring (`/transactions/score`) | `backend/app/api/routes/transactions.py` | WORKING (security flaw) | Validates via Pydantic v2, executes `RulesEngine` + ML pipeline, persists `Transaction`, `FraudPrediction`, and `Alert`. Idempotency check is NOT tenant-scoped! |
| Transaction listing & detail | `backend/app/api/routes/transactions.py` | PARTIAL | Pagination/filtering works; leaks `organization_id IS NULL` rows to all tenants. |
| Legacy `/transactions/predict` | `backend/app/api/routes/transactions.py` | BROKEN | Returns `HTTP 503` (missing `model.pkl`). |
| Legacy `/transactions/history` | `backend/app/api/routes/transactions.py` | **BROKEN** | Registered **after** `/{reference_or_id}` (line 341 vs line 264) -> shadowed, always returns `HTTP 404`! |
| Alerts routes | `backend/app/api/routes/alerts.py` | PARTIAL | `GET /alerts` filters by org (plus NULL leak). `PUT /{id}`, `GET /{id}`, `PATCH /{id}/status`, `GET /pending/count` lack tenant isolation! `PUT /{id}` accepts any status string. Dead `return alerts` (`F821`) at line 78. |
| Organizations & API keys | `backend/app/api/routes/organizations.py` | PARTIAL (CRITICAL) | Provisioning, config update, key minting/listing/revocation all work functionally, **but lack authentication & RBAC** (`require_roles` imported line 13, never used!). No JSON validation on `rules_config`; allows `low_threshold > high_threshold`. |
| Settings routes | `backend/app/api/routes/settings.py` | **BROKEN** | Line 25 `def get_settings(...)` shadows imported `settings`; role check expects `admin`/`super_admin` (mismatch vs `fraud_officer`/`superadmin`); line 74 `current_user: User = Depends()` (empty `Depends()` -> 422 `loc: ["query", "kwargs"]`); in-memory dict disconnected from scoring engine. |
| Exception handling | `backend/app/main.py` | PARTIAL | `http_exception_handler` returns `{"error": exc.detail}`, breaking FastAPI's standard `{"detail": ...}` (breaks own auth tests!). |
| CORS | `backend/app/core/config.py` | PARTIAL | Allows `http://localhost:3000` only; blocks Vite default `http://localhost:5173`. |
| Logging | `backend/app/core/logger.py` | WORKING | Rotating file + console handlers (`logs/app.log`, `logs/ml.log`). Uses relative `"logs/"` path (creates logs in cwd). |

## 3. Backend Score Justification (8.0 / 15)

- **Strengths (+8.0):** Working FastAPI architecture, real Pydantic v2 validation, bcrypt hashing, live hybrid ML + rules scoring, full persistence across `transactions` / `fraud_predictions` / `alerts`, OpenAPI/Swagger docs, idempotency, SHA-256 API keys.
- **Deductions (-7.0):** Dual DB breakage when launched from `backend/`, shadowed `/history` route, broken `/settings/single` & role mismatches, `alerts.py` dead code & missing validation, unauthenticated bypasses & IDORs, tenant-wide JSON corruption DoS, inconsistent `{"error"}` vs `{"detail"}` error schema, missing legacy `/predict`.
