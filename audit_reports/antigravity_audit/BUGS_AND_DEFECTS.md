# CCRD – Complete Bugs and Defects Register

Every defect below is verified directly against source code and/or runtime execution.

---

### DEF-001 — Secrets Committed to Git (`.env`)
- **Severity:** CRITICAL | **Component:** Security / Git
- **File:** `.env` (commit `232e072`)
- **Evidence:** `git ls-files .env` returns `.env`. Contains `SECRET_KEY` (66 chars), `GROQ_API_KEY` (58 chars), `GOOGLE_API_KEY` (41 chars) — non-placeholder values (redacted).
- **Expected:** Secrets never tracked in Git. **Actual:** Tracked in public repo history.
- **Repro:** `git ls-files .env`
- **Root Cause:** Committed despite `.gitignore` (force-added or added prior to rule).
- **Fix:** Rotate all 3 keys immediately, remove `.env` from Git index & history (`git filter-repo`), keep `.env.example` only.

### DEF-002 — Unauthenticated Default-Tenant Access & API Key Minting Bypass
- **Severity:** CRITICAL | **Component:** Backend Auth / Multi-Tenancy
- **File:** `backend/app/api/dependencies.py:203-219`, `backend/app/api/routes/organizations.py:137-177`
- **Evidence:** `UNAUTH POST /api/v1/organizations/me/api-keys` returned **`HTTP 201 Created`** (`key_prefix=ccrd_live_7156`).
- **Expected:** `401 Unauthorized` without valid JWT or API key. **Actual:** Silently grants `role="analyst"` on `default` org and allows minting/revoking keys.
- **Repro:** Send `POST /api/v1/organizations/me/api-keys` with no auth headers.
- **Root Cause:** Demo fallback branch #3 in `get_tenant_context()` + missing `require_roles` enforcement.
- **Fix:** Remove default-tenant fallback (require explicit auth); guard demo mode strictly behind an explicit opt-in flag (`DEMO_MODE=false` default); enforce `require_roles(["tenant_admin"])`.

### DEF-003 — `get_current_user` Impersonates First DB User When Unauthenticated
- **Severity:** CRITICAL | **Component:** Backend Auth
- **File:** `backend/app/api/dependencies.py:72-81`
- **Evidence:** `UNAUTH GET /api/v1/settings/` & `UNAUTH GET /api/v1/alerts/pending/count` returned **`HTTP 200 OK`** once any user existed in DB.
- **Expected:** `401 Unauthorized`. **Actual:** Returns `db.query(User).first()`.
- **Repro:** Register 1 user, then call `GET /api/v1/settings/` with no `Authorization` header.
- **Root Cause:** Hardcoded unauthenticated fallback query inside `get_current_user()`.
- **Fix:** Immediately return `HTTP 401` when `not token`.

### DEF-004 — Cross-Tenant IDOR on Alerts Endpoints + Unvalidated Status
- **Severity:** HIGH | **Component:** Backend Alerts API
- **File:** `backend/app/api/routes/alerts.py:57-148`
- **Evidence:** Tenant B called `PUT /api/v1/alerts/2` (`{"status":"ARBITRARY_BOGUS_STATUS"}`) → `200 OK`, then `GET /api/v1/alerts/2` → `200 OK` reading Tenant A's alert.
- **Expected:** `403`/`404` across tenants; `400`/`422` for invalid status. **Actual:** Full cross-tenant read/write and arbitrary status stored.
- **Repro:** Score alert under Tenant A, read/update same `alert_id` with Tenant B's `X-API-Key`.
- **Root Cause:** Missing `Alert.organization_id == context.organization.id` filters and missing status enum validation in `PUT /{alert_id}`.
- **Fix:** Scope all alert queries by `organization_id` (unless `superadmin`), validate status against enum (`pending`, `investigating`, `reviewed`, `resolved`, `false_positive`).

### DEF-005 — Cross-Tenant Idempotency Leak on `POST /transactions/score`
- **Severity:** HIGH | **Component:** Backend Transactions API / DB Schema
- **File:** `backend/app/api/routes/transactions.py:104-126`, `backend/app/models/__init__.py:107`
- **Evidence:** Tenant B submitted `tx_audit_fraud_003` (`amount=1.0`) and received Tenant A's `risk_score=1.0, DECLINE` decision & triggered rules.
- **Expected:** Tenant-scoped idempotency. **Actual:** Global lookup returns another tenant's prediction.
- **Repro:** Score a transaction reference as Tenant A, re-submit same reference as Tenant B.
- **Root Cause:** Missing `Transaction.organization_id == org_id` filter and global `UNIQUE` on `transaction_reference`.
- **Fix:** Scope idempotency query and DB unique constraint to `(organization_id, transaction_reference)`.

### DEF-006 — Tenant-Wide DoS via Unvalidated `rules_config` JSON
- **Severity:** HIGH | **Component:** Backend Organizations / Dependencies
- **File:** `backend/app/api/routes/organizations.py:124`, `backend/app/api/dependencies.py:166,193,208`
- **Evidence:** `PUT /organizations/me/config` with `"{NOT_VALID_JSON"` returned `200 OK`; subsequent `GET /organizations/me` returned **`HTTP 500`** (`JSONDecodeError`).
- **Expected:** `422` on invalid JSON / inverted thresholds (`low >= high`). **Actual:** Persists corrupt JSON and breaks all subsequent tenant calls.
- **Repro:** Send `PUT /api/v1/organizations/me/config` with `{"rules_config": "{NOT_VALID_JSON"}`.
- **Root Cause:** No Pydantic JSON validation on write; unguarded `json.loads()` on read.
- **Fix:** Validate `rules_config` as JSON object and `low_threshold < high_threshold` in schema; wrap `json.loads` in try/except.

### DEF-007 — Active ML Model Collapsed on Realistic Data & Ignored `currency`
- **Severity:** HIGH | **Component:** ML Pipeline
- **File:** `ml/datasets/synthetic_generator.py`, `ml/feature_engineering/transformer.py:66-86`
- **Evidence:** `1.0000` metrics on synthetic test set collapse to `Recall=0.045, Precision=0.084, F1=0.0586, MCC=-0.0053` on overlapping fraud. Legit `$2,200` laptop = `0.9997 DECLINE`. `5,000 JPY` grocery = `1.0000 DECLINE` (identical to USD).
- **Expected:** Generalizable fraud detection with FX normalization. **Actual:** Memorized disjoint synthetic rules and dropped `currency`.
- **Repro:** Run `ml_audit.py`.
- **Root Cause:** Disjoint parametric synthetic distributions + `currency` omitted from `build_preprocessor()`.
- **Fix:** Train on real/realistic overlapping data with temporal splits, convert amounts to canonical currency (USD) before scoring, re-evaluate rigorously.

### DEF-008 — Active Model Artifact Excluded from Git (Fresh-Clone Fallback)
- **Severity:** HIGH | **Component:** ML Artifacts / Git
- **File:** `.gitignore:50`, `ml/artifacts/product_fraud_model.joblib`
- **Evidence:** `git ls-files ml/artifacts` lists only `.json` files, not `.joblib`.
- **Expected:** Reproducible model available on clone (or documented build step / LFS / registry). **Actual:** Fresh clone silently falls back to rules-only mode.
- **Repro:** Clone repo fresh and check `ml/artifacts/`.
- **Root Cause:** Blanket `*.joblib` ignore without artifact distribution pipeline.
- **Fix:** Publish model via release asset / Git LFS / Docker build step and make `/health` fail clearly if required.

### DEF-009 — Dual Divergent SQLite DBs Break README Startup
- **Severity:** HIGH | **Component:** Database / Setup
- **File:** `backend/fraud.db`, `backend/app/core/config.py:21-24`
- **Evidence:** Starting from `backend/` opens committed 3-table `backend/fraud.db`; queries fail with `OperationalError: no such column: transactions.transaction_reference` and mutate tracked file on disk.
- **Expected:** Consistent schema across startup directories via Alembic migrations. **Actual:** Works only from repo root.
- **Repro:** Run `cd backend && uvicorn app.main:app`.
- **Root Cause:** Relative `sqlite:///./fraud.db` + tracked legacy DB + no Alembic migrations.
- **Fix:** Remove `backend/fraud.db` from Git, resolve DB path absolutely (or require Postgres), add Alembic migrations.

### DEF-010 — Hardcoded Demo Credentials & API Key
- **Severity:** HIGH | **Component:** Scripts / Security
- **File:** `scripts/seed_demo_data.py:61,72`
- **Evidence:** Plaintext demo password and `ccrd_live_demo_...` key hardcoded and active in `fraud.db`.
- **Expected:** Generated random secrets via env vars. **Actual:** Static committed credentials.
- **Repro:** Inspect `scripts/seed_demo_data.py`.
- **Root Cause:** Demo convenience code committed without environment gating.
- **Fix:** Generate random dev keys at runtime from env vars; warn clearly against prod use.

### DEF-011 — Legacy `ModelTrainer` Crashes on Execution
- **Severity:** HIGH | **Component:** Legacy ML
- **File:** `backend/app/ml/trainer.py:118,122`, `backend/app/ml/evaluation.py:169`
- **Evidence:** Direct call failed with `ValueError: not enough values to unpack (expected 3, got 2)`. Line 122 also passes unsupported `random_state`. `evaluation.py:169` has undefined `auc` (`F821`).
- **Expected:** Trains model successfully. **Actual:** Guaranteed runtime crash.
- **Repro:** `ModelTrainer().train(imbalance_method='class_weights', save_model=False)`.
- **Root Cause:** API drift across `imbalancer.py`, `models.py`, and `trainer.py`.
- **Fix:** Deprecate/remove legacy `backend/app/ml/` or repair interfaces and CV pipeline.

### DEF-012 — `data/creditcard.csv` Is a 20-Row Dummy File
- **Severity:** HIGH | **Component:** Dataset
- **File:** `data/creditcard.csv`
- **Evidence:** `5,266` bytes, 20 rows (11 fraud, 9 legit) with placeholder decimals `0.123456, 1.234567, ...`.
- **Expected:** Real dataset or clear dummy naming/documentation. **Actual:** Misnamed file breaks README expectations.
- **Repro:** Open `data/creditcard.csv`.
- **Root Cause:** Placeholder file committed during prototype.
- **Fix:** Remove misleading dummy CSV or rename to `sample_placeholder_20rows.csv`.

### DEF-013 — React `ModelInfoModal` Hardcodes Fake Metrics & Renders `(+NaN% boost)`
- **Severity:** MEDIUM | **Component:** Frontend
- **File:** `frontend/src/components/ModelInfoModal.tsx:31-41,47,77`, `frontend/src/types/index.ts:74-84`
- **Evidence:** Lines 31–41 hardcode `0.9995`, `0.9972`, `0.9634`. Backend returns `{name, description, enabled}` without `severity` or `score_boost`, making `(rule.score_boost * 100).toFixed(0)` render `NaN`.
- **Expected:** Live values from `/api/v1/model/info`. **Actual:** Fake metrics & `NaN%`.
- **Repro:** Open "Model Info" modal in React dashboard.
- **Root Cause:** Frontend/backend contract mismatch.
- **Fix:** Align TypeScript types & backend rule metadata; bind UI directly to API response.

### DEF-014 — React `Simulator` Custom Builder Causes HTTP 422 & Misses 6 Fields
- **Severity:** MEDIUM | **Component:** Frontend
- **File:** `frontend/src/components/Simulator.tsx:180-240`
- **Evidence:** Submitting `merchant_category="dining"` returned `HTTP 422` (`Input should be 'retail', 'grocery', 'travel', 'electronics', 'digital_goods', 'gaming', 'crypto' or 'transfer'`).
- **Expected:** Valid enum options & editable 10 features. **Actual:** Invalid options `dining`, `gift_cards`; missing `digital_goods`, `transfer`; only 4/10 inputs rendered.
- **Repro:** Open Custom Builder, choose Dining, click Score.
- **Root Cause:** Hardcoded options drifted from `MerchantCategory` enum.
- **Fix:** Sync options with `MerchantCategory` enum and expose remaining 6 fields.

### DEF-015 — No Authentication UI in React App
- **Severity:** MEDIUM | **Component:** Frontend
- **File:** `frontend/src/App.tsx`, `frontend/src/services/api.ts`
- **Evidence:** Zero login/signup components; zero `Authorization` header logic.
- **Expected:** Login/signup flow sending Bearer JWT. **Actual:** Relies entirely on unauthenticated bypass.
- **Repro:** Inspect `frontend/src/`.
- **Root Cause:** UI built directly against demo fallback.
- **Fix:** Add Login/Register screens and JWT interceptor in `api.ts`.

### DEF-016 — Broken `/transactions/history` Route Shadowing
- **Severity:** MEDIUM | **Component:** Backend Routing
- **File:** `backend/app/api/routes/transactions.py:264,341`
- **Evidence:** Pytest `test_get_empty_history` failed: `404 != 200`.
- **Expected:** `200 OK` returning list. **Actual:** Matched by `/{reference_or_id}` with `"history"`.
- **Repro:** `GET /api/v1/transactions/history`.
- **Root Cause:** Dynamic path route declared above static `/history` route.
- **Fix:** Move `/history` and `/predict` above `/{reference_or_id}`.

### DEF-017 — Broken Settings Endpoints (`/settings/single` & Role Mismatch)
- **Severity:** MEDIUM | **Component:** Backend Settings
- **File:** `backend/app/api/routes/settings.py:25,43,74,86`
- **Evidence:** `PATCH /settings/single` returned `422` (`loc: ["query", "kwargs"]`); `PATCH /settings/` returned `403` for `fraud_officer`. Line 25 shadows `settings` import.
- **Expected:** Working admin settings update. **Actual:** Broken dependency & inconsistent role names (`admin`/`super_admin` vs `superadmin`/`tenant_admin`/`fraud_officer`).
- **Repro:** Call `PATCH /api/v1/settings/single` with valid body.
- **Root Cause:** Empty `Depends()` and unstandardized role strings + in-memory state.
- **Fix:** Wire `Depends(get_current_user)`, unify RBAC role enum, persist settings to `TenantConfig`.

### DEF-018 — Dead Undefined-Name Return in `alerts.py` (`F821`)
- **Severity:** MEDIUM | **Component:** Backend Alerts
- **File:** `backend/app/api/routes/alerts.py:78`
- **Evidence:** `flake8` reports `F821 undefined name 'alerts'` on unreachable `return alerts`.
- **Expected:** Clean code. **Actual:** Unreachable buggy line.
- **Repro:** `python -m flake8 backend/app --select=F821`.
- **Root Cause:** Copy-paste remnant.
- **Fix:** Delete line 78.

### DEF-019 — Broken `Dockerfile`, `docker-compose.yml`, and `vercel.json`
- **Severity:** MEDIUM | **Component:** DevOps / Deployment
- **File:** `Dockerfile:15`, `docker-compose.yml`, `vercel.json`
- **Evidence:** `Dockerfile` runs `COPY requirements.txt .` (missing at root). `docker-compose.yml` mounts `./backend:/app` (hiding `ml/`), references missing `nginx.conf`/`ssl`. `vercel.json` targets `frontend/out` (Vite outputs `dist/`) and rewrites `/api` to `http://localhost:8000`.
- **Expected:** Reproducible container/cloud deploy. **Actual:** Guaranteed build/runtime failure.
- **Fix:** Fix Dockerfile paths & context, remove/fix nginx refs, set Vercel `outputDirectory: frontend/dist` and real backend URL.

### DEF-020 — `requirements.txt` Invalid/Outdated Pins & Broken Committed `venv/`
- **Severity:** MEDIUM | **Component:** Packaging / Dependencies
- **File:** `backend/requirements.txt`, `venv/`
- **Evidence:** Invalid `imblearn==0.11.0`, incompatible `passlib==1.7.4` with modern `bcrypt`, missing `psycopg2`, outdated `requests==2.31.0`/`python-multipart==0.0.6`/`fastapi==0.104.1`. Tracked `venv/` fails to execute.
- **Fix:** Replace `imblearn` with `imbalanced-learn`, remove `passlib`/`python-jose`, pin versions matching tested Python runtime, purge `venv/` from Git.

### DEF-021 — `http_exception_handler` Breaks FastAPI Error Schema & Auth Tests
- **Severity:** LOW | **Component:** Backend / Tests
- **File:** `backend/app/main.py:106-112`
- **Evidence:** `test_signup_duplicate_username` & `test_login_wrong_password` fail with `KeyError: 'detail'`.
- **Fix:** Standardize on `{"detail": ...}` (or update tests/clients consistently).

### DEF-022 — Broken cURL Example in `ApiKeyModal.tsx` & Wrong `/api/info` Flag
- **Severity:** LOW | **Component:** Frontend / Backend
- **File:** `frontend/src/components/ApiKeyModal.tsx:156`, `backend/app/main.py:239`
- **Evidence:** cURL misses 7 required fields (422); `/api/info` reports `ml_model_loaded: False` while `product_model_operational: True`.
- **Fix:** Provide full valid `B2BTransaction` JSON example; update `/api/info` to check `fraud_engine.is_operational()`.

### DEF-023 — Legacy Code Clutter, XSS Pattern, CORS Mismatch & Style Debt
- **Severity:** LOW–MEDIUM | **Component:** Repo-wide
- **Files:** `backend/app.py`, `frontend/*.html`, `frontend/legacy/*`, `frontend/AS.py`, `package.json`, `next.config.js`, `backend/app/core/config.py:34`
- **Evidence:** Duplicate legacy files, `alerts.html` unescaped `innerHTML`, `backend/app.py` wildcard CORS + credentials, Vite port `5173` blocked by backend CORS, `705` flake8 issues, `31` unformatted black files, `335` pytest warnings.
- **Fix:** Archive/remove obsolete files, add `localhost:5173` if needed, run `black`/`isort`/`flake8` cleanup.
