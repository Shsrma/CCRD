# CCRD – Recommended Fixes (Prioritized Remediation Roadmap)

*Note: No fixes were applied during this audit, per strict read-only audit rules.*

## P0 — Immediate Security & Data Safety (Do Before Sharing/Running Publicly)

1. **Rotate & Purge Committed Secrets (`DEF-001`):** Rotate `SECRET_KEY`, `GROQ_API_KEY`, and `GOOGLE_API_KEY`. Remove `.env`, `backend/fraud.db`, `venv/`, and `backend/__pycache__/` from Git tracking and rewrite history with `git filter-repo`. Keep only `.env.example`.
2. **Eliminate Auth Bypasses (`DEF-002`, `DEF-003`):**
   - In `backend/app/api/dependencies.py`, remove the `db.query(User).first()` fallback in `get_current_user()` and remove the default-tenant fallback in `get_tenant_context()` (or gate behind an explicit `DEMO_MODE=true` opt-in env flag that defaults to `false`).
   - Require authentication on `POST /api/v1/organizations` and enforce `require_roles(["tenant_admin"])` on `PUT /me/config`, `POST /me/api-keys`, `GET /me/api-keys`, and `DELETE /me/api-keys/{id}`.
3. **Fix Cross-Tenant Isolation (`DEF-004`, `DEF-005`, `SEC-11`):**
   - Scope `GET/PUT/PATCH /alerts/{id}` and `GET /alerts/pending/count` by `Alert.organization_id == context.organization.id` (unless `superadmin`).
   - Validate alert status against a strict Pydantic/Enum whitelist.
   - Scope idempotency lookup in `transactions.py` to `(organization_id, transaction_reference)` and change DB unique constraint to a composite unique index.
   - Remove `organization_id.is_(None)` leaks from tenant queries.
4. **Fix Tenant Config JSON DoS & Threshold Validation (`DEF-006`):** Validate `rules_config` as valid JSON object and enforce `low_threshold < high_threshold` in `TenantConfigUpdate`; wrap `json.loads()` in try/except inside `get_tenant_context()`.
5. **Remove Hardcoded Demo Credentials (`DEF-010`):** Generate demo passwords/API keys dynamically or from env vars in `scripts/seed_demo_data.py`; stop failing back to weak hardcoded `SECRET_KEY` in `config.py`.

## P1 — Correctness, ML Validity & Integration

6. **Rebuild ML Dataset & Evaluation (`DEF-007`):**
   - Normalize all amounts to canonical currency (USD) or include `currency` FX conversion before feature engineering and rules.
   - Replace disjoint synthetic generator with real anonymized labeled fraud data (or a realistic overlapping benchmark with temporal/out-of-time splits, noisy labels, and non-US legit diversity).
   - Remove generator-specific hard-coded threshold flags or validate them out-of-distribution.
   - Remove wasted `pipe.fit()` before `CalibratedClassifierCV` and add proper hyperparameter tuning + tie-breaking logic.
   - Distribute `product_fraud_model.joblib` properly (Git LFS, release artifact, or Docker build step) (`DEF-008`).
7. **Fix Backend Bugs (`DEF-016`, `DEF-017`, `DEF-018`, `DEF-021`, `DEF-022`):**
   - Move `/history` and `/predict` above `/{reference_or_id}` in `routes/transactions.py`.
   - Fix `routes/settings.py`: rename shadowed `get_settings` handler, fix empty `Depends()`, unify RBAC role enum (`superadmin`, `tenant_admin`, `analyst`, `viewer`), persist settings to `TenantConfig`.
   - Delete dead `return alerts` in `routes/alerts.py:78`.
   - Standardize error responses on `{"detail": ...}` (or align tests and frontend).
   - Update `/api/info` to report `fraud_engine.is_operational()`.
8. **Fix Frontend Auth, Fake Metrics & Contract Mismatches (`DEF-013`, `DEF-014`, `DEF-015`, `DEF-022`):**
   - Build Login/Register pages and JWT Bearer token injection in `api.ts`.
   - Replace hardcoded `0.9995/0.9972/0.9634` in `ModelInfoModal.tsx` with live `modelInfo.evaluation_metrics`; align `registered_rules` fields (`severity`, `score_boost`, `enabled`) to eliminate `(+NaN% boost)`.
   - Replace invalid `dining`/`gift_cards` options in `Simulator.tsx` with exact `MerchantCategory` enum values and add inputs for all 10 features.
   - Fix `ApiKeyModal.tsx` cURL example to include all required fields.
   - Use server-side totals for `MetricCards` and `AnalyticsCharts` instead of filtered 50-row page counts.
   - Stop silently swallowing errors in `api.ts`.

## P2 — Database, Packaging, DevOps & Cleanup

9. **Add Alembic Migrations & Fix PostgreSQL Support (`DEF-009`):** Add `alembic.ini` + initial migration, resolve SQLite path explicitly (not cwd-relative), add `psycopg[binary]` to requirements, remove `backend/fraud.db`.
10. **Clean Up Legacy Code & Fix Deployment Configs (`DEF-011`, `DEF-012`, `DEF-019`, `DEF-020`, `DEF-023`):**
    - Archive/remove `backend/app.py`, legacy `backend/app/ml/`, `frontend/*.html`, `frontend/legacy/`, `frontend/AS.py`, unused root `package.json`, `next.config.js`, and 20-row dummy `data/creditcard.csv`.
    - Fix `Dockerfile` (`COPY backend/requirements.txt .`), `docker-compose.yml` (preserve `ml/` mount, remove missing nginx refs), and `vercel.json` (`outputDirectory: frontend/dist`, real backend URL).
    - Fix `backend/requirements.txt` (`imbalanced-learn`, drop `passlib`/`python-jose`, pin tested versions matching target Python 3.12/3.13/3.14).
11. **Quality Gates & Testing:** Add frontend Vitest/Playwright tests + ESLint, convert direct route-function tests to `TestClient` HTTP tests, add ML OOD/edge-case tests, fix all `8` failing backend tests, run `black`/`isort`/`flake8`, add rate limiting, JWT revocation, CSPRNG `secrets` for OTP, and HTTP security headers.
12. **Rewrite `README.md`:** Align setup instructions, dataset disclosures, endpoints, architecture tree, and reproducible metrics with the real codebase.
