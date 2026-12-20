# CCRD – Executive Summary (Independent Technical Audit)

**Audit Date:** 2026-12-20  
**Repository:** `https://github.com/Shsrma/CCRD.git`  
**Branch / Commit:** `main` @ `ee6d27f` (`version-q2`)  
**Auditor Role:** Independent Technical Audit (Architecture, ML, Backend, Frontend, QA, AppSec)  
**Overall Project Score:** **44.0 / 100**  
**Report Location:** `d:/GIT HUB/project/project/CCRD/audit_reports/antigravity_audit/`  
*(Note: The sandbox denied write permission to parent directory `d:/GIT HUB/project/project/audit_reports`, so reports were saved at repo-root `audit_reports/antigravity_audit/` outside `backend/`, `frontend/`, `ml/`, `data/`, `docs/`, and `scripts/`. No original source files were modified; `backend/fraud.db` was briefly touched when testing startup from `backend/` and immediately restored byte-for-byte from `HEAD`.)*

---

## 1. Bottom-Line Verdict

CCRD is a **working demonstration prototype** with a genuinely functional hybrid fraud-scoring API (`FastAPI` + `RulesEngine` + calibrated `LogisticRegression` scikit-learn `Pipeline` + SQLite + React/Vite dashboard), **NOT a production-ready or real-world fraud detection system**.

Its two headline strengths are:
1. **Real ML inference is genuinely wired and active** when started from repo root: `ml/artifacts/product_fraud_model.joblib` loads cleanly and executes `predict_proba()` inside `FraudDecisionEngine`.
2. **A clean B2B multi-tenant data model and React UI exist** with working transaction scoring, persistence, rule triggers, and alerts.

Its four most damaging flaws are:
1. **Critical Security Exposure:** `.env` (containing `SECRET_KEY`, `GROQ_API_KEY`, and `GOOGLE_API_KEY` — values redacted) is committed to Git, and **complete authentication bypasses** allow unauthenticated callers to impersonate the first DB user, read/score default-tenant data, and **mint live API keys (`HTTP 201`)**. Cross-tenant IDORs and idempotency leaks also exist.
2. **100% ML Metrics Are Synthetic Artifacts:** While we reproduced `model_metadata.json` **exactly** (`TN=5850, FP=0, FN=0, TP=150, F1=1.0, ROC-AUC=1.0, PR-AUC=1.0, Brier=0.000022`), the data is 100% synthetic with disjoint class distributions (`device_trust_score` alone achieves `0.9989` ROC-AUC). On realistic overlapping fraud, **recall collapses to `4.5%`, precision to `8.4%`, F1 to `0.0586`, and MCC to `-0.0053`**. Normal real-world transactions fail catastrophically (a legitimate `$2,200` laptop purchase is scored **`0.9997` DECLINE**; a `5,000 JPY` (~`$33`) grocery purchase is scored **`1.0000` DECLINE** because `currency` is dropped).
3. **Fresh-Clone & Integration Breakage:** `product_fraud_model.joblib` is in `.gitignore` (missing on GitHub clone). `data/creditcard.csv` is a 20-row hand-typed dummy CSV. Legacy `ModelTrainer` crashes with `ValueError`. Running Uvicorn from `backend/` (as `README.md` instructs) hits the committed legacy 3-table `backend/fraud.db` and fails with `OperationalError`. `8/54` backend tests fail.
4. **Frontend Integrity & Auth Gaps:** The React dashboard has **no login/signup/auth UI**, hardcodes fake ML metrics (`0.9995 / 0.9972 / 0.9634`), renders `(+NaN% boost)` due to a backend contract mismatch, and sends invalid categories (`dining`, `gift_cards`) causing `HTTP 422`.

---

## 2. Functionality Classification Matrix

| Capability | Status | Evidence |
|---|---|---|
| FastAPI startup (from repo root) | **WORKING** | `uvicorn app.main:app --app-dir backend` serves `/health`, `/docs`, `/` (HTTP 200) |
| FastAPI startup (from `backend/` per README) | **BROKEN** | Hits legacy 3-table `backend/fraud.db`; `OperationalError: no such column` |
| Legacy `backend/app.py` | **BROKEN** | Calls `load_model()` at import time; `model.pkl` / `scaler.pkl` do not exist |
| Trained ML inference (`POST /api/v1/transactions/score`) | **WORKING (local only)** | `product_fraud_model.joblib` loads and scores; gitignored so missing on fresh clone |
| Legacy ML inference (`POST /api/v1/transactions/predict`) | **BROKEN** | Always returns `HTTP 503` (missing `backend/ml/models/model.pkl`) |
| Legacy ML training (`backend/ml/train_model.py`) | **BROKEN** | Crashes: `ValueError: not enough values to unpack (expected 3, got 2)` |
| Rule-based fraud detection (`RulesEngine`) | **WORKING** | 6 deterministic rules execute and produce reason codes |
| Signup / Login / Bcrypt / JWT issuance | **WORKING** | `POST /auth/signup` (201, `$2b$12$` hash), `POST /auth/login` (200, HS256 JWT) |
| Route authentication enforcement | **BROKEN** | Both `get_current_user` and `get_tenant_context` bypass auth when no token is sent |
| Multi-tenant isolation | **PARTIALLY WORKING** | `GET /transactions` isolates tenants (except NULL org); `alerts` & idempotency leak cross-tenant |
| Alert generation & persistence | **WORKING** | `REVIEW`/`DECLINE` rows create `Alert` records; `fraud_predictions` audit rows persisted |
| Alert status updates (`PUT /alerts/{id}`) | **PARTIALLY WORKING** | Updates DB, but lacks tenant check (IDOR) and status validation |
| Settings endpoints (`/api/v1/settings/*`) | **BROKEN** | Role mismatch (`admin` vs `fraud_officer`), empty `Depends()` (`422`), in-memory only |
| React dashboard build (`npm run build`) | **WORKING** | Vite build succeeds (`dist/assets/index-BY4oqF61.js`, 600.64 kB) |
| React dashboard auth / login | **MISSING** | No login page, no signup page, no JWT handling in `api.ts` |
| React ModelInfoModal metrics & rule boosts | **MOCK / BROKEN** | Hardcodes `0.9995/0.9972/0.9634`; renders `(+NaN% boost)` |
| React Simulator custom builder | **PARTIALLY WORKING** | Only 4/10 fields editable; `dining`/`gift_cards` trigger `422` |
| Legacy HTML frontend (`frontend/*.html`) | **BROKEN** | Targets legacy `/login`, `/alerts`, `/profile`, `/global-settings` routes |
| Docker build (`Dockerfile`) | **BROKEN** | `COPY requirements.txt .` fails (file is at `backend/requirements.txt`) |
| Vercel deployment (`vercel.json`) | **BROKEN** | `outputDirectory: frontend/out` vs Vite `dist/`; rewrites to `localhost:8000` |

---

## 3. Score Summary

| Category | Weight | Score |
|---|---:|---:|
| Architecture | 15 | 7.5 |
| Machine Learning | 25 | 10.0 |
| Backend | 15 | 8.0 |
| Frontend | 10 | 5.5 |
| Security | 15 | 2.5 |
| Testing & reliability | 10 | 5.5 |
| Documentation | 10 | 5.0 |
| **Total** | **100** | **44.0** |

---

## 4. Answers to All 16 Required Questions

1. **Does the application start successfully?** Yes from repo root (`--app-dir backend`); **no** from `backend/` against the committed legacy DB or via `backend/app.py`.
2. **Does registration and authentication work?** Signup, bcrypt hashing, login, and JWT issuance work, **but authentication enforcement is completely bypassed** on protected endpoints when tokens are omitted.
3. **Can users submit transactions?** Yes via `POST /api/v1/transactions/score` and the React Simulator presets (custom builder fails for `dining`/`gift_cards`).
4. **Does the system generate fraud predictions?** Yes, returning `risk_score`, `risk_level`, `recommended_action`, `reason_codes`, and `triggered_rules`.
5. **Does prediction genuinely use the trained ML model?** **Yes** on this local machine (`product_fraud_model.joblib` verified loaded and altering decisions vs rule-only fallback). **No** on a fresh GitHub clone unless retrained, because `.joblib` is gitignored.
6. **Does rule-based fraud detection work?** Yes — all 6 deterministic rules work and pass unit tests.
7. **Are transaction records persisted?** Yes — verified in both root `fraud.db` (23 rows) and isolated in-memory test DBs (`transactions` + `fraud_predictions`).
8. **Are alerts generated correctly?** Yes for `REVIEW` and `DECLINE` decisions (`11` alerts in root `fraud.db`). Alert update/read endpoints lack tenant isolation.
9. **Does the frontend communicate with the backend?** Yes via `/api/v1` proxy (Vite dev `3000 -> 8000`) or FastAPI static mount (`frontend/dist`). Several contract mismatches exist (`ModelInfoModal`, `Simulator`).
10. **Are reported ML metrics reproducible?** Yes — `model_metadata.json` (`1.0000` across all metrics, `TN=5850, TP=150`) was reproduced verbatim. README table metrics (`0.9992/0.9991/0.9990`) are **not** reproducible from any repo data/script.
11. **Is there data leakage?** Not classic target-column leakage or train/test duplicate rows (`0` overlaps between seed 42 and 1041). However, there is **severe synthetic-distribution separability leakage / shortcut learning** in `SyntheticTransactionGenerator` plus engineered flags mirroring generator cutoffs, and **CV/scaling leakage** in legacy `backend/app/ml/trainer.py`.
12. **Are there critical security vulnerabilities?** **Yes** — committed `.env` secrets, unauthenticated impersonation/default-tenant bypasses (including unauthenticated API key creation), cross-tenant IDORs, cross-tenant idempotency leak, and tenant-wide JSON corruption DoS.
13. **What functionality is incomplete?** React auth UI, Alembic migrations, real-dataset ML pipeline, legacy PCA endpoint, settings persistence/RBAC, webhook delivery, rate limiting, JWT revocation, frontend tests/linting, Docker/Vercel configs.
14. **Is the project suitable for a college demonstration?** **Yes, with caveats** — start from repo root, clearly disclose synthetic data, and do not claim 100% real-world accuracy. Fix the `ModelInfoModal` fake metrics and `Simulator` dropdown first.
15. **Is the project suitable for a technical interview?** **Only if you honestly frame it as an iterative prototype and can discuss these exact defects and fixes.** As-is, a sharp interviewer inspecting `.env`, `dependencies.py`, `model_metadata.json`, or `ModelInfoModal.tsx` will flag major red flags.
16. **What would need to change before real-world financial deployment?** Rotate all committed secrets, purge `.env`/`venv`/`fraud.db` from Git history, remove all auth bypasses, add RBAC/MFA/rate-limiting/JWT revocation/tenant-scoped DB enforcement, replace synthetic data with labeled real payment data + temporal out-of-time validation + currency normalization + drift monitoring, add PostgreSQL + Alembic migrations, fix all failing tests/lint errors, containerize/deploy properly, add observability, and complete PCI-DSS/SOC2 security review.

---

## 5. Index of Generated Reports

1. `EXECUTIVE_SUMMARY.md`
2. `PROJECT_ARCHITECTURE_AUDIT.md`
3. `REPOSITORY_STRUCTURE_AUDIT.md`
4. `MACHINE_LEARNING_AUDIT.md`
5. `DATASET_AND_DATA_LEAKAGE_AUDIT.md`
6. `MODEL_PERFORMANCE_REPORT.md`
7. `BACKEND_FUNCTIONAL_AUDIT.md`
8. `API_TEST_REPORT.md`
9. `FRONTEND_FUNCTIONAL_AUDIT.md`
10. `DATABASE_AUDIT.md`
11. `SECURITY_AUDIT.md`
12. `AUTOMATED_TEST_RESULTS.md`
13. `BUGS_AND_DEFECTS.md`
14. `README_CLAIMS_VERIFICATION.md`
15. `FINAL_PROJECT_SCORE.md`
16. `RECOMMENDED_FIXES.md`
