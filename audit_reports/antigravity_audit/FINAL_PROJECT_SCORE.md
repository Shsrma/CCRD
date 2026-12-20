# CCRD – Final Project Score

| Category | Weight | Score | Percentage | Primary Evidence |
|---|---:|---:|---:|---|
| **Architecture** | 15 | **7.5** | 50% | Clean modern FastAPI/React/ML layering offset by duplicate legacy apps, dual DBs, zero migrations, broken Docker/Compose/Vercel configs, committed `venv/`. |
| **Machine Learning** | 25 | **10.0** | 40% | Real calibrated LR pipeline actively serves inference (+), but 100% synthetic disjoint data collapses to F1=`0.0586` / MCC=`-0.0053` on overlapping fraud, drops `currency`, gitignores `.joblib`, dummy 20-row CSV, broken legacy `ModelTrainer`. |
| **Backend** | 15 | **8.0** | 53% | Modern FastAPI app runs from root, persists tx/predictions/alerts, bcrypt + SHA-256 keys (+); broken from `backend/`, shadowed `/history`, broken `/settings/single`, `F821` dead code, JSON DoS, legacy `/predict` 503. |
| **Frontend** | 10 | **5.5** | 55% | Clean React 18 + Vite + Tailwind + Recharts build (+); zero auth UI, hardcoded fake metrics + `NaN%`, `dining`/`gift_cards` 422s, missing 6/10 fields, broken cURL, zero frontend tests. |
| **Security** | 15 | **2.5** | 17% | Committed `.env` secrets, 2 complete auth bypasses (incl. unauthenticated API key minting `201`), cross-tenant IDORs, cross-tenant idempotency leak, tenant JSON DoS, hardcoded demo creds, legacy `pickle.load`. |
| **Testing and reliability** | 10 | **5.5** | 55% | 46/54 backend + 5/5 ML tests pass (+); 8 failing backend tests, 2 `F821` errors, 705 flake8 issues, 31 black diffs, 335 warnings, zero frontend tests, broken `requirements.txt`. |
| **Documentation** | 10 | **5.0** | 50% | Detailed docs folder + synthetic disclaimers (+); README contradicts actual paths, commands, metrics, dataset, and security posture. |
| **TOTAL** | **100** | **44.0** | **44%** | **Prototype / Demo-Only Grade (NOT Production Ready)** |

## Readiness Assessment

- **College Demo Readiness:** **Conditional PASS** (run from repo root, disclose synthetic data honestly, avoid claiming 100% real-world accuracy, fix `ModelInfoModal` fake metrics and `Simulator` dropdown before presenting).
- **Technical Interview Readiness:** **Needs Major Cleanup First** (rotate `.env`, fix auth bypasses, remove legacy clutter, replace hardcoded UI metrics — otherwise an interviewer reading the repo will find severe red flags in minutes).
- **Real-World Financial Deployment Readiness:** **FAIL (0% ready)** — critical security breaches, no real fraud data or FX normalization, no migrations/HA/observability/compliance.
