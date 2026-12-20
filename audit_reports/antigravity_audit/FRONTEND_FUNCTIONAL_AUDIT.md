# CCRD – Frontend Functional Audit

**Category Score:** **5.5 / 10**

## 1. Frontend Build & Type Check Results

- **`npx tsc --noEmit`:** **PASS** (exit code `0`, no output). *Note: passes because `frontend/src/types/index.ts` misdeclares backend response shapes rather than generating types from OpenAPI.*
- **`npm run build` (`vite build`):** **PASS** (exit code `0`, built in `17.70s`):
  - `dist/index.html` — `1.04 kB` (gzip `0.62 kB`)
  - `dist/assets/index-DZZk1lqw.css` — `21.40 kB` (gzip `4.58 kB`)
  - `dist/assets/index-BY4oqF61.js` — `600.64 kB` (gzip `167.72 kB`) — *Vite warning: chunk > 500 kB*.
- **Automated Frontend Tests / Lint Scripts:** **NOT IMPLEMENTED** (`frontend/package.json` defines only `dev`, `build`, `preview`).
- **Browser Visual Check Note:** Sandbox isolates local servers inside the invoking command; live DOM/SPA serving via FastAPI `StaticFiles` was verified via HTTP (`GET /` → `200 OK`, `1,041` bytes HTML), and every TSX/HTML component was inspected directly. Interactive browser click-through was **BLOCKED** by sandbox network isolation for Windows localhost servers.

## 2. React SPA Component Audit (`frontend/src/`)

| Component | Status | Findings |
|---|---|---|
| Authentication (Login / Signup / Logout / Token storage) | **MISSING** | **No login page, no registration page, no `Authorization: Bearer` header in `api.ts`.** The entire dashboard relies on the backend's critical unauthenticated fallback bypass! |
| `Navbar.tsx` | PARTIAL | Clean layout with Synthetic Demo badge, Model Online indicator, Modal buttons. **Bug:** `<a href="/docs">` (line 75) fails in Vite dev mode because `vite.config.ts` only proxies `/api`, not `/docs`. |
| `MetricCards.tsx` | PARTIAL | Renders cleanly, **but** `App.tsx:60-63` computes `total/approved/reviewed/declined` from the **filtered & paginated `transactions` array (max 50)** instead of `txData.total` / server aggregates. Filtering by `DECLINE` makes `Approved = 0` and `Total = declined`. |
| `Simulator.tsx` | **PARTIAL / BUGGY** | 4 presets send valid payloads. **Custom builder defects:** (1) includes `<option value="dining">` and `<option value="gift_cards">` which are **NOT in `MerchantCategory` enum** → guaranteed **HTTP 422**; (2) omits `digital_goods` and `transfer`; (3) only exposes 4 of 10 features (no `transaction_hour`, `country`, `currency`, `customer_age_days`, `average_transaction_amount`, `failed_transactions_last_day`). |
| `TransactionsTable.tsx` | WORKING | Filter pills, progress bars, rule badges, row click opens detail modal. Missing pagination UI (hardcoded `limit=50`). |
| `AlertsQueue.tsx` | PARTIAL | Lists alerts and status update buttons. **Bug:** line 32 displays `{alerts.length} Active Alerts`, counting `resolved` and `false_positive` items. Calls `PUT /api/v1/alerts/{id}` with `'investigating'`, `'resolved'`, `'false_positive'`. |
| `AnalyticsCharts.tsx` | PARTIAL | Risk distribution histogram and action donut work. **Dead code:** computes `categoryData` (lines 28–55) and never renders it. Also skewed by action filter & 50-row cap. |
| `ModelInfoModal.tsx` | **MOCK / BROKEN** | **Lines 31–41:** Hardcodes **fake metrics** (`0.9995`, `0.9972`, `0.9634`) instead of reading `modelInfo.evaluation_metrics` (`1.0000`). **Line 47:** Hardcodes `"Calibrated Logistic Regression (Platt Sigmoid)"`. **Line 77:** Renders **`(+NaN% boost)`** because backend returns `{name, description, enabled}` with no `severity` or `score_boost`. |
| `ApiKeyModal.tsx` | PARTIAL / BUGGY | Lists, creates, copies, revokes keys (unauthenticated!). **Line 156:** cURL example omits 7 required fields (`transaction_reference`, `transaction_hour`, `customer_age_days`, `transactions_last_hour`, `average_transaction_amount`, `failed_transactions_last_day`, `device_trust_score`) → guaranteed **HTTP 422**. |
| `services/api.ts` | PARTIAL | `updateAlertStatus` (line 77) and `revokeApiKey` swallow errors silently (never check `res.ok`). `getOrganization()` (line 97) returns fake hardcoded fallback (`Primary Enterprise Merchant`) on error. Uses relative `API_BASE = '/api/v1'`. |
| `App.tsx` (Transaction Inspector modal) | WORKING | Displays details cleanly; escapes values via React JSX. Missing `reason_codes` and `triggered_rules` inside the inspector modal. |

## 3. Legacy HTML Frontend Audit (`frontend/*.html` & `frontend/legacy/*`)

- `frontend/login.html`, `alerts.html`, `profile.html`, `setting.html`, `aw.js`, `config.js`, `style.css` are duplicated verbatim in `frontend/legacy/`.
- All target **legacy `backend/app.py` routes** (`/login`, `/signup`, `/alerts`, `/profile`, `/global-settings`) — incompatible with modern `/api/v1/*`.
- `setting.html:99` sends `{ [type]: value }` while `backend/app.py:133` expects `{ type, value }` (broken even against legacy backend!).
- `alerts.html:52` uses `innerHTML` with unescaped `a.transaction_id` and `a.score` (bad practice / DOM XSS pattern).
- `frontend/AS.py` is an accidental Kaggle Docker Python notebook template.

## 4. Frontend Score Justification (5.5 / 10)

- **Strengths (+5.5):** Modern React 18 + TS + Tailwind + Recharts dashboard, clean visual design, compiles cleanly with Vite, Simulator presets and tables integrate with real backend endpoints.
- **Deductions (-4.5):** Zero auth/login UI, hardcoded fake metrics + `NaN%` contract mismatch in `ModelInfoModal`, `422`-causing `dining`/`gift_cards` dropdown options & broken cURL example, missing 6/10 builder fields, client-side filtered metrics, swallowed API errors, no frontend tests or linting, and duplicate broken legacy HTML files.
