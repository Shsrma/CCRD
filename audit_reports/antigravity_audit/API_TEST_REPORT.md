# CCRD – API Test Report

Executed via `C:\Users\ankur\.gemini\antigravity\brain\d3f69baa-f522-47d7-aae1-8e5d91e014c1\scratch\backend_probe.py` against FastAPI `TestClient` with an **isolated in-memory SQLite DB** (no repo DB modified), plus live Uvicorn probes on ports `18000` (repo root) and `18001` (`backend/`).

## 1. Complete Endpoint Test Matrix (23 OpenAPI Paths)

| Method & Endpoint | Auth Sent | HTTP Status | Audit Result | Key Evidence |
|---|---|---:|---|---|
| `GET /health` | None | `200` | PASS | `product_model_operational: True, model_version: '1.0.0'` |
| `GET /api/v1/health` | None | `200` | PASS | Healthy service metadata |
| `GET /api/v1/model/info` | None | `200` | PASS (contract mismatch w/ UI) | Returns `precision/recall/f1_score/roc_auc/pr_auc` & rules `{name, description, enabled}` |
| `GET /api/info` | None | `200` | **FAIL (inaccurate)** | Reports `ml_model_loaded: False` even though `product_fraud_model.joblib` IS loaded |
| `GET /docs` | None | `200` | PASS | Swagger HTML (1,030 bytes) |
| `GET /openapi.json` | None | `200` | PASS | 23 paths returned |
| `GET /` (root Uvicorn) | None | `200` | PASS | Serves built React SPA (`frontend/dist/index.html`) |
| `GET /api/v1/organizations/me` | **None** | **`200`** | **FAIL (Auth Bypass)** | Returns default org `Primary Merchant Default` |
| `POST /api/v1/organizations/me/api-keys` | **None** | **`201`** | **FAIL (Critical Bypass)** | Minted live key `ccrd_live_7156...` unauthenticated! |
| `POST /api/v1/organizations` | **None** | **`201`** | **FAIL (Missing Auth)** | Created `Tenant B` unauthenticated |
| `PUT /api/v1/organizations/me/config` | Tenant B key | **`200`** | **FAIL (No Validation)** | Accepted `rules_config: "{NOT_VALID_JSON"` and `low=0.9 > high=0.1` |
| `GET /api/v1/organizations/me` (after bad JSON) | Tenant B key | **`500`** | **FAIL (Tenant DoS)** | Uncaught `json.decoder.JSONDecodeError` in `dependencies.py:166` |
| `POST /api/v1/auth/signup` | None | `201` | PASS | Created `audit_user1`, bcrypt `$2b$12$` hash (len=60), `role=fraud_officer`, `org_id=None` |
| `POST /api/v1/auth/login` (valid) | None | `200` | PASS | `token_type=bearer`, `expires_in=1800` |
| `POST /api/v1/auth/login` (wrong pwd) | None | `401` | PASS (schema note) | Returns `{"error":"Incorrect username or password"}` (not `detail`) |
| `GET /api/v1/settings/` | **None** (user exists) | **`200`** | **FAIL (Auth Bypass)** | Impersonated `audit_user1` without token! |
| `PATCH /api/v1/settings/` | `fraud_officer` JWT | `403` | **FAIL (Role Mismatch)** | Rejects `fraud_officer`; checks `admin`/`super_admin` |
| `PATCH /api/v1/settings/single` | `fraud_officer` JWT | **`422`** | **FAIL (Broken Code)** | Empty `Depends()` expects query param `kwargs`! |
| `POST /api/v1/transactions/score` (legit) | JWT | `200` | PASS | `risk_score=0.0001`, `LOW`, `APPROVE`, `NORMAL_TRANSACTION_PATTERN` |
| `POST /api/v1/transactions/score` (`dining`) | None | `422` | **FAIL (UI mismatch)** | Simulator sends `dining`, rejected by `MerchantCategory` enum |
| `POST /api/v1/transactions/score` (fraud) | **None** | `200` | PASS (fn) / **FAIL (auth)** | `risk_score=1.0`, `HIGH`, `DECLINE`, 3 rules + `ML_HIGH_RISK_PATTERN`, persisted & alerted |
| `POST /api/v1/transactions/score` (`$2,200` laptop) | None | `200` | **FAIL (ML FP)** | Legit purchase scored `0.9997`, `DECLINE`! |
| `POST /api/v1/transactions/score` (same ref, Tenant B) | Tenant B key | **`200`** | **FAIL (Cross-Tenant Leak)** | Returned Tenant A's `risk_score=1.0` & rules for Tenant B's `$1` tx! |
| `GET /api/v1/transactions` | Tenant B key | `200` | PASS | `total=0` (isolated from Tenant A's 3 tx) |
| `GET /api/v1/transactions/history` | JWT (pytest) | **`404`** | **FAIL (Route Shadow)** | Caught by `/{reference_or_id}` |
| `POST /api/v1/transactions/predict` | JWT | **`503`** | **FAIL (Missing Model)** | Legacy PCA model not available |
| `GET /api/v1/alerts` | **None** | **`200`** | **FAIL (Auth Bypass)** | Returned 2 alerts unauthenticated |
| `GET /api/v1/alerts/pending/count` | **None** (user exists) | **`200`** | **FAIL (Auth Bypass)** | Returned `{"pending_count":0}` unauthenticated |
| `PUT /api/v1/alerts/2` (bogus status) | Tenant B key | **`200`** | **FAIL (IDOR + Validation)** | Tenant B mutated Tenant A's alert to `"ARBITRARY_BOGUS_STATUS"`! |
| `GET /api/v1/alerts/2` | Tenant B key | **`200`** | **FAIL (IDOR)** | Tenant B read Tenant A's alert showing `"ARBITRARY_BOGUS_STATUS"` |

## 2. CORS Probe Results

| Request Origin | `Access-Control-Allow-Origin` Returned |
|---|---|
| `http://localhost:3000` | `http://localhost:3000` (Allowed) |
| `http://localhost:5173` | `None` (HTTP 400 — Vite default blocked) |
| `http://evil.example.com` | `None` (HTTP 400 — Properly rejected) |

## 3. DB Persistence Verification (In-Memory Probe)

After scoring 3 transactions (1 approve, 2 decline), creating 1 user, 2 orgs, and 2 API keys:
`{'orgs': 2, 'users': 1, 'api_keys': 2, 'transactions': 3, 'predictions': 3, 'alerts': 2}`.

## 4. Untested / Live-Server Timeout Notes

- `GET /api/v1/transactions?limit=5` on Uvicorn launched with `cwd='backend'` (port `18001`): timed out (incompatible legacy 3-table `backend/fraud.db`).
- `POST /api/v1/auth/logout`, `DELETE /api/v1/organizations/me/api-keys/{id}`, `PATCH /api/v1/alerts/{id}/status`: inspected in source; `DELETE` covered by `test_multitenancy.py` (PASS).
