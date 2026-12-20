# CCRD – Security Audit

**Category Score:** **2.5 / 15**  
*No secret values are printed in this report.*

## 1. Automated SAST / Dependency Scan Status

- **Snyk `snyk_code_scan`:** `BLOCKED` — MCP returned `"User not authenticated. Please run 'snyk_auth' first"`.
- **Manual Source Review + Live Exploit Verification:** **COMPLETED** (all critical issues verified via `backend_probe.py` against an isolated in-memory DB).
- **Offline Dependency Review:** Completed by inspecting `backend/requirements.txt` and `frontend/package.json` (`npm audit` not run due to sandbox offline policy).

## 2. Vulnerability Register (Sorted by Severity)

| ID | Severity | Vulnerability | Location | Verified? | Evidence / Impact |
|---|---|---|---|---|---|
| SEC-01 | **CRITICAL** | **Live-looking secrets committed to public Git repo** | `.env` (commit `232e072`) | YES (`git ls-files`) | Tracked `.env` contains `SECRET_KEY` (len=66), `GROQ_API_KEY` (len=58), `GOOGLE_API_KEY` (len=41) — all non-placeholder. Must be rotated and purged from Git history immediately. |
| SEC-02 | **CRITICAL** | **Authentication bypass — unauthenticated default-tenant & API key minting** | `backend/app/api/dependencies.py:203-219`, `routes/organizations.py:137-177` | **YES (HTTP 201)** | Request with NO `Authorization` and NO `X-API-Key` receives `TenantContext(org=default, role='analyst')`. Verified live: `UNAUTH POST /api/v1/organizations/me/api-keys` returned **`201 Created`**, minting a real `ccrd_live_...` API key! |
| SEC-03 | **CRITICAL** | **Authentication bypass — `get_current_user` impersonates first DB user** | `backend/app/api/dependencies.py:72-81` | **YES (HTTP 200)** | When no Bearer token is provided, `get_current_user` runs `db.query(User).first()` and returns that user! Verified live: `GET /api/v1/settings/` & `GET /api/v1/alerts/pending/count` returned `200 OK` unauthenticated once a user existed. |
| SEC-04 | **HIGH** | **Cross-tenant IDOR on Alerts endpoints** | `backend/app/api/routes/alerts.py:57-148` | **YES (HTTP 200)** | `PUT /{id}`, `GET /{id}`, `PATCH /{id}/status`, `GET /pending/count` perform zero `organization_id` checks. Tenant B successfully read and modified Tenant A's alert `id=2` to `"ARBITRARY_BOGUS_STATUS"`. |
| SEC-05 | **HIGH** | **Cross-tenant idempotency information leak** | `backend/app/api/routes/transactions.py:104-126` | **YES (HTTP 200)** | `Transaction.transaction_reference` lookup omits `organization_id`. Tenant B submitting Tenant A's ref with `amount=1.0` received Tenant A's `risk_score=1.0`, `reason_codes`, and `triggered_rules`. |
| SEC-06 | **HIGH** | **Unauthenticated Organization provisioning & missing RBAC** | `backend/app/api/routes/organizations.py:28-221` | **YES (HTTP 201)** | `POST /organizations` has no auth. `require_roles` is imported (line 13) but never applied to `PUT /me/config`, `POST /me/api-keys`, `GET /me/api-keys`, or `DELETE /me/api-keys/{id}`. |
| SEC-07 | **HIGH** | **Hardcoded demo user credentials & live-prefixed API key in repo** | `scripts/seed_demo_data.py:61,72` | YES (source + DB) | Hardcoded `fraud_analyst` password and `ccrd_live_demo_...` API key are in Git AND active in root `fraud.db`. |
| SEC-08 | **HIGH** | **Tenant-wide Denial of Service via unvalidated `rules_config` JSON** | `routes/organizations.py:124`, `dependencies.py:166,193,208` | **YES (HTTP 500)** | `PUT /organizations/me/config` accepts `"{NOT_VALID_JSON"`; every subsequent tenant request crashes with uncaught `JSONDecodeError` (`500`). |
| SEC-09 | **HIGH** | **Unsafe `pickle.load` deserialization** | `backend/app/main.py:62-64`, `backend/app/ml/__init__.py:47,60`, `backend/utils.py:22-25` | YES (source) | Legacy model loading uses Python `pickle.load` (arbitrary code execution if model files are replaced/tampered). |
| SEC-10 | **MEDIUM** | **Weak hardcoded JWT secret fallback** | `backend/app/core/config.py:26-29`, `backend/app.py:24` | YES (source) | Falls back to predictable string `"CHANGE_ME_IN_PRODUCTION_123456789"` (or `"your-super-secret-key"` in legacy `app.py`) if `SECRET_KEY` is unset. |
| SEC-11 | **MEDIUM** | **Legacy NULL-org tenant data leak** | `routes/transactions.py:242,289`, `routes/alerts.py:40` | YES (source) | Filters include `organization_id.is_(None)`, leaking unscoped legacy rows to every authenticated tenant. |
| SEC-12 | **MEDIUM** | **No brute-force protection / rate limiting / JWT revocation** | `routes/auth.py:86-149` | YES (source) | Unlimited login attempts; `POST /logout` does not invalidate issued JWTs. |
| SEC-13 | **MEDIUM** | **Non-cryptographic OTP generation & plaintext storage** | `routes/auth.py:52,61` | YES (source) | Uses `random.randint(0, 9)` (PRNG) and stores raw 6-digit string in `users.otp_secret`. |
| SEC-14 | **MEDIUM** | **DOM XSS sink & wildcard CORS in legacy code** | `frontend/alerts.html:52`, `backend/app.py:111-116` | YES (source) | `alerts.html` interpolates fields via `innerHTML`. Legacy `app.py` sets `allow_origins=["*"]` with `allow_credentials=True`. |
| SEC-15 | **MEDIUM** | **Outdated / broken pinned dependencies** | `backend/requirements.txt` | YES (manifest) | Pins `fastapi==0.104.1`, `requests==2.31.0`, `python-multipart==0.0.6`, `python-jose==3.3.0`, `passlib==1.7.4` (incompatible with `bcrypt>=4.1`), `scikit-learn==1.3.2`, invalid `imblearn==0.11.0`. |
| SEC-16 | **LOW** | **Unvalidated `webhook_url` (future SSRF risk)** | `routes/organizations.py:126` | YES (source) | Stores arbitrary URLs without scheme/private-IP validation (not currently fetched). |
| SEC-17 | **LOW** | **No security headers on FastAPI responses** | `backend/app/main.py` | YES (source) | Missing `X-Content-Type-Options`, `X-Frame-Options`, `CSP`, `HSTS`, `Referrer-Policy` headers on API responses (only listed in unused `next.config.js` and broken `vercel.json`). |
| SEC-18 | **LOW** | **Silent 72-byte password truncation in bcrypt helper** | `backend/app/core/security.py:16,24` | YES (source) | Truncates password bytes at 72 chars silently; no warning or pre-hash. |

## 3. Positive Security Controls Observed

- Password hashing uses direct `bcrypt` (`$2b$12$`, 60-char hashes) in `backend/app/core/security.py`.
- API keys are generated with `secrets.token_hex(20)` and stored as SHA-256 hashes (raw key returned once).
- SQL queries use SQLAlchemy ORM parameterized queries (no raw SQL concatenation / SQLi found).
- Modern React UI uses standard JSX escaping (no `dangerouslySetInnerHTML`).
- Modern FastAPI CORS rejects `http://evil.example.com`.
- `general_exception_handler` hides stack traces from HTTP 500 JSON responses (`{"error": "Internal server error"}`).

## 4. Security Score Justification (2.5 / 15)

Committed secrets, two complete authentication bypasses (including unauthenticated live API key minting), cross-tenant IDORs, cross-tenant idempotency leak, missing RBAC, and tenant JSON DoS represent **unacceptable critical exposure** for any financial or multi-tenant application.
