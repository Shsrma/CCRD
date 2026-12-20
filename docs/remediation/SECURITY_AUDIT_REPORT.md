# CCRD — Independent Security Audit Report

**Date:** 20 December 2026  
**Scope:** Current branch `fix/ccrd-complete-remediation` (`4a433d8`), `origin/main` (`cf32ec4`), local `main` (`497ba52`), and Git history.  
**Handling note:** Zero secret values, tokens, passwords, or keys are printed in this report.

## 1. Secrets & Git History

- **Historical exposure (CRITICAL — still in Git history):**
  - Commit `232e072` (`v4`) committed `.env` containing `GOOGLE_API_KEY`, `GROQ_API_KEY`, and `SECRET_KEY`.
  - Commit `d663147` (`Prototype version 1.0`) committed `backend/fraud.db`.
  - Commit `76d3f79` (`v3`) committed `venv/` (including certifi PEM bundles).
  - Commit `9ccbdd4` (`V-10`) removed `.env`, `backend/fraud.db`, and `venv/` from the working tree (merged via PR #1 `02e12ab`).
- **Current tree verification:**
  - `origin/main` (`cf32ec4`): **0** `.env`, `fraud.db`, `venv/`, `.pem`, or `.key` files tracked.
  - Local `main` (`497ba52`): **0** `.env`, `fraud.db`, `venv/`, `.pem`, or `.key` files tracked (PR #1 already removed them).
  - Regex scan across all tracked files on `HEAD` for Groq (`gsk_`), Google (`AIza`), OpenAI (`sk-`), AWS (`AKIA`), GitHub PAT (`gh*_`), private key headers, Slack tokens, and JWT literals: **0 hits**.
  - Exact match check of historical `232e072:.env` values (length >= 12) across all tracked files on `HEAD`: **0 hits**.
  - `audit_reports/antigravity_audit.zip` scan for the same patterns and historical values: **0 hits**.
- **Local `.env` (gitignored, not tracked):**
  - `GOOGLE_API_KEY`: not present.
  - `GROQ_API_KEY`: not present.
  - `SECRET_KEY`: present, 64 characters, **does not match** historical `232e072:.env` value (`matches_history_value=False`).
- **Rotation status:**
  - Local `SECRET_KEY` is rotated (64 characters, does not match history).
  - **Groq API key (alert #1):** Revocation **confirmed by the owner** in Groq Console. GitHub secret scanning alert remains open until resolved as `revoked`.
  - **Google API key (alert #2):** **Do NOT revoke yet** — may still be used by **Supportsphere** under project `supportsphere-ai-35f58`. Verify dependency before rotating or revoking.
  - Historical secrets have **not** been removed from Git history (no history rewrite, no force push).

## 2. Authentication & Authorization

Inspected `backend/app/core/config.py`, `backend/app/core/security.py`, `backend/app/core/permissions.py`, `backend/app/core/rate_limit.py`, `backend/app/api/dependencies.py`, and `backend/app/api/routes/auth.py`:

- **JWT validation:** `jwt.decode` enforces `algorithms=[settings.algorithm]` (default `HS256`; no `none` algorithm bypass) and `options={"require": ["exp", "sub"]}`. Default lifetime is 30 minutes.
- **Session revocation:** `token_version` checked on every request against the fresh DB user row; incremented on logout and admin role/status changes.
- **Password hashing:** `bcrypt` via `bcrypt.hashpw` / `bcrypt.checkpw`, with explicit 72-byte upper limit. Unknown usernames run `burn_password_check()` to reduce username-enumeration timing differences and return the exact same 401 message as wrong passwords.
- **Secret configuration:** `SECRET_KEY` has no default; values shorter than 32 characters or containing placeholder fragments prevent startup. Production mode rejects `DEBUG=true`, `DEMO_MODE=true`, and wildcard CORS (`*`).
- **Two-factor login (TOTP):** RFC 6238 HMAC-SHA1 (standard for authenticator apps), secret encrypted at rest using Fernet derived from `SECRET_KEY`, replay-protected via `otp_last_step`, rate-limited on enable/disable.
- **Rate limiting:** In-process sliding window on login (per IP and per IP+username), signup (per IP), and MFA verification (per user), returning `429` with `Retry-After`.
- **RBAC:** Single permission table (`ROLE_PERMISSIONS`) in `app/core/permissions.py`. Self-signup always creates a new organization with role `tenant_admin` (cannot choose role or join an existing org). Member management only allows `TenantRole` (cannot assign `superadmin`). Superadmins are created via CLI only (`scripts/create_superadmin.py`).
- **API keys:** Generated with `secrets.token_hex(20)` (160 bits), displayed once, stored only as SHA-256 hash (`hashed_key`), scoped to organization with `API_SERVICE` permissions (`org:read`, `transaction:score`, `transaction:read` only). Invalid API key next to a valid Bearer token fails closed with `401`.
- **Static dangerous-pattern scan (`backend/app`):** Zero hits for `eval(`, `exec(`, `pickle.load`, `yaml.load`, `shell=True`, `hashlib.md5`, or raw SQL f-string interpolation (`execute(f` / `text(f`). Only `hashlib.sha1` hit is RFC 6238 TOTP HMAC in `security.py:125`.

## 3. Multi-Tenancy & Data Isolation

Inspected `backend/app/models/__init__.py`, `backend/app/api/routes/*.py`, `backend/app/services/scoring.py`, and `backend/migrations/versions/0002_tenant_isolation.py`:

- `organization_id` is `NOT NULL` on `transactions`, `fraud_predictions`, and `alerts`.
- Migration `0002` assigns legacy NULL-owner rows to creator/parent organization or an inactive quarantine organization (`quarantine-unowned-records`), disables the published demo user (`fraud_analyst`) and published demo API key hash, normalizes roles/alert statuses/thresholds, and clears legacy plaintext `otp_secret` values.
- All tenant queries filter explicitly by `organization_id == context.tenant_id`. Cross-tenant lookups return `404` (not `403`) to prevent ID probing.
- Transaction references use composite unique constraint `uq_transactions_org_reference (organization_id, transaction_reference)`. Reusing a reference with different payload fields returns `409 Conflict`.
- `X-Organization-Id` header returns `403` for non-superadmins attempting to access another org, is ignored for API keys, and requires explicit selection for superadmins.
- Disabled organizations lock out both users (`403`) and API keys (`401`).

## 4. Other Controls

- **Error handling:** `RequestValidationError` strips submitted input values so passwords are never echoed. Unexpected `500` errors log stack trace server-side and return generic JSON.
- **Security headers:** `X-Content-Type-Options`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, `Content-Security-Policy` (stricter `_APP_CSP` for app, `_DOCS_CSP` for `/docs` and `/redoc`), `Cache-Control: no-store` on `/api/`, and `Strict-Transport-Security` in production.
- **Webhook validation:** `validate_webhook_url` enforces `https`, port 443/8443, no embedded credentials, no private/numeric/internal hosts. (Webhooks are not delivered yet; DNS-rebinding check on connect is documented as required if delivery is added.)
- **ML artifact safety:** `ml/artifact_store.py` checks metadata schema version, `INPUT_FEATURES`, `FX_TABLE_VERSION`, `sklearn` minor version, and SHA-256 digest **before** calling `joblib.load`.
- **Frontend token handling:** Stored in `sessionStorage`, cleared on logout and on matching 401. Zero hits for `dangerouslySetInnerHTML`, `innerHTML`, `localStorage`, or `eval(`.
- **Docker:** Multi-stage build, non-root `ccrd` user (uid 1000), `docker-compose.yml` binds to `127.0.0.1` only, refuses to start without `DB_PASSWORD` and `SECRET_KEY`.

## 5. Security Notes & Non-Blocking Limitations

- **Groq alert #1:** Owner-confirmed revoked in Groq Console; still open on GitHub pending `revoked` resolution.
- **Google alert #2:** Still open; may belong to **Supportsphere** (`supportsphere-ai-35f58`). Do not revoke without verifying dependency.
- **In-process rate limiting:** Resets on restart and is per worker; behind a reverse proxy, forwarded client IP handling would be needed.
- **Browser token storage:** `sessionStorage` is readable by injected JS if XSS ever occurred (mitigated by strict CSP).
- **Generic `SECURITY.md` on `origin/main`:** Commit `497ba52` contains GitHub boilerplate with fake version numbers (`5.1.x`, `5.0.x`, `4.0.x`).
- **Public `audit_reports/`:** Describes historical vulnerabilities in a public repository (owner decision whether to keep).
- **No password reset, email verification, API key expiry, or admin audit log.**
- **Unhandled 500 responses** from Starlette's outer error middleware may omit custom middleware security headers.
