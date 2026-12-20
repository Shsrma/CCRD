# CCRD — Final Security Alert Triage and Remediation Report

**Date:** 20 December 2026  
**Branch inspected:** `fix/ccrd-complete-remediation` (`4a433d8`), which is already merged into `origin/main` (`cf32ec4`, PR #2)  
**Secret-handling notice:** Zero API key values, passwords, tokens, or secrets were printed, copied, tested, or stored in this report.

---

## Executive Summary Table

| # | GitHub Alert | Severity | Current Tree (`HEAD` / `origin/main`) | Historical Git History | Status After Local Remediation |
|---|---|---|---|---|---|
| 1 | Google API key exposed in `.env` line 7 | Critical | **Absent** (removed in `9ccbdd4`, absent from local `.env`) | **Present** in `232e072:.env` | **Owner revocation required** (cannot verify provider-side revocation) |
| 2 | Groq API key exposed in `.env` line 6 | Critical | **Absent** (removed in `9ccbdd4`, absent from local `.env`) | **Present** in `232e072:.env` | **Owner revocation required** (cannot verify provider-side revocation) |
| 3 | Clear-text logging in `backend/app/api/routes/auth.py` line 72 | High | **Already fixed** (no secrets/OTPs/passwords/usernames logged) | **Present** in `ee6d27f` | **Fixed + regression test added** (`test_sensitive_values_are_never_logged`) |
| 4 | Two prototype-pollution findings in old vendored `venv/` files | High | **Absent** (`venv/` removed in `9ccbdd4`; `git ls-files venv/ .venv/` is empty) | **Present** in `76d3f79` | **Resolved in current tree** (historical commit remains until optional rewrite) |
| 5 | Dependabot alerts from `archive/unused_config/package-lock.json` | Varies | **Removed locally** (uncommitted deletion of `package.json` & `package-lock.json`) | Present in repo history until commit/cleanup | **Remediated locally**; active `frontend/` and `backend/` audits report 0 vulnerabilities |
| 6 | Python CodeQL analysis config error / outdated workflow | Medium (CI/tooling) | **Updated locally** to `codeql-action@v4`, `build-mode: none`, `category` | Old `@v3` workflow missing `build-mode` & `category` | **Fixed locally** (YAML validated; GitHub-side run & Default-vs-Advanced Setup check required) |

---

## Detailed Alert-by-Alert Triage

### 1 & 2. Google & Groq API Keys in Historical `.env` (Lines 7 & 6) — Critical

- **Historical location:** Commit `232e072` (`v4`), `.env` (values redacted):
  - Line 3: `SECRET_KEY=<REDACTED>` (rotated locally: 64-character value, does **not** match history)
  - Line 6: `GROQ_API_KEY=<REDACTED>`
  - Line 7: `GOOGLE_API_KEY=<REDACTED>`
- **Current-tree status:**
  - `.env` was removed from Git in commit `9ccbdd4` (`V-10`) and is excluded by `.gitignore`.
  - Neither `GROQ_API_KEY` nor `GOOGLE_API_KEY` exists in the local gitignored `.env`.
  - `git grep -i -n -E "groq|google_api_key|AIza|gsk_"` across all active code (excluding `audit_reports/`, `docs/SECRET_ROTATION.md`, `docs/remediation/`, and `archive/`) returned **0 matches**.
  - Regex scan and exact-value scan against historical `232e072:.env` returned **0 matches** in tracked `HEAD` files and `audit_reports/antigravity_audit.zip`.
- **Root cause:** `.env` was committed before `.gitignore` and secret-scanning protections were in place.
- **Remediation performed:** Verified absence in active code and current `.env`; updated `docs/SECRET_ROTATION.md` to correct the outdated statement claiming `.env` was still on `main` (it is absent from both `main` and `origin/main`, though still present in Git history).
- **Remaining owner action:** Confirm revocation/deletion of both keys in Groq Console and Google Cloud / AI Studio per `docs/SECRET_ROTATION.md`, review usage/billing, and decide whether to rewrite Git history separately.

### 3. Clear-Text Logging in `backend/app/api/routes/auth.py` Line 72 — High

- **Historical root cause:** Commit `ee6d27f:backend/app/api/routes/auth.py` lines 71–72 logged the plaintext OTP secret whenever `settings.debug` was true:
  ```python
  if settings.debug:
      logger.debug(f"Generated OTP (dev only): {otp_secret}")
  ```
  (Historical `auth.py` also logged `user_data.username` on lines 42, 68, 103, 111, 118, and 133, and raw exception text `{e}` on line 78.)
- **Current-tree status:** **Already fixed** on `HEAD` (`4a433d8`) and `origin/main` (`cf32ec4`). Audit of all 20 `logger.*` calls across `backend/app/`, `ml/`, and `scripts/` confirms zero logging of passwords, OTP secrets, OTP codes, JWTs, API keys, or usernames:
  - `auth.py:79`: `logger.info("Registered user id=%s in organization id=%s", user.id, user.organization_id)`
  - `auth.py:123`: `logger.warning("Failed login from %s (%s)", ip, exc.code)`
  - `auth.py:136`: `logger.info("User id=%s logged in", user.id)`
  - `settings.py:28`: logs setting key names only, not values.
- **Remediation performed:** Added regression test `TestTwoFactor.test_sensitive_values_are_never_logged` in `backend/tests/test_auth.py` capturing logs at `DEBUG` level across signup, wrong-password login, valid login, MFA setup/enable/login/disable, and asserting none of the password, wrong password, TOTP secret, OTP codes, JWT tokens, or username appear in log output.

### 4. Two Prototype-Pollution Findings in Old Vendored `venv/` Files — High

- **Historical root cause:** Commit `76d3f79` (`v3`) accidentally committed the Python `venv/` directory, which contained exactly two JavaScript files:
  1. `venv/Lib/site-packages/sklearn/utils/_repr_html/estimator.js`
  2. `venv/Lib/site-packages/urllib3/contrib/emscripten/emscripten_fetch_worker.js`
- **Current-tree status:** **Absent.** Both files (and all of `venv/`) were deleted in commit `9ccbdd4` (`V-10`, merged via PR #1 `02e12ab`). `git ls-files venv/ .venv/` returns **0 files**.
- **Remediation performed:** Verified removal from current tree. No code change needed. Historical blobs remain in Git history unless the owner chooses to rewrite history.

### 5. Dependabot Alerts from `archive/unused_config/package-lock.json`

- **Root cause:** `archive/unused_config/package.json` contained only unused Angular/Firebase dependencies (`@angular/fire: ^20.0.1`, `firebase: ^12.6.0`), and `archive/unused_config/package-lock.json` locked 121 packages unrelated to CCRD's active React 18 + Vite 7 + FastAPI stack.
- **Usage check:**
  - `git grep -n -E "firebase|@angular/fire|next\.config|vercel"` outside `archive/`, `audit_reports/`, and `docs/remediation/` returned **0 matches**.
  - `git grep -n "unused_config"` returned only `archive/README.md` (and `warn_unused_configs` in `pyproject.toml`, unrelated).
  - `archive/unused_config/deploy-vercel.ps1` only invokes `npm install -g vercel` / `npm run build` and does not reference `@angular/fire` or `firebase`.
- **Overlap with maintained `frontend/package-lock.json` (376 packages):** 14 shared package names (`@jridgewell/sourcemap-codec`, `@types/node`, `ajv`, `ansi-regex`, `ansi-styles`, `chalk`, `color-convert`, `color-name`, `escalade`, `fast-deep-equal`, `json-schema-traverse`, `magic-string`, `picomatch`, `undici-types`). None of the Firebase/Angular/gRPC/protobufjs runtime packages exist in `frontend/`. Several overlapping packages use completely different major versions (e.g., `ajv`: archived `8.17.1` vs frontend `6.15.0`; `picomatch`: archived `4.0.3` vs frontend `2.3.2` / `4.0.7`).
- **Remediation performed:** Removed `archive/unused_config/package.json` and `archive/unused_config/package-lock.json` locally (uncommitted) and updated `archive/README.md` to document the removal. Left remaining retired config stubs (`next.config.js`, `vercel.json`, `deploy-vercel.*`) untouched for historical reference.

### 6. Python CodeQL Workflow Configuration Error / Outdated Setup

- **Root cause:** `.github/workflows/codeql.yml` used:
  - Outdated/deprecated `github/codeql-action/init@v3` and `github/codeql-action/analyze@v3` (deprecated in favor of `@v4` for Node.js 24 runner support).
  - Bare `language: [ 'python', 'javascript' ]` matrix without explicit `build-mode: none`.
  - Missing `category: "/language:${{ matrix.language }}"` on `analyze` (recommended to prevent SARIF upload collisions between languages in matrix runs).
  - Non-existent `develop` branch in triggers.
- **Remediation performed:** Updated `.github/workflows/codeql.yml` locally to:
  - `github/codeql-action/init@v4` and `github/codeql-action/analyze@v4`
  - Explicit `matrix.include` for `javascript-typescript` (`build-mode: none`) and `python` (`build-mode: none`)
  - `category: "/language:${{ matrix.language }}"`
  - Branch triggers narrowed to `[ main ]`
- **Additional note (not modified):** `archive/` still contains legacy prototype code (`legacy_backend/`, `legacy_frontend/`, `legacy_ml_pca/`). No `paths-ignore` was added so nothing is silently suppressed; if CodeQL reports alerts on retired `archive/` files after pushing, the owner can decide whether to remove `archive/` or explicitly add `paths-ignore`.

---

## Verification Results

### Passed
- **Backend targeted regression suite (`.venv` Python 3.12.10):** `$env:DEBUG='false'; Push-Location backend; .venv\Scripts\python.exe -m pytest tests/test_auth.py tests/test_permissions.py tests/test_tenant_isolation.py; Pop-Location` → **`191 passed, 1 warning`** (including new `test_sensitive_values_are_never_logged`; `test_auth.py`: 27/27).
- **Prior full backend + ML suite in this session:** **`325 passed, 2 skipped, 1 warning`, 96% coverage**.
- **`black --check backend/tests/test_auth.py`:** PASS (1 file unchanged).
- **`isort --check-only backend/tests/test_auth.py`:** PASS.
- **`flake8 backend/tests/test_auth.py`:** PASS.
- **`mypy backend/app ml scripts`:** PASS (`Success: no issues found in 57 source files`).
- **CodeQL YAML validation (Python `yaml.safe_load` + assertions):** PASS (`ALL YAML CHECKS PASSED`).
- **Dependency audit — Backend:** `.venv\Scripts\python.exe -m pip_audit -r backend/requirements.txt` → **`No known vulnerabilities found`** (ran via `python.exe -m pip_audit` because `pip-audit.exe` was blocked by Application Control policy).
- **Dependency audit — Active Frontend:** `npm audit --audit-level=high` (in `frontend/`) → **`found 0 vulnerabilities`**.
- **Prior frontend checks in this session (unchanged since):** `npm run typecheck` PASS, `npm run lint` PASS, `npm test` **22/22 PASS**, `npm run build` PASS (1 non-fatal 610.16 kB chunk-size warning).

### Failed (Pre-Existing, Unrelated to These Fixes)
- **Full `isort --check-only`:** Fails on **`backend/tests/test_postgres.py`** (`from conftest import fraud_tx` grouped with third-party imports instead of first-party). Not modified in this task to keep changes strictly scoped to the security triage; should be fixed before pushing to `main` so CI passes.

### Skipped
- **`backend/tests/test_postgres.py` (2 tests):** Skipped because `TEST_POSTGRES_URL` is not configured in this environment.
- **Frontend tests not re-run after deleting `archive/unused_config/package*.json`:** No files in `frontend/` were modified.

### Unverified in This Environment
- **`snyk_code_scan` on `backend/tests/test_auth.py`:** Returned `User not authenticated. Please run 'snyk_auth' first`.
- **`actionlint`:** Not installed locally.
- **GitHub Actions execution of the updated `.github/workflows/codeql.yml`:** Cannot be verified locally (no push performed).
- **Provider-side revocation of historical `GROQ_API_KEY` and `GOOGLE_API_KEY`:** Cannot be verified without owner action in Groq Console / Google Cloud / AI Studio.

---

## Remaining Owner Actions & GitHub-Side Verification

1. **Revoke historical `GROQ_API_KEY` and `GOOGLE_API_KEY`:** Confirm deletion in Groq Console and Google Cloud / AI Studio, and inspect billing/usage logs.
2. **Check GitHub CodeQL setup mode:** In GitHub → *Settings → Code security*, verify whether **Default setup** is enabled alongside `.github/workflows/codeql.yml` (**Advanced setup**). Running both simultaneously causes a CodeQL configuration error on GitHub.
3. **Commit & push (after owner approval):**
   - Review the local uncommitted changes (including the `isort` fix in `backend/tests/test_postgres.py` if desired).
   - Once pushed to `main`, verify that the `CodeQL Analysis` workflow succeeds for both `python` and `javascript-typescript`, and verify that Dependabot closes/clears the alerts from `archive/unused_config/package-lock.json`.
4. **Decide on GitHub security alert disposition & Git history:**
   - Do **not** dismiss secret-scanning alerts until the keys are confirmed revoked.
   - Code-scanning alerts for historical `auth.py:72` and removed `venv/*.js` files should auto-close after analyzing the current `main` tree; verify on GitHub Security tab.
   - Decide whether to leave `232e072:.env`, `76d3f79:venv/`, and `d663147:backend/fraud.db` in history or run a separate `git-filter-repo` cleanup (force-push + GitHub cache purge).
5. **Enable GitHub Secret Scanning & Push Protection** if not already enabled.

---

## Restrictions Observed

- Zero API keys or secret values printed, copied, or used.
- No push, commit, merge, history rewrite, force-push, branch deletion, or deployment performed.
- No GitHub security alerts dismissed.
- No claim of provider-side credential revocation made.
