# CCRD — Remaining Issues & Honest Limitations

**Date:** 20 December 2026

## Blocking / Owner Actions Before Final Sign-Off

1. **Historical exposed API keys (still present in Git history commit `232e072`):**
   - **Groq API key (`GROQ_API_KEY`, alert #1):** Revocation **confirmed by the owner** in Groq Console. GitHub secret scanning alert remains open until resolved as `revoked`.
   - **Google API key (`GOOGLE_API_KEY`, alert #2):** **Do NOT revoke yet** — may still be used by **Supportsphere** under project `supportsphere-ai-35f58`. Verify dependency before rotating or revoking.
   - Local `.env` (gitignored) contains neither key and uses a rotated 64-character `SECRET_KEY` that does not match history. Historical secrets have **not** been removed from Git history.
2. **Integrate `fix/ccrd-complete-remediation` (`80bd6f4`, `v-14`) into `main` and rescan:** Contains the `isort` fix in `backend/tests/test_postgres.py` (fixed locally; passed in Phase A), updated `codeql.yml` (`@v4`), logging regression test (`test_auth.py`), and deletion of `archive/unused_config/package*.json` (clears 65 Dependabot alerts after rescan on `main`).
3. **Decide whether to rewrite Git history.** Removing `.env` (`232e072`), `backend/fraud.db` (`d663147`), and `venv/` (`76d3f79`) from history requires `git-filter-repo` and a force-push (not performed). History cleanup never replaces key revocation.
4. **Replace placeholder `SECURITY.md` on `origin/main`.** Commit `497ba52` added GitHub's boilerplate security policy referencing fake versions (`5.1.x`, `5.0.x`, `4.0.x`).
5. **Decide on `audit_reports/` in the public repo.** Those files document the old vulnerabilities (no secret values found in text or `antigravity_audit.zip`).

## Cleanup Items (Local / Minor)

- Local ignored file `ml/artifacts/feature_names.json` (dated `23-11-2026`) is a leftover from the old model and can be deleted locally.
- Local `fraud.db` (gitignored): back up and run `python -m app.database.migrate` from `backend/` if reusing an older DB.
- `vite build` logs a non-fatal chunk-size warning (`610.16 kB` > `500 kB`).
- Starlette emits a deprecation warning about `httpx` vs `httpx2` in `TestClient`.

## Security Limitations (Non-Blocking for Demo)

- Rate limits are stored in memory per process (reset on restart; not shared across multiple workers; reverse proxies require forwarded IP configuration).
- Auth token is stored in `sessionStorage` (mitigated by strict CSP, but still readable if XSS occurred).
- No password reset, email verification, automatic API key expiry, or admin action audit log.
- Unhandled `500` responses bypass the HTTP middleware headers on some paths.
- TLS termination must be provided by a reverse proxy in production.

## Functional & ML Limitations

- **Synthetic data only.** Evaluation metrics (`PR-AUC 0.6541`, `ROC-AUC 0.9383`, `F1 0.6196` at threshold `0.40`; `41.26%` of fraud missed at default tenant thresholds `0.30/0.70`, `80%` of `evasive` fraud missed) do **not** reflect real-world payment fraud performance.
- Fixed approximate FX rates (`static-approx-1`), no drift monitoring, no feedback loop from analyst alert dispositions.
- Webhooks are validated and stored but **not delivered** yet (DNS-rebinding IP re-check needed before adding delivery).
- No UI screens for org settings, member management, or TOTP setup (API endpoints exist).
- Monetary amounts are stored as `Float` rather than fixed-precision `Decimal` / `Numeric`.
- Caller-supplied velocity/failure counts are trusted as sent.
- `tune()` uses `StratifiedKFold(shuffle=True)` on the temporal dev split (mitigated because `test` is a strict temporal hold-out and `TimeSeriesSplit` CV is also reported).

## Verification Gaps in This Environment

- `test_postgres.py` (2 tests) **skipped** locally due to absence of `TEST_POSTGRES_URL`. When configured in CI, the fixture connects to the configured server and creates/drops a uniquely named temporary database (`ccrd_test_<random hex>`).
- Live GitHub CodeQL scan is stale (April 12, 2026) and Default-vs-Advanced CodeQL setup should be checked on GitHub.
- `snyk_code_scan` (not authenticated) and `actionlint` (not installed) were not run.
