# CCRD — Remaining Issues & Honest Limitations

**Date:** 20 December 2026

## Blocking / Owner Actions Before Final Sign-Off

1. **Confirm revocation of exposed API keys.** Commit `232e072` (in public Git history) contains `GROQ_API_KEY`, `GOOGLE_API_KEY`, and an old `SECRET_KEY`. Local `.env` is already rotated (`SECRET_KEY` differs from history; Groq/Google keys absent locally), **but revocation of Groq and Google keys must be confirmed by the owner**. See `docs/SECRET_ROTATION.md`.
2. **Fix `isort` import order in `backend/tests/test_postgres.py`.** Independent verification found `from conftest import fraud_tx` is placed in the third-party group instead of first-party. This contradicts the prior `TEST_RESULTS.md` and will fail the `isort --check-only` CI job on GitHub Actions.
3. **Decide whether to rewrite Git history.** Removing `.env`, `backend/fraud.db`, and `venv/` from history requires `git-filter-repo` and a force-push (not performed). History cleanup never replaces key revocation.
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

- `test_postgres.py` (2 tests) skipped due to absence of `TEST_POSTGRES_URL`.
- `pip-audit`, `npm audit`, and Docker Compose build not re-run in this sandbox session.
- GitHub PR list, branch protection, default branch setting, and live GitHub Actions status could not be checked (`github-mcp-server` timed out; sandbox has no network access to `github.com`).
