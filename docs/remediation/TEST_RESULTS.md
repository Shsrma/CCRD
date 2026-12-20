# Test results

Run on 20 December 2026 on Windows 11 with Python 3.12.10, unless noted.

## Automated tests

| Suite | Before | After |
|---|---|---|
| Backend, ML and scripts (pytest) | 51 passed, 8 failed | 325 passed, 2 skipped |
| The 2 skipped tests, on PostgreSQL 16 | none existed | 2 passed |
| Frontend (Vitest) | none existed | 22 passed |

Python coverage is 96% for `backend/app` and `ml` together. CI requires 85%.

The old tests were replaced, not extended, because several of them expected anonymous access and fixed
credentials.

## Static checks

| Check | Result |
|---|---|
| black, isort, flake8, mypy | Clean |
| TypeScript strict, ESLint, production build | Clean; one warning about bundle size |
| pip-audit, npm audit | No known vulnerabilities |

## Running system

| Check | Result |
|---|---|
| Attacks from the audit, sent to a live server | 25 of 25 blocked or handled correctly |
| Docker Compose with PostgreSQL | Built, became healthy, and rejected anonymous access |
| Browser (Edge): login, four simulations, model window, logout | Worked, no console errors |
| Migration of copies of the existing databases | See [DATABASE_MIGRATION_REPORT.md](DATABASE_MIGRATION_REPORT.md) |
| Training repeated on Windows and on Linux | Same PR-AUC, ROC-AUC and recommended thresholds |
| `RUN_PROJECT.sh` on a clean copy, in Git Bash | Installed, trained the model (same metrics), built the dashboard and started. Signup, login and scoring worked |
| `RUN_PROJECT.bat` on the same copy, without `.venv` and `.env` | Installed, built and started. The existing model was reused, so its training step did not run |

## Not tested

- The GitHub Actions workflows on GitHub, and the pre-commit hooks
- Other Python versions, macOS, and any cloud deployment
- Load, accessibility, and independent security testing

## Repeat the tests

```bash
(cd backend && python -m pytest --cov=app --cov=../ml)
(cd frontend && npm run typecheck && npm run lint && npm test && npm run build)
```

Set `TEST_POSTGRES_URL` to include the PostgreSQL tests. They create and delete their own database.
