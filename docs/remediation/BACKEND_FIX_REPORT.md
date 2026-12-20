# Backend fix report

Security changes are in [SECURITY_FIX_REPORT.md](SECURITY_FIX_REPORT.md).

| ID | Problem | Fix |
|---|---|---|
| DEF-016 | `/transactions/history` was captured by the `/{id}` route and always failed | Routes reordered. The endpoint works and is marked deprecated |
| DEF-017 | Settings were lost on restart and had no effect | Stored in the database. The fraud threshold is the default for new organizations |
| DEF-018 | Alert routes contained unreachable code and accepted any status | Rewritten; only defined statuses are accepted |
| DEF-021 | Error replies had several shapes | One format: `detail`, `code` and, for invalid input, `errors` |
| DEF-022 | Model status was reported as working without a model | `/health` and `/model/info` report the real state; metrics are empty without a model |
| ML-01 | Amounts in all currencies were treated as dollars | Rules and model use USD equivalents |
| | `rules_config` was stored but ignored | Applied to every score |
| | One strong rule alone declined a customer | It now asks for a review; a decline needs a second signal |
| | Totals on the dashboard came from one page of results | New `/analytics/summary` counts every transaction |
| | Transaction, decision and alert were saved separately | Saved in one database transaction. Simultaneous duplicates return the first decision |
| DEF-011 | Duplicate prototype backend | Moved to `archive/` |

## Decision for existing clients

`/transactions/predict` returns 410. It expected anonymous PCA features and a model file that was
never in the repository, so it could not give a valid answer.

## Not done

Webhook addresses are stored and validated, but nothing is sent to them.
