# CCRD remediation plan

Branch `fix/ccrd-complete-remediation`, from `main` at `ee6d27f`. Input: the independent
Antigravity audit (score 44/100).

## Baseline, reproduced before any change

| Check | Result |
|---|---|
| Backend + ML pytest (fresh Python 3.12 venv) | 8 failed, 51 passed. Same 8 failures as the audit |
| flake8 critical (`E9,F63,F7,F82`) | 2 × F821 |
| black | 31 files would be reformatted |
| $2,200 laptop, $150 average, trusted device | 0.9997 DECLINE |
| ¥5,000 groceries (about $33) | 1.0000 DECLINE |
| ₹2,500 groceries (about $30) | 1.0000 DECLINE |

Found in addition to the audit:

- Emoji in log messages crash any process whose stdout is cp1252 (default Windows pipes), pytest included.
- `rules_config` was stored per tenant but never applied to scoring.
- The rules engine also compared raw foreign-currency amounts to dollar limits, so fixing only the
  ML features would not have fixed the JPY case.
- Any single HIGH rule forced a DECLINE, so every purchase of 5,000 units or more was declined.
- The API imported `matplotlib` at startup, only for the dead legacy ML package.
- FastAPI's default 422 body echoes the submitted input, including passwords.

## Defect verification

| ID | Verified | Batch |
|---|---|---|
| DEF-001 committed `.env` | Yes, tracked | 1 |
| DEF-002/003 auth bypasses | Yes | 1 |
| DEF-004 alert IDOR | Yes | 1 |
| DEF-005 idempotency leak | Yes, plus a global UNIQUE constraint | 1 |
| DEF-006 config JSON DoS | Yes | 1 |
| DEF-010 demo credentials | Yes | 1 |
| DEF-009 migrations, two databases | Yes | 2 |
| DEF-016/017/018/021/022 backend | Yes | 2 |
| ML-01 to ML-05, separable data | Yes | 3 |
| DEF-013/014/015 frontend | Yes | 4 |
| DEF-011/012 duplicates, Docker, Vercel | Yes | 5, 6 |

The brief lists `ml/train_product_model.py`; the actual file is `ml/training/train_product_model.py`.

## Batches

1. Security and tenant isolation
2. Backend correctness and database integrity
3. ML features, data, validation
4. Frontend authentication and integration
5. Tests, CI, dependencies
6. Packaging, cleanup, documentation

## Decisions that change behaviour

| Decision | Reason |
|---|---|
| Public signup creates a *new* organization with the user as its `tenant_admin`; it can never join an existing one | Keeps signup useful without letting anyone into another tenant |
| Superadmin selects a tenant with `X-Organization-Id`; no query is ever unscoped | One isolation rule with no exceptions |
| Cross-tenant lookups return 404, not 403 | 403 confirms that the record exists |
| Reusing a transaction reference with a different payload returns 409 | Returning the old decision for a new payload is unsafe |
| Legacy `/predict` returns 410 | Its model never existed, so it always returned 503 |
| Rows with no organization are moved to an inactive quarantine tenant | They were visible to everyone; assigning them to a real tenant would be a guess |
| Model artifacts are built locally, not committed | Pickle-based and version-bound; training is seeded |

## Out of bounds

No push, no deployment, no history rewrite, no change to the developer's existing database files.
Migrations are tested on copies.
