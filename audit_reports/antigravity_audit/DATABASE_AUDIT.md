# CCRD – Database Audit

## 1. Two Divergent SQLite Databases Found

| Database File | Git Tracked? | Size | Tables | Rows | Schema Generation |
|---|---|---:|---|---|---|
| `fraud.db` (repo root) | NO (ignored) | `151,552` B | **7 tables** (`organizations`, `tenant_configs`, `api_keys`, `users`, `transactions`, `fraud_predictions`, `alerts`) | 1 org, 1 config, 1 API key, 1 user, **23 tx**, **23 predictions**, **11 alerts** | Current B2B ORM (`backend/app/models/__init__.py`) + `scripts/seed_demo_data.py` |
| `backend/fraud.db` | **YES** (commit `d663147`) | `32,768` B | **3 tables** (`transactions`, `alerts`, `users`) | **0 rows in every table** | Legacy ORM (`backend/models.py`) |

## 2. Root `fraud.db` Contents (Read-Only Inspection)

- **`organizations` (1 row):** `(1, 'Global Merchant Corp', 'default', 'enterprise', active=1)`.
- **`tenant_configs` (1 row):** `(1, org_id=1, low=0.3, high=0.7, rules_config='{}')`.
- **`api_keys` (1 row):** `(1, org_id=1, 'Stripe Ingestion Production Key', prefix='ccrd_live_demo', active=1)` — matches hardcoded demo key in `scripts/seed_demo_data.py:72`!
- **`users` (1 row):** `(1, 'fraud_analyst', role='analyst', active=1)` — password hardcoded in `scripts/seed_demo_data.py:61`.
- **`transactions` (23 rows):** All scored (`model_version='1.0.0'`): `12 APPROVE`, `10 DECLINE`, `1 REVIEW`.
- **`fraud_predictions` (23 rows):** 1:1 immutable audit records matching `transactions`.
- **`alerts` (11 rows):** `9 investigating HIGH`, `1 investigating MEDIUM`, `1 pending HIGH`.

## 3. Critical Schema & Migration Findings

1. **Incompatible `backend/fraud.db` Crash:**
   Running the app from `backend/` (per `README.md`) resolves `sqlite:///./fraud.db` to the committed legacy `backend/fraud.db`. SQLAlchemy `Base.metadata.create_all()` creates the 4 missing tables *without altering the 3 existing tables*. Verified against a scratch copy:
   - `transactions`: `OperationalError: no such column: transactions.transaction_reference`
   - `alerts`: `OperationalError: no such column: alerts.transaction_reference`
   - `users`: `OperationalError: no such column: users.email`
   *(Note: Starting Uvicorn from `backend/` during our audit mutated the tracked `backend/fraud.db` on disk; we immediately restored it byte-for-byte from `HEAD`.)*
2. **No Alembic Migrations:** `alembic` is in `backend/requirements.txt` but no `alembic.ini` or migration scripts exist.
3. **Missing DB-Level Constraints & Validation:**
   - `transactions.transaction_reference` is globally `UNIQUE` across ALL tenants (`models/__init__.py:107`), rather than composite `UNIQUE(organization_id, transaction_reference)`. Combined with the unscoped idempotency query, this causes cross-tenant collisions & leaks!
   - `tenant_configs.low_threshold` / `high_threshold` lack DB `CHECK (low_threshold < high_threshold)`.
   - `tenant_configs.rules_config` is stored as unvalidated `Text` (invalid JSON triggers HTTP 500 on every request for that tenant!).
   - `alerts.alert_status` lacks enum/CHECK constraint (`"ARBITRARY_BOGUS_STATUS"` was persisted via `PUT /alerts/{id}`).
   - `users.otp_secret` stores plaintext 6-digit codes generated with `random.randint`.
   - `created_at` / `updated_at` use deprecated `datetime.utcnow()` (timezone-naive).
4. **PostgreSQL Configured Only on Paper:** `docker-compose.yml` defines PostgreSQL 16, but no PostgreSQL driver (`psycopg2-binary` or `psycopg`) is listed in `backend/requirements.txt`!
