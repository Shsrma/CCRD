# Database migration report

Alembic now manages the schema. Previously tables were created at startup and never changed.

| Revision | Content |
|---|---|
| `0001` | The seven tables that earlier versions created |
| `0002` | Mandatory owner on transactions, predictions and alerts; references unique per organization; valid roles, statuses and thresholds enforced; token revocation, two-factor and settings columns |

## What the migration does to existing data

Nothing is deleted.

- A SQLite file is copied before any change. **PostgreSQL is not backed up; use `pg_dump` first.**
- Records without an owner are assigned through the user who created them. The rest go to an inactive
  quarantine organization.
- Invalid roles, alert statuses and threshold pairs are replaced by safe values.
- The published demo user and demo API key are disabled, and old plain-text TOTP secrets are cleared.

## Use

```bash
cd backend && python -m app.database.migrate
```

The API creates an empty SQLite database by itself. With an outdated database it refuses to start and
names this command. It never migrates existing data on its own, except in the Docker image, whose
start command runs the migration.

## Tested

| Case | Result |
|---|---|
| Copy of the project's root `fraud.db` | Migrated. 23 transactions, 11 alerts and 23 predictions kept |
| Copy of `backend/fraud.db`, the older three-table prototype | Refused and left unchanged, as intended |
| New SQLite and new PostgreSQL 16 databases | Created; models and migrations match |
| Old data on SQLite and PostgreSQL | Repaired as described |
| Downgrade to `0001` and upgrade again | Works on both, for the schema. Repaired values are not restored |

The two original files were not modified; their checksums are the same as before the work.

**To do:** the root `fraud.db` must be migrated before the API can use it.
