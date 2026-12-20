# Security fix report

Batch 1 of the remediation: credentials, authentication, authorization, tenant isolation and API
keys.

**Result:** every security defect confirmed from the audit is fixed and covered by an automated test.
The same attacks were also replayed over HTTP against a running server with a new database: 25 of 25
checks passed. This was a targeted check, not an independent penetration test.

**Still open, for the repository owner:** the Groq and Google API keys are in the public Git history
and must be revoked. See [SECRET_ROTATION.md](../SECRET_ROTATION.md).

## Defects

| ID | Problem | Fix | Tests (`backend/tests`) |
|---|---|---|---|
| DEF-001 | `.env` with live keys was committed | Removed from Git, with the databases and `venv/`. `SECRET_KEY` has no default, and short or placeholder values stop the API from starting | `test_database.py` |
| DEF-002, DEF-003 | Requests without credentials were treated as a default organization | Every data endpoint requires a token or API key, otherwise 401. There is no fallback identity | `test_permissions.py` |
| DEF-004 | Any caller could read or change any alert by its ID | Every query is limited to the caller's organization. Records of others give 404, so IDs cannot be probed | `test_tenant_isolation.py` |
| DEF-005 | Reusing another tenant's transaction reference returned that tenant's decision | References are unique per organization. Reusing one for different data gives 409 | `test_tenant_isolation.py`, `test_api.py` |
| DEF-006 | Malformed rule configuration made all scoring fail for the tenant | Validated when saved (422). A corrupt stored row falls back to default rules | `test_api.py` |
| DEF-010 | Seed script had a fixed password and API key | Random credentials, printed once. Refuses to run unless `DEMO_MODE=true` | `test_scripts.py` |
| DEF-017 | Any caller could change global settings | Superadmin only, and saved in the database | `test_permissions.py` |

## Controls now in place

**Authentication.** Passwords use bcrypt. Tokens are signed, expire after 30 minutes and are revoked
by logout. TOTP two-factor login is optional. Five failed logins per user and address in five minutes
lead to 429. Unknown users and wrong passwords give the same answer.

**Authorization.** One table in `app/core/permissions.py` defines what each role may do:

| | viewer | analyst | tenant_admin | superadmin | API key |
|---|---|---|---|---|---|
| Read transactions and analytics | yes | yes | yes | yes | yes |
| Score transactions | | yes | yes | yes | yes |
| Read alerts | yes | yes | yes | yes | |
| Update alerts | | yes | yes | yes | |
| Configuration, users, API keys | | | yes | yes | |
| Organizations, global settings | | | | yes | |

Signup always creates a new organization; it can neither choose a role nor join an existing
organization. Superadmins are created from the command line only. A test tries every endpoint with
every role, and another one fails if a new route accepts anonymous requests.

**Tenant isolation.** `organization_id` is mandatory on transactions, predictions and alerts. Old
rows without an owner were visible to everyone; the migration moves them to an inactive quarantine
organization instead of deleting them or guessing an owner.

**API keys.** Random, shown once, and stored as a SHA-256 hash. They can be revoked, and can only
score and read transactions of their own organization.

**Other.** Webhook addresses must be public HTTPS hosts. Error replies do not contain internal details
or echo the submitted values. The API sends a Content-Security-Policy and related headers.

## Behaviour changes for existing clients

- Anonymous access has ended. Clients need a token or an API key.
- The role `fraud_officer` became `analyst`, and unknown roles became `viewer`.
- The published demo user and demo key are disabled by the migration.
- `/api/v1/transactions/predict` returns 410; use `/api/v1/transactions/score`.

## Known limitations

- Login limits are kept in memory, per process. Several workers would need a shared store such as
  Redis, and a reverse proxy needs forwarded addresses configured.
- The browser keeps the token in `sessionStorage`, which a script injected into the page could read.
  The Content-Security-Policy reduces that risk but does not remove it.
- API keys do not expire on their own.
- There is no password reset, email verification or audit log of administrator actions.
- TLS must be provided by a proxy in front of the API.
