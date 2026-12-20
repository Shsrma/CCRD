# API

The base address is `http://localhost:8000/api/v1`. Every field and response is described in the
interactive documentation at `/docs`, which is generated from the code.

## Authentication

| Caller | Header |
|---|---|
| Person | `Authorization: Bearer <token>` from `POST /auth/login`, valid for 30 minutes |
| Merchant system | `X-API-Key: <key>`, created by a tenant admin |

Only signup, login and health work without credentials. A superadmin must also send
`X-Organization-Id` to choose a tenant; for everyone else that header has no effect.

## Endpoints

| Method and path | Purpose | Who |
|---|---|---|
| `POST /auth/signup` | Create an account with a new organization | Anyone |
| `POST /auth/login` | Get a token; `otp_code` if two-factor login is on | Anyone |
| `POST /auth/logout` | Revoke all tokens of the user | Signed-in user |
| `GET /auth/me` | User, organization and permissions | Signed-in user |
| `POST /auth/mfa/setup`, `/enable`, `/disable` | Two-factor login | Signed-in user |
| `POST /transactions/score` | Score and store a transaction | Analyst, admin, API key |
| `GET /transactions` | History; `skip`, `limit`, `action`, `risk_level` | Everyone in the tenant |
| `GET /transactions/{reference or id}` | One transaction | Everyone in the tenant |
| `GET /analytics/summary` | Totals over all transactions | Everyone in the tenant |
| `GET /alerts`, `/alerts/{id}`, `/alerts/pending/count` | Alerts; filter with `alert_status` | People |
| `PUT /alerts/{id}` | Set the alert status | Analyst, admin |
| `GET /model/info` | Model, metrics and rules | People |
| `GET /organizations/me` | The caller's organization | Everyone in the tenant |
| `GET`, `PUT /organizations/me/config` | Thresholds, rules, webhook address | Read: people; write: admin |
| `GET`, `POST /organizations/me/api-keys`, `DELETE .../{id}` | API keys | Admin |
| `GET`, `POST /organizations/me/users`, `PATCH .../{id}` | Members | Admin |
| `GET`, `POST /organizations` | All organizations | Superadmin |
| `GET`, `PATCH /settings/`, `PATCH /settings/single` | Platform settings | Read: people; write: superadmin |
| `GET /health` (also without `/api/v1`) | `healthy`, `degraded`, or 503 | Anyone |

## Score a transaction

```bash
curl -X POST http://localhost:8000/api/v1/transactions/score \
  -H "Content-Type: application/json" -H "X-API-Key: $CCRD_API_KEY" \
  -d '{
    "transaction_reference": "order_000123",
    "amount": 42.5,
    "currency": "USD",
    "merchant_category": "grocery",
    "transaction_hour": 15,
    "country": "US",
    "customer_age_days": 180,
    "transactions_last_hour": 0,
    "average_transaction_amount": 40,
    "failed_transactions_last_day": 0,
    "device_trust_score": 0.96
  }'
```

| Field | Allowed values |
|---|---|
| `transaction_reference` | 6 to 64 characters, unique within the organization |
| `amount`, `average_transaction_amount` | In `currency`; `amount` is limited to the equivalent of 1,000,000 USD |
| `currency` | USD (default), EUR, GBP, CAD, AUD, INR, JPY |
| `merchant_category` | retail, grocery, travel, electronics, digital_goods, gaming, crypto, transfer |
| `transaction_hour` | 0 to 23, local time |
| `country` | Two letters (default US) |
| `customer_age_days` | 0 to 36,500 |
| `transactions_last_hour` | 0 to 1,000 |
| `failed_transactions_last_day` | 0 to 500 |
| `device_trust_score` | 0 (untrusted) to 1 |

The response contains `risk_score` (0 to 1), `risk_level`, `recommended_action`, `reason_codes`,
`triggered_rules`, `model_version`, `scoring_mode` (`hybrid` or `rules_only`) and
`is_synthetic_evaluation`.

Repeating a request with the same reference and data returns the stored decision, so retries are safe.

## Errors

```json
{"detail": "Readable message", "code": "machine_readable_code"}
```

Validation errors also have an `errors` list with the field names.

| Status | Meaning |
|---|---|
| 400 | Invalid filter or request |
| 401 | Missing, invalid or expired credentials; `mfa_required` asks for a two-factor code |
| 403 | The role does not allow this |
| 404 | Not found, or it belongs to another organization |
| 409 | Conflict, such as a reference reused with different data |
| 410 | Retired endpoint |
| 422 | Invalid input |
| 429 | Too many login or signup attempts |

## Deprecated

| Endpoint | Use instead |
|---|---|
| `GET /transactions/history` | `GET /transactions` (the old path still works) |
| `PATCH /alerts/{id}/status` | `PUT /alerts/{id}` (the old path still works) |
| `POST /transactions/predict` | `POST /transactions/score` (the old path returns 410, because its model never existed in the repository) |
