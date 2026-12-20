# Decision engine

Each transaction is converted to USD, checked by the rules and scored by the model. One score from 0
to 1 decides the action.

## Rules

Amounts are in USD. The values are defaults, which a tenant admin can change with
`PUT /api/v1/organizations/me/config`.

| Configuration section | Rule | Triggers when |
|---|---|---|
| `high_amount` | `HIGH_AMOUNT_ANOMALY` | The amount reaches `absolute_threshold` (5,000), or is at least 300 and `ratio_threshold` (8) times the customer's average |
| `high_velocity` | `HIGH_VELOCITY_BURST` | At least `velocity_threshold` (5) transactions in the last hour |
| `unusual_night_hour` | `UNUSUAL_NIGHT_TRANSACTION` | Between 01:00 and 05:59, for at least `amount_threshold` (300) |
| `failed_attempts` | `REPEATED_FAILED_ATTEMPTS` | At least `failure_threshold` (3) failures in 24 hours |
| `untrusted_device` | `UNTRUSTED_DEVICE` | Device trust at or below `trust_threshold` (0.25) |
| `new_account_high_risk` | `NEW_ACCOUNT_HIGH_RISK_CATEGORY` | Account at most `max_age_days` (14) old spending `min_amount` (200) or more on crypto, gaming, digital goods or transfers |

Every section also accepts `"enabled": false`. `backend/app/rules_engine/rules.py` is the reference
for the exact conditions and for when a rule counts as MEDIUM or HIGH.

## Combining rules and model

| Evidence | Score |
|---|---|
| No HIGH rule | The model probability, raised slightly by MEDIUM rules |
| One HIGH rule on its own | At least 0.35, so a person reviews it |
| A HIGH rule plus another rule, or plus a model probability of 0.30 or more | At least 0.75, so it is declined |

Previously a single HIGH rule was enough to decline, which blocked good customers for one unusual
signal such as a large purchase. On the test data, the change cuts declined good customers from 1.9%
to 0.2%. Most of them are reviewed instead, and the fraud results stay the same.

## Action

| Score | Action | Risk level |
|---|---|---|
| Below the tenant's `low_threshold` (0.30) | APPROVE | LOW |
| In between | REVIEW, with an alert | MEDIUM |
| From `high_threshold` (0.70) | DECLINE, with an alert | HIGH |

## Records

The transaction, its decision and its alert are saved together or not at all. Sending the same
`transaction_reference` and the same data again returns the stored decision. Sending it with other
data gives 409.

## Without a model

If the model file is missing, damaged, or made by another version of the code or of scikit-learn, it
is not loaded. Scoring continues with rules only: responses say `"scoring_mode": "rules_only"`, and
`/health` reports `degraded`.
