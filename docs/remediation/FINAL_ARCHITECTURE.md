# Architecture

## Path of a scoring request

1. `api/dependencies.py` identifies the caller from the token or API key, finds the one organization
   the request may use, and checks the permission.
2. Pydantic checks the input (`ml/preprocessing/schema.py`).
3. `services/scoring.py` looks for an earlier decision with the same reference in that organization.
4. `rules_engine` applies the tenant's rules, and `fraud_engine` adds the model probability.
5. The transaction, the audit record and, if needed, an alert are saved together.

## Modules

| Location | Responsibility |
|---|---|
| `backend/app/api` | HTTP routes and access control |
| `backend/app/core` | Settings, permissions, password and token handling, login limits, errors |
| `backend/app/services` | Scoring, organizations, settings |
| `backend/app/rules_engine`, `fraud_engine` | Decisions; no HTTP or database code |
| `backend/app/models`, `database`, `migrations` | Tables, connections, schema versions |
| `ml/preprocessing`, `feature_engineering` | Input schema, currency conversion, features |
| `ml/datasets`, `training`, `evaluation` | Data, training, reports |
| `ml/artifact_store.py` | Saving the model, and checking it before loading |
| `frontend/src` | Dashboard; `services/api.ts` is the only place that calls the API |

## Main decisions

| Decision | Reason | Cost |
|---|---|---|
| One database, with an owner on every row | Simple, and enforced by the schema | A query that forgets the filter would leak, so tests cover every endpoint |
| Features inside the saved pipeline | Training and serving cannot differ | The API needs scikit-learn |
| The same scoring code for live use and evaluation | The report describes the real system | `ml.evaluation` imports from `backend/app` |
| Model files outside Git | They are generated and tied to library versions | One extra setup step |
| Rules continue without a model | Scoring stays available | Weaker decisions, marked `rules_only` |
| Login limits in memory | No extra service needed | Correct only with a single process |

## Deployment

One image contains the API, the built dashboard and the model. `docker compose` adds PostgreSQL. The
port is open only to the local computer. No cloud deployment has been tested.
