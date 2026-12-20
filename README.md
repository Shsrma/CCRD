# CCRD: credit card fraud scoring demo

CCRD scores card transactions for fraud with a machine-learning model combined with transparent
rules, and answers **approve**, **review** or **decline** with reasons. It has a multi-tenant REST API
and a web dashboard. It is a learning and portfolio project.

> **All data is synthetic.** The metrics below describe a model on generated data. They say nothing
> about real card fraud. This project is not production software.

## What it does

- Scores a transaction from 10 understandable features in 7 currencies.
- Combines a calibrated XGBoost model with 6 configurable rules. Without a trained model it falls back
  to the rules and says so in every response.
- Keeps each organization's transactions, alerts, users, keys and settings separate.
- Supports login with optional two-factor codes, four roles, and revocable API keys.
- Shows totals, a transaction simulator, history and an alert queue in the dashboard.

## Architecture

```
 Browser (React) ── Bearer token ──┐
                                   ├─► FastAPI ─► scoring service ─► rules engine ─┐
 Merchant backend ── X-API-Key ────┘      │                       └► ML model ─────┴► decision
                                          └─► SQLite or PostgreSQL (through Alembic migrations)
```

| Folder | Content |
|---|---|
| `backend/app` | API, security, rules, scoring, database |
| `backend/migrations` | Database schema versions |
| `ml` | Synthetic data, features, training, evaluation |
| `frontend` | React, TypeScript, Vite and Tailwind dashboard |
| `scripts` | Setup and demo tools |
| `archive` | Unused files of earlier versions |

More detail: [architecture](docs/remediation/FINAL_ARCHITECTURE.md) · [API](docs/API.md) ·
[decision engine](docs/FRAUD_DECISION_ENGINE.md) · [machine learning](docs/ML_PIPELINE.md)

## Run it locally

You need **Python 3.12** and **Node.js 22.12 or newer**.

The short way is `./RUN_PROJECT.sh` (Linux, macOS, Git Bash) or `RUN_PROJECT.bat` (Windows). It does
the steps below, then serves everything at <http://localhost:8000>.

```bash
# 1. Python environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r backend/requirements-dev.txt

# 2. Configuration: writes .env with random secrets
python scripts/init_env.py

# 3. Model: a few minutes, because model files are not stored in Git
python -m ml.training.train_product_model --reuse-params

# 4. Frontend
cd frontend && npm ci && npm run build && cd ..

# 5. Start
uvicorn app.main:app --app-dir backend
```

A new SQLite database is created on the first start. If you have a `fraud.db` from an older version,
the API refuses to start until you migrate it, which makes a backup first:

```bash
cd backend && python -m app.database.migrate
```

For frontend development, run `npm run dev` in `frontend/` next to the API and open
<http://localhost:3000>.

### With Docker and PostgreSQL

```bash
python scripts/init_env.py
docker compose up --build            # http://localhost:8000
```

The first build trains the model, so it takes several minutes.

## Demo

1. Open the site and choose **Create an account and a new organization**. You become its admin.
2. Or load sample data. Set `DEMO_MODE=true` in `.env`, then run:

   ```bash
   python scripts/seed_demo_data.py
   ```

   It prints random passwords for an admin, an analyst and a viewer. They are shown only once.
3. In the simulator, try *Normal Purchase* and *Account Takeover*, then open **Custom Builder** and
   score ¥5,000 of groceries. It is approved, because amounts are converted to USD first.
4. Sign in as the viewer to see that scoring and alert changes are not available.
5. Create an API key under **API Keys** and run the `curl` example shown there.

Interactive API documentation is at `/docs`. To create a platform administrator, run
`python scripts/create_superadmin.py USERNAME`.

## Model results

Measured on the newest 20% of 40,000 synthetic transactions (206 recorded frauds in 8,012):

| Measure | Value |
|---|---|
| PR-AUC | **0.654** (95% interval 0.58 to 0.72; random guessing gives 0.026) |
| ROC-AUC | 0.938 |
| Precision and recall at a threshold of 0.40 | 84% and 49% |

With the default tenant limits (review from 0.30, decline from 0.70), the complete system declines
37% of the fraud, sends 22% to review and **misses 41%**. It declines 0.2% of good customers. Earlier
versions reported a ROC-AUC of 0.9995, because the generated fraud was trivially easy to recognise.
See [machine learning](docs/ML_PIPELINE.md) for the method.

## Tests

```bash
cd backend && python -m pytest       # API, security, database and ML; needs the trained model
cd frontend && npm test && npm run lint
```

Set `TEST_POSTGRES_URL` to a server on which the tests may create a temporary database to include the
PostgreSQL tests. [CONTRIBUTING.md](CONTRIBUTING.md) lists the other checks.

## Limitations

**Security.** Login limits are kept in memory per process. The browser token is in `sessionStorage`.
There is no password reset, email verification or admin audit log, and HTTPS needs a proxy in front.
Earlier commits contain leaked keys: see [secret rotation](docs/SECRET_ROTATION.md).

**Machine learning.** The data is generated from hand-written assumptions, and the model mostly
relearns them. It misses about 80% of fraud made to look ordinary. Exchange rates are fixed,
approximate values. There is no drift monitoring and no retraining from analyst feedback.

**Operations.** Webhook addresses are validated and stored, but no webhooks are sent yet. Nothing has
been load-tested or deployed to a cloud provider.

The full list is in [remaining issues](docs/remediation/REMAINING_ISSUES.md).

## License

[MIT](LICENSE)
