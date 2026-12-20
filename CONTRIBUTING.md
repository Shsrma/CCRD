# Contributing

Set the project up as described in the [README](README.md), then create a branch from `main`.

## Checks

CI runs all of these. Run the first group from the repository root.

```bash
python -m black backend/app backend/tests backend/migrations ml scripts
python -m isort backend/app backend/tests backend/migrations ml scripts
python -m flake8 backend ml scripts
python -m mypy backend/app ml scripts

cd backend && python -m pytest
cd frontend && npm run lint && npm test && npm run build
```

`pre-commit install` runs the formatting checks on every commit.

## Rules

- A new endpoint needs a permission from `app/core/permissions.py` and a line in the role table of
  `backend/tests/test_permissions.py`. Queries must be limited to `context.tenant_id`.
- A change to `app/models` needs an Alembic revision in `backend/migrations/versions`. Run
  `python -m alembic revision --autogenerate -m "what changed"` in `backend/` against a temporary
  database, and review the result by hand.
- A change to the data generator, the features or the training needs a full training run. Commit the
  new `ml/reports/evaluation_report.json` and update the numbers in the README and
  `docs/ML_PIPELINE.md`.
- Categories and currencies are defined in `ml/preprocessing/schema.py` and repeated in
  `frontend/src/types/index.ts`. Change both.
- Never commit `.env`, databases or model files.

Use short commit messages that start with a type, such as `fix: limit alerts to the tenant`. Describe
in the pull request what changed, why, and how you tested it. Report security problems privately to
the repository owner, not in a public issue.
