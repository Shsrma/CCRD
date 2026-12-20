# Archive

Files from earlier versions, kept for reference. Nothing here is imported, built, tested or
supported, and the documents describe behaviour and results that no longer apply. In particular, the
near-perfect model metrics in `docs/` came from synthetic data whose classes barely overlapped.

| Folder | Content | Why it was retired |
|---|---|---|
| `legacy_backend/` | First prototype API | Replaced by `backend/app` |
| `legacy_frontend/` | Static HTML pages, and an unrelated Kaggle notebook stub (`AS.py`) | Replaced by the React app in `frontend/` |
| `legacy_ml_pca/` | Trainer for anonymised PCA features, with a 20-row placeholder file | It could not run, and its features did not match the API |
| `unused_config/` | Vercel and Next.js configuration (obsolete Angular/Firebase `package.json` and `package-lock.json` removed during security alert triage) | The project does not use Next.js, Angular, or Firebase, and Vercel was never a working target |
| `docs/` | Old phase reports, design notes and deployment guides | Obsolete or never tested |
