# Secret rotation and Git history cleanup

Earlier commits contain a `.env` file with real credentials. Deleting the file from the latest commit
does not help: anyone who can read the repository can still read it in the history. `.env`,
`backend/fraud.db`, and `venv/` were removed from the tracked tree on both `fix/ccrd-complete-remediation`
and `main`/`origin/main`, but remain in Git history until history is rewritten. Treat every value
below as public.

| Exposed item | Where | What it allows |
|---|---|---|
| `GROQ_API_KEY` | `.env` in history | Use of the owner's Groq account and quota |
| `GOOGLE_API_KEY` | `.env` in history | Use of the owner's Google API project and quota |
| `SECRET_KEY` | `.env` in history | Forging login tokens for any deployment that still uses it |
| Demo password and demo API key | earlier `scripts/seed_demo_data.py` | Access to any database seeded by it |
| `backend/fraud.db` | history | Old prototype records and password hashes |

## Step 1: revoke the keys (do this first)

This is the only step that makes the exposed keys useless.

1. Groq: open <https://console.groq.com/keys>, delete the exposed key, and review recent usage.
2. Google: find the key under <https://console.cloud.google.com/apis/credentials> or
   <https://aistudio.google.com/apikey>, delete it, and review usage and billing.
3. CCRD no longer uses either key, so there is nothing to replace.

## Step 2: replace the application secrets

1. Run `python scripts/init_env.py --force`. It overwrites `.env` with new random values. This signs
   everyone out, and users with two-factor login must enrol again, because their TOTP secrets are
   encrypted with a key derived from `SECRET_KEY`.
2. Run `python -m app.database.migrate` from `backend/` on every existing database. It disables the
   published demo user and demo API key.
3. If any of these passwords is used elsewhere, change it there too.

## Step 3: remove the files from history (optional, needs the owner's decision)

This rewrites every commit. All clones, forks and open pull requests become incompatible, and
everyone has to clone again. It was **not** done as part of the remediation. GitHub may keep serving
old commits by hash until its caches are purged, so this never replaces step 1.

```bash
pip install git-filter-repo
git clone --mirror https://github.com/Shsrma/CCRD.git ccrd-backup.git   # keep this copy private
git clone https://github.com/Shsrma/CCRD.git ccrd-clean && cd ccrd-clean
git filter-repo --invert-paths --path .env --path backend/fraud.db --path venv
git log --all --oneline -- .env                # must print nothing
git remote add origin https://github.com/Shsrma/CCRD.git
git push --force --all && git push --force --tags
```

Then ask GitHub Support to remove cached views and old pull request references.

## Step 4: prevent a repeat

- Turn on *Secret scanning* and *Push protection* under the repository's security settings.
- `.gitignore` excludes `.env` and databases. Check `git status` before committing with an editor.
