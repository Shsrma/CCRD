# Remaining issues

## Needs action by the owner

1. **Revoke the exposed Groq and Google API keys.** They are in the history of a public repository and
   in the current `main` branch. Follow [SECRET_ROTATION.md](../SECRET_ROTATION.md).
2. Decide whether to remove them from the Git history. That rewrites all commits and was not done.
3. Migrate the existing `fraud.db` before starting the new version with it. A backup is made.
4. `audit_reports/` describes the old vulnerabilities and is now in the public branch. Decide whether
   to keep it there.

## Security

- Login limits are per process and reset at restart. Behind a proxy, all users share one address
  unless forwarded addresses are configured.
- No password reset, email verification, key expiry or admin audit log.
- The browser token could be read by an injected script; the content policy makes that less likely.
- Error pages for unexpected failures (500) do not carry the extra security headers.

## Functionality

- Webhooks can be configured but are not sent.
- Organization settings, members and two-factor setup have no screens.
- Amounts are stored as floating-point numbers. A real payment system needs exact decimals.
- Velocity and failure counts are trusted as the caller sends them.

## Machine learning

- Only synthetic data. 41% of fraud is missed at the default limits, and most evasive fraud.
- Fixed exchange rates, no drift monitoring, no learning from analyst decisions.

## Operations and testing

- The GitHub Actions workflows were rewritten and their commands run locally, but the workflows
  themselves have not been confirmed on GitHub.
- The former workflow that published Docker images was replaced by one that only builds and checks.
- No load, accessibility or independent security testing.
- Starlette warns that its test client will move from `httpx` to `httpx2`.
