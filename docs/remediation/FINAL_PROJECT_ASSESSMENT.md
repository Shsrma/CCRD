# Final project assessment

**The project is ready to be demonstrated and discussed as a college-level project. It is not ready
for real payments.**

The scores below are a self-assessment by the author of the fixes. The audit's scores came from a
separate review, so a new independent review would be a fairer comparison.

| Area | Max | Audit | Now | Main reason for the missing points |
|---|---|---|---|---|
| Architecture | 15 | 7.5 | 12 | Single process; ML evaluation depends on backend code |
| Machine learning | 25 | 10 | 17 | Synthetic data only; 41% of fraud missed; no drift monitoring |
| Backend | 15 | 8 | 12.5 | Webhooks not sent; amounts stored as floating-point numbers |
| Frontend | 10 | 5.5 | 8 | No screens for settings, members or two-factor setup |
| Security | 15 | 2.5 | 12 | Exposed keys still to be revoked; no password reset or audit log |
| Testing | 10 | 5.5 | 8 | CI not confirmed on GitHub; no load or accessibility tests |
| Documentation | 10 | 5 | 8.5 | No diagrams; reports partly overlap |
| **Total** | **100** | **44** | **78** | |

## Definition of done

| Requirement | Status |
|---|---|
| No known authentication bypass or cross-tenant access | Met |
| Correct authorization | Met, tested for every endpoint and role |
| Working scoring with correct feature handling | Met |
| Honest ML reporting | Met, on synthetic data |
| Working database storage and migrations | Met on SQLite and PostgreSQL |
| Working login between frontend and backend | Met |
| No hardcoded metrics | Met |
| Passing tests | Met locally; not confirmed in GitHub Actions |
| Reproducible local setup | Met on Windows and with Docker; tested from a clean copy |
| Credentials cleaned up | **Partly.** Gone from this branch, but still in the Git history and on `main`, and not yet revoked |

## Points to be ready for in an interview

- **Why is PR-AUC only 0.654?** Fraud and normal purchases overlap in the data, on purpose. The old
  0.997 came from classes that were trivially separable.
- **Why are so many frauds missed?** The limits protect good customers: 0.2% of them are declined.
  Stricter limits catch 70% instead of 59%, and send more good customers to review.
- **Does it work on real fraud?** Unknown. That needs real, labelled transactions.

Open points are listed in [REMAINING_ISSUES.md](REMAINING_ISSUES.md).
