# Frontend fix report

The visual design is unchanged apart from small layout corrections.

| ID | Problem | Fix |
|---|---|---|
| DEF-013 | No way to sign in | Login, signup, two-factor code, logout and expired-session handling |
| DEF-014 | Fixed model metrics in the model window (0.9995 and others) | All values come from the API; missing values show a dash |
| DEF-015 | Simulator offered categories the API rejects, and lacked fields | All 10 inputs, with the API's exact categories and currencies |
| | `curl` example failed validation | Complete request, with a placeholder for the key |
| | Dashboard totals changed with the table filter | Totals come from the API |
| | Failed requests were hidden or replaced by invented data | Errors are shown; the other parts of the page keep working |
| | Every amount had a dollar sign | Shown in its own currency |
| | Actions were offered that the user may not perform | Hidden according to the user's permissions |
| | "Average latency" was a fixed number | Measured time of the last request |
| | Charts could stay empty while their animation restarted | Animation removed |

TypeScript strict mode, ESLint and 22 tests were added. The dependencies were updated, and `npm audit`
reports no known vulnerabilities.

The built app was also used in a real browser (Edge) against the running API: login, four
simulations, model window and logout worked without console errors.

## Remaining

- Organization settings, members and two-factor setup are available only through the API.
- Accessibility and small screens were not tested systematically.
- The script bundle is 610 kB (174 kB compressed), mostly the chart library.
- Recharts 2 and ESLint 9 no longer receive updates.
