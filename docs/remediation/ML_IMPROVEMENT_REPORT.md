# Machine learning improvement report

Method, results and limitations are described in [ML_PIPELINE.md](../ML_PIPELINE.md). **All results
are on synthetic data.**

| ID | Problem | Fix |
|---|---|---|
| ML-01 | Currency ignored: ¥5,000 was scored like $5,000 | Converted to USD in the pipeline, the rules and the input limit |
| ML-02 | Good customers declined | Realistic overlap in the data; a single rule no longer declines |
| ML-03 | The model was chosen without a sound comparison | Cross-validation, a one-standard-error rule, and an untouched newest-20% test set |
| ML-04 | Model file missing after cloning | One command rebuilds it; files are checked before loading |
| ML-05 | Old trainer did not run | Archived |
| | Classes were trivially separable | New generator with overlapping behaviour, evasive fraud and wrong labels |

## Before and after

The metrics cannot be compared directly, because the old data was unrealistically easy.

| | Before | Now |
|---|---|---|
| PR-AUC / ROC-AUC | 0.997 / 0.9995, on separable data | 0.654 / 0.938, on overlapping data |
| $2,200 laptop | Declined | Approved |
| ¥5,000 and ₹2,500 of groceries | Declined | Approved |
| $6,500 trip | Declined | Reviewed |

The lower score is the more honest one. The effect of the new rule policy was measured on the same
test set: good customers declined fell from 1.9% to 0.2%, with the same share of fraud caught.

## Main weaknesses

- 41% of fraud is missed at the default limits, and 80% of evasive fraud even at the stricter ones.
- Probabilities above 0.3 are too low on the test set.
- Nothing is known about performance on real transactions.
