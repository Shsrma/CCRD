# Machine learning

The model estimates the probability that a transaction is fraud. All numbers come from
[`ml/reports/evaluation_report.json`](../ml/reports/evaluation_report.json), written by the training
script.

> Data, labels and costs are synthetic. The results measure how well a model recovers hand-written
> assumptions, not how well it would detect real fraud.

## Data

`ml/datasets/synthetic_generator.py` creates 40,000 transactions of 4,000 customers over 180 days,
2.5% of them fraud. The first version gave fraud its own value ranges, so any model looked almost
perfect. Now:

- Legitimate customers also travel, buy laptops, mistype PINs, change phones and shop in bursts.
- Fraud has five scenarios. One of them, *evasive*, looks almost ordinary, and its share grows over
  time.
- No single feature separates the classes. A test enforces this.
- 3% of fraud is recorded as legitimate and 0.05% of legitimate transactions as fraud, like real
  disputes.

## Features

Ten inputs become twelve derived values plus the merchant category. This happens inside the saved
pipeline, so training and the API cannot
differ. Amounts and averages are converted to USD with a fixed, approximate rate table. The country is
used only to notice a currency that does not match it. It is not a feature of its own, because the
model could otherwise learn to distrust whole countries.

## Method

1. The newest 20% of transactions is set aside as the test set and is not used for any decision.
2. Logistic regression, random forest and XGBoost are tuned with five-fold cross-validation by PR-AUC.
3. The simplest model within one standard error of the best is chosen.
4. Calibration and thresholds are chosen from out-of-fold predictions.
5. The chosen model is evaluated on the test set.

## Results

| Candidate | PR-AUC, cross-validation | PR-AUC, test |
|---|---|---|
| Logistic regression | 0.573 | 0.512 |
| Random forest | 0.689 | 0.652 |
| **XGBoost (chosen)** | **0.702** | **0.654** |

XGBoost and random forest are practically tied on the test set. The test interval for XGBoost is
0.58 to 0.72; random guessing gives 0.026. ROC-AUC is 0.938. It looks much better than PR-AUC because
legitimate transactions are so common.

Decisions of the complete system (model and rules) on the test set:

| Limits (review / decline) | Fraud declined | Fraud reviewed | Fraud missed | Good customers declined | Good customers reviewed |
|---|---|---|---|---|---|
| 0.30 / 0.70, the tenant default | 37% | 22% | 41% | 0.2% | 1.9% |
| 0.09 / 0.40, cheapest for the assumed costs | 53% | 17% | 30% | 0.4% | 3.8% |
| Rules only, 0.30 / 0.70 | 9% | 13% | 79% | 0.1% | 2.1% |

The second row assumes that missed fraud costs $250, a wrongly declined customer $40 and a review $5,
and that reviewers catch 85% of the fraud they see. These costs are invented, so the default limits
were not changed. A tenant can set its own.

By fraud type, at 0.09 / 0.40: card testing, account takeover, new-account and transfer fraud are
nearly always reviewed or declined. **Evasive fraud is missed 80% of the time.**

The six false positives and currency mistakes from the audit, such as a $2,200 laptop or ¥5,000 of
groceries, are no longer declined. They are checked after training and were not used for it.

## Commands

```bash
python -m ml.training.train_product_model                  # full search, about 15 minutes
python -m ml.training.train_product_model --reuse-params   # rebuild the reported model, a few minutes
```

Both use a fixed seed. Two full runs on Windows gave identical metrics, and a rebuild in the Linux
container gave the same PR-AUC, ROC-AUC and thresholds.

## Model files

`ml/artifacts/` is not in Git. The metadata records a checksum, the features, the rate table and the
scikit-learn version. A file that does not match is refused before it is opened, because opening a
joblib file runs code. The checksum detects damage and mix-ups; it does not stop an attacker who can
replace both files.

## Limitations

- The model has never seen real data, and needs labelled real data before any real use.
- The same author wrote the generator, the rules and the test cases, so they share blind spots.
- The customers in the test set also appear in the training data, so results for entirely new
  customers may be worse.
- Scores above 0.3 were too low on the test set: transactions scored around 0.40 were fraud 70% of
  the time.
- Transaction history such as velocity is supplied by the caller and is not verified.
- There is no drift monitoring, and analyst decisions do not feed back into training.
