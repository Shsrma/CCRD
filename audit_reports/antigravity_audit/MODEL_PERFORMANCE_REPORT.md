# CCRD – Model Performance Report

## 1. Investigation of Reported 100% Metrics

`ml/artifacts/model_metadata.json` reports:
- **Logistic Regression (Champion):** `Precision=1.0, Recall=1.0, F1=1.0, ROC-AUC=1.0, PR-AUC=1.0, MCC=1.0, Brier=0.0, TN=5850, FP=0, FN=0, TP=150`.
- **Random Forest:** Identical `1.0000` across all metrics.
- **XGBoost:** `Precision=0.9934, Recall=1.0, F1=0.9967, ROC-AUC=1.0, PR-AUC=1.0, MCC=0.9966, Brier=0.0002, TN=5849, FP=1, FN=0, TP=150`.

Meanwhile, **`README.md`** claims `RF=0.9992 / 0.9310 / 0.7241 / 0.8148`, `XGB=0.9991`, `LR=0.9990`, and **`ModelInfoModal.tsx`** hardcodes `ROC-AUC=0.9995, PR-AUC=0.9972, F1=0.9634`. **Three different sets of metrics exist across the repo.**

## 2. Independent Reproduction Results

We loaded the exact serialized `ml/artifacts/product_fraud_model.joblib` and evaluated it independently:

| Evaluation Set | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | MCC | Brier | FPR | FNR | Confusion Matrix (`TN, FP, FN, TP`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Reported (`model_metadata.json`) | 0.50 | (1.0000)* | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | `5850, 0, 0, 150` |
| **Reproduced (`seed=1041`, n=6,000)** | 0.50 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.000022** | **0.0000** | **0.0000** | `5850, 0, 0, 150` |
| Reproduced (`seed=1041`, n=6,000) | 0.30 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000022 | 0.0000 | 0.0000 | `5850, 0, 0, 150` |
| Reproduced (`seed=1041`, n=6,000) | 0.70 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.000022 | 0.0000 | 0.0000 | `5850, 0, 0, 150` |
| **Fresh Out-of-Seed Synthetic (`seed=99999`, n=20,000)** | 0.50 | 0.99995 | 1.0000 | 0.9980 | 0.9990 | 1.0000 | 1.0000 | 0.9990 | 0.000027 | 0.0000 | 0.0020 | `19500, 0, 1, 499` |
| **Overlapping/Evasive Fraud Stress Test (n=2,200, 200 fraud)** | 0.50 | **0.8686** | **0.0841** | **0.0450** | **0.0586** | **0.7988** | **0.1910** | **-0.0053** | **0.1145** | **0.0490** | **0.9550** | `1902, 98, 191, 9` |

*\*Note: `model_metadata.json` omits the `accuracy` key; implied accuracy from CM is `(5850+150)/6000 = 1.0000`.*

## 3. Probability Distribution Analysis (Smoking Gun)

On `test_df` (`seed=1041`, `6,000` rows):
- **Legitimate (`y=0`, n=5,850):** `min=0.000019`, `median=0.000164`, `p99=0.001907`, `p99.9=0.016999`, **`max=0.089243`**
- **Fraud (`y=1`, n=150):** **`min=0.787968`**, `p0.1=0.792117`, `p1=0.851287`, `median=0.999659`, `max=1.000000`

There is an **empty chasm from `0.089` to `0.788` containing zero samples**. That explains why thresholds `0.30`, `0.50`, and `0.70` all yield identical perfect metrics.

## 4. Hand-Crafted Real-World Probe Cases

| Probe Scenario | Raw ML Probability | Expected Real-World | Assessment |
|---|---:|---|---|
| Clean legit `$45` grocery (`US`, `trust=0.92`) | `0.000083` | LOW / APPROVE | Correct |
| **Legit `$2,200` laptop** (`avg=150`, `electronics`, `15:00`, `US`, `800d`, `0 fails`, `trust=0.90`) | **`0.999730`** | LOW–MEDIUM | **Severe false positive** |
| Legit traveler night hotel (`$480`, `02:00`, `JP`, `trust=0.88`) | `0.032099` | LOW | Correct |
| Legit brand-new crypto user (`$300`, `age=2d`, `trust=0.91`) | `0.387416` | LOW–MEDIUM | Acceptable (REVIEW) |
| Legit holiday shopper (`$80`, `4 tx/hr`, `trust=0.94`) | `0.129195` | LOW | Correct |
| **5,000 JPY grocery (~$33 USD)** (`avg=4500`, `JP`, `trust=0.92`) | **`1.000000`** | LOW / APPROVE | **Catastrophic (`currency` ignored!)** |
| 5,000 USD grocery (`avg=4500`, `JP`, `trust=0.92`) | `1.000000` | LOW–MEDIUM | Over-confident false positive |
| Archetype 1 velocity fraud (`$12`, `9 tx/hr`, `4 fails`, `trust=0.12`) | `0.999527` | HIGH / DECLINE | Correct |
| Archetype 2 ATO fraud (`$3,500`, `03:00`, `BR`, `trust=0.10`) | `1.000000` | HIGH / DECLINE | Correct |
| Evasive ATO (`$3,500`, `15:00`, `US`, `0 fails`, `trust=0.65`) | `1.000000` | MEDIUM–HIGH | Driven by `amount`/`ratio` |
| Archetype 3 new acct crypto (`$1,500`, `age=2d`, `IN`, `trust=0.28`) | `1.000000` | HIGH / DECLINE | Correct |

## 5. Verdict: Why Are the Reported Metrics 100%?

- **Reproducible?** **YES** (verbatim match to `model_metadata.json`).
- **Legitimate real-world performance?** **NO.**
- **Root Cause:** **Extreme synthetic-data separability + generator-aligned engineered features** — *not* calculation error and *not* train/test row duplication. The model merely memorized the synthetic generator's disjoint parametric rules and **collapses (`MCC = -0.0053`, worse than random) when classes overlap realistically**.
