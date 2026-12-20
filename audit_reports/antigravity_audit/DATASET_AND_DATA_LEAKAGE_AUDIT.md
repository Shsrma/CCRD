# CCRD – Dataset and Data Leakage Audit

## 1. Datasets Identified in Repository

| Dataset | Type | Size / Rows | Class Balance | Used By |
|---|---|---:|---|---|
| `SyntheticTransactionGenerator` (`ml/datasets/synthetic_generator.py`) | **100% Synthetic** | 30,000 total (24,000 train / 6,000 test) | 2.5% fraud (600 train / 150 test) | Active `train_product_model.py` & `product_fraud_model.joblib` |
| `data/creditcard.csv` | **Hand-typed Dummy CSV** (NOT Kaggle!) | 20 rows, 31 cols (5,266 bytes) | 11 fraud (55%), 9 legit (45%) | Legacy `backend/ml/train_model.py` |

### Proof that `data/creditcard.csv` Is Fake/Dummy
Rows 3–19 contain literal sequential placeholder decimals such as `0.123456`, `1.234567`, `2.345678`, `3.456789`, `0.245678`, `-2.543210`, increasing by exact `+0.1` increments between rows 9–19. It is **not** the 284,807-row ULB/Kaggle credit card fraud dataset claimed in `README.md`.

## 2. Active Synthetic Dataset Quality Check

Direct execution of `SyntheticTransactionGenerator(random_seed=42).generate_train_test_split(30000, 0.025, 0.2)`:
- **Train shape:** `(24000, 12)` — `600` fraud (`0.025`), `0` nulls, `0` exact duplicate feature rows.
- **Test shape:** `(6000, 12)` — `150` fraud (`0.025`), `0` nulls, `0` exact duplicate feature rows.
- **Exact train/test feature-row overlap:** **`0` rows** (train uses `random_seed=42`, test uses `random_seed=42+999=1041`).

## 3. Data Leakage & Shortcut Learning Analysis

| Leakage Type | Present? | Verdict |
|---|---|---|
| Target column leakage | No | `is_fraud` is properly excluded from `feature_cols`. |
| Train/test exact duplicate contamination | No | `0` overlapping feature rows between seed `42` and `1041`. |
| Active pipeline preprocessing leakage | No | `StandardScaler` & `OneHotEncoder` are inside `Pipeline` inside `CalibratedClassifierCV`. |
| **Legacy pipeline CV/SMOTE leakage** | **YES** | `backend/app/ml/trainer.py:107-139` scales and resamples `X_train` before passing it into `cross_val_score` inside `generate_evaluation_report()`. |
| **Synthetic Separability / Shortcut Learning** | **SEVERE** | Fraud archetypes are generated in virtually disjoint regions of feature space from legitimate transactions. |
| **Feature-Engineering Alignment With Generator** | **YES** | `TransactionFeatureEngineer` hard-codes binary flags (`velocity_burst_flag >= 4`, `high_failure_flag >= 2`, `low_trust_device_flag <= 0.30`, `new_account_risk_flag < 14`, `is_night_transaction`) matching the exact generator bounds! |

## 4. Univariate Class Distribution Proof (Why Models Hit 100%)

Computed directly on `train_df` (`24,000` rows):

| Feature | Legit Range (Median) | Fraud Range (Median) | Single-Feature ROC-AUC |
|---|---|---|---|
| `device_trust_score` | `[0.200, 0.990]` (`0.799`) | `[0.020, 0.450]` (`0.211`) | **`0.9989`** (−) |
| `transactions_last_hour` | `[0, 3]` (`0`) | `[1, 14]` (`3`) | **`0.9768`** (+) |
| `failed_transactions_last_day` | `[0, 2]` (`0`) | `[0, 6]` (`2`) | **`0.9147`** (+) |
| `customer_age_days` | `[15, 1799]` (`914`) | `[0, 1497]` (`167`) | **`0.8437`** (−) |
| `average_transaction_amount` | `[5.00, 383.48]` (`40.49`) | `[11.56, 2661.06]` (`96.14`) | `0.7501` (+) |
| `amount` | `[2.94, 757.92]` (`40.18`) | `[1.05, 2983.94]` (`447.92`) | `0.7214` (+) |
| `transaction_hour` | `[0, 23]` (`14`) | `[0, 23]` (`8`) | `0.6845` (−) |

**Engineered Binary Flags (Single-Feature ROC-AUC):**
- `low_trust_device_flag` (`<= 0.30`): **`0.9027`**
- `high_failure_flag` (`>= 2`): **`0.7668`**
- `velocity_burst_flag` (`>= 4`): **`0.7475`**
- `is_high_risk_category`: **`0.7437`**
- `is_night_transaction`: **`0.7286`**
- `amount_to_avg_ratio`: `0.6139`
- `new_account_risk_flag`: `0.6008`

### Trivial 1-Line Heuristic Benchmark on `test_df`
Without ANY machine learning at all:
```python
(device_trust_score < 0.45) & (
    (transactions_last_hour >= 3)
    | (customer_age_days < 15)
    | (amount / (average_transaction_amount + 1.0) >= 4.0)
)
```
Results on `test_df` (`6,000` rows):
- **Accuracy:** `0.9995` | **Precision:** `0.9804` | **Recall:** **`1.0000`** | **F1:** **`0.9901`** | **ROC-AUC:** `0.9997` | **CM:** `TN=5847, FP=3, FN=0, TP=150`.

### Feature Ablation (5-Fold CV PR-AUC on `train_df`)
| Feature Subset | 5-Fold CV PR-AUC |
|---|---:|
| `only_device_trust` | `0.9615 ± 0.0109` |
| `only_amount_avg_hour_cat_country` | `0.7632 ± 0.0486` |
| `no_device_trust` (all other 9) | **`0.9998 ± 0.0002`** |
| `no_trust_no_velocity` (remaining 8) | **`0.9964 ± 0.0022`** |

## 5. Conclusion on Data Realism

Every fraud archetype encodes hard non-overlapping boundaries (e.g., Archetype 1 has `transactions_last_hour` in `[4,14]` vs legit max `3`; Archetype 3 has `customer_age_days` in `[0,6]` vs legit min `15`; max legit `amount` in 23,400 rows is only `$757.92`, making legitimate laptops/flights/furniture look extreme). **The synthetic generator produces a textbook toy problem — not a realistic financial fraud distribution.**
