# CCRD – Machine Learning Audit

**Category Score:** **10.0 / 25**

## 1. Two Parallel ML Pipelines Found

| Aspect | Active Product Pipeline (`ml/`) | Legacy Pipeline (`backend/app/ml/` + `backend/ml/`) |
|---|---|---|
| Schema | 10 interpretable B2B fields (`amount`, `currency`, `merchant_category`, `transaction_hour`, `country`, `customer_age_days`, `transactions_last_hour`, `average_transaction_amount`, `failed_transactions_last_day`, `device_trust_score`) | Kaggle PCA schema (`Time`, `V1`–`V28`, `Amount`, `Class`) |
| Data Source | 100% synthetic (`SyntheticTransactionGenerator`) | `data/creditcard.csv` (**20 hand-typed dummy rows!**) |
| Algorithms | Logistic Regression, Random Forest, XGBoost (wrapped in `CalibratedClassifierCV(method='sigmoid', cv=3)`) | LR, RF, XGBoost, GaussianNB, SVC + SMOTE/ADASYN/BorderlineSMOTE/SVMSMOTE/SMOTETomek/SMOTEENN |
| Artifact | `ml/artifacts/product_fraud_model.joblib` (16,352 B, **EXISTS locally**, **gitignored**) | `backend/ml/models/model.pkl` & `scaler.pkl` (**DO NOT EXIST**) |
| Serving Status | **ACTIVE** in `FraudDecisionEngine` (`is_operational() == True`) | **OFFLINE** (`/api/v1/transactions/predict` returns HTTP 503) |
| Training Script | Runs (`ml/training/train_product_model.py`) | **CRASHES** (`ValueError: not enough values to unpack`) |

## 2. Verification of Saved Model Artifact (`product_fraud_model.joblib`)

Direct Python inspection proved the artifact is genuine and loaded into `FraudDecisionEngine`:
- **Exists:** Yes (`16,352` bytes, SHA-256 prefix `65ef0530f8a7c126`), **NOT tracked in Git** (ignored by `*.joblib` rule in `.gitignore`).
- **Type:** `sklearn.calibration.CalibratedClassifierCV` with `3` sigmoid-calibrated inner pipelines (`cv=3`).
- **Pipeline Steps:** `TransactionFeatureEngineer` → `ColumnTransformer` (`StandardScaler` on 15 numeric features + `OneHotEncoder(handle_unknown='ignore')` on `merchant_category` & `country`) → `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)`.
- **Transformed Feature Count:** `33`.
- **Load Warnings:** 32+ `DeprecationWarning` messages (`Setting the shape on a NumPy array has been deprecated in NumPy 2.5`) under Python 3.14.10 / NumPy 2.5.0 / scikit-learn 1.9.0.
- **ML vs Rule-Only Fallback Proof:**
  For a legitimate `$2,200` laptop purchase (`average=150`, `electronics`, `hour=15`, `US`, `age=800`, `vel=1`, `fails=0`, `device_trust=0.90`):
  - **WITH ML pipeline loaded:** `risk_score = 0.9997`, `action = DECLINE`, `reason_codes = ['RULE_AMOUNT_SPIKE_VS_BASELINE', 'ML_HIGH_RISK_PATTERN']`.
  - **WITHOUT ML pipeline (`pipeline = None`):** `risk_score = 0.2500`, `action = APPROVE`, `reason_codes = ['RULE_AMOUNT_SPIKE_VS_BASELINE']`.
  This **proves conclusively** that trained ML inference is actively driving predictions.

## 3. Pipeline & Implementation Defects

### ML-01 — `currency` Feature Silently Dropped
`currency` is included in `feature_names.json`, `model_metadata.json`, `B2BTransaction`, and the inference DataFrame, **but `build_preprocessor()` in `ml/feature_engineering/transformer.py:66-86` omits `currency` completely**.  
**Direct Proof:** Two identical grocery purchases with `amount=5000, average=4500, country=JP, trust=0.92` produce:
- `currency="JPY"` (~$33 USD): **`ml_prob = 1.000000`**
- `currency="USD"` ($5,000 USD): **`ml_prob = 1.000000`**

### ML-02 — Severe Learned Bias Against Non-US Countries & Normal Large Purchases
Top `LogisticRegression` coefficients (by absolute value) from fold 0 of the serialized artifact:
- `cat__country_US`: **`-1.7292`** (heavy legitimate bias for US solely because generator sampled US for 75% of legit vs 40% of fraud)
- `cat__merchant_category_retail`: **`-1.3742`**
- `cat__merchant_category_grocery`: **`-1.3442`**
- `num__amount`: **`+1.2642`**
- `num__amount_to_avg_ratio`: **`+1.1261`**
- `num__average_transaction_amount`: **`+0.9771`**
- `num__velocity_burst_flag`: **`+0.9697`**
- `num__transactions_last_hour`: **`+0.8963`**
- `num__low_trust_device_flag`: **`+0.7611`**
- `num__new_account_risk_flag`: **`+0.6147`**

### ML-03 — Wasted Pre-Fit & Arbitrary Champion Tie-Breaking (`train_product_model.py`)
- Line 123: `pipe.fit(X_train, y_train)` is immediately discarded and refitted inside `CalibratedClassifierCV(..., cv=3).fit(X_train, y_train)` at line 131.
- Line 154: `champion_name = max(results, key=lambda k: results[k]["pr_auc"])` ties across all 3 models (`pr_auc = 1.0`), picking `logistic_regression` purely by dictionary insertion order.
- Zero hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) is performed in the active pipeline.
- `StandardScaler()` is unnecessarily applied to binary `0/1` indicator flags.

### ML-04 — Active Model Artifact Excluded from Git
`.gitignore` excludes `*.joblib`, so `ml/artifacts/product_fraud_model.joblib` is absent from GitHub. Any fresh clone runs in rule-based fallback mode while `model_metadata.json` remains tracked — misleading users unless they manually run `train_product_model.py`.

### ML-05 — Legacy `ModelTrainer` Crashes & Contains Bugs (`backend/app/ml/`)
1. `trainer.py:118` — `_, _, class_weights = imbalance_handler.fit_resample(X_train, y_train)` crashes with **`ValueError: not enough values to unpack (expected 3, got 2)`** (verified by direct execution!).
2. `trainer.py:122` — `self.fraud_models.get_model_by_name(self.model_name, random_state=self.random_state)` raises `TypeError` (`random_state` is not an accepted parameter).
3. `trainer.py:134` — `generate_evaluation_report()` refits the model and runs `cross_val_score()` on already-scaled and already-SMOTE-resampled training data (**CV preprocessing/oversampling leakage**).
4. `models.py:53-98` — `get_baseline_models()` computes `class_weights` on dummy `y=np.array([0, 1])` (giving weight `1.0` to every class) and passes `class_weight` to `XGBClassifier` (which uses `scale_pos_weight`).
5. `evaluation.py:169` — calls `auc(recall, precision)` without importing `auc` (`F821` undefined name!).
6. `backend/app/ml/__init__.py:69-90` — `ModelPredictor.predict()` docstring promises `Tuple[int, float]` but returns a single `float`.
7. Both legacy `app/main.py:62` and `trainer.py` use unsafe `pickle.load` / `pickle.dump`.

## 4. Machine Learning Score Justification (10.0 / 25)

- **Strengths (+10.0):** End-to-end active scikit-learn `Pipeline` + `CalibratedClassifierCV`, clean schema validation (`Pydantic v2`), reproducible seeds, separate train/test RNG seeds, comprehensive evaluation metric function (PR-AUC, MCC, Brier, FPR/FNR), working inference inside `FraudDecisionEngine`.
- **Deductions (-15.0):** 100% synthetic toy-separable dataset (zero real-world fraud evidence), catastrophic failure on overlapping fraud & real-world probes (`$2,200` laptop = `99.97%` fraud, `5,000 JPY` = `100%` fraud), dropped `currency` feature, gitignored `.joblib`, 20-row dummy `creditcard.csv`, broken legacy `ModelTrainer`, no hyperparameter tuning, no temporal validation, no drift/monitoring.
