"""Feature engineering shared by training and inference.

The whole transformation is part of the serialized pipeline, so the two can never diverge.

Design notes:

* Amounts are converted to USD first. Raw foreign amounts never reach the model.
* ``country`` is used only to derive ``currency_mismatch``. A one-hot country would teach the model
  that some nationalities are riskier, which here would only echo the generator's own sampling.
* Counts and amounts are passed as smooth log features. The earlier version used hard flags whose
  cut-offs copied the synthetic generator's own boundaries and so leaked the label.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.preprocessing.currency import COUNTRY_CURRENCY, USD_PER_UNIT

# The model's input contract: the raw fields of a B2BTransaction, in this order.
INPUT_FEATURES = (
    "amount",
    "currency",
    "merchant_category",
    "transaction_hour",
    "country",
    "customer_age_days",
    "transactions_last_hour",
    "average_transaction_amount",
    "failed_transactions_last_day",
    "device_trust_score",
)

HIGH_RISK_CATEGORIES = frozenset({"crypto", "gaming", "digital_goods", "transfer"})
NIGHT_HOURS = frozenset({0, 1, 2, 3, 4, 5})

NUMERIC_FEATURES = [
    "log_amount",
    "log_average_amount",
    "log_amount_ratio",
    "hour_sin",
    "hour_cos",
    "log_customer_age",
    "log_velocity",
    "log_failures",
    "device_trust_score",
]
BINARY_FEATURES = ["is_night_transaction", "is_high_risk_category", "currency_mismatch"]
CATEGORICAL_FEATURES = ["merchant_category"]


class TransactionFeatureEngineer(TransformerMixin, BaseEstimator):
    """Derive interpretable risk features from raw transaction attributes."""

    def fit(self, X: pd.DataFrame, y=None) -> "TransactionFeatureEngineer":
        self._validate(X)
        self.n_features_in_ = X.shape[1]
        return self

    @staticmethod
    def _validate(X: pd.DataFrame) -> None:
        missing = [c for c in INPUT_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        with_nulls = [c for c in INPUT_FEATURES if X[c].isna().any()]
        if with_nulls:
            raise ValueError(f"Null values in required features: {with_nulls}")
        unsupported = set(X["currency"].unique()) - set(USD_PER_UNIT)
        if unsupported:
            raise ValueError(f"Unsupported currencies: {sorted(map(str, unsupported))}")

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        df = X.loc[:, list(INPUT_FEATURES)].copy()

        rate = df["currency"].map(USD_PER_UNIT).astype(float)
        df["amount_usd"] = df["amount"].astype(float) * rate
        df["average_amount_usd"] = df["average_transaction_amount"].astype(float) * rate

        df["log_amount"] = np.log1p(df["amount_usd"])
        df["log_average_amount"] = np.log1p(df["average_amount_usd"])
        # The +1 USD keeps the ratio finite for customers without any history.
        df["amount_to_avg_ratio"] = df["amount_usd"] / (df["average_amount_usd"] + 1.0)
        df["log_amount_ratio"] = np.log(df["amount_to_avg_ratio"] + 0.01)

        angle = 2 * np.pi * df["transaction_hour"].astype(float) / 24
        df["hour_sin"] = np.sin(angle)
        df["hour_cos"] = np.cos(angle)
        df["is_night_transaction"] = df["transaction_hour"].isin(NIGHT_HOURS).astype(int)

        df["log_customer_age"] = np.log1p(df["customer_age_days"].astype(float))
        df["log_velocity"] = np.log1p(df["transactions_last_hour"].astype(float))
        df["log_failures"] = np.log1p(df["failed_transactions_last_day"].astype(float))

        category = df["merchant_category"].astype(str)
        df["is_high_risk_category"] = category.isin(HIGH_RISK_CATEGORIES).astype(int)

        domestic = df["country"].map(COUNTRY_CURRENCY)
        df["currency_mismatch"] = (domestic.notna() & (domestic != df["currency"])).astype(int)
        return df


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric features, pass binary flags through and one-hot encode the category."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
