"""Synthetic transaction generator with deliberately overlapping classes.

DISCLAIMER: every record is synthetic. Scores obtained on this data describe how well a model
recovers the assumptions written below. They are not evidence of real-world fraud detection.

Design rules:

* Both classes are drawn from the same pool of customers, countries and currencies.
* No feature range belongs to one class only. Legitimate customers also buy laptops, travel, mistype
  PINs, use new phones and shop in bursts; some fraud looks almost ordinary.
* The share of evasive fraud grows over time, so a temporal split is harder than a random one.
* Optional label noise imitates undetected fraud and mistaken disputes.

``scenario``, ``customer_id`` and ``event_time`` describe how a row was made. They are for splitting
and analysis only and must never be used as model inputs.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from ml.preprocessing.currency import COUNTRY_CURRENCY, USD_PER_UNIT

SYNTHETIC_DATA_DISCLAIMER = (
    "All data is synthetic and was generated for demonstration. It contains no real cardholder, "
    "payment or banking information, and results on it do not indicate real-world performance."
)

CATEGORIES = [
    "retail",
    "grocery",
    "travel",
    "electronics",
    "digital_goods",
    "gaming",
    "crypto",
    "transfer",
]
COUNTRIES = ["US", "GB", "DE", "CA", "FR", "IN", "AU", "JP", "BR", "MX"]
COUNTRY_PROBS = [0.45, 0.10, 0.08, 0.07, 0.06, 0.10, 0.05, 0.05, 0.02, 0.02]

# Waking-hours curve, peaking in the afternoon.
_DAY_WEIGHTS = np.array(
    [1, 0.5, 0.3, 0.2, 0.2, 0.5, 1, 2, 4, 6, 7, 8, 8.5, 8, 7.5, 8, 8.5, 9, 8, 6, 5, 4, 2.5, 1.5]
)
_DAY_PROBS = _DAY_WEIGHTS / _DAY_WEIGHTS.sum()

START_TIME = datetime(2025, 1, 1)
PERIOD_DAYS = 180

# Share of fraud wrongly recorded as legitimate, and of legitimate wrongly recorded as fraud.
UNDETECTED_FRAUD_RATE = 0.03
FALSE_DISPUTE_RATE = 0.0005


class SyntheticTransactionGenerator:
    """Reproducible generator: the same seed and arguments give the same data."""

    def __init__(self, random_seed: int = 42, customers: int = 4000):
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self._customers = [self._new_customer(i) for i in range(customers)]

    # --- Customers and shared helpers ------------------------------------------------------------

    def _new_customer(self, customer_id: int) -> Dict[str, Any]:
        rng = self.rng
        country = str(rng.choice(COUNTRIES, p=COUNTRY_PROBS))
        is_new = rng.random() < 0.08
        return {
            "id": customer_id,
            "country": country,
            "currency": COUNTRY_CURRENCY.get(country, "USD"),
            "average_usd": float(np.clip(rng.lognormal(3.9, 0.7), 5, 2000)),
            "initial_age_days": int(rng.integers(0, 30) if is_new else rng.integers(30, 2500)),
            "device_trust": float(rng.beta(7, 2)),
            # Shift workers and night owls.
            "hour_shift": int(rng.integers(8, 14)) if rng.random() < 0.08 else 0,
        }

    def _choose(self, values, probs=None):
        return self.rng.choice(values, p=probs)

    def _count(self, probs) -> int:
        return int(self.rng.choice(len(probs), p=probs))

    def _hour(self, customer: Dict[str, Any]) -> int:
        return int((self.rng.choice(24, p=_DAY_PROBS) + customer["hour_shift"]) % 24)

    def _trust(self, customer: Dict[str, Any]) -> float:
        if self.rng.random() < 0.08:  # new phone, VPN or private browsing
            return float(self.rng.uniform(0.08, 0.60))
        return float(customer["device_trust"] + self.rng.normal(0, 0.06))

    def _finish(
        self,
        tx_id: int,
        label: int,
        scenario: str,
        customer: Dict[str, Any],
        day: float,
        amount_usd: float,
        average_usd: float,
        category: str,
        velocity: int,
        failures: int,
        trust: float,
        hour: int,
        country: str | None = None,
        currency: str | None = None,
        age_days: int | None = None,
    ) -> Dict[str, Any]:
        country = country or customer["country"]
        currency = currency or customer["currency"]
        rate = USD_PER_UNIT[currency]
        digits = 0 if currency == "JPY" else 2
        smallest = 1.0 if currency == "JPY" else 0.5
        age = customer["initial_age_days"] + int(day) if age_days is None else age_days
        return {
            "transaction_reference": f"tx_{tx_id:08d}_{int(self.rng.integers(16**6)):06x}",
            "amount": max(smallest, round(min(amount_usd, 50_000.0) / rate, digits)),
            "currency": currency,
            "merchant_category": category,
            "transaction_hour": hour,
            "country": country,
            "customer_age_days": age,
            "transactions_last_hour": velocity,
            "average_transaction_amount": max(smallest, round(average_usd / rate, digits)),
            "failed_transactions_last_day": failures,
            "device_trust_score": round(float(np.clip(trust, 0.01, 0.99)), 3),
            "event_time": START_TIME + timedelta(days=int(day), hours=hour),
            "customer_id": customer["id"],
            "scenario": scenario,
            "is_fraud": label,
        }

    def _context(self) -> Tuple[Dict[str, Any], float]:
        customer = self._customers[int(self.rng.integers(len(self._customers)))]
        return customer, float(self.rng.uniform(0, PERIOD_DAYS))

    # --- Legitimate behaviour --------------------------------------------------------------------

    def generate_legitimate_transaction(self, tx_id: int) -> Dict[str, Any]:
        rng = self.rng
        customer, day = self._context()
        average = customer["average_usd"]
        scenario = str(
            self._choose(["routine", "high_value", "travel", "burst"], [0.86, 0.04, 0.06, 0.04])
        )
        row: Dict[str, Any] = {
            "amount_usd": average * rng.lognormal(0.0, 0.6),
            "category": str(
                self._choose(CATEGORIES, [0.31, 0.27, 0.09, 0.10, 0.09, 0.05, 0.04, 0.05])
            ),
            "velocity": self._count([0.80, 0.14, 0.04, 0.015, 0.005]),
            "failures": self._count([0.90, 0.07, 0.02, 0.007, 0.003]),
            "trust": self._trust(customer),
            "hour": self._hour(customer),
        }
        if scenario == "high_value":  # laptop, furniture, flights, tuition
            row["amount_usd"] = max(400.0, average * rng.lognormal(np.log(12), 0.7))
            row["category"] = str(
                self._choose(["electronics", "travel", "retail", "transfer"], [0.4, 0.3, 0.2, 0.1])
            )
        elif scenario == "travel":
            country = str(self._choose([c for c in COUNTRIES if c != customer["country"]]))
            pays_local = country in COUNTRY_CURRENCY and rng.random() < 0.75
            row.update(
                country=country,
                currency=COUNTRY_CURRENCY[country] if pays_local else customer["currency"],
                amount_usd=average * rng.lognormal(0.6, 0.8),
                category=str(
                    self._choose(
                        ["travel", "retail", "grocery", "electronics"], [0.5, 0.25, 0.2, 0.05]
                    )
                ),
                hour=int(rng.integers(0, 24)),
            )
        elif scenario == "burst":  # holiday shopping, several baskets
            row["velocity"] = int(rng.integers(3, 9))
        return self._finish(tx_id, 0, scenario, customer, day, average_usd=average, **row)

    # --- Fraud -----------------------------------------------------------------------------------

    def generate_fraudulent_transaction(self, tx_id: int) -> Dict[str, Any]:
        rng = self.rng
        customer, day = self._context()
        average = customer["average_usd"]
        evasive = 0.15 + 0.20 * day / PERIOD_DAYS  # fraudsters adapt over the period
        others = np.array([0.29, 0.34, 0.21, 0.16]) * (1 - evasive)
        scenario = str(
            self._choose(
                ["card_testing", "account_takeover", "new_account", "transfer_funnel", "evasive"],
                [*others, 1 - others.sum()],
            )
        )
        row: Dict[str, Any] = {"hour": int(rng.integers(0, 24)), "average_usd": average}

        if scenario == "card_testing":
            row.update(
                amount_usd=rng.lognormal(np.log(6), 0.9),
                velocity=int(1 + rng.poisson(4)),
                failures=int(rng.poisson(2)),
                trust=rng.beta(2.5, 4),
                category=str(self._choose(["digital_goods", "retail", "gaming"])),
            )
        elif scenario == "account_takeover":
            row.update(
                amount_usd=average * rng.lognormal(np.log(6), 0.8),
                velocity=self._count([0.35, 0.30, 0.20, 0.10, 0.05]),
                failures=int(rng.poisson(0.9)),
                trust=rng.beta(2.2, 4),
                hour=int(rng.integers(0, 6)) if rng.random() < 0.4 else self._hour(customer),
                category=str(
                    self._choose(["electronics", "travel", "crypto", "digital_goods", "retail"])
                ),
            )
            if rng.random() < 0.25:
                row["country"] = str(self._choose(COUNTRIES))
        elif scenario == "new_account":
            amount = rng.lognormal(np.log(350), 0.8)
            row.update(
                amount_usd=amount,
                average_usd=amount * rng.uniform(0.3, 1.1),
                velocity=self._count([0.35, 0.35, 0.20, 0.10]),
                failures=int(rng.poisson(0.6)),
                trust=rng.beta(3, 3.5),
                age_days=int(rng.integers(0, 25)),
                category=str(self._choose(["crypto", "electronics", "digital_goods", "gaming"])),
            )
        elif scenario == "transfer_funnel":
            row.update(
                amount_usd=average * rng.lognormal(np.log(4), 0.7),
                velocity=int(rng.poisson(2.5)),
                failures=int(rng.poisson(0.5)),
                trust=rng.beta(3, 3.5),
                category=str(self._choose(["transfer", "crypto"])),
            )
        else:  # evasive: normal hours, modest amounts, a plausible device
            row.update(
                amount_usd=average * rng.lognormal(np.log(2), 0.6),
                velocity=self._count([0.65, 0.25, 0.10]),
                failures=self._count([0.80, 0.15, 0.05]),
                trust=rng.beta(5, 3),
                hour=self._hour(customer),
                category=str(
                    self._choose(CATEGORIES, [0.20, 0.05, 0.10, 0.25, 0.18, 0.08, 0.07, 0.07])
                ),
            )
        return self._finish(tx_id, 1, scenario, customer, day, **row)

    # --- Datasets --------------------------------------------------------------------------------

    def generate_dataset(
        self, total_samples: int = 50_000, fraud_ratio: float = 0.025, label_noise: bool = False
    ) -> pd.DataFrame:
        """Generate a shuffled dataset. ``is_fraud`` is the recorded label."""
        num_fraud = round(total_samples * fraud_ratio)
        num_legit = total_samples - num_fraud
        rows = [self.generate_legitimate_transaction(i) for i in range(num_legit)]
        rows += [self.generate_fraudulent_transaction(num_legit + i) for i in range(num_fraud)]
        df = pd.DataFrame(rows)
        df["true_fraud"] = df["is_fraud"]
        if label_noise:
            draw = self.rng.random(len(df))
            undetected = (df["true_fraud"] == 1) & (draw < UNDETECTED_FRAUD_RATE)
            disputed = (df["true_fraud"] == 0) & (draw < FALSE_DISPUTE_RATE)
            df.loc[undetected, "is_fraud"] = 0
            df.loc[disputed, "is_fraud"] = 1
        df = df.sample(frac=1.0, random_state=self.random_seed).reset_index(drop=True)
        df.attrs["disclaimer"] = SYNTHETIC_DATA_DISCLAIMER
        return df


def temporal_split(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split so that every training row is strictly older than every test row."""
    cutoff = df["event_time"].quantile(1 - test_size)
    ordered = df.sort_values("event_time", kind="stable")
    train = ordered[ordered["event_time"] < cutoff]
    test = ordered[ordered["event_time"] >= cutoff]
    return train.reset_index(drop=True), test.reset_index(drop=True)
