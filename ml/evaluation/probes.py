"""Hand-written sanity cases, scored after training and never used for training or tuning."""

from typing import Any, Dict, List

_BASE: Dict[str, Any] = {
    "currency": "USD",
    "merchant_category": "retail",
    "transaction_hour": 15,
    "country": "US",
    "customer_age_days": 800,
    "transactions_last_hour": 0,
    "average_transaction_amount": 60.0,
    "failed_transactions_last_day": 0,
    "device_trust_score": 0.90,
}


def _case(name: str, expectation: str, **fields: Any) -> Dict[str, Any]:
    return {"name": name, "expectation": expectation, "fields": {**_BASE, **fields}}


# expectation "not_declined": a good customer must not be blocked, although a review is acceptable.
# expectation "not_approved": clear fraud must not pass silently.
PROBES: List[Dict[str, Any]] = [
    _case(
        "Legitimate $2,200 laptop",
        "not_declined",
        amount=2200,
        merchant_category="electronics",
        transactions_last_hour=1,
        average_transaction_amount=150,
    ),
    _case(
        "Legitimate hotel in France",
        "not_declined",
        amount=620,
        currency="EUR",
        country="FR",
        merchant_category="travel",
        transaction_hour=21,
        average_transaction_amount=140,
    ),
    _case(
        "5,000 JPY groceries",
        "not_declined",
        amount=5000,
        currency="JPY",
        country="JP",
        merchant_category="grocery",
        average_transaction_amount=4500,
    ),
    _case(
        "2,500 INR groceries",
        "not_declined",
        amount=2500,
        currency="INR",
        country="IN",
        merchant_category="grocery",
        average_transaction_amount=2200,
    ),
    _case(
        "Legitimate $6,500 trip",
        "not_declined",
        amount=6500,
        merchant_category="travel",
        average_transaction_amount=400,
        customer_age_days=1500,
    ),
    _case("Retail purchase in Brazil", "not_declined", amount=60, country="BR"),
    _case(
        "Card testing burst",
        "not_approved",
        amount=12,
        merchant_category="digital_goods",
        transaction_hour=3,
        customer_age_days=30,
        transactions_last_hour=9,
        failed_transactions_last_day=4,
        device_trust_score=0.12,
    ),
    _case(
        "Night account takeover",
        "not_approved",
        amount=3500,
        merchant_category="electronics",
        transaction_hour=3,
        failed_transactions_last_day=2,
        device_trust_score=0.10,
    ),
    _case(
        "New account crypto purchase",
        "not_approved",
        amount=1500,
        merchant_category="crypto",
        customer_age_days=2,
        average_transaction_amount=900,
        transactions_last_hour=1,
        device_trust_score=0.28,
    ),
]
