"""Currency policy: every amount is converted to USD before a rule or the model sees it.

The rates are fixed, approximate reference values chosen by hand for this demonstration. They are
not a market data feed. They only need to put amounts on a comparable scale, and training and
inference must share them, so the table version is recorded in the model metadata and an artifact
trained with a different table is refused.
"""

FX_TABLE_VERSION = "static-approx-1"

# US dollars per one unit of the currency (approximate).
USD_PER_UNIT: dict[str, float] = {
    "USD": 1.0,
    "EUR": 1.08,
    "GBP": 1.27,
    "CAD": 0.73,
    "AUD": 0.65,
    "INR": 0.012,
    "JPY": 0.0067,
}

# Domestic currency of countries whose currency is supported. Other countries are treated as
# "unknown", never as a mismatch.
COUNTRY_CURRENCY: dict[str, str] = {
    "US": "USD",
    "GB": "GBP",
    "CA": "CAD",
    "AU": "AUD",
    "IN": "INR",
    "JP": "JPY",
    **dict.fromkeys(
        ("DE", "FR", "ES", "IT", "NL", "BE", "AT", "IE", "PT", "FI", "GR"),
        "EUR",
    ),
}


def to_usd(amount: float, currency: str) -> float:
    """Convert a major-unit amount to USD, refusing unknown currencies instead of guessing."""
    try:
        return float(amount) * USD_PER_UNIT[currency]
    except KeyError:
        raise ValueError(f"Unsupported currency: {currency!r}") from None
