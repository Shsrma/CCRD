"""Pure hybrid-score synthesis, shared by the live engine and the offline evaluation."""

from typing import Optional, Sequence

from app.rules_engine.base import RuleResult

# An ML probability at or above this corroborates a rule.
ML_CORROBORATION = 0.30
# Minimum score when a HIGH rule is corroborated by another rule or by the model.
CORROBORATED_FLOOR = 0.75
# Minimum score when a HIGH rule is the only evidence: a person should look at it.
UNCORROBORATED_FLOOR = 0.35


def combine_scores(
    ml_probability: Optional[float], rule_results: Sequence[RuleResult], rule_boost: float
) -> float:
    """Combine the ML probability with the deterministic rules into one score in [0, 1].

    ``ml_probability`` is None when no model is available; the rule signal is then used alone.

    A HIGH rule used to force a decline by itself, so one signal such as "the amount is large" or
    "three mistyped PINs" blocked real customers. A lone HIGH rule now asks for a review, and a
    decline needs a second rule or the model to agree.
    """
    ml = rule_boost if ml_probability is None else ml_probability

    if any(r.severity == "HIGH" for r in rule_results):
        model_agrees = ml_probability is not None and ml_probability >= ML_CORROBORATION
        if len(rule_results) >= 2 or model_agrees:
            score = max(CORROBORATED_FLOOR, ml + rule_boost)
        else:
            score = max(UNCORROBORATED_FLOOR, ml)
    else:
        score = max(ml, ml * 0.70 + rule_boost * 0.30)

    return round(min(1.0, float(score)), 4)
