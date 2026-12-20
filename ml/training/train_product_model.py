"""Train, evaluate and save the CCRD fraud model.

    python -m ml.training.train_product_model                  full search, updates the report
    python -m ml.training.train_product_model --reuse-params   rebuild the model in the report

``--reuse-params`` skips only the search: it trains the model type and hyperparameters recorded in
the evaluation report on the same data, so it gives the same model much faster.

Protocol:

1. The newest 20% of transactions is held out as a temporal test set and plays no part in any choice.
2. Candidates are tuned with stratified cross-validation on the rest, by PR-AUC.
3. The simplest candidate within one standard error of the best is selected.
4. The calibration method and decision thresholds are chosen from out-of-fold predictions.
5. The chosen system is evaluated on the test set.

Feature engineering is inside the pipeline, so each fold fits it on its own training part only.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ml.artifact_store import METADATA_PATH, MODEL_PATH, save_artifact
from ml.datasets.synthetic_generator import (
    SYNTHETIC_DATA_DISCLAIMER,
    SyntheticTransactionGenerator,
    temporal_split,
)
from ml.evaluation.hybrid import (
    COSTS,
    REVIEW_CATCH_RATE,
    choose_thresholds,
    decision_metrics,
    evaluate_rules,
    hybrid_scores,
    previous_policy_scores,
)
from ml.evaluation.metrics import (
    calibration_table,
    evaluate_fraud_model,
    pr_auc_interval,
    threshold_table,
)
from ml.evaluation.probes import PROBES
from ml.feature_engineering.transformer import (
    INPUT_FEATURES,
    TransactionFeatureEngineer,
    build_preprocessor,
)

MODEL_VERSION = "2.0.0"
REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "evaluation_report.json"
EVALUATION_CONTEXT = "Synthetic data, temporal hold-out (newest 20% of transactions)"
FEATURES = list(INPUT_FEATURES)


def build_pipeline(classifier: Any) -> Pipeline:
    return Pipeline(
        [
            ("engineer", TransactionFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def candidates(seed: int) -> Dict[str, Dict[str, Any]]:
    """Candidates and search spaces, ordered from simplest to most complex.

    Classes are not re-weighted: that inflates probabilities, and the thresholds already encode the
    cost of each kind of error.
    """
    return {
        "logistic_regression": {
            "model": LogisticRegression(max_iter=2000),
            "space": {"classifier__alpha": [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0]},
        },
        "random_forest": {
            "model": RandomForestClassifier(n_estimators=200, random_state=seed),
            "space": {
                "classifier__max_depth": [6, 10, 14, None],
                "classifier__min_samples_leaf": [2, 5, 10, 20],
                "classifier__max_features": ["sqrt", 0.5],
            },
        },
        "xgboost": {
            "model": XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=1),
            "space": {
                "classifier__n_estimators": [100, 200, 400],
                "classifier__max_depth": [2, 3, 4, 6],
                "classifier__learning_rate": [0.03, 0.06, 0.1],
                "classifier__min_child_weight": [1, 5, 10],
                "classifier__subsample": [0.8, 1.0],
            },
        },
    }


def recorded_choice(report_path: Path = REPORT_PATH) -> Dict[str, Dict[str, Any]]:
    """Model name and hyperparameters of the last full search."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {report["model_name"]: report["hyperparameters"]}


def tune(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int,
    n_iter: int,
    fixed: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Dict[str, Any]]:
    """Cross-validate every candidate, or only the ``fixed`` model and hyperparameters."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for name, spec in candidates(seed).items():
        space = spec["space"]
        if fixed is not None:
            if name not in fixed:
                continue
            space = {f"classifier__{key}": [value] for key, value in fixed[name].items()}
        size = int(np.prod([len(values) for values in space.values()]))
        search = RandomizedSearchCV(
            build_pipeline(spec["model"]),
            space,
            n_iter=min(n_iter, size),
            scoring="average_precision",
            cv=folds,
            random_state=seed,
            n_jobs=-1,
        ).fit(X, y)
        best = search.best_index_
        results[name] = {
            "estimator": search.best_estimator_,
            "params": {k.split("__")[1]: v for k, v in search.best_params_.items()},
            "cv_pr_auc_mean": round(float(search.cv_results_["mean_test_score"][best]), 4),
            "cv_pr_auc_std": round(float(search.cv_results_["std_test_score"][best]), 4),
        }
        print(f"    {name}: CV PR-AUC {results[name]['cv_pr_auc_mean']:.4f}")
    return results


def select_champion(results: Dict[str, Dict[str, Any]], folds: int = 5) -> str:
    """Simplest model within one standard error of the best; ``results`` is ordered by simplicity."""
    best = max(results.values(), key=lambda r: r["cv_pr_auc_mean"])
    floor = best["cv_pr_auc_mean"] - best["cv_pr_auc_std"] / np.sqrt(folds)
    return next(name for name, r in results.items() if r["cv_pr_auc_mean"] >= floor)


def calibrated(estimator: Any, method: str) -> CalibratedClassifierCV:
    # ensemble=False keeps one model plus one calibrator: a smaller file and faster inference.
    return CalibratedClassifierCV(estimator, method=method, cv=5, ensemble=False)


def choose_calibration(
    estimator: Any, X: pd.DataFrame, y: np.ndarray, seed: int
) -> tuple[str, np.ndarray, Dict[str, Any]]:
    """Compare calibration methods by out-of-fold log loss."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    predictions, comparison = {}, {}
    for method in ("sigmoid", "isotonic"):
        prob = cross_val_predict(
            calibrated(estimator, method), X, y, cv=folds, method="predict_proba", n_jobs=-1
        )[:, 1]
        predictions[method] = prob
        comparison[method] = {
            "log_loss": round(float(log_loss(y, prob)), 5),
            "brier_score": round(float(brier_score_loss(y, prob)), 5),
        }
    method = min(comparison, key=lambda m: comparison[m]["log_loss"])
    return method, predictions[method], comparison


def recall_by_scenario(test: pd.DataFrame, scores: np.ndarray, low: float, high: float) -> Dict:
    """Routing per generating scenario, using the true label."""
    result = {}
    for scenario, index in test.groupby("scenario").indices.items():
        group = scores[index]
        result[str(scenario)] = {
            "is_fraud": bool(test["true_fraud"].iloc[index[0]]),
            "count": int(len(index)),
            "approved": round(float((group < low).mean()), 4),
            "reviewed": round(float(((group >= low) & (group < high)).mean()), 4),
            "declined": round(float((group >= high).mean()), 4),
        }
    return result


def legitimate_by_group(
    test: pd.DataFrame, scores: np.ndarray, column: str, low: float, high: float
) -> Dict:
    """How often good customers are reviewed or declined, per country or currency."""
    result = {}
    legit = (test["true_fraud"] == 0).to_numpy()
    for value in sorted(test[column].unique()):
        group = scores[legit & (test[column] == value).to_numpy()]
        result[str(value)] = {
            "count": int(len(group)),
            "reviewed": round(float(((group >= low) & (group < high)).mean()), 4),
            "declined": round(float((group >= high).mean()), 4),
        }
    return result


def score_probes(model: Any, low: float, high: float) -> list[Dict[str, Any]]:
    frame = pd.DataFrame([{"transaction_reference": "probe_case", **p["fields"]} for p in PROBES])
    prob = model.predict_proba(frame[FEATURES])[:, 1]
    scores = hybrid_scores(prob, evaluate_rules(frame))
    rows = []
    for probe, p, score in zip(PROBES, prob, scores, strict=True):
        action = "DECLINE" if score >= high else "REVIEW" if score >= low else "APPROVE"
        unwanted = "DECLINE" if probe["expectation"] == "not_declined" else "APPROVE"
        rows.append(
            {
                "case": probe["name"],
                "expectation": probe["expectation"],
                "ml_probability": round(float(p), 4),
                "hybrid_score": float(score),
                "action": action,
                "met": action != unwanted,
            }
        )
    return rows


def train(
    total_samples: int = 40_000,
    fraud_ratio: float = 0.025,
    seed: int = 42,
    n_iter: int = 12,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    report_path: Path | None = REPORT_PATH,
    fixed: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Run the protocol described above and return the saved metadata."""
    print(f"[1/5] Generating {total_samples} synthetic transactions")
    data = SyntheticTransactionGenerator(seed).generate_dataset(
        total_samples, fraud_ratio, label_noise=True
    )
    dev, test = temporal_split(data)
    X_dev, y_dev = dev[FEATURES], dev["is_fraud"].to_numpy()
    X_test, y_test = test[FEATURES], test["is_fraud"].to_numpy()

    print("[2/5] Tuning candidates with stratified cross-validation")
    results = tune(X_dev, y_dev, seed, n_iter, fixed)
    champion = select_champion(results)
    estimator = results[champion]["estimator"]
    print(f"    selected: {champion}")

    print("[3/5] Calibration and thresholds from out-of-fold predictions")
    method, oof, calibration = choose_calibration(estimator, X_dev, y_dev, seed)
    low, high = choose_thresholds(y_dev, hybrid_scores(oof, evaluate_rules(dev)))
    model = calibrated(estimator, method).fit(X_dev, y_dev)

    print("[4/5] Evaluating on the temporal test set")
    prob = model.predict_proba(X_test)[:, 1]
    rules = evaluate_rules(test)
    hybrid = hybrid_scores(prob, rules)
    ml_metrics = {
        **evaluate_fraud_model(y_test, (prob >= high).astype(int), prob),
        "decision_threshold": high,
    }

    for result in results.values():
        test_prob = result.pop("estimator").predict_proba(X_test)[:, 1]
        result["test_pr_auc"] = round(float(average_precision_score(y_test, test_prob)), 4)

    past_first = TimeSeriesSplit(n_splits=4)  # dev is ordered by time
    temporal_cv = cross_val_score(
        estimator, X_dev, y_dev, cv=past_first, scoring="average_precision", n_jobs=-1
    )
    r_train, r_test = train_test_split(
        data, test_size=0.2, stratify=data["is_fraud"], random_state=seed
    )
    random_model = calibrated(estimator, method).fit(r_train[FEATURES], r_train["is_fraud"])
    random_prob = random_model.predict_proba(r_test[FEATURES])[:, 1]

    dataset_metadata = {
        "total_samples": int(len(data)),
        "train_samples": int(len(dev)),
        "test_samples": int(len(test)),
        "fraud_ratio": fraud_ratio,
        "random_seed": seed,
        "label_noise": True,
        "synthetic_disclaimer": SYNTHETIC_DATA_DISCLAIMER,
    }
    metadata = {
        "model_name": champion,
        "model_type": f"{champion} with {method} calibration",
        "version": MODEL_VERSION,
        "training_timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "hyperparameters": results[champion]["params"],
        "dataset_metadata": dataset_metadata,
        "threshold_config": {"low_risk_upper_bound": low, "medium_risk_upper_bound": high},
        "evaluation_context": EVALUATION_CONTEXT,
        "evaluation_metrics": ml_metrics,
    }
    report = {
        **metadata,
        "pr_auc_95_interval": pr_auc_interval(y_test, prob, seed),
        "pr_auc_of_random_guessing": round(float(y_test.mean()), 4),
        "candidate_comparison": results,
        "calibration_comparison_out_of_fold": calibration,
        "calibration_on_test": calibration_table(y_test, prob),
        "model_only_thresholds": threshold_table(
            y_test, prob, sorted({0.05, 0.1, 0.2, 0.3, 0.5, 0.7, low, high})
        ),
        "cost_assumptions_usd": {**COSTS, "review_catch_rate": REVIEW_CATCH_RATE},
        "hybrid_decisions": {
            "selected_thresholds": decision_metrics(y_test, hybrid, low, high),
            "tenant_default_thresholds_0.30_0.70": decision_metrics(y_test, hybrid, 0.30, 0.70),
            "previous_rule_policy_0.30_0.70": decision_metrics(
                y_test, previous_policy_scores(prob, rules), 0.30, 0.70
            ),
            "rules_only_0.30_0.70": decision_metrics(
                y_test,
                np.array([hybrid_rules_only(outcome) for outcome in rules]),
                0.30,
                0.70,
            ),
        },
        "hybrid_by_scenario": recall_by_scenario(test, hybrid, low, high),
        "legitimate_by_country": legitimate_by_group(test, hybrid, "country", low, high),
        "legitimate_by_currency": legitimate_by_group(test, hybrid, "currency", low, high),
        "temporal_cv_pr_auc": [round(float(s), 4) for s in temporal_cv],
        "random_split_metrics": evaluate_fraud_model(
            r_test["is_fraud"].to_numpy(), (random_prob >= high).astype(int), random_prob
        ),
        "probes": score_probes(model, low, high),
    }

    print("[5/5] Saving")
    saved = save_artifact(model, metadata, model_path, metadata_path)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done: {champion}, test PR-AUC {ml_metrics['pr_auc']:.3f}, "
        f"ROC-AUC {ml_metrics['roc_auc']:.3f}, thresholds {low}/{high}"
    )
    return saved


def hybrid_rules_only(outcome: Any) -> float:
    from app.fraud_engine.scoring import combine_scores

    results, boost = outcome
    return combine_scores(None, results, boost)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CCRD fraud model on synthetic data.")
    parser.add_argument(
        "--reuse-params",
        action="store_true",
        help="skip the search and use the hyperparameters in the evaluation report",
    )
    if parser.parse_args().reuse_params:
        train(report_path=None, fixed=recorded_choice())
    else:
        train()


if __name__ == "__main__":
    main()
