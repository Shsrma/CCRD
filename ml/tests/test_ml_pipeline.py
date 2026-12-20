"""Data generation, features, training protocol and artifact handling.

Training tests use a small dataset and write to a temporary directory, so they check the procedure,
not the quality of the model. Reported quality comes from ml/reports/evaluation_report.json.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ml.artifact_store import ArtifactError, load_artifact
from ml.datasets.synthetic_generator import SyntheticTransactionGenerator, temporal_split
from ml.feature_engineering.transformer import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    INPUT_FEATURES,
    NUMERIC_FEATURES,
    TransactionFeatureEngineer,
)
from ml.preprocessing.currency import USD_PER_UNIT, to_usd
from ml.training.train_product_model import recorded_choice, select_champion, train

FEATURES = list(INPUT_FEATURES)


@pytest.fixture(scope="module")
def data():
    return SyntheticTransactionGenerator(7, customers=1000).generate_dataset(
        6000, 0.05, label_noise=True
    )


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    paths = folder / "model.joblib", folder / "metadata.json"
    train(
        total_samples=4000,
        fraud_ratio=0.05,
        model_path=paths[0],
        metadata_path=paths[1],
        report_path=folder / "report.json",
        fixed=recorded_choice(),
    )
    return paths


class TestData:
    def test_reproducible(self):
        def make(seed):
            return SyntheticTransactionGenerator(seed, customers=100).generate_dataset(300, 0.1)

        pd.testing.assert_frame_equal(make(1), make(1))
        assert not make(1).equals(make(2))

    def test_imbalance_and_label_noise(self, data):
        assert data["true_fraud"].sum() == 300
        wrong = (data["is_fraud"] != data["true_fraud"]).sum()
        assert 0 < wrong < 40

    def test_no_single_feature_separates_the_classes(self, data):
        """The old generator gave fraud its own ranges, which made every model look perfect."""
        numeric = data[FEATURES].select_dtypes("number").drop(columns="amount")
        numeric["amount_usd"] = data["amount"] * data["currency"].map(USD_PER_UNIT)
        for column in numeric:
            auc = roc_auc_score(data["true_fraud"], numeric[column])
            assert 0.10 < auc < 0.90, column

    def test_both_classes_share_every_category(self, data):
        for column in ("country", "currency", "merchant_category"):
            fraud = set(data.loc[data["true_fraud"] == 1, column])
            legit = set(data.loc[data["true_fraud"] == 0, column])
            assert fraud == legit, column

    def test_temporal_split_has_no_overlap(self, data):
        older, newer = temporal_split(data)
        assert len(older) + len(newer) == len(data)
        assert older["event_time"].max() < newer["event_time"].min()
        assert not set(older["transaction_reference"]) & set(newer["transaction_reference"])


class TestFeatures:
    def row(self, **changes):
        base = {
            "amount": 100.0,
            "currency": "USD",
            "merchant_category": "retail",
            "transaction_hour": 12,
            "country": "US",
            "customer_age_days": 100,
            "transactions_last_hour": 0,
            "average_transaction_amount": 50.0,
            "failed_transactions_last_day": 0,
            "device_trust_score": 0.9,
        }
        return pd.DataFrame([{**base, **changes}])

    def transform(self, frame):
        return TransactionFeatureEngineer().fit(frame).transform(frame)

    def test_labels_and_generator_columns_never_reach_the_model(self, data):
        columns = set(self.transform(data).columns)
        assert not columns & {
            "is_fraud",
            "true_fraud",
            "scenario",
            "customer_id",
            "event_time",
            "transaction_reference",
        }
        assert set(NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES) <= columns

    def test_same_value_gives_same_features_in_any_currency(self):
        usd = self.transform(self.row(country="BR"))
        for currency, rate in USD_PER_UNIT.items():
            other = self.transform(
                self.row(
                    country="BR",
                    currency=currency,
                    amount=100 / rate,
                    average_transaction_amount=50 / rate,
                )
            )
            np.testing.assert_allclose(
                usd[NUMERIC_FEATURES].astype(float), other[NUMERIC_FEATURES].astype(float)
            )

    def test_unknown_currency_is_refused(self):
        with pytest.raises(ValueError, match="Unsupported currenc"):
            self.transform(self.row(currency="XXX"))
        with pytest.raises(ValueError, match="Unsupported currency"):
            to_usd(1, "XXX")

    def test_missing_or_null_input_is_refused(self):
        with pytest.raises(ValueError, match="Missing required features"):
            self.transform(self.row().drop(columns="amount"))
        with pytest.raises(ValueError, match="Null values"):
            self.transform(self.row(amount=None))

    def test_extreme_values_stay_finite(self):
        extreme = self.row(
            amount=1e9, currency="JPY", average_transaction_amount=0.0, customer_age_days=36500
        )
        assert np.isfinite(self.transform(extreme)[NUMERIC_FEATURES].astype(float)).all().all()


class TestTraining:
    def test_champion_is_the_simplest_within_one_standard_error(self):
        def result(mean):
            return {"cv_pr_auc_mean": mean, "cv_pr_auc_std": 0.02}

        close = {"simple": result(0.695), "complex": result(0.70)}
        clear = {"simple": result(0.60), "complex": result(0.70)}
        assert select_champion(close) == "simple"
        assert select_champion(clear) == "complex"

    def test_saved_model_gives_the_same_predictions(self, trained, data):
        first, metadata = load_artifact(*trained)
        second, _ = load_artifact(*trained)
        prob = first.predict_proba(data[FEATURES])[:, 1]
        np.testing.assert_array_equal(prob, second.predict_proba(data[FEATURES])[:, 1])
        assert ((prob >= 0) & (prob <= 1)).all()
        assert metadata["input_features"] == FEATURES
        # One row must score the same alone as in a batch, as the API scores one at a time.
        single = first.predict_proba(data[FEATURES].iloc[[3]])[0, 1]
        assert single == pytest.approx(prob[3])

    def test_unseen_category_is_tolerated(self, trained, data):
        model, _ = load_artifact(*trained)
        row = data[FEATURES].head(1).assign(merchant_category="something_new", country="ZZ")
        assert 0 <= model.predict_proba(row)[0, 1] <= 1

    def test_report_is_labelled_and_consistent(self, trained):
        report = json.loads((trained[0].parent / "report.json").read_text())
        assert "synthetic" in report["dataset_metadata"]["synthetic_disclaimer"]
        matrix = report["evaluation_metrics"]["confusion_matrix"]
        assert sum(matrix.values()) == report["dataset_metadata"]["test_samples"]
        assert report["threshold_config"]["low_risk_upper_bound"] < (
            report["threshold_config"]["medium_risk_upper_bound"]
        )


class TestArtifactChecks:
    @pytest.fixture
    def copy(self, trained, tmp_path):
        paths = tmp_path / "m.joblib", tmp_path / "m.json"
        for source, target in zip(trained, paths, strict=True):
            target.write_bytes(source.read_bytes())
        return paths

    def test_missing(self, tmp_path):
        with pytest.raises(ArtifactError, match="train_product_model"):
            load_artifact(tmp_path / "x", tmp_path / "y")

    def test_changed_model_is_refused_before_unpickling(self, copy, monkeypatch):
        def must_not_run(*_):
            raise AssertionError("the file was deserialised")

        monkeypatch.setattr(joblib, "load", must_not_run)
        copy[0].write_bytes(copy[0].read_bytes() + b"x")
        with pytest.raises(ArtifactError, match="checksum"):
            load_artifact(*copy)

    @pytest.mark.parametrize(
        "change",
        [
            {"input_features": ["amount"]},
            {"fx_table_version": "other"},
            {"sklearn_version": "0.1.0"},
            {"metadata_schema_version": 1},
            {"version": None},
        ],
    )
    def test_incompatible_metadata_is_refused(self, copy, change):
        metadata = json.loads(copy[1].read_text())
        copy[1].write_text(json.dumps({**metadata, **change}))
        with pytest.raises(ArtifactError, match="Retrain"):
            load_artifact(*copy)

    @pytest.mark.parametrize("content", ["{", "[]"])
    def test_broken_metadata_is_refused(self, copy, content):
        copy[1].write_text(content)
        with pytest.raises(ArtifactError):
            load_artifact(*copy)


def test_installed_model_matches_the_published_report():
    """Documentation quotes the report, so the model in use must be the one it describes."""
    from ml.training.train_product_model import REPORT_PATH

    _, metadata = load_artifact()
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert metadata["hyperparameters"] == report["hyperparameters"]
    for metric in ("pr_auc", "roc_auc", "brier_score"):
        expected = pytest.approx(report["evaluation_metrics"][metric], abs=0.02)
        assert metadata["evaluation_metrics"][metric] == expected, metric
