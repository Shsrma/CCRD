"""Saving and loading the trained model together with the metadata that makes it trustworthy.

joblib files are pickles, so loading one executes code. The loader checks the SHA-256 recorded at
training time before deserialising, and refuses artifacts whose features, FX table or scikit-learn
version do not match the running code. The hash detects corruption and mismatched files; it is not
protection against someone who can rewrite both files.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import sklearn

from ml.feature_engineering.transformer import INPUT_FEATURES
from ml.preprocessing.currency import FX_TABLE_VERSION

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "product_fraud_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

METADATA_SCHEMA_VERSION = 2
TRAIN_COMMAND = "python -m ml.training.train_product_model"


class ArtifactError(RuntimeError):
    """The model artifact is missing, corrupt or incompatible."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


def runtime_fingerprint() -> dict[str, Any]:
    """Facts about the running code that an artifact has to match."""
    return {
        "metadata_schema_version": METADATA_SCHEMA_VERSION,
        "input_features": list(INPUT_FEATURES),
        "fx_table_version": FX_TABLE_VERSION,
        "sklearn_version": sklearn.__version__,
    }


def save_artifact(
    model: Any,
    metadata: dict[str, Any],
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, Any]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)
    full = {**metadata, **runtime_fingerprint(), "artifact_sha256": _sha256(model_path)}
    metadata_path.write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    return full


def _check_compatible(metadata: dict[str, Any]) -> None:
    expected = runtime_fingerprint()
    for key in ("metadata_schema_version", "input_features", "fx_table_version"):
        if metadata.get(key) != expected[key]:
            raise ArtifactError(
                f"Model metadata does not match this code ({key}). Retrain the model"
            )
    trained_with = str(metadata.get("sklearn_version", ""))
    if _minor(trained_with) != _minor(sklearn.__version__):
        raise ArtifactError(
            f"Model was trained with scikit-learn {trained_with or 'unknown'}, "
            f"but {sklearn.__version__} is installed. Retrain the model"
        )
    if not metadata.get("version"):
        raise ArtifactError("Model metadata has no version. Retrain the model")


def load_artifact(
    model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH
) -> tuple[Any, dict[str, Any]]:
    """Return ``(model, metadata)`` or raise ArtifactError saying why it cannot be used."""
    if not model_path.exists() or not metadata_path.exists():
        raise ArtifactError(f"Model artifact not found. Generate it with `{TRAIN_COMMAND}`")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ArtifactError("Model metadata is not valid JSON. Retrain the model") from exc
    if not isinstance(metadata, dict):
        raise ArtifactError("Model metadata is not a JSON object. Retrain the model")

    _check_compatible(metadata)
    if _sha256(model_path) != metadata.get("artifact_sha256"):
        raise ArtifactError("Model file does not match the checksum in its metadata")
    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ArtifactError(f"Model file could not be loaded ({type(exc).__name__})") from exc
    if not hasattr(model, "predict_proba"):
        raise ArtifactError("Model file does not contain a probabilistic classifier")
    return model, metadata
