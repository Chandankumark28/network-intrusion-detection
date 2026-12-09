import os
from pathlib import Path

import pytest

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("NIDS_MODELS_DIR", ROOT / "models"))
MODELS_READY = all((MODELS_DIR / f).exists() for f in (
    "preprocessor.joblib", "random_forest.joblib", "tf_dnn.keras", "risk_regressor.joblib", "kmeans.joblib", "metrics.json"))


def pytest_collection_modifyitems(config, items):
    skip_models = pytest.mark.skip(reason="trained model artefacts not found in ./models")
    for item in items:
        if "models" in item.keywords and not MODELS_READY:
            item.add_marker(skip_models)
