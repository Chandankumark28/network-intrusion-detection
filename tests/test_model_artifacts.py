"""Model loading tests: every saved artefact loads and produces valid probabilities."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from data_science.config import CATEGORIES
from tests.conftest import MODELS_DIR

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def X():
    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    demo = pd.read_csv(MODELS_DIR / "demo_test_sample.csv")
    return prep["pipeline"].transform(demo.drop(columns=["Label", "Category"])), demo


def check_proba(p, n):
    assert p.shape == (n, len(CATEGORIES))
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-3)


@pytest.mark.parametrize("name", ["random_forest", "decision_tree", "logistic_regression"])
def test_sklearn_classifiers_load(name, X):
    model = joblib.load(MODELS_DIR / f"{name}.joblib")
    check_proba(model.predict_proba(X[0][:50]), 50)


def test_regressor_and_kmeans_load(X):
    reg = joblib.load(MODELS_DIR / "risk_regressor.joblib")
    pred = reg.predict(X[0][:50])
    assert pred.shape == (50,)
    km = joblib.load(MODELS_DIR / "kmeans.joblib")
    assert {"model", "threshold", "profile"} <= set(km)
    assert km["model"].predict(X[0][:10]).max() < km["model"].n_clusters


def test_tensorflow_model_loads(X):
    from tensorflow import keras

    check_proba(keras.models.load_model(MODELS_DIR / "tf_dnn.keras").predict(X[0][:20], verbose=0), 20)


def test_metrics_file_is_complete():
    m = json.loads((MODELS_DIR / "metrics.json").read_text())
    for name in ("random_forest", "tf_dnn", "decision_tree", "logistic_regression"):
        t = m["models"][name]["test"]
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro", "confusion_matrix"):
            assert k in t
    for r in m["regression"].values():
        if isinstance(r, dict):
            assert {"mae", "rmse", "r2"} <= set(r["test"])
    assert m["selection"]["best_classifier"]["name"] in m["models"]
