"""Load the processed train / validation / test arrays produced by `prepare`."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np

from data_science.config import MODELS_DIR, PROCESSED_DIR


@dataclass
class Splits:
    X_train: np.ndarray
    y_train: np.ndarray
    risk_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    risk_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    risk_test: np.ndarray
    class_weights: dict
    feature_names: list

    def sample_weights(self, y: np.ndarray) -> np.ndarray:
        return np.vectorize(self.class_weights.get)(y).astype(np.float32)


def load_splits() -> Splits:
    def ld(n):
        return np.load(PROCESSED_DIR / f"{n}.npy")

    prep = joblib.load(MODELS_DIR / "preprocessor.joblib")
    return Splits(
        ld("X_train"), ld("y_train"), ld("risk_train"),
        ld("X_val"), ld("y_val"), ld("risk_val"),
        ld("X_test"), ld("y_test"), ld("risk_test"),
        prep["class_weights"], prep["pipeline"].feature_names_,
    )
