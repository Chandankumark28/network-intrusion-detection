"""Loads the trained models once and turns raw flow features into an easy-to-read verdict."""
from __future__ import annotations

import hashlib
import json
import logging
import time

import joblib
import numpy as np
import pandas as pd

from data_science.config import CATEGORIES, RECOMMENDED_ACTIONS, severity_from_score
from app.config import Settings

log = logging.getLogger("nids")
NORMAL = CATEGORIES.index("Normal")

MODEL_LABELS = {
    "random_forest": "Random Forest (Scikit-learn)",
    "tf_dnn": "Neural Network (TensorFlow)",
}

# Plain-English explanation of every category, shown in the interface.
CATEGORY_INFO = {
    "Normal": "Ordinary, harmless traffic such as browsing, e-mail or file transfers.",
    "DoS": "Denial of Service: one machine floods a server with requests so real users can't reach it.",
    "DDoS": "Distributed Denial of Service: many machines flood a server at the same time to knock it offline.",
    "PortScan": "Port scan: someone is probing which doors (ports) of a computer are open, usually before an attack.",
    "BruteForce": "Brute force: repeated password guessing against a login service such as SSH or FTP.",
    "WebAttack": "Web attack: malicious input sent to a website, e.g. SQL injection or cross-site scripting (XSS).",
    "Botnet": "Botnet: an infected computer talking to an attacker's command server.",
    "Infiltration": "Infiltration: an attacker who already got inside the network is moving around or stealing data.",
}
ANOMALY_ACTION = "This connection does not look like anything the system has seen before. Have an analyst review it."


class FeatureError(ValueError):
    """Raised when submitted features are missing or unknown."""


class Predictor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.models: dict = {}

    def load(self) -> "Predictor":
        d = self.settings.models_dir
        prep = joblib.load(d / "preprocessor.joblib")
        self.pipeline = prep["pipeline"]
        self.categories = prep["categories"]
        self.regressor = joblib.load(d / "risk_regressor.joblib")
        km = joblib.load(d / "kmeans.joblib")
        self.kmeans, self.threshold, self.cluster_profile = km["model"], km["threshold"], km["profile"]
        self.metrics = json.loads((d / "metrics.json").read_text())
        self.version = hashlib.sha1((d / "metrics.json").read_bytes()).hexdigest()[:12]

        self.models["random_forest"] = joblib.load(d / "random_forest.joblib")
        if self.settings.load_tensorflow and (d / "tf_dnn.keras").exists():
            import os

            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            from tensorflow import keras

            self.models["tf_dnn"] = keras.models.load_model(d / "tf_dnn.keras")
        self.default_model = "random_forest"
        log.info("loaded models: %s", list(self.models))
        return self

    # ------------------------------------------------------------------
    def _proba(self, name: str, X: np.ndarray) -> np.ndarray:
        model = self.models[name]
        if name == "tf_dnn":
            return np.asarray(model.predict(X, batch_size=4096, verbose=0), dtype=np.float64)
        return np.asarray(model.predict_proba(X), dtype=np.float64)

    def check_features(self, records: list[dict]) -> None:
        known = set(self.pipeline.raw_features_)
        for i, rec in enumerate(records):
            missing = [f for f in self.pipeline.required_features_ if f not in rec]
            unknown = [f for f in rec if f not in known]
            if missing or unknown:
                where = f"row {i + 1}: " if len(records) > 1 else ""
                parts = []
                if missing:
                    parts.append(f"missing required features {missing[:10]}{' ...' if len(missing) > 10 else ''}")
                if unknown:
                    parts.append(f"unknown features {unknown[:10]}")
                raise FeatureError(where + "; ".join(parts))

    def predict(self, records: list[dict], model: str | None = None) -> tuple[list[dict], str, float]:
        name = model or self.default_model
        if name not in self.models:
            raise KeyError(name)
        self.check_features(records)
        t0 = time.perf_counter()
        X = self.pipeline.transform(pd.DataFrame.from_records(records))
        proba = self._proba(name, X)
        risk = np.clip(self.regressor.predict(X), 0, 100)
        clusters = self.kmeans.predict(X)
        dist = self.kmeans.transform(X).min(axis=1)
        out = []
        for i in range(len(X)):
            k = int(proba[i].argmax())
            category = self.categories[k]
            malicious = k != NORMAL
            anomaly = bool(dist[i] > self.threshold)
            out.append({
                "predicted_class": "Malicious" if malicious else "Normal",
                "is_malicious": malicious,
                "attack_category": category,
                "category_description": CATEGORY_INFO[category],
                "confidence": round(float(proba[i, k]), 4),
                "class_probabilities": {c: round(float(p), 4) for c, p in zip(self.categories, proba[i])},
                "threat_risk_score": round(float(risk[i]), 1),
                "severity": severity_from_score(float(risk[i])),
                "is_anomaly": anomaly,
                "cluster_id": int(clusters[i]),
                "recommended_action": ANOMALY_ACTION if (anomaly and not malicious) else RECOMMENDED_ACTIONS[category],
                "model": name,
            })
        return out, name, round((time.perf_counter() - t0) * 1000, 2)

    def info(self) -> dict:
        return {
            "default_model": self.default_model,
            "models": {n: MODEL_LABELS[n] for n in self.models},
            "model_version": self.version,
            "categories": {c: CATEGORY_INFO[c] for c in self.categories},
            "required_features": self.pipeline.required_features_,
            "accepted_features": self.pipeline.raw_features_,
            "severity_bands": {"Low": "0-25", "Medium": "25-50", "High": "50-75", "Critical": "75-100"},
        }
