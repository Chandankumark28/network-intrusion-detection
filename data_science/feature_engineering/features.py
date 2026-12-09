"""Feature engineering, selection and scaling.

`FeaturePipeline` is fitted on the TRAINING split only and is reused unchanged
for validation, test, deep-learning models and the FastAPI inference service,
which prevents leakage of validation/test statistics into training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_science.config import CATEGORY_SEVERITY

COMMON_PORTS = {
    "port_http": (80, 8080, 8000, 8888),
    "port_https": (443, 8443),
    "port_ssh": (22,),
    "port_ftp": (20, 21),
    "port_dns": (53,),
    "port_netbios_smb": (137, 138, 139, 445),
}
FLAG_COLUMNS = [
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
]

# Engineered feature -> raw columns it is derived from.
ENGINEERED_DEPENDENCIES = {
    "fwd_bytes_per_packet": ["Total Length of Fwd Packets", "Total Fwd Packets"],
    "bwd_bytes_per_packet": ["Total Length of Bwd Packets", "Total Backward Packets"],
    "fwd_bwd_packet_ratio": ["Total Fwd Packets", "Total Backward Packets"],
    "fwd_bwd_byte_ratio": ["Total Length of Fwd Packets", "Total Length of Bwd Packets"],
    "total_flag_count": FLAG_COLUMNS,
    "flow_duration_per_packet": ["Flow Duration", "Total Fwd Packets", "Total Backward Packets"],
    "port_well_known": ["Destination Port"],
    "port_registered": ["Destination Port"],
    "port_dynamic": ["Destination Port"],
    **{name: ["Destination Port"] for name in COMMON_PORTS},
}
# The raw port number is replaced by the categorical encodings above.
DROPPED_RAW = ["Destination Port"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. `df` holds raw CICFlowMeter columns."""
    out = df.copy()
    f = out.get
    out["fwd_bytes_per_packet"] = f("Total Length of Fwd Packets") / (f("Total Fwd Packets") + 1.0)
    out["bwd_bytes_per_packet"] = f("Total Length of Bwd Packets") / (f("Total Backward Packets") + 1.0)
    out["fwd_bwd_packet_ratio"] = f("Total Fwd Packets") / (f("Total Backward Packets") + 1.0)
    out["fwd_bwd_byte_ratio"] = f("Total Length of Fwd Packets") / (f("Total Length of Bwd Packets") + 1.0)
    out["total_flag_count"] = out[FLAG_COLUMNS].sum(axis=1, min_count=1)
    out["flow_duration_per_packet"] = f("Flow Duration") / (f("Total Fwd Packets") + f("Total Backward Packets") + 1.0)

    # Categorical encoding of the destination port (one-hot of IANA range + service indicators).
    port = f("Destination Port")
    out["port_well_known"] = (port < 1024).astype(np.float32)
    out["port_registered"] = ((port >= 1024) & (port < 49152)).astype(np.float32)
    out["port_dynamic"] = (port >= 49152).astype(np.float32)
    for name, ports in COMMON_PORTS.items():
        out[name] = port.isin(ports).astype(np.float32)
    return out.drop(columns=DROPPED_RAW)


def signed_log1p(x: np.ndarray) -> np.ndarray:
    """Compress the heavy-tailed flow statistics while keeping the sign."""
    return np.sign(x) * np.log1p(np.abs(x))


class RiskScorer:
    """Builds the normalised 0-100 threat-risk target used for regression.

    risk = 100 * (0.8 * severity(category) + 0.2 * intensity)   for attacks
    risk = 10  * intensity                                       for normal traffic

    `intensity` is the mean percentile rank of Flow Packets/s and Flow Bytes/s,
    using quantiles learned from the training split only.
    """

    RATE_COLUMNS = ["Flow Packets/s", "Flow Bytes/s"]

    def fit(self, df: pd.DataFrame) -> "RiskScorer":
        qs = np.linspace(0, 1, 101)
        self.quantiles_ = {c: np.nanquantile(df[c].to_numpy(dtype=np.float64), qs) for c in self.RATE_COLUMNS}
        return self

    def intensity(self, df: pd.DataFrame) -> np.ndarray:
        ranks = []
        for c in self.RATE_COLUMNS:
            q = self.quantiles_[c]
            v = np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=q[50])
            ranks.append(np.interp(v, q, np.linspace(0, 1, len(q))))
        return np.mean(ranks, axis=0)

    def score(self, df: pd.DataFrame, categories: pd.Series) -> np.ndarray:
        intensity = self.intensity(df)
        severity = categories.map(CATEGORY_SEVERITY).to_numpy(dtype=np.float64)
        attack = categories.to_numpy() != "Normal"
        return np.where(attack, 100 * (0.8 * severity + 0.2 * intensity), 10 * intensity).astype(np.float32)


class FeaturePipeline:
    """engineer -> signed log1p -> drop constant / highly correlated -> median impute -> standardise."""

    def __init__(self, corr_threshold: float = 0.98, corr_sample: int = 200_000, random_state: int = 42):
        self.corr_threshold = corr_threshold
        self.corr_sample = corr_sample
        self.random_state = random_state

    # ---- fitting -------------------------------------------------------
    def fit(self, raw: pd.DataFrame) -> "FeaturePipeline":
        self.raw_features_ = list(raw.columns)
        X = self._to_matrix(raw)
        names = list(self._engineered_names)
        medians = np.nanmedian(X, axis=0)
        Xf = np.where(np.isnan(X), medians, X)

        std = Xf.std(axis=0)
        non_constant = [i for i in range(len(names)) if std[i] > 1e-9]
        self.dropped_constant_ = [names[i] for i in range(len(names)) if i not in non_constant]

        rng = np.random.default_rng(self.random_state)
        rows = rng.choice(len(Xf), size=min(self.corr_sample, len(Xf)), replace=False)
        corr = np.abs(np.corrcoef(Xf[rows][:, non_constant], rowvar=False))
        kept_local: list[int] = []
        self.dropped_correlated_ = {}
        for j in range(len(non_constant)):
            hit = next((k for k in kept_local if corr[j, k] > self.corr_threshold), None)
            if hit is None:
                kept_local.append(j)
            else:
                self.dropped_correlated_[names[non_constant[j]]] = names[non_constant[hit]]
        self.kept_idx_ = [non_constant[j] for j in kept_local]
        self.feature_names_ = [names[i] for i in self.kept_idx_]

        self.medians_ = medians[self.kept_idx_].astype(np.float32)
        kept = Xf[:, self.kept_idx_]
        self.mean_ = kept.mean(axis=0).astype(np.float32)
        self.scale_ = kept.std(axis=0).astype(np.float32)
        self.scale_[self.scale_ == 0] = 1.0

        self.required_features_ = self._required_raw()
        self.risk_scorer_ = RiskScorer().fit(raw)
        return self

    def _required_raw(self) -> list[str]:
        needed: set[str] = set()
        for name in self.feature_names_:
            needed.update(ENGINEERED_DEPENDENCIES.get(name, [name]))
        return [c for c in self.raw_features_ if c in needed]

    # ---- transforming --------------------------------------------------
    def _to_matrix(self, raw: pd.DataFrame) -> np.ndarray:
        frame = raw.reindex(columns=self.raw_features_).astype(np.float64)
        eng = engineer(frame)
        self._engineered_names = list(eng.columns)
        return signed_log1p(eng.to_numpy(dtype=np.float64))

    def transform(self, raw: pd.DataFrame, chunk_size: int = 500_000) -> np.ndarray:
        parts = []
        for start in range(0, len(raw), chunk_size):
            X = self._to_matrix(raw.iloc[start:start + chunk_size])[:, self.kept_idx_].astype(np.float32)
            X = np.where(np.isnan(X), self.medians_, X)
            parts.append((X - self.mean_) / self.scale_)
        return np.vstack(parts).astype(np.float32) if parts else np.empty((0, len(self.kept_idx_)), np.float32)

    def summary(self) -> dict:
        return {
            "n_raw_features": len(self.raw_features_),
            "n_model_features": len(self.feature_names_),
            "model_features": self.feature_names_,
            "required_input_features": self.required_features_,
            "dropped_constant": self.dropped_constant_,
            "dropped_correlated": self.dropped_correlated_,
            "engineered_features": [n for n in ENGINEERED_DEPENDENCIES if n in self.feature_names_],
            "correlation_threshold": self.corr_threshold,
        }
