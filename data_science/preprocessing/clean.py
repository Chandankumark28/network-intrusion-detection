"""Inspection and cleaning of the raw CICIDS2017 flow records."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_science.config import CATEGORY_COLUMN, LABEL_COLUMN, LABEL_TO_CATEGORY, normalize_label

DUPLICATE_COLUMNS = ["Fwd Header Length.1"]  # exact copy of "Fwd Header Length" in the release
META_COLUMNS = [LABEL_COLUMN, CATEGORY_COLUMN, "source_file"]

# Durations, rates and header lengths cannot be negative; negative values are
# CICFlowMeter artefacts and are treated as missing.
NON_NEGATIVE_COLUMNS = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s",
    "Flow IAT Mean", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Min", "Fwd IAT Total",
    "Fwd Header Length", "Bwd Header Length",
]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]


def inspect(df: pd.DataFrame) -> dict:
    """Summarise columns, dtypes, missing / infinite values and duplicates."""
    feats = feature_columns(df)
    values = df[feats]
    missing = values.isna().sum()
    infinite = pd.Series(np.isinf(values.to_numpy(dtype=np.float32)).sum(axis=0), index=feats)
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "feature_columns": len(feats),
        "dtypes": {str(k): int(v) for k, v in df.dtypes.astype(str).value_counts().items()},
        "missing_values": {k: int(v) for k, v in missing[missing > 0].items()},
        "missing_labels": int(df[LABEL_COLUMN].isna().sum()),
        "infinite_values": {k: int(v) for k, v in infinite[infinite > 0].items()},
        "duplicate_rows": int(df.duplicated(subset=feats + [LABEL_COLUMN]).sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 2**20, 1),
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a cleaned copy of the data plus a report of every change made."""
    report: dict = {"rows_in": int(len(df))}
    df = df.drop(columns=[c for c in DUPLICATE_COLUMNS if c in df.columns])
    report["dropped_columns"] = [c for c in DUPLICATE_COLUMNS]

    empty_label = df[LABEL_COLUMN].isna()
    df = df.loc[~empty_label].copy()
    report["dropped_rows_missing_label"] = int(empty_label.sum())

    df[LABEL_COLUMN] = df[LABEL_COLUMN].map(normalize_label)
    unknown = sorted(set(df[LABEL_COLUMN].unique()) - set(LABEL_TO_CATEGORY))
    if unknown:
        raise ValueError(f"Unmapped labels: {unknown}")
    df[CATEGORY_COLUMN] = df[LABEL_COLUMN].map(LABEL_TO_CATEGORY)

    feats = feature_columns(df)
    arr = df[feats].to_numpy(dtype=np.float32, copy=True)
    inf_mask = np.isinf(arr)
    report["infinite_values_replaced"] = int(inf_mask.sum())
    arr[inf_mask] = np.nan
    neg_cols = [feats.index(c) for c in NON_NEGATIVE_COLUMNS if c in feats]
    neg_mask = np.zeros_like(arr, dtype=bool)
    neg_mask[:, neg_cols] = arr[:, neg_cols] < 0
    report["negative_values_set_missing"] = int(neg_mask.sum())
    arr[neg_mask] = np.nan
    df[feats] = arr

    # Rows with no usable feature at all carry no information.
    all_nan = df[feats].isna().all(axis=1)
    df = df.loc[~all_nan]
    report["dropped_rows_all_missing"] = int(all_nan.sum())
    report["rows_with_missing_after_cleaning"] = int(df[feats].isna().any(axis=1).sum())
    report["missing_strategy"] = "median imputation fitted on the training split only (FeaturePipeline)"

    before = len(df)
    df = df.drop_duplicates(subset=feats + [LABEL_COLUMN])
    report["dropped_exact_duplicates"] = int(before - len(df))
    # Identical feature vectors with different labels cannot be learned; keep the first.
    before = len(df)
    df = df.drop_duplicates(subset=feats, keep="first")
    report["dropped_conflicting_duplicates"] = int(before - len(df))

    df = df.reset_index(drop=True)
    report["rows_out"] = int(len(df))
    report["label_counts"] = {k: int(v) for k, v in df[LABEL_COLUMN].value_counts().items()}
    report["category_counts"] = {k: int(v) for k, v in df[CATEGORY_COLUMN].value_counts().items()}
    return df, report
