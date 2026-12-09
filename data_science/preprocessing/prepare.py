"""Stage 1: load -> inspect -> clean -> split -> rebalance -> fit FeaturePipeline -> save arrays.

Leakage controls
* duplicates are removed BEFORE splitting, so an identical flow cannot sit in both train and test;
* train / validation / test are split with stratification first; only the training split is rebalanced;
* imputation medians, feature selection, scaling and risk-score quantiles are fitted on training data only.

Run:  python -m data_science.preprocessing.prepare
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_science.config import (
    CATEGORIES, CATEGORY_COLUMN, LABEL_COLUMN, MODELS_DIR, PROCESSED_DIR, RANDOM_STATE,
    REPORTS_DIR, TEST_FRACTION, TRAIN_CAP_ATTACK, TRAIN_CAP_NORMAL, VAL_FRACTION, ensure_dirs,
)
from data_science.dataset.loader import load_raw
from data_science.feature_engineering.features import FeaturePipeline
from data_science.preprocessing.clean import clean, feature_columns, inspect


def rebalance_train(train: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Random undersampling of the majority classes in the training split."""
    parts = []
    for category, group in train.groupby(CATEGORY_COLUMN, observed=True):
        cap = TRAIN_CAP_NORMAL if category == "Normal" else TRAIN_CAP_ATTACK
        if len(group) > cap:
            group = group.iloc[rng.choice(len(group), size=cap, replace=False)]
        parts.append(group)
    return pd.concat(parts).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def class_weights(y: np.ndarray, n_classes: int, max_weight: float = 50.0) -> dict[int, float]:
    """sqrt-balanced class weights, clipped so ultra-rare classes cannot dominate the loss."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = np.sqrt(len(y) / (n_classes * np.maximum(counts, 1)))
    w = np.clip(w / w.min(), 1.0, max_weight)
    return {i: float(w[i]) for i in range(n_classes)}


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    raw = load_raw()
    report = {"inspection_raw": inspect(raw)}
    print(json.dumps(report["inspection_raw"], indent=2)[:2000])

    data, clean_report = clean(raw)
    del raw
    report["cleaning"] = clean_report
    report["inspection_clean"] = inspect(data)
    print("cleaning:", {k: v for k, v in clean_report.items() if not isinstance(v, dict)})

    feats = feature_columns(data)
    data.to_parquet(PROCESSED_DIR / "cleaned.parquet", index=False)

    idx = np.arange(len(data))
    strat = data[CATEGORY_COLUMN].to_numpy()
    train_idx, hold_idx = train_test_split(idx, test_size=VAL_FRACTION + TEST_FRACTION, stratify=strat, random_state=RANDOM_STATE)
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=TEST_FRACTION / (VAL_FRACTION + TEST_FRACTION), stratify=strat[hold_idx], random_state=RANDOM_STATE
    )
    rng = np.random.default_rng(RANDOM_STATE)
    train_full = data.iloc[train_idx]
    train = rebalance_train(train_full, rng)
    val, test = data.iloc[val_idx].reset_index(drop=True), data.iloc[test_idx].reset_index(drop=True)

    report["splits"] = {
        name: {"rows": int(len(df)), "categories": {k: int(v) for k, v in df[CATEGORY_COLUMN].value_counts().items()}}
        for name, df in (("train_before_rebalancing", train_full), ("train", train), ("validation", val), ("test", test))
    }
    del train_full

    pipeline = FeaturePipeline().fit(train[feats])
    report["features"] = pipeline.summary()
    print(f"model features: {len(pipeline.feature_names_)}  required raw inputs: {len(pipeline.required_features_)}")

    cat_to_id = {c: i for i, c in enumerate(CATEGORIES)}
    for name, df in (("train", train), ("val", val), ("test", test)):
        X = pipeline.transform(df[feats])
        y = df[CATEGORY_COLUMN].map(cat_to_id).to_numpy(dtype=np.int64)
        risk = pipeline.risk_scorer_.score(df[feats], df[CATEGORY_COLUMN])
        np.save(PROCESSED_DIR / f"X_{name}.npy", X)
        np.save(PROCESSED_DIR / f"y_{name}.npy", y)
        np.save(PROCESSED_DIR / f"risk_{name}.npy", risk)
        print(f"{name}: X={X.shape}")

    # A small sample of real held-out TEST flows (raw features + true label) used for
    # API demos, dashboard replay and integration tests. Never used for training.
    demo = pd.concat(
        [g.sample(n=min(len(g), 300), random_state=RANDOM_STATE) for _, g in test.groupby(CATEGORY_COLUMN, observed=True)]
    ).reset_index(drop=True)
    demo_cols = pipeline.required_features_ + [LABEL_COLUMN, CATEGORY_COLUMN]
    demo[demo_cols].to_csv(MODELS_DIR / "demo_test_sample.csv", index=False)

    weights = class_weights(np.load(PROCESSED_DIR / "y_train.npy"), len(CATEGORIES))
    report["class_weights"] = {CATEGORIES[i]: round(w, 3) for i, w in weights.items()}
    joblib.dump({"pipeline": pipeline, "categories": CATEGORIES, "class_weights": weights}, MODELS_DIR / "preprocessor.joblib")

    report["elapsed_seconds"] = round(time.time() - t0, 1)
    (REPORTS_DIR / "data_report.json").write_text(json.dumps(report, indent=2))
    print(f"done in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
