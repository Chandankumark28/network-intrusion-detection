"""Unit tests for cleaning, feature engineering, scaling, risk scoring and the CNN feature-image encoder.

Small hand-built frames are used ONLY to exercise code paths; no model is trained on them.
"""
import numpy as np
import pandas as pd
import pytest

from data_science.config import CATEGORIES, LABEL_TO_CATEGORY, normalize_label, severity_from_score
from data_science.feature_engineering.features import FLAG_COLUMNS, FeaturePipeline, RiskScorer, engineer, signed_log1p
from data_science.preprocessing.clean import clean, feature_columns, inspect
from data_science.preprocessing.prepare import class_weights

RAW_COLUMNS = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Flow Bytes/s", "Flow Packets/s", "Fwd Header Length", "Fwd Header Length.1", *FLAG_COLUMNS,
]


def make_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.integers(0, 1000, n).astype(np.float32) for c in RAW_COLUMNS})
    df["Destination Port"] = rng.choice([22, 80, 443, 8080, 50000, 3389], n).astype(np.float32)
    df["Fwd Header Length.1"] = df["Fwd Header Length"]
    df["Label"] = rng.choice(["BENIGN", "DDoS", "PortScan", "Web Attack \x96 XSS"], n)
    df["source_file"] = "unit.csv"
    return df


def test_normalize_label_handles_encoding_variants():
    assert normalize_label("Web Attack \x96 Brute Force") == "Web Attack - Brute Force"
    assert normalize_label("Web Attack � Sql Injection") == "Web Attack - Sql Injection"
    assert normalize_label(" BENIGN ") == "BENIGN"
    assert set(LABEL_TO_CATEGORY.values()) == set(CATEGORIES)


def test_severity_bands():
    assert [severity_from_score(s) for s in (0, 24.9, 25, 60, 75, 100)] == ["Low", "Low", "Medium", "High", "Critical", "Critical"]


def test_clean_replaces_infinite_negative_and_drops_duplicates():
    df = make_frame()
    df.loc[0, "Flow Bytes/s"] = np.inf
    df.loc[1, "Flow Packets/s"] = -np.inf
    df.loc[2, "Flow Duration"] = -5
    df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)  # exact duplicates
    report_in = inspect(df)
    assert report_in["duplicate_rows"] >= 2
    assert report_in["infinite_values"]["Flow Bytes/s"] == 1

    out, rep = clean(df)
    feats = feature_columns(out)
    assert "Fwd Header Length.1" not in out.columns
    assert rep["infinite_values_replaced"] == 2
    assert rep["negative_values_set_missing"] >= 1
    assert rep["dropped_exact_duplicates"] >= 2
    assert not np.isinf(out[feats].to_numpy()).any()
    assert set(out["Category"]) <= set(CATEGORIES)
    assert "WebAttack" in set(out["Category"])


def test_clean_rejects_unknown_labels():
    df = make_frame(20)
    df.loc[0, "Label"] = "Totally New Attack"
    with pytest.raises(ValueError, match="Unmapped labels"):
        clean(df)


def test_engineered_features_and_port_encoding():
    df = make_frame(50).drop(columns=["Label", "source_file", "Fwd Header Length.1"])
    eng = engineer(df)
    assert "Destination Port" not in eng.columns
    assert eng["port_https"].sum() == (df["Destination Port"] == 443).sum()
    one_hot = eng[["port_well_known", "port_registered", "port_dynamic"]].sum(axis=1)
    assert (one_hot == 1).all()
    np.testing.assert_allclose(eng["total_flag_count"], df[FLAG_COLUMNS].sum(axis=1))


def test_signed_log1p_is_odd_and_monotonic():
    x = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    y = signed_log1p(x)
    assert np.all(np.diff(y) > 0)
    np.testing.assert_allclose(y, -signed_log1p(-x))


def test_feature_pipeline_fit_on_train_only_and_handles_missing():
    df, _ = clean(make_frame(600))
    feats = feature_columns(df)
    train, test = df.iloc[:400], df.iloc[400:].copy()
    pipe = FeaturePipeline(corr_sample=1000).fit(train[feats])
    Xtr = pipe.transform(train[feats])
    # standardised on TRAIN statistics
    np.testing.assert_allclose(Xtr.mean(axis=0), 0, atol=1e-3)
    test.loc[test.index[0], "Flow Duration"] = np.nan
    Xte = pipe.transform(test[feats])
    assert Xte.shape == (len(test), len(pipe.feature_names_))
    assert np.isfinite(Xte).all()
    # duplicated header column was removed by clean, correlated copies by the pipeline
    assert set(pipe.required_features_) <= set(feats)
    summary = pipe.summary()
    assert summary["n_model_features"] == len(pipe.feature_names_)


def test_risk_scorer_range_and_ordering():
    df, _ = clean(make_frame(500))
    feats = feature_columns(df)
    scorer = RiskScorer().fit(df[feats])
    s = scorer.score(df[feats], df["Category"])
    assert s.min() >= 0 and s.max() <= 100
    normal = s[df["Category"].to_numpy() == "Normal"]
    ddos = s[df["Category"].to_numpy() == "DDoS"]
    assert normal.max() <= 10 + 1e-6
    assert ddos.min() >= 72  # 0.8 * 0.9 * 100


def test_class_weights_are_clipped_and_favour_rare_classes():
    y = np.array([0] * 1000 + [1] * 100 + [2] * 1)
    w = class_weights(y, 3, max_weight=50)
    assert w[0] == 1.0 and w[2] > w[1] > w[0] and w[2] <= 50

