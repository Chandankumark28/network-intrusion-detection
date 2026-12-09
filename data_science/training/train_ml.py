"""Stage 3: classical machine learning with scikit-learn.

* Classification (attack category, 8 classes): Random Forest, Decision Tree, Logistic Regression
* Regression (0-100 threat-risk score): HistGradientBoosting vs Ridge baseline
* Clustering: K-Means traffic profiles + distance-based "unusual pattern" detector

Model selection uses the VALIDATION split (macro-F1); the TEST split is only used for the final report.
Run:  python -m data_science.training.train_ml
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.tree import DecisionTreeClassifier

from data_science.config import CATEGORIES, FIGURES_DIR, MODELS_DIR, RANDOM_STATE, ensure_dirs
from data_science.evaluation.metrics import classification_metrics, plot_confusion, regression_metrics, update_metrics
from data_science.training.data import load_splits

NORMAL = CATEGORIES.index("Normal")


def classifiers() -> dict:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=25, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "decision_tree": DecisionTreeClassifier(max_depth=25, min_samples_leaf=3, random_state=RANDOM_STATE),
        "logistic_regression": LogisticRegression(max_iter=400, C=1.0, solver="lbfgs", n_jobs=-1),
    }


def train_classifiers(s) -> dict:
    results = {}
    sw = s.sample_weights(s.y_train)
    for name, model in classifiers().items():
        t0 = time.time()
        model.fit(s.X_train, s.y_train, sample_weight=sw)
        train_time = time.time() - t0
        val = classification_metrics(s.y_val, model.predict_proba(s.X_val))
        t0 = time.time()
        test_proba = model.predict_proba(s.X_test)
        infer_time = time.time() - t0
        test = classification_metrics(s.y_test, test_proba)
        plot_confusion(test["confusion_matrix"], f"{name} - test confusion matrix", f"cm_{name}.png")
        payload = {
            "task": "classification", "framework": "scikit-learn", "artifact": f"{name}.joblib",
            "validation": val, "test": test, "train_seconds": round(train_time, 1),
            "inference_ms_per_1k": round(1000 * infer_time / len(s.X_test) * 1000, 3),
            "params": {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, type(None)))},
        }
        joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
        update_metrics("models", name, payload)
        results[name] = payload
        print(f"[{name}] val macro-F1={val['f1_macro']:.4f} test macro-F1={test['f1_macro']:.4f} "
              f"test acc={test['accuracy']:.4f} binary recall={test['binary']['recall_detection_rate']:.4f} ({train_time:.0f}s)")
        if name == "random_forest":
            imp = pd.Series(model.feature_importances_, index=s.feature_names).sort_values(ascending=False)
            imp.head(25).to_csv(MODELS_DIR / "rf_feature_importance.csv")
            fig, ax = plt.subplots(figsize=(9, 8))
            sns.barplot(x=imp.head(25).values, y=imp.head(25).index, color="#4c72b0", ax=ax)
            ax.set_title("Random Forest - top 25 feature importances (impurity)")
            fig.tight_layout(); fig.savefig(FIGURES_DIR / "rf_feature_importance.png", dpi=120); plt.close(fig)
    return results


def train_regression(s) -> dict:
    out = {}
    models = {
        "risk_hgb_regressor": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=RANDOM_STATE),
        "risk_ridge_regressor": Ridge(alpha=1.0),
    }
    for name, model in models.items():
        t0 = time.time()
        model.fit(s.X_train, s.risk_train)
        val = regression_metrics(s.risk_val, np.clip(model.predict(s.X_val), 0, 100))
        test = regression_metrics(s.risk_test, np.clip(model.predict(s.X_test), 0, 100))
        payload = {"task": "regression", "framework": "scikit-learn", "artifact": f"{name}.joblib", "target": "threat risk score (0-100)",
                   "validation": val, "test": test, "train_seconds": round(time.time() - t0, 1)}
        joblib.dump(model, MODELS_DIR / f"{name}.joblib", compress=3)
        update_metrics("regression", name, payload)
        out[name] = payload
        print(f"[{name}] test MAE={test['mae']:.3f} RMSE={test['rmse']:.3f} R2={test['r2']:.4f}")
    best = min(out, key=lambda n: out[n]["validation"]["rmse"])
    joblib.dump(joblib.load(MODELS_DIR / f"{best}.joblib"), MODELS_DIR / "risk_regressor.joblib", compress=3)
    out["selected"] = best

    sample = np.random.default_rng(RANDOM_STATE).choice(len(s.X_test), size=min(20000, len(s.X_test)), replace=False)
    pred = np.clip(joblib.load(MODELS_DIR / "risk_regressor.joblib").predict(s.X_test[sample]), 0, 100)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(s.risk_test[sample], pred, s=3, alpha=0.3)
    ax.plot([0, 100], [0, 100], "r--", lw=1)
    ax.set_xlabel("true risk score"); ax.set_ylabel("predicted risk score"); ax.set_title(f"{best}: test predictions")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "risk_regression.png", dpi=120); plt.close(fig)
    return out


def train_clustering(s) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    fit_rows = rng.choice(len(s.X_train), size=min(150_000, len(s.X_train)), replace=False)
    Xf = s.X_train[fit_rows]
    sil_rows = rng.choice(len(Xf), size=15_000, replace=False)
    scores = {}
    for k in (4, 6, 8, 10, 12, 16):
        km = KMeans(n_clusters=k, n_init=4, random_state=RANDOM_STATE).fit(Xf)
        scores[k] = float(silhouette_score(Xf[sil_rows], km.labels_[sil_rows]))
        print(f"  k={k} silhouette={scores[k]:.4f}")
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=8, random_state=RANDOM_STATE).fit(Xf)

    # Profile clusters on the training data.
    labels_train = km.predict(s.X_train)
    y = s.y_train
    profile = {}
    total = len(y)
    for c in range(best_k):
        mask = labels_train == c
        counts = np.bincount(y[mask], minlength=len(CATEGORIES))
        attack_ratio = 1 - counts[NORMAL] / max(mask.sum(), 1)
        profile[c] = {
            "size": int(mask.sum()), "share": round(float(mask.mean()), 4),
            "attack_ratio": round(float(attack_ratio), 4),
            "dominant_category": CATEGORIES[int(counts.argmax())],
            "category_mix": {CATEGORIES[i]: int(n) for i, n in enumerate(counts) if n},
            "unusual": bool(attack_ratio > 0.5 or mask.sum() / total < 0.01),
        }

    # Distance-to-centroid threshold learned from NORMAL training traffic only.
    dist_train = km.transform(s.X_train).min(axis=1)
    threshold = float(np.quantile(dist_train[y == NORMAL], 0.995))

    labels_test = km.predict(s.X_test)
    dist_test = km.transform(s.X_test).min(axis=1)
    flagged = dist_test > threshold
    attack = s.y_test != NORMAL
    result = {
        "task": "clustering", "framework": "scikit-learn", "artifact": "kmeans.joblib", "k": best_k,
        "silhouette_by_k": {str(k): round(v, 4) for k, v in scores.items()},
        "test": {
            "adjusted_rand_index": round(float(adjusted_rand_score(s.y_test, labels_test)), 4),
            "normalized_mutual_info": round(float(normalized_mutual_info_score(s.y_test, labels_test)), 4),
            "anomaly_threshold_distance": round(threshold, 4),
            "anomaly_flag_rate_on_attacks": round(float(flagged[attack].mean()), 4),
            "anomaly_flag_rate_on_normal": round(float(flagged[~attack].mean()), 4),
            "attacks_in_unusual_clusters": round(float(np.isin(labels_test[attack], [c for c, p in profile.items() if p["unusual"]]).mean()), 4),
        },
        "clusters": {str(k): v for k, v in profile.items()},
    }
    joblib.dump({"model": km, "threshold": threshold, "profile": profile}, MODELS_DIR / "kmeans.joblib", compress=3)
    update_metrics("clustering", "kmeans", result)

    mix = pd.DataFrame({c: p["category_mix"] for c, p in profile.items()}).T.reindex(columns=CATEGORIES).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(mix.div(mix.sum(axis=1), axis=0), annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, annot_kws={"size": 7})
    ax.set_title(f"K-Means (k={best_k}) cluster composition on training data"); ax.set_ylabel("cluster")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "kmeans_clusters.png", dpi=120); plt.close(fig)
    print(f"[kmeans] k={best_k} ARI={result['test']['adjusted_rand_index']} anomaly flag attacks/normal="
          f"{result['test']['anomaly_flag_rate_on_attacks']}/{result['test']['anomaly_flag_rate_on_normal']}")
    return result


def main() -> None:
    ensure_dirs()
    s = load_splits()
    print(f"train {s.X_train.shape}  val {s.X_val.shape}  test {s.X_test.shape}")
    cls = train_classifiers(s)
    best = max(cls, key=lambda n: cls[n]["validation"]["f1_macro"])
    update_metrics("selection", "best_classifier", {"name": best, "criterion": "validation macro-F1",
                                                    "validation_f1_macro": cls[best]["validation"]["f1_macro"]})
    print(f"best classical model: {best}")
    train_regression(s)
    train_clustering(s)
    print(json.dumps({n: r["test"]["f1_macro"] for n, r in cls.items()}, indent=2))


if __name__ == "__main__":
    main()
