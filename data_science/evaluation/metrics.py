"""Shared evaluation helpers for classical ML and deep-learning models."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)

from data_science.config import CATEGORIES, FIGURES_DIR, METRICS_FILE

NORMAL = CATEGORIES.index("Normal")


def classification_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    """Multi-class (attack category) metrics plus binary normal-vs-malicious metrics."""
    labels = list(range(len(CATEGORIES)))
    y_pred = proba.argmax(axis=1)
    present = np.unique(y_true)
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    try:
        p = proba[:, present] / np.clip(proba[:, present].sum(axis=1, keepdims=True), 1e-12, None)
        m["roc_auc_ovr_macro"] = roc_auc_score(y_true, p, multi_class="ovr", average="macro", labels=present)
    except ValueError:
        m["roc_auc_ovr_macro"] = None

    yb_true = (y_true != NORMAL).astype(int)
    p_attack = 1.0 - proba[:, NORMAL]
    yb_pred = (y_pred != NORMAL).astype(int)
    tn, fp, fn, tp = confusion_matrix(yb_true, yb_pred, labels=[0, 1]).ravel()
    m["binary"] = {
        "accuracy": accuracy_score(yb_true, yb_pred),
        "precision": precision_score(yb_true, yb_pred, zero_division=0),
        "recall_detection_rate": recall_score(yb_true, yb_pred, zero_division=0),
        "f1": f1_score(yb_true, yb_pred, zero_division=0),
        "roc_auc": roc_auc_score(yb_true, p_attack) if len(np.unique(yb_true)) == 2 else None,
        "false_positive_rate": fp / max(fp + tn, 1),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    report = classification_report(y_true, y_pred, labels=labels, target_names=CATEGORIES, output_dict=True, zero_division=0)
    m["per_class"] = {c: {k: report[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CATEGORIES}
    m["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return _round(m)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return _round({
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": r2_score(y_true, y_pred),
    })


def plot_confusion(cm: list[list[int]], title: str, filename: str) -> Path:
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(norm, annot=cm.astype(int), fmt="d", cmap="Blues", xticklabels=CATEGORIES, yticklabels=CATEGORIES,
                ax=ax, vmin=0, vmax=1, cbar_kws={"label": "row-normalised recall"}, annot_kws={"size": 8})
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _round(obj, nd: int = 4):
    if isinstance(obj, dict):
        return {k: _round(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def load_metrics() -> dict:
    if METRICS_FILE.exists():
        return json.loads(METRICS_FILE.read_text())
    return {"models": {}}


def update_metrics(section: str, name: str, payload: dict) -> None:
    """Merge one model's results into models/metrics.json (written by every training script)."""
    data = load_metrics()
    data.setdefault(section, {})[name] = payload
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(data, indent=2))
