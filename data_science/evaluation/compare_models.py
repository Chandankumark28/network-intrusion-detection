"""Compare every trained classifier (classical ML + deep learning) from models/metrics.json.

Writes reports/model_comparison.md, reports/figures/model_comparison.png and records the
overall best model (highest VALIDATION macro-F1) used by default in the inference service.
Run:  python -m data_science.evaluation.compare_models
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data_science.config import FIGURES_DIR, REPORTS_DIR
from data_science.evaluation.metrics import load_metrics, update_metrics


def comparison_table(metrics: dict) -> pd.DataFrame:
    rows = []
    for name, m in metrics.get("models", {}).items():
        t, v = m["test"], m["validation"]
        rows.append({
            "model": name, "framework": m["framework"],
            "val_f1_macro": v["f1_macro"], "test_accuracy": t["accuracy"], "test_precision_macro": t["precision_macro"],
            "test_recall_macro": t["recall_macro"], "test_f1_macro": t["f1_macro"], "test_f1_weighted": t["f1_weighted"],
            "test_roc_auc_ovr": t["roc_auc_ovr_macro"], "binary_detection_rate": t["binary"]["recall_detection_rate"],
            "binary_fpr": t["binary"]["false_positive_rate"], "binary_roc_auc": t["binary"]["roc_auc"],
            "train_s": m.get("train_seconds"), "infer_ms_per_1k": m.get("inference_ms_per_1k"),
        })
    return pd.DataFrame(rows).sort_values("val_f1_macro", ascending=False).reset_index(drop=True)


def main() -> None:
    metrics = load_metrics()
    df = comparison_table(metrics)
    if df.empty:
        raise SystemExit("no trained models in metrics.json")
    best = df.iloc[0]["model"]
    update_metrics("selection", "best_overall", {"name": best, "criterion": "validation macro-F1", "validation_f1_macro": float(df.iloc[0]["val_f1_macro"])})

    lines = ["# Model comparison (CICIDS2017, attack-category classification)", "",
             "Selection criterion: highest **validation** macro-F1. Test split = natural class distribution, never used for training or selection.", "",
             df.to_markdown(index=False, floatfmt=".4f"), ""]
    reg = metrics.get("regression", {})
    if reg:
        lines += ["## Threat risk-score regression (0-100)", "", "| model | val MAE | val RMSE | test MAE | test RMSE | test R2 |", "|---|---|---|---|---|---|"]
        for n, r in reg.items():
            lines.append(f"| {n} | {r['validation']['mae']} | {r['validation']['rmse']} | {r['test']['mae']} | {r['test']['rmse']} | {r['test']['r2']} |")
        lines.append("")
    km = metrics.get("clustering", {}).get("kmeans")
    if km:
        lines += ["## K-Means clustering", "", f"k = {km['k']} (best silhouette); " +
                  ", ".join(f"{k} = {v}" for k, v in km["test"].items()), ""]
    lines.append(f"**Best model: `{best}`**")
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(lines))

    plot = df.melt(id_vars="model", value_vars=["test_accuracy", "test_f1_macro", "test_recall_macro", "binary_detection_rate"], var_name="metric")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.barplot(data=plot, x="model", y="value", hue="metric", ax=ax, palette="Set2")
    ax.set_ylim(max(0, plot["value"].min() - 0.1), 1.0); ax.set_title("Test-set comparison of all classifiers")
    ax.tick_params(axis="x", rotation=15); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=120); plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
