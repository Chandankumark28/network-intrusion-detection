"""Exploratory data analysis and statistical analysis of the cleaned CICIDS2017 data.

Run after `prepare`:  python -m data_science.eda.run_eda
Outputs figures to reports/figures and statistics to reports/eda_summary.json.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data_science.config import CATEGORIES, CATEGORY_COLUMN, FIGURES_DIR, LABEL_COLUMN, PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, ensure_dirs
from data_science.feature_engineering.features import signed_log1p
from data_science.preprocessing.clean import feature_columns

sns.set_theme(style="whitegrid", context="notebook")
KEY_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s", "Flow Packets/s",
    "Packet Length Mean", "Flow IAT Mean", "Init_Win_bytes_forward", "Average Packet Size", "Bwd Packet Length Max",
]


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=120)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    df = pd.read_parquet(PROCESSED_DIR / "cleaned.parquet")
    feats = feature_columns(df)
    df["is_attack"] = (df[CATEGORY_COLUMN] != "Normal").astype(int)
    summary: dict = {"rows": int(len(df)), "features": len(feats)}

    # ---- distributions -------------------------------------------------
    label_counts = df[LABEL_COLUMN].value_counts()
    cat_counts = df[CATEGORY_COLUMN].value_counts().reindex(CATEGORIES)
    summary["label_distribution"] = {k: int(v) for k, v in label_counts.items()}
    summary["category_distribution"] = {k: int(v) for k, v in cat_counts.items()}
    summary["attack_ratio"] = round(float(df["is_attack"].mean()), 4)
    summary["imbalance_ratio_majority_to_minority"] = round(float(label_counts.max() / label_counts.min()), 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=label_counts.values, y=label_counts.index, hue=label_counts.index, palette="viridis", legend=False, ax=ax)
    ax.set_xscale("log"); ax.set_xlabel("flows (log scale)"); ax.set_title("CICIDS2017 label distribution (after cleaning)")
    save(fig, "01_label_distribution.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(x=cat_counts.index, y=cat_counts.values, hue=cat_counts.index, palette="rocket", legend=False, ax=axes[0])
    axes[0].set_yscale("log"); axes[0].set_title("Attack categories (log scale)"); axes[0].tick_params(axis="x", rotation=35)
    axes[1].pie([len(df) - df["is_attack"].sum(), df["is_attack"].sum()], labels=["Normal", "Malicious"],
                autopct="%1.1f%%", colors=["#4c72b0", "#c44e52"], startangle=90)
    axes[1].set_title("Normal vs malicious flows")
    save(fig, "02_category_distribution.png")

    per_day = pd.crosstab(df["source_file"].str.replace(".pcap_ISCX.csv", "", regex=False), df[CATEGORY_COLUMN])
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(np.log10(per_day + 1), annot=per_day, fmt="d", cmap="mako", cbar_kws={"label": "log10(flows+1)"}, ax=ax, annot_kws={"size": 7})
    ax.set_title("Flows per capture file and category"); ax.set_ylabel("")
    save(fig, "03_flows_per_file.png")

    # ---- descriptive statistics ----------------------------------------
    desc = df[feats].describe().T
    desc["skew"] = df[feats].skew()
    desc["kurtosis"] = df[feats].kurtosis()
    desc.to_csv(REPORTS_DIR / "descriptive_statistics.csv")
    summary["most_skewed_features"] = desc["skew"].abs().sort_values(ascending=False).head(10).round(1).to_dict()
    summary["zero_variance_features"] = desc.index[desc["std"] == 0].tolist()
    group_means = df.groupby(CATEGORY_COLUMN)[KEY_FEATURES].median().reindex(CATEGORIES)
    group_means.to_csv(REPORTS_DIR / "median_by_category.csv")

    # ---- statistical tests (benign vs attack) ---------------------------
    rng = np.random.default_rng(RANDOM_STATE)
    sample = df.iloc[rng.choice(len(df), size=min(200_000, len(df)), replace=False)]
    tests = {}
    for f in feats:
        a = sample.loc[sample.is_attack == 0, f].dropna()
        b = sample.loc[sample.is_attack == 1, f].dropna()
        if a.nunique() < 2 and b.nunique() < 2:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        effect = 1 - 2 * u / (len(a) * len(b))  # rank-biserial correlation
        groups = [g[f].dropna().to_numpy() for _, g in sample.groupby(CATEGORY_COLUMN) if len(g) > 20]
        h, p_kw = stats.kruskal(*groups)
        tests[f] = {"mannwhitney_p": float(p), "rank_biserial": round(float(effect), 4), "kruskal_H": round(float(h), 1), "kruskal_p": float(p_kw)}
    ranked = sorted(tests.items(), key=lambda kv: abs(kv[1]["rank_biserial"]), reverse=True)
    summary["top_discriminative_features_rank_biserial"] = {k: v["rank_biserial"] for k, v in ranked[:15]}
    summary["features_significant_kruskal_p<0.001"] = int(sum(v["kruskal_p"] < 1e-3 for v in tests.values()))
    pd.DataFrame(tests).T.to_csv(REPORTS_DIR / "statistical_tests.csv")

    port_bucket = pd.cut(df["Destination Port"], [-1, 1023, 49151, 70000], labels=["well-known", "registered", "dynamic"])
    table = pd.crosstab(port_bucket, df[CATEGORY_COLUMN])
    chi2, p_chi, dof, _ = stats.chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    summary["port_range_vs_category_chi2"] = {"chi2": round(float(chi2), 1), "p": float(p_chi), "dof": int(dof), "cramers_v": round(float(cramers_v), 3)}

    # ---- visual analysis -------------------------------------------------
    top = [k for k, _ in ranked[:20]]
    corr = sample[top].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, square=True, cbar_kws={"shrink": 0.7})
    ax.set_title("Spearman correlation of the 20 most discriminative features")
    save(fig, "04_correlation_heatmap.png")

    long = sample[KEY_FEATURES[:6] + [CATEGORY_COLUMN]].copy()
    long[KEY_FEATURES[:6]] = signed_log1p(long[KEY_FEATURES[:6]].to_numpy(dtype=float))
    long = long.melt(id_vars=CATEGORY_COLUMN, var_name="feature", value_name="signed log1p(value)")
    g = sns.catplot(data=long, x=CATEGORY_COLUMN, y="signed log1p(value)", col="feature", col_wrap=3, kind="box",
                    order=CATEGORIES, showfliers=False, sharey=False, height=3.4, aspect=1.4, palette="Set2", hue=CATEGORY_COLUMN, legend=False)
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=40)
    g.figure.suptitle("Key flow features by category (log-scaled)", y=1.02)
    g.savefig(FIGURES_DIR / "05_feature_boxplots.png", dpi=110, bbox_inches="tight"); plt.close(g.figure)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, f in zip(axes.flat, KEY_FEATURES[:6]):
        for lab, color in ((0, "#4c72b0"), (1, "#c44e52")):
            vals = signed_log1p(sample.loc[sample.is_attack == lab, f].dropna().to_numpy(dtype=float))
            sns.histplot(vals, bins=60, stat="density", element="step", fill=False, color=color, ax=ax, label="Malicious" if lab else "Normal")
        ax.set_title(f); ax.set_xlabel("signed log1p")
    axes[0, 0].legend()
    save(fig, "06_feature_distributions.png")

    top_ports = df.loc[df.is_attack == 1, "Destination Port"].value_counts().head(12).index
    port_tab = pd.crosstab(df.loc[df["Destination Port"].isin(top_ports), "Destination Port"].astype(int), df[CATEGORY_COLUMN])
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(np.log10(port_tab + 1), cmap="flare", ax=ax, cbar_kws={"label": "log10(flows+1)"})
    ax.set_title("Most attacked destination ports by category")
    save(fig, "07_ports_by_category.png")

    pca_sample = pd.concat([g.sample(n=min(len(g), 3000), random_state=RANDOM_STATE) for _, g in df.groupby(CATEGORY_COLUMN)])
    Z = StandardScaler().fit_transform(np.nan_to_num(signed_log1p(pca_sample[feats].to_numpy(dtype=float))))
    pca = PCA(n_components=10, random_state=RANDOM_STATE).fit(Z)
    P = pca.transform(Z)
    summary["pca_explained_variance_ratio"] = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.scatterplot(x=P[:, 0], y=P[:, 1], hue=pca_sample[CATEGORY_COLUMN].values, hue_order=CATEGORIES, s=8, alpha=0.6, palette="tab10", ax=ax)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax.set_title("PCA projection (stratified sample, up to 3,000 flows per category)")
    save(fig, "08_pca_projection.png")

    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("rows", "attack_ratio", "category_distribution", "port_range_vs_category_chi2")}, indent=2))


if __name__ == "__main__":
    main()
