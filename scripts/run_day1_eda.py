from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data/processed/npm_dataset_with_splits.csv"
OUT = ROOT / "artifacts/figures/day1"
REPORTS = ROOT / "artifacts/experiments/day1_eda"
DOCS = ROOT / "docs"

OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")

if not INPUT.exists():
    raise FileNotFoundError(f"Missing input: {INPUT}")

df = pd.read_csv(INPUT, low_memory=False)

required = {"label", "split", "group_id", "ecosystem"}
missing_required = required - set(df.columns)
if missing_required:
    raise ValueError(f"Missing required columns: {sorted(missing_required)}")

if not set(df["label"].dropna().unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels. Expected binary labels 0 and 1.")

if df["label"].isna().any():
    raise ValueError("Target label contains missing values.")

if not df["split"].isin(["train", "val", "test"]).all():
    raise ValueError("Unexpected or missing split values.")

# Explicitly prevent metadata and target leakage.
excluded_exact = {
    "package": "Package identifier",
    "version": "Package version identifier",
    "ecosystem": "Ecosystem identifier",
    "group_id": "Grouping identifier; never a model feature",
    "split": "Partition assignment; never a model feature",
    "label": "Target variable",
    "t_p": "Point-in-time timestamp metadata",
    "maintainer": "Raw maintainer identity metadata",
}

feature_candidates = []
excluded_rows = []

for col in df.columns:
    if col in excluded_exact:
        excluded_rows.append({"column": col, "reason": excluded_exact[col]})
    elif str(col).lower().startswith("cur_"):
        excluded_rows.append({
            "column": col,
            "reason": "Current registry state; excluded from point-in-time analysis"
        })
    else:
        feature_candidates.append(col)

# Keep numeric feature candidates only; record all exclusions.
numeric_features = []
for col in feature_candidates:
    converted = pd.to_numeric(df[col], errors="coerce")
    if converted.notna().any():
        df[col] = converted.replace([np.inf, -np.inf], np.nan)
        numeric_features.append(col)
    else:
        excluded_rows.append({
            "column": col,
            "reason": "Non-numeric feature; excluded from this numeric mining pipeline"
        })

# Feature eligibility is determined using TRAIN only.
train_mask = df["split"].eq("train")
if train_mask.sum() < 20:
    raise ValueError("Training partition is too small for PCA and clustering.")

usable_features = []
all_missing = []
constant = []

for col in numeric_features:
    train_values = df.loc[train_mask, col]

    if train_values.notna().sum() == 0:
        all_missing.append(col)
        excluded_rows.append({
            "column": col,
            "reason": "All values missing in training partition"
        })
    elif train_values.nunique(dropna=True) <= 1:
        constant.append(col)
        excluded_rows.append({
            "column": col,
            "reason": "Constant in training partition"
        })
    else:
        usable_features.append(col)

if len(usable_features) < 2:
    raise ValueError("Fewer than two usable numeric features remain.")

X_all = df[usable_features].copy()
X_train = X_all.loc[train_mask].copy()
train_df = df.loc[train_mask].copy()

# Fit imputation and scaling on TRAIN only.
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imp = imputer.fit_transform(X_train)
X_all_imp = imputer.transform(X_all)

X_train_scaled = scaler.fit_transform(X_train_imp)
X_all_scaled = scaler.transform(X_all_imp)

# Core summary.
label_counts = df["label"].value_counts().sort_index()
label_pct = (label_counts / len(df) * 100).round(2)
split_counts = df["split"].value_counts()
missing_by_feature = df[usable_features].isna().sum().sort_values(ascending=False)

summary = {
    "rows": int(len(df)),
    "columns_in_processed_input": int(df.shape[1]),
    "numeric_feature_candidates": int(len(numeric_features)),
    "usable_numeric_features": int(len(usable_features)),
    "all_missing_features": all_missing,
    "constant_features": constant,
    "excluded_feature_count": int(len(excluded_rows)),
    "label_counts": {str(k): int(v) for k, v in label_counts.items()},
    "label_percentages": {str(k): float(v) for k, v in label_pct.items()},
    "split_counts": {str(k): int(v) for k, v in split_counts.items()},
    "missing_cells_in_usable_features": int(df[usable_features].isna().sum().sum()),
    "missing_feature_count": int((missing_by_feature > 0).sum()),
    "training_rows_used_for_transform_fit": int(train_mask.sum()),
    "random_state": RANDOM_STATE,
}

# 1. Class distribution.
fig, ax = plt.subplots(figsize=(7, 5))
sns.countplot(data=df, x="label", hue="label", legend=False, ax=ax)
ax.set_title("NPM Package Label Distribution")
ax.set_xlabel("Label (0 = Presumed Benign, 1 = Malicious)")
ax.set_ylabel("Package Versions")
fig.tight_layout()
fig.savefig(OUT / "01_class_distribution.png", dpi=180)
plt.close(fig)

# 2. Split distribution.
fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=df, x="split", hue="label", ax=ax)
ax.set_title("Label Distribution Across Original Splits")
ax.set_xlabel("Original Dataset Split")
ax.set_ylabel("Package Versions")
ax.legend(title="Label", labels=["0 = Presumed Benign", "1 = Malicious"])
fig.tight_layout()
fig.savefig(OUT / "02_split_label_distribution.png", dpi=180)
plt.close(fig)

# 3. Missingness overview.
missing_top = missing_by_feature[missing_by_feature > 0].head(30)
if len(missing_top):
    fig, ax = plt.subplots(figsize=(11, 7))
    missing_top.sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Top 30 Features by Missing Values")
    ax.set_xlabel("Missing Rows")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(OUT / "03_missing_values_top30.png", dpi=180)
    plt.close(fig)

# 4. Feature type overview.
type_counts = pd.Series({
    "Usable numeric": len(usable_features),
    "All missing": len(all_missing),
    "Constant": len(constant),
    "Excluded metadata / identifiers / target / current-state / non-numeric":
        len(excluded_rows) - len(all_missing) - len(constant)
})
fig, ax = plt.subplots(figsize=(9, 5))
type_counts.plot(kind="bar", ax=ax)
ax.set_title("Feature Eligibility Summary")
ax.set_ylabel("Number of Columns")
ax.tick_params(axis="x", rotation=20)
fig.tight_layout()
fig.savefig(OUT / "04_feature_eligibility.png", dpi=180)
plt.close(fig)

# 5. Statistical summaries.
feature_stats = df[usable_features].describe().T
feature_stats["missing_count"] = df[usable_features].isna().sum()
feature_stats["missing_pct"] = (
    df[usable_features].isna().mean() * 100
).round(3)
feature_stats.to_csv(REPORTS / "numeric_feature_statistics.csv", encoding="utf-8-sig")

# Rank exploratory features using TRAIN labels only.
# This is descriptive feature relevance, not final model feature selection.
train_labels = train_df['label'].astype(int).to_numpy()
mi_scores = mutual_info_classif(
    X_train_imp,
    train_labels,
    random_state=RANDOM_STATE
)
feature_relevance = pd.Series(
    mi_scores,
    index=usable_features,
    name='mutual_information'
).sort_values(ascending=False)
feature_relevance.to_csv(
    REPORTS / 'training_feature_relevance.csv',
    encoding='utf-8-sig'
)
top_features = feature_relevance.head(min(10, len(feature_relevance))).index.tolist()

# 6. Histograms for highest-variance features.
for i, col in enumerate(top_features[:8], start=1):
    values = train_df[col].dropna()
    if values.empty:
        continue
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(values, bins=35, kde=True, ax=ax)
    ax.set_title(f"Feature Distribution: {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(OUT / f"05_histogram_{i:02d}.png", dpi=160)
    plt.close(fig)

# 7. Box plots for highest-variance features.
for i, col in enumerate(top_features[:8], start=1):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(x=train_df[col], ax=ax)
    ax.set_title(f"Outlier Overview: {col}")
    ax.set_xlabel(col)
    fig.tight_layout()
    fig.savefig(OUT / f"06_boxplot_{i:02d}.png", dpi=160)
    plt.close(fig)

# 8. Scatter plot: two highest-variance features.
if len(top_features) >= 2:
    scatter_data = train_df[[top_features[0], top_features[1], "label"]].dropna()
    if len(scatter_data) > 3000:
        scatter_data = scatter_data.sample(3000, random_state=RANDOM_STATE)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=scatter_data,
        x=top_features[0],
        y=top_features[1],
        hue="label",
        alpha=0.65,
        ax=ax
    )
    ax.set_title("Feature Relationship by Package Label")
    fig.tight_layout()
    fig.savefig(OUT / "07_feature_scatter.png", dpi=180)
    plt.close(fig)

# 9. Correlation heatmap on top 25 train-variance features.
corr_features = feature_relevance.head(min(25, len(feature_relevance))).index.tolist()
corr = train_df[corr_features].corr(method="spearman")
corr.to_csv(REPORTS / "top_feature_spearman_correlation.csv", encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
ax.set_title("Spearman Correlation — Top 25 Training-Relevance Features")
fig.tight_layout()
fig.savefig(OUT / "08_correlation_heatmap.png", dpi=180)
plt.close(fig)

# 10. Compare features by label using standardized mean difference.
comparison_rows = []
for col in usable_features:
    benign = train_df.loc[train_df["label"] == 0, col].dropna()
    malicious = train_df.loc[train_df["label"] == 1, col].dropna()
    if len(benign) < 2 or len(malicious) < 2:
        continue
    pooled = np.sqrt((benign.var() + malicious.var()) / 2)
    diff = (malicious.mean() - benign.mean()) / pooled if pooled > 0 else 0
    comparison_rows.append({
        "feature": col,
        "benign_mean": float(benign.mean()),
        "malicious_mean": float(malicious.mean()),
        "standardized_mean_difference": float(diff),
        "absolute_effect_size": float(abs(diff))
    })

comparison = pd.DataFrame(comparison_rows).sort_values(
    "absolute_effect_size", ascending=False
)
comparison.to_csv(REPORTS / "feature_label_comparison.csv", index=False, encoding="utf-8-sig")

top_effect = comparison.head(15).sort_values("standardized_mean_difference")
if not top_effect.empty:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        top_effect["feature"],
        top_effect["standardized_mean_difference"]
    )
    ax.axvline(0, linewidth=1)
    ax.set_title("Top 15 Feature Differences by Label")
    ax.set_xlabel("Standardized Mean Difference (Malicious - Presumed Benign)")
    fig.tight_layout()
    fig.savefig(OUT / "09_label_feature_comparison.png", dpi=180)
    plt.close(fig)

# 11. IQR outlier analysis; descriptive only, no automatic deletion.
outlier_rows = []
for col in top_features:
    s = train_df[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = int(((s < lower) | (s > upper)).sum())
    outlier_rows.append({
        "feature": col,
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_bound": float(lower),
        "upper_bound": float(upper),
        "outlier_count": count,
        "outlier_pct": float(count / len(s) * 100)
    })

outlier_report = pd.DataFrame(outlier_rows)
outlier_report.to_csv(REPORTS / "iqr_outlier_analysis.csv", index=False, encoding="utf-8-sig")

# 12. PCA: fit only on TRAIN, transform all partitions.
pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
train_pca_2d = pca_2d.fit_transform(X_train_scaled)
all_pca_2d = pca_2d.transform(X_all_scaled)

pca_frame = pd.DataFrame({
    "PC1": all_pca_2d[:, 0],
    "PC2": all_pca_2d[:, 1],
    "label": df["label"].to_numpy(),
    "split": df["split"].to_numpy()
})
pca_frame.to_csv(REPORTS / "pca_2d_coordinates.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(9, 7))
sns.scatterplot(
    data=pca_frame,
    x="PC1",
    y="PC2",
    hue="label",
    style="split",
    alpha=0.7,
    ax=ax
)
ax.set_title("PCA Projection — Fit on Training Partition")
fig.tight_layout()
fig.savefig(OUT / "10_pca_projection.png", dpi=180)
plt.close(fig)

# PCA retaining 95% of training variance for clustering.
pca_cluster = PCA(n_components=0.95, svd_solver="full")
train_reduced = pca_cluster.fit_transform(X_train_scaled)
all_reduced = pca_cluster.transform(X_all_scaled)

# 13. K-Means selection on TRAIN only.
k_results = []
best_k = None
best_score = -1

for k in range(2, min(7, len(train_reduced))):
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=10
    )
    train_clusters = model.fit_predict(train_reduced)
    score = silhouette_score(
        train_reduced,
        train_clusters,
        sample_size=min(1000, len(train_reduced)),
        random_state=RANDOM_STATE
    )
    k_results.append({
        "k": int(k),
        "silhouette_score": float(score),
        "inertia": float(model.inertia_)
    })
    if score > best_score:
        best_score = score
        best_k = k

if best_k is None:
    raise RuntimeError("K-Means model selection failed.")

kmeans = KMeans(
    n_clusters=best_k,
    random_state=RANDOM_STATE,
    n_init=10
)
train_cluster_labels = kmeans.fit_predict(train_reduced)
all_cluster_labels = kmeans.predict(all_reduced)

cluster_frame = pd.DataFrame({
    "PC1": all_pca_2d[:, 0],
    "PC2": all_pca_2d[:, 1],
    "cluster": all_cluster_labels,
    "label": df["label"].to_numpy(),
    "split": df["split"].to_numpy()
})
cluster_frame.to_csv(REPORTS / "kmeans_cluster_assignments.csv", index=False, encoding="utf-8-sig")

pd.DataFrame(k_results).to_csv(
    REPORTS / "kmeans_model_selection.csv",
    index=False,
    encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(9, 7))
sns.scatterplot(
    data=cluster_frame,
    x="PC1",
    y="PC2",
    hue="cluster",
    palette="tab10",
    alpha=0.7,
    ax=ax
)
ax.set_title(f"K-Means Clusters (k={best_k}) — PCA Visualization")
fig.tight_layout()
fig.savefig(OUT / "11_kmeans_clusters.png", dpi=180)
plt.close(fig)

# Label-to-cluster relationship is reported on TRAIN only.
cluster_label_table = pd.crosstab(
    cluster_frame.loc[train_mask, "cluster"],
    cluster_frame.loc[train_mask, "label"],
    normalize="index"
)
cluster_label_table.to_csv(
    REPORTS / "cluster_label_distribution.csv",
    encoding="utf-8-sig"
)

# 14. Feature eligibility and data dictionary.
pd.DataFrame([
    {
        "feature": col,
        "dtype": str(df[col].dtype),
        "missing_count": int(train_df[col].isna().sum()),
        "missing_pct": float(train_df[col].isna().mean() * 100),
        "unique_values": int(train_df[col].nunique(dropna=True)),
        "model_candidate": True,
        "exclusion_reason": ""
    }
    for col in usable_features
]).to_csv(REPORTS / "feature_dictionary.csv", index=False, encoding="utf-8-sig")

pd.DataFrame(excluded_rows).to_csv(
    REPORTS / "excluded_columns.csv",
    index=False,
    encoding="utf-8-sig"
)

summary.update({
    "pca_2d_explained_variance_ratio": [
        float(x) for x in pca_2d.explained_variance_ratio_
    ],
    "pca_2d_total_explained_variance": float(
        pca_2d.explained_variance_ratio_.sum()
    ),
    "pca_95_component_count": int(pca_cluster.n_components_),
    "pca_95_explained_variance": float(
        pca_cluster.explained_variance_ratio_.sum()
    ),
    "kmeans_results": k_results,
    "selected_k_by_training_silhouette": int(best_k),
    "selected_k_training_silhouette": float(best_score),
    "outlier_analysis_features": int(len(outlier_rows)),
    "notes": [
        "Raw files were not modified.",
        "No rows were deleted by this EDA pipeline.",
        "Outliers were identified descriptively, not automatically removed.",
        "Current-state cur_ features were excluded from point-in-time analysis.",
        "Identifiers, target, split, and metadata were excluded from feature candidates.",
        "Imputer, scaler, PCA, and K-Means were fitted using training data only.",
        "Feature eligibility and constant-feature filtering used training data only.",
        "Cluster-label distribution was calculated using training rows only.",
        "Exploratory feature ranking used Mutual Information on training data only.",
        "Feature distributions, correlations, label comparisons, and outlier analysis use training rows only.",
        "PCA and K-Means are exploratory analysis, not supervised model evaluation.",
        "Presumed Benign is a dataset label, not a guarantee of package safety."
    ]
})

(REPORTS / "day1_eda_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

# Human-readable EDA report.
lines = [
    "# Day 1 — Exploratory Data Analysis and Data Mining",
    "",
    "## Dataset overview",
    f"- NPM records: {len(df):,}",
    f"- Usable numeric features: {len(usable_features):,}",
    f"- All-missing features excluded: {len(all_missing):,}",
    f"- Constant features excluded: {len(constant):,}",
    f"- Training records: {int(train_mask.sum()):,}",
    "",
    "## Target distribution",
]
for label, count in label_counts.items():
    lines.append(
        f"- Label {label}: {int(count):,} ({float(label_pct[label]):.2f}%)"
    )

lines += [
    "",
    "## Feature handling",
    "- Excluded identifiers, target, split assignment, timestamp metadata, and raw maintainer identity.",
    "- Excluded all cur_ current-state features from point-in-time analysis.",
    "- Excluded non-numeric features from this numeric analysis pipeline.",
    "- Excluded features all-missing or constant in the training partition.",
    "- Missing values were median-imputed using training data only for PCA and clustering.",
    "- Outliers were measured using IQR and were not automatically deleted.",
    "",
    "## PCA",
    f"- 2D explained variance: {summary['pca_2d_total_explained_variance']:.4f}",
    f"- Components needed for 95% variance: {summary['pca_95_component_count']}",
    f"- Actual retained variance: {summary['pca_95_explained_variance']:.4f}",
    "- PCA transformations were fitted on training data only.",
    "",
    "## K-Means",
    f"- Selected k: {best_k}",
    f"- Training silhouette score: {best_score:.4f}",
    "- k selection and fitting used training data only.",
    "- Cluster-label relationships are calculated on training rows only and are descriptive, not proof of maliciousness.",
    "",
    "## Important interpretation",
    "- The dataset is imbalanced; accuracy alone will not be sufficient in supervised evaluation.",
    "- Presumed Benign means only that the source dataset assigns label 0.",
    "- PCA and clustering are exploratory techniques, not substitutes for supervised classification.",
    "",
    "## Generated outputs",
    f"- Figures: `{OUT.relative_to(ROOT)}`",
    f"- Reports: `{REPORTS.relative_to(ROOT)}`",
    "",
    "## Limitations",
    "- This is a frozen research dataset and its labels inherit the source dataset's collection and labeling limitations.",
    "- Statistical differences are associations and do not establish causation.",
    "- Outliers were not removed automatically.",
]

(DOCS / "day1-eda-and-data-mining.md").write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n========== DAY 1 EDA RESULTS ==========")
print(f"NPM rows: {len(df):,}")
print(f"Usable numeric features: {len(usable_features):,}")
print(f"Excluded columns: {len(excluded_rows):,}")
print(f"Missing cells in usable features: {summary['missing_cells_in_usable_features']:,}")
print("\nLabel distribution:")
print(pd.DataFrame({"count": label_counts, "percentage": label_pct}).to_string())
print("\nPCA:")
print(f"2D explained variance: {summary['pca_2d_total_explained_variance']:.4f}")
print(f"Components for 95% variance: {pca_cluster.n_components_}")
print(f"Retained variance: {pca_cluster.explained_variance_ratio_.sum():.4f}")
print("\nK-Means:")
print(pd.DataFrame(k_results).to_string(index=False))
print(f"Selected k: {best_k}")
print(f"Training silhouette: {best_score:.4f}")
print("\nTop label-associated features:")
print(comparison.head(10).to_string(index=False))
print("\nSaved figures:", OUT)
print("Saved reports:", REPORTS)
print("Saved documentation:", DOCS / "day1-eda-and-data-mining.md")
print("\nDAY 1 EDA AND DATA MINING COMPLETED")
