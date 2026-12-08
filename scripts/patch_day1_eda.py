from pathlib import Path

path = Path("scripts/run_day1_eda.py")
source = path.read_text(encoding="utf-8")
original = source

def replace_once(old, new, description):
    global source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"STOP: Expected exactly one match for [{description}], found {count}. "
            "No changes have been written."
        )
    source = source.replace(old, new, 1)

# 1. Add the feature-ranking method.
replace_once(
    "from sklearn.metrics import silhouette_score\n",
    "from sklearn.metrics import silhouette_score\n"
    "from sklearn.feature_selection import mutual_info_classif\n",
    "Mutual Information import"
)

# 2. Keep a dedicated training-only dataframe.
replace_once(
    'X_train = X_all.loc[train_mask].copy()\n',
    'X_train = X_all.loc[train_mask].copy()\n'
    'train_df = df.loc[train_mask].copy()\n',
    "training dataframe"
)

# 3. Replace meaningless post-scaling variance ranking with training-only MI.
replace_once(
    "# Select high-variance features using TRAIN only.\n"
    "train_variance = pd.Series(\n"
    "    np.var(X_train_scaled, axis=0),\n"
    "    index=usable_features\n"
    ").sort_values(ascending=False)\n"
    "\n"
    "top_features = train_variance.head(min(10, len(train_variance))).index.tolist()\n",
    "# Rank exploratory features using TRAIN labels only.\n"
    "# This is descriptive feature relevance, not final model feature selection.\n"
    "train_labels = train_df['label'].astype(int).to_numpy()\n"
    "mi_scores = mutual_info_classif(\n"
    "    X_train_imp,\n"
    "    train_labels,\n"
    "    random_state=RANDOM_STATE\n"
    ")\n"
    "feature_relevance = pd.Series(\n"
    "    mi_scores,\n"
    "    index=usable_features,\n"
    "    name='mutual_information'\n"
    ").sort_values(ascending=False)\n"
    "feature_relevance.to_csv(\n"
    "    REPORTS / 'training_feature_relevance.csv',\n"
    "    encoding='utf-8-sig'\n"
    ")\n"
    "top_features = feature_relevance.head(min(10, len(feature_relevance))).index.tolist()\n",
    "training-only feature ranking"
)

# 4. Ensure feature distribution plots use training rows only.
replace_once(
    "    values = df[col].dropna()\n",
    "    values = train_df[col].dropna()\n",
    "training-only histograms"
)
replace_once(
    "    sns.boxplot(x=df[col], ax=ax)\n",
    "    sns.boxplot(x=train_df[col], ax=ax)\n",
    "training-only boxplots"
)

# 5. Scatter plot uses training records and training labels only.
replace_once(
    "    scatter_data = df[[top_features[0], top_features[1], \"label\"]].dropna()\n",
    "    scatter_data = train_df[[top_features[0], top_features[1], \"label\"]].dropna()\n",
    "training-only scatter plot"
)

# 6. Correlation is calculated on training rows only.
replace_once(
    "corr = df[corr_features].corr(method=\"spearman\")\n",
    "corr = train_df[corr_features].corr(method=\"spearman\")\n",
    "training-only correlation"
)
replace_once(
    'ax.set_title("Spearman Correlation — Top 25 Training-Variance Features")\n',
    'ax.set_title("Spearman Correlation — Top 25 Training-Relevance Features")\n',
    "correlation chart title"
)

# 7. Label comparisons use training labels only.
replace_once(
    "    benign = df.loc[df[\"label\"] == 0, col].dropna()\n"
    "    malicious = df.loc[df[\"label\"] == 1, col].dropna()\n",
    "    benign = train_df.loc[train_df[\"label\"] == 0, col].dropna()\n"
    "    malicious = train_df.loc[train_df[\"label\"] == 1, col].dropna()\n",
    "training-only label comparison"
)

# 8. Outlier analysis is restricted to training records.
replace_once(
    "    s = df[col].dropna()\n",
    "    s = train_df[col].dropna()\n",
    "training-only outlier analysis"
)

# 9. Clarify methodology in the generated documentation.
replace_once(
    '        "Imputer, scaler, PCA, and K-Means were fitted using training data only.",\n',
    '        "Imputer, scaler, PCA, and K-Means were fitted using training data only.",\n'
    '        "Exploratory feature ranking used Mutual Information on training data only.",\n'
    '        "Feature distributions, correlations, label comparisons, and outlier analysis use training rows only.",\n',
    "methodology documentation"
)

if source == original:
    raise RuntimeError("No changes detected; refusing to write.")

backup = path.with_suffix(".py.pre_mi_backup")
if backup.exists():
    raise RuntimeError(
        f"Backup already exists: {backup}. No files were changed. "
        "Inspect it before deciding how to proceed."
    )

backup.write_text(original, encoding="utf-8")
path.write_text(source, encoding="utf-8")

print("PATCH APPLIED")
print(f"Backup: {backup}")
print(f"Updated: {path}")
print("Changes: training-only Mutual Information ranking and training-only feature analysis.")
