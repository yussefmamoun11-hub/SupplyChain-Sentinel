from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(".")
INPUT = ROOT / "data/processed/npm_dataset_with_splits.csv"
EDA = ROOT / "artifacts/experiments/day1_eda"
OUT_DATA = ROOT / "data/processed/npm_modeling_dataset.csv"
OUT_REPORTS = ROOT / "artifacts/experiments/day1_feature_prep"
DOC = ROOT / "docs/day1-feature-preparation.md"

OUT_REPORTS.mkdir(parents=True, exist_ok=True)

print("Loading processed NPM dataset...")
df = pd.read_csv(INPUT, low_memory=False)

required_metadata = [
    "package", "version", "ecosystem", "group_id", "split", "label"
]
missing_metadata = [c for c in required_metadata if c not in df.columns]
if missing_metadata:
    raise ValueError(f"Missing required metadata: {missing_metadata}")

dictionary = pd.read_csv(EDA / "feature_dictionary.csv")
features = dictionary["feature"].dropna().astype(str).tolist()

if not features or len(features) != len(set(features)):
    raise ValueError("Feature list is empty or contains duplicate names.")

missing_features = [c for c in features if c not in df.columns]
if missing_features:
    raise ValueError(f"Features missing from dataset: {missing_features[:20]}")

if not set(df["split"].unique()).issubset({"train", "val", "test"}):
    raise ValueError("Unexpected split values.")

if not set(df["label"].dropna().unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels.")

train_mask = df["split"].eq("train")
if train_mask.sum() == 0:
    raise ValueError("Training partition is empty.")

X = df[features].apply(pd.to_numeric, errors="coerce")

# Reject invalid numeric values rather than silently hiding them.
if X.isna().any().any():
    bad = X.columns[X.isna().any()].tolist()
    raise ValueError(f"Missing/non-numeric feature values found: {bad[:20]}")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Infinite feature values found.")

X_train = X.loc[train_mask]

# Feature eligibility is determined using TRAIN only.
unique_train = X_train.nunique(dropna=False)
constant_features = unique_train[unique_train <= 1].index.tolist()
retained_features = [c for c in features if c not in constant_features]

if len(retained_features) < 2:
    raise ValueError("Too few features remain after train-only constant filtering.")

# Find exact duplicates within TRAIN, but do not automatically remove them.
# They are documented for a deliberate modeling decision later.
buckets = {}
duplicate_groups = []

for col in retained_features:
    series = X_train[col]
    signature = int(pd.util.hash_pandas_object(series, index=False).sum())
    matched = False

    for group in buckets.get(signature, []):
        if series.equals(X_train[group[0]]):
            group.append(col)
            matched = True
            break

    if not matched:
        buckets.setdefault(signature, []).append([col])

duplicate_groups = [
    group
    for bucket in buckets.values()
    for group in bucket
    if len(group) > 1
]

duplicate_rows = []
for group_id, group in enumerate(duplicate_groups, start=1):
    for feature in group:
        duplicate_rows.append({
            "duplicate_group": group_id,
            "feature": feature,
            "group_size": len(group),
            "comparison_scope": "Training partition only",
            "action": "Retained; review during model pipeline design"
        })

pd.DataFrame(duplicate_rows).to_csv(
    OUT_REPORTS / "exact_duplicate_feature_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

# Build an explicit feature manifest.
manifest = pd.DataFrame({
    "feature": features,
    "train_unique_values": [int(unique_train[c]) for c in features],
    "train_missing_values": [int(X_train[c].isna().sum()) for c in features],
    "full_dataset_missing_values": [int(X[c].isna().sum()) for c in features],
    "model_candidate": [c in retained_features for c in features],
    "decision": [
        "Retained"
        if c in retained_features
        else "Excluded: constant in training partition"
        for c in features
    ]
})

manifest.to_csv(
    OUT_REPORTS / "model_feature_manifest.csv",
    index=False,
    encoding="utf-8-sig"
)

# Preserve only legitimate metadata plus retained numeric features.
model_columns = required_metadata + retained_features
model_df = df[model_columns].copy()

# Integrity checks.
if len(model_df) != len(df):
    raise AssertionError("Row count changed unexpectedly.")

if model_df[required_metadata].isna().any().any():
    raise AssertionError("Missing values found in required metadata.")

if not model_df["split"].eq("train").any():
    raise AssertionError("Training split disappeared.")

group_split_counts = (
    model_df.groupby("group_id")["split"].nunique()
)
crossing_groups = int((group_split_counts > 1).sum())

if crossing_groups:
    raise AssertionError(
        f"{crossing_groups} groups cross partition boundaries."
    )

for feature in retained_features:
    if X_train[feature].nunique(dropna=False) <= 1:
        raise AssertionError(f"Constant feature was retained: {feature}")

# Verify metadata and target are not in the feature list.
for forbidden in required_metadata:
    if forbidden in retained_features:
        raise AssertionError(f"Leakage/metadata column in features: {forbidden}")

model_df.to_csv(OUT_DATA, index=False, encoding="utf-8-sig")

audit = {
    "input_file": str(INPUT),
    "output_file": str(OUT_DATA),
    "rows": int(len(model_df)),
    "output_columns": int(len(model_df.columns)),
    "original_candidate_features": int(len(features)),
    "train_constant_features_excluded": int(len(constant_features)),
    "retained_model_candidate_features": int(len(retained_features)),
    "exact_duplicate_groups_in_training": int(len(duplicate_groups)),
    "exact_duplicate_features_in_groups": int(
        sum(len(g) for g in duplicate_groups)
    ),
    "duplicate_features_removed": 0,
    "missing_values_in_retained_features": int(
        model_df[retained_features].isna().sum().sum()
    ),
    "infinite_values_in_retained_features": 0,
    "split_counts": {
        str(k): int(v)
        for k, v in model_df["split"].value_counts().items()
    },
    "label_counts": {
        str(k): int(v)
        for k, v in model_df["label"].value_counts().items()
    },
    "unique_groups": int(model_df["group_id"].nunique()),
    "groups_crossing_splits": crossing_groups,
    "raw_data_modified": False,
    "source_processed_dataset_modified": False,
    "feature_selection_scope": "Training partition only",
    "duplicate_handling": (
        "Exact duplicate groups documented but retained for explicit "
        "model-pipeline decision."
    ),
    "retained_feature_sha256": hashlib.sha256(
        "\n".join(retained_features).encode("utf-8")
    ).hexdigest()
}

(OUT_REPORTS / "feature_preparation_audit.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8"
)

doc = [
    "# Day 1 — Feature Preparation",
    "",
    "## Modeling dataset",
    f"- Records: {len(model_df):,}",
    f"- Original numeric candidates: {len(features):,}",
    f"- Training-constant features excluded: {len(constant_features):,}",
    f"- Retained model candidates: {len(retained_features):,}",
    "",
    "## Feature selection policy",
    "- Constant-feature detection was fitted using the training partition only.",
    "- Validation and test data were not used to decide feature eligibility.",
    "- Target, package identifiers, version identifiers, group IDs, split assignments, timestamps, and raw maintainer identity are excluded from model features.",
    "- Current-state cur_ features remain excluded from point-in-time analysis.",
    "- Exact duplicate feature groups were documented using training rows and retained for an explicit modeling decision.",
    "- High Spearman correlation alone was not used as an automatic deletion rule.",
    "",
    "## Data quality",
    f"- Missing values in retained features: {audit['missing_values_in_retained_features']}",
    f"- Infinite values in retained features: {audit['infinite_values_in_retained_features']}",
    f"- Groups crossing partitions: {crossing_groups}",
    "- No rows were deleted.",
    "- Raw source files and the original processed dataset were not modified.",
    "",
    "## Output",
    f"- `{OUT_DATA.as_posix()}`",
    f"- `{(OUT_REPORTS / 'model_feature_manifest.csv').as_posix()}`",
    f"- `{(OUT_REPORTS / 'exact_duplicate_feature_groups.csv').as_posix()}`",
    f"- `{(OUT_REPORTS / 'feature_preparation_audit.json').as_posix()}`",
    "",
    "## Interpretation",
    "- Presumed Benign is not a guarantee of package safety.",
    "- These are model candidates, not a final model-selected feature set.",
    "- Scaling, model-specific preprocessing, and any further selection belong inside the training-only ML pipeline."
]

DOC.write_text("\n".join(doc) + "\n", encoding="utf-8")

print("\n========== FEATURE PREPARATION RESULTS ==========")
print(f"Rows: {len(model_df):,}")
print(f"Original candidates: {len(features):,}")
print(f"Train-constant features excluded: {len(constant_features):,}")
print(f"Retained model candidates: {len(retained_features):,}")
print(f"Exact duplicate groups documented: {len(duplicate_groups):,}")
print("Duplicate features automatically removed: 0")
print(f"Missing values in retained features: {audit['missing_values_in_retained_features']}")
print(f"Groups crossing splits: {crossing_groups}")
print(f"Output: {OUT_DATA}")
print(f"Audit: {OUT_REPORTS / 'feature_preparation_audit.json'}")
print(f"Documentation: {DOC}")
print("\nDAY 1 FEATURE PREPARATION PASSED")
