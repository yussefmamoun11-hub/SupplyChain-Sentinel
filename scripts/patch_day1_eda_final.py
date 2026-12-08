from pathlib import Path
import shutil

path = Path("scripts/run_day1_eda.py")
source = path.read_text(encoding="utf-8")

backup = Path("scripts/run_day1_eda.py.pre_final_leakage_fix")
if not backup.exists():
    shutil.copy2(path, backup)

old_block = '''# Remove only features that contain no usable information.
usable_features = []
all_missing = []
constant = []

for col in numeric_features:
    if df[col].notna().sum() == 0:
        all_missing.append(col)
        excluded_rows.append({"column": col, "reason": "All values missing"})
    elif df[col].nunique(dropna=True) <= 1:
        constant.append(col)
        excluded_rows.append({"column": col, "reason": "Constant feature"})
    else:
        usable_features.append(col)

if len(usable_features) < 2:
    raise ValueError("Fewer than two usable numeric features remain.")

train_mask = df["split"].eq("train")
if train_mask.sum() < 20:
    raise ValueError("Training partition is too small for PCA and clustering.")
'''

new_block = '''# Feature eligibility is determined using TRAIN only.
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
'''

if source.count(old_block) != 1:
    raise RuntimeError(
        "Could not find the exact feature-filtering block once. "
        "No changes were written."
    )

source = source.replace(old_block, new_block)

old_cluster = '''cluster_label_table = pd.crosstab(
    cluster_frame["cluster"],
    cluster_frame["label"],
    normalize="index"
)
'''

new_cluster = '''# Label-to-cluster relationship is reported on TRAIN only.
cluster_label_table = pd.crosstab(
    cluster_frame.loc[train_mask, "cluster"],
    cluster_frame.loc[train_mask, "label"],
    normalize="index"
)
'''

if source.count(old_cluster) != 1:
    raise RuntimeError(
        "Could not find the exact cluster-label table block once. "
        "No changes were written."
    )

source = source.replace(old_cluster, new_cluster)

old_dictionary = '''        "missing_count": int(df[col].isna().sum()),
        "missing_pct": float(df[col].isna().mean() * 100),
        "unique_values": int(df[col].nunique(dropna=True)),
'''

new_dictionary = '''        "missing_count": int(train_df[col].isna().sum()),
        "missing_pct": float(train_df[col].isna().mean() * 100),
        "unique_values": int(train_df[col].nunique(dropna=True)),
'''

if source.count(old_dictionary) != 1:
    raise RuntimeError(
        "Could not find the exact feature dictionary block once. "
        "No changes were written."
    )

source = source.replace(old_dictionary, new_dictionary)

source = source.replace(
    '"Imputer, scaler, PCA, and K-Means were fitted using training data only.",',
    '"Imputer, scaler, PCA, and K-Means were fitted using training data only.",\n'
    '        "Feature eligibility and constant-feature filtering used training data only.",\n'
    '        "Cluster-label distribution was calculated using training rows only.",'
)

source = source.replace(
    '"- Excluded all-missing and constant features.",',
    '"- Excluded features all-missing or constant in the training partition.",'
)

source = source.replace(
    '"- Cluster-label relationships are descriptive, not proof of maliciousness.",',
    '"- Cluster-label relationships are calculated on training rows only and are descriptive, not proof of maliciousness.",'
)

path.write_text(source, encoding="utf-8")
print("EDA script patched successfully.")
print(f"Backup: {backup}")
