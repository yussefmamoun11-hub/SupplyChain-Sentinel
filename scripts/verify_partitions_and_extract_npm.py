from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "artifacts" / "experiments" / "day1_inspection"
DOCS = ROOT / "docs"

PROCESSED.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

dataset_path = RAW / "dataset_versions_point_in_time.csv"
partition_path = RAW / "partition_assignment.csv"

df = pd.read_csv(dataset_path, low_memory=False)
parts = pd.read_csv(partition_path, low_memory=False)

KEY = ["package", "version", "ecosystem"]

required_dataset = KEY + ["group_id", "label"]
required_parts = KEY + ["group_id", "split"]

for col in required_dataset:
    if col not in df.columns:
        raise ValueError(f"Dataset missing required column: {col}")

for col in required_parts:
    if col not in parts.columns:
        raise ValueError(f"Partition file missing required column: {col}")

# Normalize key fields only in temporary in-memory copies.
left = df.copy()
right = parts[KEY + ["group_id", "split"]].copy()

for col in KEY:
    left[col] = left[col].astype("string").str.strip()
    right[col] = right[col].astype("string").str.strip()

if left[KEY].isna().any().any():
    raise ValueError("Null values found in dataset composite key.")

if right[KEY].isna().any().any():
    raise ValueError("Null values found in partition composite key.")

left_duplicates = int(left.duplicated(KEY, keep=False).sum())
right_duplicates = int(right.duplicated(KEY, keep=False).sum())

print("\n========== COMPOSITE KEY AUDIT ==========")
print(f"Dataset rows: {len(left):,}")
print(f"Partition rows: {len(right):,}")
print(f"Dataset duplicate-key rows: {left_duplicates:,}")
print(f"Partition duplicate-key rows: {right_duplicates:,}")

if left_duplicates or right_duplicates:
    raise ValueError(
        "Composite key is not unique in both files. "
        "Do not merge until the correct key is investigated."
    )

if left["group_id"].isna().any():
    raise ValueError("Dataset contains missing group_id values.")

if right["group_id"].isna().any():
    raise ValueError("Partition file contains missing group_id values.")

# Ensure group IDs agree across both files for every composite key.
merged = left.merge(
    right,
    on=KEY,
    how="outer",
    suffixes=("_dataset", "_partition"),
    indicator=True,
    validate="one_to_one"
)

merge_counts = {
    str(k): int(v)
    for k, v in merged["_merge"].value_counts().items()
}

unmatched = merged[merged["_merge"] != "both"]
if not unmatched.empty:
    unmatched.to_csv(
        OUT / "unmatched_partition_records.csv",
        index=False,
        encoding="utf-8-sig"
    )
    raise ValueError(
        f"Join failed: {len(unmatched)} unmatched records. "
        "See unmatched_partition_records.csv"
    )

group_mismatch = (
    merged["group_id_dataset"].astype("string")
    != merged["group_id_partition"].astype("string")
)

if group_mismatch.any():
    merged.loc[group_mismatch].to_csv(
        OUT / "group_id_mismatches.csv",
        index=False,
        encoding="utf-8-sig"
    )
    raise ValueError(
        f"group_id mismatch in {int(group_mismatch.sum())} records."
    )

# Attach verified split assignments without changing source features.
verified = df.copy()
verified["_join_key_package"] = df["package"].astype("string").str.strip()
verified["_join_key_version"] = df["version"].astype("string").str.strip()
verified["_join_key_ecosystem"] = df["ecosystem"].astype("string").str.strip()

right_lookup = right.rename(columns={
    "package": "_join_key_package",
    "version": "_join_key_version",
    "ecosystem": "_join_key_ecosystem",
    "group_id": "_partition_group_id"
})

verified = verified.merge(
    right_lookup,
    on=[
        "_join_key_package",
        "_join_key_version",
        "_join_key_ecosystem"
    ],
    how="left",
    validate="one_to_one",
    indicator="_partition_match"
)

if not (verified["_partition_match"] == "both").all():
    raise ValueError("Verified split attachment contains unmatched rows.")

if not (
    verified["group_id"].astype("string")
    == verified["_partition_group_id"].astype("string")
).all():
    raise ValueError("Attached partition group IDs do not match dataset group IDs.")

verified = verified.drop(columns=[
    "_join_key_package",
    "_join_key_version",
    "_join_key_ecosystem",
    "_partition_group_id",
    "_partition_match"
])

if verified["split"].isna().any():
    raise ValueError("Missing split assignments detected.")

valid_splits = set(verified["split"].dropna().astype(str).unique())
print(f"\nObserved split values: {sorted(valid_splits)}")

# Verify that no group crosses split boundaries.
group_split_counts = verified.groupby("group_id")["split"].nunique()
crossing_groups = group_split_counts[group_split_counts > 1]

if len(crossing_groups):
    crossing_groups.to_csv(OUT / "groups_crossing_splits.csv")
    raise ValueError(
        f"{len(crossing_groups)} groups cross partition boundaries."
    )

# Create the NPM-only dataset.
npm = verified[
    verified["ecosystem"].astype("string").str.lower().eq("npm")
].copy()

if npm.empty:
    raise ValueError("NPM subset is empty.")

if len(npm) != int(
    verified["ecosystem"].astype("string").str.lower().eq("npm").sum()
):
    raise AssertionError("NPM row count verification failed.")

if npm["split"].isna().any():
    raise ValueError("NPM subset has missing split values.")

npm_group_split_counts = npm.groupby("group_id")["split"].nunique()
if (npm_group_split_counts > 1).any():
    raise ValueError("An NPM group appears in multiple splits.")

# Preserve all original feature columns plus verified split.
npm_output = PROCESSED / "npm_dataset_with_splits.csv"
npm.to_csv(npm_output, index=False, encoding="utf-8-sig")

# Produce a split summary.
split_summary = (
    npm.groupby(["split", "label"], dropna=False)
    .size()
    .unstack(fill_value=0)
)

split_summary.to_csv(
    OUT / "npm_split_label_distribution.csv",
    encoding="utf-8-sig"
)

ecosystem_summary = (
    verified.groupby(["ecosystem", "split"], dropna=False)
    .size()
    .unstack(fill_value=0)
)

ecosystem_summary.to_csv(
    OUT / "ecosystem_split_distribution.csv",
    encoding="utf-8-sig"
)

audit = {
    "composite_key": KEY,
    "dataset_rows": int(len(df)),
    "partition_rows": int(len(parts)),
    "dataset_unique_composite_key": bool(not left.duplicated(KEY).any()),
    "partition_unique_composite_key": bool(not right.duplicated(KEY).any()),
    "merge_counts": merge_counts,
    "all_rows_matched": bool((merged["_merge"] == "both").all()),
    "group_ids_match": bool(not group_mismatch.any()),
    "observed_splits": sorted(valid_splits),
    "unique_groups_full_dataset": int(verified["group_id"].nunique()),
    "groups_crossing_splits_full_dataset": int(len(crossing_groups)),
    "npm_rows": int(len(npm)),
    "npm_unique_groups": int(npm["group_id"].nunique()),
    "npm_label_distribution": {
        str(k): int(v)
        for k, v in npm["label"].value_counts(dropna=False).items()
    },
    "npm_split_distribution": {
        str(k): int(v)
        for k, v in npm["split"].value_counts(dropna=False).items()
    },
    "npm_split_label_distribution": {
        str(split): {
            str(label): int(count)
            for label, count in row.items()
        }
        for split, row in split_summary.iterrows()
    },
    "npm_groups_crossing_splits": int(
        (npm_group_split_counts > 1).sum()
    ),
    "output_file": str(npm_output.relative_to(ROOT))
}

(OUT / "partition_integrity_audit.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8"
)

lines = [
    "# Day 1 — Partition Integrity and NPM Extraction",
    "",
    f"- Verified join key: `{', '.join(KEY)}`",
    f"- Dataset rows: {len(df):,}",
    f"- Partition rows: {len(parts):,}",
    f"- All rows matched: {audit['all_rows_matched']}",
    f"- Group IDs agree: {audit['group_ids_match']}",
    f"- Unique groups in full dataset: {audit['unique_groups_full_dataset']:,}",
    f"- Groups crossing splits: {audit['groups_crossing_splits_full_dataset']:,}",
    f"- NPM rows extracted: {len(npm):,}",
    f"- NPM unique groups: {npm['group_id'].nunique():,}",
    "",
    "## NPM label distribution",
]
for label, count in audit["npm_label_distribution"].items():
    lines.append(f"- Label {label}: {count:,}")

lines += ["", "## NPM split distribution"]
for split, count in audit["npm_split_distribution"].items():
    lines.append(f"- {split}: {count:,}")

lines += [
    "",
    "## Integrity result",
    "- Composite key was checked for uniqueness in both files.",
    "- Every dataset row was matched to exactly one partition record.",
    "- Original group IDs were checked for agreement.",
    "- No group was allowed to cross split boundaries.",
    "- Raw source files were not modified.",
    "",
    f"## Output",
    f"- `{npm_output.relative_to(ROOT)}`",
]

(DOCS / "day1-partition-integrity.md").write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("\n========== PARTITION INTEGRITY RESULTS ==========")
print(f"Verified join key: {KEY}")
print(f"Merge results: {merge_counts}")
print(f"All rows matched: {audit['all_rows_matched']}")
print(f"Group IDs match: {audit['group_ids_match']}")
print(f"Unique groups: {audit['unique_groups_full_dataset']:,}")
print(f"Groups crossing splits: {audit['groups_crossing_splits_full_dataset']:,}")

print("\nNPM subset:")
print(f"Rows: {len(npm):,}")
print(f"Columns: {len(npm.columns):,}")
print(f"Unique groups: {npm['group_id'].nunique():,}")

print("\nNPM labels:")
print(npm["label"].value_counts(dropna=False).to_string())

print("\nNPM split distribution:")
print(npm["split"].value_counts(dropna=False).to_string())

print("\nNPM labels by split:")
print(split_summary.to_string())

print("\nSaved:")
print(npm_output)
print(OUT / "partition_integrity_audit.json")
print(DOCS / "day1-partition-integrity.md")
print("\nPARTITION AUDIT AND NPM EXTRACTION PASSED")
