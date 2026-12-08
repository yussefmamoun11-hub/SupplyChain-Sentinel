from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "artifacts" / "experiments" / "day1_inspection"
DOCS = ROOT / "docs"

OUT.mkdir(parents=True, exist_ok=True)
DOCS.mkdir(parents=True, exist_ok=True)

dataset_path = RAW / "dataset_versions_point_in_time.csv"
partition_path = RAW / "partition_assignment.csv"

if not dataset_path.exists() or not partition_path.exists():
    raise FileNotFoundError("One or both original CSV files are missing.")

def load_csv(path):
    # Preserve source values; do not modify raw files.
    return pd.read_csv(path, low_memory=False)

df = load_csv(dataset_path)
parts = load_csv(partition_path)

def json_safe(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return str(value)

def profile(frame, name):
    numeric = frame.select_dtypes(include=np.number)
    categorical = frame.select_dtypes(exclude=np.number)

    missing = frame.isna().sum()
    missing_pct = (missing / max(len(frame), 1) * 100).round(3)

    column_rows = []
    for col in frame.columns:
        s = frame[col]
        examples = s.dropna().astype(str).head(3).tolist()
        column_rows.append({
            "column": str(col),
            "dtype": str(s.dtype),
            "non_null": int(s.notna().sum()),
            "missing": int(s.isna().sum()),
            "missing_pct": float(missing_pct[col]),
            "unique_values": int(s.nunique(dropna=True)),
            "examples": examples
        })

    return {
        "name": name,
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "duplicate_rows": int(frame.duplicated().sum()),
        "numeric_columns": int(len(numeric.columns)),
        "non_numeric_columns": int(len(categorical.columns)),
        "all_missing_columns": frame.columns[frame.isna().all()].tolist(),
        "constant_columns": [
            str(c) for c in frame.columns if frame[c].nunique(dropna=False) <= 1
        ],
        "columns": column_rows
    }

dataset_profile = profile(df, "dataset_versions_point_in_time")
partition_profile = profile(parts, "partition_assignment")

# Detect shared columns and possible join keys without assuming one.
common_columns = sorted(set(df.columns).intersection(parts.columns))
join_candidates = []

for col in common_columns:
    left_n = int(df[col].nunique(dropna=True))
    right_n = int(parts[col].nunique(dropna=True))
    left_nonnull = int(df[col].notna().sum())
    right_nonnull = int(parts[col].notna().sum())

    overlap = set(df[col].dropna().astype(str)).intersection(
        set(parts[col].dropna().astype(str))
    )

    join_candidates.append({
        "column": str(col),
        "dataset_unique": left_n,
        "partition_unique": right_n,
        "dataset_non_null": left_nonnull,
        "partition_non_null": right_nonnull,
        "distinct_value_overlap": len(overlap),
        "dataset_is_unique": bool(df[col].is_unique),
        "partition_is_unique": bool(parts[col].is_unique)
    })

# Key label / ecosystem / group / split distributions if present.
def value_counts_for(frame, column):
    if column not in frame.columns:
        return None
    return {
        str(k): int(v)
        for k, v in frame[column].value_counts(dropna=False).items()
    }

likely_columns = {
    "label": ["label", "target", "class"],
    "ecosystem": ["ecosystem", "platform", "registry"],
    "group": ["group_id", "group", "cluster_id"],
    "package": ["package", "name", "package_name"],
    "version": ["version", "package_version"],
    "partition": ["partition", "split", "subset", "set"]
}

detected = {}
for role, options in likely_columns.items():
    detected[role] = next((c for c in options if c in df.columns), None)

partition_detected = next(
    (c for c in likely_columns["partition"] if c in parts.columns), None
)

summary = {
    "dataset": dataset_profile,
    "partition_file": partition_profile,
    "common_columns": common_columns,
    "join_candidates": join_candidates,
    "detected_dataset_columns": detected,
    "detected_partition_column": partition_detected,
    "dataset_distributions": {},
    "partition_distributions": {},
    "dataset_head": df.head(5).astype(object).where(pd.notna(df.head(5)), None).to_dict(orient="records"),
    "partition_head": parts.head(5).astype(object).where(pd.notna(parts.head(5)), None).to_dict(orient="records")
}

for role, col in detected.items():
    if col:
        summary["dataset_distributions"][role] = value_counts_for(df, col)

if partition_detected:
    summary["partition_distributions"]["partition"] = value_counts_for(
        parts, partition_detected
    )

# Save detailed machine-readable reports.
(OUT / "inspection_report.json").write_text(
    json.dumps(summary, indent=2, default=json_safe),
    encoding="utf-8"
)

pd.DataFrame(dataset_profile["columns"]).to_csv(
    OUT / "dataset_column_profile.csv", index=False, encoding="utf-8-sig"
)
pd.DataFrame(partition_profile["columns"]).to_csv(
    OUT / "partition_column_profile.csv", index=False, encoding="utf-8-sig"
)
pd.DataFrame(join_candidates).to_csv(
    OUT / "join_key_candidates.csv", index=False, encoding="utf-8-sig"
)

# Human-readable report.
lines = [
    "# Day 1 — Dataset Inspection",
    "",
    "## Dataset file",
    f"- Rows: {len(df):,}",
    f"- Columns: {len(df.columns):,}",
    f"- Duplicate rows: {int(df.duplicated().sum()):,}",
    f"- Numeric columns: {len(df.select_dtypes(include=np.number).columns):,}",
    f"- Non-numeric columns: {len(df.select_dtypes(exclude=np.number).columns):,}",
    "",
    "## Partition file",
    f"- Rows: {len(parts):,}",
    f"- Columns: {len(parts.columns):,}",
    f"- Duplicate rows: {int(parts.duplicated().sum()):,}",
    "",
    "## Detected columns",
]
for role, col in detected.items():
    lines.append(f"- {role}: `{col}`")
lines += [
    "",
    "## Shared columns",
    ", ".join(common_columns) if common_columns else "No shared columns detected.",
    "",
    "## Potential join-key candidates",
]
for item in join_candidates:
    lines.append(
        f"- `{item['column']}`: dataset unique={item['dataset_unique']:,}, "
        f"partition unique={item['partition_unique']:,}, "
        f"overlap={item['distinct_value_overlap']:,}, "
        f"unique in both={item['dataset_is_unique'] and item['partition_is_unique']}"
    )

lines += ["", "## Dataset label distribution"]
for key, value in (summary["dataset_distributions"].get("label") or {}).items():
    lines.append(f"- {key}: {value:,}")

lines += ["", "## Ecosystem distribution"]
for key, value in (summary["dataset_distributions"].get("ecosystem") or {}).items():
    lines.append(f"- {key}: {value:,}")

lines += [
    "",
    "## Notes",
    "- Original raw CSV files were read only and not modified.",
    "- No rows or columns were removed.",
    "- Join key has not been selected automatically; candidates require validation.",
    "- No model training was performed.",
]

(DOCS / "day1-dataset-inspection.md").write_text(
    "\n".join(lines), encoding="utf-8"
)

# Console summary.
print("\n========== DATASET INSPECTION SUMMARY ==========")
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
print(f"Partition shape: {parts.shape[0]:,} rows x {parts.shape[1]:,} columns")
print(f"Dataset duplicate rows: {df.duplicated().sum():,}")
print(f"Partition duplicate rows: {parts.duplicated().sum():,}")
print(f"Numeric features/columns: {len(df.select_dtypes(include=np.number).columns):,}")
print(f"Non-numeric columns: {len(df.select_dtypes(exclude=np.number).columns):,}")

print("\nDetected columns:")
for role, col in detected.items():
    print(f"  {role:12}: {col}")

print("\nDataset columns (first 35):")
print(", ".join(map(str, df.columns[:35])))
if len(df.columns) > 35:
    print(f"... plus {len(df.columns) - 35} more columns")

print("\nPartition columns:")
print(", ".join(map(str, parts.columns)))

print("\nDataset label distribution:")
if detected["label"]:
    print(df[detected["label"]].value_counts(dropna=False).to_string())
else:
    print("No conventional label column detected.")

print("\nEcosystem distribution:")
if detected["ecosystem"]:
    print(df[detected["ecosystem"]].value_counts(dropna=False).to_string())
else:
    print("No conventional ecosystem column detected.")

print("\nShared columns / join candidates:")
for item in join_candidates:
    print(
        f"  {item['column']}: overlap={item['distinct_value_overlap']:,}, "
        f"unique(dataset/partition)="
        f"{item['dataset_is_unique']}/{item['partition_is_unique']}"
    )

print("\nReports saved:")
print(OUT)
print(DOCS / "day1-dataset-inspection.md")
print("\nINSPECTION COMPLETED — RAW FILES UNCHANGED")
