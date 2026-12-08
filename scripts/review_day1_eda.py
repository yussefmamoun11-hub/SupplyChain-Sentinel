from pathlib import Path
import json
import pandas as pd

ROOT = Path(".")
REPORTS = ROOT / "artifacts/experiments/day1_eda"
INSPECTION = ROOT / "artifacts/experiments/day1_inspection"
FIGURES = ROOT / "artifacts/figures/day1"

print("\n========== 1. EDA SUMMARY ==========")
summary = json.loads((REPORTS / "day1_eda_summary.json").read_text(encoding="utf-8"))
for key, value in summary.items():
    print(f"{key}: {value}")

print("\n========== 2. EXCLUDED COLUMNS ==========")
excluded = pd.read_csv(REPORTS / "excluded_columns.csv")
print("Shape:", excluded.shape)
print("Columns:", excluded.columns.tolist())
for col in excluded.columns:
    print(f"\n{col}:")
    print(excluded[col].value_counts(dropna=False).head(20).to_string())

print("\n========== 3. FEATURE DICTIONARY ==========")
dictionary = pd.read_csv(REPORTS / "feature_dictionary.csv")
print("Shape:", dictionary.shape)
print("Columns:", dictionary.columns.tolist())
print(dictionary.head(15).to_string(index=False))

print("\n========== 4. TRAINING FEATURE RELEVANCE ==========")
relevance = pd.read_csv(REPORTS / "training_feature_relevance.csv")
print("Shape:", relevance.shape)
print(relevance.head(20).to_string(index=False))

print("\n========== 5. OUTLIER ANALYSIS ==========")
outliers = pd.read_csv(REPORTS / "iqr_outlier_analysis.csv")
print("Shape:", outliers.shape)
print(outliers.head(30).to_string(index=False))

print("\n========== 6. LABEL COMPARISON ==========")
comparison = pd.read_csv(REPORTS / "feature_label_comparison.csv")
print("Shape:", comparison.shape)
print(comparison.head(20).to_string(index=False))

print("\n========== 7. FIGURE INTEGRITY ==========")
figures = sorted(FIGURES.glob("*.png"))
print("PNG count:", len(figures))
for file in figures:
    print(f"{file.name}: {file.stat().st_size:,} bytes")

print("\n========== 8. PARTITION INTEGRITY ==========")
audit = json.loads(
    (INSPECTION / "partition_integrity_audit.json").read_text(encoding="utf-8")
)
print(json.dumps(audit, indent=2)[:12000])

print("\n========== 9. EDA FEATURE FILTERING LOGIC ==========")
lines = (ROOT / "scripts/run_day1_eda.py").read_text(encoding="utf-8").splitlines()
for start, end in [(45, 125), (440, 550)]:
    print(f"\n--- Lines {start}-{end} ---")
    for n in range(start, min(end, len(lines)) + 1):
        print(f"{n}: {lines[n-1]}")

print("\n========== REVIEW COMPLETE ==========")
