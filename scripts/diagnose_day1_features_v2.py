from pathlib import Path
import pandas as pd
import numpy as np

root = Path(".")
df = pd.read_csv(
    root / "data/processed/npm_dataset_with_splits.csv",
    low_memory=False
)
train = df.loc[df["split"].eq("train")].copy()

features = pd.read_csv(
    root / "artifacts/experiments/day1_eda/feature_dictionary.csv"
)["feature"].tolist()

X = train[features].apply(pd.to_numeric, errors="coerce")

print("\n========== 1. TRAIN-ONLY CONSTANT FEATURES ==========")
unique_counts = X.nunique(dropna=False).sort_values()
constant = unique_counts[unique_counts <= 1]

print("Total candidate features:", len(features))
print("Constant in TRAIN:", len(constant))
for name, count in constant.items():
    print(f"{name}: unique_values={count}")

print("\n========== 2. EXACT DUPLICATE GROUPS IN TRAIN ==========")
# Hashes are used only to find possible matches.
# Series.equals performs the actual exact-equality verification.
buckets = {}
groups = []

for col in X.columns:
    s = X[col]
    signature = int(pd.util.hash_pandas_object(s, index=False).sum())
    matched = False

    for group in buckets.get(signature, []):
        if s.equals(X[group[0]]):
            group.append(col)
            matched = True
            break

    if not matched:
        buckets.setdefault(signature, []).append([col])

groups = [
    group for bucket in buckets.values()
    for group in bucket if len(group) > 1
]

print("Exact duplicate groups:", len(groups))
for i, group in enumerate(groups, 1):
    print(f"\nGroup {i} ({len(group)} features):")
    print(" | ".join(group))

print("\n========== 3. PERFECT SPEARMAN PAIRS ==========")
corr = X.corr(method="spearman").abs()
perfect = []

for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        value = corr.iat[i, j]
        if pd.notna(value) and value >= 0.999999:
            perfect.append((
                corr.columns[i], corr.columns[j], float(value)
            ))

print("Perfect/near-perfect pairs:", len(perfect))
for a, b, value in perfect[:80]:
    print(f"{value:.6f} | {a} <-> {b}")

print("\n========== 4. FEATURE FILTERING CODE ==========")
lines = (
    root / "scripts/run_day1_eda.py"
).read_text(encoding="utf-8").splitlines()

for start, end in [(65, 130), (130, 180)]:
    print(f"\n--- Lines {start}-{end} ---")
    for n in range(start, min(end, len(lines)) + 1):
        print(f"{n}: {lines[n-1]}")

print("\n========== DIAGNOSTIC COMPLETE ==========")
