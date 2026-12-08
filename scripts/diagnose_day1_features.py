from pathlib import Path
import pandas as pd

root = Path(".")
df = pd.read_csv(root / "data/processed/npm_dataset_with_splits.csv", low_memory=False)
train = df.loc[df["split"].eq("train")].copy()

features = pd.read_csv(
    root / "artifacts/experiments/day1_eda/feature_dictionary.csv"
)["feature"].tolist()

X = train[features].apply(pd.to_numeric, errors="coerce")

print("\n========== 1. EXACT DUPLICATE FEATURES ==========")
duplicate_pairs = []
seen = {}

for col in X.columns:
    signature = pd.util.hash_pandas_object(X[col], index=False).sum()
    candidates = seen.setdefault(signature, [])
    for previous in candidates:
        if X[col].equals(X[previous]):
            duplicate_pairs.append((previous, col))
    candidates.append(col)

if duplicate_pairs:
    for a, b in duplicate_pairs:
        print(f"{a} == {b}")
else:
    print("No exact duplicate feature columns found.")

print("\n========== 2. VERY HIGH TRAINING CORRELATIONS ==========")
corr = X.corr(method="spearman").abs()
pairs = []

for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        value = corr.iat[i, j]
        if pd.notna(value) and value >= 0.995:
            pairs.append((corr.columns[i], corr.columns[j], float(value)))

pairs.sort(key=lambda x: x[2], reverse=True)
print("Pairs with |Spearman correlation| >= 0.995:", len(pairs))
for a, b, value in pairs[:60]:
    print(f"{value:.6f} | {a} <-> {b}")

print("\n========== 3. PCA / KMEANS / LABEL CODE ==========")
script = (root / "scripts/run_day1_eda.py").read_text(encoding="utf-8").splitlines()

for start, end in [(325, 455)]:
    for number in range(start, min(end, len(script)) + 1):
        print(f"{number}: {script[number - 1]}")

print("\n========== 4. SOURCE DOCUMENTATION SEARCH ==========")
source_docs = [
    root / "docs/dataset-source/README-source.md",
    root / "docs/day1-dataset-inspection.md",
    root / "docs/day1-partition-integrity.md",
]

terms = ("point-in-time", "feature", "metadata", "maintainer",
         "current-state", "label", "timestamp", "vman_", "pit_")

for file in source_docs:
    if not file.exists():
        continue
    print(f"\n--- {file} ---")
    lines = file.read_text(encoding="utf-8", errors="replace").splitlines()
    matches = [
        (i, line.strip()) for i, line in enumerate(lines, 1)
        if any(term in line.lower() for term in terms)
    ]
    for number, line in matches[:45]:
        print(f"{number}: {line[:350]}")

print("\n========== DIAGNOSTIC REVIEW COMPLETE ==========")
