from pathlib import Path

path = Path("scripts/run_day1_eda.py")
source = path.read_text(encoding="utf-8")

old = "corr_features = train_variance.head(min(25, len(train_variance))).index.tolist()"
new = "corr_features = feature_relevance.head(min(25, len(feature_relevance))).index.tolist()"

count = source.count(old)
if count != 1:
    raise RuntimeError(f"Expected one remaining reference, found {count}. No changes made.")

source = source.replace(old, new, 1)

if "train_variance" in source:
    raise RuntimeError("Old train_variance reference still exists. No changes written.")

path.write_text(source, encoding="utf-8")
print("PATCH APPLIED: correlation now uses training-only Mutual Information ranking.")
