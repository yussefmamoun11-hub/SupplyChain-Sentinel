# Day 1 — Feature Preparation

## Modeling dataset
- Records: 2,505
- Original numeric candidates: 261
- Training-constant features excluded: 0
- Retained model candidates: 261

## Feature selection policy
- Constant-feature detection was fitted using the training partition only.
- Validation and test data were not used to decide feature eligibility.
- Target, package identifiers, version identifiers, group IDs, split assignments, timestamps, and raw maintainer identity are excluded from model features.
- Current-state cur_ features remain excluded from point-in-time analysis.
- Exact duplicate feature groups were documented using training rows and retained for an explicit modeling decision.
- High Spearman correlation alone was not used as an automatic deletion rule.

## Data quality
- Missing values in retained features: 0
- Infinite values in retained features: 0
- Groups crossing partitions: 0
- No rows were deleted.
- Raw source files and the original processed dataset were not modified.

## Output
- `data/processed/npm_modeling_dataset.csv`
- `artifacts/experiments/day1_feature_prep/model_feature_manifest.csv`
- `artifacts/experiments/day1_feature_prep/exact_duplicate_feature_groups.csv`
- `artifacts/experiments/day1_feature_prep/feature_preparation_audit.json`

## Interpretation
- Presumed Benign is not a guarantee of package safety.
- These are model candidates, not a final model-selected feature set.
- Scaling, model-specific preprocessing, and any further selection belong inside the training-only ML pipeline.
