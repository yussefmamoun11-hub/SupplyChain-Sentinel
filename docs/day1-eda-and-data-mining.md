# Day 1 — Exploratory Data Analysis and Data Mining

## Dataset overview
- NPM records: 2,505
- Usable numeric features: 261
- All-missing features excluded: 0
- Constant features excluded: 195
- Training records: 1,223

## Target distribution
- Label 0: 413 (16.49%)
- Label 1: 2,092 (83.51%)

## Feature handling
- Excluded identifiers, target, split assignment, timestamp metadata, and raw maintainer identity.
- Excluded all cur_ current-state features from point-in-time analysis.
- Excluded non-numeric features from this numeric analysis pipeline.
- Excluded features all-missing or constant in the training partition.
- Missing values were median-imputed using training data only for PCA and clustering.
- Outliers were measured using IQR and were not automatically deleted.

## PCA
- 2D explained variance: 0.0972
- Components needed for 95% variance: 104
- Actual retained variance: 0.9516
- PCA transformations were fitted on training data only.

## K-Means
- Selected k: 2
- Training silhouette score: 0.1709
- k selection and fitting used training data only.
- Cluster-label relationships are calculated on training rows only and are descriptive, not proof of maliciousness.

## Important interpretation
- The dataset is imbalanced; accuracy alone will not be sufficient in supervised evaluation.
- Presumed Benign means only that the source dataset assigns label 0.
- PCA and clustering are exploratory techniques, not substitutes for supervised classification.

## Generated outputs
- Figures: `artifacts\figures\day1`
- Reports: `artifacts\experiments\day1_eda`

## Limitations
- This is a frozen research dataset and its labels inherit the source dataset's collection and labeling limitations.
- Statistical differences are associations and do not establish causation.
- Outliers were not removed automatically.