# Day 2 — Model Training and Evaluation

## Dataset and protocol

- Dataset: NPM package metadata
- Rows: 2505
- Features: 261
- Train: 1223
- Validation: 519
- Independent test: 763
- Cross-validation: 3-fold StratifiedGroupKFold
- Random state: 42
- Positive class: Malicious (1)
- Preprocessing: Imputation and scaling are inside sklearn pipelines.
- Test data was not used for hyperparameter selection.

## Model selection

Selected model: **RandomForest**

Selection rule: Validation PR-AUC, tie-broken by validation macro-F1

Hyperparameters: `{"model__max_depth": null, "model__min_samples_leaf": 1}`

Training grouped-CV Macro-F1: 0.8780

## Independent test results

| Metric | Result |
|---|---:|
| Accuracy | 0.8716 |
| ROC-AUC | 0.9827 |
| PR-AUC | 0.9973 |
| Macro-F1 | 0.7869 |
| Weighted-F1 | 0.8878 |
| Malicious Precision | 0.9948 |
| Malicious Recall | 0.8578 |

### Confusion matrix

Rows = actual [Presumed Benign, Malicious]  
Columns = predicted [Presumed Benign, Malicious]

| Actual / Predicted | Presumed Benign | Malicious |
|---|---:|---:|
| Presumed Benign | 92 | 3 |
| Malicious | 95 | 573 |

### Per-class performance

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Presumed Benign | 0.4920 | 0.9684 | 0.6525 |
| Malicious | 0.9948 | 0.8578 | 0.9212 |

## Interpretation and limitations

- The model identifies many malicious packages, with high malicious precision.
- It missed 95 malicious packages in the independent test set.
- Presumed Benign precision is limited (0.4920); many malicious samples were predicted as Presumed Benign.
- The high PR-AUC must be interpreted alongside class imbalance and per-class metrics.
- No threshold was tuned using the independent test set.
- Presumed Benign is not a guarantee of safety.
- Predictions are estimates from package metadata, not proof of maliciousness or benignness.
- This baseline does not execute packages, inspect runtime behavior, or perform live registry scanning.

## Artifacts

- Model: `artifacts/models/supplychain_sentinel_model.joblib`
- Model metadata: `artifacts/models/model_metadata.json`
- Final metrics: `artifacts/metrics/final_model_metrics.json`
- Validation comparison: `artifacts/metrics/validation_comparison.json`
- Grouped CV: `artifacts/experiments/day2/grouped_cv_results.json`
- Feature importance: `artifacts/metrics/global_feature_importance.csv`
- Training audit: `artifacts/experiments/day2/day2_training_audit.json`
