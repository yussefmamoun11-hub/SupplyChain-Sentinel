from pathlib import Path
import json

root = Path(".")
metrics = json.loads(
    (root / "artifacts/metrics/final_model_metrics.json").read_text(encoding="utf-8")
)
audit = json.loads(
    (root / "artifacts/experiments/day2/day2_training_audit.json").read_text(encoding="utf-8")
)

test = metrics["independent_test_metrics"]
report = f"""# Day 2 — Model Training and Evaluation

## Dataset and protocol

- Dataset: NPM package metadata
- Rows: {metrics['rows']}
- Features: {metrics['feature_count']}
- Train: {metrics['split_counts']['train']}
- Validation: {metrics['split_counts']['validation']}
- Independent test: {metrics['split_counts']['test']}
- Cross-validation: 3-fold StratifiedGroupKFold
- Random state: {metrics['random_state']}
- Positive class: Malicious (1)
- Preprocessing: Imputation and scaling are inside sklearn pipelines.
- Test data was not used for hyperparameter selection.

## Model selection

Selected model: **{metrics['selected_model']}**

Selection rule: {metrics['selection_rule']}

Hyperparameters: `{json.dumps(metrics['hyperparameters'])}`

Training grouped-CV Macro-F1: {metrics['grouped_cv_train_macro_f1']:.4f}

## Independent test results

| Metric | Result |
|---|---:|
| Accuracy | {test['accuracy']:.4f} |
| ROC-AUC | {test['roc_auc']:.4f} |
| PR-AUC | {test['pr_auc_average_precision']:.4f} |
| Macro-F1 | {test['f1_macro']:.4f} |
| Weighted-F1 | {test['f1_weighted']:.4f} |
| Malicious Precision | {test['precision_malicious']:.4f} |
| Malicious Recall | {test['recall_malicious']:.4f} |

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
"""

(root / "docs/day2-model-evaluation.md").write_text(report, encoding="utf-8")

api_doc = """# Day 2 — API Contract

Base URL: `http://127.0.0.1:8000`

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | API and model status |
| GET | `/api/v1/dataset` | Dataset dimensions, labels and splits |
| GET | `/api/v1/metrics` | Validation and independent test metrics |
| GET | `/api/v1/visualizations` | Validation comparison, test confusion matrix, global importance |
| GET | `/api/v1/explain` | Global model-level feature importance |
| POST | `/api/v1/predict` | Single metadata-feature prediction |
| POST | `/api/v1/predict/batch` | Batch CSV prediction |
| GET | `/api/v1/history` | Persisted prediction history |
| GET | `/api/v1/reports/model.csv` | Download model evaluation CSV |

## Prediction input

`POST /api/v1/predict` expects:
- `package_name`: optional display name
- `features`: object containing exactly the 261 model feature names and numeric values

The API does not currently fetch package metadata from the NPM registry. The caller must provide the extracted feature values.

Batch CSV must contain all 261 model feature columns. A `package` column is optional.

Invalid schemas, missing values and non-finite values are rejected.

Prediction history is stored in SQLite at:
`artifacts/experiments/day2/prediction_history.sqlite3`

Global feature importance is not a package-specific explanation.

Presumed Benign does not mean guaranteed safe.
"""
(root / "docs/day2-api-contract.md").write_text(api_doc, encoding="utf-8")

model_card = f"""# Model Card — SupplyChain Sentinel

## Model
- Selected estimator: {metrics['selected_model']}
- Task: Binary classification of NPM package metadata
- Positive class: Malicious
- Negative class: Presumed Benign
- Features: {metrics['feature_count']}

## Evaluation
- Independent test PR-AUC: {test['pr_auc_average_precision']:.4f}
- Independent test ROC-AUC: {test['roc_auc']:.4f}
- Independent test Macro-F1: {test['f1_macro']:.4f}
- Malicious precision: {test['precision_malicious']:.4f}
- Malicious recall: {test['recall_malicious']:.4f}

## Intended use
Educational and research-oriented package metadata risk assessment.

## Not intended for
- Certifying a package as safe
- Replacing security review or software composition analysis
- Runtime malware detection
- Automatic blocking or removal without human review

## Known limitations
The dataset is imbalanced. The model missed 95 malicious test examples.
Presumed Benign precision was 0.4920. Outputs must be treated as risk estimates,
not ground truth or security guarantees.

The model does not execute packages or perform live registry lookups.
"""
(root / "docs/model-card.md").write_text(model_card, encoding="utf-8")

print("Created:")
print(" - docs/day2-model-evaluation.md")
print(" - docs/day2-api-contract.md")
print(" - docs/model-card.md")
print("Test evaluated once:", metrics["test_evaluated_once_after_model_selection"])
print("Training audit test used for selection:", audit["test_used_for_selection"])
