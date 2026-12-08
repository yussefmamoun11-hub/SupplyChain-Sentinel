import json
from pathlib import Path

root = Path(".")
metrics = json.loads(
    (root / "artifacts/metrics/final_model_metrics.json").read_text(encoding="utf-8")
)

test = metrics["independent_test_metrics"]

print("\n========== FINAL MODEL ==========")
print("Selected model:", metrics["selected_model"])
print("Selection rule:", metrics["selection_rule"])
print("Hyperparameters:", metrics["hyperparameters"])
print("Grouped CV Macro-F1:", round(metrics["grouped_cv_train_macro_f1"], 4))

print("\n========== INDEPENDENT TEST ==========")
for key in [
    "accuracy", "precision_malicious", "recall_malicious",
    "f1_malicious", "f1_macro", "f1_weighted",
    "roc_auc", "pr_auc_average_precision"
]:
    print(f"{key}: {test[key]:.4f}")

print("\n========== CONFUSION MATRIX ==========")
print("Rows = actual [Presumed Benign, Malicious]")
print("Columns = predicted [Presumed Benign, Malicious]")
for row in test["confusion_matrix"]:
    print(row)

print("\n========== PER-CLASS REPORT ==========")
for label, values in test["classification_report"].items():
    if isinstance(values, dict) and "precision" in values:
        print(
            f"{label}: "
            f"Precision={values['precision']:.4f}, "
            f"Recall={values['recall']:.4f}, "
            f"F1={values['f1-score']:.4f}, "
            f"Support={values['support']}"
        )

print("\n========== VALIDATION COMPARISON ==========")
for name, values in metrics["validation_metrics_all_models"].items():
    print(
        f"{name}: "
        f"PR-AUC={values['pr_auc_average_precision']:.4f}, "
        f"Macro-F1={values['f1_macro']:.4f}, "
        f"Benign F1={values['classification_report']['presumed_benign']['f1-score']:.4f}, "
        f"Malicious Recall={values['recall_malicious']:.4f}"
    )

print("\nTest evaluated once:", metrics["test_evaluated_once_after_model_selection"])
print("Caution:", metrics["warning"])
