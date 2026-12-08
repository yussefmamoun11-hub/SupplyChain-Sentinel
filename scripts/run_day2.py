from pathlib import Path
import json
import itertools
import sys
import sqlite3
import warnings

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    average_precision_score, precision_recall_curve, roc_curve
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/npm_modeling_dataset.csv"
MANIFEST = ROOT / "artifacts/experiments/day1_feature_prep/model_feature_manifest.csv"
MODEL_DIR = ROOT / "artifacts/models"
METRIC_DIR = ROOT / "artifacts/metrics"
EXP_DIR = ROOT / "artifacts/experiments/day2"
BACKEND = ROOT / "backend/app"
TESTS = ROOT / "tests"

for folder in [MODEL_DIR, METRIC_DIR, EXP_DIR, BACKEND / "api",
               BACKEND / "schemas", BACKEND / "services", TESTS]:
    folder.mkdir(parents=True, exist_ok=True)

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

print("\n========== DAY 2 / DATA VALIDATION ==========")
if not DATA.exists() or not MANIFEST.exists():
    raise FileNotFoundError("Day 1 modeling dataset or feature manifest is missing.")

df = pd.read_csv(DATA, low_memory=False)
manifest = pd.read_csv(MANIFEST)
features = manifest["feature"].astype(str).tolist()

metadata = {"package", "version", "ecosystem", "group_id", "split", "label",
            "t_p", "maintainer", "canon"}

if len(df) != 2505 or len(features) != 261:
    raise ValueError(f"Unexpected Day 1 dimensions: rows={len(df)}, features={len(features)}")
if len(features) != len(set(features)):
    raise ValueError("Duplicate feature names in manifest.")
if set(features) & metadata:
    raise ValueError("Target, split, group, or metadata leakage in feature manifest.")
if not set(features).issubset(df.columns):
    raise ValueError("Manifest references missing columns.")
if df[features].isna().any().any() or not np.isfinite(df[features].to_numpy(dtype=float)).all():
    raise ValueError("Model features contain missing or infinite values.")
if set(df["label"].unique()) != {0, 1}:
    raise ValueError("Expected binary labels 0 and 1.")
if df.groupby("group_id")["split"].nunique().max() != 1:
    raise ValueError("A group crosses the original partitions.")

train = df[df["split"] == "train"].copy()
val = df[df["split"] == "val"].copy()
test = df[df["split"] == "test"].copy()

X_train, y_train, g_train = train[features], train["label"].astype(int), train["group_id"]
X_val, y_val = val[features], val["label"].astype(int)
X_test, y_test = test[features], test["label"].astype(int)

print(f"Train: {len(train)} | Validation: {len(val)} | Test: {len(test)}")
print(f"Training groups: {g_train.nunique()} | Features: {len(features)}")
print("Class counts (train):", y_train.value_counts().to_dict())

if min(y_train.value_counts()) < 3:
    raise ValueError("Insufficient minority-class examples for grouped CV.")

cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

def make_pipeline(estimator, scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

def probability_one(estimator, X):
    classes = list(estimator.classes_)
    return estimator.predict_proba(X)[:, classes.index(1)]

def calculate_metrics(estimator, X, y):
    pred = estimator.predict(X)
    prob = probability_one(estimator, X)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision_malicious": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_malicious": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_malicious": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc_average_precision": float(average_precision_score(y, prob)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y, pred, labels=[0, 1],
            target_names=["presumed_benign", "malicious"],
            output_dict=True, zero_division=0
        ),
        "positive_class": 1,
        "positive_class_meaning": "Malicious"
    }

print("\n========== DAY 2 / GROUP-AWARE MODEL SELECTION ==========")

# Each model's hyperparameters are selected by grouped CV on TRAIN only.
configurations = {
    "LogisticRegression": (
        make_pipeline(LogisticRegression(
            class_weight="balanced", max_iter=3000, random_state=42
        ), scale=True),
        [
            {"model__C": 0.1},
            {"model__C": 1.0},
            {"model__C": 10.0}
        ]
    ),
    "DecisionTree": (
        make_pipeline(DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        )),
        [
            {"model__max_depth": depth, "model__min_samples_leaf": leaf}
            for depth, leaf in itertools.product([None, 8, 16], [1, 3])
        ]
    ),
    "RandomForest": (
        make_pipeline(RandomForestClassifier(
            n_estimators=150, class_weight="balanced",
            random_state=42, n_jobs=-1
        )),
        [
            {"model__max_depth": depth, "model__min_samples_leaf": leaf}
            for depth, leaf in itertools.product([None, 16], [1, 3])
        ]
    )
}

cv_records = []
selected_configs = {}

for name, (base_pipeline, parameter_sets) in configurations.items():
    print(f"\nTuning {name} with 3-fold StratifiedGroupKFold...")
    best_score = -1.0
    best_params = None

    for params in parameter_sets:
        candidate = clone(base_pipeline).set_params(**params)
        scores = cross_val_score(
            candidate, X_train, y_train,
            groups=g_train, cv=cv, scoring="f1_macro",
            n_jobs=1, error_score="raise"
        )
        mean_score = float(np.mean(scores))
        cv_records.append({
            "model": name,
            "parameters": params,
            "fold_f1_macro": [float(x) for x in scores],
            "mean_f1_macro": mean_score,
            "std_f1_macro": float(np.std(scores))
        })
        if mean_score > best_score:
            best_score, best_params = mean_score, params

    selected_configs[name] = {
        "pipeline": clone(base_pipeline).set_params(**best_params),
        "best_cv_f1_macro": best_score,
        "best_parameters": best_params
    }
    print(f"Best CV macro-F1: {best_score:.4f} | {best_params}")

save_json(EXP_DIR / "grouped_cv_results.json", cv_records)

print("\n========== VALIDATION COMPARISON ==========")
validation_results = {}

dummy = make_pipeline(DummyClassifier(strategy="prior"))
dummy.fit(X_train, y_train)
validation_results["DummyBaseline"] = calculate_metrics(dummy, X_val, y_val)

fitted_train_models = {}
for name, config in selected_configs.items():
    estimator = config["pipeline"]
    estimator.fit(X_train, y_train)
    fitted_train_models[name] = estimator
    metrics = calculate_metrics(estimator, X_val, y_val)
    metrics["best_cv_f1_macro"] = config["best_cv_f1_macro"]
    metrics["best_parameters"] = config["best_parameters"]
    validation_results[name] = metrics
    print(
        f"{name}: PR-AUC={metrics['pr_auc_average_precision']:.4f} | "
        f"Macro-F1={metrics['f1_macro']:.4f} | "
        f"Malicious Recall={metrics['recall_malicious']:.4f}"
    )

# Model selection uses validation PR-AUC first, then macro-F1.
winner = max(
    selected_configs.keys(),
    key=lambda name: (
        validation_results[name]["pr_auc_average_precision"],
        validation_results[name]["f1_macro"]
    )
)
winner_config = selected_configs[winner]
print(f"\nSelected model from VALIDATION: {winner}")

save_json(METRIC_DIR / "validation_comparison.json", validation_results)

print("\n========== FINAL FIT / INDEPENDENT TEST ==========")
# Refit only the selected configuration on train + validation.
train_val = pd.concat([train, val], ignore_index=True)
final_model = clone(winner_config["pipeline"])
final_model.fit(train_val[features], train_val["label"].astype(int))

# The test partition is evaluated exactly once, after model selection.
test_metrics = calculate_metrics(final_model, X_test, y_test)
print(
    f"Independent Test: PR-AUC={test_metrics['pr_auc_average_precision']:.4f} | "
    f"Macro-F1={test_metrics['f1_macro']:.4f} | "
    f"Malicious Recall={test_metrics['recall_malicious']:.4f}"
)

fpr, tpr, _ = roc_curve(y_test, probability_one(final_model, X_test))
precision_curve, recall_curve, _ = precision_recall_curve(
    y_test, probability_one(final_model, X_test)
)

final_metrics = {
    "project": "SupplyChain Sentinel",
    "dataset": "NPM package metadata",
    "rows": len(df),
    "feature_count": len(features),
    "split_counts": {
        "train": len(train), "validation": len(val), "test": len(test)
    },
    "selected_model": winner,
    "selection_rule": "Validation PR-AUC, tie-broken by validation macro-F1",
    "hyperparameters": winner_config["best_parameters"],
    "grouped_cv_train_macro_f1": winner_config["best_cv_f1_macro"],
    "validation_metrics_all_models": validation_results,
    "independent_test_metrics": test_metrics,
    "test_evaluated_once_after_model_selection": True,
    "random_state": 42,
    "positive_class": "1 = Malicious",
    "warning": "Presumed Benign is not a guarantee of safety. Predictions are model estimates, not proof."
}
save_json(METRIC_DIR / "final_model_metrics.json", final_metrics)
save_json(METRIC_DIR / "test_curves.json", {
    "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    "precision_recall_curve": {
        "precision": precision_curve.tolist(),
        "recall": recall_curve.tolist()
    }
})

joblib.dump(final_model, MODEL_DIR / "supplychain_sentinel_model.joblib")
save_json(MODEL_DIR / "model_metadata.json", {
    "model_name": winner,
    "features": features,
    "feature_count": len(features),
    "positive_class": 1,
    "negative_class": 0,
    "random_state": 42,
    "training_rows": len(train_val),
    "test_rows": len(test),
    "dataset_file": "data/processed/npm_modeling_dataset.csv"
})

# Global model-level feature importance; explicitly not a per-package explanation.
fitted_estimator = final_model.named_steps["model"]
if hasattr(fitted_estimator, "feature_importances_"):
    importance_values = fitted_estimator.feature_importances_
    importance_method = "tree_feature_importances"
elif hasattr(fitted_estimator, "coef_"):
    importance_values = np.abs(fitted_estimator.coef_).ravel()
    importance_method = "absolute_logistic_coefficients"
else:
    importance_values = np.zeros(len(features))
    importance_method = "unavailable"

importance = pd.DataFrame({
    "feature": features,
    "importance": importance_values
}).sort_values("importance", ascending=False)
importance.to_csv(METRIC_DIR / "global_feature_importance.csv", index=False)

save_json(EXP_DIR / "day2_training_audit.json", {
    "train_rows": len(train),
    "validation_rows": len(val),
    "test_rows": len(test),
    "training_groups": int(g_train.nunique()),
    "selected_model": winner,
    "test_used_for_selection": False,
    "preprocessing_inside_pipeline": True,
    "group_aware_cv": "StratifiedGroupKFold",
    "cv_folds": 3,
    "importance_method": importance_method,
    "test_evaluated_once": True
})

print("\n========== GENERATING FASTAPI BACKEND ==========")

main_py = r'''
from pathlib import Path
from datetime import datetime, timezone
import json
import sqlite3
import io
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "artifacts/models/supplychain_sentinel_model.joblib"
META_PATH = ROOT / "artifacts/models/model_metadata.json"
METRICS_PATH = ROOT / "artifacts/metrics/final_model_metrics.json"
IMPORTANCE_PATH = ROOT / "artifacts/metrics/global_feature_importance.csv"
DATA_PATH = ROOT / "data/processed/npm_modeling_dataset.csv"
DB_PATH = ROOT / "artifacts/experiments/day2/prediction_history.sqlite3"

if not MODEL_PATH.exists():
    raise RuntimeError("Trained model is missing. Run scripts/run_day2.py first.")

model = joblib.load(MODEL_PATH)
metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
FEATURES = metadata["features"]
MODEL_NAME = metadata["model_name"]

app = FastAPI(
    title="SupplyChain Sentinel API",
    description="Evidence-aware NPM package metadata risk classification. Presumed Benign is not a safety guarantee.",
    version="1.0.0"
)

def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            package_name TEXT,
            predicted_label INTEGER NOT NULL,
            probability_malicious REAL NOT NULL,
            model_name TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn

class PredictionRequest(BaseModel):
    package_name: str = Field(default="unnamed-package", max_length=256)
    features: dict[str, float]

def validate_features(values):
    missing = sorted(set(FEATURES) - set(values))
    extra = sorted(set(values) - set(FEATURES))
    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"message": "Feature schema mismatch", "missing": missing, "extra": extra}
        )
    try:
        row = {name: float(values[name]) for name in FEATURES}
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="All feature values must be numeric.")
    if any(pd.isna(v) or v in (float("inf"), float("-inf")) for v in row.values()):
        raise HTTPException(status_code=422, detail="Feature values must be finite.")
    return pd.DataFrame([row], columns=FEATURES)

def classify(frame):
    probabilities = model.predict_proba(frame)[0]
    classes = list(model.classes_)
    probability = float(probabilities[classes.index(1)])
    prediction = int(model.predict(frame)[0])
    return prediction, probability

def save_history(package, prediction, probability):
    conn = db()
    conn.execute(
        "INSERT INTO prediction_history(created_at, package_name, predicted_label, probability_malicious, model_name) VALUES(?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(), package, prediction, probability, MODEL_NAME)
    )
    conn.commit()
    conn.close()

@app.get("/health")
@app.get("/api/v1/health")
def health():
    return {"status": "ok", "model_loaded": True, "model": MODEL_NAME}

@app.get("/api/v1/dataset")
def dataset_info():
    frame = pd.read_csv(DATA_PATH, usecols=["label", "split", "ecosystem"])
    labels = frame["label"].value_counts().to_dict()
    splits = frame["split"].value_counts().to_dict()
    return {
        "dataset": "NPM package metadata",
        "rows": int(len(frame)),
        "ecosystem": "npm",
        "label_counts": {str(k): int(v) for k, v in labels.items()},
        "split_counts": {str(k): int(v) for k, v in splits.items()},
        "feature_count": len(FEATURES),
        "label_meaning": {"0": "Presumed Benign", "1": "Malicious"},
        "caution": "Presumed Benign does not mean guaranteed safe."
    }

@app.get("/api/v1/metrics")
def model_metrics():
    return metrics

@app.get("/api/v1/visualizations")
def visualization_data():
    importance = pd.read_csv(IMPORTANCE_PATH).head(20)
    validation = metrics["validation_metrics_all_models"]
    return {
        "validation_comparison": [
            {
                "model": name,
                "pr_auc": values["pr_auc_average_precision"],
                "macro_f1": values["f1_macro"],
                "malicious_recall": values["recall_malicious"]
            } for name, values in validation.items()
        ],
        "test_confusion_matrix": metrics["independent_test_metrics"]["confusion_matrix"],
        "global_feature_importance": importance.to_dict(orient="records"),
        "test_curves_url": "/api/v1/metrics"
    }

@app.get("/api/v1/explain")
def explain_model():
    importance = pd.read_csv(IMPORTANCE_PATH).head(30)
    return {
        "scope": "Global model-level feature importance",
        "method": "Model coefficients or tree feature importance",
        "is_local_explanation": False,
        "features": importance.to_dict(orient="records"),
        "note": "These values describe overall model behavior, not causal evidence or a guaranteed explanation for an individual package."
    }

@app.post("/api/v1/predict")
def predict(request: PredictionRequest):
    frame = validate_features(request.features)
    prediction, probability = classify(frame)
    save_history(request.package_name, prediction, probability)
    return {
        "package_name": request.package_name,
        "prediction": prediction,
        "prediction_label": "Malicious" if prediction == 1 else "Presumed Benign",
        "probability_malicious": probability,
        "model": MODEL_NAME,
        "warning": "Presumed Benign is not a guarantee of safety. This is a metadata-based model estimate."
    }

@app.post("/api/v1/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    try:
        content = await file.read()
        frame = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}")
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise HTTPException(status_code=422, detail={"missing_features": missing})
    try:
        X = frame[FEATURES].apply(pd.to_numeric, errors="raise")
        if X.isna().any().any():
            raise ValueError("Missing feature values are not accepted.")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid feature data: {exc}")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    positive_index = classes.index(1)
    results = []
    for i, (label, probs) in enumerate(zip(predictions, probabilities)):
        package = str(frame.iloc[i]["package"]) if "package" in frame.columns else f"row-{i+1}"
        results.append({
            "package_name": package,
            "prediction": int(label),
            "prediction_label": "Malicious" if int(label) == 1 else "Presumed Benign",
            "probability_malicious": float(probs[positive_index])
        })
        save_history(package, int(label), float(probs[positive_index]))
    return {"rows_processed": len(results), "results": results}

@app.get("/api/v1/history")
def prediction_history(limit: int = 100):
    limit = max(1, min(limit, 500))
    conn = db()
    rows = conn.execute(
        "SELECT id, created_at, package_name, predicted_label, probability_malicious, model_name FROM prediction_history ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return {
        "count": len(rows),
        "items": [
            {
                "id": r[0], "created_at": r[1], "package_name": r[2],
                "prediction": r[3],
                "prediction_label": "Malicious" if r[3] == 1 else "Presumed Benign",
                "probability_malicious": r[4], "model": r[5]
            } for r in rows
        ]
    }

@app.get("/api/v1/reports/model.csv")
def download_model_report():
    rows = []
    for name, values in metrics["validation_metrics_all_models"].items():
        rows.append({
            "evaluation": "validation",
            "model": name,
            "accuracy": values["accuracy"],
            "macro_f1": values["f1_macro"],
            "malicious_precision": values["precision_malicious"],
            "malicious_recall": values["recall_malicious"],
            "pr_auc": values["pr_auc_average_precision"]
        })
    test = metrics["independent_test_metrics"]
    rows.append({
        "evaluation": "independent_test_selected_model_only",
        "model": MODEL_NAME,
        "accuracy": test["accuracy"],
        "macro_f1": test["f1_macro"],
        "malicious_precision": test["precision_malicious"],
        "malicious_recall": test["recall_malicious"],
        "pr_auc": test["pr_auc_average_precision"]
    })
    output = io.StringIO()
    pd.DataFrame(rows).to_csv(output, index=False)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=supplychain_sentinel_model_report.csv"}
    )
'''

(BACKEND / "main.py").write_text(main_py, encoding="utf-8")
(BACKEND / "__init__.py").write_text("", encoding="utf-8")
(BACKEND / "api" / "__init__.py").write_text("", encoding="utf-8")
(BACKEND / "schemas" / "__init__.py").write_text("", encoding="utf-8")
(BACKEND / "services" / "__init__.py").write_text("", encoding="utf-8")

(BASE := ROOT / "backend").joinpath("README.md").write_text(
    "# SupplyChain Sentinel API\n\n"
    "Run from the project root:\n\n"
    "```powershell\n"
    "python -m uvicorn app.main:app --app-dir backend --reload\n"
    "```\n\n"
    "Interactive API documentation: http://127.0.0.1:8000/docs\n",
    encoding="utf-8"
)

print("FastAPI backend files generated.")

print("\n========== GENERATING API TESTS ==========")
test_code = r'''
from pathlib import Path
import sys
import io
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.main import app, FEATURES

client = TestClient(app)

def sample_features():
    data = pd.read_csv(
        ROOT / "data/processed/npm_modeling_dataset.csv",
        nrows=1
    )
    return {name: float(data.iloc[0][name]) for name in FEATURES}

def test_health():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_dataset_info():
    response = client.get("/api/v1/dataset")
    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == 2505
    assert body["feature_count"] == 261

def test_metrics():
    response = client.get("/api/v1/metrics")
    assert response.status_code == 200
    assert response.json()["test_evaluated_once_after_model_selection"] is True

def test_visualization_data():
    response = client.get("/api/v1/visualizations")
    assert response.status_code == 200
    assert len(response.json()["global_feature_importance"]) > 0

def test_global_explanation():
    response = client.get("/api/v1/explain")
    assert response.status_code == 200
    assert response.json()["is_local_explanation"] is False

def test_single_prediction_and_history():
    response = client.post("/api/v1/predict", json={
        "package_name": "day2-api-test",
        "features": sample_features()
    })
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in [0, 1]
    assert 0 <= body["probability_malicious"] <= 1
    history = client.get("/api/v1/history")
    assert history.status_code == 200
    assert any(x["package_name"] == "day2-api-test" for x in history.json()["items"])

def test_prediction_rejects_missing_features():
    response = client.post("/api/v1/predict", json={
        "package_name": "invalid",
        "features": {}
    })
    assert response.status_code == 422

def test_batch_csv_prediction():
    frame = pd.read_csv(
        ROOT / "data/processed/npm_modeling_dataset.csv",
        nrows=2
    )
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    response = client.post(
        "/api/v1/predict/batch",
        files={"file": ("batch.csv", csv_bytes, "text/csv")}
    )
    assert response.status_code == 200
    assert response.json()["rows_processed"] == 2

def test_batch_rejects_non_csv():
    response = client.post(
        "/api/v1/predict/batch",
        files={"file": ("data.txt", b"not csv", "text/plain")}
    )
    assert response.status_code == 400

def test_report_download():
    response = client.get("/api/v1/reports/model.csv")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert "evaluation" in response.text
'''
(TESTS / "test_day2_api.py").write_text(test_code, encoding="utf-8")

print("\n========== DAY 2 BUILD SUMMARY ==========")
print("Selected model:", winner)
print("Validation PR-AUC:", round(
    validation_results[winner]["pr_auc_average_precision"], 4
))
print("Independent Test PR-AUC:", round(
    test_metrics["pr_auc_average_precision"], 4
))
print("Independent Test Macro-F1:", round(test_metrics["f1_macro"], 4))
print("Model:", MODEL_DIR / "supplychain_sentinel_model.joblib")
print("Metrics:", METRIC_DIR / "final_model_metrics.json")
print("API:", BACKEND / "main.py")
print("API tests:", TESTS / "test_day2_api.py")
print("\nDAY 2 TRAINING AND BACKEND GENERATION COMPLETED")
