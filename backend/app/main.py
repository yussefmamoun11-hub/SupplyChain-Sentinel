
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import csv
import sqlite3
import io
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts/models/supplychain_sentinel_model.joblib"
META_PATH = ROOT / "artifacts/models/model_metadata.json"
METRICS_PATH = ROOT / "artifacts/metrics/final_model_metrics.json"
IMPORTANCE_PATH = ROOT / "artifacts/metrics/global_feature_importance.csv"
DATA_PATH = ROOT / "data/processed/npm_modeling_dataset.csv"
DB_PATH = ROOT / "artifacts/experiments/day2/prediction_history.sqlite3"

# Upload limits protect the API from oversized or unbounded CSV requests.
MAX_BATCH_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_BATCH_ROWS = 5000
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS)).split(",")
    if origin.strip()
]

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

# Local development origins are allowed by default.
# Set CORS_ORIGINS to a comma-separated allowlist when deploying elsewhere.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
)

def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA journal_mode=WAL")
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

def save_history_many(records):
    if not records:
        return

    conn = None
    try:
        conn = db()
        conn.executemany(
            """
            INSERT INTO prediction_history(
                created_at, package_name, predicted_label,
                probability_malicious, model_name
            ) VALUES(?,?,?,?,?)
            """,
            [
                (
                    datetime.now(timezone.utc).isoformat(),
                    str(package)[:256],
                    int(prediction),
                    float(probability),
                    MODEL_NAME,
                )
                for package, prediction, probability in records
            ],
        )
        conn.commit()
    except sqlite3.Error:
        if conn is not None:
            conn.rollback()
        raise HTTPException(
            status_code=503,
            detail="Prediction history is temporarily unavailable.",
        ) from None
    finally:
        if conn is not None:
            conn.close()


def save_history(package, prediction, probability):
    save_history_many([(package, prediction, probability)])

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

@app.get("/api/v1/model/metadata")
def model_metadata():
    return {
        "model_name": MODEL_NAME,
        "feature_count": len(FEATURES),
        "features": FEATURES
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
        "test_curves_url": "/api/v1/metrics/curves"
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
    try:
        filename = file.filename or ""
        if Path(filename).suffix.lower() != ".csv":
            raise HTTPException(status_code=400, detail="Upload a CSV file.")

        content = await file.read(MAX_BATCH_UPLOAD_BYTES + 1)

        if len(content) > MAX_BATCH_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="CSV file exceeds the maximum allowed upload size.",
            )

        if not content or not content.strip():
            raise HTTPException(status_code=400, detail="CSV file is empty.")

        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="CSV must use UTF-8 encoding.",
            ) from None

        try:
            reader = csv.reader(io.StringIO(decoded))
            header = next(reader, None)
        except csv.Error:
            raise HTTPException(
                status_code=400,
                detail="CSV header could not be parsed.",
            ) from None

        if not header or not any(str(column).strip() for column in header):
            raise HTTPException(status_code=400, detail="CSV header is missing.")

        if len(header) > 10000:
            raise HTTPException(status_code=400, detail="CSV contains too many columns.")

        normalized_headers = [str(column).strip() for column in header]

        if any(not column for column in normalized_headers):
            raise HTTPException(
                status_code=422,
                detail="CSV contains an empty column name.",
            )

        if len(normalized_headers) != len(set(normalized_headers)):
            raise HTTPException(
                status_code=422,
                detail="CSV contains duplicate column names.",
            )

        try:
            frame = pd.read_csv(
                io.BytesIO(content),
                low_memory=False,
                on_bad_lines="error",
            )
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="CSV could not be parsed. Check its format and encoding.",
            ) from None

        if frame.empty:
            raise HTTPException(
                status_code=400,
                detail="CSV contains no data rows.",
            )

        if len(frame) > MAX_BATCH_ROWS:
            raise HTTPException(
                status_code=413,
                detail=f"CSV exceeds the maximum of {MAX_BATCH_ROWS} data rows.",
            )

        missing = sorted(set(FEATURES) - set(frame.columns))
        if missing:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "CSV is missing required model features.",
                    "missing_features": missing,
                },
            )

        try:
            X = frame[FEATURES].apply(pd.to_numeric, errors="raise")

            if X.isna().any().any():
                raise ValueError("Missing feature values are not accepted.")

            if X.isin([float("inf"), float("-inf")]).any().any():
                raise ValueError("Feature values must be finite.")
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail="CSV feature values must be numeric and finite, with no missing values.",
            ) from None

        try:
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)
            classes = list(model.classes_)
            positive_index = classes.index(1)
        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Batch prediction failed. Verify the CSV feature schema and try again.",
            ) from None

        results = []
        history_records = []

        for i, (label, probs) in enumerate(zip(predictions, probabilities)):
            if "package" in frame.columns and pd.notna(frame.iloc[i]["package"]):
                package = str(frame.iloc[i]["package"]).strip()[:256]
                if not package:
                    package = f"row-{i + 1}"
            else:
                package = f"row-{i + 1}"

            prediction = int(label)
            probability = float(probs[positive_index])

            results.append({
                "package_name": package,
                "prediction": prediction,
                "prediction_label": "Malicious" if prediction == 1 else "Presumed Benign",
                "probability_malicious": probability,
            })
            history_records.append((package, prediction, probability))

        # Persist the entire batch in one transaction rather than opening
        # a new database connection for every CSV row.
        save_history_many(history_records)

        return {
            "rows_processed": len(results),
            "results": results,
            "warning": "Presumed Benign is not a guarantee of safety. Predictions are metadata-based estimates.",
        }

    finally:
        await file.close()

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


from backend.app.extended_routes import router as extended_router
app.include_router(extended_router)
