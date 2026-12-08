from pathlib import Path
import json
import sqlite3

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/npm_modeling_dataset.csv"
META_PATH = ROOT / "artifacts/models/model_metadata.json"
METRICS_PATH = ROOT / "artifacts/metrics/final_model_metrics.json"
CURVES_PATH = ROOT / "artifacts/metrics/test_curves.json"
IMPORTANCE_PATH = ROOT / "artifacts/metrics/global_feature_importance.csv"

EDA_DIR = ROOT / "artifacts/experiments/day1_eda"
PREP_DIR = ROOT / "artifacts/experiments/day1_feature_prep"
DAY2_DIR = ROOT / "artifacts/experiments/day2"
FIGURES_DIR = ROOT / "artifacts/figures/day1"
DB_PATH = DAY2_DIR / "prediction_history.sqlite3"

router = APIRouter(prefix="/api/v1", tags=["Project Data & Analytics"])


def read_json(path):
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"Required artifact unavailable: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise HTTPException(status_code=500, detail=f"Could not read artifact: {path.name}")


def read_csv(path):
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"Required artifact unavailable: {path.name}")
    try:
        return pd.read_csv(path)
    except Exception:
        raise HTTPException(status_code=500, detail=f"Could not read artifact: {path.name}")


def records(frame):
    frame = frame.replace({np.nan: None})
    return frame.to_dict(orient="records")


def paginate(frame, page, page_size):
    total = len(frame)
    start = (page - 1) * page_size
    items = records(frame.iloc[start:start + page_size])
    return {
        "items": items,
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": (total + page_size - 1) // page_size
        }
    }


def get_dataset():
    if not DATA_PATH.exists():
        raise HTTPException(status_code=503, detail="Processed dataset is unavailable.")
    try:
        return pd.read_csv(DATA_PATH)
    except Exception:
        raise HTTPException(status_code=500, detail="Could not load processed dataset.")


def get_features():
    metadata = read_json(META_PATH)
    features = metadata.get("features")
    if not isinstance(features, list) or len(features) != 261:
        raise HTTPException(status_code=500, detail="Model feature metadata is invalid.")
    return features


@router.get("/features")
def feature_catalog(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=261),
    search: str | None = None
):
    features = get_features()

    dictionary = read_csv(EDA_DIR / "feature_dictionary.csv")
    manifest = read_csv(PREP_DIR / "model_feature_manifest.csv")

    if "feature" not in dictionary.columns or "feature" not in manifest.columns:
        raise HTTPException(status_code=500, detail="Feature artifact schema is invalid.")

    merged = pd.DataFrame({"feature": features})
    merged = merged.merge(dictionary, on="feature", how="left")
    merged = merged.merge(manifest, on="feature", how="left", suffixes=("", "_manifest"))

    if search:
        mask = merged.astype(str).apply(
            lambda column: column.str.contains(search, case=False, regex=False)
        ).any(axis=1)
        merged = merged[mask]

    return {
        "feature_count": len(features),
        "returned_count": len(merged),
        **paginate(merged.reset_index(drop=True), page, page_size)
    }


@router.get("/dataset/records")
def dataset_records(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    search: str | None = None,
    split: str | None = None,
    label: int | None = Query(None, ge=0, le=1),
    include_features: bool = False
):
    frame = get_dataset()

    if split:
        if split not in {"train", "val", "test"}:
            raise HTTPException(status_code=422, detail="split must be train, val, or test.")
        frame = frame[frame["split"] == split]

    if label is not None:
        frame = frame[frame["label"] == label]

    if search:
        mask = (
            frame["package"].astype(str).str.contains(search, case=False, regex=False)
            | frame["version"].astype(str).str.contains(search, case=False, regex=False)
        )
        frame = frame[mask]

    metadata_columns = [
        column for column in
        ["package", "version", "ecosystem", "label", "split"]
        if column in frame.columns
    ]

    if include_features:
        selected = metadata_columns + [
            feature for feature in get_features() if feature in frame.columns
        ]
    else:
        selected = metadata_columns

    frame = frame[selected].reset_index(drop=True)

    return {
        "dataset": "NPM package metadata",
        "feature_values_included": include_features,
        **paginate(frame, page, page_size)
    }


@router.get("/dataset/quality")
def dataset_quality():
    audit = read_json(PREP_DIR / "feature_preparation_audit.json")
    inspection = read_json(
        ROOT / "artifacts/experiments/day1_inspection/partition_integrity_audit.json"
    )

    return {
        "feature_preparation": audit,
        "partition_integrity": inspection,
        "interpretation": {
            "groups_crossing_splits": "Must be zero to preserve group separation.",
            "duplicate_features": "Documented in the audit; not automatically removed.",
            "presumed_benign": "Does not mean guaranteed safe."
        }
    }


@router.get("/eda/summary")
def eda_summary():
    summary = read_json(EDA_DIR / "day1_eda_summary.json")
    return {
        "summary": summary,
        "dataset": "NPM package metadata",
        "scope": "Exploratory analysis of the processed NPM dataset",
        "warning": "Exploratory associations and clusters are not proof of malicious behavior."
    }


@router.get("/eda/feature-statistics")
def eda_feature_statistics(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=261),
    search: str | None = None
):
    frame = read_csv(EDA_DIR / "numeric_feature_statistics.csv")

    if "Unnamed: 0" in frame.columns:
        frame = frame.rename(columns={"Unnamed: 0": "feature"})

    if search:
        frame = frame[
            frame["feature"].astype(str).str.contains(
                search, case=False, regex=False
            )
        ]

    return {
        "total_features": len(frame),
        **paginate(frame.reset_index(drop=True), page, page_size)
    }


@router.get("/eda/feature-comparison")
def eda_feature_comparison(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=261),
    search: str | None = None
):
    frame = read_csv(EDA_DIR / "feature_label_comparison.csv")

    if search:
        frame = frame[
            frame["feature"].astype(str).str.contains(
                search, case=False, regex=False
            )
        ]

    return {
        "description": "Descriptive comparison of feature values by dataset label.",
        "caution": "Differences are associations, not causal evidence.",
        **paginate(frame.reset_index(drop=True), page, page_size)
    }


@router.get("/eda/pca")
def eda_pca(
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=1000),
    split: str | None = None
):
    frame = read_csv(EDA_DIR / "pca_2d_coordinates.csv")

    if split:
        if split not in {"train", "val", "test"}:
            raise HTTPException(status_code=422, detail="Invalid split.")
        frame = frame[frame["split"] == split]

    summary = read_json(EDA_DIR / "day1_eda_summary.json")

    return {
        "method": "PCA",
        "components": ["PC1", "PC2"],
        "explained_variance_ratio": summary["pca_2d_explained_variance_ratio"],
        "total_explained_variance": summary["pca_2d_total_explained_variance"],
        **paginate(frame.reset_index(drop=True), page, page_size)
    }


@router.get("/eda/clusters")
def eda_clusters(
    page: int = Query(1, ge=1),
    page_size: int = Query(100, ge=1, le=1000),
    split: str | None = None
):
    frame = read_csv(EDA_DIR / "kmeans_cluster_assignments.csv")

    if split:
        if split not in {"train", "val", "test"}:
            raise HTTPException(status_code=422, detail="Invalid split.")
        frame = frame[frame["split"] == split]

    summary = read_json(EDA_DIR / "day1_eda_summary.json")

    return {
        "method": "K-Means",
        "selected_k": summary["selected_k_by_training_silhouette"],
        "training_silhouette": summary["selected_k_training_silhouette"],
        "caution": "A low silhouette score indicates weak cluster separation.",
        **paginate(frame.reset_index(drop=True), page, page_size)
    }


@router.get("/eda/kmeans-model-selection")
def kmeans_model_selection():
    frame = read_csv(EDA_DIR / "kmeans_model_selection.csv")
    summary = read_json(EDA_DIR / "day1_eda_summary.json")
    return {
        "selected_k": summary["selected_k_by_training_silhouette"],
        "selection_basis": "Training silhouette score",
        "results": records(frame)
    }


@router.get("/eda/figures")
def eda_figures():
    if not FIGURES_DIR.exists():
        raise HTTPException(status_code=503, detail="EDA figures are unavailable.")

    figures = sorted(FIGURES_DIR.glob("*.png"))
    return {
        "count": len(figures),
        "items": [
            {
                "filename": item.name,
                "url": f"/api/v1/eda/figures/{item.name}",
                "size_bytes": item.stat().st_size,
                "format": "PNG"
            }
            for item in figures
        ]
    }


@router.get("/eda/figures/{filename}")
def eda_figure_file(filename: str):
    if Path(filename).name != filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid figure filename.")

    path = FIGURES_DIR / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Figure not found.")

    return FileResponse(path, media_type="image/png", filename=filename)


@router.get("/metrics/curves")
def evaluation_curves():
    curves = read_json(CURVES_PATH)

    required = {
        "roc_curve": ("fpr", "tpr"),
        "precision_recall_curve": ("precision", "recall")
    }

    for curve_name, keys in required.items():
        curve = curves.get(curve_name, {})
        if not all(key in curve for key in keys):
            raise HTTPException(status_code=500, detail="Curve artifact schema is invalid.")

        arrays = [np.asarray(curve[key], dtype=float) for key in keys]
        if (
            len(arrays[0]) != len(arrays[1])
            or len(arrays[0]) == 0
            or not all(np.isfinite(array).all() for array in arrays)
        ):
            raise HTTPException(status_code=500, detail="Curve data failed validation.")

    return {
        "evaluation_scope": "Independent test set",
        "source": "Saved test_curves.json generated after model selection.",
        "selection_usage": False,
        "roc_curve": curves["roc_curve"],
        "precision_recall_curve": curves["precision_recall_curve"],
        "warning": "These curves describe the independent test evaluation. They must not be used to tune or select the model."
    }


@router.get("/models/cross-validation")
def grouped_cross_validation():
    experiments = read_json(DAY2_DIR / "grouped_cv_results.json")

    if not isinstance(experiments, list):
        raise HTTPException(status_code=500, detail="Grouped CV artifact schema is invalid.")

    grouped = {}
    for item in experiments:
        name = item["model"]
        grouped.setdefault(name, []).append(item)

    return {
        "method": "StratifiedGroupKFold",
        "folds_per_configuration": 3,
        "selection_scope": "Training partition only",
        "total_configurations": len(experiments),
        "models": [
            {"model": name, "configurations": configurations}
            for name, configurations in sorted(grouped.items())
        ]
    }


@router.get("/history/query")
def query_prediction_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    search: str | None = None,
    label: int | None = Query(None, ge=0, le=1),
    date_from: str | None = None,
    date_to: str | None = None
):
    if not DB_PATH.exists():
        return {
            "items": [],
            "pagination": {
                "page": page, "page_size": page_size,
                "total": 0, "total_pages": 0
            }
        }

    conditions = []
    parameters = []

    if search:
        conditions.append("package_name LIKE ?")
        parameters.append(f"%{search}%")

    if label is not None:
        conditions.append("predicted_label = ?")
        parameters.append(label)

    if date_from:
        conditions.append("created_at >= ?")
        parameters.append(date_from)

    if date_to:
        conditions.append("created_at <= ?")
        parameters.append(date_to)

    where = " WHERE " + " AND ".join(conditions) if conditions else ""

    try:
        with sqlite3.connect(DB_PATH) as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM prediction_history" + where,
                parameters
            ).fetchone()[0]

            rows = conn.execute(
                "SELECT id, created_at, package_name, predicted_label, "
                "probability_malicious, model_name "
                "FROM prediction_history" + where +
                " ORDER BY id DESC LIMIT ? OFFSET ?",
                parameters + [page_size, (page - 1) * page_size]
            ).fetchall()
    except sqlite3.Error:
        raise HTTPException(status_code=500, detail="Could not query prediction history.")

    items = [
        {
            "id": row[0],
            "created_at": row[1],
            "package_name": row[2],
            "prediction": row[3],
            "prediction_label": "Malicious" if row[3] == 1 else "Presumed Benign",
            "probability_malicious": row[4],
            "model": row[5]
        }
        for row in rows
    ]

    return {
        "items": items,
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": (total + page_size - 1) // page_size
        }
    }


@router.get("/reports/summary")
def report_summary():
    metrics = read_json(METRICS_PATH)
    metadata = read_json(META_PATH)
    audit = read_json(PREP_DIR / "feature_preparation_audit.json")

    return {
        "project": metrics.get("project"),
        "dataset": metrics.get("dataset"),
        "model": metadata.get("model_name"),
        "feature_count": metadata.get("feature_count"),
        "dataset_rows": metrics.get("rows"),
        "validation_metrics": metrics.get("validation_metrics_all_models"),
        "independent_test_metrics": metrics.get("independent_test_metrics"),
        "feature_preparation_audit": audit,
        "evaluation_protocol": {
            "test_evaluated_once_after_model_selection": metrics.get(
                "test_evaluated_once_after_model_selection"
            ),
            "test_used_for_selection": False
        },
        "warning": metrics.get("warning")
    }
