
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
