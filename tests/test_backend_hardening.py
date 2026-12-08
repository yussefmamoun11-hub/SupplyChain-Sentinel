import io
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app import main as main_module

client = TestClient(main_module.app, raise_server_exceptions=False)


def sample_frame(rows=1):
    source = pd.read_csv(
        ROOT / "data/processed/npm_modeling_dataset.csv",
        nrows=rows,
    )
    return source[["package", *main_module.FEATURES]]


def upload_csv(content, filename="batch.csv", content_type="text/csv"):
    return client.post(
        "/api/v1/predict/batch",
        files={"file": (filename, content, content_type)},
    )


def test_batch_rejects_empty_file():
    response = upload_csv(b"")
    assert response.status_code == 400


def test_batch_rejects_header_only_csv():
    response = upload_csv((",".join(main_module.FEATURES) + "\n").encode())
    assert response.status_code == 400


def test_batch_rejects_duplicate_headers():
    headers = ["package"] + list(main_module.FEATURES)
    headers[-1] = headers[-2]
    content = (",".join(headers) + "\n" + ",".join(["pkg"] + ["1"] * len(main_module.FEATURES))).encode()
    response = upload_csv(content)
    assert response.status_code == 422
    assert "duplicate" in response.json()["detail"].lower()


def test_batch_rejects_missing_features():
    response = upload_csv(b"package,not_a_model_feature\npkg,1\n")
    assert response.status_code == 422
    assert "missing_features" in response.json()["detail"]


def test_batch_rejects_non_numeric_features():
    frame = sample_frame()
    frame[main_module.FEATURES[0]] = frame[main_module.FEATURES[0]].astype("object")
    frame.loc[0, main_module.FEATURES[0]] = "not-numeric"
    response = upload_csv(frame.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422


def test_batch_rejects_missing_feature_values():
    frame = sample_frame()
    frame.loc[0, main_module.FEATURES[0]] = float("nan")
    response = upload_csv(frame.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422


def test_batch_rejects_infinite_feature_values():
    frame = sample_frame()
    frame[main_module.FEATURES[0]] = frame[main_module.FEATURES[0]].astype("object")
    frame.loc[0, main_module.FEATURES[0]] = float("inf")
    response = upload_csv(frame.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 422


def test_batch_rejects_oversized_upload(monkeypatch):
    monkeypatch.setattr(main_module, "MAX_BATCH_UPLOAD_BYTES", 5)
    response = upload_csv(b"package,feature\npkg,123456")
    assert response.status_code == 413


def test_batch_rejects_too_many_rows(monkeypatch):
    monkeypatch.setattr(main_module, "MAX_BATCH_ROWS", 1)
    frame = sample_frame(rows=2)
    response = upload_csv(frame.to_csv(index=False).encode("utf-8"))
    assert response.status_code == 413


def test_batch_accepts_uppercase_csv_extension():
    frame = sample_frame(rows=1)
    response = upload_csv(
        frame.to_csv(index=False).encode("utf-8"),
        filename="BATCH.CSV",
    )
    assert response.status_code == 200
    assert response.json()["rows_processed"] == 1


def test_cors_allows_local_frontend_origin():
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_does_not_allow_unknown_origin():
    response = client.options(
        "/api/v1/health",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in response.headers


