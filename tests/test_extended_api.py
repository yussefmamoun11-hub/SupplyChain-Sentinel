import backend.app.extended_routes as extended_routes
import sqlite3
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app, raise_server_exceptions=False)


def test_feature_catalog_has_261_features():
    response = client.get("/api/v1/features")
    assert response.status_code == 200
    data = response.json()
    assert data["feature_count"] == 261
    assert data["pagination"]["total"] == 261


def test_feature_pagination():
    first = client.get("/api/v1/features", params={"page": 1, "page_size": 20})
    second = client.get("/api/v1/features", params={"page": 2, "page_size": 20})
    assert first.status_code == second.status_code == 200
    assert len(first.json()["items"]) == 20
    assert len(second.json()["items"]) == 20
    assert first.json()["items"][0]["feature"] != second.json()["items"][0]["feature"]


def test_feature_search():
    response = client.get("/api/v1/features", params={"search": "repository"})
    assert response.status_code == 200
    assert response.json()["pagination"]["total"] == 4


def test_dataset_records_and_pagination():
    response = client.get("/api/v1/dataset/records", params={"page": 2, "page_size": 10})
    assert response.status_code == 200
    data = response.json()
    assert data["pagination"]["total"] == 2505
    assert len(data["items"]) == 10


def test_dataset_train_filter():
    response = client.get("/api/v1/dataset/records", params={"split": "train", "page_size": 10})
    assert response.status_code == 200
    assert response.json()["pagination"]["total"] == 1223


def test_dataset_malicious_filter():
    response = client.get("/api/v1/dataset/records", params={"label": 1, "page_size": 10})
    assert response.status_code == 200
    assert response.json()["pagination"]["total"] == 2092


def test_dataset_records_can_include_model_features():
    response = client.get(
        "/api/v1/dataset/records",
        params={"page_size": 1, "include_features": "true"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["feature_values_included"] is True
    assert len(data["items"][0]) == 266


def test_dataset_quality_endpoint():
    response = client.get("/api/v1/dataset/quality")
    assert response.status_code == 200
    data = response.json()
    assert "feature_preparation" in data
    assert "partition_integrity" in data
    assert "interpretation" in data


def test_eda_endpoints():
    paths = [
        "/api/v1/eda/summary",
        "/api/v1/eda/feature-statistics",
        "/api/v1/eda/feature-comparison",
        "/api/v1/eda/pca",
        "/api/v1/eda/clusters",
        "/api/v1/eda/kmeans-model-selection",
        "/api/v1/eda/figures",
    ]
    for path in paths:
        response = client.get(path)
        assert response.status_code == 200, path
        assert isinstance(response.json(), dict), path


def test_eda_feature_statistics_count():
    response = client.get("/api/v1/eda/feature-statistics")
    assert response.status_code == 200
    assert response.json()["total_features"] == 261


def test_pca_and_cluster_results():
    pca = client.get("/api/v1/eda/pca")
    clusters = client.get("/api/v1/eda/clusters")
    assert pca.status_code == clusters.status_code == 200
    assert len(pca.json()["explained_variance_ratio"]) == 2
    assert clusters.json()["selected_k"] == 2
    assert clusters.json()["training_silhouette"] < 0.2


def test_independent_test_curves():
    response = client.get("/api/v1/metrics/curves")
    assert response.status_code == 200
    data = response.json()
    assert data["evaluation_scope"] == "Independent test set"
    assert data["selection_usage"] is False
    assert len(data["roc_curve"]["fpr"]) == len(data["roc_curve"]["tpr"])
    assert len(data["precision_recall_curve"]["precision"]) == len(
        data["precision_recall_curve"]["recall"]
    )


def test_grouped_cross_validation_results():
    response = client.get("/api/v1/models/cross-validation")
    assert response.status_code == 200
    data = response.json()
    assert data["method"] == "StratifiedGroupKFold"
    assert data["folds_per_configuration"] == 3
    assert data["total_configurations"] == 13


def test_history_query_pagination(tmp_path, monkeypatch):
    db_path = tmp_path / "prediction_history.sqlite3"
    monkeypatch.setattr(extended_routes, "DB_PATH", db_path)

    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                package_name TEXT,
                predicted_label INTEGER NOT NULL,
                probability_malicious REAL NOT NULL,
                model_name TEXT NOT NULL
            )
        """)

        conn.executemany("""
            INSERT INTO prediction_history (
                created_at, package_name, predicted_label,
                probability_malicious, model_name
            ) VALUES (?, ?, ?, ?, ?)
        """, [
            (
                f"2026-12-09T03:{i:02d}:00+00:00",
                f"pagination-test-{i}",
                i % 2,
                0.5,
                "RandomForest"
            )
            for i in range(10)
        ])

    first = client.get(
        "/api/v1/history/query",
        params={"page": 1, "page_size": 5}
    )
    second = client.get(
        "/api/v1/history/query",
        params={"page": 2, "page_size": 5}
    )

    assert first.status_code == second.status_code == 200
    assert len(first.json()["items"]) == 5
    assert len(second.json()["items"]) == 5

    first_ids = {item["id"] for item in first.json()["items"]}
    second_ids = {item["id"] for item in second.json()["items"]}

    assert first_ids.isdisjoint(second_ids)
    assert first.json()["pagination"]["total"] == 10
    assert second.json()["pagination"]["total"] == 10

def test_report_summary():
    response = client.get("/api/v1/reports/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["project"] == "SupplyChain Sentinel"
    assert data["feature_count"] == 261
    assert data["dataset_rows"] == 2505
    assert data["model"] == "RandomForest"
    assert data["evaluation_protocol"]["test_used_for_selection"] is False
