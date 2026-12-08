import io
import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.main import app, FEATURES

client = TestClient(app)

print("\n========== VISUALIZATION URL ==========")
response = client.get("/api/v1/visualizations")
assert response.status_code == 200, response.text

url = response.json()["test_curves_url"]
assert url == "/api/v1/metrics/curves", url
print("PASS:", url)

print("\n========== BATCH INFINITY VALIDATION ==========")
row = {feature: 0.0 for feature in FEATURES}
row[FEATURES[0]] = float("inf")

csv_buffer = io.StringIO()
pd.DataFrame([row]).to_csv(csv_buffer, index=False)

response = client.post(
    "/api/v1/predict/batch",
    files={
        "file": (
            "infinity_test.csv",
            csv_buffer.getvalue().encode("utf-8"),
            "text/csv"
        )
    }
)

assert response.status_code == 422, (
    f"Expected 422, received {response.status_code}: {response.text}"
)
assert "finite" in response.text.lower(), response.text

print("PASS: Infinity rejected with HTTP 422.")
print("\nALL TARGETED CHECKS PASSED.")
