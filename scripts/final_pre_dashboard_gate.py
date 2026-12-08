from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

passed = 0
failed = 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        failed += 1
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))

print("=" * 68)
print("SUPPLYCHAIN SENTINEL — FINAL PRE-DASHBOARD GATE")
print("=" * 68)

# 1. Required files
required_files = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    ".env.example",
    "data/raw/dataset_versions_point_in_time.csv",
    "data/raw/partition_assignment.csv",
    "data/processed/npm_modeling_dataset.csv",
    "artifacts/models/supplychain_sentinel_model.joblib",
    "artifacts/models/model_metadata.json",
    "artifacts/metrics/final_model_metrics.json",
    "artifacts/metrics/validation_comparison.json",
    "artifacts/metrics/global_feature_importance.csv",
    "artifacts/metrics/test_curves.json",
    "artifacts/experiments/day2/grouped_cv_results.json",
    "artifacts/experiments/day2/day2_training_audit.json",
    "docs/model-card.md",
    "docs/day2-model-evaluation.md",
    "docs/day2-api-contract.md",
    "docs/backend-security-and-readiness.md",
    "docs/frontend-api-contract.json",
    "docs/frontend-api-contract.md",
    "backend/README.md",
]
for item in required_files:
    check(f"File exists: {item}", (ROOT / item).is_file())

# 2. Import backend and inspect model feature schema
try:
    from backend.app import main
    check("Backend imports successfully", True)
except Exception as exc:
    main = None
    check("Backend imports successfully", False, repr(exc))

if main is not None:
    features = list(main.FEATURES)
    check("Model feature count", len(features) == 261, f"{len(features)} features")

    # 3. Dataset integrity
    try:
        import pandas as pd
        dataset_path = ROOT / "data/processed/npm_modeling_dataset.csv"
        df = pd.read_csv(dataset_path)
        check("Processed dataset row count", len(df) == 2505, f"{len(df)} rows")
        missing = [f for f in features if f not in df.columns]
        check("All model features exist in processed dataset",
              len(missing) == 0,
              f"{len(missing)} missing")
        check("Processed dataset has no duplicate rows",
              not df.duplicated().any())
    except Exception as exc:
        check("Processed dataset can be read", False, repr(exc))

    # 4. Model and JSON artifact validity
    try:
        import joblib
        model_path = ROOT / "artifacts/models/supplychain_sentinel_model.joblib"
        model = joblib.load(model_path)
        check("Trained model loads successfully", hasattr(model, "predict"))
    except Exception as exc:
        check("Trained model loads successfully", False, repr(exc))

    for relative in [
        "artifacts/models/model_metadata.json",
        "artifacts/metrics/final_model_metrics.json",
        "artifacts/metrics/validation_comparison.json",
        "artifacts/metrics/test_curves.json",
        "artifacts/experiments/day2/grouped_cv_results.json",
        "artifacts/experiments/day2/day2_training_audit.json",
        "docs/frontend-api-contract.json",
    ]:
        try:
            with (ROOT / relative).open("r", encoding="utf-8-sig") as f:
                json.load(f)
            check(f"Valid JSON: {relative}", True)
        except Exception as exc:
            check(f"Valid JSON: {relative}", False, repr(exc))

    # 5. EDA figures
    figure_dir = ROOT / "artifacts/figures/day1"
    figures = list(figure_dir.glob("*.png")) if figure_dir.is_dir() else []
    check("EDA figures available", len(figures) >= 24, f"{len(figures)} PNG files")

    # 6. API contract and live in-process endpoint smoke tests
    try:
        schema = main.app.openapi()
        paths = schema.get("paths", {})
        expected_paths = [
            "/api/v1/dataset",
            "/api/v1/dataset/quality",
            "/api/v1/dataset/records",
            "/api/v1/features",
            "/api/v1/metrics",
            "/api/v1/metrics/curves",
            "/api/v1/visualizations",
            "/api/v1/eda/summary",
            "/api/v1/eda/figures",
            "/api/v1/models/cross-validation",
            "/api/v1/history/query",
            "/api/v1/reports/summary",
            "/api/v1/predict",
            "/api/v1/predict/batch",
        ]
        missing_paths = [p for p in expected_paths if p not in paths]
        check("Expected API routes in OpenAPI",
              not missing_paths,
              f"{len(paths)} total paths; {len(missing_paths)} expected routes missing")
        if missing_paths:
            print("       Missing:", ", ".join(missing_paths))
    except Exception as exc:
        check("OpenAPI schema generation", False, repr(exc))

    try:
        from fastapi.testclient import TestClient
        client = TestClient(main.app)
        endpoints = [
            "/health",
            "/api/v1/health",
            "/api/v1/dataset",
            "/api/v1/dataset/quality",
            "/api/v1/dataset/records",
            "/api/v1/features",
            "/api/v1/metrics",
            "/api/v1/metrics/curves",
            "/api/v1/visualizations",
            "/api/v1/eda/summary",
            "/api/v1/eda/figures",
            "/api/v1/models/cross-validation",
            "/api/v1/history/query",
            "/api/v1/reports/summary",
        ]
        endpoint_failures = []
        for endpoint in endpoints:
            try:
                response = client.get(endpoint)
                if response.status_code != 200:
                    endpoint_failures.append(
                        f"{endpoint} -> HTTP {response.status_code}"
                    )
            except Exception as exc:
                endpoint_failures.append(f"{endpoint} -> {type(exc).__name__}: {exc}")

        check("API GET endpoint smoke tests",
              not endpoint_failures,
              f"{len(endpoints) - len(endpoint_failures)}/{len(endpoints)} returned HTTP 200")
        for failure in endpoint_failures:
            print("       ", failure)
    except Exception as exc:
        check("API endpoint smoke tests", False, repr(exc))

# 7. Frontend contract consistency verifier
print("\n" + "=" * 68)
print(f"FINAL RESULT: {passed} PASSED | {failed} FAILED")
print("=" * 68)

if failed:
    raise SystemExit(1)

print("PRE-DASHBOARD GATE PASSED")
