# SupplyChain Sentinel API

## Run locally

From the project root, with the virtual environment installed:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

API docs:

- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/redoc

## Configuration

`CORS_ORIGINS` is an optional comma-separated list of allowed frontend origins. Local Vite and common React development origins are allowed by default. Set an explicit allowlist for any non-local deployment.

## Prediction endpoints

- `POST /api/v1/predict`: one record containing the exact 261 model features.
- `POST /api/v1/predict/batch`: CSV upload containing all 261 model features; optional `package` column.

Batch upload limits are 10 MiB and 5,000 records. CSV input must be UTF-8. Duplicate headers, missing features, non-numeric values, missing values, and infinite values are rejected.

## Reliability

Prediction history is stored in a local SQLite database under `artifacts/experiments/day2/`. Batch history writes use one transaction. The database is local runtime state and should not be treated as a source dataset or committed as a generated artifact.

## Important interpretation

Predictions are metadata-based model estimates. `Presumed Benign` is not a guarantee of safety. The service does not install, execute, or dynamically inspect packages.
