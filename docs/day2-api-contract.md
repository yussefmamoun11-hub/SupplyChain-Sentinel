# Day 2 — API Contract

Base URL: `http://127.0.0.1:8000`

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | API and model status |
| GET | `/api/v1/dataset` | Dataset dimensions, labels and splits |
| GET | `/api/v1/metrics` | Validation and independent test metrics |
| GET | `/api/v1/visualizations` | Validation comparison, test confusion matrix, global importance |
| GET | `/api/v1/explain` | Global model-level feature importance |
| POST | `/api/v1/predict` | Single metadata-feature prediction |
| POST | `/api/v1/predict/batch` | Batch CSV prediction |
| GET | `/api/v1/history` | Persisted prediction history |
| GET | `/api/v1/reports/model.csv` | Download model evaluation CSV |

## Prediction input

`POST /api/v1/predict` expects:
- `package_name`: optional display name
- `features`: object containing exactly the 261 model feature names and numeric values

The API does not currently fetch package metadata from the NPM registry. The caller must provide the extracted feature values.

Batch CSV must contain all 261 model feature columns. A `package` column is optional.

Invalid schemas, missing values and non-finite values are rejected.

Prediction history is stored in SQLite at:
`artifacts/experiments/day2/prediction_history.sqlite3`

Global feature importance is not a package-specific explanation.

Presumed Benign does not mean guaranteed safe.
