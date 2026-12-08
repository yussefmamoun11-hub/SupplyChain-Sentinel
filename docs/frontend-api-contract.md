# SupplyChain Sentinel — Frontend API Contract

- API: SupplyChain Sentinel API
- API version: 1.0.0
- Model: RandomForest
- Required model features: 261
- Base URL: configure through frontend environment variables

## OpenAPI endpoints

- `GET /api/v1/dataset` — Dataset Info
- `GET /api/v1/dataset/quality` — Dataset Quality
- `GET /api/v1/dataset/records` — Dataset Records
- `GET /api/v1/eda/clusters` — Eda Clusters
- `GET /api/v1/eda/feature-comparison` — Eda Feature Comparison
- `GET /api/v1/eda/feature-statistics` — Eda Feature Statistics
- `GET /api/v1/eda/figures` — Eda Figures
- `GET /api/v1/eda/figures/{filename}` — Eda Figure File
- `GET /api/v1/eda/kmeans-model-selection` — Kmeans Model Selection
- `GET /api/v1/eda/pca` — Eda Pca
- `GET /api/v1/eda/summary` — Eda Summary
- `GET /api/v1/explain` — Explain Model
- `GET /api/v1/features` — Feature Catalog
- `GET /api/v1/health` — Health
- `GET /api/v1/history` — Prediction History
- `GET /api/v1/history/query` — Query Prediction History
- `GET /api/v1/metrics` — Model Metrics
- `GET /api/v1/metrics/curves` — Evaluation Curves
- `GET /api/v1/models/cross-validation` — Grouped Cross Validation
- `POST /api/v1/predict` — Predict
- `POST /api/v1/predict/batch` — Predict Batch
- `GET /api/v1/reports/model.csv` — Download Model Report
- `GET /api/v1/reports/summary` — Report Summary
- `GET /api/v1/visualizations` — Visualization Data
- `GET /health` — Health

## Dataset

- 2,505 NPM package-version records
- 261 model features
- 2,092 Malicious labels
- 413 Presumed Benign labels
- Train: 1,223 | Validation: 519 | Test: 763

## Critical integration rules

- Use the OpenAPI paths and schemas as the source of truth.
- Do not invent endpoints, response fields, feature names, or metrics.
- Prediction requires all 261 exact feature names and numeric values.
- Batch prediction requires a CSV containing all 261 model features.
- The prediction model estimates metadata-based risk; it does not prove package safety.
- Independent test metrics must be labeled as historical evaluation results.
- Global feature importance is not local per-package explainability.
- ROC and Precision-Recall coordinates are available from /api/v1/metrics/curves.
- Use the actual API response for all live dashboard values.
- Do not use mock data as if it were real backend data.
- Configure the API base URL through frontend environment configuration.

## Backend limitations

- No package-name-only scanning endpoint.
- No live NPM registry scanning endpoint.
- No local per-prediction explainability endpoint.
- No PDF report generation endpoint.
- No dedicated backend correlation-matrix endpoint; use the existing EDA figure if needed.
- No backend endpoint that guarantees a package is safe.

## Exact feature schema

The complete ordered feature list is stored in `frontend-api-contract.json` under `model.features_in_exact_required_order`.

## Full machine-readable contract

See `frontend-api-contract.json` for the complete OpenAPI specification, schemas, parameters, model metadata, metrics, and exact feature list.
