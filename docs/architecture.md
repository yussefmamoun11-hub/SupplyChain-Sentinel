# Architecture and Data Flow

## System boundary

SupplyChain Sentinel is an offline-trained, metadata-based research application. Its runtime prediction path is intentionally separate from dataset preparation and model training.

## Offline data and model workflow

1. **Source acquisition and provenance** — frozen upstream research data, source notes, checksums, and acquisition metadata are retained in the repository.
2. **Partition integrity** — scripts validate partition assignments and extract the NPM subset before modeling.
3. **Exploratory analysis** — statistical summaries and visualizations characterize class balance, feature distributions, correlations, and low-dimensional structure.
4. **Feature preparation** — eligibility and data-quality checks produce the 261-feature modeling schema. Duplicate feature groups and preparation decisions are documented.
5. **Model evaluation** — Logistic Regression, Decision Tree, and Random Forest are compared using group-aware validation. The independent test partition is held for final evaluation.
6. **Artifact publication** — the selected estimator, ordered feature metadata, metrics, and global feature-importance outputs are stored under `artifacts/`.

## Runtime request path

1. The browser dashboard sends requests to the FastAPI service.
2. The API loads the persisted estimator and its feature metadata from `artifacts/models/`.
3. Input records are validated against the model feature schema before inference.
4. Prediction, batch analysis, metrics, explainability, and report-oriented endpoints expose the corresponding results to the dashboard.
5. Batch history is local runtime state and should not be treated as a durable production data store.

## Main components

| Component | Responsibility |
|---|---|
| `data/raw/` | Frozen source data and partition assignments |
| `data/processed/` | Prepared datasets used by analysis/modeling |
| `scripts/` | Repeatable integrity, EDA, preparation, and training workflows |
| `notebooks/` | Exploratory and documented analysis workflow |
| `artifacts/experiments/` | Intermediate audit and analysis outputs |
| `artifacts/figures/` | Generated analytical figures |
| `artifacts/metrics/` | Evaluation metrics and feature importance |
| `artifacts/models/` | Persisted estimator and feature metadata |
| `backend/app/` | FastAPI application and route modules |
| `frontend/` | Browser-based dashboard |
| `tests/` | Regression tests for data integrity, API behavior, and input hardening |

## Trust and safety boundaries

- The service does not execute package code or retrieve live NPM metadata.
- The model's output is a statistical risk estimate, not a malware verdict.
- `Presumed Benign` is a source label and must never be interpreted as proof of safety.
- The API is a local academic/portfolio demonstration without authentication or authorization.
- Deployment requires a separate security, privacy, availability, and operational review.
