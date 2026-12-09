# SupplyChain Sentinel

[![CI](https://github.com/yussefmamoun11-hub/SupplyChain-Sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/yussefmamoun11-hub/SupplyChain-Sentinel/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.13-blue)
![Status](https://img.shields.io/badge/status-academic%20portfolio%20project-informational)

**SupplyChain Sentinel** is an end-to-end cybersecurity data-mining project for analyzing metadata patterns associated with malicious NPM package versions. It combines dataset provenance and integrity checks, exploratory analysis, feature engineering, leakage-aware model evaluation, a FastAPI inference service, and a browser-based dashboard.

> **Important:** This is a research and portfolio demonstration, not a production malware verdict service. A *Presumed Benign* label is not a safety guarantee. Do not use model output as the sole basis for trusting, blocking, or removing a dependency.

## At a glance

| Area | Implementation |
|---|---|
| Ecosystem | NPM package-version metadata |
| Dataset | 2,505 package-version records |
| Modeling input | 261 retained features |
| Selected estimator | Random Forest |
| API | FastAPI |
| Interface | HTML, CSS, JavaScript dashboard |
| Analysis | EDA, statistical analysis, PCA, K-Means |
| Tests | pytest |

## Results

The selected Random Forest was evaluated on the independent test partition. The test partition is reserved for final evaluation and is not used for model selection.

| Metric | Independent test result |
|---|---:|
| Accuracy | 0.8716 |
| Malicious precision | 0.9948 |
| Malicious recall | 0.8578 |
| Malicious F1 | 0.9212 |
| Macro F1 | 0.7869 |
| Weighted F1 | 0.8878 |
| ROC-AUC | 0.9827 |
| PR-AUC | 0.9973 |

Metrics should be interpreted together. In particular, the model's presumed-benign class has materially weaker precision than its malicious class. See the [model card](docs/model-card.md) and [evaluation notes](docs/day2-model-evaluation.md) for intended use, class-level limitations, and protocol.

## What the project does

- Verifies dataset partitions and documents source provenance.
- Performs exploratory data analysis using distributions, histograms, box plots, scatter plots, correlation analysis, and feature comparisons.
- Audits feature eligibility, missing and infinite values, and duplicate feature groups.
- Explores structure with PCA and K-Means; these are descriptive analyses, not malware labels.
- Compares Logistic Regression, Decision Tree, and Random Forest using a leakage-aware, group-aware evaluation workflow.
- Serves single-record and CSV batch predictions through FastAPI.
- Exposes model metrics, feature importance, analysis outputs, prediction history, and report-oriented API functionality.
- Provides a dashboard for interacting with the API.

## Dashboard and analysis visuals

Selected reproducible analysis figures are committed under [artifacts/figures/day1](artifacts/figures/day1):

- [Class distribution](artifacts/figures/day1/01_class_distribution.png)
- [Feature scatter plot](artifacts/figures/day1/07_feature_scatter.png)
- [Correlation heatmap](artifacts/figures/day1/08_correlation_heatmap.png)
- [PCA projection](artifacts/figures/day1/10_pca_projection.png)
- [K-Means exploration](artifacts/figures/day1/11_kmeans_clusters.png)

## Architecture

```text
Dataset sources
      |
      v
Provenance, checksums & partition integrity
      |
      v
EDA & feature preparation
      |
      v
Group-aware model selection and independent test evaluation
      |
      v
Persisted model + feature metadata + evaluation artifacts
      |
      v
FastAPI inference and analysis endpoints
      |
      v
Browser dashboard (single prediction, batch analysis, explainability)
```

More detail: [architecture and data flow](docs/architecture.md).

## Repository layout

```text
.
├── artifacts/
│   ├── experiments/       # Audits and intermediate analysis outputs
│   ├── figures/            # Generated EDA figures
│   ├── metrics/            # Evaluation metrics and feature importance
│   └── models/             # Trained model and feature metadata
├── backend/
│   └── app/                # FastAPI application
├── data/
│   ├── raw/                # Frozen source data and partition assignments
│   └── processed/          # Prepared modeling datasets
├── docs/                   # Methodology, contracts, model card, source notes
├── frontend/               # Browser dashboard
├── notebooks/              # End-to-end analysis notebook
├── scripts/                # Reproducible preparation and training workflows
├── tests/                  # API, data-integrity and hardening tests
├── requirements.txt
└── README.md
```

## Quick start (Windows PowerShell)

### 1. Create the environment

The project was developed and tested with Python 3.13.x.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the virtual-environment interpreter directly as shown below; activation is optional.

### 2. Start the API

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

### 3. Start the dashboard

Open a second PowerShell window, change to the repository root, and run:

```powershell
python -m http.server 5173 --bind 127.0.0.1 --directory frontend
```

Then open http://127.0.0.1:5173.

Keep both processes running while using the dashboard. The default development API origin is `http://127.0.0.1:8000`.

## Tests and local quality checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

GitHub Actions runs the automated test suite on pushes and pull requests to `main`.

## Reproducing data preparation and training

The scripts below execute the data workflow from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\verify_partitions_and_extract_npm.py
.\.venv\Scripts\python.exe scripts\run_day1_eda.py
.\.venv\Scripts\python.exe scripts\prepare_day1_features.py
.\.venv\Scripts\python.exe scripts\run_day2.py
```

**Caution:** These workflows can regenerate or overwrite derived artifacts. Review the scripts and preserve a backup of existing outputs before rerunning them. For normal application use, run the API and dashboard; model retraining is not required.

## Batch prediction contract

`POST /api/v1/predict/batch` accepts a UTF-8 CSV containing the model's complete 261-feature input schema. A `package` column is optional and can be used as a display/history identifier.

Current documented input controls include a 10 MiB upload limit, a 5,000-record request limit, duplicate/empty header rejection, exact feature-schema validation, and rejection of missing, non-numeric, NaN, or infinite feature values. Additional metadata columns may be present; inference uses the model's feature manifest.

See [API contract](docs/frontend-api-contract.md) and [backend readiness notes](docs/backend-security-and-readiness.md).

## Data provenance

The frozen research dataset is based on:

- Source repository: https://github.com/hanan2001/malicious-package-detection
- Research paper: https://doi.org/10.3390/jcp6050160

Dataset citations, source licensing notes, checksums, and acquisition metadata are retained in [docs/dataset-source](docs/dataset-source/). Review the upstream dataset terms before redistributing the underlying data independently of this repository.

The source labels are interpreted as:

- `1`: Malicious
- `0`: Presumed Benign

The project does not install or execute suspicious packages.

## Security and responsible use

- Do not upload secrets, private package data, or credentials.
- The API is intended for local academic/portfolio use and does not currently provide authentication or authorization.
- The default CORS allowlist is for local development; configure an explicit allowlist before any deployment.
- Never treat a presumed-benign prediction as proof of safety.
- Do not automatically block or remove dependencies based only on model output.

For vulnerability reporting, see [SECURITY.md](SECURITY.md).

## Limitations

- The model uses a frozen research dataset and may not generalize to newly published packages or changing ecosystem behavior.
- It analyzes package metadata; it does not perform runtime behavior analysis, sandbox execution, or live NPM registry lookups.
- The dataset is imbalanced and class-level performance is not uniform.
- PCA's first two components explain approximately 9.72% of variance.
- The selected two-cluster K-Means solution has a silhouette score of approximately 0.171, indicating weak separation.
- Global feature importance describes model-level associations; it is neither causal evidence nor a local explanation for a particular prediction.

## Contributing

Bug reports, reproducibility improvements, documentation fixes, and carefully tested enhancements are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## Project status

The repository includes dataset preparation, EDA, model evaluation, trained artifacts, backend endpoints, frontend integration, and automated tests. A local browser-based end-to-end smoke test is still recommended before any release or deployment.
