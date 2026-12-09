# SupplyChain Sentinel

SupplyChain Sentinel is a cybersecurity data-mining project that studies software package metadata and identifies patterns associated with malicious NPM package versions.

The project combines dataset verification, exploratory data analysis, statistical data mining, leakage-aware machine learning, model evaluation, and a FastAPI service.

## Project scope

- Reproducible dataset acquisition and integrity verification
- NPM dataset extraction and group-aware partition validation
- Exploratory data analysis and statistical summaries
- Feature preparation and data-quality auditing
- PCA and K-Means exploratory analysis
- Leakage-aware model selection and evaluation
- Single-record and CSV batch prediction API
- Prediction history, model metrics, EDA and report endpoints
- Frontend integration through a documented API contract

## Dataset

The project uses a frozen research dataset from:

- Repository: https://github.com/hanan2001/malicious-package-detection
- Research paper: https://doi.org/10.3390/jcp6050160

The NPM subset contains 2,505 package-version records and 261 modeling features. The source labels are interpreted as:

- `1`: Malicious
- `0`: Presumed Benign

Presumed Benign is a dataset label, not a guarantee that a package is safe. The project does not install or execute suspicious packages.

The source dataset and partition files are retained under `data/raw/`. Dataset source notes, license information, checksums, and download metadata are stored under `docs/dataset-source/`.

## Data mining and preparation

The analysis includes class distributions, feature statistics, feature comparisons, box plots, scatter plots, correlation-oriented visual analysis, PCA, and K-Means model exploration.

The modeling dataset contains 2,505 records and 261 retained features. The preparation process checks missing values, infinite values, duplicate feature groups, and group/split integrity. Exact duplicate feature groups are documented in the feature-preparation audit rather than silently removed.

PCA's first two components explain approximately 9.72% of variance. The selected two-cluster K-Means solution has a silhouette score of approximately 0.171, indicating weak cluster separation. These unsupervised results are exploratory and are not presented as proof of maliciousness.

## Machine learning

Three model families were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

Model selection uses group-aware cross-validation on the training partition and validation metrics. The independent test partition is reserved for final evaluation and is not used for model selection.

The selected model is Random Forest.

### Independent test results

| Metric | Result |
|---|---:|
| Accuracy | 0.8716 |
| Malicious precision | 0.9948 |
| Malicious recall | 0.8578 |
| Malicious F1 | 0.9212 |
| Macro F1 | 0.7869 |
| Weighted F1 | 0.8878 |
| ROC-AUC | 0.9827 |
| PR-AUC | 0.9973 |

The presumed-benign class has lower precision than the malicious class. A model prediction is a metadata-based estimate and must not be treated as a security verdict.

Detailed results and evaluation protocol are available in `docs/day2-model-evaluation.md` and `docs/model-card.md`.

## Requirements

The tested environment uses Python 3.13.3. Exact direct dependency versions are pinned in `requirements.txt`.

Create and activate the virtual environment in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the virtual environment already exists, activate it before running commands.

## Reproduce the project

Run commands from the project root:

```powershell
.\.venv\Scripts\python.exe scripts\verify_partitions_and_extract_npm.py
.\.venv\Scripts\python.exe scripts\run_day1_eda.py
.\.venv\Scripts\python.exe scripts\prepare_day1_features.py
.\.venv\Scripts\python.exe scripts\run_day2.py
```

These commands reproduce the data preparation and model training workflow. Do not run them casually over an existing completed project if you intend to preserve current artifacts; review each script's output and overwrite behavior first.

## Run the API

From the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Interactive API documentation:

- http://127.0.0.1:8000/docs
- http://127.0.0.1:8000/redoc

Health check:

- http://127.0.0.1:8000/api/v1/health

The API loads the trained model and its metadata from `artifacts/models/`. The processed dataset and evaluation artifacts are also required by the corresponding endpoints.

## Batch prediction

`POST /api/v1/predict/batch` accepts a CSV file with all 261 model feature columns. A `package` column is optional and is used as a display/history identifier.

Current safety limits:

- Maximum upload size: 10 MiB
- Maximum records per request: 5,000
- UTF-8 CSV input
- Duplicate or empty column names are rejected
- Missing model features are rejected
- Non-numeric, missing, NaN, and infinite feature values are rejected
- CSV parsing errors do not expose parser internals in API responses

Additional metadata columns may be present. The model uses only its exact 261-feature manifest.

## CORS configuration

The development API allows these local frontend origins by default:

- `http://localhost:5173`
- `http://127.0.0.1:5173`
- `http://localhost:3000`
- `http://127.0.0.1:3000`

Set `CORS_ORIGINS` to a comma-separated allowlist when using a different frontend origin. Do not use a wildcard origin for a deployed application.

Example PowerShell session:

```powershell
$env:CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
```

## Run tests

Use the project virtual environment explicitly:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The test suite covers dataset integrity, model API behavior, extended endpoints, pagination, filtering, reports, and backend input hardening.

## API contract

The frontend integration contract is maintained in:

- `docs/frontend-api-contract.json`
- `docs/frontend-api-contract.md`

The contract describes the current OpenAPI paths, model feature order, dataset summary, metrics, and frontend integration notes. Regenerate it after intentional API schema changes using `scripts/export_frontend_contract.py`.

## Project structure

```text
SupplyChain/
├── artifacts/
│   ├── experiments/
│   ├── figures/
│   ├── metrics/
│   └── models/
├── backend/
│   └── app/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── scripts/
├── src/
├── tests/
├── requirements.txt
└── README.md
```

## Limitations

- The current model is trained on a frozen research dataset and may not generalize to newly published packages or changing ecosystems.
- The model analyzes metadata features; it does not inspect package runtime behavior.
- The API does not fetch package metadata from the live NPM registry.
- Presumed Benign is not a safety guarantee.
- Global feature importance is not a causal explanation or a local explanation for an individual prediction.
- The application is an academic and portfolio demonstration, not a production malware verdict service.

## Current status

Dataset acquisition, data mining, feature preparation, leakage-aware model evaluation, backend API implementation, and frontend API integration are included. Automated backend tests and health checks pass. A final browser-based end-to-end smoke test should be performed locally before treating the release as fully validated.
