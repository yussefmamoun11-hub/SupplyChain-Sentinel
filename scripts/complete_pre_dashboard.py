from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "backend" / "app" / "main.py"

def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one occurrence for {label}; found {count}. No safe patch applied.")
    return source.replace(old, new, 1)

source = MAIN.read_text(encoding="utf-8")

source = replace_once(
    source,
    "import json\n",
    "import json\nimport os\nimport csv\n",
    "standard library imports"
)
source = replace_once(
    source,
    "from fastapi.responses import StreamingResponse\n",
    "from fastapi.responses import StreamingResponse\nfrom fastapi.middleware.cors import CORSMiddleware\n",
    "CORS import"
)

source = replace_once(
    source,
    'DB_PATH = ROOT / "artifacts/experiments/day2/prediction_history.sqlite3"\n',
    '''DB_PATH = ROOT / "artifacts/experiments/day2/prediction_history.sqlite3"

# Upload limits protect the API from oversized or unbounded CSV requests.
MAX_BATCH_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_BATCH_ROWS = 5000
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS)).split(",")
    if origin.strip()
]
''',
    "backend configuration"
)

source = replace_once(
    source,
    '''    version="1.0.0"
)

def db():
''',
    '''    version="1.0.0"
)

# Local development origins are allowed by default.
# Set CORS_ORIGINS to a comma-separated allowlist when deploying elsewhere.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
)

def db():
''',
    "CORS middleware"
)

db_start = source.index("def db():")
db_end = source.index("\nclass PredictionRequest", db_start)
source = source[:db_start] + '''def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            package_name TEXT,
            predicted_label INTEGER NOT NULL,
            probability_malicious REAL NOT NULL,
            model_name TEXT NOT NULL
        )
    """)
    conn.commit()
    return conn
''' + source[db_end:]

history_start = source.index("def save_history(")
history_end = source.index("\n@app.get(\"/health\")", history_start)
source = source[:history_start] + '''def save_history_many(records):
    if not records:
        return

    conn = None
    try:
        conn = db()
        conn.executemany(
            """
            INSERT INTO prediction_history(
                created_at, package_name, predicted_label,
                probability_malicious, model_name
            ) VALUES(?,?,?,?,?)
            """,
            [
                (
                    datetime.now(timezone.utc).isoformat(),
                    str(package)[:256],
                    int(prediction),
                    float(probability),
                    MODEL_NAME,
                )
                for package, prediction, probability in records
            ],
        )
        conn.commit()
    except sqlite3.Error:
        if conn is not None:
            conn.rollback()
        raise HTTPException(
            status_code=503,
            detail="Prediction history is temporarily unavailable.",
        ) from None
    finally:
        if conn is not None:
            conn.close()


def save_history(package, prediction, probability):
    save_history_many([(package, prediction, probability)])
''' + source[history_end:]

batch_start = source.index('@app.post("/api/v1/predict/batch")')
batch_end = source.index('\n@app.get("/api/v1/history")', batch_start)

new_batch = '''@app.post("/api/v1/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    try:
        filename = file.filename or ""
        if Path(filename).suffix.lower() != ".csv":
            raise HTTPException(status_code=400, detail="Upload a CSV file.")

        content = await file.read(MAX_BATCH_UPLOAD_BYTES + 1)

        if len(content) > MAX_BATCH_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="CSV file exceeds the maximum allowed upload size.",
            )

        if not content or not content.strip():
            raise HTTPException(status_code=400, detail="CSV file is empty.")

        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="CSV must use UTF-8 encoding.",
            ) from None

        try:
            reader = csv.reader(io.StringIO(decoded))
            header = next(reader, None)
        except csv.Error:
            raise HTTPException(
                status_code=400,
                detail="CSV header could not be parsed.",
            ) from None

        if not header or not any(str(column).strip() for column in header):
            raise HTTPException(status_code=400, detail="CSV header is missing.")

        if len(header) > 10000:
            raise HTTPException(status_code=400, detail="CSV contains too many columns.")

        normalized_headers = [str(column).strip() for column in header]

        if any(not column for column in normalized_headers):
            raise HTTPException(
                status_code=422,
                detail="CSV contains an empty column name.",
            )

        if len(normalized_headers) != len(set(normalized_headers)):
            raise HTTPException(
                status_code=422,
                detail="CSV contains duplicate column names.",
            )

        try:
            frame = pd.read_csv(
                io.BytesIO(content),
                low_memory=False,
                on_bad_lines="error",
            )
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail="CSV could not be parsed. Check its format and encoding.",
            ) from None

        if frame.empty:
            raise HTTPException(
                status_code=400,
                detail="CSV contains no data rows.",
            )

        if len(frame) > MAX_BATCH_ROWS:
            raise HTTPException(
                status_code=413,
                detail=f"CSV exceeds the maximum of {MAX_BATCH_ROWS} data rows.",
            )

        missing = sorted(set(FEATURES) - set(frame.columns))
        if missing:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "CSV is missing required model features.",
                    "missing_features": missing,
                },
            )

        try:
            X = frame[FEATURES].apply(pd.to_numeric, errors="raise")

            if X.isna().any().any():
                raise ValueError("Missing feature values are not accepted.")

            if X.isin([float("inf"), float("-inf")]).any().any():
                raise ValueError("Feature values must be finite.")
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail="CSV feature values must be numeric and finite, with no missing values.",
            ) from None

        try:
            predictions = model.predict(X)
            probabilities = model.predict_proba(X)
            classes = list(model.classes_)
            positive_index = classes.index(1)
        except Exception:
            raise HTTPException(
                status_code=500,
                detail="Batch prediction failed. Verify the CSV feature schema and try again.",
            ) from None

        results = []
        history_records = []

        for i, (label, probs) in enumerate(zip(predictions, probabilities)):
            if "package" in frame.columns and pd.notna(frame.iloc[i]["package"]):
                package = str(frame.iloc[i]["package"]).strip()[:256]
                if not package:
                    package = f"row-{i + 1}"
            else:
                package = f"row-{i + 1}"

            prediction = int(label)
            probability = float(probs[positive_index])

            results.append({
                "package_name": package,
                "prediction": prediction,
                "prediction_label": "Malicious" if prediction == 1 else "Presumed Benign",
                "probability_malicious": probability,
            })
            history_records.append((package, prediction, probability))

        # Persist the entire batch in one transaction rather than opening
        # a new database connection for every CSV row.
        save_history_many(history_records)

        return {
            "rows_processed": len(results),
            "results": results,
            "warning": "Presumed Benign is not a guarantee of safety. Predictions are metadata-based estimates.",
        }

    finally:
        await file.close()
'''
source = source[:batch_start] + new_batch + source[batch_end:]

MAIN.write_text(source, encoding="utf-8", newline="\n")
print("PASS: backend/app/main.py hardened.")

# Security and reliability regression tests.
test_path = ROOT / "tests" / "test_backend_hardening.py"
test_code = r'''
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
'''
test_path.write_text(textwrap.dedent(test_code).lstrip(), encoding="utf-8", newline="\n")
print("PASS: security regression tests created.")

readme = """# SupplyChain Sentinel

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
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the virtual environment already exists, activate it before running commands.

## Reproduce the project

Run commands from the project root:

```powershell
.\\.venv\\Scripts\\python.exe scripts\\verify_partitions_and_extract_npm.py
.\\.venv\\Scripts\\python.exe scripts\\run_day1_eda.py
.\\.venv\\Scripts\\python.exe scripts\\prepare_day1_features.py
.\\.venv\\Scripts\\python.exe scripts\\run_day2.py
```

These commands reproduce the data preparation and model training workflow. Do not run them casually over an existing completed project if you intend to preserve current artifacts; review each script's output and overwrite behavior first.

## Run the API

From the project root:

```powershell
.\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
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
.\\.venv\\Scripts\\python.exe -m pytest -q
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

Dataset acquisition, data mining, feature preparation, leakage-aware model evaluation, and backend API implementation are complete. Frontend integration and final end-to-end validation remain separate project milestones.
"""
(ROOT / "README.md").write_text(readme, encoding="utf-8", newline="\n")

backend_readme = """# SupplyChain Sentinel API

## Run locally

From the project root, with the virtual environment installed:

```powershell
.\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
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
"""
(ROOT / "backend" / "README.md").write_text(backend_readme, encoding="utf-8", newline="\n")

security_doc = """# Backend Security, Reliability, and Readiness

## Implemented controls

- CSV uploads have a 10 MiB maximum size.
- Batch requests have a 5,000-row maximum.
- CSV input must decode as UTF-8.
- Empty files, header-only files, empty headers, duplicate headers, and excessive column counts are rejected.
- Required model features are checked against the exact model feature manifest.
- Feature values must be numeric, finite, and non-missing.
- CSV parser internals are not returned to API clients.
- Batch inference errors return a generic API error.
- Batch prediction history is written in one SQLite transaction.
- SQLite uses a connection timeout and busy timeout.
- CORS uses an explicit local-development allowlist and can be configured with `CORS_ORIGINS`.
- The model's presumed-benign label is consistently described as not being a safety guarantee.

## Operational boundaries

- The API is a local academic/portfolio demonstration, not an authenticated production service.
- No authentication or authorization layer is currently provided.
- The service does not fetch live package metadata or execute package code.
- The local SQLite history database is runtime state.
- The default CORS allowlist is intended for local frontend development only.
- Deployment requires an explicit origin allowlist, HTTPS termination, process supervision, and an operational review appropriate to the deployment environment.

## Verification

Run:

```powershell
.\\.venv\\Scripts\\python.exe -m pytest -q
.\\.venv\\Scripts\\python.exe -m pip check
```

The regression suite includes upload size, row count, duplicate headers, missing columns, non-numeric values, missing values, infinite values, and CORS allowlist checks.
"""
(ROOT / "docs" / "backend-security-and-readiness.md").write_text(
    security_doc, encoding="utf-8", newline="\n"
)

# Keep runtime-only files out of future source control.
gitignore = ROOT / ".gitignore"
existing = gitignore.read_text(encoding="utf-8") if gitignore.exists() else ""
extra = """
# Local runtime and generated state
artifacts/experiments/day2/prediction_history.sqlite3
artifacts/experiments/day2/prediction_history.sqlite3-wal
artifacts/experiments/day2/prediction_history.sqlite3-shm
.env
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
"""
for line in extra.strip().splitlines():
    if line and line not in existing.splitlines():
        existing += ("\n" if existing and not existing.endswith("\n") else "") + line + "\n"
gitignore.write_text(existing, encoding="utf-8", newline="\n")

env_example = ROOT / ".env.example"
env_text = env_example.read_text(encoding="utf-8") if env_example.exists() else ""
if "CORS_ORIGINS=" not in env_text:
    env_text += "\n# Comma-separated frontend origin allowlist\nCORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173\n"
env_example.write_text(env_text.lstrip("\n"), encoding="utf-8", newline="\n")

print("PASS: README and backend documentation updated.")
print("PASS: Security/readiness document created.")
print("PASS: local runtime database ignore rules updated.")
print("PASS: CORS environment example updated.")

