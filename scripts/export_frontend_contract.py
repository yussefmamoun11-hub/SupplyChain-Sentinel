import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.main import app, FEATURES, MODEL_NAME

docs = ROOT / "docs"
docs.mkdir(parents=True, exist_ok=True)

json_path = docs / "frontend-api-contract.json"
md_path = docs / "frontend-api-contract.md"

if json_path.exists() or md_path.exists():
    raise SystemExit(
        "STOP: A frontend API contract file already exists. "
        "No existing file was overwritten."
    )

metadata_path = ROOT / "artifacts/models/model_metadata.json"
metrics_path = ROOT / "artifacts/metrics/final_model_metrics.json"

metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
openapi = app.openapi()

contract = {
    "project": "SupplyChain Sentinel",
    "contract_version": "1.0.0",
    "api_title": app.title,
    "api_version": app.version,
    "base_url": "CONFIGURE_VIA_ENVIRONMENT",
    "openapi": openapi,
    "model": {
        "name": MODEL_NAME,
        "feature_count": len(FEATURES),
        "features_in_exact_required_order": FEATURES,
        "metadata": metadata
    },
    "dataset": {
        "name": "NPM package metadata",
        "rows": 2505,
        "ecosystem": "npm",
        "feature_count": len(FEATURES),
        "label_meaning": {
            "0": "Presumed Benign",
            "1": "Malicious"
        },
        "label_counts": {
            "0": 413,
            "1": 2092
        },
        "split_counts": {
            "train": 1223,
            "test": 763,
            "val": 519
        },
        "warning": "Presumed Benign does not mean guaranteed safe."
    },
    "evaluation": metrics,
    "frontend_integration_rules": [
        "Use the OpenAPI paths and schemas as the source of truth.",
        "Do not invent endpoints, response fields, feature names, or metrics.",
        "Prediction requires all 261 exact feature names and numeric values.",
        "Batch prediction requires a CSV containing all 261 model features.",
        "The prediction model estimates metadata-based risk; it does not prove package safety.",
        "Independent test metrics must be labeled as historical evaluation results.",
        "Global feature importance is not local per-package explainability.",
        "ROC and Precision-Recall coordinates are available from /api/v1/metrics/curves.",
        "Use the actual API response for all live dashboard values.",
        "Do not use mock data as if it were real backend data.",
        "Configure the API base URL through frontend environment configuration."
    ],
    "known_backend_limitations": [
        "No package-name-only scanning endpoint.",
        "No live NPM registry scanning endpoint.",
        "No local per-prediction explainability endpoint.",
        "No PDF report generation endpoint.",
        "No dedicated backend correlation-matrix endpoint; use the existing EDA figure if needed.",
        "No backend endpoint that guarantees a package is safe."
    ]
}

json_path.write_text(
    json.dumps(contract, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

lines = [
    "# SupplyChain Sentinel — Frontend API Contract",
    "",
    f"- API: {app.title}",
    f"- API version: {app.version}",
    f"- Model: {MODEL_NAME}",
    f"- Required model features: {len(FEATURES)}",
    "- Base URL: configure through frontend environment variables",
    "",
    "## OpenAPI endpoints",
    ""
]

for path, methods in sorted(openapi["paths"].items()):
    for method, details in sorted(methods.items()):
        if method.lower() not in {
            "get", "post", "put", "patch", "delete"
        }:
            continue
        summary = details.get("summary") or details.get("operationId") or ""
        lines.append(f"- `{method.upper()} {path}` — {summary}")

lines += [
    "",
    "## Dataset",
    "",
    "- 2,505 NPM package-version records",
    "- 261 model features",
    "- 2,092 Malicious labels",
    "- 413 Presumed Benign labels",
    "- Train: 1,223 | Validation: 519 | Test: 763",
    "",
    "## Critical integration rules",
    ""
]

lines.extend(f"- {item}" for item in contract["frontend_integration_rules"])

lines += [
    "",
    "## Backend limitations",
    ""
]

lines.extend(f"- {item}" for item in contract["known_backend_limitations"])

lines += [
    "",
    "## Exact feature schema",
    "",
    "The complete ordered feature list is stored in "
    "`frontend-api-contract.json` under "
    "`model.features_in_exact_required_order`.",
    "",
    "## Full machine-readable contract",
    "",
    "See `frontend-api-contract.json` for the complete OpenAPI "
    "specification, schemas, parameters, model metadata, metrics, "
    "and exact feature list.",
    ""
]

md_path.write_text("\n".join(lines), encoding="utf-8")

print("SUCCESS: Frontend API contract exported.")
print(f"OpenAPI paths: {len(openapi['paths'])}")
print(f"Model features: {len(FEATURES)}")
print(f"JSON: {json_path}")
print(f"Markdown: {md_path}")
