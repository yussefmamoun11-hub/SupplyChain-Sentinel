# Contributing

Thank you for considering a contribution to SupplyChain Sentinel.

## Before opening an issue

- Search existing issues to avoid duplicates.
- Include reproducible steps, expected behavior, actual behavior, and relevant sanitized logs.
- Never include credentials, access tokens, private package metadata, or other sensitive information in an issue.

## Development setup

Use Python 3.13.x and create a virtual environment from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Validation

Run the test suite and dependency consistency check before submitting changes:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

For changes to data preparation or model behavior, also document the affected inputs, reproducibility steps, evaluation protocol, and any change in metrics. Do not tune against the independent test partition.

## Pull request expectations

- Keep changes focused and explain the motivation.
- Update documentation and API contracts when behavior or schemas change.
- Add or update tests for bug fixes and new behavior.
- Do not commit local environments, credentials, runtime databases, caches, or unrelated generated files.
- Preserve dataset provenance and attribution.
- Do not describe a presumed-benign prediction as proof that a package is safe.
- State any tests that could not be run and why.

## Scope

This repository is an academic and portfolio project. Contributions must not imply production readiness, malware certification, or guarantees that are not supported by the implementation and evaluation.
