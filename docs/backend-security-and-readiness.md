# Backend Security, Reliability, and Readiness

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
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

The regression suite includes upload size, row count, duplicate headers, missing columns, non-numeric values, missing values, infinite values, and CORS allowlist checks.
