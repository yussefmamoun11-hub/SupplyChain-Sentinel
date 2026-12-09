# Security Policy

## Project scope

SupplyChain Sentinel is an academic/portfolio demonstration. It is not a production malware verdict service and does not currently provide API authentication or authorization.

## Reporting a vulnerability

Please do not publish exploitable details, credentials, personal data, or sensitive package information in a public issue.

Use GitHub's private vulnerability reporting / Security Advisories feature for this repository when available. If private reporting is unavailable, contact the repository maintainer through a private GitHub channel and provide only the minimum information needed to reproduce and assess the issue.

## Supported versions

Security fixes are considered for the current default branch. No separate long-term support or release branches are maintained.

## Safe-use notes

- Do not submit secrets or confidential data to the demo API.
- Do not expose the unauthenticated development API to untrusted networks.
- Configure explicit CORS origins and HTTPS termination before any deployment.
- Treat all model outputs as estimates requiring human review.
