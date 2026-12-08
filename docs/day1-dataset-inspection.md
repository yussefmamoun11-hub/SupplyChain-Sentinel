# Day 1 — Dataset Inspection

## Dataset file
- Rows: 3,330
- Columns: 472
- Duplicate rows: 0
- Numeric columns: 465
- Non-numeric columns: 7

## Partition file
- Rows: 3,330
- Columns: 5
- Duplicate rows: 0

## Detected columns
- label: `label`
- ecosystem: `ecosystem`
- group: `group_id`
- package: `package`
- version: `version`
- partition: `None`

## Shared columns
ecosystem, group_id, package, version

## Potential join-key candidates
- `ecosystem`: dataset unique=2, partition unique=2, overlap=2, unique in both=False
- `group_id`: dataset unique=1,490, partition unique=1,490, overlap=1,490, unique in both=False
- `package`: dataset unique=1,814, partition unique=1,814, overlap=1,814, unique in both=False
- `version`: dataset unique=1,567, partition unique=1,567, overlap=1,567, unique in both=False

## Dataset label distribution
- 1: 2,171
- 0: 1,159

## Ecosystem distribution
- npm: 2,505
- pypi: 825

## Notes
- Original raw CSV files were read only and not modified.
- No rows or columns were removed.
- Join key has not been selected automatically; candidates require validation.
- No model training was performed.