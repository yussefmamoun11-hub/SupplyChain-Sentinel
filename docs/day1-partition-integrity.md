# Day 1 — Partition Integrity and NPM Extraction

- Verified join key: `package, version, ecosystem`
- Dataset rows: 3,330
- Partition rows: 3,330
- All rows matched: True
- Group IDs agree: True
- Unique groups in full dataset: 1,490
- Groups crossing splits: 0
- NPM rows extracted: 2,505
- NPM unique groups: 767

## NPM label distribution
- Label 1: 2,092
- Label 0: 413

## NPM split distribution
- train: 1,223
- test: 763
- val: 519

## Integrity result
- Composite key was checked for uniqueness in both files.
- Every dataset row was matched to exactly one partition record.
- Original group IDs were checked for agreement.
- No group was allowed to cross split boundaries.
- Raw source files were not modified.

## Output
- `data\processed\npm_dataset_with_splits.csv`