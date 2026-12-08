# Model Card — SupplyChain Sentinel

## Model
- Selected estimator: RandomForest
- Task: Binary classification of NPM package metadata
- Positive class: Malicious
- Negative class: Presumed Benign
- Features: 261

## Evaluation
- Independent test PR-AUC: 0.9973
- Independent test ROC-AUC: 0.9827
- Independent test Macro-F1: 0.7869
- Malicious precision: 0.9948
- Malicious recall: 0.8578

## Intended use
Educational and research-oriented package metadata risk assessment.

## Not intended for
- Certifying a package as safe
- Replacing security review or software composition analysis
- Runtime malware detection
- Automatic blocking or removal without human review

## Known limitations
The dataset is imbalanced. The model missed 95 malicious test examples.
Presumed Benign precision was 0.4920. Outputs must be treated as risk estimates,
not ground truth or security guarantees.

The model does not execute packages or perform live registry lookups.
