from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
EDA = ROOT / "artifacts/experiments/day1_eda"
INSPECTION = ROOT / "artifacts/experiments/day1_inspection"
FEATURE_PREP = ROOT / "artifacts/experiments/day1_feature_prep"
FIGURES = ROOT / "artifacts/figures/day1"

DATA_HASHES = {
    "dataset_versions_point_in_time.csv":
        "7E84B7008E4D15C2402361C2DB565EABA32EF2D42586471D66D62D600E0D9356",
    "partition_assignment.csv":
        "03478D0AD780E3EEAC394D10556FA08F89B68ED5CDF440FD79B1B5B45CF830D9",
}

@pytest.fixture(scope="module")
def model():
    return pd.read_csv(
        PROCESSED / "npm_modeling_dataset.csv",
        low_memory=False
    )

@pytest.fixture(scope="module")
def original():
    return pd.read_csv(
        PROCESSED / "npm_dataset_with_splits.csv",
        low_memory=False
    )

@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(FEATURE_PREP / "model_feature_manifest.csv")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def test_raw_source_files_unchanged():
    for filename, expected_hash in DATA_HASHES.items():
        path = RAW / filename
        assert path.exists(), f"Missing raw file: {filename}"
        assert sha256(path).upper() == expected_hash.upper(), f"Raw file changed: {filename}"

def test_npm_dataset_dimensions_and_labels(model, original):
    assert len(model) == 2505
    assert len(original) == 2505
    assert set(model["ecosystem"].dropna().unique()) == {"npm"}
    assert model["label"].value_counts().to_dict() == {1: 2092, 0: 413}

def test_expected_original_partitions(model):
    assert model["split"].value_counts().to_dict() == {
        "train": 1223,
        "test": 763,
        "val": 519,
    }

def test_required_metadata_is_present_and_complete(model):
    required = [
        "package", "version", "ecosystem",
        "group_id", "split", "label"
    ]
    assert all(column in model.columns for column in required)
    assert not model[required].isna().any().any()

def test_groups_never_cross_partitions(model):
    assert model.groupby("group_id")["split"].nunique().max() == 1
    assert model["group_id"].nunique() == 767

def test_model_features_exclude_metadata_and_current_state(model):
    metadata = {
        "package", "version", "ecosystem",
        "group_id", "split", "label",
        "t_p", "maintainer", "canon"
    }
    features = [
        column for column in model.columns
        if column not in metadata
    ]
    assert len(features) == 261
    assert not (set(features) & metadata)
    assert not any(column.lower().startswith("cur_") for column in features)

def test_retained_features_are_nonconstant_in_training(model):
    features = [
        column for column in model.columns
        if column not in {
            "package", "version", "ecosystem",
            "group_id", "split", "label"
        }
    ]
    train = model.loc[model["split"].eq("train"), features]
    assert (train.nunique(dropna=False) > 1).all()

def test_retained_features_have_no_missing_or_infinite_values(model):
    features = [
        column for column in model.columns
        if column not in {
            "package", "version", "ecosystem",
            "group_id", "split", "label"
        }
    ]
    values = model[features].to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert not model[features].isna().any().any()

def test_feature_manifest_is_consistent(model, manifest):
    assert len(manifest) == 261
    assert manifest["model_candidate"].astype(bool).all()
    assert set(manifest["feature"]) == (
        set(model.columns) - {
            "package", "version", "ecosystem",
            "group_id", "split", "label"
        }
    )
    assert (manifest["train_unique_values"] > 1).all()

def test_duplicate_features_are_documented_not_silently_removed():
    path = FEATURE_PREP / "exact_duplicate_feature_groups.csv"
    assert path.exists()
    duplicates = pd.read_csv(path)
    assert duplicates["duplicate_group"].nunique() == 16
    assert duplicates["action"].str.contains("Retained").all()

def test_partition_audit_is_clean():
    audit = json.loads(
        (INSPECTION / "partition_integrity_audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert audit["all_rows_matched"] is True
    assert audit["group_ids_match"] is True
    assert audit["groups_crossing_splits_full_dataset"] == 0
    assert audit["npm_groups_crossing_splits"] == 0
    assert audit["npm_rows"] == 2505

def test_eda_uses_training_only_for_feature_eligibility_and_clusters():
    script = (ROOT / "scripts/run_day1_eda.py").read_text(
        encoding="utf-8"
    )
    assert "Feature eligibility is determined using TRAIN only." in script
    assert 'train_values = df.loc[train_mask, col]' in script
    assert 'cluster_frame.loc[train_mask, "cluster"]' in script
    assert 'cluster_frame.loc[train_mask, "label"]' in script

def test_eda_summary_documents_training_only_policy():
    summary = json.loads(
        (EDA / "day1_eda_summary.json").read_text(encoding="utf-8")
    )
    notes = " ".join(summary.get("notes", []))
    assert "training data only" in notes.lower()
    assert any("eligibility" in note.lower() for note in summary["notes"])
    assert summary["rows"] == 2505
    assert summary["usable_numeric_features"] == 261

def test_figures_exist_and_are_not_empty():
    figures = list(FIGURES.glob("*.png"))
    assert len(figures) >= 20
    assert all(path.stat().st_size > 1000 for path in figures)

def test_day1_documentation_exists():
    required_docs = [
        ROOT / "docs/day1-dataset-inspection.md",
        ROOT / "docs/day1-partition-integrity.md",
        ROOT / "docs/day1-eda-and-data-mining.md",
        ROOT / "docs/day1-feature-preparation.md",
        ROOT / "docs/dataset-source/README-source.md",
        ROOT / "docs/dataset-source/LICENSE-source",
        ROOT / "docs/dataset-source/CITATION.cff",
    ]
    assert all(path.exists() and path.stat().st_size > 0 for path in required_docs)

