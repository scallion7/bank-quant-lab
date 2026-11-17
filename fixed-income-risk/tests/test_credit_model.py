"""Credit evaluation isolation, probability definitions and scoring persistence."""

import copy
import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bank_risk.credit.artifacts import (
    load_bundle,
    runtime_environment,
    save_bundle,
    validate_environment,
)
from bank_risk.credit.config import FEATURES
from bank_risk.credit.data import make_splits
from bank_risk.credit.model import (
    _subgroups,
    paired_brier_bootstrap,
    probability_metrics,
    score_batch,
    train_model,
)


@pytest.fixture
def study():
    rng = np.random.default_rng(81)
    n = 400
    frame = pd.DataFrame({name: rng.integers(100, 10000, n) for name in FEATURES})
    frame.insert(0, "ID", np.arange(1, n + 1))
    frame["X2"] = rng.integers(1, 3, n)
    frame["X3"] = rng.integers(0, 7, n)
    frame["X4"] = rng.integers(0, 4, n)
    frame["X5"] = rng.integers(21, 80, n)
    for index in range(6, 12):
        frame[f"X{index}"] = rng.integers(-2, 5, n)
    frame["Y"] = (rng.random(n) < (0.15 + 0.45 * (frame.X6 > 1))).astype(int)
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "credit-risk/configs/uci.json").read_text())
    config.update(study_id="synthetic_model_test")
    config["source"] = {"name": "synthetic_fixture", "url": "synthetic://credit-test",
                        "sha256": hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest(),
                        "expected_rows": n}
    config["models"].update(logistic_c=[0.1], hgb_leaf_nodes=[5], hgb_max_iter=8,
                             hgb_min_samples_leaf=10)
    config["evaluation"].update(bootstrap_resamples=20, importance_sample_size=30,
                                 importance_repeats=1)
    return frame, config


def test_probability_metrics_match_hand_computation_and_boundary_bins():
    metrics = probability_metrics([0, 1, 1, 0], [0, 1, 0.8, 0.2], bins=5, cost_ratios=[1, 5])
    assert metrics["brier"] == pytest.approx(0.02)
    assert metrics["roc_auc"] == metrics["average_precision"] == metrics["ks"] == 1
    assert sum(row["count"] for row in metrics["calibration_bins"]) == 4
    assert metrics["calibration_bins"][-1]["count"] == 2
    first = metrics["cost_scenarios"][0]
    assert (first["tp"], first["fp"], first["tn"], first["fn"]) == (2, 0, 2, 0)
    assert metrics["cost_scenarios"][1]["cost_per_record"] == 0.25
    assert metrics["log_loss"] == pytest.approx(-np.log(0.8) / 2)


def test_single_class_metrics_mark_ranking_undefined():
    result = probability_metrics([0, 0], [0.1, 0.3])
    assert result["brier"] == pytest.approx(0.05)
    assert result["roc_auc"] is result["average_precision"] is result["ks"] is None
    assert len(result["undefined_reasons"]) == 3
    assert any(row["count"] == 0 and row["event_rate"] is None
               for row in result["calibration_bins"])


@pytest.mark.parametrize("labels,p", [([0, 0.4], [0.1, 0.2]), ([0, 1], [0, np.nan]),
                                      ([0], [1.1]), ([], [])])
def test_metrics_reject_invalid_inputs(labels, p):
    with pytest.raises(ValueError):
        probability_metrics(labels, p)


def test_paired_bootstrap_resamples_whole_groups_and_same_prediction_rows():
    y = np.array([0, 0, 1])
    candidate, baseline = np.array([0.1, 0.1, 0.9]), np.array([0.5, 0.5, 0.5])
    result = paired_brier_bootstrap(y, candidate, baseline, ["a", "a", "b"],
                                    resamples=40, seed=17)
    assert result["group_count"] == 2
    assert result["delta"] == pytest.approx(-0.24)
    assert result["ci95"] == pytest.approx([-0.24, -0.24])


def test_train_persist_reload_score_and_unknown_numeric_missing(study, tmp_path):
    frame, config = study
    result = train_model(frame, config, tmp_path)
    assert result["evidence_kind"] == "synthetic_fixture"
    assert result["serialization_verified"]
    assert result["selection"]["test_used"] is False
    assert result["interpretation"]["permutation_estimator"] == (
        "selected_uncalibrated_base_pipeline")
    assert result["interpretation"]["permutation_model_family"] == result["selection"]["family"]
    selected = min(result["selection"]["selection_scores"],
                   key=result["selection"]["selection_scores"].get)
    assert result["selection"]["family"] == selected
    assert sum(row["count"] for row in result["split_summary"].values()) == len(frame)
    bundle = load_bundle(**result["artifact"])
    batch = frame.iloc[:8].drop(columns="Y").copy()
    first = score_batch(batch, bundle)
    second = score_batch(batch.assign(Y=1), bundle)
    assert first == second  # outcomes cannot alter scoring
    assert len(first["predictions"]) == 8
    assert all(0 <= row["probability"] <= 1 for row in first["predictions"])
    batch.loc[batch.index[0], "X3"] = 99
    batch.loc[batch.index[1], "X12"] = np.nan
    assert score_batch(batch, bundle)["row_count"] == 8
    # Repeat the actual publication path. Pickle load/dump is not generally
    # byte-stable, so reserializing a loaded model is not a persistence contract.
    assert train_model(frame, config, tmp_path)["artifact"] == result["artifact"]
    assert len(list(tmp_path.glob("*.pkl"))) == 1
    original = Path(result["artifact"]["path"]).read_bytes()
    Path(result["artifact"]["path"]).write_bytes(original + b"corruption")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_bundle(**result["artifact"])


def test_identical_artifact_bytes_are_saved_only_once(tmp_path):
    bundle = {"a": [1, 2, 3]}
    first = save_bundle(bundle, tmp_path)
    assert save_bundle(bundle, tmp_path) == first
    assert len(list(tmp_path.iterdir())) == 1


def test_artifact_retry_confirms_directory_sync_before_reusing_visible_content(tmp_path, monkeypatch):
    original_fsync = os.fsync
    directory_syncs = []

    def interrupted_sync(descriptor):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            directory_syncs.append(descriptor)
            if len(directory_syncs) == 1:
                raise OSError("directory sync failed after replace")
        return original_fsync(descriptor)

    monkeypatch.setattr("bank_risk.credit.artifacts.os.fsync", interrupted_sync)
    bundle = {"a": [1, 2, 3]}
    with pytest.raises(OSError, match="after replace"):
        save_bundle(bundle, tmp_path)
    paths = list(tmp_path.glob("*.pkl"))
    assert len(paths) == 1
    inode = paths[0].stat().st_ino
    result = save_bundle(bundle, tmp_path)
    assert len(directory_syncs) == 2
    assert Path(result["path"]) == paths[0]
    assert paths[0].stat().st_ino == inode
    assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == result["sha256"]


def test_single_class_subgroups_retain_ranking_undefined_reasons():
    frame = pd.DataFrame({"X2": [1] * 4, "X3": [2] * 4, "X4": [3] * 4, "Y": [0] * 4})
    rows = _subgroups(frame, [0.2, 0.3, 0.4, 0.5], {"bins": 10})
    assert len(rows) == 3
    for row in rows:
        assert row["roc_auc"] is row["average_precision"] is None
        assert row["undefined_reasons"] == {
            "roc_auc": "both label classes are required",
            "average_precision": "both label classes are required",
        }
        assert row["brier"] == pytest.approx(0.135)


def test_final_test_labels_do_not_change_fits_selection_or_artifact(study, tmp_path, monkeypatch):
    frame, config = study
    frozen = make_splits(frame, config)
    monkeypatch.setattr("bank_risk.credit.data.make_splits", lambda frame, config: frozen)
    original = train_model(frame, config, tmp_path)
    changed = frame.copy()
    changed.loc[changed.index[frozen["test"]], "Y"] = 1 - changed.iloc[frozen["test"]].Y
    after = train_model(changed, config, tmp_path)
    assert original["selection"] == after["selection"]
    assert original["artifact"] == after["artifact"]
    assert original["models"]["logistic"]["test_calibrated"]["brier"] != (
        after["models"]["logistic"]["test_calibrated"]["brier"])


def test_training_statistics_and_categories_are_fit_on_train_only(study, tmp_path, monkeypatch):
    frame, config = study
    frozen = make_splits(frame, config)
    monkeypatch.setattr("bank_risk.credit.data.make_splits", lambda frame, config: frozen)
    frame.loc[frame.index[frozen["test"]], "X3"] = 99
    frame.loc[frame.index[frozen["test"]], "X12"] = 1e12
    report = train_model(frame, config, tmp_path)
    bundle = load_bundle(**report["artifact"])
    preprocess = bundle["pipeline"].named_steps["preprocess"]
    encoder = preprocess.named_transformers_["categorical"]
    assert 99 not in encoder.categories_[1]
    scaler = preprocess.named_transformers_["numeric"].named_steps["scale"]
    feature_order = preprocess.transformers_[0][2]
    assert scaler.mean_[feature_order.index("X12")] == pytest.approx(
        frame.iloc[frozen["train"]].X12.mean())


def test_calibration_does_not_refit_base_estimator(study, tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    frame, config = study
    calls = []
    original_fit = LogisticRegression.fit

    def fit(self, x, y, *args, **kwargs):
        calls.append(len(y))
        return original_fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", fit)
    result = train_model(frame, config, tmp_path)
    assert calls == [result["split_summary"]["train"]["count"]]


def test_partition_overlap_is_rejected_before_fitting(study, tmp_path, monkeypatch):
    frame, config = study
    bad = copy.deepcopy(make_splits(frame, config))
    bad["test"][0] = bad["train"][0]
    monkeypatch.setattr("bank_risk.credit.data.make_splits", lambda frame, config: bad)
    with pytest.raises(ValueError, match="disjoint"):
        train_model(frame, config, tmp_path)


def test_scoring_rejects_missing_columns_and_duplicate_ids(study, tmp_path):
    frame, config = study
    report = train_model(frame, config, tmp_path)
    bundle = load_bundle(**report["artifact"])
    with pytest.raises(ValueError, match="X1..X23"):
        score_batch(frame.drop(columns="X1"), bundle)
    repeated = pd.concat([frame.iloc[:1], frame.iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        score_batch(repeated, bundle)


def test_artifact_environment_allows_only_python_patch_changes():
    environment = runtime_environment()
    python_parts = environment["python"].split(".")
    environment["python"] = ".".join([*python_parts[:2], "999"])
    validate_environment(environment)
    environment["python"] = f"{python_parts[0]}.{int(python_parts[1]) + 1}.0"
    with pytest.raises(ValueError, match="environment mismatch: python"):
        validate_environment(environment)
    environment["python"] = f"{int(python_parts[0]) + 1}.{python_parts[1]}.0"
    with pytest.raises(ValueError, match="environment mismatch: python"):
        validate_environment(environment)


@pytest.mark.parametrize("dependency", ["sklearn", "numpy"])
def test_artifact_environment_requires_exact_dependency_versions(dependency):
    environment = runtime_environment()
    environment[dependency] += ".different"
    with pytest.raises(ValueError, match=f"environment mismatch: {dependency}"):
        validate_environment(environment)


@pytest.mark.parametrize("metadata", [None, {}, {"python": "3.11.0"},
                                      {"python": None, "sklearn": "1", "numpy": "2"}])
def test_artifact_environment_requires_complete_version_metadata(metadata):
    with pytest.raises(ValueError, match="environment metadata is missing"):
        validate_environment(metadata)


@pytest.mark.parametrize("change", ["missing", "python", "sklearn", "numpy"])
def test_model_loading_enforces_environment_after_content_validation(tmp_path, change):
    environment = runtime_environment()
    if change == "python":
        environment["python"] = "0.0.0"
    elif change != "missing":
        environment[change] += ".different"
    bundle = {"schema_version": 1, "study_id": "environment_contract", "feature_names": [],
              "selected_family": "logistic", "pipeline": None, "calibrator": None,
              "reference_profile": {}, "config": {}}
    if change != "missing":
        bundle["environment"] = environment
    artifact = save_bundle(bundle, tmp_path)
    with pytest.raises(ValueError, match="model environment"):
        load_bundle(**artifact)
