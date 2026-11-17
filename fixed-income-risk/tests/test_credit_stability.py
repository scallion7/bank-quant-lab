"""Development-only refits preserve the original holdout and paired comparisons."""

import copy
import json

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from test_credit_data import fixture_data

from bank_risk.credit import model, stability
from bank_risk.credit.data import feature_groups, make_splits, parse_csv


@pytest.fixture
def study():
    raw, config = fixture_data(240)
    return parse_csv(raw), config


def test_development_refits_exclude_holdout_and_separate_calibration(study, monkeypatch):
    frame, config = study
    seeds = (1731, 1732)
    outer = make_splits(frame, config)
    heldout = set(outer["test"])
    development = frame.iloc[sorted(set(range(len(frame))) - heldout)]
    expected = {}
    for seed in seeds:
        inner_config = {**config, "seed": seed}
        parts = make_splits(development, inner_config)
        expected[seed] = {role: set(development.index[indices]) for role, indices in parts.items()}
        seen_groups = set()
        groups = feature_groups(development)
        for indices in parts.values():
            current = set(groups[indices])
            assert not current.intersection(seen_groups)
            seen_groups.update(current)

    original_fit, original_predict = Pipeline.fit, Pipeline.predict_proba
    original_calibrate = CalibratedClassifierCV.fit
    original_metrics = stability.probability_metrics
    fits, calibrations, evaluations = [], [], []

    def fit(pipeline, x, y=None, **kwargs):
        seed = pipeline.named_steps["model"].random_state
        assert set(x.index) == expected[seed]["train"]
        assert not set(x.index).intersection(heldout)
        assert list(y.index) == list(x.index)
        fits.append((seed, set(x.index)))
        return original_fit(pipeline, x, y, **kwargs)

    def predict(pipeline, x, **kwargs):
        assert not set(x.index).intersection(heldout)
        return original_predict(pipeline, x, **kwargs)

    def calibrate(calibrator, x, y=None, **kwargs):
        pipeline = calibrator.estimator.estimator
        seed = pipeline.named_steps["model"].random_state
        assert set(x.index) == expected[seed]["calibration"]
        assert not set(x.index).intersection(expected[seed]["train"])
        calibrations.append(seed)
        return original_calibrate(calibrator, x, y, **kwargs)

    def metrics(y, p, **kwargs):
        assert not set(y.index).intersection(heldout)
        assert set(y.index) in [parts["test"] for parts in expected.values()]
        evaluations.append(len(y))
        return original_metrics(y, p, **kwargs)

    def forbidden_artifact(*args, **kwargs):
        pytest.fail("stability must not save model artifacts")

    monkeypatch.setattr(Pipeline, "fit", fit)
    monkeypatch.setattr(Pipeline, "predict_proba", predict)
    monkeypatch.setattr(CalibratedClassifierCV, "fit", calibrate)
    monkeypatch.setattr(stability, "probability_metrics", metrics)
    monkeypatch.setattr(model, "save_bundle", forbidden_artifact)
    result = stability.run_stability(frame, config, seeds=seeds)
    assert len(fits) == len(calibrations) == 8
    assert len(evaluations) == 18
    assert result["outer_holdout"]["rows"] == len(heldout)
    assert result["outer_holdout"]["evaluated"] is False
    assert result["development_rows"] + result["outer_holdout"]["rows"] == len(frame)
    assert result["protocol"]["automatic_model_changes"] is False
    assert result["supports_oot"] is False
    assert "artifact" not in result
    json.dumps(result, allow_nan=False)


def test_frozen_outer_labels_do_not_change_stability_results(study, monkeypatch):
    frame, config = study
    frozen_outer = make_splits(frame, config)
    original_split = stability.make_splits

    def split(data, protocol):
        if len(data) == len(frame):
            return frozen_outer
        return original_split(data, protocol)

    monkeypatch.setattr(stability, "make_splits", split)
    first = stability.run_stability(frame, config, seeds=(1731,))
    changed = frame.copy()
    changed.loc[frozen_outer["test"], "Y"] = 1 - changed.loc[frozen_outer["test"], "Y"]
    assert stability.run_stability(changed, config, seeds=(1731,)) == first


def test_repeatability_input_immutability_and_aggregate_arithmetic(study):
    frame, config = study
    original_frame, original_config = frame.copy(deep=True), copy.deepcopy(config)
    result = stability.run_stability(frame, config, seeds=(1731, 1732))
    assert stability.run_stability(frame, config, seeds=(1731, 1732)) == result
    assert frame.equals(original_frame)
    assert config == original_config
    for row in result["summary"]:
        values = [next(candidate["metrics"]["brier"] for candidate in run["comparisons"]
                       if all(candidate[key] == row[key]
                              for key in ("feature_set", "family", "probability")))
                  for run in result["runs"]]
        stats = row["metrics"]["brier"]
        assert stats["mean"] == pytest.approx(np.mean(values))
        assert stats["sample_std"] == pytest.approx(np.std(values, ddof=1))
        assert stats["min"] == min(values)
        assert stats["max"] == max(values)
        assert stats["defined_count"] == row["runs"] == 2
    assert "ci95" not in json.dumps(result)


def test_feature_ablation_and_paired_loss_directions(study, monkeypatch):
    frame, config = study
    original_factory = stability._variant_pipeline
    used = []

    def factory(family, parameter, protocol, features):
        pipeline = original_factory(family, parameter, protocol, features)
        columns = {column for _, _, names in pipeline.named_steps["preprocess"].transformers
                   for column in names}
        assert columns == set(features)
        used.append(columns)
        return pipeline

    monkeypatch.setattr(stability, "_variant_pipeline", factory)
    result = stability.run_stability(frame, config, seeds=(1731,))
    assert any({"X2", "X3", "X4"}.issubset(columns) for columns in used)
    assert any(not {"X2", "X3", "X4"}.intersection(columns) for columns in used)
    run = result["runs"][0]
    rows = {(row["feature_set"], row["family"], row["probability"]): row["metrics"]
            for row in run["comparisons"]}
    for row in run["calibration_deltas"]:
        key = row["feature_set"], row["family"]
        assert row["metrics"]["brier"] == pytest.approx(
            rows[*key, "sigmoid"]["brier"] - rows[*key, "raw"]["brier"])
    for row in run["feature_deltas"]:
        key = row["family"], row["probability"]
        assert row["metrics"]["brier"] == pytest.approx(
            rows["without_demographics", *key]["brier"] - rows["all", *key]["brier"])
    assert all(row["metrics"]["brier"]["sample_std"] is None for row in result["summary"])


@pytest.mark.parametrize("seeds", [(), (True,), (1, 1), (-1,), (2**32,), (1.0,), "1731"])
def test_invalid_seed_protocol_rejected(study, seeds):
    frame, config = study
    with pytest.raises(ValueError, match="seeds"):
        stability.run_stability(frame, config, seeds=seeds)


def test_group_crossing_and_incomplete_sources_rejected(study, monkeypatch):
    frame, config = study
    with pytest.raises(ValueError, match="row count"):
        stability.run_stability(frame.iloc[:-1], config)
    parts = make_splits(frame, config)
    owner = next(name for name, indices in parts.items() if 1 in indices)
    other = next(name for name in parts if name != owner)
    parts[owner] = np.asarray([i for i in parts[owner] if i != 1])
    parts[other] = np.append(parts[other], 1)
    monkeypatch.setattr(stability, "make_splits", lambda *args: parts)
    with pytest.raises(ValueError, match="groups"):
        stability.run_stability(frame, config)


def test_undefined_statistic_retains_reasonable_nulls():
    assert stability._describe([None, 0.6])["sample_std"] is None
    assert stability._describe([None, None]) == {
        "defined_count": 0, "mean": None, "sample_std": None, "min": None, "max": None,
    }
