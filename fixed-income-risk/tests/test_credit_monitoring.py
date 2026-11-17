"""Training-reference monitoring checks with independent hand-made distributions."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from bank_risk.credit.monitoring import (
    CATEGORICAL,
    FEATURES,
    build_reference,
    monitor_batch,
    simulate_batch,
)


@pytest.fixture
def batch():
    frame = pd.DataFrame({name: np.arange(100, dtype=float) for name in FEATURES})
    for name in CATEGORICAL:
        frame[name] = np.repeat([1, 2], 50)
    frame.insert(0, "ID", np.arange(1, 101))
    frame["Y"] = np.tile([0, 1], 50)
    return frame


def test_identical_batch_has_zero_distance_without_label_access(batch):
    probabilities = np.linspace(0, 1, len(batch))
    reference = build_reference(batch, probabilities)
    result = monitor_batch(batch, probabilities, reference)
    assert result["summary"] == {
        "feature_alert_count": 0, "unknown_category_count": 0,
        "out_of_range_count": 0, "missing_cell_count": 0, "prediction_alert": False,
    }
    assert result["prediction"]["psi"] == 0
    changed = batch.copy()
    changed["Y"] = "not an observed outcome"
    assert monitor_batch(changed, probabilities, reference) == result
    json.dumps(result, allow_nan=False)


def test_category_total_variation_uses_union_and_counts_unknowns(batch):
    reference = build_reference(batch, np.full(len(batch), 0.2))
    changed = batch.copy()
    changed["X3"] = 3
    result = monitor_batch(changed, np.full(len(batch), 0.2), reference)
    diagnostic = next(row for row in result["diagnostics"] if row["feature"] == "X3")
    assert diagnostic["total_variation"] == 1
    assert diagnostic["unknown_count"] == len(batch)
    assert diagnostic["alerts"] == ["categorical_distribution_change", "unknown_category"]


def test_missing_and_numeric_tail_are_separate_and_reference_is_immutable(batch):
    reference = build_reference(batch, np.full(len(batch), 0.2))
    before = copy.deepcopy(reference)
    changed = batch.copy()
    changed.loc[:49, "X1"] = np.nan
    changed.loc[50:, "X1"] = 1_000_000
    result = monitor_batch(changed, np.full(len(batch), 0.8), reference)
    row = next(row for row in result["diagnostics"] if row["feature"] == "X1")
    assert row["missing_rate"] == 0.5
    assert row["out_of_range_count"] == 50
    assert row["psi"] > result["thresholds"]["psi"]
    assert result["prediction"]["psi"] > result["thresholds"]["psi"]
    assert result["prediction"]["mean_change"] == pytest.approx(0.6)
    assert reference == before
    json.dumps(result, allow_nan=False)


def test_same_proportions_different_batch_size_have_no_smoothing_artifact(batch):
    batch.loc[:, "X1"] = np.tile(np.arange(10), 10)
    probabilities = np.tile(np.arange(10) / 10, 10)
    reference = build_reference(batch, probabilities)
    doubled = pd.concat([batch, batch], ignore_index=True)
    result = monitor_batch(doubled, np.tile(probabilities, 2), reference)
    assert result["prediction"]["psi"] == 0
    assert all(row["psi"] in (None, 0) for row in result["diagnostics"])


def test_constant_reference_has_finite_psi_and_separate_outside_range(batch):
    batch.loc[:, "X1"] = 42
    reference = build_reference(batch, np.zeros(len(batch)))
    assert reference["features"]["X1"]["edges"] == []
    changed = batch.copy()
    changed.loc[:, "X1"] = 43
    result = monitor_batch(changed, np.ones(len(batch)), reference)
    row = next(row for row in result["diagnostics"] if row["feature"] == "X1")
    assert row["psi"] == 0
    assert row["out_of_range_count"] == 100
    assert "outside_training_range" in row["alerts"]
    assert np.isfinite(result["prediction"]["psi"])


@pytest.mark.parametrize("scenario", ["missing", "category", "shift", "combined"])
def test_synthetic_pressure_does_not_modify_input_and_has_evidence_label(batch, scenario):
    before = batch.copy(deep=True)
    changed = simulate_batch(batch, scenario)
    pd.testing.assert_frame_equal(batch, before)
    assert changed.attrs == {"evidence_kind": "synthetic_stress", "scenario": scenario}
    result = monitor_batch(changed, np.full(len(batch), 0.2),
                           build_reference(batch, np.full(len(batch), 0.2)))
    assert result["evidence_kind"] == "synthetic_stress"
    assert result["summary"]["feature_alert_count"] > 0
    if scenario in ("category", "combined"):
        assert result["summary"]["unknown_category_count"] == 20
    if scenario in ("missing", "combined"):
        assert result["summary"]["missing_cell_count"] == 20


@pytest.mark.parametrize("probabilities", [[0.2], [float("nan")] * 100, [1.01] * 100])
def test_bad_probabilities_fail(batch, probabilities):
    with pytest.raises(ValueError, match="probabilities"):
        build_reference(batch, probabilities)


def test_missing_column_and_infinity_fail(batch):
    with pytest.raises(ValueError, match="X1..X23"):
        build_reference(batch.drop(columns="X1"), np.zeros(len(batch)))
    batch.loc[0, "X1"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        build_reference(batch, np.zeros(len(batch)))


def test_missing_only_scored_numeric_column_is_reported(batch):
    reference = build_reference(batch, np.zeros(len(batch)))
    batch["X1"] = np.nan
    result = monitor_batch(batch, np.zeros(len(batch)), reference)
    row = next(row for row in result["diagnostics"] if row["feature"] == "X1")
    assert row["missing_rate"] == 1
    assert row["out_of_range_count"] == 0
    assert np.isfinite(row["psi"])
    with pytest.raises(ValueError, match="no observed values"):
        build_reference(batch, np.zeros(len(batch)))
