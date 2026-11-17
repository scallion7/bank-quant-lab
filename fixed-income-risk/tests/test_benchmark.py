"""Small benchmark smoke checks; no timing or speedup target is asserted."""

import json

import numpy as np
import pytest

from bank_risk.benchmark import run_benchmark
from bank_risk.core import ZeroCurve


@pytest.fixture
def curve():
    return ZeroCurve((1, 3, 5, 10), (0.02, 0.03, 0.04, 0.045))


@pytest.fixture
def settings():
    return {"portfolio_sizes": [3, 8], "scenario_count": 4, "repetitions": 2,
            "warmups": 1, "seed": 20261117, "atol": 1e-6, "rtol": 1e-12}


def test_small_benchmark_reports_all_paths_environment_and_numeric_tolerance(curve, settings):
    shocks = np.random.default_rng(71).normal(0, 15, size=(8, 4))
    report = run_benchmark(curve, shocks, settings)
    assert report["all_tolerances_passed"] is True
    assert [case["portfolio_size"] for case in report["cases"]] == [3, 8]
    assert report["environment"]["python_version"]
    assert report["environment"]["numpy_version"]
    assert "OPENBLAS_NUM_THREADS" in report["environment"]["thread_environment"]
    for case in report["cases"]:
        assert case["scenario_count"] == 4
        assert case["max_absolute_error_usd"] < 1e-6
        for timing in case["timings"].values():
            assert len(timing["samples_seconds"]) == 2
            assert 0 < timing["min_seconds"] <= timing["median_seconds"] <= timing["max_seconds"]
            assert timing["iqr_seconds"] >= 0
        assert case["speedup_scalar_over_batch_end_to_end"] > 0
        assert case["speedup_scalar_over_prepared_reprice"] > 0
        for order in case["execution_orders"]:
            assert set(order) == {"scalar_end_to_end", "prepare", "prepared_reprice", "batch_end_to_end"}
    json.dumps(report, allow_nan=False)


def test_benchmark_selection_is_training_prefix_only_and_workload_order_deterministic(curve, settings):
    shocks = np.zeros((6, 4))
    shocks[4:] = np.nan  # Outside configured prefix; it must never enter pricing.
    first = run_benchmark(curve, shocks, settings)
    second = run_benchmark(curve, shocks[:4], settings)
    for left, right in zip(first["cases"], second["cases"]):
        assert left["total_face_usd"] == right["total_face_usd"]
        assert left["execution_orders"] == right["execution_orders"]
        assert left["max_absolute_error_usd"] == right["max_absolute_error_usd"]


@pytest.mark.parametrize("shocks", [np.zeros((3, 4)), np.zeros((4, 3)), np.zeros(4),
                                     np.full((4, 4), np.nan)])
def test_benchmark_rejects_unusable_training_prefix(curve, settings, shocks):
    with pytest.raises(ValueError):
        run_benchmark(curve, shocks, settings)


@pytest.mark.parametrize("key,value", [
    ("portfolio_sizes", []), ("portfolio_sizes", [1, 1]), ("portfolio_sizes", [True]),
    ("scenario_count", 0), ("repetitions", 0), ("warmups", -1),
    ("seed", -1), ("rtol", np.nan), ("atol", -1),
])
def test_benchmark_rejects_invalid_settings(curve, settings, key, value):
    settings[key] = value
    with pytest.raises(ValueError):
        run_benchmark(curve, np.zeros((4, 4)), settings)
