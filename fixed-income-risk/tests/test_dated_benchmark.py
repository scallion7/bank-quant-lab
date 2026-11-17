"""Small real benchmark checks; never re-execute the frozen annual experiment."""

import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bank_risk import dated_benchmark
from bank_risk.compiled import reprice_compiled

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs/dated_benchmark.json"


@pytest.fixture
def small_config():
    config = json.loads(CONFIG_PATH.read_text())
    config.update(portfolio_sizes=[3], scenario_count=3, repetitions=1, warmups=0, chunk_size=2)
    return config


def test_contracts_have_real_heterogeneous_schedules_and_are_reproducible():
    bonds = dated_benchmark._portfolio(50, date(2026, 11, 13), 27)
    assert bonds == dated_benchmark._portfolio(50, date(2026, 11, 13), 27)
    assert bonds != dated_benchmark._portfolio(50, date(2026, 11, 13), 28)
    schedules = {(bond.dated_date, bond.maturity_date, bond.end_of_month) for bond in bonds}
    assert len(schedules) == 50
    assert any(bond.end_of_month for bond in bonds)
    assert any(not bond.end_of_month for bond in bonds)
    assert any(bond.maturity_date.month == 2 and bond.maturity_date.day == 29 for bond in bonds)
    assert len({bond.maturity_date.month for bond in bonds}) > 4
    assert len({bond.maturity_date.day for bond in bonds}) > 4


def test_small_real_benchmark_has_full_risk_equivalence_timing_and_isolated_rss(
    small_config, monkeypatch
):
    from bank_risk import benchmark as old_annual

    def forbidden(*args, **kwargs):
        raise AssertionError("The dated benchmark must not run the old annual benchmark or write files")

    monkeypatch.setattr(old_annual, "run_benchmark", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    original = json.dumps(small_config, sort_keys=True)
    result = dated_benchmark.run_dated_benchmark(small_config)
    assert json.dumps(small_config, sort_keys=True) == original
    json.dumps(result, allow_nan=False)
    assert result["all_tolerances_passed"] is True
    assert len(result["settings_sha256"]) == 64
    assert result["environment"]["quantlib_version"]
    assert len(result["cases"]) == 1
    case = result["cases"][0]
    assert case["portfolio_size"] == case["unique_contract_schedules"] == 3
    assert case["scenario_count"] == 3
    assert case["quote_calibrations_per_risk_call"] == 25
    assert case["compiled_array_bytes"] > 0
    assert case["unique_payment_dates"] > 10
    assert case["tolerance_passed"] is True
    assert len(case["timings"]) == 8
    assert len(case["execution_orders"]) == 1
    assert set(case["execution_orders"][0]) == set(case["timings"])
    for timing in case["timings"].values():
        assert len(timing["samples_seconds"]) == 1
        assert timing["median_seconds"] > 0
        assert timing["min_seconds"] <= timing["median_seconds"] <= timing["max_seconds"]
    assert len(case["speedups"]) == 4
    assert all(value > 0 for value in case["speedups"].values())
    assert all(record["max_tolerance_ratio"] <= 1 for record in case["errors"].values())
    assert "compiled_quote_risk_end_to_end.zero_jacobian" in case["errors"]
    assert "compiled_quote_risk_end_to_end.chain_quote_dv01" in case["errors"]
    assert "compiled_scenarios_end_to_end.clean_values" in case["errors"]
    assert len(case["memory"]) == 4
    assert len({item["pid"] for item in case["memory"].values()}) == 4
    for method, memory in case["memory"].items():
        assert memory["pid"] != os.getpid()
        assert memory["method"] == method
        assert memory["peak_rss_bytes"] >= memory["baseline_peak_rss_bytes"] > 0
        assert memory["returned_array_storage_bytes"] > 0
        if method.startswith("compiled"):
            assert memory["compiled_array_bytes"] == case["compiled_array_bytes"]


def test_incorrect_compiled_values_fail_gate_before_timing_or_memory(small_config, monkeypatch):
    def corrupt(*args, **kwargs):
        result = reprice_compiled(*args, **kwargs)
        result["dirty_values"] = result["dirty_values"] + 1
        return result

    def no_memory(*args, **kwargs):
        raise AssertionError("RSS probe must not execute before equivalence passes")

    monkeypatch.setattr(dated_benchmark, "reprice_compiled", corrupt)
    monkeypatch.setattr(dated_benchmark, "_memory_probe", no_memory)
    with pytest.raises(ValueError, match="equivalence failed"):
        dated_benchmark.run_dated_benchmark(small_config)


def test_quote_metadata_difference_is_a_hard_equivalence_failure(small_config):
    actual = {field: np.zeros((1, 1)) for field in dated_benchmark._RISK_FIELDS}
    expected = {**actual, "calibration_count": 25}
    actual["calibration_count"] = 1
    with pytest.raises(ValueError, match="calibration_count"):
        dated_benchmark._check_risk(actual, expected, small_config, "candidate", {})


@pytest.mark.parametrize("key,value", [
    ("portfolio_sizes", []), ("portfolio_sizes", [3, 3]), ("portfolio_sizes", [True]),
    ("portfolio_sizes", [501]), ("scenario_count", 0), ("scenario_count", 2.5),
    ("repetitions", 0), ("warmups", -1), ("seed", True), ("chunk_size", 0),
    ("risk_bump_bps", 0), ("scenario_shock_bps", -1), ("value_atol", np.nan),
    ("reference_date", "2026-11-14"), ("settlement_days", 7), ("benchmark_id", ""),
])
def test_invalid_protocols_rejected_before_running(small_config, key, value):
    small_config[key] = value
    with pytest.raises(ValueError):
        dated_benchmark.run_dated_benchmark(small_config)


def test_no_unknown_fields_and_no_arbitrary_memory_tasks(small_config):
    with pytest.raises(ValueError):
        dated_benchmark.run_dated_benchmark({**small_config, "shell": "echo bad"})
    with pytest.raises(ValueError, match="unregistered"):
        dated_benchmark._run_memory_child({"method": "arbitrary-shell"})


def test_memory_probe_failure_does_not_return_a_partial_result(small_config, monkeypatch):
    import subprocess

    monkeypatch.setattr(dated_benchmark.subprocess, "run", lambda *args, **kwargs:
                        subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="failed"))
    with pytest.raises(RuntimeError, match="RSS probe failed"):
        dated_benchmark._memory_probe(small_config, 3, "scalar_scenarios")


def test_shared_numpy_views_are_not_counted_as_multiple_allocations():
    matrix = np.zeros((4, 5))
    views = {"left": matrix[:, :3], "right": matrix[:, 3:]}
    assert dated_benchmark._array_bytes(views) == matrix.nbytes
