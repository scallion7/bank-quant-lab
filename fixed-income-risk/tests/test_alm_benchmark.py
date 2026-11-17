"""ALM capacity protocol, heterogeneous workloads and actual isolated RSS."""

import copy
import json
from pathlib import Path

import pytest

from bank_risk.alm import analyze_alm
from bank_risk.alm_benchmark import (
    _analytic_probe,
    _checks,
    _memory_child,
    _settings,
    make_benchmark_book,
    run_alm_benchmark,
)


def settings():
    return json.loads((Path(__file__).parents[2] / "asset-liability/configs/benchmark.json").read_text())


def test_workloads_are_deterministic_and_heterogeneous_without_mutating_protocol():
    cfg = settings()
    before = copy.deepcopy(cfg)
    book = make_benchmark_book(cfg, 30)
    assert make_benchmark_book(cfg, 30) == book
    assert cfg == before
    assert len(book["contracts"]) == 30
    assert len(book["non_maturity_deposits"]) == 3
    assert len({r["notional"] for r in book["contracts"]}) == 30
    assert {r["side"] for r in book["contracts"]} == {"asset", "liability"}
    assert {r["rate_type"] for r in book["contracts"]} == {"fixed", "floating"}
    assert {r["principal_profile"] for r in book["contracts"]} == {"bullet", "equal_principal"}
    assert len({r["maturity_date"] for r in book["contracts"]}) > 1
    assert make_benchmark_book({**cfg, "seed": cfg["seed"] + 1}, 30) != book


def test_independent_coupon_formula_matches_and_actual_reconciliation_detects_corruption():
    assert max(_analytic_probe("2026-11-16").values()) < 1e-10
    result = analyze_alm(make_benchmark_book(settings(), 1))
    assert max(_checks(result).values()) < 1e-6
    result["monthly"][0]["nii"] += 1
    with pytest.raises(ValueError, match="monthly NII"):
        _checks(result)


@pytest.mark.parametrize("key,value", [("portfolio_sizes", [1, 1]), ("portfolio_sizes", [True]),
                                       ("scenario_count", 0), ("warmups", -1),
                                       ("repetitions", True), ("memory_timeout_seconds", 0),
                                       ("protocol_version", "unknown"), ("as_of", "2026-11-15")])
def test_invalid_protocol_rejected(key, value):
    cfg = settings()
    cfg[key] = value
    with pytest.raises(ValueError):
        _settings(cfg)


def test_memory_child_rejects_undeclared_size():
    with pytest.raises(ValueError, match="declared benchmark"):
        _memory_child({"config": settings(), "size": 7})


def test_small_end_to_end_measures_actual_rss_and_serialized_output():
    cfg = settings()
    cfg.update(portfolio_sizes=[1], repetitions=1, warmups=0, scenario_count=1)
    before = copy.deepcopy(cfg)
    result = run_alm_benchmark(cfg)
    assert cfg == before
    row = result["cases"][0]
    assert row["term_contracts"] == row["nmd_cohorts"] == 1
    assert row["analysis"]["median_seconds"] > 0
    assert row["serialization"]["median_seconds"] > 0
    assert row["memory"]["peak_rss_bytes"] >= row["memory"]["baseline_peak_rss_bytes"] > 0
    assert row["memory"]["output_bytes"] == row["output_bytes"] > 0
    assert row["renewal_event_count"] > 0
    assert row["repeat_outputs_identical"] is True
    assert "contracts" not in row
    assert "speedup" not in row
    json.dumps(result, allow_nan=False)
