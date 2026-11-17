"""Quote-space accounting, repricing and model comparisons without market downloads."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from bank_risk.config import load_dated_config
from bank_risk.quote_analysis import analyze_quotes
from bank_risk.treasury import PAR_NODES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_dated_config(ROOT / "configs/dated_bonds.json")


@pytest.fixture
def quotes():
    return {column: .04 + .001 * tenor for column, tenor in PAR_NODES}


def test_quote_pipeline_shapes_chain_steps_and_detached_inputs(config, quotes):
    before = copy.deepcopy(config), copy.deepcopy(quotes)
    report = analyze_quotes(config, quotes)
    assert (config, quotes) == before
    assert np.shape(report["zero_jacobian"]) == (12, 11)
    assert len(report["positions"]) == len(report["unit_hedge_positions"]) == 3
    assert report["diagnostics_passed"]
    assert [row["bump_bps"] for row in report["step_diagnostics"]] == [1., .5, .1]
    assert all(row["max_calibration_quote_error_bps"] <= 1e-6
               for row in report["step_diagnostics"])
    assert report["totals"]["dirty_value"] == pytest.approx(
        sum(row["dirty_value"] for row in report["positions"]))
    json.dumps(report, allow_nan=False)


def test_quote_hedge_cost_cash_limits_and_fixed_weight_stress(config, quotes):
    config["hedging"].update(gross_limit=.5, per_instrument_limit=.3, cost_bps=10.)
    report = analyze_quotes(config, quotes)
    values = np.array([row["dirty_value"] for row in report["unit_hedge_positions"]])
    for method, row in report["hedging"]["methods"].items():
        weights = np.array(row["weights"])
        assert abs(weights).sum() <= .5 + 1e-6
        assert abs(weights).max() <= .3 + 1e-6
        assert row["cost"] == pytest.approx(abs(weights).sum() * 1000.)
        assert values @ weights + row["cash_position"] + row["cost"] == pytest.approx(0, abs=1e-8)
        for scenario in report["scenarios"] + report["small_shock_validation"]:
            pnl = scenario["methods"][method]
            assert pnl["net_pnl"] == pytest.approx(pnl["gross_pnl"] - row["cost"])
            residual = np.array(row["residual_key_rate_dv01"])
            assert pnl["first_order_gross_pnl"] == pytest.approx(-residual @ scenario["shock_bps"])
    linear = report["small_shock_validation"][0]["methods"]["none"]
    assert abs(linear["first_order_error"]) < .005 * abs(linear["gross_pnl"])


def test_same_contract_quote_hedge_cancels_repriced_scenarios_and_model_differences(config, quotes):
    config["bonds"] = [config["bonds"][1]]
    config["hedge_bonds"] = [{**config["bonds"][0], "name": "hedge", "notional": 1e6}]
    config["hedging"].update(gross_limit=3., per_instrument_limit=3., cost_bps=0., ridge=0.)
    report = analyze_quotes(config, quotes)
    for name in ("parallel", "key_rate"):
        assert report["hedging"]["methods"][name]["weights"] == pytest.approx([-1.5], abs=1e-6)
        for scenario in report["scenarios"]:
            assert scenario["methods"][name]["gross_pnl"] == pytest.approx(0, abs=.01)
        for case in report["model_sensitivity"]["cases"]:
            assert case["fixed_base_hedge_value_difference"][name] == pytest.approx(0, abs=.001)
            assert case["reoptimized_hedging"]["methods"][name]["weights"] == pytest.approx(
                [-1.5], abs=1e-6)


def test_zero_quotes_use_explicit_one_sided_risk_and_unavailable_negative_scenarios(config):
    quotes = {column: 0. for column, _ in PAR_NODES}
    report = analyze_quotes(config, quotes)
    assert all(row["parallel_template"] == "forward_second_order" for row in report["step_diagnostics"])
    unavailable = [row for row in report["scenarios"] if row["status"] == "unavailable"]
    assert len(unavailable) == 3
    assert all("methods" not in row and "reason" in row for row in unavailable)
    assert report["scenarios"][0]["status"] == "calculated"


def test_optional_hedges_and_short_anchor_model_are_not_market_pnl(config, quotes):
    del config["hedge_bonds"], config["hedging"]
    report = analyze_quotes(config, quotes)
    assert "hedging" not in report
    assert report["unit_hedge_positions"] == []
    assert report["model_sensitivity"]["baseline_anchor_spread_bps"] == 0.
    low, high = report["model_sensitivity"]["cases"]
    assert low["asset_value_difference"] < 0 < high["asset_value_difference"]
    for case in (low, high):
        assert case["calibration"]["max_quote_error_bps"] <= 1e-6
        assert case["fixed_base_hedge_value_difference"]["none"] == case["asset_value_difference"]
        assert "reoptimized_hedging" not in case
        assert "net_pnl" not in case
