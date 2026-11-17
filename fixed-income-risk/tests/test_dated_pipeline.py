"""Independent date entry, monetary identities and canonical section isolation."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bank_risk.config import load_config, load_dated_config, validate_dated_config
from bank_risk.dated_pipeline import analyze_dated, analyze_treasury_dated
from bank_risk.pipeline import analyze, write_dated_report, write_report, write_research_report

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_dated_config(ROOT / "configs/dated_bonds.json")


def test_prices_accrual_entitlements_and_pv_times_are_distinct(config):
    report = analyze_dated(config)
    assert report["status"] == "calculated"
    assert report["settlement_date"] == "2026-11-16"
    totals = report["totals"]
    assert totals["dirty_value"] == pytest.approx(totals["clean_value"] + totals["accrued_interest"])
    assert totals["valuation_pv"] == pytest.approx(
        totals["dirty_value"] * report["settlement_discount_factor"])
    assert totals["valuation_pv"] < totals["dirty_value"]
    for item in report["positions"]:
        assert item["dirty_price"] == pytest.approx(item["clean_price"] + item["accrued_per_100"])
        assert item["dirty_value"] == pytest.approx(item["dirty_price"] * item["notional"] / 100)
        assert sum(cf["settlement_pv"] for cf in item["cashflows"]) == pytest.approx(item["dirty_value"])
        assert all(cf["included"] == (cf["payment_date"] > report["settlement_date"])
                   for cf in item["cashflows"])
    coupon = next(cf for cf in report["positions"][0]["cashflows"]
                  if cf["accrual_end"] == "2026-11-15")
    assert coupon["payment_date"] == report["settlement_date"]
    assert not coupon["included"]
    assert report["positions"][0]["accrued_interest"] > 0  # new contractual period


def test_fixed_date_curve_risk_matches_reruns_and_snapshot_is_detached(config):
    report = analyze_dated(config)
    down, up = copy.deepcopy(config), copy.deepcopy(config)
    down["curve"]["rates"] = [v - 0.0001 for v in config["curve"]["rates"]]
    up["curve"]["rates"] = [v + 0.0001 for v in config["curve"]["rates"]]
    lower, higher = analyze_dated(down), analyze_dated(up)
    assert report["totals"]["dv01"] == pytest.approx(
        (lower["totals"]["dirty_value"] - higher["totals"]["dirty_value"]) / 2, abs=1e-6)
    assert lower["totals"]["accrued_interest"] == higher["totals"]["accrued_interest"]
    assert report["scenarios"][0]["settlement_pnl"] < 0 < report["scenarios"][1]["settlement_pnl"]
    config["bonds"][0]["notional"] *= 2
    config["curve"]["rates"][0] = 100
    assert report["config"]["bonds"][0]["notional"] == 1_000_000
    assert report["config"]["curve"]["rates"][0] != 100


@pytest.mark.parametrize("field,value", [("settlement_days", True), ("settlement_days", 6),
                                         ("currency", "CNY"), ("trade_date", "2026-11-14")])
def test_invalid_dated_inputs_rejected(config, field, value):
    config[field] = value
    with pytest.raises(ValueError):
        validate_dated_config(config)


def test_source_date_and_short_end_never_silently_substituted(config):
    config["curve"]["source"] = "gsw"
    with pytest.raises(ValueError, match="short end"):
        analyze_dated(config)
    config["curve"]["source"] = "provided"
    config["curve"]["reference_date"] = "2026-11-12"
    with pytest.raises(ValueError, match="reference_date"):
        analyze_dated(config)
    config["curve"]["reference_date"] = config["trade_date"]
    config["curve"]["tenors"] = [1, 10]
    config["curve"]["rates"] = [0.04, 0.04]
    with pytest.raises(ValueError):
        analyze_dated(config)


def test_all_three_writers_preserve_independent_sections(config, tmp_path):
    path = tmp_path / "analysis.json"
    snapshot = analyze(load_config(ROOT / "configs/demo.json"))
    write_report(snapshot, path)
    study = {"study_id": "fixture", "protocol_sha256": "fixed"}
    write_research_report(study, {"case": "fixture"}, path, {})
    dated = analyze_dated(config)
    write_dated_report(dated, path)
    write_report(snapshot, path)
    write_research_report(study, {"case": "fixture"}, path, {})
    result = json.loads(path.read_text())
    assert result["dated_bonds"] == dated
    assert result["historical_study"] == study
    assert result["portfolio"] == snapshot["portfolio"]
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_dated_report({"value": float("nan")}, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_dated_cli_entry_and_failure_preserve_report(config, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "analysis.json"
    command = [sys.executable, "-m", "bank_risk.cli", "dated", "--config", str(path),
               "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["dated_bonds"]["status"] == "calculated"
    before = output.read_bytes()
    config["trade_date"] = "2026-11-14"
    path.write_text(json.dumps(config))
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2
    assert "Traceback" not in result.stderr
    assert output.read_bytes() == before


def test_market_cli_exact_date_and_source_survive_to_canonical_report(config, tmp_path):
    from bank_risk.treasury import PAR_NODES

    xml = tmp_path / "par.xml"
    fields = ''.join(f'<d:{column}>4.0</d:{column}>' for column, _ in PAR_NODES)
    xml.write_text(
        '<feed xmlns="http://www.w3.org/2005/Atom" '
        'xmlns:d="http://schemas.microsoft.com/ado/2007/08/dataservices" '
        'xmlns:m="http://schemas.microsoft.com/ado/2007/08/dataservices/metadata">'
        '<entry><content><m:properties><d:NEW_DATE>2026-11-12T00:00:00</d:NEW_DATE>'
        f'{fields}</m:properties></content></entry></feed>')
    report = analyze_treasury_dated(config, "2026-11-12", xml)
    assert report["provenance"]["source"] == "treasury_par_bootstrap"
    assert report["provenance"]["observation_date"] == report["trade_date"] == "2026-11-12"
    assert report["config"]["curve"]["reference_date"] == "2026-11-12"
    assert report["config"]["curve"]["rates"] != config["curve"]["rates"]
    assert config["trade_date"] == "2026-11-13"  # caller input detached
    assert report["provenance"]["calibration"]["max_quote_error_bps"] <= 1e-6
    output = tmp_path / "analysis.json"
    command = [sys.executable, "-m", "bank_risk.cli", "dated", "--config",
               str(ROOT / "configs/dated_bonds.json"), "--source", "treasury",
               "--treasury-path", str(xml), "--output", str(output)]
    result = subprocess.run(command + ["--date", "2026-11-12"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["dated_bonds"] == report
    before = output.read_bytes()
    for suffix in ([], ["--date", "2026-11-13"]):
        result = subprocess.run(command + suffix, capture_output=True, text=True)
        assert result.returncode == 2 and "Traceback" not in result.stderr
        assert output.read_bytes() == before
    result = subprocess.run(command + ["--date", "2026-11-12", "--quote-risk"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    combined = json.loads(output.read_text())["dated_bonds"]
    assert combined["quote_analysis"]["status"] == "calculated"
    assert combined["quote_analysis"]["diagnostics_passed"]
    assert {k: v for k, v in combined.items() if k != "quote_analysis"} == report


def test_quote_option_requires_market_source_and_preserves_output(tmp_path):
    output = tmp_path / "analysis.json"
    output.write_text('{"existing":true}')
    command = [sys.executable, "-m", "bank_risk.cli", "dated", "--config",
               str(ROOT / "configs/dated_bonds.json"), "--quote-risk", "--output", str(output)]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2 and "requires --source treasury" in result.stderr
    assert output.read_text() == '{"existing":true}'


def test_old_config_without_hedges_still_prices_the_same_assets(config):
    complete = analyze_dated(config)
    del config["hedge_bonds"], config["hedging"]
    report = analyze_dated(config)
    assert "hedging" not in report
    assert report["positions"] == complete["positions"]
    assert report["totals"] == complete["totals"]
    assert all("hedge_results" not in item for item in report["scenarios"])


@pytest.mark.parametrize("field", ["hedge_bonds", "hedging"])
def test_hedging_config_requires_both_fields(config, field):
    del config[field]
    with pytest.raises(ValueError, match="expected exactly"):
        analyze_dated(config)


@pytest.mark.parametrize("field,value", [
    ("name", "Semiannual-Nov-2029"), ("notional", 500_000),
    ("maturity_date", "2026-11-15"), ("coupon_rate", -0.01),
])
def test_invalid_hedge_contracts_are_rejected(config, field, value):
    config["hedge_bonds"][0][field] = value
    with pytest.raises(ValueError):
        analyze_dated(config)


def test_hedge_adjusted_payment_also_requires_curve_coverage(config):
    config["curve"]["tenors"][-1] = 6.0  # assets covered, 2033 hedge not covered
    config["curve"]["tenors"][-2] = 5.5
    with pytest.raises(ValueError, match="extrapolat"):
        analyze_dated(config)


def test_replicated_dated_contract_removes_all_four_full_repricing_risks(config):
    config["bonds"] = [config["bonds"][1]]  # EOM, 1.5 million face
    config["hedge_bonds"] = [{**config["bonds"][0], "name": "copy", "notional": 1_000_000}]
    config["hedging"].update(gross_limit=5., per_instrument_limit=3., cost_bps=0., ridge=0.)
    report = analyze_dated(config)
    assert len(report["scenarios"]) == 4
    assert list(report["hedging"]["methods"]) == ["none", "parallel", "key_rate"]
    for method in ("parallel", "key_rate"):
        result = report["hedging"]["methods"][method]
        assert result["weights"] == pytest.approx([-1.5], abs=1e-6)
        assert result["residual_dv01"] == pytest.approx(0, abs=1e-4)
        np.testing.assert_allclose(result["residual_key_rate_dv01"], 0, atol=1e-4)
        for scenario in report["scenarios"]:
            assert scenario["hedge_results"][method]["gross_pnl"] == pytest.approx(0, abs=.02)
            assert scenario["hedge_results"][method]["net_pnl"] == pytest.approx(0, abs=.02)


def test_settlement_cash_cost_constraints_and_full_repricing_identities(config):
    config["hedging"].update(gross_limit=.7, per_instrument_limit=.4, cost_bps=17.)
    report = analyze_dated(config)
    hedge_report = report["hedging"]
    unit_values = np.array([item["dirty_value"] for item in hedge_report["unit_positions"]])
    for method, result in hedge_report["methods"].items():
        weights = np.array(result["weights"])
        assert np.abs(weights).sum() <= .7 + 1e-6
        assert np.abs(weights).max() <= .4 + 1e-6
        assert result["cost"] == pytest.approx(np.abs(weights).sum() * 1_000_000 * .0017)
        assert unit_values @ weights + result["cash_position"] + result["cost"] == pytest.approx(
            0, abs=1e-8)
        parallel = report["totals"]["dv01"] + np.array([
            item["dv01"] for item in hedge_report["unit_positions"]]) @ weights
        assert result["residual_dv01"] == pytest.approx(parallel, abs=1e-8)
    for scenario in report["scenarios"]:
        shifted = copy.deepcopy(config)
        shifted["curve"]["rates"] = (
            np.array(config["curve"]["rates"]) + np.array(scenario["shock_bps"]) * 1e-4).tolist()
        rerun = analyze_dated(shifted)
        # Use original fixed weights, never the rerun optimizer's new positions.
        unit_delta = np.array([item["dirty_value"]
                               for item in rerun["hedging"]["unit_positions"]]) - unit_values
        for method, result in hedge_report["methods"].items():
            pnl = scenario["hedge_results"][method]
            expected = rerun["totals"]["dirty_value"] - report["totals"]["dirty_value"]
            expected += unit_delta @ result["weights"]
            assert pnl["gross_pnl"] == pytest.approx(expected, rel=1e-12, abs=1e-8)
            assert pnl["net_pnl"] == pytest.approx(expected - result["cost"], rel=1e-12, abs=1e-8)


def test_zero_dated_budget_has_no_positions_or_cost(config):
    config["hedging"]["gross_limit"] = 0
    report = analyze_dated(config)
    for result in report["hedging"]["methods"].values():
        assert result["weights"] == [0., 0., 0.]
        assert result["cost"] == result["cash_position"] == 0
    for scenario in report["scenarios"]:
        assert all(item["net_pnl"] == scenario["settlement_pnl"]
                   for item in scenario["hedge_results"].values())
