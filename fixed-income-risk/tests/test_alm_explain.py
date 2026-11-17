"""Reconciliation and scenario identity, independent of aggregate implementation."""

import copy
import json
from pathlib import Path

import pytest

from bank_risk.alm import analyze_alm


def config():
    return json.loads((Path(__file__).parents[2] / "asset-liability/configs/book.json").read_text())


def test_monthly_and_contract_stresses_reconcile_and_do_not_mutate():
    book = config()
    before = copy.deepcopy(book)
    result = analyze_alm(book)
    assert book == before
    assert result["schema_version"] == 2
    for key, total in (("nii", "nii_12m"), ("interest_income", "interest_income_12m"),
                       ("interest_expense", "interest_expense_12m")):
        assert sum(m[key] for m in result["monthly"]) == pytest.approx(result["base"][total])
    for stress in result["scenarios"]:
        for key in ("delta_eve", "delta_nii"):
            assert sum(c[key] for c in stress["contributions"]) == pytest.approx(stress[key], abs=1e-6)
        assert sum(m["delta_nii"] for m in stress["monthly"]) == pytest.approx(stress["delta_nii"], abs=1e-6)
        for row in stress["contributions"]:
            if row["name"] in ("Fixed-loan-pool", "Fixed-term-deposits"):
                assert row["delta_nii"] == 0
    amortizing = result["contracts"][1]
    assert amortizing["notional"] == 3_000_000
    assert amortizing["accruing_principal"] == amortizing["remaining_principal"] == 2_750_000
    assert amortizing["pending_principal"] == 0


def test_fixed_shock_anchors_survive_irrelevant_far_node():
    book = config()
    original = analyze_alm(book)
    book["curve"]["tenors"].append(20)
    book["curve"]["rates"].append(book["curve"]["rates"][-1])
    extended = analyze_alm(book)
    assert original["base"] == extended["base"]
    for a, b in zip(original["scenarios"], extended["scenarios"], strict=True):
        assert a["shock_bps"] == b["shock_bps"][:-1]
        assert a["delta_eve"] == b["delta_eve"]
        assert a["delta_nii"] == b["delta_nii"]


def test_custom_shock_breakpoints_do_not_depend_on_native_curve_grid():
    book = config()
    book["curve"].update(tenors=[1/365, 10], rates=[.02, .02])
    book["scenarios"] = [{"name": "triangle", "tenors": [1/365, 1, 3, 10],
                           "shocks_bps": [0, 100, -50, 0]}]
    sparse = analyze_alm(book)
    book["curve"].update(tenors=[1/365, 1, 3, 10], rates=[.02]*4)
    dense = analyze_alm(book)
    assert sparse["scenarios"][0]["delta_eve"] == pytest.approx(dense["scenarios"][0]["delta_eve"], abs=1e-7)
    assert sparse["scenarios"][0]["delta_nii"] == pytest.approx(dense["scenarios"][0]["delta_nii"], abs=1e-7)


def test_legacy_rule_and_custom_shocks_are_explicit():
    book = config()
    book.pop("scenario_set")
    assert analyze_alm(book)["scenarios"][2]["family"] == "legacy_v1"
    book["scenarios"] = [{"name": "no_move", "tenors": [0, 30], "shocks_bps": [0, 0]}]
    result = analyze_alm(book)
    assert result["scenarios"][0]["delta_eve"] == 0
    assert result["scenarios"][0]["delta_nii"] == 0
    book["scenarios"][0]["tenors"] = [1, 1]
    with pytest.raises(ValueError, match="increasing"):
        analyze_alm(book)


def test_custom_scenarios_target_curves_independently():
    book = config()
    book["scenarios"] = [{"name": target, "target": target, "tenors": [0, 10],
                           "shocks_bps": [100, 100]}
                          for target in ("discount", "projection", "joint")]
    discount, projection, joint = analyze_alm(book)["scenarios"]
    assert discount["target"] == "discount"
    assert discount["delta_nii"] == 0
    assert discount["delta_eve"] != 0
    assert projection["delta_nii"] != 0
    assert projection["delta_nii"] == joint["delta_nii"]
    for row in projection["contributions"]:
        if row["name"] in ("Fixed-loan-pool", "Fixed-term-deposits"):
            assert row["delta_eve"] == 0
    book["scenarios"][0]["target"] = "invalid"
    with pytest.raises(ValueError, match="target"):
        analyze_alm(book)


def test_monthly_windows_do_not_drift_after_february():
    book = config()
    book["as_of"] = "2024-01-31"
    book["contracts"] = [{"name": "leap", "side": "asset", "notional": 1000,
                           "start_date": "2024-01-31", "maturity_date": "2025-01-31",
                           "payment_months": 12, "rate_type": "fixed", "fixed_rate": .05,
                           "principal_profile": "bullet", "end_of_month": True}]
    result = analyze_alm(book)
    assert result["monthly"][0]["end"] == "2024-02-29"
    assert result["monthly"][1]["end"] == "2024-03-31"
    assert result["monthly"][-1]["end"] == "2025-01-31"
    assert sum(m["nii"] for m in result["monthly"]) == pytest.approx(50 * 366 / 365)
