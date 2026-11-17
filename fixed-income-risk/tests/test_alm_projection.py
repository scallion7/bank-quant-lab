"""Cross-module accounting checks for term, behavioural and renewal projections."""

import copy
import json
import math
from datetime import date
from pathlib import Path

import pytest

from bank_risk.alm import (
    ALMContract,
    _curve_input,
    _flows_from_rows,
    _inputs,
    analyze_alm,
    project_contract,
)
from bank_risk.cashflows import value_cashflows
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve


def offline_cny():
    path = Path(__file__).parents[2] / "asset-liability/configs/cny_book.json"
    config = json.loads(path.read_text())
    for field in ("market_data", "risk", "hedging", "behavior_sensitivity"):
        config.pop(field, None)
    return config


@pytest.fixture(scope="module")
def cny_result():
    return analyze_alm(offline_cny())


def small_book(contract=None, *, as_of="2026-11-16"):
    config = {
        "book_name": "projection accounting", "currency": "CNY", "as_of": as_of,
        "scenario_set": "model_v2",
        "curve": {"source": "synthetic", "description": "Flat synthetic curve for exact checks",
                  "tenors": [1 / 365, 10.], "rates": [.02, .02]},
        "contracts": [contract] if contract else [],
    }
    return config


def fixed_term(**changes):
    return {
        "name": "fixed", "side": "asset", "notional": 1000,
        "start_date": "2026-05-16", "maturity_date": "2027-05-16",
        "payment_months": 3, "principal_profile": "bullet", "rate_type": "fixed",
        "fixed_rate": .04, "calendar": "CN_IB", "day_count": "ACT/365F", **changes,
    }


def constant(config, *, spread=0.):
    config["balance_sheet"] = {
        "mode": "constant", "borrowing_rate": .025, "lending_rate": .01,
        "renewal_spreads": {row["name"]: spread for row in config["contracts"]
                            if row["rate_type"] == "fixed"},
    }
    return config


def test_constant_balance_changes_operating_nii_but_never_existing_book_eve(cny_result):
    config = offline_cny()
    before = copy.deepcopy(config)
    config.pop("balance_sheet")
    runoff = analyze_alm(config)
    assert offline_cny() == before
    assert cny_result["base"] == runoff["base"]
    assert cny_result["contracts"] == runoff["contracts"]
    assert "operating" not in runoff
    assert cny_result["operating"]["nii_12m"] != cny_result["base"]["nii_12m"]
    for with_replacement, without in zip(cny_result["scenarios"], runoff["scenarios"], strict=True):
        assert with_replacement["eve"] == without["eve"]
        assert with_replacement["delta_eve"] == without["delta_eve"]
        assert with_replacement["nii_12m"] == without["nii_12m"]


def test_all_monthly_and_contract_contributions_reconcile_to_book(cny_result):
    result = cny_result
    for total_field, monthly_field in (("interest_income_12m", "interest_income"),
                                      ("interest_expense_12m", "interest_expense"),
                                      ("nii_12m", "nii")):
        assert sum(row[monthly_field] for row in result["monthly"]) == pytest.approx(result["base"][total_field])
    assert sum(row["nii"] for row in result["operating"]["monthly"]) == pytest.approx(result["operating"]["nii_12m"])
    assert result["operating"]["max_balance_residual"] < 1e-6
    assert all(row["closing_principal"] == pytest.approx(row["opening_principal"])
               for row in result["operating"]["balance_ledger"])
    for scenario in result["scenarios"]:
        assert sum(row["delta_eve"] for row in scenario["contributions"]) == pytest.approx(scenario["delta_eve"], abs=1e-8)
        assert sum(row["delta_nii"] for row in scenario["contributions"]) == pytest.approx(scenario["delta_nii"], abs=1e-8)
        assert sum(row["delta_nii"] for row in scenario["monthly"]) == pytest.approx(scenario["delta_nii"], abs=1e-8)
        assert sum(row["nii"] for row in scenario["operating_monthly"]) == pytest.approx(scenario["operating_nii_12m"])
        assert scenario["operating_nii_12m"] - result["operating"]["nii_12m"] == pytest.approx(scenario["delta_operating_nii"])


def test_nmd_principal_and_both_gap_ladders_account_for_same_balance(cny_result):
    result = cny_result
    deposits = [row for row in result["contracts"] if row["rate_type"] == "administered"]
    assert deposits
    for row in deposits:
        assert sum(flow["principal_amount"] for flow in row["remaining_cashflows"]) == pytest.approx(row["notional"])
        assert row["remaining_cashflows"][-1]["closing_principal"] == 0
        assert row["accruing_principal"] == row["remaining_principal"] == row["notional"]
    for side, field in (("asset", "assets"), ("liability", "liabilities")):
        remaining = sum(row["remaining_principal"] for row in result["contracts"] if row["side"] == side)
        for ladder in (result["maturity_gap"], result["repricing_gap"]):
            assert sum(row[field] for row in ladder) == pytest.approx(remaining)


def test_fixed_and_dynamic_risk_deltas_use_their_own_base():
    config = offline_cny()
    config["contracts"] = []
    config.pop("balance_sheet")
    config.pop("index_paths")
    config["non_maturity_deposits"][0].update(terminal_months=12, runoff_sensitivity_per_100bp=.2)
    config["risk"] = {"key_tenors": [.25, 1.], "behavior_modes": ["fixed", "dynamic"]}
    result = analyze_alm(config)
    modes = result["risk"]["behavior_modes"]
    assert modes["fixed"]["base"]["eve"] != modes["dynamic"]["base"]["eve"]
    for mode in ("fixed", "dynamic"):
        direct = copy.deepcopy(config)
        direct.pop("risk")
        direct["behavior_mode"] = mode
        base = analyze_alm(direct)["base"]
        assert modes[mode]["base"]["eve"] == pytest.approx(base["eve"])
        for scenario in modes[mode]["scenarios"]:
            assert scenario["eve"] - base["eve"] == pytest.approx(scenario["delta_eve"])
            assert scenario["nii_12m"] - base["nii_12m"] == pytest.approx(scenario["delta_nii"])


def test_lpr_known_fixing_survives_curve_and_future_index_path_shocks():
    config = offline_cny()
    contracts, curve, _ = _inputs(config)
    shifted = DateCurve(curve.reference_date, curve.zero_curve.shifted(500))
    paths = copy.deepcopy(config["index_paths"])
    for rows in paths.values():
        for row in rows:
            row["rate"] += .05
    contract = next(item for item in contracts if item.index == "LPR1Y")
    _, base = project_contract(contract, curve, curve.reference_date, index_paths=config["index_paths"])
    _, stress = project_contract(contract, shifted, curve.reference_date, index_paths=paths)
    known, future = 0, 0
    for original, shocked in zip(base, stress, strict=True):
        if original["rate_source"] == "known_fixing":
            known += 1
            assert shocked["coupon_rate"] == original["coupon_rate"]
            assert shocked["interest_amount"] == original["interest_amount"]
        else:
            future += 1
            assert shocked["coupon_rate"] == pytest.approx(original["coupon_rate"] + .05)
    assert known and future


def test_full_prepayment_follows_scheduled_amortization_without_losing_principal():
    contract = ALMContract("early", "asset", 1000, date(2026, 11, 16), date(2027, 11, 16),
                           3, "equal_principal", "fixed", fixed_rate=.04,
                           annual_prepayment=1, calendar="CN_IB")
    curve = DateCurve(contract.start_date, ZeroCurve((1 / 365, 10), (.02, .02)))
    flows, rows = project_contract(contract, curve, contract.start_date)
    assert len(flows) == 1
    assert rows[0]["scheduled_principal"] == 250
    assert rows[0]["early_principal"] == 750
    assert flows[0].principal_amount == 1000
    assert flows[0].interest_amount == pytest.approx(1000 * .04 * 92 / 365)


def test_prepayment_starts_at_asof_instead_of_rewriting_historical_balances():
    contract = ALMContract("early", "asset", 1000, date(2026, 8, 16), date(2027, 8, 16),
                           3, "bullet", "fixed", fixed_rate=.04, annual_prepayment=.36)
    as_of = date(2026, 9, 16)
    curve = DateCurve(as_of, ZeroCurve((1 / 365, 10), (.02, .02)))
    flows, rows = project_contract(contract, curve, as_of)
    future_days = (date(2026, 11, 16) - as_of).days
    assert rows[0]["opening_principal"] == 1000
    assert rows[0]["early_principal"] == pytest.approx(1000 * (1 - .64 ** (future_days / 365)))
    assert sum(row.principal_amount for row in flows) == pytest.approx(1000)


def test_full_early_deposit_withdrawal_uses_withdrawal_interest_rate():
    contract = ALMContract("early", "liability", 1000, date(2026, 11, 16), date(2027, 11, 16),
                           3, "bullet", "fixed", fixed_rate=.04, annual_withdrawal=1,
                           withdrawal_interest_rate=.003)
    curve = DateCurve(contract.start_date, ZeroCurve((1 / 365, 10), (.02, .02)))
    flows, rows = project_contract(contract, curve, contract.start_date)
    assert len(flows) == 1
    assert rows[0]["early_principal"] == 1000
    assert flows[0].interest_amount == pytest.approx(1000 * .003 * 92 / 365)
    assert flows[0].principal_amount == 1000


def test_pending_matured_principal_remains_in_eve_but_never_rolls_over():
    # Thanksgiving is a US holiday and a Chinese business day. Explicitly use
    # the US payment calendar so a valid CNY observation can see a receivable.
    config = constant(small_book(fixed_term(
        start_date="2025-11-26", maturity_date="2026-11-26", calendar="US_FED",
    ), as_of="2026-11-26"))
    result = analyze_alm(config)
    row = result["contracts"][0]
    assert row["pending_principal"] == 1000
    assert row["accruing_principal"] == 0
    assert row["remaining_cashflows"][-1]["payment_date"] == "2026-11-27"
    assert result["base"]["eve"] > 1000
    assert result["base"]["nii_12m"] == result["operating"]["nii_12m"] == 0
    assert result["operating"]["renewal_events"] == []


@pytest.mark.parametrize("profile,prepayment,side,withdrawal", [
    ("bullet", 0., "asset", 0.),
    ("equal_principal", .15, "asset", 0.),
    ("bullet", 0., "liability", .12),
])
def test_fixed_replacement_par_is_relative_to_issue_date_and_actual_cashflows(
    profile, prepayment, side, withdrawal,
):
    contract = fixed_term(principal_profile=profile, side=side,
                          annual_prepayment=prepayment, annual_withdrawal=withdrawal)
    if side == "liability":
        contract["withdrawal_interest_rate"] = .003
    config = constant(small_book(contract), spread=0.)
    result = analyze_alm(config)
    as_of = date.fromisoformat(config["as_of"])
    curve = _curve_input(config["curve"], as_of)
    assert result["operating"]["renewal_events"]
    for event in result["operating"]["renewal_events"]:
        rows = [row for row in result["operating"]["new_cashflows"]
                if row["issue_date"] == event["start_date"] and row["product"] == event["product"]]
        pv = value_cashflows(_flows_from_rows(rows), curve, as_of)
        issue = date.fromisoformat(event["start_date"])
        assert pv / curve.discount_date(issue) == pytest.approx(event["principal_replaced"], abs=1e-8)


def test_eom_renewal_preserves_calendar_grid_and_leap_year_nii_window():
    config = constant(small_book(fixed_term(
        start_date="2023-03-31", maturity_date="2024-03-31", end_of_month=True,
    ), as_of="2024-02-29"))
    result = analyze_alm(config)
    assert result["nii_horizon_end"] == "2025-02-28"
    flows = result["operating"]["new_cashflows"]
    assert {row["accrual_end"] for row in flows} == {"2024-06-30", "2024-09-30", "2024-12-31", "2025-03-31"}
    assert result["operating"]["monthly"][-1]["end"] == "2025-02-28"
    assert sum(row["nii"] for row in result["operating"]["monthly"]) == pytest.approx(result["operating"]["nii_12m"])


def test_coupon_reset_frequency_is_independent_of_payment_frequency():
    config = offline_cny()
    config.pop("balance_sheet")
    result = analyze_alm(config)
    loan = next(row for row in result["contracts"] if row["index"] == "LPR1Y")
    flows = loan["remaining_cashflows"]
    assert len({row["payment_date"] for row in flows[:3]}) == 3
    assert len({row["reset_date"] for row in flows[:3]}) == 1
    assert len({row["coupon_rate"] for row in flows[:3]}) == 1


def test_new_term_fixed_rate_changes_with_stress_while_existing_fixed_rate_stays_known():
    config = constant(small_book(fixed_term()), spread=.005)
    result = analyze_alm(config)
    existing = result["contracts"][0]["interest_12m"]
    assert existing > 0
    assert all(row["delta_nii"] == pytest.approx(0) for row in result["scenarios"])
    up = next(row for row in result["scenarios"] if row["name"] == "parallel_up_100bp")
    down = next(row for row in result["scenarios"] if row["name"] == "parallel_down_100bp")
    assert up["delta_operating_nii"] > 0
    assert down["delta_operating_nii"] < 0


def test_nmd_grid_changes_only_declared_deposit_parameters_and_preserves_input():
    config = offline_cny()
    config["contracts"] = []
    config.pop("balance_sheet")
    config["behavior_sensitivity"] = [
        {"name": "no_beta", "deposit": "CNY-retail-NMD", "overrides": {"beta": 0.}},
        {"name": "instant_lag", "deposit": "CNY-retail-NMD", "overrides": {"lag_months": 0}},
    ]
    before = copy.deepcopy(config)
    result = analyze_alm(config)
    assert config == before
    for row in result["behavior_sensitivity"]:
        direct = copy.deepcopy(config)
        direct.pop("behavior_sensitivity")
        direct["non_maturity_deposits"][0].update(row["overrides"])
        expected = analyze_alm(direct)["base"]
        assert row["eve"] == pytest.approx(expected["eve"])
        assert row["nii_12m"] == pytest.approx(expected["nii_12m"])
        assert math.isfinite(row["delta_eve"])


def test_new_nmd_cohort_is_quoted_at_issue_target_without_old_lag_backlog():
    config = offline_cny()
    config["contracts"] = []
    config["balance_sheet"]["renewal_spreads"] = {}
    config["curve"]["rates"] = [.02] * len(config["curve"]["tenors"])
    spec = config["non_maturity_deposits"][0]
    spec.update(beta=.5, lag_months=6, terminal_months=12, core_runoff_annual=.2)
    result = analyze_alm(config)
    event = result["operating"]["renewal_events"][0]
    flows = [row for row in result["operating"]["new_cashflows"]
             if row["issue_date"] == event["start_date"]]
    first = flows[0]
    start = date.fromisoformat(first["accrual_start"])
    end = date.fromisoformat(first["accrual_end"])
    accrual = (end - start).days / 365
    issue_reference = math.expm1(.02 * accrual) / accrual
    expected_quote = spec["initial_rate"] + spec["beta"] * (issue_reference - spec["initial_reference_rate"])
    inferred_quote = first["interest_amount"] / event["principal_replaced"] / accrual
    assert inferred_quote == pytest.approx(expected_quote)
    assert inferred_quote > spec["initial_rate"]
    assert result["contracts"][0]["remaining_cashflows"][1]["coupon_rate"] == spec["initial_rate"]
