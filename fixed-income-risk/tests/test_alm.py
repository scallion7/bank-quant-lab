import copy
import json
import math
from datetime import date
from pathlib import Path

import pytest

from bank_risk.alm import ALMContract, analyze_alm, contract_schedule, project_contract
from bank_risk.core import ZeroCurve
from bank_risk.dated import DateCurve


def book():
    return {
        "book_name": "analytic bank", "currency": "USD", "as_of": "2026-11-16",
        "curve": {"source": "synthetic", "description": "flat zero for analytical checks",
                  "tenors": [1 / 365, 10.0], "rates": [0, 0]},
        "contracts": [{"name": "loan", "side": "asset", "notional": 1000,
                       "start_date": "2026-11-16", "maturity_date": "2027-11-16",
                       "payment_months": 12, "principal_profile": "bullet",
                       "rate_type": "fixed", "fixed_rate": .05}],
    }


def floating_book():
    config = book()
    config["curve"]["rates"] = [.04, .04]
    config["contracts"][0].update(maturity_date="2028-11-16", payment_months=3,
                                  rate_type="floating", spread=.01,
                                  historical_fixings={"2026-11-16": .03})
    del config["contracts"][0]["fixed_rate"]
    return config


def test_fixed_bullet_price_and_nii_have_analytic_values():
    config = book()
    config["curve"]["rates"] = [.04, .04]
    result = analyze_alm(config)
    assert result["base"]["asset_pv"] == pytest.approx(1050 * math.exp(-.04))
    assert result["base"]["nii_12m"] == 50
    assert result["base"]["eve"] == result["base"]["asset_pv"]
    assert result["nii_horizon_end"] == "2027-11-16"
    assert all(row["delta_nii"] == 0 for row in result["scenarios"])


@pytest.mark.parametrize("floating", [False, True])
def test_matched_assets_and_liabilities_cancel_under_every_scenario_and_gap(floating):
    config = floating_book() if floating else book()
    liability = copy.deepcopy(config["contracts"][0])
    liability.update(name="matched deposit", side="liability")
    config["contracts"].append(liability)
    result = analyze_alm(config)
    for row in [result["base"], *result["scenarios"]]:
        assert row["eve"] == 0
        assert row["nii_12m"] == 0
    for row in result["repricing_gap"] + result["maturity_gap"]:
        assert row["gap"] == row["cumulative_gap"] == 0


def test_funding_mismatch_has_opposite_eve_and_nii_implications_without_forced_signs():
    config = book()
    config["curve"]["rates"] = [.04, .04]
    config["contracts"][0].update(notional=1_000_000, maturity_date="2031-11-16", fixed_rate=.04)
    config["contracts"].append({
        "name": "funding", "side": "liability", "notional": 1_000_000,
        "start_date": "2026-11-16", "maturity_date": "2027-11-16", "payment_months": 3,
        "principal_profile": "bullet", "rate_type": "floating", "spread": 0,
        "historical_fixings": {"2026-11-16": .03},
    })
    result = analyze_alm(config)
    up = next(row for row in result["scenarios"] if row["name"] == "parallel_up_100bp")
    assert up["delta_eve"] < 0  # Long fixed asset loses substantially more value.
    assert up["delta_nii"] < 0  # Funding resets up; asset interest remains fixed.


def test_floating_known_coupon_is_fixed_and_future_projection_matches_discount_ratio():
    as_of = date(2026, 11, 16)
    contract = ALMContract(
        "float", "asset", 1000, as_of, date(2028, 11, 16), 3, "bullet", "floating",
        spread=.01, historical_fixings={as_of: .03},
    )
    base = DateCurve(as_of, ZeroCurve((1 / 365, 10), (.04, .04)))
    stressed = DateCurve(as_of, base.zero_curve.shifted(100))
    flows, details = project_contract(contract, base, as_of)
    stress_flows, stress_details = project_contract(contract, stressed, as_of)
    assert details[0]["rate_source"] == "known_fixing"
    assert details[0]["coupon_rate"] == pytest.approx(.04)
    assert flows[0].interest_amount == stress_flows[0].interest_amount
    future = flows[1]
    fraction = (future.accrual_end - future.accrual_start).days / 365
    assert details[1]["coupon_rate"] == pytest.approx(math.expm1(.04 * fraction) / fraction + .01)
    assert stress_details[1]["coupon_rate"] > details[1]["coupon_rate"]
    assert future.interest_amount == pytest.approx(1000 * (math.expm1(.04 * fraction) + .01 * fraction))


def test_amortizing_principal_and_interest_use_declining_opening_balance():
    config = book()
    config["contracts"][0].update(notional=1200, maturity_date="2029-11-16",
                                  principal_profile="equal_principal", fixed_rate=.06)
    result = analyze_alm(config)
    flows = result["contracts"][0]["remaining_cashflows"]
    assert [row["opening_principal"] for row in flows] == [1200, 800, 400]
    assert [row["principal_amount"] for row in flows] == [400, 400, 400]
    assert sum(row["principal_amount"] for row in flows) == 1200
    assert result["base"]["nii_12m"] == 72
    assert flows[1]["interest_amount"] == pytest.approx(800 * .06 * 366 / 365)
    assert sum(row["assets"] for row in result["maturity_gap"]) == 1200


def test_partial_accrual_nii_differs_from_cash_interest_received():
    config = book()
    config["contracts"][0].update(start_date="2026-05-15", maturity_date="2027-05-15", fixed_rate=.1)
    result = analyze_alm(config)
    expected_days = (date(2027, 5, 15) - date(2026, 11, 16)).days
    assert result["base"]["nii_12m"] == pytest.approx(1000 * .1 * expected_days / 365)
    # Payment includes pre-as_of accrual; it cannot all be called next year's NII.
    assert result["contracts"][0]["remaining_cashflows"][0]["interest_amount"] == 100
    assert result["base"]["nii_12m"] < 100
    assert result["contracts"][0]["remaining_cashflows"][0]["payment_date"] == "2027-05-17"


def test_nii_stops_at_window_cutoff_even_if_payment_occurs_later():
    config = book()
    config["contracts"][0].update(start_date="2026-05-15", maturity_date="2028-05-15", fixed_rate=.05)
    result = analyze_alm(config)
    assert result["base"]["nii_12m"] == pytest.approx(50)
    assert len(result["contracts"][0]["remaining_cashflows"]) == 2


def test_float_maturity_and_repricing_ladders_use_different_dates():
    result = analyze_alm(floating_book())
    assert result["repricing_gap"][0]["assets"] == 1000  # Next reset in three months.
    assert result["maturity_gap"][2]["assets"] == 1000  # Principal in two years.
    assert sum(row["assets"] for row in result["repricing_gap"]) == 1000
    assert sum(row["assets"] for row in result["maturity_gap"]) == 1000


def test_current_period_amortization_is_repaid_before_remaining_principal_resets():
    config = floating_book()
    config["as_of"] = "2027-01-15"
    config["contracts"][0].update(principal_profile="equal_principal")
    result = analyze_alm(config)
    assert sum(row["assets"] for row in result["repricing_gap"]) == 1000
    assert result["repricing_gap"][0]["assets"] == 1000


def test_delayed_current_installment_does_not_reprice_at_next_period_start():
    config = floating_book()
    config["as_of"] = "2026-08-28"
    config["contracts"][0].update(start_date="2026-08-28", maturity_date="2027-08-28",
                                  principal_profile="equal_principal",
                                  historical_fixings={"2026-08-28": .03})
    result = analyze_alm(config)
    # Next reset is Saturday Nov 28, exactly the first bucket boundary. The
    # first installment stops accruing that day and pays Monday Nov 30; only
    # the other three installments reprice on Nov 28.
    assert result["repricing_gap"][0]["assets"] == 750
    assert result["repricing_gap"][1]["assets"] == 250
    assert result["maturity_gap"][0]["assets"] == 0


def test_matured_book_does_not_roll_over_or_require_irrelevant_fixings():
    config = floating_book()
    config["as_of"] = "2028-11-17"
    config["contracts"][0]["historical_fixings"] = {}
    result = analyze_alm(config)
    assert result["contracts"][0]["remaining_cashflows"] == []
    assert result["base"]["eve"] == result["base"]["nii_12m"] == 0
    assert all(row["gap"] == 0 for row in result["maturity_gap"])


def test_end_of_month_schedule_and_leap_horizon_are_explicit():
    contract = ALMContract("eom", "asset", 1000, date(2024, 2, 29), date(2025, 2, 28),
                           3, "bullet", "fixed", fixed_rate=.03, end_of_month=True)
    assert contract_schedule(contract) == (date(2024, 2, 29), date(2024, 5, 31),
                                           date(2024, 8, 31), date(2024, 11, 30), date(2025, 2, 28))
    config = book()
    config["as_of"] = "2024-02-29"
    config["contracts"][0].update(start_date="2024-02-29", maturity_date="2025-02-28", end_of_month=True)
    result = analyze_alm(config)
    assert result["nii_horizon_end"] == "2025-02-28"
    assert result["base"]["nii_12m"] == 50


def test_canonical_four_pool_book_is_finite_and_does_not_mutate_inputs():
    path = Path(__file__).parents[2] / "asset-liability/configs/book.json"
    config = json.loads(path.read_text())
    before = copy.deepcopy(config)
    result = analyze_alm(config)
    assert config == before
    json.dumps(result, allow_nan=False)
    assert len(result["contracts"]) == len(result["scenarios"]) == 4
    assert {row["rate_type"] for row in result["contracts"]} == {"fixed", "floating"}
    assert {row["principal_profile"] for row in result["contracts"]} == {"bullet", "equal_principal"}
    for measures in (result["base"], *result["scenarios"]):
        assert measures["eve"] == pytest.approx(measures["asset_pv"] - measures["liability_pv"])
        assert measures["nii_12m"] == pytest.approx(measures["interest_income_12m"] - measures["interest_expense_12m"])


@pytest.mark.parametrize("mutation", [
    lambda c: c.update(as_of="2026-11-15"),
    lambda c: c.update(currency="EUR"),
    lambda c: c["curve"].update(source="market"),
    lambda c: c["curve"].update(rates=[True, .03]),
    lambda c: c["curve"].update(rates=[float("nan"), .03]),
    lambda c: c["curve"].update(tenors=[1 / 365, .5]),
    lambda c: c["contracts"].append(c["contracts"][0]),
    lambda c: c["contracts"][0].update(notional=0),
    lambda c: c["contracts"][0].update(notional=float("inf")),
    lambda c: c["contracts"][0].update(payment_months=True),
    lambda c: c["contracts"][0].update(payment_months=5),
    lambda c: c["contracts"][0].update(principal_profile="annuity"),
    lambda c: c["contracts"][0].update(side="short"),
    lambda c: c["contracts"][0].update(fixed_rate=float("nan")),
    lambda c: c["contracts"][0].update(start_date="2026-11-15"),
    lambda c: c["contracts"][0].update(start_date="2027-11-16", maturity_date="2028-11-16"),
    lambda c: c["contracts"][0].update(historical_fixings={"2026-11-16": .02}),
])
def test_invalid_alm_input_fails(mutation):
    config = book()
    mutation(config)
    with pytest.raises(ValueError):
        analyze_alm(config)


@pytest.mark.parametrize("fixings", [
    {}, {"2026-11-15": .03}, {"2027-02-16": .03},
    {"2026-11-16": float("nan")}, {"2026-11-16": True},
])
def test_missing_future_off_schedule_or_nonfinite_known_fixings_fail(fixings):
    config = floating_book()
    config["contracts"][0]["historical_fixings"] = fixings
    with pytest.raises(ValueError):
        analyze_alm(config)
