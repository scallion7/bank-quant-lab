"""Contract-rule cases and independent coupon/quote-risk verification."""

import copy
import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import QuantLib as ql

from bank_risk.alm_fr007 import (
    _fixing_day,
    analyze_fr007,
    calibrate_fr007,
    reset_schedule,
    standard_schedule,
    value_fr007,
)

AS_OF = date(2026, 11, 16)


def book(calibrated=False):
    config = json.loads((Path(__file__).parents[2] / "asset-liability/configs/fr007_contract.json").read_text())
    config.pop("market_data")
    config["input_label"] = "synthetic test quotes and position"
    config["fixing_source"] = "synthetic test fixing"
    if calibrated:
        config["calibration"]["par_rates"] = {"1M": .0145, "3M": .015, "1Y": .017, "2Y": .018}
    else:
        config.pop("calibration")
        config["curve"] = {"tenors": [1/365, .5, 1., 3.], "rates": [.0142, .018, .02, .022]}
    return config


def test_official_standard_schedule_rolls_month_end_and_restarts_weekly():
    # 2026-01-29 trade => Jan30 spot. May1 is a holiday; the Apr30
    # coupon stays Apr30 and Jul30 stays Jul30, preserving the spot day.
    assert standard_schedule(date(2026, 1, 29), 6) == (date(2026, 1, 30), date(2026, 4, 30), date(2026, 7, 30))
    # Month-end weekend moves back within the month, and actual accrual ends there.
    assert standard_schedule(date(2026, 7, 30), 1) == (date(2026, 7, 31), date(2026, 8, 31))
    assert reset_schedule(date(2026, 11, 17), date(2026, 12, 17)) == (
        date(2026, 11, 17), date(2026, 11, 24), date(2026, 12, 1),
        date(2026, 12, 8), date(2026, 12, 15), date(2026, 12, 17))
    assert _fixing_day(date(2026, 11, 23)) == date(2026, 11, 20)


def test_quarterly_and_monthly_cashflows_have_independent_quantlib_agreement():
    for tenor, count in ((1, 1), (3, 1), (12, 4), (24, 8)):
        config = book()
        config["contract"]["tenor_months"] = tenor
        result = analyze_fr007(config)
        assert result["reference"]["passed"]
        assert result["reference"]["npv_error"] < 1e-6
        assert len(result["base"]["cashflows"]) == count
        assert result["base"]["fixed_accrued"] == 0
        assert result["base"]["floating_accrued"] == 0
        first = result["base"]["cashflows"][0]["resets"][0]
        assert first["fixing_date"] == "2026-11-16"
        assert first["source"] == "known"
        assert first["rate"] == .0142


def test_seasoned_compound_accrual_uses_known_days_and_not_full_coupon_proration():
    config = book()
    config["as_of"] = "2026-11-27"
    config["fixings"] = {"2026-11-16": .0142, "2026-11-23": .025}
    result = analyze_fr007(config)
    # Seven days at the first known fixing, then three at the second.
    expected = 1_000_000 * ((1+.0142*7/365)*(1+.025*3/365)-1)
    assert result["base"]["floating_accrued"] == pytest.approx(expected, abs=1e-8)
    assert result["reference"]["floating_accrued_error"] < 1e-6
    assert result["base"]["fixed_accrued"] == pytest.approx(1_000_000*.018*10/365)
    full_coupon = result["base"]["cashflows"][0]["floating_amount"]
    assert abs(expected-full_coupon*10/92) > 1


def test_full_coupon_is_compound_not_simple_and_no_principal_exchanges():
    config = book()
    config["contract"]["tenor_months"] = 1
    config["as_of"] = "2026-12-16"
    config["fixings"] = {"2026-11-16": .01, "2026-11-23": .02, "2026-11-30": .03,
                         "2026-12-07": .04, "2026-12-14": .05}
    r = analyze_fr007(config)
    amount = 1e6 * (math.prod(1+r*d/365 for r, d in zip([.01,.02,.03,.04,.05], [7,7,7,7,2]))-1)
    row = r["base"]["cashflows"][0]
    assert row["floating_amount"] == pytest.approx(amount, abs=1e-8)
    assert row["fixed_amount"] == pytest.approx(1e6*.018*30/365)
    assert all(x["source"] == "known" for x in row["resets"])
    assert abs(row["signed_net_amount"]) < 1e6


def test_negative_rates_and_opposite_direction_cancel_without_clipping():
    config = book()
    config["curve"]["rates"] = [-.005]*4
    config["fixings"]["2026-11-16"] = -.01
    receive = analyze_fr007(config)
    config["contract"]["receive_fixed"] = False
    pay = analyze_fr007(config)
    assert receive["base"]["npv"] == -pay["base"]["npv"]
    assert receive["base"]["floating_leg_pv"] < 0


def test_dual_curves_only_change_future_fixings_and_preserve_inputs():
    config = book()
    config["projection_curve"] = {"tenors": [1/365, .5, 1., 3.], "rates": [.04]*4}
    before = copy.deepcopy(config)
    result = analyze_fr007(config)
    assert config == before
    assert result["reference"]["npv_error"] < 1e-6
    assert result["base"]["cashflows"][0]["resets"][0]["rate"] == .0142
    assert result["base"]["cashflows"][0]["resets"][1]["rate"] > .04


def test_reference_restores_quantlib_evaluation_date():
    old = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = ql.Date(2, 1, 2020)
        analyze_fr007(book())
        assert ql.Settings.instance().evaluationDate == ql.Date(2, 1, 2020)
    finally:
        ql.Settings.instance().evaluationDate = old


def test_paid_on_as_of_is_excluded_and_needs_no_past_fixings():
    config = book()
    config["contract"]["tenor_months"] = 1
    config["as_of"] = "2026-12-17"
    config["fixings"] = {}
    result = analyze_fr007(config)
    assert result["base"]["cashflows"] == []
    assert result["base"]["npv"] == result["base"]["signed_accrued"] == 0
    assert result["reference"]["passed"]


def test_known_fixing_changes_the_price_and_cannot_be_replaced_by_curve_forward():
    low = book()
    high = copy.deepcopy(low)
    high["fixings"]["2026-11-16"] = .08
    a, b = analyze_fr007(low), analyze_fr007(high)
    assert b["base"]["npv"] < a["base"]["npv"] - 1000
    assert b["base"]["cashflows"][1:] == a["base"]["cashflows"][1:]


def test_first_and_later_historical_fixings_are_required():
    config = book()
    config["fixings"] = {}
    with pytest.raises(ValueError, match="missing FR007 fixing"):
        analyze_fr007(config)
    config = book()
    config["as_of"] = "2026-11-25"
    with pytest.raises(ValueError, match="2026-11-23"):
        analyze_fr007(config)


def test_simultaneous_calibration_reprices_weekly_cashflows_independently():
    config = book(calibrated=True)
    q = config["calibration"]["par_rates"]
    curve, diag = calibrate_fr007(AS_OF, q, {AS_OF:.0142}, .0142)
    assert diag["max_abs_quote_error_bps"] < 1e-6
    from bank_risk.alm_fr007 import TERMS
    for term, quote in q.items():
        contract = dict(config["contract"], tenor_months=TERMS[term], fixed_rate=quote)
        values = value_fr007(contract, curve, curve, {AS_OF:.0142})
        assert abs(values["npv"]) < 1e-6
    assert diag["support_end"] >= diag["last_quote_payment"]
    with pytest.raises(ValueError, match="outside"):
        curve.discount_date(date.fromisoformat(diag["support_end"])+timedelta(days=1))


def test_quote_dv01_is_full_recalibration_and_step_stable():
    config = book(calibrated=True)
    result = analyze_fr007(config)
    risk = result["quote_risk"]
    assert risk["max_step_difference"] < 1e-3
    assert abs(risk["sum_residual"]) < 1e-3
    assert risk["parallel_dv01"] > 0
    np.testing.assert_allclose(risk["quote_dv01"], risk["half_step_quote_dv01"], atol=1e-3, rtol=1e-6)
    # Independently shock the public input, rerun the full analyze entrypoint,
    # and compare one finite difference without calling quote_risk itself.
    outcomes = []
    for sign in (-1,1):
        changed = copy.deepcopy(config)
        changed["calibration"]["quote_risk"] = False
        changed["calibration"]["par_rates"]["1Y"] += sign * .0001
        outcomes.append(analyze_fr007(changed)["base"]["npv"])
    assert (outcomes[0]-outcomes[1])/2 == pytest.approx(risk["quote_dv01"][2], abs=1e-6)


def test_market_input_uses_exact_observation_and_no_duplicate_quotes():
    config = book(calibrated=True)
    quotes = config["calibration"].pop("par_rates")
    config["calibration"]["quote_risk"] = False
    config["market_data"] = {"path":"unused_by_calculator", "observation_date":config["as_of"]}
    parsed = {"fr007": {"2026-11-16":quotes}, "sha256":"test-input-identity"}
    result = analyze_fr007(config, parsed)
    assert result["provenance"]["market_sha256"] == "test-input-identity"
    with pytest.raises(ValueError, match="verified market input"):
        analyze_fr007(config)
    config["calibration"]["par_rates"] = quotes
    with pytest.raises(ValueError, match="duplicate"):
        analyze_fr007(config, parsed)


@pytest.mark.parametrize("change,match", [
    ({"fixings":{"2026-11-17":.014}}, "on/before"),
    ({"fixings":{"2026-11-15":.014}}, "business dates"),
    ({"fixings":{"2026-11-16":float('nan')}}, "finite"),
    ({"input_label":""}, "input_label"),
    ({"unknown":1}, "unknown"),
])
def test_invalid_input_fails_explicitly(change, match):
    config = book()
    config.update(change)
    with pytest.raises(ValueError, match=match):
        analyze_fr007(config)


@pytest.mark.parametrize("key,value,match", [
    ("notional",0,"positive"), ("receive_fixed",1,"boolean"),
    ("tenor_months",2,"supported"), ("trade_date","2026-11-15","business day"),
    ("tenor_months",1.0,"supported"),
    ("trade_date","2026-11-17","on/before"),
])
def test_invalid_contract_is_rejected(key, value, match):
    config = book()
    config["contract"][key] = value
    with pytest.raises(ValueError, match=match):
        analyze_fr007(config)
