import math

import pytest
from test_alm_quote_risk import inputs

from bank_risk.alm_attribution import SOURCES, analyze_attribution


def test_months_and_sources_sum_to_independent_annual_accrual_and_swap_difference():
    book, swap, market, groups = inputs()
    day = book["as_of"]
    market["fr007"][day] = {k: market["fr007"][day][k] for k in ("1M", "10Y")}
    result = analyze_attribution(book, swap, market, groups)
    assert len(result["scenarios"]) == 4
    assert any(row["bridge"] != 0 for row in result["base_months"])
    for scenario in result["scenarios"]:
        assert len(scenario["months"]) == 12 * 6
        for product in scenario["annual"][:-2]:
            rows = [r for r in scenario["months"] if r["product"] == product["product"]]
            assert math.fsum(r[s] for r in rows for s in SOURCES) == pytest.approx(product["delta_nii"], abs=1e-6)
        unhedged, whole = scenario["annual"][-2:]
        assert whole["delta_nii"] - unhedged["delta_nii"] == pytest.approx(
            sum(r["swap"] for r in scenario["months"]), abs=1e-6)


def test_deposit_controls_change_one_factor_and_pair_same_shock():
    from bank_risk.alm_attribution import analyze_deposit_controls

    book, swap, market, groups = inputs()
    settings = {"deposit": "CNY-retail-NMD", "betas": [1.1], "quote_tenors": ["1Y"]}
    cases = analyze_deposit_controls(book, swap, market, groups, settings)["cases"]
    base, fixed, beta = cases
    assert beta["beta"] == 1.1
    assert base["beta"] == fixed["beta"] and base["runoff_mode"] == beta["runoff_mode"]
    for c in cases:
        for obs, ref in zip(c["observations"], base["observations"], strict=True):
            assert obs["paired_delta_nii_risk"] == pytest.approx(obs["shock_delta_nii"] - ref["shock_delta_nii"])
            assert obs["months"][0]["customer_rate"] == book["non_maturity_deposits"][0]["initial_rate"]
            assert sum(m["whole_nii"] for m in obs["months"]) == pytest.approx(obs["nii"])
    assert fixed["observations"][1]["months"][0]["closing"] == fixed["observations"][2]["months"][0]["closing"]
    with pytest.raises(ValueError, match="distinct"):
        analyze_deposit_controls(book, swap, market, groups, {**settings, "betas": [base["beta"]]})


def test_minimax_income_floor_changes_optimal_eve_and_reports_budget_infeasibility():
    from bank_risk.alm_income_limit import limit_frontier

    stresses = [{"book_eve": -10., "book_nii": -2., "tool_eve": [2.], "tool_nii": [-1.]},
                {"book_eve": 2., "book_nii": 1., "tool_eve": [-1.], "tool_nii": [0.]}]
    s = {"gross_limit": 4., "per_instrument_limit": 4.}
    feasible, minimum, pos = limit_frontier(stresses, s, 3.)
    assert feasible and minimum == pytest.approx(0., abs=1e-6)
    assert pos["income_limited"][0] == pytest.approx(1., abs=1e-5)
    feasible, minimum, pos = limit_frontier(stresses, {**s, "gross_limit": 0.}, 1.)
    assert not feasible and minimum == pytest.approx(2.)
    assert list(pos) == ["minimum_nii_loss"]


def test_zero_shock_tie_break_minimizes_traded_notional():
    from bank_risk.alm_income_limit import limit_frontier

    s = [{"book_eve": 2., "book_nii": -1., "tool_eve": [3.], "tool_nii": [0.]}]
    feasible, _, pos = limit_frontier(s, {"gross_limit": 4., "per_instrument_limit": 1.}, 1.)
    assert feasible and pos["income_limited"].tolist() == pytest.approx([0.])


def _rolling():
    import json

    from test_alm_quote_risk import CONFIGS

    return json.loads((CONFIGS / "rollforward.json").read_text())


def test_rollforward_controlled_months_carry_state_and_explain_variance_without_late_plans():
    from bank_risk.alm_rollforward import analyze_rollforward

    c = _rolling()
    r = analyze_rollforward(c)
    assert [m["actual_interest"] for m in r["months"]] == pytest.approx([351., 409.9, 268.8])
    assert [m["forecast_interest"] for m in r["months"]] == pytest.approx([300., 363.5, 321.2])
    previous = {}
    for m in r["months"]:
        for p in m["products"]:
            assert p["rate_effect"] + p["balance_effect"] == pytest.approx(p["variance"], abs=1e-8)
            assert p["opening"] == previous.get(p["product"], p["opening"])
            previous[p["product"]] = p["closing"]
    assert len([e for e in r["actual_events"] if e["kind"] == "maturity"]) == 2
    c["actual"][0]["known_on"] = "2026-05-30"
    assert analyze_rollforward(c) == r
    plan = next(e for e in c["planned"] if e["kind"] == "originate")
    plan["known_on"] = "2026-07-01"
    revised = analyze_rollforward(c)
    assert revised["months"][1]["forecast_interest"] == pytest.approx(380.5)
    assert revised["months"][1]["actual_interest"] == r["months"][1]["actual_interest"]


@pytest.mark.parametrize("issue", ["late_actual", "control", "missing_control", "overdraw", "renewal", "duplicate", "side"])
def test_rolling_rejects_unreconciled_or_ambiguous_events(issue):
    from bank_risk.alm_rollforward import analyze_rollforward

    c = _rolling()
    if issue == "late_actual":
        c["actual"][0]["known_on"] = "2026-07-01"
    elif issue == "control":
        c["controls"]["2026-06-01"]["企业贷款"]["interest"] += .02
    elif issue == "missing_control":
        del c["controls"]["2026-06-01"]
    elif issue == "overdraw":
        c["actual"][1]["amount"] = 100001
    elif issue == "renewal":
        c["actual"][2]["contract"]["balance"] = 51000
    elif issue == "side":
        c["opening"][1]["product"] = c["opening"][0]["product"]
    else:
        c["opening"][1]["id"] = c["opening"][0]["id"]
    with pytest.raises(ValueError):
        analyze_rollforward(c)
