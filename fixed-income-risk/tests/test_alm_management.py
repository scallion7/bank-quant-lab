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
    settings = {"deposit": "CNY-retail-NMD", "betas": [0.], "quote_tenors": ["1Y"]}
    cases = analyze_deposit_controls(book, swap, market, groups, settings)["cases"]
    base, fixed, beta = cases
    assert base["beta"] == fixed["beta"] and base["runoff_mode"] == beta["runoff_mode"]
    for c in cases:
        for obs, ref in zip(c["observations"], base["observations"], strict=True):
            assert obs["paired_delta_nii_risk"] == pytest.approx(obs["shock_delta_nii"] - ref["shock_delta_nii"])
            assert obs["months"][0]["customer_rate"] == book["non_maturity_deposits"][0]["initial_rate"]
            assert sum(m["whole_nii"] for m in obs["months"]) == pytest.approx(obs["nii"])
    assert fixed["observations"][1]["months"][0]["closing"] == fixed["observations"][2]["months"][0]["closing"]
    with pytest.raises(ValueError, match="distinct"):
        analyze_deposit_controls(book, swap, market, groups, {**settings, "betas": [base["beta"]]})
