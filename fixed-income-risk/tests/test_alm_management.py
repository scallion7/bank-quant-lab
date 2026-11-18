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
